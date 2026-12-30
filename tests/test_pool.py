# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
import random
from dataclasses import replace
from itertools import chain

import pytest

from falcon_sparse.config import Geometry, Options
from falcon_sparse.core.allocator import Pool
from falcon_sparse.core.policy import MISS, Mode, Rejected, admit


def geometry(dcp=8, precision="mixed", owner=True, p=False, factor=1):
    names = tuple(f"model.layers.{i}.self_attn.attn" for i in range(8))
    index = tuple(Geometry.sibling(name) for name in names[::4])
    c8 = frozenset({"mixed": index[1:], "bf16": (), "int8": index}[precision])
    options = Options(
        "prefill" if p else "decode",
        dcp,
        1,
        "request" if owner else "replicated",
        banks=4 if p else 1,
        indexer_bundle_factor=factor,
    )
    return Geometry(options, names, index, c8)


def add(pool, key, n, offer=MISS):
    with pool.reserve(key, offer, pool.demand(offer, n), n * 2) as a:
        if a is None:
            return None
        return pool.tables(a)


def free(pool, req):
    a = pool.detach(req)
    assert a
    pool.release(a.handles())


@pytest.mark.parametrize(
    "options",
    [
        (8, "mixed", True, False),
        (1, "int8", False, True),
        (4, "bf16", False, False),
        (1, "mixed", False, False),
    ],
)
def test_sizing_rounds_down_after_null_slot_alignment_and_sidecars(options):
    g = replace(geometry(*options), alignment=2 * 1024 * 1024)
    size = g.bytes_required(17)
    assert g.capacity(size) == 17
    assert g.capacity(size - 1) == 16


def test_grouping_policy_is_decoder_only_and_never_overcommits_regions():
    for bad in (0, -1, True, 2.5, "2", 3):
        with pytest.raises(ValueError, match="indexer_bundle_factor"):
            geometry(factor=bad)
    with pytest.raises(ValueError, match="decoder"):
        geometry(1, owner=False, p=True, factor="auto")
    base = geometry()
    grouped = geometry(factor="auto")
    assert base.options.signature != grouped.options.signature
    # One BF16 plus one INT8 needs three regions. Two main layers
    # can only use the original layout with separate BF16 backing.
    dense = replace(grouped, main=grouped.main[::4])
    assert dense.factor == 1
    assert dense.backing() == replace(base, main=dense.main).backing()


def test_temporal_layer_pool_aliases_all_decoder_layers_once():
    opts = Options("decode", 8, 1, "request", shared_layer_pool=True)
    g = Geometry(opts, tuple(f"layers.{i}.attn" for i in range(8)),
                 tuple(f"layers.{i}.indexer.k_cache" for i in range(2)),
                 frozenset())
    assert g.backing() == ((g.main + g.index, g.layout(1).bundle_page_size_bytes),)
    assert g.payload_bytes(0) == g.layout(1).bundle_page_size_bytes
    assert g.payload_bytes(32) < replace(g, options=replace(opts, shared_layer_pool=False)).payload_bytes(32)


def test_temporal_layer_pool_rejects_prefill_and_grouped_indexer():
    with pytest.raises(ValueError, match="decode-only"):
        Options("prefill", 1, 1, shared_layer_pool=True, banks=4)
    with pytest.raises(ValueError, match="indexer_bundle_factor"):
        Options("decode", 8, 1, "request", shared_layer_pool=True, indexer_bundle_factor=2)


def test_temporal_layer_pool_keeps_c8_scale_sidecar_once():
    names = tuple(f"layers.{i}.attn" for i in range(4))
    index = tuple(Geometry.sibling(name) for name in names[:2])
    g = Geometry(
        Options("decode", 4, 1, "request", shared_layer_pool=True),
        names,
        index,
        frozenset(index),
    )
    stride = g.layout(1).bundle_page_size_bytes + g.layout(1).scale_bytes_per_bundle
    assert g.backing() == ((g.main + g.index, stride),)


@pytest.mark.parametrize("layers,c8,bf16,factor", [(79, 21, 1, 3), (79, 14, 8, 2), (60, 5, 5, 4)])
def test_mixed_packing_depends_on_physical_precision_and_draft(layers, c8, bf16, factor):
    names = tuple(f"layers.{i}.attn" for i in range(layers))
    keys = tuple(Geometry.sibling(n) for n in names[: c8 + bf16 - 1] + names[-1:])
    opts = Options("decode", 2, 1, "request", indexer_bundle_factor="auto")
    g = Geometry(opts, names, keys, frozenset(keys[:c8]), frozenset((names[-1], keys[-1])))
    assert g.factor == factor and g.layout(1).indexer_blocks_per_bundle == 18 * factor
    assert len(g.backing()) == layers + len(keys) - factor * (c8 + 2 * bf16)
    assert g.payload_bytes(0) == layers * 294912 + c8 * factor * 18 * 256


def test_grouped_parent_growth_retains_shared_pages_until_last_reader():
    pool = Pool(geometry(2, owner=False, factor="auto"), 128)
    q = pool.layout.indexer_blocks_per_bundle
    add(pool, "a", (q - 1) * 128)
    assert pool.holes == [1]
    b = add(pool, "b", 128)
    assert pool.holes == [0]
    add(pool, "a", q * 128)
    assert pool.holes == [q - 1]
    handles = tuple(pool.active["b"].handles())
    pool.retain(handles)
    free(pool, "b")
    free(pool, "a")
    assert pool.holes == [q - 1]
    c = add(pool, "c", (q - 1) * 128)
    assert pool.holes == [0] and set(b.index[0]).isdisjoint(c.index[0])
    pool.release(handles)
    free(pool, "c")
    assert not pool.usage and pool.holes == [0]


def test_final_token_and_checkpoint_bounds():
    opts = replace(geometry().options, require_prefix=True)
    with pytest.raises(Rejected):
        admit(opts, 61441, 61439)
    prefix = admit(opts, 61441, 61440)
    full = admit(opts, 61441, 61441)
    assert prefix.reusable == full.reusable == 61440
    assert prefix.restore == 61440 and full.restore == 61441
    pool = Pool(geometry(), 100)
    assert pool.demand(full, 61440).index == 481
    assert pool.demand(prefix, 61440).index == 480
    assert admit(opts, 61441, 60001, sealed=60001).reusable == 60001
    with pytest.raises(Rejected):
        admit(opts, 61441, 60000, sealed=60001)
    with pytest.raises(Rejected):
        admit(opts, 1, 0)
    assert admit(opts, 1, 1).restore == 0


@pytest.mark.parametrize("world", [4, 8])
def test_compact_rows_charge_one_owner_and_no_replicated_keys(world):
    g = geometry(world)
    pool = Pool(g, 512)
    offer = admit(g.options, 61440, 61440)
    assert offer.mode == Mode.COMPACT
    owners = set()
    by_rank = [set() for _ in range(world)]
    for r in range(world):
        t = add(pool, str(r), 61440, offer)
        owners.add(t.owner)
        assert t.owner == r
        assert len(t.index) == 1 and len(t.index[0]) == 480
        for rank in range(world):
            s, live, idx = t.for_worker(rank)
            assert len(s) == 32 and len(live) == 480 // world and len(idx) == 480 * (r == rank)
            assert live[-1] and live[-2] and not any(live[:-2])
            physical = set(chain(s, filter(None, live)))
            assert len(physical) == 34 and not physical & by_rank[rank]
            by_rank[rank].update(physical)
    assert len(owners) == world
    assert pool.usage == (world * 17 + 27) / 512
    for r in range(world):
        free(pool, str(r))
    assert not pool.pages and pool.usage == 0 and not any(pool.holes)


@pytest.mark.parametrize("world", [4, 8])
def test_long_request_does_not_concentrate_short_requests_on_one_owner(world):
    pool = Pool(geometry(world), 512)
    lengths = [61440] + [8192] * (world - 1)
    for i, n in enumerate(lengths):
        add(pool, str(i), n, admit(pool.options, n, n))
    assert [a.owner for a in pool.active.values()] == list(range(world))
    # Growth must keep the assignment even if another rank now has less work.
    free(pool, "1")
    first = pool.active["0"]
    assert add(pool, "0", lengths[0] + 129, first.offer).owner == first.owner
    assert add(pool, "next", 8192).owner == 1
    for req in list(pool.active):
        free(pool, req)
    assert not any(pool.work) and pool.usage == 0


@pytest.mark.parametrize("factor", [1, "auto"])
def test_rollback_on_partial_growth_and_release_after_detach(factor):
    pool = Pool(geometry(factor=factor), 256)
    t = add(pool, "r", 8192)
    before = (pool.free, pool.work.copy(), pool.holes.copy(), pool.pages.copy())
    with pytest.raises(RuntimeError, match="simulated"):
        with pool.reserve("r", MISS, pool.demand(MISS, 16384), 1) as staged:
            assert pool.tables(staged).live != t.live
            raise RuntimeError("simulated publication failure")
    assert (pool.free, pool.work, pool.holes, pool.pages) == before
    first = pool.active["r"]
    pool.retain(first.handles())
    free(pool, "r")
    assert pool.usage > 0
    new = add(pool, "r", 8192)
    assert new.epoch != t.epoch
    assert not set(new.live[0]) & set(t.live[0])
    pool.release(first.handles())
    assert pool.tables(pool.active["r"]) == new
    free(pool, "r")
    assert pool.usage == 0


def test_reservation_counts_each_owner_once():
    pool = Pool(geometry(4), 6)
    add(pool, "q", 128)
    need = pool.demand(MISS, 2048)
    for _ in range(3):
        pool.reserve_future("q", need)
    assert pool.choose("r", pool.cost("r", pool.demand(MISS, 2048)), 1, reserved=True) == 1
    pool.reserve_future("q", pool.demand(MISS, 4096))
    assert pool.choose("r", pool.cost("r", pool.demand(MISS, 2048)), 1, reserved=True) is None
    with pool.reserve("q", MISS, pool.demand(MISS, 4096), 1, reserved=True) as a:
        assert a
    free(pool, "q")
    assert pool.usage == 0


def test_four_banks_distinct_and_persistent_draft():
    g = geometry(1, "mixed", False, True)
    g = replace(g, draft=frozenset([g.main[-1]]))
    pool = Pool(g, 64)
    t = add(pool, "q", 6144)
    assert len(t.live) == len(t.index) == 5
    assert len(set(chain.from_iterable(t.live))) == 5 * 48
    assert len(set(chain.from_iterable(t.index))) == 5 * 48
    for rank in (0, 7):
        assert t.for_worker(rank, 3) == ((), t.live[3], t.index[3])
    free(pool, "q")
    assert pool.usage == 0


@pytest.mark.parametrize(
    "world,owner,precision",
    [(1, False, "mixed"), (4, False, "bf16"), (4, True, "int8"), (8, True, "mixed")],
)
@pytest.mark.parametrize("factor", [1, "auto"])
def test_randomized_reclamation_and_column_reuse(world, owner, precision, factor):
    g = geometry(world, precision, owner, factor=factor)
    pool = Pool(g, 160)
    rnd = random.Random(12)
    n = 0
    for _ in range(200):
        if not pool.active or rnd.random() < 0.5:
            n += 1
            size = rnd.choice([16384, 8193, 61440, 61441, 128])
            offer = admit(g.options, size, size)
            add(pool, str(n), size, offer)
        else:
            req = rnd.choice(sorted(pool.active))
            a = pool.active[req]
            if rnd.random() < 0.4:
                if a.offer.frontier:
                    pool.release(pool.retire(req, a.offer.frontier))
                add(pool, req, len(a.index) * 128 + 129, a.offer)
            else:
                free(pool, req)
        assert set(pool.pages) == set(
            chain.from_iterable(a.handles() for a in pool.active.values())
        )
        assert 0 <= pool.usage <= 1
        for rank, available in enumerate(pool.available):
            assert pool.holes[rank] == sum(len(p.free) for p in available)
    for key in list(pool.active):
        free(pool, key)
    assert pool.usage == 0 and not any(pool.holes)


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("kind", ["latent", "index"])
def test_partial_page_install_reclaims_whole_batch(monkeypatch, prefill, kind):
    g = geometry(1, owner=False, p=True) if prefill else geometry()
    pool = Pool(g, 128)
    add(pool, "held", 128)
    before = (pool.free, pool.holes.copy(), set(pool.pages))
    install = pool._page
    countdown = 2

    def fail(parent, physical, journal):
        nonlocal countdown
        if parent.kind.name == ("INDEXER" if kind == "index" else "LATENT"):
            countdown -= 1
            if countdown == 0:
                raise RuntimeError("install fault")
        install(parent, physical, journal)

    with monkeypatch.context() as mp:
        mp.setattr(pool, "_page", fail)
        with pytest.raises(RuntimeError, match="install fault"):
            add(pool, "new", 16384)
    assert (pool.free, pool.holes, set(pool.pages)) == before
    add(pool, "new", 16384)
    free(pool, "held")
    free(pool, "new")
    assert not pool.pages and not any(pool.holes) and not any(pool.available)
    assert pool.usage == 0
