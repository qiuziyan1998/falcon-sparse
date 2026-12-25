# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""CPU checks for causal row planning, bank rotation, aliasing and graph inputs."""

from dataclasses import dataclass, replace
from itertools import permutations
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from test_pool import add, geometry

from falcon_sparse.backends.ascend.memory import indexer_ids
from falcon_sparse.core.allocator import Pool
from falcon_sparse.core.policy import admit
from falcon_sparse.integration.vllm_ascend.runtime import Runtime, slot_ids
from falcon_sparse.runtime.rows import bank_numbers, owner_rows, routing
from falcon_sparse.runtime.staging import Staging
from falcon_sparse.runtime.tables import Change, LocalTable, WorkerTables


def test_owner_order_permutations():
    ids = ["d", "a", "b", "c"]
    owners = [2, 0, 2, 2]
    widths = [2, 1, 2, 1]
    work = np.asarray(list(range(sum(widths))))
    starts = np.cumsum([0, *widths])
    packets = []
    for rank in range(4):
        plan = owner_rows(owners, starts, rank, 4, 4, 8, ids)
        packet = np.full(8, -1)
        packet[plan.valid] = work[plan.take[plan.valid]]
        packets.append(packet)
        assert plan.ends[-1] == 8
        assert plan.present.sum() == owners.count(rank)
        if rank in (1, 3):
            assert not plan.valid.any()
    for order in permutations(range(4)):
        lengths = [widths[i] for i in order]
        batch_ids = [ids[i] for i in order]
        plan = owner_rows(
            [owners[i] for i in order], np.cumsum([0, *lengths]), 2, 4, 4, 8, batch_ids
        )
        restored = np.concatenate(packets)[plan.inverse[:6]]
        assert (
            restored.tolist()
            == np.concatenate([work[starts[i] : starts[i + 1]] for i in order]).tolist()
        )
        assert plan.inverse[-2:].tolist() == [-1, -1]


def test_mtp_lanes_high_and_low_words_are_independent():
    g = geometry()
    rows = (
        LocalTable(1, 1, 5, 61312, (1,) * 32, (), (), 10),
        LocalTable(2, 1, 1, 5120, (1,) * 32, (), (), 10),
    )
    plan = routing(g, rows, ["x", "y"], [7, 3], [0, 1, 3], 5, 4, 8)
    assert plan.origins.tolist() == [4096, 4096, 0, 0]
    assert plan.states.tolist() == [7, 3, -1, -1]
    assert plan.requests.tolist() == [0, 1, 1, -1, -1, -1, -1, -1]
    assert plan.packed.tolist() == [0, -1, 1, 2, -1, -1, -1, -1]
    assert (plan.lanes >> 32).tolist() == [0, 3, 1, 2, 4, 5, 6, 7]
    assert (plan.lanes & 0xFFFFFFFF).tolist() == [41, 0, 9, 10, 0, 0, 0, 0]
    assert plan.restore[:3].tolist() == [0, 2, 3]
    with pytest.raises(ValueError, match="unbounded"):
        routing(g, rows, ["x", "y"], [7, 3], [0, 5, 7], 5, 4, 8)
    rows = (replace(rows[0], frontier=0), rows[1])
    plan = routing(g, rows, ["x", "y"], [7, 3], [0, 5, 7], 5, 4, 8)
    assert plan.long and plan.lanes is None
    assert (plan.requests[:5] == -1).all() and plan.restore[5:7].tolist() == [2, 3]


@dataclass
class Context:
    seq_lens: torch.Tensor
    block_table: torch.Tensor | None = None


def metadata(g, t, n, first):
    q = NS(
        positions=torch.arange(t) + first,
        seq_lens=torch.full((n,), first + t, dtype=torch.int32),
        num_input_tokens=t,
        dcp_context=Context(torch.tensor([first // 8 + t] * n)),
        slot_mapping=torch.full((t,), -1),
    )
    k = NS(cos=torch.arange(t).view(-1, 1), sin=torch.arange(t).view(-1, 1))
    return dict.fromkeys(g.main, q) | dict.fromkeys(g.index, k)


def inputs(ids, slots, starts):
    return NS(
        req_ids=ids,
        num_reqs=len(ids),
        idx_mapping_np=np.array(slots),
        query_start_loc_np=np.array(starts, dtype=np.int32),
    )


def test_decoder_stable_binding_and_live_origin(monkeypatch):
    from falcon_sparse.backends.ascend import pipeline

    monkeypatch.setattr(pipeline, "Pipeline", lambda *args: None)
    g = geometry()
    pool = Pool(g, 140)
    a = add(pool, "a", 61441, admit(g.options, 61441, 61441))
    b = add(pool, "b", 61441, admit(g.options, 61441, 61441))
    assert a.owner == 0 and b.owner == 1
    tables = WorkerTables(0, 1)
    for req, t in (("a", a), ("b", b)):
        tables.apply(Change(req, 0, t, 61440))
    runtime = Runtime(g, 65536, 8, 16, 0, "cpu")
    runtime.worker = NS(tables=tables, rank=0, sources={"a": object(), "b": object()})
    runtime.graph = NS(view=lambda n: (), bind=lambda *args: ())
    runtime.staging.map = np.array(indexer_ids(g, 140))
    pointers = None
    for order in (None, ["a", "b"], ["b", "a"], ["a", "b"]):
        if order:
            runtime.inputs = inputs(order, [7, 5], [0, 1, 2])
        m = metadata(g, 8, 4, 61440)
        runtime.prepare(m)
        first = m[g.main[0]]
        k = m[g.index[1]]
        batch = first.falcon_batch
        view = (
            first.block_table,
            batch.states,
            batch.boundary,
            batch.lanes,
            first.dcp_context.seq_lens,
            k.slot_mapping,
            k.actual_seq_lengths_key,
            k.block_table,
        )
        current = [x.data_ptr() for x in view]
        if pointers is None:
            pointers = current
        assert pointers == current
        if not order:
            assert k.slot_mapping.eq(-1).all()
            continue
        i = order.index("a")
        assert first.falcon_batch is m[g.main[7]].falcon_batch
        assert first.block_table[i, 92].item() == a.live[0][60]
        assert first.dcp_context.seq_lens[i].item() == 61440 // 8 + 8 + 4096
        assert k.slot_mapping[0].item() == runtime.staging.map[a.index[0][480]] * 128 + i
        assert k.slot_mapping[1:].eq(-1).all()
        assert k.seq_lens[1:].eq(0).all()
        assert batch.owner.take[0].item() == i
        assert k.block_table[1:].eq(0).all()


def test_prefill_banks_and_persistent_mtp_across_wrap():
    g = geometry(1, "mixed", False, True)
    tail = "model.layers.8.self_attn.attn"
    ith = g.sibling(tail)
    g = replace(g, main=g.main + (tail,), index=g.index + (ith,), draft=frozenset((tail, ith)))
    banks = bank_numbers(g)
    assert [banks[x] for x in g.index] == [0, 1, 4]
    pool = Pool(g, 30)
    rows = add(pool, "p", 513)
    tables = WorkerTables(0, 5)
    tables.apply(Change("p", 0, rows, 0))
    rt = Runtime(g, 1024, 4, 16, 0, "cpu")
    rt.staging.map = np.array(indexer_ids(g, 30))
    rt.worker = NS(tables=tables)
    rt.inputs = inputs(["p"], [7], [0, 1])
    m = metadata(g, 1, 1, 512)
    rt.prepare(m)
    for name in g.main + g.index:
        meta = m[name]
        address = rows.index if name in g.index else rows.live
        real = address[banks[name]][4]
        if name in g.c8:
            real = rt.staging.map[real]
        assert meta.block_table[0, 4].item() == real and meta.slot_mapping[0].item() == real * 128
    assert m[g.main[4]].block_table.data_ptr() == m[g.main[0]].block_table.data_ptr()
    assert m[tail].block_table.data_ptr() != m[g.main[0]].block_table.data_ptr()


def test_mask_null_block_positive_offset_and_padding():
    table = torch.tensor([[0, 43], [33, 27]])
    result = slot_ids(table, torch.tensor([0, 1, 0, -1, 0]), torch.tensor([107, 132, 130, 0, -1]))
    assert result.tolist() == [-1, 27 * 128 + 4, 43 * 128 + 2, -1, -1]


@pytest.mark.parametrize("world", [1, 4, 8])
def test_replicated_staging_never_creates_owner_arrays(world):
    g = geometry(world, "mixed", False)
    s = Staging(g, 65536, 8, 4096, "cpu")
    batch = s.stage(2, 4)
    assert batch.owner is None and batch.lanes is None
    assert batch.packed is not None and batch.restore is not None


def test_owner_staging_switches_between_direct_and_fallback_rows():
    stage = Staging(geometry(4), 8192, 4, 16, "cpu")
    table = LocalTable(1, 1, 0, 0, (), (1,), (1,), 1)
    for width in (2, 5, 1, 3, 2):
        batch = stage.stage(1, width, ("x",), (0,), (0, width), ((table,),))
        assert batch.owner.valid.all()
        if width <= 2:
            assert batch.lanes is not None
            assert batch.packed is batch.restore is None
        else:
            assert batch.lanes is None
            assert batch.packed.tolist() == [-1, -1]
            assert batch.restore.tolist() == [-1] * width


@pytest.mark.parametrize("prefill", [False, True])
def test_slot_planes_match_aligned_store_warmup_for_odd_token_budget(prefill):
    g = geometry(1 if prefill else 8, "mixed", not prefill, prefill)
    stage = Staging(g, 1 << 20, 8, 4097, "cpu")
    # This eight-layer manifest uses G1 only on two producer banks, with
    # different precisions. Unused (bank, precision) pairs need no slots.
    assert stage.slots.shape[0] == (g.lanes + 2 if prefill else 2)
    assert stage.slots.shape[1] >= 4097
    for plane in stage.slots:
        assert plane.data_ptr() % 16 == 0


def test_owner_packets_on_real_runtime_with_skew_and_release(monkeypatch):
    from falcon_sparse.backends.ascend import pipeline

    monkeypatch.setattr(pipeline, "Pipeline", lambda *args: None)
    g = geometry(8)
    rt = Runtime(g, 1 << 20, 8, 4097, 1, "cpu")
    stage = rt.staging
    stage.owner_buckets[4, 8] = (1, 2)
    stage.map = 3 * np.arange(128, dtype=np.int32)
    rt.graph = NS(view=lambda n: (), bind=lambda *args: ())
    rows = {}
    rt.worker = NS(rank=1, sources={}, tables=NS(rows=rows))
    ptrs = None
    for step, owners in enumerate(([0, 1, 2], [1, 1, 2], [0, 2, 3], [1, 1, 1], [0, 1, 2])):
        ids = ("z", "a", "b")
        rt.inputs = inputs(ids, [7, 5, 4], [0, 2, 4, 6])
        for i, req in enumerate(ids):
            index = (i + 1, 20 + i + step) if owners[i] == 1 else ()
            rows[req] = (LocalTable(3 * step + i + 1, 1, owners[i], 0, (), (1,), index, 2),)
        m = metadata(g, 8, 4, 130)
        rt.prepare(m)
        bf, c8 = (m[k] for k in g.index)
        current = tuple(
            t.data_ptr()
            for obj in (bf, c8)
            for t in (obj.slot_mapping, obj.block_table, obj.seq_lens, obj.cos, obj.sin)
        )
        if ptrs is None:
            ptrs = current
        assert ptrs == current
        owned = sorted((i for i in range(3) if owners[i] == 1), key=ids.__getitem__)
        slots = [(20 + i + step) * 128 + 2 + 2 * i + j for i in owned for j in range(2)]
        size = 2 if len(owned) <= 1 else 8
        for obj, mult in ((bf, 1), (c8, 3)):
            expected = [(s // 128) * mult * 128 + s % 128 for s in slots] + [-1] * (
                size - len(slots)
            )
            assert obj.slot_mapping.tolist() == expected
            assert obj.block_table[len(owned) :].eq(0).all()
            assert obj.seq_lens[len(owned) :].eq(0).all()
            assert len(obj.block_table) == 1 + size // 2
            assert obj.actual_seq_lengths_query[-1] == size
        assert c8.seq_lens is bf.seq_lens
