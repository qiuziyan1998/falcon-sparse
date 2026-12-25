# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Static contracts and worker-local destinations without a vLLM or NPU runtime."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from test_pool import add, geometry

from falcon_sparse.backends.ascend.pipeline import Pipeline
from falcon_sparse.backends.ascend.resident import Payload
from falcon_sparse.config import BLOCK, TOPK, Options
from falcon_sparse.core.allocator import Pool
from falcon_sparse.core.plan import QueryPlan, layer_schedule
from falcon_sparse.core.policy import admit
from falcon_sparse.core.transfers import LoadKey
from falcon_sparse.runtime.tables import Change, WorkerTables


@pytest.mark.parametrize("depth,drafts", [(0, ()), (1, (2,)), (2, (3, 1)), (3, (4, 1, 1))])
def test_plan_describes_capacity_separately_from_executable_specializations(depth, drafts):
    plan = QueryPlan.build(depth, TOPK, BLOCK)
    assert plan.target_rows == depth + 1 and plan.draft_rows == drafts
    assert plan.scratch_pages == 16 * (depth + 1)
    assert plan.scratch_tokens == TOPK * (depth + 1)
    assert plan.scratch_pages <= plan.reserved_pages(3) < plan.scratch_pages + 3
    assert plan.reserved_pages(3) % 3 == 0
    assert QueryPlan.build(depth, TOPK, BLOCK, prefill=True).reserved_pages(2) == 0
    if depth > 1:
        with pytest.raises(ValueError, match="zero or one"):
            Options("decode", 8, depth)
    else:
        assert Options("decode", 8, depth).plan == plan


def test_layer_edges_end_at_a_new_producer_or_draft():
    layers = ("a", "b", "c", "d", "mtp")
    producer = {"a", "d", "mtp"}
    draft = frozenset({"mtp"})
    steps = layer_schedule(layers, producer, draft, overlap=True)
    assert [s.producer for s in steps.values()] == ["a", "a", "a", "d", "mtp"]
    assert [s.prefetch for s in steps.values()] == ["b", "c", None, None, None]
    serial = layer_schedule(layers, producer, draft, overlap=False)
    assert all(s.prefetch is None for s in serial.values())
    with pytest.raises(ValueError, match="Missing producer"):
        layer_schedule(layers, producer - draft, draft, overlap=True)
    with pytest.raises(ValueError, match="Missing producer"):
        layer_schedule(("mtp", "b"), {"mtp"}, draft, overlap=True)


@pytest.mark.parametrize("world,owner", [(1, False), (4, False), (8, True)])
def test_load_target_covers_only_owned_scratch_and_survives_row_growth(world, owner):
    g = geometry(world, owner=owner)
    pool = Pool(g, 1024)
    offer = admit(g.options, 61440, 61440)
    tables = add(pool, "x", 61440, offer)
    worker = WorkerTables(world - 1, 1)
    worker.apply(Change("x", 0, tables, offer.frontier))
    key = LoadKey("x", tables.epoch, 1)
    target = worker.load_target(key, g.options)
    row = worker.rows["x"][0]
    assert target.scratch == (row.live if world == 1 else row.scratch)[:32]
    assert target.frontier == 61439 and len(set(target.scratch)) == 32
    if world > 1:
        assert set(target.scratch).isdisjoint(row.live)
    with pytest.raises(RuntimeError, match="Stale"):
        worker.load_target(replace(key, epoch=key.epoch + 1), g.options)
    before = pool.active["x"]
    add(pool, "x", 63000, offer)
    delta = pool.tables(pool.active["x"], before)
    worker.apply(Change("x", before.version, delta, offer.frontier))
    assert worker.load_target(key, g.options) == target
    invalid = (0,) + target.scratch[1:]
    worker.rows["x"] = (replace(row, **{"scratch" if world > 1 else "live": invalid}),)
    with pytest.raises(RuntimeError, match="scratch reservation"):
        worker.load_target(key, g.options)
    worker.drop("x", key.epoch)
    with pytest.raises(RuntimeError, match="Stale"):
        worker.load_target(key, g.options)


def test_dense_import_exposes_no_scratch():
    g = geometry()
    pool = Pool(g, 128)
    table = add(pool, "short", 123, admit(g.options, 123, 123))
    worker = WorkerTables(0, 1)
    worker.apply(Change("short", 0, table, 0))
    assert worker.load_target(LoadKey("short", table.epoch, 1), g.options).scratch == ()


def test_replacing_the_resident_method_preserves_plan_and_transfer_order():
    calls = []

    class Method:
        def __init__(self, capacity, width, world, rank, device, *, free_slot_first):
            assert (capacity, width, world, rank, device, free_slot_first) == (
                2,
                2,
                4,
                0,
                "cpu",
                False,
            )

        def allocate_state(self):
            return object()

        def run(self, state, topk, batch, *, packet=None, published=None):
            calls.append((state, packet.data_ptr()))
            return Payload(topk, packet, batch.states, batch.states)

    g = geometry(4)
    g = replace(g, main=g.main[::4])
    p = Pipeline(g, 2, "cpu", 0, Method)
    raw = torch.empty((4, 1, TOPK), dtype=torch.int32)
    copies = []
    batch = NS(
        states=torch.arange(2),
        owner=True,
        long=False,
        positions=torch.arange(4),
        transfers=tuple(NS(load=lambda *args, i=i: copies.append(i)) for i in range(2)),
    )
    for layer in g.main:
        assert p.retrieve(layer, raw, batch).shape == raw.shape
    assert calls == [(p.states[name], raw.data_ptr()) for name in g.main]
    assert calls[0][0] is not calls[1][0]
    assert copies == [0, 1]
