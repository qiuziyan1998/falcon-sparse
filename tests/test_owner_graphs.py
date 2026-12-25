# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Drive V2's actual capture loop with CPU stand-ins for graph recording."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from test_pool import geometry
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import cudagraph_utils as cg

from falcon_sparse.integration.vllm_ascend.graphs import register_owner_graphs
from falcon_sparse.runtime.staging import Staging
from falcon_sparse.runtime.tables import LocalTable

pytestmark = pytest.mark.engine


def manager(*descs):
    obj = cg.CudaGraphManager.__new__(cg.CudaGraphManager)
    obj._capture_descs = {CUDAGraphMode.FULL: list(descs)} if descs else {}
    obj._graphs_captured = False
    obj._max_full_descs_to_capture = obj._capture_mem_samples = None
    obj.ubatch_runner = obj.breakable_cg_runner = obj.pool = None
    obj.device = obj.vllm_config = None
    obj.graphs = {}
    return obj


def batch(stage, rank, owners, q, pad=0):
    names = [f"r{i}" for i in range(len(owners))]
    rows = {
        name: (
            LocalTable(
                100 * rank + 10 * owner + i, 1, owner, 0, (), (1,), (1,) if owner == rank else (), 1
            ),
        )
        for i, (name, owner) in enumerate(zip(names, owners, strict=True), 1)
    }
    offsets = tuple(np.arange(len(owners) + 1) * q)
    n = len(names) + pad
    return stage.stage(
        n, n * q, tuple(names), tuple(range(len(owners))), offsets, tuple(rows.values()), rank
    )


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("q", [1, 2])
def test_target_and_draft_capture_replay_and_recapture(monkeypatch, world, q):
    g = geometry(world)
    n, t = 8, 8 * q
    stage = Staging(g, 8192, n, t, "cpu")
    desc = cg.BatchExecutionDescriptor(CUDAGraphMode.FULL, t, n, q)
    target, draft = manager(desc), manager(desc)
    register_owner_graphs(stage, target, NS(prefill_cudagraph_manager=draft))
    seen = []
    monkeypatch.setattr(cg, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(cg, "graph_capture", lambda *_: nullcontext(NS(stream=None)))
    monkeypatch.setattr(cg, "capture_pool", lambda *_: nullcontext())
    monkeypatch.setattr(cg, "current_stream", lambda: None)
    offload = NS(sync_prev_onload=lambda: None, join_after_forward=lambda: None)
    monkeypatch.setattr(cg, "get_offloader", lambda: offload)
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **k: nullcontext())
    monkeypatch.setattr(cg.compilation_counter, "num_cudagraph_captured", 0)

    def graph():
        shape = stage.owner_shape
        return NS(replay=lambda: seen.append(shape))

    monkeypatch.setattr(torch.cuda, "CUDAGraph", graph)

    def prepare(desc, warmup):
        b = stage.stage(desc.num_reqs, desc.num_tokens)
        assert not b.owner.valid.any()
        return lambda mode: None

    for cycle in range(2):
        for runner in (target, draft):
            if cycle:
                runner.release_graphs()
            runner.capture(prepare)
            assert len(runner.graphs) == 2 and stage.capture_capacity is None
        for skew in (False, True, False):
            owners = [0] * n if skew else [i % world for i in range(n)]
            packets = []
            cap = n if skew else n // world
            for rank in range(world):
                b = batch(stage, rank, owners, q)
                assert len(b.owner.take) == cap * q
                assert len(b.owner.seq) == cap + 1
                assert b.owner.ends[-1] == cap * q
                assert int(b.owner.valid.sum()) == q * owners.count(rank)
                packets.append(b.owner.take.masked_fill(~b.owner.valid, -1))
                for runner in (target, draft):
                    runner.run_fullgraph(desc)
                    assert seen[-1] == (cap, cap * q)
            restored = torch.cat(packets).index_select(0, b.owner.inverse)
            assert restored.tolist() == list(range(t))
            words = b.lanes & 0xFFFFFFFF
            assert (words[words > 0] <= cap * q * world).all()
    assert cg.compilation_counter.num_cudagraph_captured == 8


def test_layout_variant_preserves_future_descriptor_fields_and_rejects_composition():
    @dataclass(frozen=True, slots=True)
    class NewDescriptor(cg.BatchExecutionDescriptor):
        extra: int = 0

    stage = Staging(geometry(4), 8192, 8, 16, "cpu")
    desc = NewDescriptor(CUDAGraphMode.FULL, 8, 4, 2, extra=17)
    target = manager(desc)
    register_owner_graphs(stage, target, None)
    narrow = target._variants.packed[desc]
    assert narrow == replace(desc, input_layout=(1, 2))
    assert type(narrow) is NewDescriptor and narrow.extra == 17
    with pytest.raises(ValueError, match="custom input layout"):
        register_owner_graphs(stage, manager(narrow), None)


def test_eager_packing_and_unsupported_shapes():
    stage = Staging(geometry(8), 8192, 8, 16, "cpu")
    register_owner_graphs(stage, manager(), None)
    b = batch(stage, 7, [2, 0, 2, 2], 2)
    assert not b.owner.valid.any() and len(b.owner.take) == 6
    assert b.owner.inverse.tolist() == [12, 13, 0, 1, 14, 15, 16, 17]
    desc = cg.BatchExecutionDescriptor(CUDAGraphMode.FULL, 8, 4, 2)
    full = manager(desc)
    register_owner_graphs(stage, full, None)
    b = batch(stage, 1, [2, 0], 2, pad=2)
    assert len(b.owner.take) == 2 and not b.owner.valid.any()
    assert b.owner.inverse.tolist() == [4, 5, 0, 1, -1, -1, -1, -1]
    with pytest.raises(RuntimeError, match="Staged DCP"):
        full._variants.select(cg.BatchExecutionDescriptor(CUDAGraphMode.FULL, 12, 6, 2))
    replicated = Staging(geometry(8, owner=False), 8192, 8, 16, "cpu")
    full = manager(desc)
    register_owner_graphs(replicated, full, None)
    assert full._variants is None and full._capture_descs[desc.cg_mode] == [desc]


def test_real_dispatch_preserves_padding_and_cleans_up_failed_capture(monkeypatch):
    stage = Staging(geometry(8), 65536, 8, 16, "cpu")
    target = manager()
    target.vllm_config = NS(uniform_decode_query_len=2)
    target.max_num_reqs = 8
    target.compilation_config = NS(
        prefill_cudagraph_capture_token_sizes=[],
        max_cudagraph_capture_size=16,
        max_decode_cudagraph_capture_tokens=16,
    )
    target.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    target.decode_request_sizes = [1, 2, 4, 8]
    target.varlen_decode = False
    target.decode_max_reqs = {2: 8}
    target.lora_capture_cases = [0]
    target._decode_descs, target._candidates = {}, {}
    target._init_candidates()
    register_owner_graphs(stage, target, None)
    full = target._capture_descs[CUDAGraphMode.FULL]
    assert len(full) == 7  # A single request has only one possible owner capacity.
    target._graphs_captured = True
    desc = target.dispatch(3, 6, 2, 0)
    assert (desc.num_reqs, desc.num_tokens) == (4, 8)
    assert target.dispatch(3, 5, None, 0).cg_mode == CUDAGraphMode.NONE
    batch(stage, 5, [2, 0, 4], 2, pad=1)
    narrow = target._variants.select(desc)
    assert narrow != desc and narrow.input_layout == (1, 2)
    batch(stage, 5, [2, 0, 2], 2, pad=1)
    assert target._variants.select(desc) == desc
    target.release_graphs()
    monkeypatch.setattr(cg, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(cg, "graph_capture", lambda *_: nullcontext(NS(stream=None)))
    target._capture_descs[CUDAGraphMode.FULL] = [narrow]

    def fail_capture(desc, warmup):
        assert warmup and stage.capture_capacity == (1, 2)
        raise RuntimeError("warmup failed")

    with pytest.raises(RuntimeError, match="warmup failed"):
        target.capture(fail_capture)
    assert stage.capture_capacity is None and not target._graphs_captured
    dummy = stage.stage(4, 8)
    assert len(dummy.owner.take) == 8
