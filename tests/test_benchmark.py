# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Validate the on-device probe's independent token, K, RoPE and attention checks."""

from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import verify_npu

    return verify_npu


def test_cross_layout_comparison_only_permits_equivalent_row_permutations(bench):
    ids = torch.tensor([[1, 3], [4, 2]], dtype=torch.int32)
    outputs = [torch.ones(2, 3), torch.zeros(2, 3)]
    baseline = [(ids, outputs)]
    swapped = [(ids.flip(1), outputs)]
    assert bench.compare_layouts(baseline, baseline) == 0
    with pytest.raises(AssertionError, match="order differs"):
        bench.compare_layouts(swapped, baseline)
    assert bench.compare_layouts(swapped, baseline, allow_reordered=True) == 4
    for wrong in (ids.flip(0), ids + 1, ids[:, :1].expand_as(ids)):
        with pytest.raises(AssertionError):
            bench.compare_layouts([(wrong, outputs)], baseline, allow_reordered=True)
    with pytest.raises(AssertionError):
        bench.compare_layouts([(ids, outputs[::-1])], baseline, allow_reordered=True)


@pytest.mark.engine
def test_source_is_sealed_with_tail_extent(bench, monkeypatch):
    from lmcache import c_ops

    calls = []

    def host_ptr(ptr, size):
        calls.append(size)
        return ptr

    monkeypatch.setattr(c_ops, "get_device_ptr", host_ptr, raising=False)
    allocator = NS(allocate=lambda shape, dtype: NS(tensor=torch.empty(shape, dtype=dtype)))
    owners, retired = [], []
    history = torch.randn(1031, 576, dtype=torch.bfloat16)
    source = bench.source_for("r", [history], allocator, owners, torch.device("cpu"), retired)
    assert source.validated_chunk_size == 1024 and source.chunk_token_counts == (1024, 7)
    assert calls == [n * 576 * 2 for n in (1024, 7)]
    assert source.graph_pointer_pairs is not None
    for n, obj, data in zip(source.chunk_token_counts, owners, history.split(1024), strict=True):
        torch.testing.assert_close(obj.tensor[: n * 512].view(n, 512), data[:, :512])
        torch.testing.assert_close(obj.tensor[n * 512 :].view(n, 64), data[:, 512:])
    source.owner_lease.release("fenced")
    assert retired == [("r", "fenced")]


@pytest.mark.parametrize("world,rank", [(1, 0), (4, 3), (8, 0)])
def test_oracle_detects_permuted_rows_bad_slots_and_wrong_values(bench, world, rank):
    case = object.__new__(bench.Case)
    case.world, case.rank, case.device = world, rank, torch.device("cpu")
    case.width = case.t = 1
    case.h = 2048
    case.g = NS(main=("layer",))
    case.order = ["req"]
    tokens = torch.arange(2048)
    selected = tokens[tokens // 128 % world == rank].flip(0)
    count = len(selected)
    assert bench.local_length(2048, world, rank) == count
    assert sum(bench.local_length(2105, world, r) for r in range(world)) == 2105
    # Verify the single selected model row from the last packet, including the
    # negative-padding part of each local table and arbitrary physical order.
    row = world - 1
    raw = torch.full((world, 2048), -1, dtype=torch.int32)
    raw[row] = tokens.int()
    case.publication = raw[row : row + 1].clone()
    case.batch = NS(
        owner=world > 1,
        inverse=torch.tensor([row]),
        table=torch.arange(count // 128, 0, -1).view(1, -1),
    )
    slots = torch.full_like(case.publication, -1)
    slots[0, :count] = torch.arange(count)
    counts = torch.full((1, 16), count, dtype=torch.int32)
    case.runtime = NS(pipeline=NS(planner=NS(counts=counts)))
    g = torch.Generator().manual_seed(1)
    history = torch.randn(2048, 576, dtype=torch.bfloat16, generator=g)
    history[:, :3] = torch.stack((tokens % 256, tokens // 256, tokens // 65536), 1) / 256
    case.histories = {"req": [history]}
    arranged = torch.zeros(count + 128, 576, dtype=torch.bfloat16)
    physical = case.batch.table[0, tokens[:count] // 128] * 128 + tokens[:count] % 128
    arranged[physical] = history[selected]
    case.caches = {"layer": tuple(x.contiguous() for x in arranged.split((512, 64), 1))}
    case.queries = [torch.zeros(1, 2, 576, dtype=torch.bfloat16)]
    output = history[:, :512].float().mean(0).expand(1, 2, -1).clone()
    result = (raw, slots, [output], torch.tensor([count]))
    case.verify(result)
    output[0, 0, 0] += 1
    with pytest.raises(AssertionError):
        case.verify(result)
    output[0, 0, 0] -= 1
    case.caches["layer"][1][physical[-1], 4] += 3
    with pytest.raises(AssertionError):
        case.verify(result)
    case.caches["layer"][1][physical[-1], 4] = history[selected[-1], 516]
    slots[0, 0] = -1
    with pytest.raises(AssertionError):
        case.verify(result)
    slots[0, 0] = 0
    if world > 1:
        counts[0, 0] -= 1
        with pytest.raises(AssertionError):
            case.verify(result)
        counts[0, 0] += 1
        # Preserve every selected ID but make it invisible to sentinel-based attention.
        slots[0, 0], slots[0, count] = -1, 0
        with pytest.raises(AssertionError, match="contiguous"):
            case.verify(result)
        slots[0, 0], slots[0, count] = 0, -1
        case.batch.inverse.fill_(0)
        with pytest.raises(AssertionError):
            case.verify(result)


@pytest.mark.engine
@pytest.mark.parametrize(
    "world,rank,layout", [(1, 0, "replicated"), (8, 0, "request"), (8, 7, "request")]
)
@pytest.mark.parametrize("packet", ["auto", "full"])
def test_benchmark_stages_live_tail_empty_owners_and_reorders(
    bench, monkeypatch, world, rank, layout, packet
):
    from lmcache import c_ops
    from lmcache.v1.memory_management import TensorMemoryAllocator
    from lmcache.v1.npu_connector import sparse_graph

    from falcon_sparse.backends.ascend import pipeline

    stream = object()
    monkeypatch.setattr(
        torch,
        "npu",
        NS(
            synchronize=lambda: None,
            current_stream=lambda: stream,
            Event=lambda: NS(record=lambda s: None, query=lambda: True, synchronize=lambda: None),
        ),
        raising=False,
    )
    monkeypatch.setattr(sparse_graph, "prepare_sparse_direct_destination_state", lambda *args: None)
    monkeypatch.setattr(c_ops, "get_device_ptr", lambda ptr, size: ptr, raising=False)
    monkeypatch.setattr(pipeline, "Pipeline", lambda *args: None)
    owners = []
    allocator = TensorMemoryAllocator(torch.zeros(16 << 20, dtype=torch.uint8))
    case = bench.Case(
        NS(history=4099, requests=2, layers=1, rows=2, owner_packet=packet, free_slot_first=False),
        world,
        rank,
        layout,
        torch.device("cpu"),
        allocator,
        owners,
    )
    raw = case.empty_shard_packet()
    if world > 1:
        assert raw.shape == (world * len(case.batch.owner.take), 1, bench.TOPK)
        assert raw[0].unique().numel() == bench.TOPK and raw.max() < case.h
        assert not ((raw // 128) % world == world - 1).any()
    else:
        assert raw is None
    pointers = case.states
    for frame in (0, 1, 0):
        case.stage(frame)
        assert pointers == case.states
        k = case.index
        if layout == "request":
            assert k.slot_mapping.ge(0).sum() == (2 if rank == 0 else 0)
            assert k.actual_seq_lengths_key.sum() == (4101 if rank == 0 else 0)
            assert k.actual_seq_lengths_query[-1] == (2 if packet == "auto" else 4)
        for i, req in enumerate(case.order):
            transfer = case.batch.transfers[0]
            assert transfer.valid_tokens[i].item() == case.h
            assert transfer.ptrs[0, i * 5] == case.sources[req].layers[0].chunk_ptrs_npu[0]
            if rank == 0:
                row = case.runtime.worker.tables.rows[req][0]
                block = row.live[4099 // (128 * world)]
                expected = case.histories[req][0][4099:4101]
                stored = torch.cat(
                    [plane[block, 3:5, 0] for plane in case.caches[case.g.main[0]]], 1
                )
                torch.testing.assert_close(stored, expected, rtol=0, atol=0)
    case.close()
    for owner in owners:
        owner.ref_count_down()
    assert allocator.total_allocated_size == 0
