# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Device row transforms. No input-dependent host reads or output shapes."""

from vllm.triton_utils import tl, triton
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["rows"])
def _store(slots, keys, scales, cache, scale_cache, rows, DIM: tl.constexpr):
    col = tl.arange(0, DIM)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        slot = tl.load(slots + row).to(tl.int64)
        if slot >= 0:
            tl.store(cache + slot * DIM + col, tl.load(keys + row * DIM + col))
            if scales is not None:
                tl.store(scale_cache + slot, tl.load(scales + row))


def store_keys(slots, keys, scales, cache):
    """Only valid owners may write, including the optional C8 scale."""
    n = slots.numel()
    if not n:
        return
    if (
        keys.numel() != n * 128
        or not slots.is_contiguous()
        or any(not t.is_contiguous() for t in cache)
        or (scales is not None and (len(cache) != 2 or scales.numel() != n))
    ):
        raise ValueError("Unexpected Falcon indexer store geometry")
    init_device_properties_triton()
    _store[(min(n, get_vectorcore_num()),)](
        slots,
        keys.contiguous(),
        scales.contiguous() if scales is not None else None,
        cache[0],
        cache[1] if scales is not None else None,
        n,
        128,
    )


@triton.jit(do_not_specialize=["rows", "tokens"])
def _pack_queries(
    raw,
    positions,
    model_requests,
    frontiers,
    packed,
    ids,
    requests,
    boundary,
    inverse,
    rows,
    tokens,
    K: tl.constexpr,
    TILE: tl.constexpr,
):
    # Rectangular resident inputs, including a missing draft and TND padding.
    offsets = tl.arange(0, TILE)
    for work in range(tl.program_id(0), rows * (K // TILE), tl.num_programs(0)):
        lane = work // (K // TILE)
        tile = work % (K // TILE)
        row = tl.load(packed + lane)
        valid = (row >= 0) & (row < tokens)
        index = tl.where(valid, row, 0)
        src = index if inverse is None else tl.load(inverse + index)
        position = tl.load(positions + index)
        col = tile * TILE + offsets
        token = tl.load(raw + tl.maximum(src, 0) * K + col)
        keep = valid & (src >= 0) & (token >= 0) & (token <= position)
        tl.store(ids + lane * K + col, tl.where(keep, token, -1))
        if tile == 0:
            tl.store(requests + lane, tl.where(valid, tl.load(model_requests + index), -1))
            tl.store(boundary + lane, tl.where(valid, tl.load(frontiers + index), 0))


def pack_queries(raw, batch, ids, requests, boundary):
    rows = ids.shape[0]
    init_device_properties_triton()
    _pack_queries[(min(rows * 8, get_vectorcore_num()),)](
        raw,
        batch.positions,
        batch.requests,
        batch.boundary,
        batch.packed,
        ids,
        requests,
        boundary,
        batch.inverse if batch.owner else None,
        rows,
        batch.positions.numel(),
        2048,
        256,
    )


@triton.jit(do_not_specialize=["tokens"])
def _finish_rows(
    raw,
    planned,
    restore,
    positions,
    inverse,
    out,
    tokens,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    LONG: tl.constexpr,
    K: tl.constexpr,
):
    col = tl.arange(0, K)
    for row in range(tl.program_id(0), tokens, tl.num_programs(0)):
        lane = tl.load(restore + row)
        if (lane == -1) & LONG:
            src = row if inverse is None else tl.load(inverse + row)
            token = tl.load(raw + tl.maximum(src, 0) * K + col)
            stop = tl.load(positions + row)
            stripe = token // 128
            valid = (src >= 0) & (token >= 0) & (token <= stop) & (stripe % WORLD == RANK)
            # A dense row in an eager mixed batch needs stripe filtering only.
            prefix = tl.cumsum(valid.to(tl.int32), axis=0)
            count = tl.sum(valid.to(tl.int32), axis=0)
            dst = tl.where(valid, prefix - 1, count + col - prefix)
            local = (stripe // WORLD) * 128 + token % 128
            tl.store(out + row * K + dst, tl.where(valid, local, -1))
        else:
            ids = tl.load(planned + tl.maximum(lane, 0) * K + col)
            tl.store(out + row * K + col, tl.where(lane >= 0, ids, -1))


def finish_rows(raw, batch, planned, world, rank):
    t = batch.positions.numel()
    out = planned.new_empty((t, 1, 2048))
    init_device_properties_triton()
    _finish_rows[(min(t, get_vectorcore_num()),)](
        raw,
        planned,
        batch.restore,
        batch.positions,
        batch.inverse if batch.owner else None,
        out,
        t,
        world,
        rank,
        batch.long,
        2048,
    )
    return out


def register_warmup(geometry, rank):
    """Compile dtype/optional-pointer variants in Ascend's existing startup pass."""
    import torch
    from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
    from vllm_ascend.ops.triton.dcp.dcp_jit import DcpJitKernel

    # Match Ascend's DCP JIT registration. The owners compile the same JIT
    # functions runtime launches and do not execute kernels or collectives.
    def register(kernel, dynamic, *launches):
        owner = DcpJitKernel(kernel, dynamic)
        owner.register_warmup(tuple(owner.key_from_launch(*args) for args in launches))

    i32, i64, i8, bf, f16 = map(
        TritonWarmupTensor, (torch.int32, torch.int64, torch.int8, torch.bfloat16, torch.float16)
    )
    stores = []
    if len(geometry.c8) < len(geometry.index):
        stores.append((i64, bf, None, bf, None, 2, 128))
    if geometry.c8:
        stores.append((i64, i8, f16, i8, f16, 2, 128))
    register(_store, ("rows",), *stores)
    o = geometry.options
    if o.prefill:
        return
    # Short owner batches go directly to the native planner. Pack only
    # mixed/dense long rows for that layout. Bound scalar sizes stay dynamic.
    inverse = i64 if o.sharded else None
    register(
        _pack_queries,
        ("rows", "tokens"),
        (i32, i64, i32, i32, i64, i32, i32, i32, inverse, 2, 2, 2048, 256),
    )
    register(
        _finish_rows,
        ("tokens",),
        *(
            (i32, i32, i64, i64, inverse, i32, 2, o.dcp, rank, long, 2048)
            for long in ((True,) if o.sharded else (False, True))
        ),
    )
