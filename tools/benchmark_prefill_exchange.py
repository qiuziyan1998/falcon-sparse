#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Compare TP SFA with query exchange, including both HCCL directions.

Run with torchrun --standalone --nproc-per-node=4 tools/benchmark_prefill_exchange.py.
Each --case item is a comma-separated list of query_count:visible_kv_count pairs.
"""

import argparse
import json
import os
import statistics
import time
from itertools import accumulate
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from vllm_ascend.utils import enable_custom_op

from falcon_sparse.backends.ascend.prefill import PrefillExchange
from falcon_sparse.config import BLOCK, TOPK


def measure(run, trials, iterations):
    run()
    run()
    times = []
    for _ in range(trials):
        dist.barrier()
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            run()
        torch.npu.synchronize()
        times.append((time.perf_counter() - start) * 1e3 / iterations)
    slowest = torch.tensor(times, device="npu")
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    return statistics.median(slowest.tolist())


def benchmark(args, case):
    rank, tp = dist.get_rank(), dist.get_world_size()
    group = SimpleNamespace(device_group=dist.group.WORLD, rank_in_group=rank, world_size=tp)
    rows = [tuple(map(int, entry.split(":"))) for entry in case.split(",")]
    if any(not 0 < q <= k for q, k in rows):
        raise ValueError("Each request needs 0 < queries <= keys")
    count = sum(q for q, _ in rows)
    ends = torch.tensor(list(accumulate(q for q, _ in rows)), device="npu", dtype=torch.int32)
    lengths = torch.tensor([k for _, k in rows], device="npu", dtype=torch.int32)
    pages = (max(k for _, k in rows) + BLOCK - 1) // BLOCK
    generator = torch.Generator().manual_seed(203)
    table = torch.randperm(len(rows) * pages, generator=generator, dtype=torch.int32)
    table = table.view(len(rows), pages).npu()
    kw = dict(device="npu", dtype=torch.bfloat16)
    torch.npu.manual_seed(100 + rank)
    key = torch.randn(len(rows) * pages, BLOCK, 1, 512, **kw) * 0.12
    rope = torch.randn(len(rows) * pages, BLOCK, 1, 64, **kw) * 0.12
    dist.broadcast(key, 0)
    dist.broadcast(rope, 0)
    q = torch.randn(count, 64 // tp, 512, **kw)
    pe = torch.randn(count, 64 // tp, 64, **kw)
    # Both variants receive identical model-order IDs, including causal -1 tails.
    ids = []
    for n, k in rows:
        visible = torch.arange(k - n + 1, k + 1, dtype=torch.int32)[:, None]
        offsets = torch.randperm(TOPK, generator=generator, dtype=torch.int32)
        selected = (visible - TOPK).clamp_min(0) + offsets
        short = min(n, max(0, TOPK - 1 - (k - n)))
        valid = torch.arange(TOPK, dtype=torch.int32)
        selected[:short] = torch.where(valid < visible[:short], valid, -1)
        ids.append(selected)
    ids = torch.cat(ids).view(count, 1, TOPK).npu()
    plan = PrefillExchange(group, count, ends, lengths)

    def attention(x, y, indices, query_ends, kv_lengths):
        result = torch.ops._C_ascend.npu_sparse_flash_attention(
            query=x,
            key=key,
            value=key,
            sparse_indices=indices,
            scale_value=1 / 24,
            sparse_block_size=1,
            block_table=table,
            actual_seq_lengths_query=query_ends,
            actual_seq_lengths_kv=kv_lengths,
            query_rope=y,
            key_rope=rope,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
        )
        return result[0] if isinstance(result, tuple) else result

    def original():
        return attention(q, pe, ids, ends, lengths)

    def exchanged():
        out = attention(
            plan.queries(q), plan.queries(pe), plan.indices(ids), plan.ends, plan.lengths
        )
        return plan.restore(out)

    reference = original()
    result = exchanged()
    mismatch = (reference != result).sum().int().reshape(1)
    dist.all_reduce(mismatch)
    if mismatch.item():
        raise AssertionError(f"{case}: {mismatch.item()} mismatched outputs across TP ranks")
    del reference, result
    baseline = measure(original, args.trials, args.iterations)
    parallel = measure(exchanged, args.trials, args.iterations)
    if rank == 0:
        print(
            json.dumps(
                dict(
                    case=case,
                    tp=tp,
                    baseline_ms=baseline,
                    exchange_ms=parallel,
                    speedup=baseline / parallel,
                    exact=True,
                )
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    # CANN reads the vendor tiling paths on first device initialization.
    if not enable_custom_op():
        raise RuntimeError("Missing Ascend sparse attention kernels")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() not in (2, 4, 8) or min(args.trials, args.iterations) < 1:
            parser.error("Use TP2/4/8 and positive trials and iterations")
        for case in args.case or [
            "16384:16384",
            "13616:30000",
            "16384:65536",
            "2121:6421,6070:9000",
        ]:
            benchmark(args, case)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
