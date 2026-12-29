# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Exercise Falcon's decode graph on real Ascend cards, independently of model weights.

Run in a fresh process for each topology. The oracle reads the original BF16
history, never the planner's miss list. This is a four-layer attention benchmark,
excluding model projections, MoE, sampling, transport setup and host staging.
"""

import argparse
import gc
import json
import os
import time
from dataclasses import dataclass, replace
from itertools import product
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch.distributed as dist

from falcon_sparse.backends.ascend.memory import allocate_views
from falcon_sparse.config import BLOCK, TOPK, Geometry, Options
from falcon_sparse.core.allocator import Pool
from falcon_sparse.core.policy import admit, ceil_div
from falcon_sparse.integration.vllm_ascend.runtime import Runtime
from falcon_sparse.runtime.tables import Change, WorkerTables

CHUNK = 1024
DIM = 576
SCALE = 1 / DIM**0.5


def local_length(length, world, rank):
    stripes, tail = divmod(length, world * BLOCK)
    return stripes * BLOCK + min(max(tail - rank * BLOCK, 0), BLOCK)


@dataclass
class Local:
    seq_lens: torch.Tensor
    block_table: torch.Tensor | None = None


def source_for(req, histories, allocator, owners, device, retired):
    from lmcache import c_ops
    from lmcache.v1.device_connector.sparse import build_prepared_sparse_source
    from lmcache.v1.npu_connector.sparse_graph import prepare_source_pointer_pairs
    from lmcache.v1.shared_cpu_cache import LocalLeaseHandle

    tensors, pointers = [], []
    sizes = tuple(len(piece) for piece in histories[0].split(CHUNK))
    for history in histories:
        data = []
        ptrs = []
        for chunk in history.split(CHUNK):
            allocation = allocator.allocate(torch.Size([chunk.numel()]), chunk.dtype)
            if allocation is None:
                raise MemoryError("Increase the probe's pinned CPU pool")
            owners.append(allocation)
            dst = allocation.tensor
            assert dst is not None
            dst[: len(chunk) * 512].view(-1, 512).copy_(chunk[:, :512])
            dst[len(chunk) * 512 :].view(-1, 64).copy_(chunk[:, 512:])
            ptr = int(c_ops.get_device_ptr(dst.data_ptr(), dst.numel() * dst.element_size()))
            if ptr <= 0:
                raise RuntimeError("Falcon-KV host allocation has no device address")
            ptrs.append(ptr)
            data.append(dst)
        tensors.append(data)
        pointers.append(torch.tensor(ptrs, dtype=torch.long, device=device))
    lease = LocalLeaseHandle(
        lease_id=req, mapping=allocator, retire=lambda key, proof: retired.append((key, proof))
    )
    src = build_prepared_sparse_source(
        tensors,
        pointers,
        num_layers=len(histories),
        total_tokens=sum(sizes),
        chunk_token_counts=sizes,
        expected_pointer_device=device,
        chunk_size=CHUNK,
        owner_lease=lease,
    )
    if src is None:
        raise RuntimeError("Falcon-KV could not seal the benchmark source")
    lease.mark_imported()
    prepare_source_pointer_pairs(src, CHUNK, 1024)
    return src


class Case:
    def __init__(self, args, world, rank, layout, device, allocator, owners, factor=1):
        self.rank, self.world, self.device = rank, world, device
        self.n, self.h, self.width = args.requests, args.history, args.rows
        self.t = self.width * self.n
        names = tuple(f"model.layers.{i}.self_attn.attn" for i in range(args.layers))
        key = Geometry.sibling(names[0])
        self.g = Geometry(
            Options("decode", world, self.width - 1, layout, free_slot_first=args.free_slot_first),
            names,
            (key,),
            frozenset([key]),
            alignment=2 << 20 if getattr(args, "compare_bundles", False) else 0,
        )
        end = self.h + self.width
        index_pages = self.g.layout(1).indexer_blocks_per_bundle
        parents = self.n * (
            self.g.options.scratch
            + ceil_div(end, BLOCK * world)
            + ceil_div(end, index_pages * BLOCK)
            + 2
        )
        if factor != 1:
            budget = self.g.bytes_required(parents)
            self.g = replace(self.g, options=replace(self.g.options, indexer_bundle_factor=factor))
            parents = self.g.capacity(budget)
        pool = Pool(self.g, parents)
        self.caches = allocate_views(self.g, parents, device)
        self.runtime = Runtime(self.g, end, self.n, self.t, rank, device)
        self.ids = [f"r{i}" for i in range(self.n)]
        self.retired = []
        self.histories = {}
        self.sources = {}
        worker = NS(
            rank=rank, tables=WorkerTables(rank, 1), sources=self.sources, api=NS(chunk=CHUNK)
        )
        self.runtime.attach(NS(geometry=self.g, usable_parents=parents), self.caches, worker)
        if self.g.options.sharded and args.owner_packet == "auto":
            capacity = ceil_div(self.n, world)
            self.runtime.staging.owner_buckets[self.n, self.t] = (capacity, capacity * self.width)
        generator = torch.Generator().manual_seed(43)
        offer = admit(self.g.options, self.h + 1, self.h)
        for req in self.ids:
            with pool.reserve(req, offer, pool.demand(offer, end), end) as allocation:
                assert allocation is not None
                worker.tables.apply(Change(req, 0, pool.tables(allocation), self.h))
            row = worker.tables.rows[req][0]
            history = [
                torch.randn(end, DIM, generator=generator, dtype=torch.bfloat16) for _ in names
            ]
            # Membership assembly may permute the selected tokens. Embed a
            # lossless base-256 ID in BF16 to validate both planes by identity.
            token = torch.arange(end)
            for values in history:
                for i in range(3):
                    values[:, i] = ((token >> (8 * i)) & 255).float() / 256
            self.histories[req] = history
            self.sources[req] = source_for(
                req,
                [values[: self.h] for values in history],
                allocator,
                owners,
                device,
                self.retired,
            )
            # Current tokens have already been written by the model and must
            # survive all transfers into this request's private scratch.
            for pos in range(self.h, end):
                page, offset = divmod(pos, BLOCK)
                if page % world == rank:
                    dest = row.live[page // world]
                    assert dest > 0
                    for name, values in zip(names, history, strict=True):
                        for tensor, src in zip(
                            self.caches[name], values[pos].split([512, 64]), strict=True
                        ):
                            tensor[dest, offset, 0].copy_(src)
            # All ranks generate identical input data. Only owners write G1.
            shape = (ceil_div(end, BLOCK), BLOCK, 1)
            keys = torch.randint(-64, 65, (*shape, 128), generator=generator, dtype=torch.int8)
            scales = (torch.rand(*shape, 1, generator=generator) * 0.009 + 0.002).half()
            if row.index:
                pages = torch.tensor(row.index, device=device, dtype=torch.long)
                for plane, values in zip(self.caches[key], (keys, scales), strict=True):
                    plane.index_copy_(0, pages, values.to(device))
        self.reserved_bytes = self.g.bytes_required(parents)
        self.usage = pool.usage
        self.ends = torch.arange(
            self.width, self.t + 1, self.width, device=device, dtype=torch.int32
        )
        self.lengths = torch.full((self.n,), end, dtype=torch.int32, device=device)
        self.positions = torch.arange(self.h, end, dtype=torch.long, device=device).repeat(self.n)
        self.local = torch.full_like(self.lengths, local_length(end, world, rank))
        self.weights = torch.rand(self.t, 64, generator=generator).half().to(device)
        self.scales = torch.full((self.t, 64), 0.01, dtype=torch.float16, device=device)
        self.frames = [
            torch.randint(-64, 65, (self.t, 64, 128), generator=generator, dtype=torch.int8).to(
                device
            )
            for _ in range(3)
        ]
        self.index_query = self.frames[0].clone()
        self.publication = torch.full((self.t, TOPK), -1, dtype=torch.int32, device=device)
        heads = 64 // world
        self.queries = [
            torch.randn(self.t, 64, DIM, generator=generator, dtype=torch.bfloat16)[
                :, rank * heads : (rank + 1) * heads
            ]
            .contiguous()
            .to(device)
            for _ in names
        ]
        self.stage(0)

    def stage(self, frame):
        self.order = self.ids if frame % 2 == 0 else self.ids[::-1]
        self.index_query.copy_(self.frames[frame % len(self.frames)])
        self.runtime.inputs = NS(
            req_ids=self.order,
            num_reqs=self.n,
            idx_mapping_np=np.asarray([self.ids.index(req) for req in self.order]),
            query_start_loc_np=np.arange(0, self.t + 1, self.width, dtype=np.int32),
        )
        base = NS(
            seq_lens=self.lengths,
            positions=self.positions,
            num_input_tokens=self.t,
            dcp_context=Local(self.local),
        )
        ix = NS(
            cos=self.positions,
            sin=self.positions,
            actual_seq_lengths_key=self.lengths,
            actual_seq_lengths_query=self.ends,
        )
        metadata = dict.fromkeys(self.g.main, base) | dict.fromkeys(self.g.index, ix)
        self.runtime.prepare(metadata)
        self.attn = metadata[self.g.main[0]]
        self.batch = self.attn.falcon_batch
        self.index = metadata[self.g.index[0]]
        self.states = (
            self.batch.states.data_ptr(),
            self.batch.table.data_ptr(),
            self.index.block_table.data_ptr(),
        )

    def select(self):
        import torch_npu

        owner = self.batch.owner

        def take(x):
            return x if owner is None else x.index_select(0, owner.take)

        key, scale = self.caches[self.g.index[0]]
        local = torch_npu.npu_quant_lightning_indexer(
            query=take(self.index_query),
            key=key,
            weights=take(self.weights),
            query_dequant_scale=take(self.scales),
            key_dequant_scale=scale.squeeze(2),
            actual_seq_lengths_query=self.index.actual_seq_lengths_query,
            actual_seq_lengths_key=self.index.actual_seq_lengths_key,
            block_table=self.index.block_table,
            query_quant_mode=0,
            key_quant_mode=0,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=TOPK,
            sparse_mode=3,
            pre_tokens=2**63 - 1,
            next_tokens=2**63 - 1,
        ).view(-1, 1, TOPK)
        if owner is None:
            self.publication.copy_(local[:, 0])
            return local
        assert len(local) == len(owner.take)
        gathered = local.new_empty((self.world * len(local), 1, TOPK))
        dist.all_gather_into_tensor(gathered, local.contiguous())
        return gathered

    def empty_shard_packet(self):
        # Leave the last attention rank with zero selected keys. This also
        # exercises a zero *indexer* owner when requests < world.
        if self.world == 1 or self.h - local_length(self.h, self.world, self.world - 1) < TOPK:
            return None
        ids = torch.arange(2 * TOPK, dtype=torch.int32)
        ids = ids[ids // BLOCK % self.world != self.world - 1][:TOPK]
        rows = self.world * len(self.batch.owner.take) if self.batch.owner else self.t
        return ids.to(self.device).expand(rows, 1, -1).contiguous()

    def forward(self, raw=None):
        from vllm_ascend.ops.triton.dcp.dcp_a2a import dcp_a2a_fused_combine
        from vllm_ascend.ops.triton.query_gather_prep import prep_query_head_major

        pipeline = self.runtime.pipeline
        outputs = []
        for i, name in enumerate(self.g.main):
            q, pe = self.queries[i].split([512, 64], dim=-1)
            if self.world > 1:
                packet = prep_query_head_major(q, pe)
                gathered = packet.new_empty((64, self.t, DIM))
                handle = dist.all_gather_into_tensor(gathered, packet, async_op=True)
            pipeline.enter(name)
            if i == 0:
                if raw is None:
                    raw = self.select()
                elif self.batch.owner is None:
                    self.publication.copy_(raw[:, 0])
            planned = pipeline.retrieve(name, raw, self.batch, self.publication)
            pipeline.prefetch(name, self.batch)
            if self.world > 1:
                handle.wait()
                q, pe = gathered.transpose(0, 1).split([512, 64], dim=-1)
            kv, rope = self.caches[name]
            output, maximum, total = torch.ops._C_ascend.npu_sparse_flash_attention(
                query=q,
                key=kv,
                value=kv,
                sparse_indices=planned,
                scale_value=SCALE,
                sparse_block_size=1,
                block_table=self.batch.table,
                actual_seq_lengths_query=self.ends,
                actual_seq_lengths_kv=self.attn.dcp_context.seq_lens
                if self.world > 1
                else self.lengths,
                query_rope=pe,
                key_rope=rope,
                layout_query="TND",
                layout_kv="PA_BSND",
                sparse_mode=0 if self.world > 1 else 3,
                attention_mode=2,
                return_softmax_lse=self.world > 1,
            )
            if self.world > 1:
                output = dcp_a2a_fused_combine(
                    output,
                    maximum.permute(1, 0, 2).reshape(self.t, -1, 1),
                    self.world,
                    1,
                    dist.group.WORLD,
                    softmax_sum=total.permute(1, 0, 2).reshape(self.t, -1, 1),
                )
            outputs.append(output)
        return raw, planned, outputs, self.batch.payload.counts

    def verify(self, result):
        raw, planned, outputs, misses = result
        expected_ids = raw.cpu().view(-1, TOPK)
        if self.batch.owner:
            expected_ids = expected_ids[self.batch.inverse.cpu()]
        torch.testing.assert_close(self.publication.cpu(), expected_ids, rtol=0, atol=0)
        slots = planned.cpu().view(self.t, TOPK)
        if self.world > 1:
            # Native SFA stops at -1. A hole can silently discard every later ID.
            n = self.runtime.pipeline.planner.counts[: self.t, 0].cpu().long()
            assert torch.equal(n, (slots >= 0).sum(1))
            tail = torch.arange(TOPK) >= n[:, None]
            assert (slots[tail] == -1).all(), "Expected one contiguous valid prefix per DCP row"
        counts = misses.cpu()
        table = self.batch.table.cpu()
        assert counts.ge(0).all() and counts.le(TOPK * self.width).all()
        for layer, name in enumerate(self.g.main):
            actual = outputs[layer].cpu().float()
            q = self.queries[layer].cpu().float()
            for j in range(self.t):
                r, pos = divmod(j, self.width)
                history = self.histories[self.order[r]][layer]
                ids = expected_ids[j].long()
                ids = ids[(ids >= 0) & (ids <= self.h + pos)]
                assert ids.numel() == TOPK and ids.unique().numel() == TOPK
                selected = ids[ids // BLOCK % self.world == self.rank]
                addresses = slots[j][slots[j] >= 0].long()
                assert addresses.numel() == selected.numel()
                physical = table[r, addresses // BLOCK].long()
                assert physical.gt(0).all()
                idx = (physical * BLOCK + addresses % BLOCK).to(self.device)
                picked = torch.cat(
                    [
                        plane.view(-1, plane.shape[-1]).index_select(0, idx).cpu()
                        for plane in self.caches[name]
                    ],
                    dim=-1,
                )
                digits = (picked[:, :3].float() * 256).long()
                decoded = digits[:, 0] + 256 * digits[:, 1] + 65536 * digits[:, 2]
                torch.testing.assert_close(
                    decoded.sort().values, selected.sort().values, rtol=0, atol=0
                )
                torch.testing.assert_close(picked, history[decoded], rtol=0, atol=0)
                keys = history[ids].float()
                reference = torch.softmax((q[j] @ keys.T) * SCALE, dim=-1) @ keys[:, :512]
                torch.testing.assert_close(actual[j], reference, rtol=0.05, atol=0.008)
        return expected_ids.clone()

    def close(self):
        torch.npu.synchronize()
        self.runtime.close()
        for source in self.sources.values():
            source.owner_lease.release("fenced")
        assert sorted(self.retired) == sorted((k, "fenced") for k in self.ids)


@torch.inference_mode()
def run_case(args, world, rank, layout, device, factor=1):
    from lmcache.v1.memory_management import PinMemoryAllocator

    size = args.history * DIM * 2 * args.layers * args.requests
    allocator = PinMemoryAllocator(size + max(8 << 20, size // 8))
    owners = []
    case = graph = output = None
    try:
        case = Case(args, world, rank, layout, device, allocator, owners, factor)
        captured = case.states
        packet = case.empty_shard_packet()
        if packet is not None:
            case.verify(case.forward(packet))
        for i in range(3):
            case.stage(i)
            case.verify(case.forward())
        torch.npu.synchronize()
        if not args.eager:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = case.forward()
        patterns = []
        for i in (0, 1, 2, 0, 0):
            case.stage(i)
            assert case.states == captured
            if graph is not None:
                graph.replay()
            else:
                output = case.forward()
            # Take independent snapshots before a replay overwrites these buffers.
            raw, ids, attention, misses = output
            observed = [x.cpu() for x in attention]
            patterns.append((case.verify((raw, ids, observed, misses)), observed))
        assert torch.equal(patterns[0][0], patterns[-1][0])
        assert not torch.equal(patterns[0][0], patterns[1][0])
        assert not output[-1].cpu().any(), "Identical replay should have zero misses"

        if world > 1:
            dist.barrier()
        torch.npu.synchronize()
        start = time.perf_counter()
        for i in range(args.steps):
            case.index_query.copy_(case.frames[i % 3])
            if graph is not None:
                graph.replay()
            else:
                case.forward()
        torch.npu.synchronize()
        microseconds = (time.perf_counter() - start) * 1e6 / args.steps
        elapsed = torch.tensor([microseconds], dtype=torch.float32, device=device)
        if world > 1:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        return patterns, dict(
            status="passed",
            layout=layout,
            indexer_bundle_factor=case.g.factor,
            free_slot_first=args.free_slot_first,
            indexer_rows_per_rank=len(case.batch.owner.take) if case.batch.owner else case.t,
            requests=args.requests,
            steps=args.steps,
            rows=args.rows,
            layers=args.layers,
            history=args.history,
            world=world,
            occupied_fraction=case.usage,
            reserved_bytes_per_rank=case.reserved_bytes,
            mode="eager" if args.eager else "graph",
            slowest_rank_us_per_group=elapsed.item(),
        )
    finally:
        torch.npu.synchronize()
        graph = output = None
        if case is not None:
            case.close()
        for owner in owners:
            owner.ref_count_down()
        allocator.close()
        del case
        gc.collect()


def compare_layouts(current, baseline, *, allow_reordered=False):
    """Keep publication and cache checks exact even when C8 orders close scores differently."""
    reordered = 0
    for (ids, outputs), (ref_ids, reference) in zip(current, baseline, strict=True):
        for value, expected in zip(outputs, reference, strict=True):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
        if not torch.equal(ids, ref_ids):
            torch.testing.assert_close(ids.sort(-1).values, ref_ids.sort(-1).values, rtol=0, atol=0)
            reordered += int((ids != ref_ids).sum())
    if reordered and not allow_reordered:
        raise AssertionError(
            f"Top-K order differs at {reordered} positions. Per-row IDs and attention "
            "outputs match exactly. Use --allow-reordered-topk for a membership comparison."
        )
    return reordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--history", type=int, default=8195)
    parser.add_argument("--rows", type=int, choices=[1, 2], default=2)
    parser.add_argument("--layers", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--layout", choices=["request", "replicated", "both"], default="both")
    parser.add_argument("--owner-packet", choices=["auto", "full"], default="auto")
    parser.add_argument("--free-slot-first", action="store_true")
    parser.add_argument(
        "--compare-bundles",
        action="store_true",
        help="Check identical Top-K and attention results for legacy and grouped C8 storage.",
    )
    parser.add_argument(
        "--allow-reordered-topk",
        action="store_true",
        help="Allow only within-row permutations with exactly equal attention outputs.",
    )
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if (
        world not in (1, 2, 4, 8)
        or args.steps < 1
        or args.requests < 1
        or args.history < args.rows * TOPK
    ):
        parser.error(
            "Use one node, 1/2/4/8 cards, positive requests and steps, history >= rows*2048"
        )
    if args.free_slot_first and world == 1:
        parser.error("--free-slot-first requires multiple ranks")
    if args.layout == "request" and world == 1:
        parser.error("Request sharding requires multiple ranks")
    import torch_npu  # noqa: F401
    from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

    # CANN discovers the vendor tiling libraries during device initialization.
    bootstrap_custom_op_env()
    device = torch.device(f"npu:{rank}")
    torch.npu.set_device(device)
    if not enable_custom_op():
        raise RuntimeError("vLLM-Ascend custom operators are unavailable")
    if world > 1:
        dist.init_process_group("hccl")
        if dist.get_rank() != rank:
            raise RuntimeError("The probe requires a single node")
    try:
        layouts = (
            (["replicated", "request"] if world > 1 else ["replicated"])
            if args.layout == "both"
            else [args.layout]
        )
        baseline = None
        results = []
        factors = (1, "auto") if args.compare_bundles else (1,)
        for layout, factor in product(layouts, factors):
            values, report = run_case(args, world, rank, layout, device, factor)
            if baseline is not None:
                report["topk_order_differences"] = compare_layouts(
                    values, baseline, allow_reordered=args.allow_reordered_topk
                )
            else:
                baseline = values
            results.append(report)
        if world > 1:
            dist.barrier()
        if rank == 0:
            for report in results:
                print(json.dumps(report), flush=True)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
