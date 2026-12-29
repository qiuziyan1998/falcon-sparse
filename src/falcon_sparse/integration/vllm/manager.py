# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Bridge Falcon's physical pool to the vLLM 0.34 block-manager API."""

from collections.abc import Iterable
from typing import Any

from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.request import Request, RequestStatus

from falcon_sparse.config import BLOCK
from falcon_sparse.core.allocator import Allocation, Pool
from falcon_sparse.core.policy import MISS, Offer, ceil_div
from falcon_sparse.runtime.tables import Change


class Handles:
    """The engine may return detached blocks after another request resumes."""

    enable_caching = False

    def __init__(self, pool: Pool, hash_block_size: int) -> None:
        self.pool = pool
        self.null_block = KVCacheBlock(0, is_null=True)
        self.hash_block_size = hash_block_size
        self.num_gpu_blocks = pool.capacity + 1
        self.blocks = {0: self.null_block}

    def get_num_free_blocks(self) -> int:
        return min(self.pool.free)

    def get_usage(self) -> float:
        return self.pool.usage

    def free_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        for block in blocks:
            if not block.is_null:
                if self.blocks.pop(block.block_id) is not block:
                    raise RuntimeError("Stale KV cache handle")
                block.ref_cnt = 0
                self.pool.release((block.block_id,))

    def take_events(self) -> list:
        return []

    def reset_prefix_cache(self) -> bool:
        return True


class Coordinator(KVCacheCoordinatorNoPrefixCache):
    """Leave V2's group readers and per-step hooks intact. Allocate both groups together."""

    def __init__(
        self,
        *,
        kv_cache_config,
        scheduler_block_size,
        hash_block_size,
        dcp_world_size,
        enable_caching,
        pcp_world_size,
        **kwargs,
    ):
        if enable_caching or pcp_world_size != 1:
            raise ValueError("Falcon requires prefix caching disabled and PCP=1")
        self.kv_cache_config = kv_cache_config
        self.scheduler_block_size = scheduler_block_size
        self.pool = Pool(kv_cache_config.geometry, kv_cache_config.usable_parents)
        if self.pool.options.dcp != dcp_world_size:
            raise ValueError("Scheduler DCP does not match the Falcon layout")
        # Report the final common allocation, after vLLM reconciles the workers.
        kv_cache_config.log_capacity()
        self.block_pool = Handles(self.pool, hash_block_size)
        self.eagle_group_ids = {
            i for i, g in enumerate(kv_cache_config.kv_cache_groups) if g.is_eagle_group
        }
        self.drop_eagle_group_ids = set()
        self.num_reprefillable_tokens = 0
        self.single_type_managers = tuple(
            FullAttentionManager(
                kv_cache_spec=group.kv_cache_spec,
                block_pool=self.block_pool,
                enable_caching=False,
                kv_cache_group_id=i,
                scheduler_block_size=scheduler_block_size,
                dcp_world_size=dcp_world_size,
            )
            for i, group in enumerate(kv_cache_config.kv_cache_groups)
        )
        self.group_block_sizes = tuple(m.block_size for m in self.single_type_managers)
        self.changes: list[Change] = []
        self.retired: list[tuple[str, int]] = []
        self.offers: dict[str, Offer] = {}

    def get_num_blocks_to_allocate(self, request_id: str, num_tokens: int, **kwargs) -> int:
        # Used by scheduler estimates only. Admission checks the full rank vector.
        a = self.pool.active.get(request_id)
        offer = a.offer if a else self.offers.get(request_id, MISS)
        cost = self.pool.cost(request_id, self.pool.demand(offer, num_tokens))
        owner = self.pool.choose(request_id, cost, 0)
        if owner is None:
            return self.block_pool.get_num_free_blocks() + 1
        extra = max(0, cost.index_pages - self.pool.holes[owner])
        return cost.common + ceil_div(extra, self.pool.layout.indexer_blocks_per_bundle)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self.offers.pop(request_id, None)
        a = self.pool.detach(request_id)
        if a is None:
            return []
        for manager in self.single_type_managers:
            manager.req_to_blocks.pop(request_id, None)
        self.retired.append((request_id, a.epoch))
        # A same-step victim may already have staged append deltas.
        if self.changes:
            self.changes[:] = [c for c in self.changes if c.addresses.epoch != a.epoch]
        return [self.block_pool.blocks[h] for h in a.handles()]

    def free(self, request_id: str) -> None:
        self.block_pool.free_blocks(reversed(self.pop_blocks_for_free(request_id)))

    def publish(self, staged: Allocation, old: Allocation | None, wrap) -> KVCacheBlocks:
        req = staged.request
        table = self.pool.tables(staged, after=old)
        change = Change(req, old.version if old else 0, table, staged.offer.frontier)
        # Publish just the appended columns. A rounded, previously hidden
        # latent page can become visible without a new physical allocation.
        handles = self.block_pool.blocks
        live = staged.live[len(old.live) :] if old else staged.live
        index = staged.index[len(old.index) :] if old else staged.index
        new = (*live, *index) if old else (*staged.scratch, *live, *index)
        additions = {h: KVCacheBlock(h, ref_cnt=1) for h in new if h}
        visible = staged.live[old.width if old else 0 : staged.width]
        delta = (
            [additions[h] if h in additions else handles[h] for h in visible],
            [additions[h] for h in index],
        )
        result = wrap(delta)
        managers = self.single_type_managers
        prior = tuple(m.req_to_blocks.get(req) for m in managers)
        sizes = tuple(len(row) if row is not None else 0 for row in prior)
        try:
            handles.update(additions)
            for m, row, extra in zip(managers, prior, delta, strict=True):
                if row is None:
                    m.req_to_blocks[req] = extra.copy()
                else:
                    row.extend(extra)
            self.changes.append(change)
        except BaseException:
            for h in additions:
                handles.pop(h, None)
            for m, row, size in zip(managers, prior, sizes, strict=True):
                if row is None:
                    m.req_to_blocks.pop(req, None)
                else:
                    del row[size:]
            raise
        return result

    def release_covered(self, req: str, epoch: int, end: int) -> list[KVCacheBlock]:
        """Detach after committed coverage. The engine's reader fence returns the handles."""
        old = self.pool.active.get(req)
        if old is None or old.epoch != epoch:
            return []
        retired = self.pool.retire(req, end)
        if not retired:
            return []
        current = self.pool.active[req]
        lo = max(old.released, 0 if old.scratch else self.pool.options.scratch)
        hi = current.released
        self.single_type_managers[0].req_to_blocks[req][lo:hi] = [self.block_pool.null_block] * (
            hi - lo
        )
        self.changes.append(
            Change(
                req,
                old.version,
                self.pool.tables(current, after=old),
                current.offer.frontier,
                (lo, hi),
            )
        )
        return [self.block_pool.blocks[h] for h in retired]


class FalconKVCacheManager(KVCacheManager):
    coordinator: Coordinator
    replay_lookahead = 0

    def promotion_end(self, request: Request, offer: Offer) -> int:
        # Async loads allocate only the verified extent. Project the first
        # target step, including its padded draft row and drafter lookahead.
        n = request.num_tokens
        pad = self.coordinator.pool.options.spec_tokens if offer.reusable == n - 1 else 0
        return min(self.max_model_len, n + pad + self.replay_lookahead)

    def _create_coordinator(self, **kwargs: Any) -> Coordinator:
        return Coordinator(**kwargs)

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> KVCacheBlocks | None:
        if (
            num_new_computed_tokens
            or num_encoder_tokens
            or (new_computed_blocks is not None and any(new_computed_blocks.blocks))
        ):
            raise ValueError("Falcon received unsupported local prefix or encoder blocks")
        if num_new_tokens == 0 and num_external_computed_tokens == 0:
            raise ValueError("An empty step cannot allocate KV")
        c = self.coordinator
        pool = c.pool
        req = request.request_id
        old = pool.active.get(req)
        offer = old.offer if old else c.offers.get(req, MISS)
        if old is None and offer.reusable != num_external_computed_tokens:
            raise ValueError("Scheduled prefix differs from verified coverage")
        end = min(
            self.max_model_len,
            request.num_computed_tokens
            + num_external_computed_tokens
            + num_new_tokens
            + num_lookahead_tokens,
        )
        if old and end <= len(old.index) * BLOCK and not full_sequence_must_fit:
            return self.empty_kv_cache_blocks
        need = pool.demand(offer, end)
        probe = None
        if delay_cache_blocks and (
            full_sequence_must_fit or offer.reusable == request.num_tokens - 1
        ):
            probe = pool.demand(offer, max(end, self.promotion_end(request, offer)))
        elif full_sequence_must_fit:
            probe = pool.demand(offer, min(self.max_model_len, max(end, request.num_tokens)))
        waiting = request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
        watermark = self.watermark_blocks if waiting and has_scheduled_reqs else 0
        weight = max(request.num_tokens, end) * pool.options.plan.target_rows
        with pool.reserve(
            req,
            offer,
            need,
            weight,
            probe=probe,
            reserved=delay_cache_blocks,
            watermark=watermark + reserved_blocks,
        ) as staged:
            if staged is None:
                return None
            if staged is old:
                return self.empty_kv_cache_blocks
            return c.publish(staged, old, self.create_kv_cache_blocks)
