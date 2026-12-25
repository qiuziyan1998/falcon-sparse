# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Native sorted-membership planner adapted from Falcon-Infer e4ba7b3ac."""

from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path

import torch

from falcon_sparse.config import BLOCK
from falcon_sparse.config import TOPK as INDEX_TOPK

RESIDENT_COUNT_CACHELINE_INTS = 16
RESIDENT_GENERATION_CACHELINE_LONGS = 8
MAX_RESIDENT_SHARDS = 8
DEFAULT_RESIDENT_SHARDS_PER_ROW = 4
MAX_RESIDENT_SHARDS_PER_ROW = 4


@lru_cache(maxsize=1)
def load_kernels():
    lib = Path(__file__).resolve().parents[2] / "_native" / "libfalcon_sparse_ops.so"
    if not lib.is_file():
        raise RuntimeError(
            f"Missing {lib}. Run bash tools/build_kernels.sh SOC_VERSION before starting D."
        )
    torch.ops.load_library(str(lib))
    # Keep the Library alive for the entire lifetime of the loaded kernels.
    return _meta_kernels()


def _meta_kernels():
    """Both stages alias an existing counts output. No fake device writes."""

    def union(*args):
        return args[5]

    def plan(*args):
        return args[16]

    lib = torch.library.Library("falcon_sparse", "IMPL", "Meta")
    for stage, fn in (("union", union), ("plan", plan)):
        variants = ("membership", "dcp", "dcp_owner")
        if stage == "plan":
            variants += ("dcp_free", "dcp_owner_free")
        for variant in variants:
            name = f"npu_dsa_resident_{variant}_{stage}_"
            getattr(torch.ops.falcon_sparse, name)
            lib.impl(name, fn)
    return lib


def resident_shard_count(
    mtp: int,
    shards_per_row: int = DEFAULT_RESIDENT_SHARDS_PER_ROW,
) -> int:
    """Resolve the request-wide shard count from one row partition setting."""
    if mtp not in (1, 2):
        raise ValueError("sorted resident path supports only one or two query rows")
    if (
        shards_per_row < 1
        or shards_per_row > MAX_RESIDENT_SHARDS_PER_ROW
        or shards_per_row & (shards_per_row - 1)
    ):
        raise ValueError("resident shards_per_row must be a power of two from 1 to 4")
    return mtp * shards_per_row


def _resolve_resident_shard_count(
    mtp: int,
    shard_count: int | None,
) -> int:
    default = resident_shard_count(mtp)
    if shard_count is None:
        return default
    if shard_count < 1 or shard_count > MAX_RESIDENT_SHARDS or shard_count & (shard_count - 1):
        raise ValueError("resident shard count must be a power of two from 1 to 8")
    return shard_count


@dataclass
class SortedResidentState:
    """Single-copy sorted ``(token, slot)`` state for graph-safe decode."""

    tokens: torch.Tensor
    slots: torch.Tensor
    counts: torch.Tensor
    generations: torch.Tensor
    dummy_state_base: int


@dataclass
class SortedResidentWorkspace:
    """Every temporary and output used by the sorted resident path."""

    shard_packed: torch.Tensor
    shard_mapping: torch.Tensor
    shard_counts: torch.Tensor
    prior_slots: torch.Tensor
    shard_miss_tokens: torch.Tensor
    shard_miss_positions: torch.Tensor
    shard_evictable_slots: torch.Tensor
    miss_tokens: torch.Tensor
    miss_counts: torch.Tensor
    target_slots: torch.Tensor


def allocate_sorted_resident_state(
    state_capacity: int,
    max_active_requests: int,
    mtp: int,
    *,
    device: torch.device,
    shard_count: int | None = None,
) -> SortedResidentState:
    """Allocate persistent sorted state plus request-private dummy rows."""
    if state_capacity < max_active_requests:
        raise ValueError("state capacity must cover every active request")
    shard_count = _resolve_resident_shard_count(mtp, shard_count)
    scratch_capacity = mtp * INDEX_TOPK
    state_rows = state_capacity + max_active_requests
    return SortedResidentState(
        tokens=torch.empty(
            (state_rows, shard_count, scratch_capacity),
            dtype=torch.int32,
            device=device,
        ),
        slots=torch.empty(
            (state_rows, shard_count, scratch_capacity),
            dtype=torch.int16,
            device=device,
        ),
        counts=torch.zeros(
            (
                state_rows,
                shard_count,
                RESIDENT_COUNT_CACHELINE_INTS,
            ),
            dtype=torch.int32,
            device=device,
        ),
        generations=torch.full(
            (state_rows, RESIDENT_GENERATION_CACHELINE_LONGS),
            -1,
            dtype=torch.int64,
            device=device,
        ),
        dummy_state_base=state_capacity,
    )


def allocate_sorted_resident_workspace(
    request_count: int,
    mtp: int,
    *,
    device: torch.device,
    shard_count: int | None = None,
) -> SortedResidentWorkspace:
    """Allocate fixed-address workspaces for one or two query rows."""
    if request_count <= 0:
        raise ValueError("request count must be positive")
    shard_count = _resolve_resident_shard_count(mtp, shard_count)
    capacity = mtp * INDEX_TOPK
    shard_shape = (request_count, shard_count, capacity)
    count_shape = (
        request_count,
        shard_count,
        RESIDENT_COUNT_CACHELINE_INTS,
    )
    return SortedResidentWorkspace(
        shard_packed=torch.empty(shard_shape, dtype=torch.int32, device=device),
        shard_mapping=torch.empty(shard_shape, dtype=torch.int16, device=device),
        shard_counts=torch.zeros(count_shape, dtype=torch.int32, device=device),
        prior_slots=torch.empty(shard_shape, dtype=torch.int16, device=device),
        shard_miss_tokens=torch.empty(shard_shape, dtype=torch.int32, device=device),
        shard_miss_positions=torch.empty(shard_shape, dtype=torch.int16, device=device),
        shard_evictable_slots=torch.empty(shard_shape, dtype=torch.int16, device=device),
        miss_tokens=torch.empty(
            (request_count, capacity),
            dtype=torch.int32,
            device=device,
        ),
        miss_counts=torch.zeros(
            (request_count, RESIDENT_COUNT_CACHELINE_INTS),
            dtype=torch.int32,
            device=device,
        ),
        target_slots=torch.empty(
            (request_count, capacity),
            dtype=torch.int64,
            device=device,
        ),
    )


@dataclass(frozen=True, slots=True)
class Payload:
    ids: torch.Tensor
    misses: torch.Tensor
    counts: torch.Tensor
    slots: torch.Tensor

    def copy_to(self, transfer):
        transfer.load(self.misses, self.counts, self.slots)


class Planner:
    """One persistent history per index-producing layer and a shared workspace."""

    def __init__(self, capacity, width, world, rank, device, *, free_slot_first=False):
        load_kernels()
        ops = torch.ops.falcon_sparse
        suffix = "_free" if free_slot_first else ""
        self.direct = (
            (ops.npu_dsa_resident_dcp_union_, getattr(ops, f"npu_dsa_resident_dcp{suffix}_plan_"))
            if world > 1
            else (ops.npu_dsa_resident_membership_union_, ops.npu_dsa_resident_membership_plan_)
        )
        self.owned = (
            ops.npu_dsa_resident_dcp_owner_union_,
            getattr(ops, f"npu_dsa_resident_dcp_owner{suffix}_plan_"),
        )
        self.width = width
        self.world = world
        self.rank = rank
        self.capacity = capacity
        self.device = device
        self.workspace = allocate_sorted_resident_workspace(capacity, width, device=device)
        self.counts = (
            torch.empty((capacity * width, 16), device=device, dtype=torch.int32)
            if world > 1
            else None
        )
        self._views = {}

    def allocate_state(self) -> SortedResidentState:
        """The method owns persistent history, shared only by a producer's followers."""
        return allocate_sorted_resident_state(
            self.capacity, self.capacity, self.width, device=self.device
        )

    def _prefix(self, n):
        if n not in self._views:
            if not 0 < n <= self.workspace.miss_counts.shape[0]:
                raise ValueError("Invalid resident request count")
            self._views[n] = SortedResidentWorkspace(
                *(getattr(self.workspace, f.name)[:n] for f in fields(self.workspace))
            )
        return self._views[n]

    def run(self, state, topk, batch, *, packet=None, published=None):
        """Partition, intersect, assign slots and remap. Source IDs stay global."""
        requests = batch.states.numel()
        w = self._prefix(requests)
        union, plan = self.direct if packet is None else self.owned
        extra = finish = ()
        if self.world > 1:
            extra = (self.world, self.rank)
            finish = (True, batch.origins, self.counts[: topk.shape[0]], *extra)
        if packet is not None:
            if self.world == 1:
                raise ValueError("An owner packet requires DCP")
            extra += (
                packet,
                batch.inverse,
                batch.lanes,
                batch.positions,
                published,
                batch.positions.numel(),
                False,
            )
            finish += (packet,)
        history = (
            batch.states,
            batch.epochs,
            state.tokens,
            state.slots,
            state.counts,
            state.generations,
            w.prior_slots,
            w.shard_miss_tokens,
            w.shard_miss_positions,
            w.shard_evictable_slots,
        )
        union(
            topk,
            batch.boundary,
            batch.requests,
            w.shard_packed,
            w.shard_mapping,
            w.shard_counts,
            *history,
            self.width,
            state.dummy_state_base,
            *extra,
        )
        plan(
            topk,
            w.shard_packed,
            w.shard_mapping,
            w.shard_counts,
            batch.table,
            *history,
            w.miss_tokens,
            w.miss_counts,
            w.target_slots,
            BLOCK,
            state.dummy_state_base,
            *finish,
        )
        return Payload(topk, w.miss_tokens, w.miss_counts[:, 0], w.target_slots)
