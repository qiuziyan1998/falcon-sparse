# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Validated, process-independent options for the Falcon 0.34 port."""

from dataclasses import dataclass, field
from itertools import islice
from math import gcd
from typing import Literal

from .core.layout import (
    DSAPairedIndexerBlockLayout,
    DSASharedBlockLayout,
    paired_bank_indexer_block_map,
)
from .core.plan import QueryPlan

BLOCK = 128
TOPK = 2048
ABI = 2
_Backing = tuple[tuple[tuple[str, ...], int], ...]


@dataclass(frozen=True, slots=True)
class Options:
    """Options included in the graph signature, resolved once per engine."""

    role: Literal["prefill", "decode"]
    dcp: int
    spec_tokens: int
    indexer_layout: Literal["request", "replicated"] = "replicated"
    banks: int = 1
    require_prefix: bool = False
    free_slot_first: bool = False
    indexer_bundle_factor: int | Literal["auto"] = 1
    prefill_query_parallel: bool = False
    # Decode-only temporal pool. All DSA layers use one physical bundle and
    # reuse it after the previous layer has completed its attention read.
    shared_layer_pool: bool = False
    plan: QueryPlan = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.role not in ("prefill", "decode") or self.indexer_layout not in (
            "replicated",
            "request",
        ):
            raise ValueError("Invalid Falcon role or indexer layout")
        if self.dcp not in (1, 2, 4, 8) or self.spec_tokens not in (0, 1):
            raise ValueError("Falcon requires DCP 1/2/4/8 and zero or one draft token")
        if type(self.free_slot_first) is not bool or (self.free_slot_first and self.dcp == 1):
            raise ValueError("free_slot_first is a boolean option for DCP decoders")
        factor = self.indexer_bundle_factor
        if factor != "auto" and (type(factor) is not int or factor < 1):
            raise ValueError("indexer_bundle_factor must be a positive integer or 'auto'")
        if self.prefill and factor != 1:
            raise ValueError("indexer_bundle_factor applies only to the decoder")
        if type(self.prefill_query_parallel) is not bool or (
            self.prefill_query_parallel and not self.prefill
        ):
            raise ValueError("prefill_query_parallel is a boolean prefiller option")
        if type(self.shared_layer_pool) is not bool:
            raise ValueError("shared_layer_pool must be boolean")
        if self.prefill:
            if self.dcp != 1 or self.banks != 4 or self.sharded or self.require_prefix:
                raise ValueError("Falcon prefill uses DCP1, four banks and a replicated indexer")
        elif self.banks != 1 or (self.sharded and self.dcp == 1):
            raise ValueError("Request sharding requires DCP>1. Decode has no rotating banks")
        if self.shared_layer_pool and (
            self.prefill or self.indexer_bundle_factor != 1
        ):
            raise ValueError(
                "shared_layer_pool is decode-only and requires indexer_bundle_factor=1"
            )

        plan = QueryPlan.build(self.spec_tokens, TOPK, BLOCK, prefill=self.prefill)
        object.__setattr__(self, "plan", plan)

    @property
    def prefill(self) -> bool:
        return self.role == "prefill"

    @property
    def sharded(self) -> bool:
        return self.indexer_layout == "request"

    @property
    def scratch(self) -> int:
        return self.plan.scratch_pages

    @property
    def signature(self) -> tuple:
        signature = (
            ABI,
            self.role,
            self.dcp,
            self.spec_tokens,
            self.indexer_layout,
            self.banks,
            self.free_slot_first,
        )
        if self.shared_layer_pool:
            signature += ("temporal-layer-pool",)
        if self.indexer_bundle_factor != 1:
            signature += ("grouped-v1", self.indexer_bundle_factor)
        if self.prefill_query_parallel:
            signature += ("prefill-query-parallel",)
        return signature


@dataclass(frozen=True, slots=True)
class Geometry:
    """Layer manifest. The ordered names include any persistent MTP layers."""

    options: Options
    main: tuple[str, ...]
    index: tuple[str, ...]
    c8: frozenset[str]
    draft: frozenset[str] = frozenset()
    alignment: int = 0
    factor: int = field(init=False)
    slot_quantum: int = field(init=False, default=1)
    _backing: _Backing = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            not self.main
            or not self.index
            or len(set(self.main + self.index)) != len(self.main + self.index)
        ):
            raise ValueError("Falcon requires two disjoint, non-empty cache groups")
        if not self.c8.issubset(self.index) or not self.draft.issubset(self.main + self.index):
            raise ValueError("Cache precision or draft name is absent from the manifest")
        if self.alignment < 0 or self.alignment & (self.alignment - 1):
            raise ValueError("Backing alignment must be zero or a power of two")
        siblings = {self.sibling(name): name for name in self.main}
        if len(siblings) != len(self.main) or any(
            name not in siblings or (name in self.draft) != (siblings[name] in self.draft)
            for name in self.index
        ):
            raise ValueError("Every indexer must have exactly one matching main layer")

        # One set uses one region per indexer, plus a second region for
        # each BF16 key plane when it shares page IDs with INT8 keys.
        regions = 2 * len(self.index) - len(self.c8) if self.c8 else len(self.index)
        limit = max(1, len(self.main) // regions)
        requested = self.options.indexer_bundle_factor
        factor = limit if requested == "auto" else requested
        if factor > limit:
            raise ValueError(f"indexer_bundle_factor={factor} exceeds the layout limit {limit}")
        object.__setattr__(self, "factor", factor)
        layout = self.layout(1)
        object.__setattr__(self, "_backing", self._build_backing(layout))
        if factor > 1 and self.alignment:
            # Every main layer's NoPE slice starts at an aligned address.
            step = layout.nope_pages_per_bundle * layout.indexer_page_size_bytes
            object.__setattr__(self, "slot_quantum", self.alignment // gcd(self.alignment, step))

    @staticmethod
    def sibling(name: str) -> str:
        return name.rsplit(".", 1)[0] + ".indexer.k_cache"

    @property
    def lanes(self) -> int:
        if self.options.prefill:
            return self.options.banks + sum(name in self.draft for name in self.main)
        return self.options.dcp if self.options.sharded else 1

    def layout(self, parents: int) -> DSASharedBlockLayout:
        """Return the physical bundle geometry shared by sizing and allocation."""
        p = self.options.prefill
        mixed = 0 < len(self.c8) < len(self.index)
        paired = mixed and not p
        cls = DSAPairedIndexerBlockLayout if paired else DSASharedBlockLayout
        key_bytes = 2 if not self.c8 or mixed else 1
        return cls(
            latent_page_size_bytes=BLOCK * 576 * 2,
            indexer_page_size_bytes=BLOCK * 128 * key_bytes,
            capacity_bundles=parents,
            bundle_multiplier=2 if p else 1,
            indexer_element_size=key_bytes,
            indexer_scale_page_size_bytes=BLOCK * 2 * (2 if p and mixed else 1) if self.c8 else 0,
            indexer_scale_layer_count=len(self.c8),
            paired_indexer_banks=paired,
            backing_alignment_bytes=self.alignment,
            indexer_factor=self.factor,
        )

    def backing(self) -> _Backing:
        """Logical layers sharing each allocation and bytes per physical slot."""
        return self._backing

    def _build_backing(self, layout: DSASharedBlockLayout) -> _Backing:
        stride = layout.bundle_page_size_bytes
        if self.options.prefill:
            return ((self.main + self.index, stride + layout.scale_bytes_per_bundle),)
        if self.options.shared_layer_pool:
            # One bundle contains the current layer's latent and indexer pages.
            # Every layer aliases this backing and is advanced only after the
            # previous layer's attention read has completed.
            return ((self.main + self.index, stride + layout.scale_bytes_per_bundle),)
        names = set(self.index)
        spare = (n for n in self.main if self.sibling(n) not in names)
        result = []
        for name in self.main:
            indexer = self.sibling(name)
            if indexer not in names:
                if self.factor == 1:
                    result.append(((name,), stride))
                continue
            width = self.factor if indexer in self.c8 else layout.indexer_regions
            extra = tuple(islice(spare, width - 1)) if self.factor > 1 else ()
            scale = layout.scale_bytes_per_bundle if indexer in self.c8 else 0
            result.append(((name, *extra, indexer), stride * width + scale))
        if self.factor > 1:
            result.extend(((n,), stride) for n in spare)
        return tuple(result)

    @property
    def slots_per_parent(self) -> int:
        return len(self.main) if self.options.prefill else 1

    def payload_bytes(self, parents: int) -> int:
        return sum(s for _, s in self.backing()) * (parents * self.slots_per_parent + 1)

    def bytes_required(self, parents: int) -> int:
        """Smallest aligned allocation that can hold at least this many parents."""
        if parents:
            parents += -(parents + 1) % self.slot_quantum
        return self.payload_bytes(parents) + self.alignment * len(self.backing())

    def capacity(self, budget: int) -> int:
        """Reserve the null slot and alignment before dividing available HBM."""
        slots = (budget - self.alignment * len(self.backing())) // self.payload_bytes(0)
        slots -= slots % self.slot_quantum
        return max(0, (slots - 1) // self.slots_per_parent)


def indexer_ids(geometry: Geometry, parents: int) -> tuple[int, ...] | None:
    """Map logical BF16 pages to physical int8 pages, including reserved nulls."""
    layout = geometry.layout(max(1, parents))
    if layout.paired_indexer_banks:
        return paired_bank_indexer_block_map(geometry.factor * (parents + 1))
    if geometry.options.prefill and 0 < len(geometry.c8) < len(geometry.index):
        count = (parents * geometry.slots_per_parent + 1) * layout.indexer_blocks_per_bundle
        return tuple(range(0, count * 2, 2))
    return None
