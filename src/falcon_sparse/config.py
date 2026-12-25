# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Validated, process-independent options for the Falcon 0.34 port."""

from dataclasses import dataclass, field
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
        if self.prefill:
            if self.dcp != 1 or self.banks != 4 or self.sharded or self.require_prefix:
                raise ValueError("Falcon prefill uses DCP1, four banks and a replicated indexer")
        elif self.banks != 1 or (self.sharded and self.dcp == 1):
            raise ValueError("Request sharding requires DCP>1. Decode has no rotating banks")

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
        return (
            ABI,
            self.role,
            self.dcp,
            self.spec_tokens,
            self.indexer_layout,
            self.banks,
            self.free_slot_first,
        )


@dataclass(frozen=True, slots=True)
class Geometry:
    """Layer manifest. The ordered names include any persistent MTP layers."""

    options: Options
    main: tuple[str, ...]
    index: tuple[str, ...]
    c8: frozenset[str]
    draft: frozenset[str] = frozenset()
    alignment: int = 0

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
        )

    def backing(self) -> tuple[tuple[tuple[str, ...], int], ...]:
        """Logical layers sharing each allocation and bytes per physical slot."""
        layout = self.layout(1)
        stride = layout.bundle_page_size_bytes
        if self.options.prefill:
            return ((self.main + self.index, stride + layout.scale_bytes_per_bundle),)
        names = set(self.index)
        result = []
        for name in self.main:
            indexer = self.sibling(name)
            if indexer not in names:
                result.append(((name,), stride))
                continue
            size = (
                stride + layout.scale_bytes_per_bundle
                if indexer in self.c8
                else stride * layout.indexer_bank_count
            )
            result.append(((name, indexer), size))
        return tuple(result)

    @property
    def slots_per_parent(self) -> int:
        return len(self.main) if self.options.prefill else 1

    def payload_bytes(self, parents: int) -> int:
        return sum(s for _, s in self.backing()) * (parents * self.slots_per_parent + 1)

    def bytes_required(self, parents: int) -> int:
        return self.payload_bytes(parents) + self.alignment * len(self.backing())

    def capacity(self, budget: int) -> int:
        """Reserve the null slot and alignment before dividing available HBM."""
        return max(
            0,
            (budget - self.bytes_required(0))
            // (self.slots_per_parent * sum(s for _, s in self.backing())),
        )


def indexer_ids(geometry: Geometry, parents: int) -> tuple[int, ...] | None:
    """Map logical BF16 pages to physical int8 pages, including reserved nulls."""
    layout = geometry.layout(max(1, parents))
    if layout.paired_indexer_banks:
        return paired_bank_indexer_block_map(parents + 1)
    if geometry.options.prefill and 0 < len(geometry.c8) < len(geometry.index):
        count = (parents * geometry.slots_per_parent + 1) * layout.indexer_blocks_per_bundle
        return tuple(range(0, count * 2, 2))
    return None
