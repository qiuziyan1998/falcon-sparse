# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Static dimensions and layer dependencies, independent of serving-engine objects."""

from dataclasses import dataclass

from .layout import dsa_scratch_blocks_for_topk


@dataclass(frozen=True, slots=True)
class QueryPlan:
    """Capacities per request. Actual query lengths and accepted KV are step facts."""

    target_rows: int
    draft_rows: tuple[int, ...]
    scratch_pages: int
    scratch_tokens: int

    @classmethod
    def build(cls, depth: int, topk: int, block: int, *, prefill: bool = False) -> "QueryPlan":
        """Describe shape requirements without authorizing a native specialization."""
        if type(depth) is not int or depth < 0:
            raise ValueError("Invalid draft depth")
        width = depth + 1
        # Only the first draft consumes the verification batch.
        drafts = (width,) + (1,) * (depth - 1) if depth else ()
        pages = 0 if prefill else dsa_scratch_blocks_for_topk(topk, block, width)
        return cls(width, drafts, pages, pages * block)

    def reserved_pages(self, bundle: int) -> int:
        """Physical reservation, including the last partially used parent."""
        if bundle <= 0:
            raise ValueError("Expected a positive bundle size")
        return (self.scratch_pages + bundle - 1) // bundle * bundle


@dataclass(frozen=True, slots=True)
class LayerStep:
    """One producer owns a selection. A follower may consume an earlier copy."""

    producer: str
    ordinal: int
    prefetch: str | None


def layer_schedule(
    main: tuple[str, ...], producers: set[str], draft: frozenset[str], *, overlap: bool
) -> dict[str, LayerStep]:
    """Plan the copy edges once. A draft cannot inherit a target selection."""
    schedule = {}
    producer = None
    for i, layer in enumerate(main):
        if layer in producers:
            producer = layer
        elif producer is None or layer in draft or producer in draft:
            raise ValueError(f"Missing producer for {layer}")
        following = main[i + 1] if i + 1 < len(main) else None
        target = following if overlap and following not in producers else None
        schedule[layer] = LayerStep(producer, i, target)
    return schedule
