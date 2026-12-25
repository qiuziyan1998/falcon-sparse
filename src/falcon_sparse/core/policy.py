# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Admission and contiguous-coverage rules. All ends are exclusive."""

from dataclasses import dataclass
from enum import Enum

from falcon_sparse.config import BLOCK, Options


def ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


class Mode(str, Enum):
    DENSE = "dense"
    COMPACT = "compact"


class Rejected(ValueError):
    """A terminal request error. A pending lookup does not raise this."""


@dataclass(frozen=True, slots=True)
class Offer:
    """Verified storage extent, scheduled hit, and required transfer extent."""

    verified: int
    reusable: int
    restore: int
    mode: Mode

    @property
    def frontier(self) -> int:
        return self.reusable if self.mode == Mode.COMPACT else 0


MISS = Offer(0, 0, 0, Mode.DENSE)


def admit(
    options: Options,
    history: int,
    verified: int,
    *,
    sealed: int | None = None,
    local: int = 0,
    compact: bool = True,
    resume_hit: bool = False,
) -> Offer:
    """Translate a completed lookup. Pinning and timeouts belong to the caller."""
    if history < 1 or not 0 <= verified <= history or not 0 <= local < history:
        raise ValueError("Invalid logical cache bounds")
    if sealed is not None and not 0 < sealed < history:
        raise ValueError("Invalid sealed checkpoint")
    required = sealed if sealed is not None else max(history - 1, 1)
    if options.require_prefix and max(verified, local) < required:
        raise Rejected(f"KV prefix too short ({max(verified, local)} < {required})")
    reusable = min(verified, history - 1)
    if reusable <= local:
        return Offer(verified, local, 0, Mode.DENSE)
    # The ordinary last-token replay and verified checkpoint tail can use
    # bounded sparse queries. Partial prompt prefill needs a dense table.
    bounded = verified >= history - 1 or resume_hit or (sealed is not None and verified >= sealed)
    sparse = (
        not options.prefill
        and compact
        and bounded
        and not local
        and reusable >= options.plan.scratch_tokens
    )
    return Offer(verified, reusable, verified, Mode.COMPACT if sparse else Mode.DENSE)


@dataclass(frozen=True, slots=True)
class Demand:
    """The model-facing live table excludes an optional hidden scratch header."""

    live: int
    index: int
    scratch: int
    first: int
    reusable_scratch: int

    @classmethod
    def for_step(cls, options: Options, offer: Offer, end: int, bundle: int) -> "Demand":
        if end < 0:
            raise ValueError("A requested extent must be non-negative")
        end = max(end, offer.restore)
        span = BLOCK * options.dcp
        live, index = ceil_div(end, span), ceil_div(end, BLOCK)
        if offer.mode == Mode.DENSE:
            return cls(live, index, 0, 0, 0)
        if options.prefill or offer.frontier < options.plan.scratch_tokens:
            raise ValueError("A compact prefix must cover the scratch extent")
        header = options.plan.reserved_pages(bundle)
        # Keep the whole parent containing the final prompt position on cold
        # bootstrap. The first DCP1 scratch columns are live-table aliases.
        first = max(0, offer.frontier - 1) // (span * bundle) * bundle
        return cls(
            live, index, header if options.dcp > 1 else 0, first, header if options.dcp == 1 else 0
        )


@dataclass(slots=True)
class Coverage:
    """A save is evidence only for a contiguous, accepted and readable span."""

    backed: int
    visible: int

    def commit(self, start: int, end: int, accepted: int) -> int:
        if not 0 <= start <= end or start > self.backed:
            raise ValueError("Non-contiguous KV save")
        if accepted < self.visible:
            raise ValueError("Accepted KV frontier went backwards")
        self.backed = max(self.backed, end)
        self.visible = min(self.backed, accepted)
        return self.visible
