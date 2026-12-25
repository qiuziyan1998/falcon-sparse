# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Versioned physical table changes sent with KV connector metadata."""

from dataclasses import dataclass

from falcon_sparse.config import Options
from falcon_sparse.core.allocator import Row, Tables
from falcon_sparse.core.transfers import LoadKey


@dataclass(frozen=True, slots=True)
class Change:
    req: str
    before: int
    addresses: Tables
    frontier: int
    reset: tuple[int, int] = (0, 0)


@dataclass(frozen=True, slots=True)
class LocalTable:
    epoch: int
    version: int
    owner: int | None
    frontier: int
    scratch: Row
    live: Row
    index: Row
    index_width: int

    @classmethod
    def apply(
        cls, change: Change, rank: int, bank: int, previous: "LocalTable | None"
    ) -> "LocalTable":
        a = change.addresses
        scratch, live, index = a.for_worker(rank, bank)
        if change.before:
            if previous is None or (previous.epoch, previous.version, previous.owner) != (
                a.epoch,
                change.before,
                a.owner,
            ):
                raise RuntimeError(f"Stale or missing Falcon table for {change.req}")
            scratch = previous.scratch
            live = previous.live + live
            index = previous.index + index
        elif previous and a.epoch <= previous.epoch:
            raise RuntimeError("A replacement table must advance the allocation epoch")
        lo, hi = change.reset
        if not 0 <= lo <= hi <= len(live):
            raise ValueError("Invalid retired column range")
        if hi > lo:
            live = live[:lo] + (0,) * (hi - lo) + live[hi:]
        return cls(
            a.epoch,
            a.version,
            a.owner,
            max(change.frontier, previous.frontier) if change.before else change.frontier,
            scratch,
            live,
            index,
            (previous.index_width if change.before else 0) + len(a.index[bank]),
        )


@dataclass(frozen=True, slots=True)
class LoadTarget:
    """Immutable local destination. Scratch never appears in canonical storage keys."""

    key: LoadKey
    frontier: int
    scratch: Row


class WorkerTables:
    """Physical addresses are independent of V2 request slots and batch order."""

    def __init__(self, rank: int, banks: int):
        self.rank = rank
        self.banks = banks
        self.rows: dict[str, tuple[LocalTable, ...]] = {}

    def apply(self, change: Change) -> None:
        previous = self.rows.get(change.req)
        self.rows[change.req] = tuple(
            LocalTable.apply(change, self.rank, bank, previous[bank] if previous else None)
            for bank in range(self.banks)
        )

    def load_target(self, key: LoadKey, options: Options) -> LoadTarget:
        """Resolve a cold load once, independent of model row and later table growth."""
        rows = self.rows.get(key.req)
        if not rows or key.epoch <= 0 or key.attempt <= 0 or rows[0].epoch != key.epoch:
            raise RuntimeError("Stale cold-load allocation")
        row = rows[0]
        if not row.frontier:
            return LoadTarget(key, 0, ())
        plan = options.plan
        # DCP1 aliases the protected front of the live table. DCP uses a
        # dedicated rank-local header. Never expose rounded slack or live KV.
        pages = (row.scratch if options.dcp > 1 else row.live)[: plan.scratch_pages]
        if (
            not pages
            or len(pages) != plan.scratch_pages
            or min(pages) <= 0
            or len(set(pages)) != len(pages)
            or row.frontier < plan.scratch_tokens
        ):
            raise RuntimeError("Incomplete scratch reservation for compact load")
        return LoadTarget(key, row.frontier, pages)

    def drop(self, req: str, epoch: int) -> None:
        previous = self.rows.get(req)
        if previous and previous[0].epoch == epoch:
            del self.rows[req]
