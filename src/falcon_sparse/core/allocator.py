# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Transactional parent allocation. Only column changes touch the handle maps."""

from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import count

from falcon_sparse.config import BLOCK, Geometry

from .layout import DSASharedBlockOwner, DSASharedBundleAllocator, PrefillLayerBundlePool
from .policy import Demand, Offer, ceil_div

LATENT = DSASharedBlockOwner.LATENT
INDEX = DSASharedBlockOwner.INDEXER
Row = tuple[int, ...]
Matrix = tuple[Row, ...]


@dataclass(frozen=True, slots=True)
class Tables:
    """Immutable storage addresses. Latent rows are per rank on D, per bank on P."""

    epoch: int
    version: int
    owner: int | None
    scratch: Matrix
    live: Matrix
    index: Matrix

    def for_worker(self, rank: int, bank: int = 0) -> tuple[Row, Row, Row]:
        lane = rank if self.owner is not None else bank
        index = self.index[bank] if self.owner in (None, rank) else ()
        return self.scratch[lane], self.live[lane], index


@dataclass(frozen=True, slots=True)
class Allocation:
    request: str
    epoch: int
    owner: int | None
    offer: Offer
    weight: int
    version: int = 0
    scratch: Row = ()
    live: Row = ()  # rounded up to whole physical bundles
    index: Row = ()
    width: int = 0
    released: int = 0

    def handles(self) -> Iterator[int]:
        yield from self.scratch
        yield from filter(None, self.live)
        yield from self.index

    def rows(self) -> tuple[Row, Row]:
        return self.live[: self.width], self.index


@dataclass(slots=True, eq=False)
class _Parent:
    kind: DSASharedBlockOwner
    rank: int
    bundles: Row
    count: int = 0
    free: list[Row] = field(default_factory=list)


@dataclass(slots=True)
class _Page:
    parent: _Parent
    locations: Row
    refs: int = 1


@dataclass(frozen=True, slots=True)
class Cost:
    common: int
    index_pages: int


class Pool:
    """G0 takes common parents. G1 packs into holes only on the chosen owner."""

    def __init__(self, geometry: Geometry, capacity: int) -> None:
        self.geometry = geometry
        self.options = geometry.options
        base = geometry.layout(capacity)
        self.ranks = [
            DSASharedBundleAllocator(base)
            for _ in range(self.options.dcp if self.options.sharded else 1)
        ]
        self.banks = (
            PrefillLayerBundlePool(
                self.ranks[0], geometry.slots_per_parent, bank_count=geometry.lanes
            )
            if self.options.prefill
            else None
        )
        self.layout = self.banks.layout if self.banks else base
        self.capacity = self.layout.capacity_bundles
        self.active: dict[str, Allocation] = {}
        self.pages: dict[int, _Page] = {}
        self.available: list[dict[_Parent, None]] = [{} for _ in self.ranks]
        self.holes = [0] * len(self.ranks)
        self.work = [0] * len(self.ranks)
        self._ids = count(1)
        self._reservations: dict[str, tuple[int, Cost]] = {}
        self._reserved_common = 0
        self._reserved_index = [0] * len(self.ranks)
        self._pressure: dict[str, Cost] = {}

    @property
    def free(self) -> tuple[int, ...]:
        if self.banks:
            return (self.banks.free_bundle_count // self.banks.bank_count,)
        return tuple(r.free_bundle_count for r in self.ranks)

    @property
    def usage(self) -> float:
        if self.banks:
            return 1 - self.banks.free_bundle_count / self.capacity
        return sum(r.allocated_bundle_count for r in self.ranks) / (len(self.ranks) * self.capacity)

    def demand(self, offer: Offer, end: int) -> Demand:
        return Demand.for_step(self.options, offer, end, self.layout.latent_blocks_per_bundle)

    def cost(self, req: str, need: Demand) -> Cost:
        current = self.active.get(req)
        b = self.layout.latent_blocks_per_bundle
        first = max(need.first, need.reusable_scratch)
        if current is None:
            live = need.reusable_scratch + max(0, ceil_div(need.live, b) * b - first)
            return Cost(ceil_div(need.scratch + live, b), need.index)
        if len(current.scratch) != need.scratch:
            raise ValueError("A live allocation cannot change scratch layout")
        return Cost(
            max(0, ceil_div(need.live - len(current.live), b)),
            max(0, need.index - len(current.index)),
        )

    def reserve_future(self, req: str, need: Demand | None) -> None:
        """Refresh a parked request once, irrespective of how it entered the queue."""
        old = self._reservations.pop(req, None)
        if old is not None:
            owner, cost = old
            self._reserved_common -= cost.common
            self._reserved_index[owner] -= cost.index_pages
        if need is not None:
            owner = self.active[req].owner or 0
            cost = self.cost(req, need)
            self._reserved_common += cost.common
            self._reserved_index[owner] += cost.index_pages
            self._reservations[req] = owner, cost

    def _budget(self, req: str, honor_reservation: bool) -> tuple[Row, Row]:
        if not honor_reservation or not self._reservations:
            return self.free, tuple(self.holes)
        owner, own = self._reservations.get(req, (-1, Cost(0, 0)))
        remaining = tuple(
            h - n + (own.index_pages if r == owner else 0)
            for r, (h, n) in enumerate(zip(self.holes, self._reserved_index, strict=True))
        )
        b = self.layout.indexer_blocks_per_bundle
        free = tuple(
            f - self._reserved_common + own.common - ceil_div(max(0, -h), b)
            for f, h in zip(self.free, remaining, strict=True)
        )
        # A reservation can leave unused pages in its last, still virtual parent.
        return free, tuple(h % b if h < 0 else h for h in remaining)

    def choose(
        self, req: str, cost: Cost, weight: int, *, reserved: bool = False, watermark: int = 0
    ) -> int | None:
        current = self.active.get(req)
        free, holes = self._budget(req, reserved)
        common = cost.common + watermark
        if min(free) < common:
            return None
        best = []
        for owner in (current.owner or 0,) if current else range(len(free)):
            extra = ceil_div(
                max(0, cost.index_pages - holes[owner]), self.layout.indexer_blocks_per_bundle
            )
            if common + extra <= free[owner]:
                load = self.work[owner] + weight - (current.weight if current else 0)
                # A long request can pin the group peak for every candidate.
                # Minimize the owner's projected work, then pack spare pages.
                best.append((load, extra, owner))
        return min(best)[-1] if best else None

    def helpful(self, req: str, candidate: str) -> bool:
        """Would a permitted victim alleviate this owner's actual deficit?"""
        cost = self._pressure.get(req)
        if cost is None or req not in self.active:
            return True
        a = self.active.get(candidate)
        if a is None:
            return False
        owner = self.active[req].owner or 0
        b = self.layout.indexer_blocks_per_bundle

        def deficit(free, holes):
            return sum(max(0, cost.common - f) for f in free) * b + max(
                0, cost.index_pages - holes - max(0, free[owner] - cost.common) * b
            )

        free = self.free
        holes = self.holes[owner]
        before = deficit(free, holes)
        pages = Counter(self.pages[h].parent for h in a.handles() if self.pages[h].refs == 1)
        after = list(free)
        for parent, n in pages.items():
            if parent.kind == LATENT:
                if parent.count == n:
                    after = [f + 1 for f in after]
            else:
                gone = int(parent.count == n)
                after[parent.rank] += gone
                if owner == parent.rank:
                    holes += n - b * gone
        return deficit(after, holes) < before

    def _bundles(self, kind: DSASharedBlockOwner, rank: int, n: int) -> list[_Parent]:
        if not n:
            return []
        if self.banks:
            acquired = self.banks.allocate_banks(kind, n)
        else:
            ranks = self.ranks if kind == LATENT else (self.ranks[rank],)
            batches = []
            try:
                for allocator in ranks:
                    batches.append(allocator.allocate(kind, n))
            except BaseException:
                for allocator, batch in zip(ranks, batches, strict=False):
                    allocator.free(kind, batch)
                raise
            acquired = tuple(batches)
        return [_Parent(kind, rank, ids) for ids in zip(*acquired, strict=True)]

    def _return(self, p: _Parent) -> None:
        if self.banks:
            self.banks.free(p.kind, p.bundles)
        else:
            ranks = self.ranks if p.kind == LATENT else (self.ranks[p.rank],)
            for rank, bundle in zip(ranks, p.bundles, strict=True):
                rank.free(p.kind, (bundle,))

    def _columns(self, p: _Parent) -> list[Row]:
        return list(
            zip(*(self.layout.block_ids_for_bundle(p.kind, i) for i in p.bundles), strict=True)
        )

    def _page(self, p: _Parent, physical: Row, journal: list[int]) -> None:
        handle = next(self._ids)
        self.pages[handle] = _Page(p, physical)
        p.count += 1
        journal.append(handle)

    def _acquire(self, cost: Cost, rank: int, journal: list[int]) -> None:
        common = self._bundles(LATENT, 0, cost.common)
        new = ()
        partial = self.available[rank]
        try:
            for parent in common:
                for physical in self._columns(parent):
                    self._page(parent, physical, journal)
            n = cost.index_pages
            if not n:
                return
            extra = ceil_div(max(0, n - self.holes[rank]), self.layout.indexer_blocks_per_bundle)
            new = self._bundles(INDEX, rank, extra)
            for parent in new:
                parent.free = self._columns(parent)[::-1]
                partial[parent] = None
                self.holes[rank] += len(parent.free)
            for p in sorted(partial, key=lambda p: len(p.free)):
                take = min(n, len(p.free))
                for _ in range(take):
                    self._page(p, p.free[-1], journal)
                    p.free.pop()
                    self.holes[rank] -= 1
                if not p.free:
                    del partial[p]
                n -= take
                if not n:
                    return
            raise RuntimeError("Indexer capacity differs from the allocation plan")
        except BaseException:
            # reserve() rolls back journalled pages. Unpopulated parents have
            # no page in that journal, including any remaining bank stripes.
            for p in new:
                if not p.count:
                    if p in partial:
                        del partial[p]
                        self.holes[rank] -= len(p.free)
                    self._return(p)
            for p in common:
                if not p.count:
                    self._return(p)
            raise

    def retain(self, handles: Iterable[int]) -> None:
        for h in handles:
            if h:
                self.pages[h].refs += 1

    def release(self, handles: Iterable[int]) -> None:
        for h in handles:
            if not h:
                continue
            page = self.pages[h]
            page.refs -= 1
            if page.refs:
                continue
            del self.pages[h]
            p = page.parent
            p.count -= 1
            if p.kind == INDEX:
                self.holes[p.rank] += 1
                p.free.append(page.locations)
                if p.count:
                    self.available[p.rank][p] = None
                else:
                    self.available[p.rank].pop(p, None)
                    self.holes[p.rank] -= len(p.free)
            if not p.count:
                self._return(p)

    def _stage(
        self, current: Allocation, need: Demand, cost: Cost, journal: list[int]
    ) -> Allocation:
        self._acquire(cost, current.owner or 0, journal)
        n = cost.common * self.layout.latent_blocks_per_bundle
        if current.version:
            scratch = current.scratch
            live = current.live + tuple(journal[:n])
        else:
            scratch = tuple(journal[: need.scratch])
            keep = need.scratch + need.reusable_scratch
            live = (
                tuple(journal[need.scratch : keep])
                + (0,) * max(0, need.first - need.reusable_scratch)
                + tuple(journal[keep:n])
            )
        return replace(
            current,
            version=current.version + 1,
            scratch=scratch,
            live=live,
            width=max(current.width, need.live),
            index=current.index + tuple(journal[n:]),
        )

    @contextmanager
    def reserve(
        self,
        req: str,
        offer: Offer,
        need: Demand,
        weight: int,
        *,
        probe: Demand | None = None,
        reserved: bool = False,
        watermark: int = 0,
    ) -> Iterator[Allocation | None]:
        """Publish only after handle construction and metadata encoding succeed."""
        previous = self.active.get(req)
        if previous is not None and previous.offer != offer:
            raise ValueError("A replacement load requires a fresh allocation epoch")
        covered = previous and previous.width >= need.live and len(previous.index) >= need.index
        if covered and not probe:
            yield previous
            return
        cost = self.cost(req, need)
        cap = self.cost(req, probe) if probe else cost
        if cap.common < cost.common or cap.index_pages < cost.index_pages:
            raise ValueError("Feasibility probe is shorter than the allocation")
        rank = self.choose(req, cap, weight, reserved=reserved, watermark=watermark)
        if rank is None:
            self._pressure[req] = cap
            yield None
            return
        if covered:
            yield previous
            self._pressure.pop(req, None)
            self.reserve_future(req, None)
            return
        current = (
            Allocation(req, next(self._ids), rank if self.options.sharded else None, offer, weight)
            if not previous
            else replace(previous, weight=weight)
        )
        journal: list[int] = []
        try:
            staged = self._stage(current, need, cost, journal)
            yield staged
        except BaseException:
            self.release(reversed(journal))
            raise
        self._pressure.pop(req, None)
        self.work[rank] += weight - (previous.weight if previous else 0)
        self.active[req] = staged
        self.reserve_future(req, None)

    def tables(self, a: Allocation, after: Allocation | None = None) -> Tables:
        """Freeze addresses before changing ownership. No references to live pages escape."""

        def lanes(handles: Row, width: int) -> Matrix:
            null = (0,) * width
            if not handles:
                return ((),) * width
            return tuple(
                zip(*(self.pages[h].locations if h else null for h in handles), strict=True)
            )

        if after and (a.epoch != after.epoch or after.version >= a.version):
            raise ValueError("Invalid starting revision")
        n = self.geometry.lanes
        live_start, index_start = (after.width, len(after.index)) if after else (0, 0)
        return Tables(
            a.epoch,
            a.version,
            a.owner,
            lanes(() if after else a.scratch, n),
            lanes(a.live[live_start : a.width], n),
            lanes(a.index[index_start:], n if self.banks else 1),
        )

    def retire(self, req: str, end: int) -> Row:
        """Detach whole accepted G0 parents. Caller owns the detached handles."""
        a = self.active[req]
        b = self.layout.latent_blocks_per_bundle
        if not a.offer.frontier:
            return ()
        limit = min(end // (BLOCK * self.options.dcp), a.width) // b * b
        start = max(a.released, 0 if a.scratch else self.options.scratch)
        if limit <= start:
            return ()
        detached = tuple(filter(None, a.live[start:limit]))
        self.active[req] = replace(
            a,
            version=a.version + int(bool(detached)),
            released=limit,
            live=a.live[:start] + (0,) * (limit - start) + a.live[limit:],
        )
        return detached

    def detach(self, req: str) -> Allocation | None:
        self.reserve_future(req, None)
        self._pressure.pop(req, None)
        a = self.active.pop(req, None)
        if a:
            self.work[a.owner or 0] -= a.weight
        return a
