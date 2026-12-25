# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Fixed-address batch buffers. The scheduler never sees these device views."""

from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch

from falcon_sparse.config import BLOCK, Geometry
from falcon_sparse.core.policy import ceil_div
from falcon_sparse.runtime.rows import bank_numbers, routing


def upload(dst, array):
    """Use allocator-tracked pinned storage, never mutate an in-flight CPU buffer."""
    src = torch.from_numpy(array)
    if dst.device.type != "cpu":
        src = src.pin_memory()
    dst.copy_(src, non_blocking=True)


@dataclass(slots=True)
class Selection:
    take: torch.Tensor
    seq: torch.Tensor
    present: torch.Tensor
    ends: torch.Tensor
    inverse: torch.Tensor

    @property
    def valid(self):
        """Expose the diagnostic mask without uploading it on every routing change."""
        return torch.arange(len(self.take), device=self.take.device) < self.ends[-2]


@dataclass(slots=True)
class Batch:
    table: torch.Tensor
    states: torch.Tensor
    epochs: torch.Tensor
    origins: torch.Tensor
    requests: torch.Tensor
    boundary: torch.Tensor
    packed: torch.Tensor | None
    restore: torch.Tensor | None
    owner: Selection | None
    lanes: torch.Tensor | None
    long: bool
    positions: torch.Tensor | None = None
    transfers: tuple = ()
    payload: Any = None
    producer: str | None = None

    @property
    def inverse(self):
        return self.owner.inverse


class Staging:
    """Physical table widths never depend on the number of live requests."""

    def __init__(self, g: Geometry, max_seq, max_reqs, max_tokens, device):
        self.geometry = g
        self.width = g.options.plan.target_rows
        self.banks = bank_numbers(g)
        self.device = device
        self.capacity = max_reqs + 1  # The V2 TND padding row.
        self.tokens = max(max_tokens, self.capacity * self.width)
        R, T = self.capacity, self.tokens
        banks = g.lanes if g.options.prefill else 1
        cols = ceil_div(max_seq, BLOCK * g.options.dcp)
        if g.options.dcp > 1:
            cols += g.options.scratch
        elif not g.options.prefill:
            cols = max(cols, g.options.scratch)

        def buffer(*shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        # P's main banks and every indexer plane have the same unstriped
        # column count. Resolve all current write slots in one batched gather.
        # A shared-index model need not have both precisions in each bank.
        first = banks if g.options.prefill else 0
        pairs = dict.fromkeys((self.banks[name], name in g.c8) for name in g.index)
        self.index_planes = {pair: first + i for i, pair in enumerate(pairs)}
        planes = first + len(pairs)
        self.pages = buffer(planes, R + int(g.options.sharded), ceil_div(max_seq, BLOCK))
        # Keep every plane aligned like the Triton warmup pointer, even for odd T.
        self.slots = buffer(planes, ceil_div(T, 4) * 4, dtype=torch.int64)
        self.main = self.pages[:banks] if g.options.prefill else buffer(banks, R, cols)
        self.index = self.pages[first:]
        self.map = None
        self.states = buffer(R)
        self.epochs = buffer(R, dtype=torch.int64)
        self.origins = buffer(R)
        self.requests = buffer(T)
        self.boundary = buffer(T)
        self.packed = buffer(R * self.width, dtype=torch.int64)
        self.restore = buffer(T, dtype=torch.int64)
        self.by_token = buffer(T, dtype=torch.int64)
        self.owner = self.lanes = None
        self.owner_buckets = {}
        self.capture_capacity = None
        self.eager_owners = False
        self.owner_shape = None
        if g.options.sharded:
            self.owner = Selection(
                buffer(T, dtype=torch.int64),
                buffer(R + 1, dtype=torch.int64),
                buffer(R + 1, dtype=torch.bool),
                buffer(R + 1),
                buffer(T, dtype=torch.int64),
            )
            self.lanes = buffer(R * self.width, dtype=torch.int64)
        self.signature = None
        self.long = False

    def _addresses(self, rows, n, owner):
        # Owner order and physical pages change with the row signature, not
        # every decode step. The final zero row consumes unused packet lanes.
        main = np.zeros((self.main.shape[0], n, self.main.shape[-1]), dtype=np.int32)
        for i, local in enumerate(rows):
            for bank, r in enumerate(local):
                live = r.scratch + r.live
                main[bank, i, : len(live)] = live
        upload(self.main[:, :n], main)
        m = len(owner.seq) if owner else n
        index = np.zeros((self.main.shape[0], m, self.index.shape[-1]), dtype=np.int32)
        order = owner.seq[owner.present] if owner else range(len(rows))
        for i, src in enumerate(order):
            for bank, r in enumerate(rows[src]):
                index[bank, i, : len(r.index)] = r.index
        if self.geometry.options.prefill or len(self.index_planes) > 1:
            index = np.stack(
                [
                    self.map[index[bank]] if c8 and self.map is not None else index[bank]
                    for bank, c8 in self.index_planes
                ]
            )
        upload(self.index[:, :m], index)

    def stage(self, n, t, ids=(), slots=(), starts=(0,), rows=(), rank=0):
        """Stage host tuples in model order. An empty order selects capture geometry."""
        if not 0 < n <= self.capacity or not 0 < t <= self.tokens:
            raise ValueError(f"Falcon batch outside reserved geometry ({n} rows, {t} tokens)")
        order = tuple((r[0].epoch, r[0].version, r[0].frontier) for r in rows)
        capacity = None
        if self.owner:
            capacity = (
                self.capture_capacity
                if not ids
                else (0, 0)
                if self.eager_owners
                else self.owner_buckets.get((n, t))
            )
        signature = (n, t, ids, slots, starts, order, capacity)
        if signature != self.signature:
            self.signature = None
            owner = None
            if not self.geometry.options.prefill:
                layout = routing(
                    self.geometry,
                    tuple(r[0] for r in rows),
                    ids,
                    slots,
                    starts,
                    rank,
                    n,
                    t,
                    owner_capacity=capacity,
                )
                self._stage_routing(layout)
                self.long = layout.long
                owner = layout.owner
            self._addresses(rows, n, owner)
            if owner:
                widths = np.diff(owner.ends, prepend=0)
                by_token = np.repeat(np.arange(len(widths), dtype=np.int64), widths)
            else:
                by_token = np.full(t, -1, dtype=np.int64)
                if ids:
                    by_token[: starts[-1]] = np.repeat(np.arange(len(ids)), np.diff(starts))
            upload(self.by_token[: len(by_token)], by_token)
            self.signature = signature
        if self.geometry.options.prefill:
            return None
        count = n * self.width
        model = max(count, t)
        owner = None
        if self.owner:
            o = self.owner
            r, k = self.owner_shape
            owner = Selection(
                o.take[:k],
                o.seq[: r + 1],
                o.present[: r + 1],
                o.ends[: r + 1],
                o.inverse[:t],
            )
        direct = owner is not None and not self.long
        return Batch(
            self.main[0, :n],
            self.states[:n],
            self.epochs[:n],
            self.origins[:n],
            self.requests[:model],
            self.boundary[:model],
            None if direct else self.packed[:count],
            None if direct else self.restore[:t],
            owner,
            self.lanes[:count] if direct else None,
            self.long,
        )

    def _stage_routing(self, layout):
        def copy(dst, src):
            upload(dst[: len(src)], src)

        for name in ("states", "epochs", "origins", "requests", "boundary"):
            copy(getattr(self, name), getattr(layout, name))
        # Native owner planning consumes lanes directly. Only the fallback
        # kernels use a separate model-row packing and restoration map.
        if layout.lanes is None:
            copy(self.packed, layout.packed)
            copy(self.restore, layout.restore)
        else:
            copy(self.lanes, layout.lanes)
        if layout.owner:
            self.owner_shape = (len(layout.owner.seq) - 1, len(layout.owner.take))
            for field in fields(layout.owner):
                copy(getattr(self.owner, field.name), getattr(layout.owner, field.name))
