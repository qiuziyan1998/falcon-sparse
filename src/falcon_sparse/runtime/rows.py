# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Final V2 order -> physical tables and owner-major indexer packets."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from falcon_sparse.config import BLOCK, Geometry
from falcon_sparse.core.layout import build_prefill_layer_refs

from .tables import LocalTable


def bank_numbers(g: Geometry) -> dict[str, int]:
    if not g.options.prefill:
        return dict.fromkeys(g.main + g.index, 0)
    refs = build_prefill_layer_refs(g.main, g.index, bank_count=g.options.banks)
    return {name: g.options.banks if name in g.draft else ref.bank for name, ref in refs.items()}


@dataclass(slots=True)
class OwnerRows:
    take: np.ndarray
    seq: np.ndarray
    present: np.ndarray
    ends: np.ndarray
    inverse: np.ndarray

    @property
    def valid(self):
        """The last sequence is padding. All earlier query rows are real."""
        return np.arange(len(self.take)) < self.ends[-2]


def owner_rows(owners, starts, rank, world, requests, tokens, row_ids, *, capacity=None):
    """Pack whole sequences in deterministic order, including zero-work peers.

    Adapted from Falcon-Infer's vllm/v1/worker/dcp_indexer.py. Use a fixed
    token stride for a captured batch. Only real rows have key lengths.
    """
    if requests < len(owners) or len(row_ids) != len(owners) or not 0 <= rank < world:
        raise ValueError("Invalid owner batch")
    model_tokens = tokens
    if capacity is not None:
        # All ranks see the same owners and offsets. Even a rank with no
        # requests must select the packet width of the busiest peer.
        counts, loads = [0] * world, [0] * world
        for i, owner in enumerate(owners):
            if not 0 <= owner < world:
                raise ValueError("Invalid DCP indexer owner")
            counts[owner] += 1
            loads[owner] += int(starts[i + 1]) - int(starts[i])
        busiest = max(1, max(counts)), max(1, max(loads))
        if capacity == (0, 0):  # Eager only, no fixed communication shape.
            requests, tokens = busiest
        elif busiest[0] <= capacity[0] and busiest[1] <= capacity[1]:
            requests, tokens = capacity
    take = np.zeros(tokens, np.int64)
    seq = np.zeros(requests + 1, np.int64)
    present = np.zeros(requests + 1, np.bool_)
    ends = np.zeros(requests + 1, np.int32)
    inverse = np.full(model_tokens, -1, np.int64)
    used = [0] * world
    n = 0
    for row in sorted(range(len(owners)), key=row_ids.__getitem__):
        owner = owners[row]
        start, end = int(starts[row]), int(starts[row + 1])
        if not 0 <= owner < world or not 0 <= start < end <= model_tokens:
            raise ValueError("Invalid DCP indexer owner or query interval")
        a, b = used[owner], used[owner] + end - start
        inverse[start:end] = owner * tokens + np.arange(a, b)
        if owner == rank:
            take[a:b] = np.arange(start, end)
            seq[n], present[n], ends[n] = row, True, b
            n += 1
        used[owner] = b
    ends[n:-1] = used[rank]
    ends[-1] = tokens
    return OwnerRows(take, seq, present, ends, inverse)


@dataclass(slots=True)
class Routing:
    """Rows describing one model step. All padding is explicitly invalid."""

    states: np.ndarray
    epochs: np.ndarray
    origins: np.ndarray
    requests: np.ndarray
    boundary: np.ndarray
    packed: np.ndarray
    restore: np.ndarray
    lanes: np.ndarray | None
    owner: OwnerRows | None
    long: bool


def routing(
    g: Geometry,
    rows: Sequence[LocalTable],
    ids,
    slots,
    starts,
    rank,
    requests,
    tokens,
    *,
    owner_capacity=None,
):
    """Keep model rows, engine state slots and planner lanes distinct."""
    n = len(rows)
    width = g.options.plan.target_rows
    if (
        n > requests
        or len(ids) != n
        or len(slots) != n
        or len(starts) != n + 1
        or starts[0] != 0
        or starts[-1] > tokens
    ):
        raise ValueError("Invalid Falcon model row geometry")
    sizes = np.diff(starts)
    if (sizes <= 0).any():
        raise ValueError("Every scheduled request needs at least one query")
    long = bool((sizes > width).any() or tokens > requests * width)
    states = np.full(requests, -1, np.int32)
    epochs = np.zeros(requests, np.int64)
    origins = np.zeros(requests, np.int32)
    total = requests * width
    # On the eager mixed path the resident kernel sees compact requests
    # only. Long, fully resident rows bypass the bounded union.
    requests_by_row = np.full(max(tokens, total), -1, np.int32)
    boundary = np.zeros_like(requests_by_row)
    packed = np.full(total, -1, np.int64)
    # -1 denotes an unpacked dense query. Padding must stay invalid even
    # if an eager Lightning Indexer leaves zero in the unused output rows.
    restore = np.full(tokens, -2, np.int64)
    for i, row in enumerate(rows):
        start, end = map(int, starts[i : i + 2])
        if row.frontier and end - start > width:
            raise ValueError("A compact request cannot execute an unbounded prefill")
        states[i], epochs[i], origins[i] = slots[i], row.epoch, len(row.scratch) * BLOCK
        if long and not row.frontier:
            restore[start:end] = -1
        else:
            requests_by_row[start:end] = i
            boundary[start:end] = row.frontier
            lo = i * width
            packed[lo : lo + end - start] = np.arange(start, end)
            restore[start:end] = np.arange(lo, lo + end - start)
    owner = lanes = None
    if g.options.sharded:
        owner = owner_rows(
            [r.owner for r in rows],
            starts,
            rank,
            g.options.dcp,
            requests,
            tokens,
            ids,
            capacity=owner_capacity,
        )
        if not long:
            # The high word selects the model row. The low word uses zero
            # for padding and otherwise indexes the immutable packet + 1.
            model = packed.copy()
            model[packed < 0] = np.arange(starts[-1], total)
            packet = np.zeros(total, np.int64)
            packet[:tokens] = owner.inverse + 1
            lanes = (model << 32) | packet[model]
    return Routing(
        states, epochs, origins, requests_by_row, boundary, packed, restore, lanes, owner, long
    )
