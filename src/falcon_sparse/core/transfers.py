# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Host-side request identities and rank-complete load decisions."""

from dataclasses import dataclass, field
from typing import Literal

Status = Literal["ready", "retry", "failed"]


@dataclass(frozen=True, slots=True)
class LoadKey:
    req: str
    epoch: int
    attempt: int
    checkpoint: int = 0


@dataclass(frozen=True, slots=True)
class Receipt:
    key: LoadKey
    rank: int
    status: Status


@dataclass(slots=True)
class Pending:
    key: LoadKey
    participants: int
    seen: dict[int, Status] = field(default_factory=dict)
    cancelled: bool = False
    available: int | None = None

    def record(self, receipt: Receipt) -> Status | None:
        """Even an error cannot release destinations until every rank is done."""
        if receipt.key != self.key:
            return None
        rank = receipt.rank
        if not 0 <= rank < self.participants:
            raise ValueError(f"Invalid receipt rank {rank}")
        if self.seen.setdefault(rank, receipt.status) != receipt.status:
            self.seen[rank] = "failed"
        if len(self.seen) < self.participants:
            return None
        if self.cancelled or "failed" in self.seen.values():
            return "failed"
        # Some ranks may already have imported KV. A second attempt is safe
        # only after a unanimous, pre-DMA miss.
        if "retry" in self.seen.values():
            return (
                "retry"
                if self.key.checkpoint and all(s == "retry" for s in self.seen.values())
                else "failed"
            )
        return "ready"
