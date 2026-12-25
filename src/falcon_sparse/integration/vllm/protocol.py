# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Compact V2 step deltas and facts reported by the participating workers."""

from dataclasses import dataclass
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)

from falcon_sparse.core.transfers import LoadKey, Receipt
from falcon_sparse.runtime.tables import Change


@dataclass(frozen=True, slots=True)
class Window:
    req: str
    epoch: int
    start: int
    end: int
    restored: bool = False


@dataclass(slots=True)
class Step(KVConnectorMetadata):
    serial: int
    storage: Any
    changes: tuple[Change, ...] = ()
    retired: tuple[tuple[str, int], ...] = ()
    victims: frozenset[str] = frozenset()
    loads: tuple[LoadKey, ...] = ()
    admits: tuple[LoadKey, ...] = ()
    windows: tuple[Window, ...] = ()
    advances: tuple[tuple[str, int, int], ...] = ()
    errors: tuple[tuple[str, str], ...] = ()
    releases: tuple[tuple[str, int], ...] = ()


@dataclass(slots=True)
class Report(KVConnectorWorkerMetadata):
    loads: tuple[Receipt, ...] = ()
    checkpoints: tuple = ()
    windows: tuple[Window, ...] = ()
    publication: Any = None
    released: tuple[tuple[str, int, int], ...] = ()
    pending_source_fences: bool = False
    failed_prefills: frozenset[tuple[str, int]] = frozenset()

    def aggregate(self, other: "Report") -> "Report":
        if not isinstance(other, Report):
            raise TypeError("Unexpected worker metadata for Falcon")
        publication = self.publication or other.publication
        if self.publication is not None and other.publication is not None:
            publication = self.publication.aggregate(other.publication)
        return Report(
            self.loads + other.loads,
            self.checkpoints + other.checkpoints,
            self.windows + other.windows,
            publication,
            self.released + other.released,
            self.pending_source_fences or other.pending_source_fences,
            self.failed_prefills | other.failed_prefills,
        )
