# SPDX-License-Identifier: Apache-2.0
"""Ordered, per-bank DMA submission without host-side synchronization.

The worker only submits operations to an existing device stream.  It never
waits for the device, and the returned future resolves to an event recorded
after the submission.  One executor per bank preserves the FIFO already
required by layerwise bank reuse.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable


class BankDmaSubmitter:
    """Submit independent bank work while preserving FIFO per bank."""

    def __init__(self, torch_module: Any, bank_count: int) -> None:
        if bank_count <= 0:
            raise ValueError("bank_count must be positive")
        self._torch = torch_module
        self._executors = {
            bank: ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"falcon-dma-{bank}")
            for bank in range(bank_count)
        }

    def submit(self, bank: int, stream: Any, operation: Callable[[], None]) -> Future:
        """Queue one stream submission and return a future for its event."""
        executor = self._executors.get(int(bank))
        if executor is None:
            raise ValueError(f"unknown DMA bank {bank}")

        def run() -> Any:
            with self._torch.npu.stream(stream):
                operation()
                event = self._torch.npu.Event()
                event.record(stream)
                return event

        return executor.submit(run)

    def shutdown(self, wait: bool = True) -> None:
        for executor in self._executors.values():
            executor.shutdown(wait=wait, cancel_futures=not wait)

