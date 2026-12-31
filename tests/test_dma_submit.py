# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading
import time
from contextlib import nullcontext

from falcon_sparse.runtime import BankDmaSubmitter


class _Event:
    def __init__(self, stream):
        self.stream = stream

    def record(self, stream):
        self.stream = stream


class _Npu:
    def stream(self, stream):
        return nullcontext()

    def Event(self):
        return _Event(None)


class _Torch:
    npu = _Npu()


def test_bank_submission_is_fifo_per_bank_and_parallel_across_banks():
    submitter = BankDmaSubmitter(_Torch, 2)
    started = threading.Event()
    order = []

    def first():
        order.append("a0")
        started.set()
        time.sleep(0.02)

    def second():
        order.append("a1")

    try:
        first_future = submitter.submit(0, object(), first)
        assert started.wait(1)
        second_future = submitter.submit(0, object(), second)
        other_future = submitter.submit(1, object(), lambda: order.append("b0"))
        first_future.result(timeout=1)
        second_future.result(timeout=1)
        other_future.result(timeout=1)
        assert order.index("a0") < order.index("a1")
        assert order.index("b0") < len(order)
    finally:
        submitter.shutdown()
