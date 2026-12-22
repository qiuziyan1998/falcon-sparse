# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Meet Falcon-KV's graph ABI without duplicating a pointer slab per graph size."""

from copy import copy

import torch


class GraphSources:
    """A single, ordered pointer table for target and one-step MTP.

    The runner joins any secondary retrieval stream before leaving attention.
    Final-access fences therefore cover graph replay, draft and eager execution.
    Retain an extra hold until the last forward that can read an old source has
    been submitted, even when Falcon-KV has already promoted its replacement.
    """

    def __init__(self, caches, names, capacity, max_tokens, chunk, device):
        from lmcache.v1.npu_connector.sparse_graph import SparseGraphTransfer
        from lmcache.v1.rpc.storage_lifetime import NativeSourceLifetime

        slots = torch.empty(1, dtype=torch.int64, device=device)
        self.buffers = tuple(
            SparseGraphTransfer(caches[name], slots, chunk, max_tokens, capacity) for name in names
        )
        self.lifetime = NativeSourceLifetime(torch.npu.Event, self._fatal)
        self.current = {}
        self.stream = None
        self.capacity = capacity
        self.views = {}
        self.bound = ()
        self.width = 0

    @staticmethod
    def _fatal(message):
        raise RuntimeError(message)

    def view(self, n):
        if n not in self.views:
            if not 0 < n <= self.capacity:
                raise ValueError("The graph exceeds the preallocated source table")
            views = []
            for original in self.buffers:
                t = copy(original)
                t.request_capacity = n
                # Each view is contiguous for the two-plane native ABI.
                t.ptrs = original.ptrs.view(-1)[: 2 * n * t.capacity].view(2, -1)
                t.valid_tokens = original.valid_tokens[:n]
                views.append(t)
            self.views[n] = tuple(views)
        return self.views[n]

    def collect(self, active):
        """Retire by allocation identity. Reordering a batch never unpins its KV."""
        self.poll()
        for req, old in tuple(self.current.items()):
            if active.get(req) is not old:
                self.lifetime.retire_source(old)
                del self.current[req]

    def poll(self) -> bool:
        """Keep control-only steps alive until the last device read is fenced."""
        if self.lifetime.retirements_pending:
            self.lifetime.drain()
        return self.lifetime.retirements_pending

    def bind(self, n, ids, sources):
        stream = torch.npu.current_stream()
        if self.stream is not None and self.stream != stream:
            raise RuntimeError("Falcon table uploads and replay must share a submission stream")
        self.stream = stream
        tokens = tuple(s.binding_token if s is not None else None for s in sources)
        if (
            self.width == n
            and len(tokens) == len(self.bound)
            and all(a is b for a, b in zip(tokens, self.bound, strict=True))
        ):
            return self.view(n)
        for req, source in zip(ids, sources, strict=True):
            if source is not None and self.current.get(req) is not source:
                if source.owner_lease is None:
                    raise RuntimeError("Process-mode sparse sources must carry an import lease")
                self.lifetime.note(source, stream)
                self.current[req] = source
        transfers = self.view(n)
        changed = None
        if self.width == n:
            old = self.bound
            different = tuple(
                i
                for i in range(max(len(old), len(tokens)))
                if (old[i] if i < len(old) else None)
                is not (tokens[i] if i < len(tokens) else None)
            )
            changed = transfers[0].plan_bind_update(sources, different)
        self.width = 0
        if changed != ():
            for i, t in enumerate(transfers):
                t.bind_batch(sources, i, lanes=changed)
        self.width = n
        self.bound = tokens
        return transfers

    def close(self):
        self.lifetime.close()
        self.current.clear()
        self.bound = ()
        self.width = 0
