# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Meet Falcon-KV's graph ABI without duplicating a pointer slab per graph size."""

import torch


class GraphSources:
    """A single, ordered pointer table for target and one-step MTP.

    The runner joins any secondary retrieval stream before leaving attention.
    Final-access fences therefore cover graph replay, draft and eager execution.
    Retain an extra hold until the last forward that can read an old source has
    been submitted, even when Falcon-KV has already promoted its replacement.
    """

    def __init__(self, caches, names, capacity, max_tokens, chunk, device):
        from lmcache.v1.npu_connector.sparse_graph import SparseGraphBindings
        from lmcache.v1.rpc.storage_lifetime import NativeSourceLifetime

        slots = torch.empty(1, dtype=torch.int64, device=device)
        self.tables = SparseGraphBindings(
            [caches[name] for name in names], slots, chunk, max_tokens, capacity
        )
        self.lifetime = NativeSourceLifetime(torch.npu.Event, self._fatal)
        self.current = {}
        self.stream = None
        self.bound = ()
        self.width = 0
        self._leases_current = False

    @staticmethod
    def _fatal(message):
        raise RuntimeError(message)

    def view(self, n):
        return self.tables.view(n)

    def collect(self, active):
        """Retire by allocation identity. Reordering a batch never unpins its KV."""
        self.poll()
        for req, old in tuple(self.current.items()):
            if active.get(req) is not old:
                self.lifetime.retire_source(old)
                del self.current[req]
                # Matching pointer values cannot authorize a retired lease.
                self._leases_current = False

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
            self._leases_current
            and self.width == n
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
        changed = None
        if self.width == n:
            old = self.bound
            changed = tuple(
                i
                for i in range(max(len(old), len(tokens)))
                if (old[i] if i < len(old) else None)
                is not (tokens[i] if i < len(tokens) else None)
            )
        self.width = 0
        transfers = self.tables.bind(n, sources, changed)
        self.width = n
        self.bound = tokens
        self._leases_current = True
        return transfers

    def close(self):
        self.lifetime.close()
        self.current.clear()
        self.bound = ()
        self.width = 0
        self._leases_current = False
