# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Worker-side transfer ordering. Storage never observes logical block handles."""

from dataclasses import replace

from falcon_sparse.core.transfers import Receipt
from falcon_sparse.runtime.tables import LoadTarget, WorkerTables

from .protocol import Report


class Worker:
    def __init__(self, store, geometry, rank):
        self.rank = rank
        self.store = store
        self.api = store.api
        self.geometry = geometry
        self.prefill = geometry.options.prefill
        self.tables = WorkerTables(rank, geometry.lanes if self.prefill else 1)
        self.groups = {}
        index = set(geometry.index)
        for main in geometry.main:
            name = geometry.sibling(main)
            self.groups[main] = (main, name) if name in index else (main,)
        self.pending: dict[str, LoadTarget] = {}
        self.retiring = {}
        self.sources = {}
        self.failed_prefills = {}
        self.runtime = None
        self.pending_source_fences = False
        self.serial = 0
        self.receipts = []
        self.released = []
        self.saves = []
        self.transfer = None
        self.active = None

    def register(self, caches):
        self.caches = caches
        self.api.register_kv_caches(caches)

    def begin(self, step):
        if step.serial == self.serial:
            return
        if step.serial < self.serial:
            raise RuntimeError("Out-of-order Falcon step")
        self.api.bind(step.storage)
        self.api.before_overwrite(step.victims)
        for req, epoch in step.retired:
            rows = self.tables.rows.get(req)
            if rows and rows[0].epoch == epoch:
                self.sources.pop(req, None)
                self.failed_prefills.pop(req, None)
            self.tables.drop(req, epoch)
        for change in step.changes:
            self.tables.apply(change)
        if self.failed_prefills:
            # An async scheduler can already have sent the next chunk. Keep
            # its doomed row out of both publication and the reload protocol.
            rows = step.storage.requests
            rows[:] = [r for r in rows if r.req_id not in self.failed_prefills]
        self.retiring.update(step.releases)
        for key in step.loads:
            if key.req in self.pending:
                raise RuntimeError("Duplicate restore submission")
            target = self.tables.load_target(key, self.geometry.options)
            self.api.validate_load(key.req, key.epoch, key.attempt, key.checkpoint, target.frontier)
            self.pending[key.req] = target
        for key in step.admits:
            rows = self.tables.rows.get(key.req)
            if not rows or rows[0].epoch != key.epoch:
                continue
            source = self.api.source(key.req, key.epoch, rows[0].frontier, key.attempt)
            if source is not None:
                self.sources[key.req] = source
            if key.checkpoint:
                self.api.admitted(key.req, key.checkpoint, key.attempt)
        for req, epoch, end in step.advances:
            rows = self.tables.rows.get(req)
            if rows and rows[0].epoch == epoch:
                self.sources[req] = self.api.source(req, epoch, end, 0)
                self.tables.rows[req] = (replace(rows[0], frontier=end),)
        self.serial = step.serial
        self.step = step

    def isolate_failed_prefills(self, request_ids):
        for row in self.step.storage.requests:
            if row.incomplete_prefill_load:
                self.failed_prefills[row.req_id] = self.tables.rows[row.req_id][0].epoch
        if self.failed_prefills:
            # Keep model/collective shapes. Read only the reserved null pages
            # on every bank. The per-token write slots remain private.
            stage = self.runtime.staging
            for index, req in enumerate(request_ids):
                if req in self.failed_prefills:
                    stage.pages[:, index].zero_()
                    stage.signature = None

    def wait(self, layer):
        if not self.step.storage.requests:
            return
        if self.active:
            raise RuntimeError(f"Unfinished prefill layer {self.active} before {layer}")
        self.api.wait_layers(self.groups[layer])
        self.active = layer

    def after_attention(self, layer):
        """Enqueue D2H, then refill the bank after all device readers."""
        if self.active is None or self.transfer is not None:
            return
        if layer != self.active:
            raise RuntimeError("SFA and prefill bank cursors diverged")
        import torch

        event = torch.npu.Event()
        event.record(torch.npu.current_stream())
        names = self.groups[layer]
        self.api.save_layers(names, self.caches, event)
        self.transfer = names

    def finish_layer(self, layer):
        if self.active is None:
            return
        if layer != self.active:
            raise RuntimeError("Unmatched Falcon prefill save")
        # The context-parallel tail can have no local attention rows.
        self.after_attention(layer)
        self.api.finish_layers(self.transfer)
        self.transfer = self.active = None

    def finalize(self):
        if self.active:
            raise RuntimeError(f"Missing final save for {self.active}")
        self.api.finalize()
        if self.step.windows:
            completed = self.api.completed_windows()
            for save in self.step.windows:
                if save.restored:
                    # All ranks must still own the same admitted source after
                    # the last-token replay. A missing save is never a hit.
                    source = self.api.source(save.req, save.epoch, save.end, 0)
                    if source is None or self.sources.get(save.req) is not source:
                        raise RuntimeError(f"Stale restored window for {save.req}")
                elif self.rank == 0 and completed.get(save.req, 0) < save.end:
                    raise RuntimeError(f"Unconfirmed decode window for {save.req}")
                if self.rank == 0:
                    self.saves.append(save)

    def collect(self, finished):
        sends, receives = self.api.finished(finished)
        if self.runtime and self.runtime.graph:
            self.pending_source_fences = self.runtime.graph.poll()
        for req in receives:
            key = self.pending.pop(req).key
            status = self.api.completion(req, key.epoch, key.attempt)
            self.receipts.append(Receipt(key, self.rank, status))
        for req in sends:
            epoch = self.retiring.pop(req, None)
            if epoch is not None:
                self.released.append((req, epoch, self.rank))

    def report(self):
        publication = self.api.publication() if self.prefill else None
        checkpoints = self.api.checkpoints() if self.store.checkpoint else ()
        if not (
            publication
            or checkpoints
            or self.receipts
            or self.saves
            or self.released
            or self.pending_source_fences
            or self.failed_prefills
        ):
            return None
        report = Report(
            tuple(self.receipts),
            tuple(checkpoints),
            tuple(self.saves),
            publication,
            tuple(self.released),
            self.pending_source_fences,
            frozenset(self.failed_prefills.items()),
        )
        self.receipts.clear()
        self.saves.clear()
        self.released.clear()
        self.pending_source_fences = False
        return report
