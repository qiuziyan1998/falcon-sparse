# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""A producer and its shared-index followers execute exactly one resident plan."""

from dataclasses import replace
from typing import Protocol

import torch

from falcon_sparse.config import TOPK
from falcon_sparse.core.plan import layer_schedule

from .resident import Payload, Planner


class ResidentMethod(Protocol):
    """Plan one producer's logical IDs. The pipeline owns copy order and row packing."""

    def allocate_state(self): ...

    def run(self, state, topk, batch, *, packet=None, published=None) -> Payload: ...


class CopyEdge:
    """Only the consumer's private scratch may be overwritten on the copy stream."""

    def __init__(self, stream):
        self.stream = stream
        self.ready = torch.npu.Event()
        self.done = torch.npu.Event()
        main = torch.npu.current_stream()
        self.ready.record(main)
        stream.wait_event(self.ready)
        self.done.record(stream)
        main.wait_event(self.done)

    def launch(self, payload, transfer):
        self.ready.record(torch.npu.current_stream())
        with torch.npu.stream(self.stream):
            self.stream.wait_event(self.ready)
            payload.copy_to(transfer)
            self.done.record(self.stream)

    def join(self):
        torch.npu.current_stream().wait_event(self.done)


class Pipeline:
    """Persistent state is keyed by producer and V2 slot+epoch, never by batch row."""

    def __init__(self, g, capacity, device, rank, method=None):
        o = g.options
        self.geometry = g
        self.width = o.plan.target_rows
        producers = {name for name in g.main if g.sibling(name) in g.index}
        self.steps = layer_schedule(g.main, producers, g.draft, overlap=o.dcp > 1)
        self.rank = rank
        factory = Planner if method is None else method
        self.planner: ResidentMethod = factory(
            capacity, self.width, o.dcp, rank, device, free_slot_first=o.free_slot_first
        )
        self.states = {name: self.planner.allocate_state() for name in g.main if name in producers}
        count = capacity * self.width
        self.ids = torch.empty((count, 1, TOPK), dtype=torch.int32, device=device)
        self.requests = torch.empty(count, dtype=torch.int32, device=device)
        self.boundary = torch.empty_like(self.requests)
        # Independent fences let each capture replay the full chain. They are
        # created outside capture and reused only after a matching join.
        self.edges = {}
        if len(producers) < len(g.main) and o.dcp > 1:
            stream = torch.npu.Stream(device=device)
            self.edges = {
                s.prefetch: CopyEdge(stream) for s in self.steps.values() if s.prefetch is not None
            }

    def prepare(self, layer, raw, batch, published):
        r = batch.states.shape[0]
        ids = self.ids[: r * self.width]
        state = self.states[layer]
        raw = raw.view(-1, 1, TOPK)
        if raw.dtype != torch.int32 or not raw.is_contiguous():
            raise ValueError("Expected contiguous int32 Top-K rows")
        if batch.owner and not batch.long:
            # Consume rank-major storage in-place at the planner boundary,
            # publishing optional *raw* model-order IDs in the same launch.
            can_publish = published is not None and published.shape[0] >= ids.shape[0]
            payload = self.planner.run(
                state, ids, batch, packet=raw, published=published if can_publish else None
            )
            if published is not None and not can_publish:
                self._publish(raw, batch, published)
            return replace(payload, ids=payload.ids[: batch.positions.numel()])
        from .ops import finish_rows, pack_queries

        if batch.owner and published is not None:
            self._publish(raw, batch, published)
        req, bounds = self.requests[: len(ids)], self.boundary[: len(ids)]
        pack_queries(raw, batch, ids, req, bounds)
        payload = self.planner.run(state, ids, replace(batch, requests=req, boundary=bounds))
        result = finish_rows(raw, batch, payload.ids, self.geometry.options.dcp, self.rank)
        return replace(payload, ids=result)

    @staticmethod
    def _publish(raw, batch, published):
        inverse = batch.inverse
        ids = raw.index_select(0, inverse.clamp_min(0))
        ids.masked_fill_(inverse.view(-1, 1, 1) < 0, -1)
        published[: len(ids), :TOPK].view(-1, 1, TOPK).copy_(ids)

    def enter(self, layer):
        edge = self.edges.get(layer)
        if edge:
            edge.join()

    def retrieve(self, layer, raw, batch, published=None):
        step = self.steps[layer]
        if layer == step.producer:
            batch.payload = self.prepare(layer, raw, batch, published)
            batch.producer = layer
        if batch.producer != step.producer or batch.payload is None:
            raise RuntimeError(f"Missing shared Top-K producer for {layer}")
        if layer not in self.edges:
            batch.payload.copy_to(batch.transfers[step.ordinal])
        return batch.payload.ids

    def prefetch(self, layer, batch):
        consumer = self.steps[layer].prefetch
        if consumer:
            self.edges[consumer].launch(
                batch.payload, batch.transfers[self.steps[consumer].ordinal]
            )
