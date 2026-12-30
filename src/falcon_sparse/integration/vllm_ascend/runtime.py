# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""One runner's physical views, resident history and graph pointer ownership."""

from copy import copy
from dataclasses import replace

import numpy as np
import torch

from falcon_sparse.config import BLOCK, TOPK, indexer_ids
from falcon_sparse.runtime.staging import Staging


def slot_ids(table, rows, positions):
    """Map global token positions to bank/owner pages. Never write page zero."""
    valid = (rows >= 0) & (positions >= 0)
    page = positions // BLOCK
    addr = torch.where(valid, rows * table.shape[-1] + page, 0)
    block = table.flatten(-2).index_select(-1, addr)
    return torch.where(valid & (block > 0), block.long() * BLOCK + positions % BLOCK, -1)


class Runtime:
    def __init__(self, g, max_seq, max_reqs, max_tokens, rank, device, *, method=None):
        self.g = g
        self.rank = rank
        self.device = device
        self.max_seq = max_seq
        self.staging = Staging(g, max_seq, max_reqs, max_tokens, device)
        self.pipeline = None
        if not g.options.prefill:
            from falcon_sparse.backends.ascend.pipeline import Pipeline

            self.pipeline = Pipeline(g, self.staging.capacity, device, rank, method)
        self._fixed = {}
        self.worker = None
        self.graph = None
        self.inputs = None

    def attach(self, cache, caches, worker):
        if self.g != cache.geometry:
            raise ValueError("Profiled and allocated Falcon layer manifests differ")
        self.worker = worker
        stage = self.staging
        stage.signature = None
        mapping = indexer_ids(self.g, cache.usable_parents)
        if mapping:
            stage.map = np.asarray(mapping, dtype=np.int32)
        if not self.g.options.prefill:
            from falcon_sparse.storage.graph import GraphSources

            chunk = worker.api.chunk if worker else BLOCK
            self.graph = GraphSources(
                caches, self.g.main, stage.capacity, self.max_seq, chunk, self.device
            )

    def _save(self, name, tensor, *, request=False):
        # These pointers are arguments of a captured graph. Temporary values
        # computed in prepare_attn are never allowed to escape as graph inputs.
        if name not in self._fixed:
            size = self.staging.capacity + 1 if request else self.staging.tokens
            self._fixed[name] = tensor.new_empty((size, *tensor.shape[1:]))
        out = self._fixed[name][: len(tensor)]
        out.copy_(tensor)
        return out

    def _indexer(self, meta, bank, c8, n, t, owner, lengths):
        stage = self.staging
        m = copy(meta)
        if owner is not None:
            m.actual_seq_lengths_key = m.seq_lens = lengths
            m.cum_query_lens = m.actual_seq_lengths_query = owner.ends
            m.falcon_owner = owner
            m.cos = self._save(("owner_cos", c8), m.cos.index_select(0, owner.take))
            m.sin = self._save(("owner_sin", c8), m.sin.index_select(0, owner.take))
        plane = stage.index_planes[bank, c8]
        m.slot_mapping = stage.slots[plane, :t]
        m.block_table = stage.pages[plane, :n]
        return m

    def prepare(self, metadata):
        """Called by V2 after all ordinary metadata builders, before any replay."""
        g = self.g
        main = next(metadata[name] for name in g.main if name in metadata)
        n, t = len(main.seq_lens), main.num_input_tokens
        inputs, self.inputs = self.inputs, None
        stage = self.staging
        if inputs is None:
            batch = stage.stage(n, t)
        else:
            # Resolve V2's final row order exactly once. Staging only sees
            # stable slots, query offsets and worker-local physical tables.
            ids = tuple(inputs.req_ids[: inputs.num_reqs])
            slots = tuple(inputs.idx_mapping_np[: len(ids)])
            starts = tuple(inputs.query_start_loc_np[: len(ids) + 1])
            rows = tuple(self.worker.tables.rows[req] for req in ids)
            batch = stage.stage(n, t, ids, slots, starts, rows, self.rank)
        if batch is not None:
            batch.positions = main.positions
            if inputs is None:
                batch.transfers = self.graph.view(n)
            else:
                sources = tuple(self.worker.sources.get(req) for req in ids)
                if any(
                    row[0].frontier and source is None
                    for row, source in zip(rows, sources, strict=True)
                ):
                    raise RuntimeError("A compact row reached attention before source admission")
                batch.transfers = self.graph.bind(n, ids, sources)
            if g.options.dcp > 1:
                local = main.dcp_context.seq_lens
                if local is None:
                    from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

                    local = get_dcp_local_seq_lens(
                        main.seq_lens,
                        dcp_size=g.options.dcp,
                        dcp_rank=self.rank,
                        cp_kv_cache_interleave_size=BLOCK,
                    )
                lengths = self._save("lengths", local[:n] + batch.origins, request=True)

        owner = batch.owner if batch is not None else None
        index_reqs, index_positions, index_lens = n, main.positions, None
        if owner is not None:
            index_reqs = len(owner.seq)
            index_positions = main.positions.index_select(0, owner.take)
            lens = main.seq_lens.index_select(0, owner.seq).masked_fill_(~owner.present, 0)
            index_lens = self._save("owner_lens", lens, request=True)
        k = len(index_positions)
        stage.slots[:, :k].copy_(slot_ids(stage.pages, stage.by_token[:k], index_positions))

        exchange = None
        # Only live, unpadded prefill metadata owns these temporary lengths.
        # Captures and padded dummy passes keep the engine's fixed views.
        if (
            g.options.prefill_query_parallel
            and inputs is not None
            and t >= TOPK
            and main.num_actual_tokens == t
        ):
            from vllm.distributed.parallel_state import get_tp_group

            from falcon_sparse.backends.ascend.prefill import PrefillExchange

            group = get_tp_group()
            if group.world_size > 1:
                exchange = PrefillExchange(group, t, main.cum_query_lens, main.seq_lens)

        # Only distinct physical views need separate metadata objects.
        views = {}
        for name in g.main:
            if name not in metadata:
                continue
            base = metadata[name]
            bank = stage.banks[name]
            key = (id(base), bank)
            if key not in views:
                m = copy(base)
                m.falcon_runtime = self
                m.falcon_batch = batch
                m.block_table = stage.main[bank, :n]
                if g.options.prefill:
                    m.slot_mapping = stage.slots[bank, :t]
                    m.falcon_exchange = exchange
                elif g.options.dcp > 1:
                    m.dcp_context = replace(
                        base.dcp_context, block_table=m.block_table, seq_lens=lengths
                    )
                views[key] = m
            metadata[name] = views[key]
        for name in g.index:
            if name not in metadata:
                continue
            base = metadata[name]
            bank = stage.banks[name]
            c8 = name in g.c8
            key = (id(base), bank, c8)
            if key not in views:
                views[key] = self._indexer(base, bank, c8, index_reqs, k, owner, index_lens)
            metadata[name] = views[key]

    def close(self):
        if self.graph is not None:
            self.graph.close()
