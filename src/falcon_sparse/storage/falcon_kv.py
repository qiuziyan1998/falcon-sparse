# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Falcon-KV boundary. Keep storage imports out of plugin discovery and policy."""

from dataclasses import replace

from falcon_sparse.config import BLOCK
from falcon_sparse.core.allocator import Tables
from falcon_sparse.core.policy import Rejected, ceil_div
from falcon_sparse.core.transfers import LoadKey
from falcon_sparse.integration.vllm.options import options_for


def bootstrap(worker):
    if options_for(worker.vllm_config).prefill:
        return None
    from lmcache.v1.rpc.storage_bootstrap import early_bootstrap_decoder_storage

    handle = early_bootstrap_decoder_storage(worker, external=True)
    if handle is None:
        raise ValueError("Falcon decode requires decoder_storage_mode=process")
    return handle


def manifest(cache, worker: bool):
    from lmcache.v1.sparse_layout import SparseLayout

    g = cache.geometry
    o = g.options
    persistent = ((), ())
    indexer_map = None
    prefill_bundle = None
    if o.prefill:
        layout = g.layout(max(cache.usable_parents, 1))
        prefill_bundle = (
            layout.bundle_multiplier,
            (cache.usable_parents * g.slots_per_parent + 1) * layout.indexer_blocks_per_bundle,
        )
        persistent = tuple(
            tuple(i for i, n in enumerate(names) if n in g.draft) for names in (g.main, g.index)
        )
    elif worker:
        from falcon_sparse.backends.ascend.memory import indexer_ids

        indexer_map = indexer_ids(g, cache.usable_parents)
    return SparseLayout(
        g.main,
        g.index,
        tuple(name in g.c8 for name in g.index),
        o.dcp,
        o.sharded,
        o.banks if o.prefill else 0,
        persistent,
        indexer_map,
        prefill_bundle,
    )


def addresses(t: Tables):
    from lmcache.integration.vllm.sparse_session import Addresses

    return Addresses(t.live, t.index, t.owner, t.epoch)


def request_config(params) -> dict:
    """Only allow public LMCache hints. Checkpoint identity is assigned locally."""
    return {
        k: v
        for k, v in (params or {}).items()
        if k.startswith("lmcache.") and k != "lmcache.local_checkpoint_generation"
    }


class Storage:
    """One session per scheduler or local worker, never shared between roles."""

    def __init__(self, config, role, cache, worker: bool):
        from lmcache.integration.vllm.sparse_session import SparseSession

        self.api = SparseSession(config, role, cache, manifest(cache, worker))
        self.io = self.api.io
        self.chunk = self.api.chunk
        opts = cache.geometry.options
        self.options = (
            replace(opts, require_prefix=True)
            if not opts.prefill and self.io.config.decoder_require_kv_prefix
            else opts
        )
        self.admission = self.api.admission
        self.checkpoint = bool(self.io.config.decode_preemption_checkpoint)
        self.timeout = self.io.config.blocking_timeout_secs
        self.window = 0 if opts.prefill else self.io.decode_window
        if self.window and opts.dcp == 1:
            raise ValueError("Use decode_window_save_window_size=0 on a DCP1 decoder")

    def resident_geometry(self, bundle, max_model_len):
        if self.options.dcp == 1 or not self.io._resident_cold_load_enabled:
            return None
        from lmcache.integration.vllm.dcp import DcpColdLoadGeometry

        pages = ceil_div(self.options.scratch, bundle) * bundle
        return DcpColdLoadGeometry(
            pages * BLOCK * self.options.dcp, max_model_len, self.options.spec_tokens
        )

    def batch(self):
        from lmcache.integration.vllm.vllm_v1_adapter import PreemptionConnectorMetadata

        return PreemptionConnectorMetadata()

    def lookup(self, req: str, tokens, settings: dict, generation: int):
        from lmcache.v1.lookup_client.abstract_client import LookupBusyTimeout

        try:
            return self.api.lookup(req, tokens, settings, generation)
        except LookupBusyTimeout as err:
            raise Rejected("storage_lookup_busy_timeout") from err

    def prefill(self, batch, req, tokens, prompt_len, tables, cached, previous, settings):
        from lmcache.integration.vllm.sparse_session import make_prefill

        row = make_prefill(
            req,
            tokens,
            prompt_len,
            addresses(tables),
            cached,
            previous,
            settings,
            BLOCK,
            self.chunk,
            adapter=self.io,
        )
        if row:
            batch.add_request(row)

    def load(self, batch, key: LoadKey, tokens, prompt_len, tables, ticket, frontier, settings):
        from lmcache.integration.vllm.sparse_session import make_load

        row = make_load(
            key.req,
            tokens,
            addresses(tables),
            ticket,
            key.attempt,
            frontier,
            settings,
            BLOCK,
            self.options.dcp,
            (key.checkpoint, prompt_len) if key.checkpoint else None,
        )
        batch.add_request(row)
        batch.dsa_cold_compact_load_pending = True

    def save(self, batch, req, tokens, tables, start, settings):
        from lmcache.integration.vllm.sparse_session import make_window

        batch.add_request(
            make_window(
                req,
                tokens,
                addresses(tables),
                start,
                settings,
                BLOCK,
                self.options.dcp,
                self.window,
            )
        )

    def snapshot(self, req, generation, prefix, end, frontier, tables, settings):
        from lmcache.integration.vllm.preemption_checkpoint import CaptureSpec, PendingCheckpoint

        address = addresses(tables)
        base = prefix // self.chunk * self.chunk
        return PendingCheckpoint(
            CaptureSpec(
                req,
                generation,
                base,
                end,
                max(base, frontier),
                (address.live[0], address.index[0]),
                settings,
                prefix,
                address.write_layout(self.options.dcp, BLOCK),
            )
        )

    @staticmethod
    def seal(pending, tokens):
        from lmcache.integration.vllm.preemption_checkpoint import SealSpec, choose_checkpoint_end

        c = pending.capture
        end = choose_checkpoint_end(len(tokens), c, pending.captured_end)
        ids = tuple(tokens[:end])
        if not end or len(ids) != end or min(ids) < 0:
            pending.status = "failed"
            pending.cancel_pending = True
            return None
        pending.status = "persisting"
        pending.end = end
        return SealSpec(c.req_id, c.generation, ids)

    @staticmethod
    def handoff(params, terminal, first):
        from lmcache.integration.vllm.sparse_session import handoff

        return handoff(params, terminal, first)
