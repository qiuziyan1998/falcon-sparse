# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Ascend 0.34 SFA adapters. Keep original projections, scoring and DCP merge."""

from vllm_ascend.attention.context_parallel.sfa_cp import (
    AscendSFADCPImpl,
    AscendSFADCPMetadata,
    DCPContext,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadataBuilder

from falcon_sparse.integration.vllm.options import options_for


class FalconSFABuilder(AscendSFAMetadataBuilder):
    def prepare_step_metadata(self, metadata, layer_names, rows, prepared_metadata_ids):
        # Called once after both cache groups have been built. This includes
        # target and single-step MTP metadata when they share input rows.
        key = id(self.falcon)
        if key not in prepared_metadata_ids:
            self.falcon.prepare(metadata)
            prepared_metadata_ids.add(key)


class FalconDCPBuilder(FalconSFABuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kwargs):
        super().__init__(
            kv_cache_spec,
            layer_names,
            vllm_config,
            device,
            metadata_cls=AscendSFADCPMetadata,
            supports_dcp_with_varlen=True,
        )

    def _build_with_metadata_view(self, common_attn_metadata, build_metadata, **kwargs):
        # No replicated block or slot views: the independent indexer owns G1.
        m = build_metadata()
        m.dcp_context = DCPContext(
            m.slot_mapping, m.block_table, common_attn_metadata.dcp_local_seq_lens
        )
        return m


class _Attention:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._falcon = options_for(self.vllm_config)
        if self._falcon.dcp > 1:
            # Local Top-K from the planner already uses the scratch origin.
            # The Ascend DCP backend handles early query gather, noncausal
            # local attention with -1 tails and the max/sum output exchange.
            self._local_topk = True

    def _update_indexcache_topk_indices(self, topk_indices):
        if not self._falcon.sharded:
            super()._update_indexcache_topk_indices(topk_indices)
        # The owner planner publishes raw model-order IDs itself, before remap.

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        runtime = attn_metadata.falcon_runtime
        if not self._falcon.prefill:
            batch = attn_metadata.falcon_batch
            published = (
                self.topk_indices_buffer if self._falcon.sharded and self.use_index_cache else None
            )
            topk_indices = runtime.pipeline.retrieve(
                self.layer_name, topk_indices, batch, published
            )
            runtime.pipeline.prefetch(self.layer_name, batch)
        else:
            exchange = attn_metadata.falcon_exchange
            if exchange is not None:
                ql_nope = exchange.queries(ql_nope)
                q_pe = exchange.queries(q_pe)
                topk_indices = exchange.indices(topk_indices)
                actual_seq_lengths_query = exchange.ends
                actual_seq_lengths_key = exchange.lengths
        result = super()._execute_sparse_flash_attention_process(
            ql_nope,
            q_pe,
            kv_cache,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=block_table,
        )
        if self._falcon.prefill:
            if runtime.worker is not None:
                runtime.worker.after_attention(self.layer_name)
            if exchange is not None:
                del ql_nope, q_pe
                result = exchange.restore(result)
        return result


class FalconSFAImpl(_Attention, AscendSFAImpl):
    pass


class FalconDCPImpl(_Attention, AscendSFADCPImpl):
    gather_before_kv_on_reuse = True

    def _on_query_ready(self, ql_nope, q_pe, attn_metadata):
        super()._on_query_ready(ql_nope, q_pe, attn_metadata)
        # Only shared-index followers have incoming copies. Join after the
        # asynchronous query gather starts and before the first KV write.
        attn_metadata.falcon_runtime.pipeline.enter(self.layer_name)
