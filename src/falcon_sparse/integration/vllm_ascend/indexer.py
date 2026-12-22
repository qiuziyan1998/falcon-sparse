# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Request-owned indexer. The other ranks receive global logical token IDs."""

import torch.distributed as dist
from vllm.distributed.parallel_state import get_dcp_group
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend, AscendSFAIndexerMetadataBuilder


class FalconIndexerBuilder(AscendSFAIndexerMetadataBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Group 1 already has global sequence columns, independently placed
        # on the owner. It must never be expanded from the G0 DCP table.
        self.use_dcp = False

    def _build_cache_scatter_indices(self, *args, **kwargs):
        # Falcon writes key and scale together using its final 1-D slot mapping.
        return None


class FalconIndexer(AscendSFAIndexerBackend):
    @staticmethod
    def get_builder_cls():
        return FalconIndexerBuilder

    def write_cache(self, k_li, k_li_scale, slot_mapping, cache_scatter_indices=None):
        # The null block also has positive offsets. The metadata adapter
        # marks every such row -1 before this joint key+scale scatter.
        from falcon_sparse.backends.ascend.ops import store_keys

        store_keys(slot_mapping, k_li, k_li_scale, self.k_cache.kv_cache)

    def forward(self, hidden_states, q_c, k_hidden_states, indexer_metadata, compute_topk=True):
        owner = getattr(indexer_metadata, "falcon_owner", None)
        if owner is None:
            return super().forward(
                hidden_states, q_c, k_hidden_states, indexer_metadata, compute_topk
            )
        # Gather the producer's Q/K rows together. All heads are already
        # replicated on GLM. Invalid rows have no cache slot and zero KV length.
        take = owner.take
        hidden = hidden_states.index_select(0, take)
        key = hidden if hidden_states is k_hidden_states else k_hidden_states.index_select(0, take)
        if compute_topk:
            if isinstance(q_c, tuple):
                q_c = tuple(x.index_select(0, take) for x in q_c)
            else:
                q_c = q_c.index_select(0, take)
        local = super().forward(hidden, q_c, key, indexer_metadata, compute_topk)
        if not compute_topk:
            return None
        group = get_dcp_group()
        packet = local.contiguous().view(len(take), 1, self.topk_tokens)
        gathered = packet.new_empty((group.world_size * len(take), 1, self.topk_tokens))
        dist.all_gather_into_tensor(gathered, packet, group=group.device_group)
        return gathered
