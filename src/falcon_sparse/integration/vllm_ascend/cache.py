# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""The layer manifest survives V2's worker-to-scheduler spec projection."""

import logging
from dataclasses import dataclass, fields

import torch
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec

from falcon_sparse.config import BLOCK, Geometry
from falcon_sparse.core.policy import ceil_div
from falcon_sparse.integration.vllm.options import options_for

ALIGNMENT = 2 * 1024 * 1024
logger = logging.getLogger(f"vllm.{__name__}")


def bytes_per_parent(g: Geometry) -> int:
    return g.slots_per_parent * g.payload_bytes(0)


def _index_parents(g: Geometry, n: int) -> int:
    # A single sequence has to fit entirely on one rank.
    count = ceil_div(n, BLOCK * g.layout(1).indexer_blocks_per_bundle)
    return ceil_div(count * g.lanes, g.slots_per_parent) if g.options.prefill else count


@dataclass(frozen=True, kw_only=True)
class MainSpec(AscendMLAAttentionSpec):
    geometry: Geometry

    def max_memory_usage_bytes(self, vllm_config) -> int:
        # The engine sums groups in physical units, while V2 table widths
        # continue using the logical max_num_blocks_per_req implementation.
        g = self.geometry
        n = vllm_config.model_config.max_model_len
        layout = g.layout(1)
        bundle = layout.latent_blocks_per_bundle
        main = ceil_div(n, BLOCK * g.options.dcp * bundle)
        if g.options.prefill:
            main = ceil_div(g.lanes * main, g.slots_per_parent)
        elif n > g.options.plan.scratch_tokens:
            # A verified prefix needs scratch, the last restored parent and
            # possibly its successor for last-token replay and draft lookahead.
            compact = g.options.plan.reserved_pages(bundle) // bundle + 2
            if g.options.dcp == 1:
                compact = min(main, compact)  # Scratch aliases the leading live pages.
            # Short resident loads fit inside scratch. Only a permissive
            # decoder can admit a long prompt for dense local prefill.
            main = compact if g.options.require_prefix else max(main, compact)
        # Round both groups together. Core charges the null block and
        # IndexSpec charges the indexer's share of the same physical pool.
        index = _index_parents(g, n)
        total = ceil_div(g.bytes_required(main + index), bytes_per_parent(g))
        return (total - 1 - index) * self.page_size_bytes


@dataclass(frozen=True, kw_only=True)
class IndexSpec(AscendSFAIndexerCacheSpec):
    geometry: Geometry

    def max_memory_usage_bytes(self, vllm_config) -> int:
        n = vllm_config.model_config.max_model_len
        return _index_parents(self.geometry, n) * self.page_size_bytes


@dataclass(kw_only=True)
class FalconCacheConfig(KVCacheConfig):
    geometry: Geometry

    @property
    def usable_parents(self) -> int:
        return self.geometry.capacity(self.num_blocks * bytes_per_parent(self.geometry))

    def log_capacity(self) -> None:
        g = self.geometry
        details = ""
        if g.options.indexer_bundle_factor != 1:
            layout = g.layout(1)
            details = (
                f" indexer_bundle_factor={g.factor} latent_pages={layout.latent_blocks_per_bundle}"
                f" indexer_pages={layout.indexer_blocks_per_bundle}"
            )
        logger.info(
            "Falcon KV %s: DCP=%d parents=%d usable=%d bytes_per_parent=%d "
            "main_layers=%d indexers=%d c8=%d banks=%d%s",
            g.options.role,
            g.options.dcp,
            self.num_blocks,
            self.usable_parents,
            bytes_per_parent(g),
            len(g.main),
            len(g.index),
            len(g.c8),
            g.options.banks,
            details + (" temporal_layer_pool=1" if g.options.shared_layer_pool else ""),
        )


class FalconCacheBuilder(DefaultKVCacheConfigBuilder):
    def get_kv_cache_groups(self, vllm_config, kv_cache_spec, *, resolve_dcp_interleave=True):
        opts = options_for(vllm_config)
        main = []
        index = []
        c8 = set()
        draft = set()
        for name, spec in kv_cache_spec.items():
            if spec.block_size != BLOCK or spec.num_kv_heads != 1:
                raise ValueError(f"Falcon requires 128-token, single-head pages ({name})")
            if spec.is_draft:
                draft.add(name)
            if isinstance(spec, AscendSFAIndexerCacheSpec):
                if spec.cache_sparse_li_c8:
                    if (
                        spec.dtype != torch.int8
                        or spec.scale_dim != 1
                        or spec.scale_dtype != torch.float16
                    ):
                        raise ValueError(f"Unsupported Falcon C8 indexer {name}")
                    c8.add(name)
                elif spec.dtype != torch.bfloat16 or spec.scale_dim:
                    raise ValueError(f"Unsupported Falcon indexer dtype for {name}")
                if spec.head_size != 128:
                    raise ValueError("Falcon expects a 128-wide indexer")
                index.append(name)
            elif isinstance(spec, AscendMLAAttentionSpec):
                if (
                    spec.dtype != torch.bfloat16
                    or spec.head_size != 576
                    or spec.scale_dim
                    or spec.store_on_host
                ):
                    raise ValueError(f"Falcon expects BF16 latent/RoPE pages in {name}")
                if opts.dcp > 1 and not spec.dcp_sharded:
                    raise ValueError("Use the same DCP width for the target and MTP")
                main.append(name)
            else:
                raise ValueError(f"Unsupported Falcon cache spec {type(spec).__name__} for {name}")
        geometry = Geometry(
            opts, tuple(main), tuple(index), frozenset(c8), frozenset(draft), ALIGNMENT
        )
        groups = []
        for kind, names in ((MainSpec, main), (IndexSpec, index)):
            layers = {}
            for name in names:
                spec = kv_cache_spec[name]
                args = {f.name: getattr(spec, f.name) for f in fields(spec) if f.init}
                if kind is IndexSpec:
                    args.update(dcp_sharded=False, sfa_dcp_replicated_indexer_size=1)
                args.update(geometry=geometry)
                layers[name] = kind(**args)
            wrapped = UniformTypeKVCacheSpecs(block_size=BLOCK, kv_cache_specs=layers)
            groups.append(
                KVCacheGroupSpec(names, wrapped, is_eagle_group=bool(draft.intersection(names)))
            )
        return groups

    def _get_pool_bytes_per_block(self, vllm_config, kv_cache_groups):
        return bytes_per_parent(kv_cache_groups[0].kv_cache_spec.first_spec.geometry)

    def get_kv_cache_config_from_groups(self, vllm_config, kv_cache_groups, num_blocks):
        g = kv_cache_groups[0].kv_cache_spec.first_spec.geometry
        tensors = [
            KVCacheTensor(
                size=stride * g.slots_per_parent * num_blocks,
                layers=list(names),
                layer_stride=0,
                block_stride=stride * g.slots_per_parent,
            )
            for names, stride in g.backing()
        ]
        config = FalconCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=kv_cache_groups,
            geometry=g,
            prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
        )
        # Physical zeroing happens in the worker with translated rows. Logical
        # scheduler handles must never reach V2's dense block-zeroing kernel.
        config.needs_kv_cache_zeroing = False
        return config
