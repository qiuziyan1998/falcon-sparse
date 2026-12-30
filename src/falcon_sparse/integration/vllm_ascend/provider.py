# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""CPU-safe construction hooks for the vLLM-Ascend 0.34 SFA backend."""

import json

from falcon_sparse.config import BLOCK, TOPK
from falcon_sparse.integration.vllm.options import options_for


class Provider:
    api_version = 1
    # Select on the provider, never through a user-supplied import path.
    resident_method = "falcon_sparse.backends.ascend.resident.Planner"
    accounts_for_physical_pool = True
    cache_builder = "falcon_sparse.integration.vllm_ascend.cache.FalconCacheBuilder"

    @classmethod
    def signature(cls, config) -> str:
        opts = options_for(config)
        p = config.parallel_config
        transfer = config.kv_transfer_config
        if (transfer.kv_connector, transfer.kv_role) not in (
            ("FalconPrefillConnector", "kv_producer"),
            ("FalconDecodeConnector", "kv_consumer"),
        ):
            raise ValueError("Use FalconPrefillConnector on P and FalconDecodeConnector on D")
        if transfer.kv_load_failure_policy != "fail":
            raise ValueError("Use kv_load_failure_policy=fail for Falcon's two-group cache")
        if config.cache_config.enable_prefix_caching:
            raise ValueError(
                "Use --no-enable-prefix-caching. Falcon-KV owns external prefix lookup"
            )
        if p.prefill_context_parallel_size != 1 or p.pipeline_parallel_size != 1:
            raise ValueError("Falcon requires PCP=1 and PP=1")
        if opts.dcp > 1 and (
            p.tensor_parallel_size != opts.dcp or p.cp_kv_cache_interleave_size != BLOCK
        ):
            raise ValueError("Use TP=DCP and --cp-kv-cache-interleave-size 128")
        if config.cache_config.block_size != BLOCK:
            raise ValueError("Set --block-size 128 for Falcon")
        if config.attention_config.hisparse_config is not None:
            raise ValueError("Select only one sparse offload implementation")
        model = config.model_config.hf_text_config
        if getattr(model, "model_type", None) != "glm_moe_dsa" or (
            model.kv_lora_rank,
            model.qk_rope_head_dim,
            model.index_head_dim,
            model.index_topk,
        ) != (512, 64, 128, TOPK):
            raise ValueError("Falcon requires GLM DSA 512+64, 128-wide indexer and Top-2048")
        spec = config.speculative_config
        if spec and (
            spec.method not in ("mtp", "deepseek_mtp")
            or spec.draft_decode_context_parallel_size not in (None, opts.dcp)
        ):
            raise ValueError("Falcon supports one MTP token with matching draft DCP")
        return json.dumps(
            (
                "falcon_sparse",
                cls.resident_method if not opts.prefill else None,
                opts.signature,
                str(config.model_config.dtype),
                config.attention_config.indexer_kv_dtype,
                config.cache_config.cache_dtype,
            )
        )

    @staticmethod
    def configure(config, ascend_config) -> None:
        opts = options_for(config)
        if (
            ascend_config.sparse_kv_offload_config.enabled
            or ascend_config.uses_packed_sfa_main_cache
        ):
            raise ValueError(
                "Falcon needs separate latent and RoPE caches and exclusive offload ownership"
            )
        sched = config.scheduler_config
        if not opts.prefill and not ascend_config.scheduler_config.recompute_scheduler_enable:
            raise ValueError(
                "Enable scheduler_config.recompute_scheduler_enable on the Falcon decoder"
            )
        base = "falcon_sparse.integration."
        prefix = "Async" if sched.async_scheduling else ""
        if opts.prefill:
            expected = f"vllm.v1.core.sched.{'async_' if prefix else ''}scheduler.{prefix}Scheduler"
            selected = f"{base}vllm.scheduler.{prefix}PrefillScheduler"
        else:
            expected = f"vllm_ascend.core.recompute_scheduler.{prefix}RecomputeScheduler"
            selected = f"{base}vllm_ascend.scheduler.{prefix}DecodeScheduler"
        if sched.scheduler_cls not in (None, expected, selected):
            raise ValueError(f"Unsupported Falcon scheduler {sched.scheduler_cls!r}")
        sched.scheduler_cls = selected

    @staticmethod
    def bootstrap(worker):
        if options_for(worker.vllm_config).prefill:
            from falcon_sparse.storage.falcon_kv import bootstrap_prefill

            return bootstrap_prefill(worker)
        from falcon_sparse.storage.falcon_kv import bootstrap_decoder

        return bootstrap_decoder(worker)

    @staticmethod
    def runner():
        from .runner import FalconRunner

        return FalconRunner

    @staticmethod
    def implementation(config):
        from .attention import FalconDCPImpl, FalconSFAImpl

        return (
            FalconDCPImpl
            if config.parallel_config.decode_context_parallel_size > 1
            else FalconSFAImpl
        )

    @staticmethod
    def builder(config):
        from .attention import FalconDCPBuilder, FalconSFABuilder

        return (
            FalconDCPBuilder
            if config.parallel_config.decode_context_parallel_size > 1
            else FalconSFABuilder
        )

    @staticmethod
    def indexer():
        from .indexer import FalconIndexer

        return FalconIndexer

    @staticmethod
    def allocate(config, device, kernel_block_sizes, allocate):
        from falcon_sparse.backends.ascend.memory import allocate_views

        if any(size != BLOCK for size in kernel_block_sizes):
            raise ValueError("Falcon expects 128-token kernel pages")
        return allocate_views(config.geometry, config.usable_parents, device, allocate)
