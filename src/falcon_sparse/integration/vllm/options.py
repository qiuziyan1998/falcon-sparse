# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Translate the configured connector to immutable Falcon options."""

from falcon_sparse.config import Options


def _shared_layer_pool_enabled() -> bool:
    # Keep the planner and connector on the same process-wide switch. The
    # extra config remains available for callers that cannot set an env var.
    import os

    raw = os.getenv("VLLM_ASCEND_DSA_SHARED_LAYER_POOL", "0").strip().lower()
    if raw not in {"0", "1", "false", "true"}:
        raise ValueError(
            "VLLM_ASCEND_DSA_SHARED_LAYER_POOL must be 0/1 or false/true"
        )
    return raw in {"1", "true"}


def _bool_extra(extra: dict, name: str, default: bool) -> bool:
    value = extra.get(name, default)
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.strip().lower() in {"0", "1", "false", "true"}:
        return value.strip().lower() in {"1", "true"}
    raise ValueError(f"{name} must be boolean")


def options_for(config) -> Options:
    import os

    transfer = config.kv_transfer_config
    extra = transfer.kv_connector_extra_config or {}
    producer = transfer.kv_role == "kv_producer"
    prefix = extra.get("require_prefix", False)
    if type(prefix) is not bool:
        raise ValueError("require_prefix must be boolean")
    shared_layer_pool = _bool_extra(
        extra, "shared_layer_pool", _shared_layer_pool_enabled()
    )
    if shared_layer_pool and not producer:
        if os.getenv("VLLM_ASCEND_DSA_SHARED_POOL", "1") != "1":
            raise ValueError(
                "shared_layer_pool requires VLLM_ASCEND_DSA_SHARED_POOL=1"
            )
        if os.getenv("VLLM_ASCEND_DSA_RESIDENT_CACHE", "0") != "1":
            raise ValueError(
                "shared_layer_pool requires VLLM_ASCEND_DSA_RESIDENT_CACHE=1"
            )
        if os.getenv("VLLM_ASCEND_DSA_SHRINK_LATENT", "0") != "2":
            raise ValueError(
                "shared_layer_pool requires VLLM_ASCEND_DSA_SHRINK_LATENT=2"
            )
        if os.getenv("LMCACHE_DECODE_WINDOW_SAVE_WINDOW_SIZE", "0") != "0":
            raise ValueError(
                "shared_layer_pool is incompatible with decode-window saves"
            )
    return Options(
        role="prefill" if producer else "decode",
        dcp=config.parallel_config.decode_context_parallel_size,
        spec_tokens=config.speculative_config.num_speculative_tokens
        if config.speculative_config
        else 0,
        indexer_layout=extra.get("indexer_layout", "replicated"),
        banks=extra.get("banks", 4 if producer else 1),
        require_prefix=prefix,
        free_slot_first=extra.get("free_slot_first", False),
        indexer_bundle_factor=extra.get("indexer_bundle_factor", 1),
        prefill_query_parallel=extra.get("prefill_query_parallel", False),
        shared_layer_pool=shared_layer_pool,
    )
