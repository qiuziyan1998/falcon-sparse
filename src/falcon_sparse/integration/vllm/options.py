# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Translate the configured connector to immutable Falcon options."""

from falcon_sparse.config import Options


def options_for(config) -> Options:
    transfer = config.kv_transfer_config
    extra = transfer.kv_connector_extra_config or {}
    producer = transfer.kv_role == "kv_producer"
    prefix = extra.get("require_prefix", False)
    if type(prefix) is not bool:
        raise ValueError("require_prefix must be boolean")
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
    )
