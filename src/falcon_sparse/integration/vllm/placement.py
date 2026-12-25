# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Decoder worker extension for RemoteFill placement and RPC waiting."""

from vllm.distributed import kv_transfer

from .connector import FalconDecodeConnector


class Placement:
    @staticmethod
    def prefer_cooperative_rpc_wait() -> bool:
        """Give the loader time to run only while KV imports are outstanding."""
        if not kv_transfer.has_kv_transfer_group():
            return False
        connector = kv_transfer.get_kv_transfer_group()
        return isinstance(connector, FalconDecodeConnector) and bool(connector.worker.pending)

    def get_mooncake_placement_info(self):
        """Describe only TP0. The proxy addresses local and global DP ranks separately."""
        connector = kv_transfer.get_kv_transfer_group()
        if not isinstance(connector, FalconDecodeConnector) or connector.worker.rank != 0:
            return None
        remote = connector.store.api.placement()
        if remote is None:
            return None
        p = self.vllm_config.parallel_config
        local = p.data_parallel_rank_local
        api_rank = local if p.local_engines_only and local is not None else p.data_parallel_rank
        if remote["dp_rank"] != p.data_parallel_index or remote["tp_rank"] != 0:
            raise RuntimeError("Falcon-KV advertised a different TP0/DP worker")
        return {
            "dp_rank": remote["dp_rank"],
            "api_dp_rank": api_rank,
            "segment": remote.get("destination_remote_session"),
            "remote_fill": remote,
        }
