# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Optional collective RPC used by the Falcon-Infer RemoteFill proxy."""


class Placement:
    def get_mooncake_placement_info(self):
        """Describe only TP0. The proxy addresses local and global DP ranks separately."""
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        from .connector import FalconDecodeConnector

        connector = get_kv_transfer_group()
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
