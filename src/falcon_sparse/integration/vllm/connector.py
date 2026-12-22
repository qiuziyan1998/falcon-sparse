# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Public vLLM V1 connectors. Import no storage or NPU runtime at discovery."""

from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)


class _Connector(KVConnectorBase_V1, SupportsHMA):
    supports_composite_kv_loads = True
    supports_composite_kv_saves = True
    prefill = False

    @classmethod
    def get_ascend_sfa_provider(cls):
        from falcon_sparse.integration.vllm_ascend.provider import Provider

        return Provider()

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        return KVCacheAccess.REGISTERS

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config):
        return cls.prefill

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config):
        return False

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        from falcon_sparse.storage.falcon_kv import Storage

        worker = role == KVConnectorRole.WORKER
        self.store = Storage(vllm_config, role, kv_cache_config, worker)
        if worker:
            from vllm.distributed.parallel_state import get_tp_group

            from .worker import Worker

            self.worker = Worker(self.store, kv_cache_config.geometry, get_tp_group().rank_in_group)
        else:
            from .controller import Controller

            self.controller = Controller(
                self.store, vllm_config.parallel_config.tensor_parallel_size
            )

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        self.controller.bind(kv_cache_manager)

    def has_pending_push_work(self):
        return self.controller.busy()

    def has_pending_block_frees(self):
        return bool(self.controller.retiring) or any(
            load.cancelled for load in self.controller.pending.values()
        )

    def may_load_async(self, request):
        return not self.prefill

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return self.controller.match(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.controller.allocated(request)

    def update_state_before_preempt(self, request, block_ids, num_computed_tokens):
        return self.controller.preempt(request, num_computed_tokens)

    def build_connector_meta(self, scheduler_output):
        return self.controller.plan(scheduler_output, self.requests)

    def request_finished_all_groups(self, request, block_ids):
        return self.controller.finish(request)

    def register_kv_caches(self, kv_caches):
        self.worker.register(kv_caches)

    def handle_preemptions(self, kv_connector_metadata):
        self.worker.begin(kv_connector_metadata)

    def start_load_kv(self, forward_context, **kwargs):
        self.store.api.start(kwargs.get("attn_metadata", forward_context.attn_metadata))
        if self.prefill:
            self.worker.isolate_failed_prefills(kwargs.get("request_ids", ()))

    def wait_for_layer_load(self, layer_name):
        if self.prefill:
            self.worker.wait(layer_name)

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        if self.prefill:
            self.worker.finish_layer(layer_name)

    def get_finished(self, finished_req_ids):
        self.worker.collect(finished_req_ids)
        # The scheduler publishes request-only completions after scoped rank votes.
        return None, None

    def wait_for_save(self):
        self.worker.finalize()

    def build_connector_worker_meta(self):
        return self.worker.report()

    def clear_connector_metadata(self):
        self.store.api.unbind()
        super().clear_connector_metadata()

    def shutdown(self):
        if self.role == KVConnectorRole.WORKER and getattr(self.worker, "runtime", None):
            self.worker.runtime.close()
        self.store.api.close()


class FalconPrefillConnector(_Connector):
    prefill = True


class FalconDecodeConnector(_Connector):
    pass
