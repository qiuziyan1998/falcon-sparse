# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Adapt V2 admission and output reconciliation without duplicating schedule()."""

from vllm.outputs import RequestError
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.request import RequestStatus

from .controller import accepted_kv_end
from .manager import FalconKVCacheManager


class FalconScheduler:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.connector.requests = self.requests
        self.falcon = self.connector.controller
        self.kv_cache_manager.replay_lookahead = self.num_lookahead_tokens

    def _create_kv_cache_manager(self, **kwargs):
        return FalconKVCacheManager(**kwargs)

    def _reserve_parked(self, request):
        pool = self.kv_cache_manager.coordinator.pool
        a = pool.active.get(request.request_id)
        if a:
            end = self.kv_cache_manager.promotion_end(request, a.offer)
            pool.reserve_future(a.request, pool.demand(a.offer, end))

    def _unreserve_parked(self, request):
        self.kv_cache_manager.coordinator.pool.reserve_future(request.request_id, None)

    def _inflight_prefill_reserved_blocks(self):
        for request in self._inflight_prefills:
            self._reserve_parked(request)
        return 0

    def _handle_failed_recving(self, failed_req_ids):
        # P loads synchronously into RUNNING rows. V2's default filter only
        # recognizes asynchronous WAITING_FOR_REMOTE_KVS destinations.
        if self.connector.prefill:
            return failed_req_ids
        return super()._handle_failed_recving(failed_req_ids)

    def _update_waiting_for_remote_kv(self, request):
        if request.request_id in self.falcon.retries:
            self.finished_recving_kv_req_ids.remove(request.request_id)
            self.kv_cache_manager.free(request)
            self.falcon.retry(request)
            return
        super()._update_waiting_for_remote_kv(request)

    def update_from_output(self, scheduler_output, model_runner_output):
        step = scheduler_output.kv_connector_metadata
        windows = self.falcon.before_update(model_runner_output.kv_connector_output)
        results = super().update_from_output(scheduler_output, model_runner_output)
        for save in windows:
            request = self.requests.get(save.req)
            if request is not None:
                blocks = self.falcon.commit_window(save, accepted_kv_end(request))
                if blocks:
                    self.release_retained_kv_blocks(request, blocks)
        if step and step.errors:
            for req, reason in step.errors:
                for r in self.finish_requests(req, RequestStatus.FINISHED_ERROR):
                    results.setdefault(r.client_index, EngineCoreOutputs()).outputs.append(
                        EngineCoreOutput(
                            request_id=req,
                            new_token_ids=[],
                            finish_reason=r.get_finished_reason(),
                            events=r.take_events(),
                            trace_headers=r.trace_headers,
                            error=RequestError("kv_load_error", reason),
                        )
                    )
        return results


class PrefillScheduler(FalconScheduler, Scheduler):
    pass


class AsyncPrefillScheduler(FalconScheduler, AsyncScheduler):
    pass
