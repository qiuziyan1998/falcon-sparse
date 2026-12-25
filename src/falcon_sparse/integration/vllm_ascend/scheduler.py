# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Preserve Ascend's recompute policy and stale-output bookkeeping."""

from vllm_ascend.core.recompute_scheduler import AsyncRecomputeScheduler, RecomputeScheduler

from falcon_sparse.integration.vllm.scheduler import FalconScheduler


class DecodePolicy(FalconScheduler):
    supports_checkpoint_restore_retry = True

    def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):
        # Resets run outside schedule(), so no step owns a recompute response.
        if reset_running_requests and not self.falcon.prepare_reset(self.running):
            return False
        return super().reset_prefix_cache(reset_running_requests, reset_connector)

    def _limit_replay_tokens(self, request, num_tokens):
        width = self.falcon.options.plan.target_rows
        if num_tokens > width:
            a = self.falcon.pool.active.get(request.request_id)
            if a and a.offer.frontier:
                return width
        return num_tokens

    def _preemption_victim_index(self, request, first_unscheduled):
        def helps(candidate):
            lane = self.falcon.lanes.get(candidate)
            return (lane is None or not lane.saving) and self.falcon.pool.helpful(
                request.request_id, candidate
            )

        return super()._preemption_victim_index(request, first_unscheduled, helps=helps)


class DecodeScheduler(DecodePolicy, RecomputeScheduler):
    pass


class AsyncDecodeScheduler(DecodePolicy, AsyncRecomputeScheduler):
    pass
