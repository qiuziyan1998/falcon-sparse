# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Preserve Ascend's recompute policy and stale-output bookkeeping."""

from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm_ascend.core.recompute_scheduler import AsyncRecomputeScheduler, RecomputeScheduler

from falcon_sparse.integration.vllm.scheduler import FalconScheduler


class DecodePolicy(FalconScheduler):
    supports_checkpoint_restore_retry = True

    def _limit_replay_tokens(self, request, num_tokens):
        if num_tokens > 1 + self.num_spec_tokens:
            a = self.falcon.pool.active.get(request.request_id)
            if a and a.offer.frontier:
                return 1 + self.num_spec_tokens
        return num_tokens

    def _preemption_victim_index(self, request, first_unscheduled):
        priority = self.policy == SchedulingPolicy.PRIORITY

        def useful(index):
            other = self.running[index]
            lane = self.falcon.lanes.get(other.request_id)
            return (
                self._request_blocks_can_be_freed(other)
                and (lane is None or not lane.saving)
                and self.falcon.pool.helpful(request.request_id, other.request_id)
            )

        if priority:
            return max(
                filter(useful, range(len(self.running))),
                key=lambda i: (self.running[i].priority, self.running[i].arrival_time),
                default=None,
            )
        return next(filter(useful, range(len(self.running) - 1, first_unscheduled - 1, -1)), None)


class DecodeScheduler(DecodePolicy, RecomputeScheduler):
    pass


class AsyncDecodeScheduler(DecodePolicy, AsyncRecomputeScheduler):
    pass
