# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Carry late handoff reports through the V2 deferred-finalization boundary."""


class ForwardConnector:
    def __init__(self, active):
        self.active = active
        self.deferred = None

    def __getattr__(self, name):
        return getattr(self.active, name)

    def post_forward(self, finished_req_ids, defer_finalize=False):
        out = self.active.post_forward(finished_req_ids, defer_finalize)
        if defer_finalize:
            self.deferred = out
        return out

    def finalize_step(self):
        self.active.finalize_step()
        out, self.deferred = self.deferred, None
        if out is not None:
            extra = self.active.kv_connector.build_connector_worker_meta()
            if extra:
                before = out.kv_connector_worker_meta
                out.kv_connector_worker_meta = before.aggregate(extra) if before else extra
