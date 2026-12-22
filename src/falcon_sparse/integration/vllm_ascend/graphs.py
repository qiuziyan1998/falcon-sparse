# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Pre-capture the balanced DCP packet without restricting request placement."""

from dataclasses import dataclass

from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from falcon_sparse.core.policy import ceil_div


@dataclass(frozen=True)
class _OwnerGraph(BatchExecutionDescriptor):
    owner_requests: int = 0
    owner_tokens: int = 0


class OwnerGraphs:
    """Target and MTP share a routing table but own separate capture maps."""

    def __init__(self, stage):
        self.stage = stage
        self.packed = {}

    def extra_graphs(self, desc):
        n, q = desc.num_reqs, desc.uniform_token_count
        if (
            type(desc) is not BatchExecutionDescriptor
            or not n
            or n == 1
            or not q
            or q > self.stage.width
            or desc.num_tokens != n * q
            or desc.num_ubatches != 1
        ):
            return ()
        r = ceil_div(n, self.stage.geometry.options.dcp)
        narrow = _OwnerGraph(**vars(desc), owner_requests=r, owner_tokens=r * q)
        self.packed[desc] = narrow
        self.stage.owner_buckets[n, desc.num_tokens] = (r, r * q)
        return (narrow,)

    def prepare_capture(self, desc):
        self.stage.capture_capacity = (
            (desc.owner_requests, desc.owner_tokens) if isinstance(desc, _OwnerGraph) else None
        )

    def select(self, desc):
        shape = self.stage.owner_shape
        if shape == (desc.num_reqs, desc.num_tokens):
            return desc
        narrow = self.packed.get(desc)
        if narrow is None or shape != (narrow.owner_requests, narrow.owner_tokens):
            raise RuntimeError("Staged DCP packet does not match the captured attention graph")
        return narrow


def register_owner_graphs(stage, target, speculator):
    if stage.owner is None:
        return
    draft = getattr(speculator, "prefill_cudagraph_manager", None)
    stage.owner_buckets.clear()
    stage.eager_owners = True
    for manager in (target, draft):
        if manager is not None and manager.needs_capture():
            manager.register_full_graph_variants(OwnerGraphs(stage))
            stage.eager_owners = False
