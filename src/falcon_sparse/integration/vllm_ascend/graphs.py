# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Pre-capture the balanced DCP packet without restricting request placement."""

from dataclasses import replace

from falcon_sparse.core.policy import ceil_div


class OwnerGraphs:
    """Target and MTP share a routing table but own separate capture maps."""

    def __init__(self, stage, width):
        self.stage = stage
        self.width = width
        self.packed = {}

    def extra_graphs(self, desc):
        n, q = desc.num_reqs, desc.uniform_token_count
        if desc.input_layout is not None:
            raise ValueError("A DCP capture descriptor already has a custom input layout")
        if (
            not n
            or n == 1
            or not q
            or q > self.width
            or desc.num_tokens != n * q
            or desc.num_ubatches != 1
        ):
            return ()
        r = ceil_div(n, self.stage.geometry.options.dcp)
        narrow = replace(desc, input_layout=(r, r * q))
        self.packed[desc] = narrow
        self.stage.owner_buckets[n, desc.num_tokens] = narrow.input_layout
        return (narrow,)

    def prepare_capture(self, desc):
        self.stage.capture_capacity = desc.input_layout if desc is not None else None

    def select(self, desc):
        shape = self.stage.owner_shape
        if shape == (desc.num_reqs, desc.num_tokens):
            return desc
        narrow = self.packed.get(desc)
        if narrow is None or shape != narrow.input_layout:
            raise RuntimeError("Staged DCP packet does not match the captured attention graph")
        return narrow


def register_owner_graphs(stage, target, speculator):
    if stage.owner is None:
        return
    draft = getattr(speculator, "prefill_cudagraph_manager", None)
    stage.owner_buckets.clear()
    stage.eager_owners = True
    plan = stage.geometry.options.plan
    managers = [(target, plan.target_rows)]
    if plan.draft_rows:
        managers.append((draft, plan.draft_rows[0]))
    for manager, width in managers:
        if manager is not None and manager.needs_capture():
            manager.register_full_graph_variants(OwnerGraphs(stage, width))
            stage.eager_owners = False
