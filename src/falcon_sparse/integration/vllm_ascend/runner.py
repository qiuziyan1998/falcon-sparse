# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Translate changes before the V2 batch writer, then bind its final row order."""

import torch
from vllm.distributed.kv_transfer import has_kv_transfer_group
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm_ascend.sfa_provider import get_sfa_provider
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

from falcon_sparse.integration.vllm.forward import ForwardConnector
from falcon_sparse.integration.vllm.translate import local_blocks, translate

from .cache import FalconCacheBuilder
from .graphs import register_owner_graphs
from .runtime import Runtime
from .zero import Zeroer


class FalconRunner(NPUModelRunner):
    falcon = None
    falcon_zero = None

    def _reserve(self, g):
        if self.falcon is None:
            method = None
            if not g.options.prefill:
                provider = get_sfa_provider(self.vllm_config)
                method = resolve_obj_by_qualname(provider.resident_method)
            self.falcon = Runtime(
                g,
                self.max_model_len,
                self.max_num_reqs,
                self.max_num_tokens,
                self.dcp_rank,
                self.device,
                method=method,
            )

    @torch.inference_mode()
    def profile_run(self, randomize_inputs=False):
        # Ascend profiles with attention skipped. Allocate persistent resident
        # state inside the measurement before vLLM spends the remainder on KV.
        groups = FalconCacheBuilder().get_kv_cache_groups(
            self.vllm_config, self.get_kv_cache_spec()
        )
        self._reserve(groups[0].kv_cache_spec.first_spec.geometry)
        super().profile_run(randomize_inputs=randomize_inputs)

    def initialize_kv_cache(self, kv_cache_config, kv_cache_allocation_context=None):
        self._reserve(kv_cache_config.geometry)
        super().initialize_kv_cache(kv_cache_config, kv_cache_allocation_context)
        active = getattr(self.kv_connector, "kv_connector", None)
        if active:
            worker = active.worker
            caches = worker.caches
            self.kv_connector = ForwardConnector(self.kv_connector)
            worker.runtime = self.falcon
        else:
            worker = None
            layers = self.compilation_config.static_forward_context
            caches = {n: layers[n].kv_cache for n in self.falcon.g.main}
        self.falcon.attach(kv_cache_config, caches, worker)
        register_owner_graphs(self.falcon.staging, self.cudagraph_manager, self.speculator)
        registry = getattr(self, "jit_warmup_registry", None)
        if registry is not None:
            from falcon_sparse.backends.ascend.ops import register_warmup

            with registry.activate():
                register_warmup(self.falcon.g, self.dcp_rank)
                if self.falcon.pipeline is not None:
                    warm = getattr(self.falcon.pipeline.planner, "register_warmup", None)
                    if warm is not None:
                        warm(self.falcon.g, self.dcp_rank)
        if worker and self.falcon.g.c8:
            self.falcon_zero = Zeroer(self, self.falcon)
        for group_list in [*self.attn_groups, *getattr(self.speculator, "attn_groups", ())]:
            for group in group_list:
                for builder in group.metadata_builders:
                    if callable(getattr(builder, "prepare_step_metadata", None)):
                        builder.falcon = self.falcon
        if self.adaptive_verification is not None:
            raise ValueError("Falcon requires a fixed verification width")

    @torch.inference_mode()
    def execute_model(
        self, scheduler_output, intermediate_tensors=None, dummy_run=False, *args, **kwargs
    ):
        self.falcon_overwrite = ()
        if self.falcon is not None:
            self.falcon.inputs = None
        if not dummy_run and scheduler_output.kv_connector_metadata is not None:
            worker = self.falcon.worker
            step = scheduler_output.kv_connector_metadata
            worker.begin(step)
            if self.falcon.graph and (step.retired or step.advances or step.admits):
                self.falcon.graph.collect(worker.sources)
            if self.falcon_zero:
                self.falcon_zero.reset(step)
            scheduler_output, self.falcon_overwrite = translate(scheduler_output, worker.tables)
        return super().execute_model(
            scheduler_output, intermediate_tensors, dummy_run, *args, **kwargs
        )

    def _can_skip_spec_cpu_length_sync(self) -> bool:
        # GLM's one-step draft reuses target SFA metadata. Both SFA and
        # Lightning Indexer use exact device lengths and positions. V2's CPU
        # upper bound suffices for batch classification after a rejection.
        if (
            self.falcon is not None
            and not self.falcon.g.options.prefill
            and self.falcon.g.options.spec_tokens == 1
            and not self.sync_spec_pp_cpu_counts
            and not self.use_fia
            and self.adaptive_verification is None
            and getattr(self.speculator, "can_reuse_target_attn_metadata", False)
        ):
            return True
        return super()._can_skip_spec_cpu_length_sync()

    def update_requests(self, scheduler_output):
        super().update_requests(scheduler_output)
        for req in self.falcon_overwrite:
            index = self.req_states.req_id_to_index.get(req)
            if index is not None:
                row = self.falcon.worker.tables.rows[req][0]
                self.block_tables.append_block_ids(index, local_blocks(row), overwrite=True)

    def prepare_attn(self, input_batch):
        result = super().prepare_attn(input_batch)
        if not has_kv_transfer_group():
            # V2 sampler warmup uses real scheduled rows with the connector
            # disabled. Warm the normal table kernels but never expose those
            # synthetic block IDs to Falcon's shared physical cache.
            return self.prepare_dummy_attn(input_batch)
        self.falcon.inputs = input_batch
        return result
