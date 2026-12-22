# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""V2 sampler warmup uses scheduled requests without a serving allocation."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from test_rows import inputs, metadata
from test_scheduler import serving_config
from vllm.distributed.kv_transfer import kv_transfer_state
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
from vllm.v1.worker.gpu.warmup import warmup_kernels

from falcon_sparse.backends.ascend import pipeline
from falcon_sparse.integration import vllm_ascend
from falcon_sparse.integration.vllm.forward import ForwardConnector
from falcon_sparse.integration.vllm_ascend.runtime import Runtime
from falcon_sparse.runtime.tables import WorkerTables

pytestmark = pytest.mark.engine


@pytest.mark.parametrize("prefill", [True, False])
def test_v2_sampler_warmup_uses_null_slots(monkeypatch, prefill):
    cfg, cache = serving_config(p=prefill, mtp=True)
    g = cache.geometry
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(pipeline, "Pipeline", lambda *args: None)
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", None)
    active = ActiveKVConnector.__new__(ActiveKVConnector)
    active.kv_connector = object()
    active.set_disabled(False)
    slots = BlockTables.__new__(BlockTables)
    slots.slot_mappings = torch.empty(2, 4096, dtype=torch.int64)
    calls = []

    class Parent:
        # Only stand in for NPU execution. The warmup driver, connector,
        # Falcon runner and staging use their installation's Python code.
        def _can_skip_spec_cpu_length_sync(self):
            return False

        def prepare_attn(self, batch):
            calls.append(batch.num_tokens)
            return (), slots.slot_mappings[:, : batch.num_tokens].fill_(123)

        def prepare_dummy_attn(self, batch):
            return (), slots.get_dummy_slot_mappings(batch.num_tokens)

    monkeypatch.setitem(
        sys.modules, "vllm_ascend.worker.v2.model_runner", NS(NPUModelRunner=Parent)
    )
    spec = spec_from_file_location(
        vllm_ascend.__name__ + "._test_runner", Path(vllm_ascend.__file__).with_name("runner.py")
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    runner = module.FalconRunner()
    runner.falcon = rt = Runtime(g, cfg.length, 8, 4096, 0, "cpu")
    rt.worker = NS(tables=WorkerTables(0, g.lanes if prefill else 1), rank=0, sources={})
    rt.graph = NS(view=lambda n: ())
    runner.kv_connector = ForwardConnector(active)
    runner.sync_spec_pp_cpu_counts = runner.use_fia = False
    runner.adaptive_verification = None
    runner.speculator = NS(can_reuse_target_attn_metadata=True)
    assert runner._can_skip_spec_cpu_length_sync() == (not prefill)
    for field, value in (
        ("use_fia", True),
        ("sync_spec_pp_cpu_counts", True),
        ("adaptive_verification", object()),
        ("speculator", None),
    ):
        with monkeypatch.context() as check:
            check.setattr(runner, field, value)
            assert not runner._can_skip_spec_cpu_length_sync()
    state = NS(
        kv_connector=runner.kv_connector,
        vllm_config=cfg,
        kv_cache_config=cache,
        scheduler_config=cfg.scheduler_config,
        speculative_config=cfg.speculative_config,
        rejection_sampler=None,
        adaptive_verification=None,
        speculator=None,
        num_speculative_steps=1,
        decode_query_len=2,
        model_config=NS(get_vocab_size=lambda: 64),
        model_state=NS(max_encoder_len=0),
        is_pooling_model=False,
        is_encoder_decoder=False,
        is_last_pp_rank=True,
        max_num_tokens=4096,
        max_num_reqs=8,
        max_model_len=cfg.length,
        kv_block_zeroer=None,
        extensible_kv_cache=None,
    )

    def execute(scheduled):
        assert not kv_transfer_state.has_kv_transfer_group()
        assert scheduled.kv_connector_metadata is None
        widths = scheduled.num_scheduled_tokens
        if not widths:
            return
        n, t = len(widths), sum(widths.values())
        b = inputs(tuple(widths), range(n), np.cumsum([0, *widths.values()]))
        b.num_tokens = b.num_tokens_after_padding = t
        b.num_reqs_after_padding = n
        _, dest = runner.prepare_attn(b)
        views = metadata(g, t, n, 0)
        rt.prepare(views)
        assert dest.eq(-1).all() and not rt.worker.tables.rows
        assert all(views[name].slot_mapping.eq(-1).all() for name in g.index)
        if prefill:
            assert all(views[name].slot_mapping.eq(-1).all() for name in g.main)

    warmup_kernels(state, execute, lambda grammar: None)
    assert {1, 2, 3, 16, 24}.issubset(calls)
    assert kv_transfer_state.has_kv_transfer_group()
    # Real traffic still stages the engine's final row order.
    live = NS(num_tokens=2)
    _, dest = runner.prepare_attn(live)
    assert dest.eq(123).all() and rt.inputs is live
