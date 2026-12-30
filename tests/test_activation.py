# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Check the two production roles through the actual V1 connector factory."""

from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from lmcache.integration.vllm import vllm_v1_adapter as adapter
from lmcache.integration.vllm.vllm_service_factory import VllmServiceFactory
from lmcache.v1.config import LMCacheEngineConfig
from test_scheduler import serving_config
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm_ascend.sfa_provider import get_sfa_provider

pytestmark = pytest.mark.engine


def configured(p=False, mtp=True, asynchronous=True):
    engine, memory = serving_config(p=p, mtp=mtp, asynchronous=asynchronous)
    engine.device_config = NS(device=torch.device("cpu"))
    pc = engine.parallel_config
    pc.world_size = pc.tensor_parallel_size
    pc.rank = pc.data_parallel_rank_local = 0
    pc.cp_kv_cache_interleave_size = 128
    mc = engine.model_config
    mc.use_mla = True
    mc.enforce_eager = p
    mc.get_num_layers = lambda *args: 8
    mc.get_num_kv_heads = lambda *args: 1
    mc.get_head_size = lambda: 576
    mc.model = mc.served_model_name = "glm-falcon-test"
    mc.dtype = torch.bfloat16
    mc.hf_config = mc.hf_text_config = NS(
        model_type="glm_moe_dsa",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        index_topk=2048,
        num_nextn_predict_layers=int(mtp),
    )
    if mtp:
        engine.speculative_config.method = "mtp"
        engine.speculative_config.draft_decode_context_parallel_size = engine.dcp
    engine.attention_config = NS(hisparse_config=None, indexer_kv_dtype="int8")
    return engine, memory


def activate(engine):
    provider = get_sfa_provider(engine)
    assert provider.signature(engine)
    provider.configure(
        engine,
        NS(
            scheduler_config=NS(recompute_scheduler_enable=True),
            sparse_kv_offload_config=NS(enabled=False),
            uses_packed_sfa_main_cache=False,
        ),
    )
    return provider


def config_file(p):
    file = Path(__file__).parents[1] / "examples" / ("prefill.yaml" if p else "decode.yaml")
    return LMCacheEngineConfig.from_file(str(file))


@pytest.mark.parametrize("p", [False, True])
@pytest.mark.parametrize("async_mtp", [False, True])
def test_real_scheduler_connector(monkeypatch, p, async_mtp):
    config = config_file(p)
    engine, memory = configured(p, async_mtp, async_mtp)
    activate(engine)
    monkeypatch.setattr(adapter, "lmcache_get_or_create_config", lambda: config)
    monkeypatch.setattr(
        VllmServiceFactory, "maybe_create_lookup_client", lambda self: NS(close=lambda: None)
    )
    connector = KVConnectorFactory.create_connector(engine, KVConnectorRole.SCHEDULER, memory)
    try:
        io = connector.store.api.io
        assert io.config.pd_role == ("sender" if p else "receiver")
        assert bool(connector.store.admission) == p
        assert connector.store.checkpoint != p
        assert io._manager.lmcache_engine_metadata.kv_shape == (8, 1, 1024, 1, 576)
        assert io._manager.lmcache_engine_metadata.runtime_kv_group_layer_counts == (8, 2)
    finally:
        connector.shutdown()


def test_prefill_lookahead_requires_one_paired_cpu_reader():
    from falcon_sparse.storage.falcon_kv import manifest

    engine, memory = configured(p=True)
    layout = manifest(memory, worker=False)
    config = config_file(True)
    config.enable_async_loading = True
    layout.validate(config, engine)
    config.enable_prefill_cpu_prefetch = False
    with pytest.raises(ValueError, match="CPU prefetch"):
        layout.validate(config, engine)
    config.enable_prefill_cpu_prefetch = True
    config.lookup_server_worker_ids = [0, 1]
    with pytest.raises(ValueError, match="TP rank 0"):
        layout.validate(config, engine)


def test_external_discovery_and_failure_path(monkeypatch):
    from lmcache.v1.manager import LMCacheManager

    engine, _ = configured(True)

    def fail():
        raise ValueError("unavailable shared cache")

    with pytest.raises(ValueError, match="unavailable shared cache"):
        LMCacheManager(config_file(True), NS(sparse_layout=object(), get_or_create_metadata=fail))
    engine.kv_transfer_config = None
    assert get_sfa_provider(engine) is None
    # vLLM allows a module path to remain configured with transfer disabled.
    from vllm.config import KVTransferConfig

    engine.kv_transfer_config = KVTransferConfig(kv_connector_module_path="disabled.connector")
    assert not engine.kv_transfer_config.is_kv_transfer_instance
    assert get_sfa_provider(engine) is None


@pytest.mark.parametrize(
    "p,uniform,factor",
    [(False, False, 1), (False, False, "auto"), (True, False, 1), (True, True, 1)],
)
def test_register_worker_views_and_wire_geometry(monkeypatch, p, uniform, factor):
    from lmcache import c_ops
    from lmcache.integration.vllm import utils
    from lmcache.v1 import dcp_write_group
    from test_manager import cache
    from vllm.distributed import parallel_state

    from falcon_sparse.backends.ascend.memory import allocate_views
    from falcon_sparse.storage.falcon_kv import Storage

    config = config_file(p)
    engine, _ = configured(p)
    engine.kv_transfer_config.kv_connector_extra_config["indexer_bundle_factor"] = factor
    memory = cache(engine, parents=10 if factor == 1 else 32)
    activate(engine)
    monkeypatch.setattr(adapter, "lmcache_get_or_create_config", lambda: config)
    for name in ("layerwise_prefill_dma_copy", "dense_mla_dsa_group_direct_kv_transfer_prepared"):
        monkeypatch.setattr(c_ops, name, object(), raising=False)
    monkeypatch.setattr(utils, "get_vllm_torch_dev", lambda: (NS(device_count=lambda: 8), "npu"))
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    monkeypatch.setattr(dcp_write_group, "DcpWriteGroup", lambda group, timeout: None)
    for name in (
        "lookup_server",
        "health_monitor",
        "internal_api_server",
        "offload_server",
        "runtime_plugin_launcher",
    ):
        monkeypatch.setattr(VllmServiceFactory, "maybe_create_" + name, lambda *a, **kw: None)

    captures = {}

    def offline_engine(factory):
        meta = factory.get_or_create_metadata()
        return NS(
            gpu_connector=NS(seal_sparse_destination_layout=lambda views: tuple(views)),
            checkpoint_worker=None,
            num_layers_for_group=lambda i: meta.runtime_kv_group_layer_counts[i],
            metadata=meta,
            mark_init_failed=lambda why: None,
            post_init=lambda **kw: None,
            storage_process=None if p else object(),
            prepare_storage_layout=lambda by_group: captures.update(by_group),
        )

    monkeypatch.setattr(VllmServiceFactory, "get_or_create_lmcache_engine", offline_engine)
    if uniform:
        from dataclasses import replace

        memory.geometry = replace(memory.geometry, c8=frozenset(memory.geometry.index))
    caches = allocate_views(memory.geometry, memory.usable_parents, "cpu")
    storage = Storage(engine, KVConnectorRole.WORKER, memory, worker=True)
    storage.api.register_kv_caches(caches)
    io = storage.api.io
    assert tuple(io._latent_layer_names) == memory.geometry.main
    assert tuple(io._indexer_layer_names) == memory.geometry.index
    assert io.lmcache_engine_metadata.indexer_c8_layout.c8_layers == (
        () if uniform else (False, True)
    )
    if p:
        assert not captures
        a, b = io.lmcache_engine.gpu_connector.prefill_dma_cycles
        layout = memory.geometry.layout(memory.usable_parents)
        assert a.bundle_tokens == 128 * layout.latent_blocks_per_bundle
        assert b.bundle_tokens == 128 * layout.indexer_blocks_per_bundle
        assert io._layerwise_prefill_dma and io._layerwise_prefill_bank_count == 4
    else:
        assert len(captures[0]) == 8 and len(captures[1]) == 2
        assert len(io._sparse_destination_binding) == 8


@pytest.mark.parametrize("p,factor", [(True, 1), (False, 1), (False, "auto")])
def test_engine_planning_converges_at_the_smallest_rank(monkeypatch, p, factor):
    from test_manager import specs_for
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.core import kv_cache_planning as planning
    from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config

    from falcon_sparse.core.allocator import Pool
    from falcon_sparse.core.policy import admit

    engine, _ = configured(p)
    engine.kv_transfer_config.kv_connector_extra_config["indexer_bundle_factor"] = factor
    engine.model_config.original_max_model_len = engine.model_config.max_model_len
    provider = activate(engine)
    builder = resolve_obj_by_qualname(provider.cache_builder)()
    monkeypatch.setattr(planning, "get_kv_cache_config_builder", lambda _: builder)
    specs = [specs_for(engine, 79, draft=True) for _ in range(8)]
    groups = planning.get_global_kv_cache_groups(engine, specs)
    budgets = [(25 - i % 3) * (1 << 30) for i in range(8)]
    outputs = planning.get_kv_cache_configs(engine, specs, budgets, groups)
    sched = generate_scheduler_kv_cache_config(outputs)
    g = sched.geometry
    assert g.lanes == (5 if p else 8)
    assert len(g.draft) == 2
    assert all(out.usable_parents == sched.usable_parents for out in outputs)
    budget = min(budgets)
    assert g.bytes_required(sched.usable_parents) <= budget
    assert g.bytes_required(sched.usable_parents + 2) > budget
    pool = Pool(g, sched.usable_parents)
    length = engine.model_config.max_model_len
    offer = admit(g.options, length, 0 if p else length)
    with pool.reserve("max", offer, pool.demand(offer, length), length) as req:
        assert req is not None
        assert len(req.index) == 512
    engine.cache_config.num_gpu_blocks_override = 2
    with pytest.raises(ValueError):
        planning.get_kv_cache_configs(engine, specs, budgets, groups)


@pytest.mark.parametrize("dcp", [1, 2])
@pytest.mark.parametrize("factor,usable", [(1, 474), ("auto", 175)])
def test_million_token_decoder_budget_requires_verified_prefix(monkeypatch, dcp, factor, usable):
    from test_manager import specs_for
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.core import kv_cache_planning as planning

    from falcon_sparse.integration.vllm_ascend.cache import bytes_per_parent

    engine, _ = configured()
    pc = engine.parallel_config
    pc.tensor_parallel_size = pc.world_size = 2
    pc.decode_context_parallel_size = engine.dcp = dcp
    engine.speculative_config.draft_decode_context_parallel_size = dcp
    extra = engine.kv_transfer_config.kv_connector_extra_config
    extra["indexer_layout"] = "request" if dcp > 1 else "replicated"
    extra["indexer_bundle_factor"] = factor
    model = engine.model_config
    model.original_max_model_len = model.max_model_len = 1 << 20
    builder = resolve_obj_by_qualname(activate(engine).cache_builder)()
    monkeypatch.setattr(planning, "get_kv_cache_config_builder", lambda _: builder)
    specs = [specs_for(engine, 79, draft=True) for _ in range(2)]

    def plan(budget):
        groups = planning.get_global_kv_cache_groups(engine, specs)
        return planning.get_kv_cache_configs(engine, specs, [20 << 30, budget], groups)[0]

    with pytest.raises(ValueError, match="max seq len"):
        plan(20 << 30)
    extra["require_prefix"] = True
    config = plan(12 << 30)
    # 16 scratch + 2 live + 456 or 152 indexer parents. Grouping also
    # rounds the total including the null slot to a multiple of eight.
    g = config.geometry
    assert g.factor == (3 if factor == "auto" else 1)
    stride = bytes_per_parent(g)
    minimum = ((g.bytes_required(usable) + stride - 1) // stride) * stride
    assert plan(minimum).usable_parents == usable
    with pytest.raises(ValueError, match="max seq len"):
        plan(minimum - 1)
    main, index = config.kv_cache_groups
    assert main.kv_cache_spec.max_num_blocks_per_req(engine, model.max_model_len) == 8192 // dcp
    assert index.kv_cache_spec.max_num_blocks_per_req(engine, model.max_model_len) == 8192


def test_shared_transport_adopts_cpu_and_registers_only_outer_hbm_views(monkeypatch):
    from unittest.mock import Mock

    from lmcache.v1.storage_backend.connector.mooncakestore_connector import (
        _shared_vllm_mooncake_transport,
    )
    from vllm.utils import network_utils
    from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te

    engine = Mock()
    engine.get_rpc_port.return_value = 7112
    engine.register_memory.return_value = 0
    engine.unregister_memory.return_value = 0
    monkeypatch.setattr(network_utils, "get_ip", lambda: "127.0.0.1")
    acquire, release = Mock(return_value=engine), Mock()
    monkeypatch.setattr(global_te, "acquire_transfer_engine", acquire)
    monkeypatch.setattr(global_te, "release_transfer_engine", release)
    manager, host, native, owner = _shared_vllm_mooncake_transport()
    assert host == "127.0.0.1:7112" and native is engine.get_engine() and owner is engine
    assert _shared_vllm_mooncake_transport()[0] is manager
    manager.adopt_registered_buffer(1024, 1024)
    manager.register_buffer([1024, 4096, 4608, 4096], [256, 512, 512, 1024])
    engine.register_memory.assert_called_once_with(4096, 1024)
    with pytest.raises(RuntimeError, match="overlap"):
        manager.register_buffer([4800], [512])
    # A failed later registration unwinds only this batch's successful calls.
    engine.register_memory.side_effect = [0, 1]
    with pytest.raises(RuntimeError, match="registration failed"):
        manager.register_buffer([8192, 16384], [512, 256])
    engine.unregister_memory.assert_called_once_with(8192)
    assert manager.registered_buffers == {1024: 1024, 4096: 1024}
    with pytest.raises(RuntimeError, match="unregistration failed"):
        manager.release_adopted_buffer(1024, 1024, lambda: 1)
    assert manager.registered_buffers[1024] == 1024
    manager.release_adopted_buffer(1024, 1024, lambda: 0)
    assert manager.registered_buffers == {4096: 1024}
    acquire.assert_called_once_with("127.0.0.1", device_name=None)
    manager.release()
    release.assert_not_called()
    manager.release()
    engine.unregister_memory.assert_called_with(4096)
    release.assert_called_once_with(engine)


def test_replay_does_not_rediscover_external_connectors():
    import pickle
    from dataclasses import asdict
    from unittest.mock import patch

    from vllm.config import KVTransferConfig

    transfer = KVTransferConfig(
        kv_connector="FalconDecodeConnector",
        kv_connector_module_path="falcon_sparse.integration.vllm.connector",
        kv_role="kv_consumer",
    )
    config = NS(kv_transfer_config=transfer)
    fields = asdict(transfer)
    with patch.object(
        KVConnectorFactory, "get_connector_class", wraps=KVConnectorFactory.get_connector_class
    ) as resolve:
        first = get_sfa_provider(config)
        for _ in range(16):
            assert get_sfa_provider(config) is first
        assert resolve.call_count == 1
        assert asdict(transfer) == fields
        clone = pickle.loads(pickle.dumps(config))
        assert get_sfa_provider(clone).cache_builder == first.cache_builder
        transfer.kv_connector = "ExampleConnector"
        transfer.kv_connector_module_path = (
            "vllm.distributed.kv_transfer.kv_connector.v1.example_connector"
        )
        assert get_sfa_provider(config) is None
        assert get_sfa_provider(clone) is not None


def test_free_slot_policy_is_local_to_the_engine_signature():
    engine, _ = configured(False)
    provider = activate(engine)
    original = provider.signature(engine)
    extra = engine.kv_transfer_config.kv_connector_extra_config
    extra["free_slot_first"] = True
    assert provider.signature(engine) != original
    extra["free_slot_first"] = False
    assert provider.signature(engine) == original
    extra["free_slot_first"] = "false"
    with pytest.raises(ValueError, match="free_slot_first"):
        provider.signature(engine)


def test_resident_method_changes_only_the_decoder_signature():
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from falcon_sparse.backends.ascend.resident import Planner
    from falcon_sparse.integration.vllm_ascend.provider import Provider

    class Alternative(Provider):
        resident_method = "another.planner.Method"

    assert resolve_obj_by_qualname(Provider.resident_method) is Planner
    for p in (True, False):
        engine, _ = configured(p)
        assert (Provider.signature(engine) == Alternative.signature(engine)) == p


@pytest.mark.parametrize(
    "fields",
    [
        {"api_version": 2},
        {"api_version": True},
        {"api_version": 1},
        {"api_version": 1, "accounts_for_physical_pool": 1},
    ],
)
def test_invalid_provider_is_rejected_before_caching(monkeypatch, fields):
    engine, _ = configured(False)
    transfer = engine.kv_transfer_config
    if hasattr(transfer, "_ascend_sfa_provider"):
        del transfer._ascend_sfa_provider
    connector = NS(get_ascend_sfa_provider=lambda: NS(**fields))
    monkeypatch.setattr(KVConnectorFactory, "get_connector_class", lambda _: connector)
    with pytest.raises(ValueError, match="provider"):
        get_sfa_provider(engine)
    assert not hasattr(transfer, "_ascend_sfa_provider")
