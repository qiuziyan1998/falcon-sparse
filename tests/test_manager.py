# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Use vLLM and Ascend's own spec classes and real scheduler request objects."""

import logging
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
from vllm.v1.request import Request
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec

from falcon_sparse.config import BLOCK
from falcon_sparse.core.policy import admit
from falcon_sparse.integration.vllm.manager import FalconKVCacheManager
from falcon_sparse.integration.vllm_ascend.cache import FalconCacheBuilder
from falcon_sparse.runtime.tables import WorkerTables

pytestmark = pytest.mark.engine


@dataclass
class EngineOptions:
    device: str = "cpu"
    role: str = "kv_consumer"
    dcp: int = 8
    length: int = 65536
    sharded: bool = True

    def __post_init__(self):
        self.parallel_config = SimpleNamespace(decode_context_parallel_size=self.dcp)
        self.cache_config = SimpleNamespace(prefix_cache_retention_interval=None)
        self.model_config = SimpleNamespace(max_model_len=self.length)
        self.speculative_config = SimpleNamespace(num_speculative_tokens=1)
        self.kv_transfer_config = SimpleNamespace(
            kv_role=self.role,
            kv_connector_extra_config={
                "indexer_layout": "request" if self.sharded else "replicated"
            },
        )


def specs_for(engine, layers=8, draft=False):
    specs = {}
    for i in range(layers):
        n = f"model.layers.{i}.self_attn."
        is_draft = draft and i == layers - 1
        specs[n + "attn"] = AscendMLAAttentionSpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            is_draft=is_draft,
        )
        if i % 4 == 0 or is_draft:
            q = i != 0
            specs[n + "indexer.k_cache"] = AscendSFAIndexerCacheSpec(
                block_size=BLOCK,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.int8 if q else torch.bfloat16,
                cache_sparse_li_c8=q,
                is_draft=is_draft,
                scale_dim=int(q),
                scale_dtype=torch.float16,
                sfa_dcp_replicated_indexer_size=engine.dcp,
            )
    return specs


def cache(engine, parents=512):
    builder = FalconCacheBuilder()
    groups = builder.get_kv_cache_groups(engine, specs_for(engine))
    return builder.get_kv_cache_config_from_groups(engine, groups, num_blocks=parents)


def manager(engine, parents=512):
    worker = cache(engine, parents)
    config = generate_scheduler_kv_cache_config([worker])
    return FalconKVCacheManager(
        config,
        engine.length,
        BLOCK * engine.dcp,
        BLOCK,
        dcp_world_size=engine.dcp,
        enable_caching=False,
    )


def request(name, n):
    return Request(name, [1024] * n, SamplingParams(max_tokens=1000), None)


@pytest.mark.parametrize("prefill", [True, False])
def test_capacity_reaches_engine_log_only_for_final_pool(prefill, caplog, monkeypatch):
    engine = EngineOptions(role="kv_producer", dcp=1, sharded=False) if prefill else EngineOptions()
    engine_log = logging.getLogger("vllm")
    monkeypatch.setattr(engine_log, "handlers", [caplog.handler])
    monkeypatch.setattr(engine_log, "propagate", False)
    with caplog.at_level(logging.INFO, logger="vllm"):
        cache(engine, parents=600)
        manager(engine, parents=512)
    lines = [line for line in caplog.messages if line.startswith("Falcon KV ")]
    assert len(lines) == 1
    role = "prefill" if prefill else "decode"
    assert lines[0].startswith(f"Falcon KV {role}: DCP={engine.dcp} parents=512 usable=")
    assert lines[0].endswith(f"main_layers=8 indexers=2 c8=1 banks={4 if prefill else 1}")


@pytest.mark.parametrize("factor", [1, "auto"])
def test_group_projection_keeps_per_layer_dtype_and_physical_charge(factor):
    engine = EngineOptions()
    engine.kv_transfer_config.kv_connector_extra_config["indexer_bundle_factor"] = factor
    worker = cache(engine)
    config = generate_scheduler_kv_cache_config([worker])
    assert config.geometry == worker.geometry
    assert config.geometry.c8 == {"model.layers.4.self_attn.indexer.k_cache"}
    assert config.usable_parents == worker.usable_parents
    assert not config.needs_kv_cache_zeroing
    for w, c, width in zip(worker.kv_cache_groups, config.kv_cache_groups, (64, 512), strict=True):
        w, c = w.kv_cache_spec, c.kv_cache_spec
        assert w.max_num_blocks_per_req(engine, engine.length) == width
        assert (
            w.max_memory_usage_pages(engine)
            == c.max_memory_usage_bytes(engine) // c.page_size_bytes
        )
    assert config.geometry.bytes_required(config.usable_parents) <= sum(
        t.size for t in config.kv_cache_tensors
    )
    assert config.geometry.bytes_required(config.usable_parents + 1) > sum(
        t.size for t in config.kv_cache_tensors
    )


@pytest.mark.parametrize("factor", [1, "auto"])
def test_restore_promote_extend_retire_and_defer_free(factor):
    engine = EngineOptions()
    engine.kv_transfer_config.kv_connector_extra_config["indexer_bundle_factor"] = factor
    m = manager(engine)
    c = m.coordinator
    req = request("id", 61441)
    c.offers["id"] = admit(c.pool.options, req.num_tokens, req.num_tokens)
    initial = m.allocate_slots(req, 0, num_external_computed_tokens=61440, delay_cache_blocks=True)
    assert list(map(len, initial.blocks)) == [61, 481]
    assert initial.get_block_ids()[0][0] == 0
    assert m.usage > 0
    local = WorkerTables(0, 1)
    local.apply(c.changes.pop())
    assert local.rows["id"][0].live[-1]
    req.num_computed_tokens = 61440
    assert m.allocate_slots(req, 1) is m.empty_kv_cache_blocks
    assert not c.changes
    req.num_computed_tokens += 1
    assert list(map(len, m.allocate_slots(req, 1024).blocks)) == [1, 8]
    local.apply(c.changes.pop())
    old = c.pool.active["id"]
    retired = c.release_covered("id", old.epoch, 61440)
    assert len(retired) == 2
    local.apply(c.changes.pop())
    assert local.rows["id"][0].live == c.pool.tables(c.pool.active["id"]).live[0]
    detach = m.pop_blocks_for_free(req)
    assert m.usage > 0
    assert m.get_block_ids("id") == ([], [])
    new = request("id", 128)
    m.allocate_slots(new, 128)
    assert c.pool.active["id"].epoch != old.epoch
    assert c.release_covered("id", old.epoch, 61440) == []
    m.block_pool.free_blocks(reversed(detach + retired))
    assert m.usage > 0
    m.free(new)
    assert m.usage == 0


def test_worker_revision_gaps_and_empty_owners():
    m = manager(EngineOptions())
    req = request("a", 8192)
    m.allocate_slots(req, 256)
    c = m.coordinator
    req.num_computed_tokens = 256
    m.allocate_slots(req, 64)
    local = WorkerTables(2, 1)
    first, second = c.changes
    with pytest.raises(RuntimeError):
        local.apply(second)
    local.apply(first)
    local.apply(second)
    with pytest.raises(RuntimeError):
        local.apply(second)
    assert local.rows["a"][0].index == ()
    assert local.rows["a"][0].owner == 0
    m.free(req)
    assert m.usage == 0


@pytest.mark.parametrize("growth", [False, True])
def test_failed_handle_publication_is_atomic(monkeypatch, growth):
    m = manager(EngineOptions())
    c = m.coordinator
    r = request("id", 61441)
    if growth:
        m.allocate_slots(r, 1024)
        r.num_computed_tokens = 1024
    else:
        c.offers["id"] = admit(c.pool.options, r.num_tokens, r.num_tokens)
    c.changes.clear()
    prior = (m.get_block_ids("id"), c.pool.free, set(c.block_pool.blocks))

    def allocate():
        if growth:
            return m.allocate_slots(r, 1024)
        return m.allocate_slots(r, 0, num_external_computed_tokens=61440, delay_cache_blocks=True)

    def fail(_):
        raise RuntimeError("publication fault")

    with monkeypatch.context() as mp:
        mp.setattr(m, "create_kv_cache_blocks", fail)
        with pytest.raises(RuntimeError, match="publication fault"):
            allocate()
    assert not c.changes
    assert (m.get_block_ids("id"), c.pool.free, set(c.block_pool.blocks)) == prior
    assert tuple(map(len, allocate().blocks)) == ((1, 8) if growth else (61, 481))
    assert len(c.changes) == 1
    m.free(r)
    assert not m.usage and set(c.block_pool.blocks) == {0}
