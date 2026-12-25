# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Drive the real V2 connectors with delayed transfer completions on CPU."""

import pickle
from types import SimpleNamespace as NS

import pytest
import torch
from lmcache.integration.vllm.sparse_session import SparseSession
from lmcache.integration.vllm.vllm_v1_adapter import LiveSourceWorkerMetadata
from test_scheduler import create, request, update
from vllm.distributed import parallel_state
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu import kv_connector as v2

from falcon_sparse.integration.vllm.forward import ForwardConnector
from falcon_sparse.integration.vllm.protocol import Report, Window
from falcon_sparse.integration.vllm.translate import translate
from falcon_sparse.storage.falcon_kv import Storage, manifest

pytestmark = pytest.mark.engine


class Recorder:
    """An asynchronous transport. All control and table APIs are real."""

    def __init__(self, rank):
        self.rank = rank
        self.events = []
        self.complete = set()
        self.lmcache_engine = NS(
            checkpoint_worker=None, remote_fill_requires_paired_restart=lambda: False
        )
        self.transfer_failures = {}
        self._cold_load_coordinator = NS(dcp_received=set())
        self.publication = None
        self.store_async = True

    def external_source(self, *args):
        self.events.append(("admit", *args))
        return object()

    def start_load_kv(self, context):
        self.events.append(("start", context.attn_metadata is not None))

    def wait_for_layer_load(self, name):
        self.events.append(("wait", name))

    def save_kv_layer(self, name, cache, meta):
        self.events.append(("save", name))

    def record_layerwise_prefill_bank_use(self, name, event):
        self.events.append(("last_read", name))

    def finish_layerwise_prefill_save(self, name):
        self.events.append(("finish", name))

    def submit_layerwise_prefill_load(self, name):
        self.events.append(("prefetch", name))

    def wait_for_save(self):
        self.events.append(("finalize",))

    def get_block_ids_with_load_errors(self):
        return set()

    def get_finished(self, ids):
        received, self.complete = self.complete, set()
        return ids, received

    def build_connector_worker_meta(self):
        result, self.publication = self.publication, None
        return result


def install(monkeypatch, s, rank):
    io = Recorder(rank)

    def connect(self, config, role, cache, worker):
        self.checkpoint = False
        self.api = object.__new__(SparseSession)
        self.api.layout = manifest(cache, worker)
        self.api.io = io
        self.api.block = 128
        self.api._connector_metadata = None
        self.api.register_kv_caches = lambda caches: None

    monkeypatch.setattr(Storage, "__init__", connect)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: NS(rank_in_group=rank))
    connector = KVConnectorFactory.create_connector(
        s.vllm_config,
        KVConnectorRole.WORKER,
        s.kv_cache_config,
    )
    monkeypatch.setattr(v2, "get_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(v2, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(v2, "get_forward_context", lambda: NS(attn_metadata={}))
    g = s.kv_cache_config.geometry
    active = v2.ActiveKVConnector(s.vllm_config, dict.fromkeys(g.main + g.index, ()))
    return ForwardConnector(active), io


def project(monkeypatch, active, global_step):
    step = pickle.loads(pickle.dumps(global_step))
    worker = active.kv_connector.worker
    monkeypatch.setattr(parallel_state, "get_dcp_group", lambda: NS(rank_in_group=worker.rank))
    worker.begin(step.kv_connector_metadata)
    return translate(step, worker.tables)[0]


@pytest.mark.parametrize("rank", [0, 3])
def test_restored_window_checks_source_identity_on_every_rank(monkeypatch, rank):
    s = create(monkeypatch, [61440], window=1024)
    active, io = install(monkeypatch, s, rank)
    worker = active.kv_connector.worker
    save = Window("req", 2, 60416, 61440, restored=True)
    worker.step = NS(windows=(save,))
    worker.api.finalize = lambda: None
    io.get_completed_decode_window_saves = lambda: {}
    original = worker.sources["req"] = object()
    with pytest.raises(RuntimeError, match="Stale restored window"):
        worker.finalize()
    assert io.events == [("admit", "req", 2, 61440, 0)]
    assert worker.saves == []
    io.external_source = lambda *args: original
    worker.finalize()
    assert worker.saves == ([save] if rank == 0 else [])
    if not rank:
        worker.step = NS(windows=(Window("req", 2, 61440, 62464),))
        with pytest.raises(RuntimeError, match="Unconfirmed decode window"):
            worker.finalize()


@pytest.mark.parametrize("field", ["epoch", "attempt", "checkpoint", "frontier"])
def test_stale_storage_identity_fails_before_launch(monkeypatch, field):
    scheduler = create(monkeypatch, [16385])
    active, io = install(monkeypatch, scheduler, 0)
    scheduler.add_request(request("cold", 16385))
    step = scheduler.schedule()
    (row,) = step.kv_connector_metadata.storage.requests
    if field == "epoch":
        row.dcp_allocation_epoch += 1
    elif field == "attempt":
        row.load_spec.dsa_cold_load_generation += 1
    elif field == "checkpoint":
        row.load_spec.checkpoint_generation = 3
    else:
        row.load_spec.dsa_remap_frontier -= 1
    with pytest.raises(RuntimeError, match="Stale or missing cold import"):
        project(monkeypatch, active, step)
    assert not io.events and not active.kv_connector.worker.pending


@pytest.mark.parametrize(
    "mtp,n,frontier,pages",
    [(False, 16385, 16384, 16), (True, 16385, 0, 0), (True, 32769, 32768, 32)],
)
def test_eight_rank_park_install_and_retire(monkeypatch, mtp, n, frontier, pages):
    from vllm.distributed import kv_transfer

    from falcon_sparse.integration.vllm.placement import Placement

    waiting = Placement.prefer_cooperative_rpc_wait
    monkeypatch.setattr(kv_transfer, "has_kv_transfer_group", lambda: False)
    assert not waiting()
    monkeypatch.setattr(kv_transfer, "has_kv_transfer_group", lambda: True)
    scheduler = create(monkeypatch, [n], asynchronous=True, mtp=mtp)
    workers = [install(monkeypatch, scheduler, r) for r in range(8)]
    combine = KVOutputAggregator(8)
    scheduler.add_request(request("cold", n))
    submitted = scheduler.schedule()
    (key,) = submitted.kv_connector_metadata.loads
    outputs = []
    for active, io in workers:
        monkeypatch.setattr(kv_transfer, "get_kv_transfer_group", lambda a=active: a.kv_connector)
        assert not waiting()
        local = project(monkeypatch, active, submitted)
        assert waiting()
        (row,) = local.kv_connector_metadata.storage.requests
        target = active.kv_connector.worker.pending[key.req]
        assert target.key == key and target.frontier == frontier
        assert len(target.scratch) == pages
        assert row.indexer_slot_mapping[0].numel() == (n if io.rank == row.dcp_indexer_owner else 0)
        if io.rank != 6:
            io.complete.add("cold")
            io._cold_load_coordinator.dcp_received.add(("cold", key.epoch, key.attempt))
        outputs.append(active.no_forward(local))
        assert io.events == [("start", False), ("finalize",)]
        assert not io._cold_load_coordinator.dcp_received
        assert waiting() == (io.rank == 6)
    assert submitted.kv_connector_metadata.storage.dcp_bind_indices == [0]
    scheduler.update_from_output(submitted, combine.aggregate(pickle.loads(pickle.dumps(outputs))))
    assert not scheduler.finished_recving_kv_req_ids
    poll = scheduler.schedule()
    outputs = []
    for active, io in workers:
        if io.rank == 6:
            io.complete.add("cold")
            io._cold_load_coordinator.dcp_received.add(("cold", key.epoch, key.attempt))
        outputs.append(active.no_forward(project(monkeypatch, active, poll)))
        monkeypatch.setattr(kv_transfer, "get_kv_transfer_group", lambda a=active: a.kv_connector)
        assert not waiting()
    scheduler.update_from_output(poll, combine.aggregate(pickle.loads(pickle.dumps(outputs))))
    replay = scheduler.schedule()
    (new,) = replay.scheduled_new_reqs
    logical = new.block_ids
    for active, io in workers:
        local = project(monkeypatch, active, replay)
        worker = active.kv_connector.worker
        row = worker.tables.rows["cold"][0]
        (view,) = local.scheduled_new_reqs
        assert len(view.block_ids[0]) == (n + 1023) // 1024
        assert view.block_ids[0] == list(row.live)
        assert len(view.block_ids[1]) == (n + 127) // 128
        assert any(view.block_ids[1]) == (row.owner == io.rank)
        assert io.events[-1] == ("admit", "cold", key.epoch, frontier, key.attempt)
        active.pre_forward(local)
        active.post_forward(set())
    assert new.block_ids is logical
    update(scheduler, replay, ids=[[44]])
    scheduler.finish_requests("cold", RequestStatus.FINISHED_ABORTED)
    release = scheduler.schedule()
    outputs = [active.no_forward(project(monkeypatch, active, release)) for active, _ in workers]
    assert scheduler.kv_cache_manager.usage > 0
    scheduler.update_from_output(release, combine.aggregate(pickle.loads(pickle.dumps(outputs))))
    assert scheduler.kv_cache_manager.usage == 0
    discard = scheduler.schedule()
    for active, _ in workers:
        active.no_forward(project(monkeypatch, active, discard))
        worker = active.kv_connector.worker
        assert not worker.tables.rows and not worker.sources and not worker.retiring


@pytest.mark.parametrize("cached", [0, 450])
def test_prefill_banks_start_before_forward_and_publish_after_draft(monkeypatch, cached):
    scheduler = create(monkeypatch, [cached], p=True, mtp=True)
    active, io = install(monkeypatch, scheduler, 0)
    monkeypatch.setattr(
        torch,
        "npu",
        NS(
            Event=lambda: NS(record=lambda stream: None),
            current_stream=object,
        ),
        raising=False,
    )
    req = request("prefill", 450)
    req.max_tokens = req.sampling_params.max_tokens = 1
    req.kv_transfer_params = {
        "ret_first_tok": True,
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "lmcache.remote_fill": {"transfer_id": "proof"},
    }
    scheduler.add_request(req)
    original = scheduler.schedule()
    step = project(monkeypatch, active, original)
    assert step.has_sync_kv_loads and original.has_sync_kv_loads == bool(cached)
    active.pre_forward(step)
    assert io.events == [("start", True), ("prefetch", -1)]
    connector = active.kv_connector
    worker = connector.worker
    g = scheduler.kv_cache_config.geometry
    for i, layer in enumerate(g.main):
        if i == len(g.main) - 1:
            active.finish_forward()
            out = active.post_forward(set(), defer_finalize=True)
            assert not out.kv_connector_worker_meta
        start = len(io.events)
        connector.wait_for_layer_load(layer)
        worker.after_attention(layer)
        connector.save_kv_layer(layer, (), None)
        names = worker.groups[layer]
        expected = [("wait", n) for n in names]
        for n in names:
            expected.extend([("last_read", n), ("save", n)])
        expected.extend(("prefetch", n) for n in names)
        expected.extend(("finish", n) for n in names)
        assert io.events[start:] == expected
    io.publication = LiveSourceWorkerMetadata(
        remote_fill_results={"prefill": {"transfer_id": "proof"}}
    )
    active.finalize_step()
    assert io.events[-1] == ("finalize",)
    assert not connector.store.api.has_connector_metadata()
    report = out.kv_connector_worker_meta
    assert report.publication.remote_fill_results["prefill"]["transfer_id"] == "proof"
    final = update(scheduler, original, report, ids=[[42]])
    (result,) = final[0].outputs
    params = result.kv_transfer_params
    assert params["first_tok"] == 42
    assert params["remote_prefill_cached_tokens"] == min(cached, req.num_prompt_tokens - 1)
    assert params["lmcache.remote_fill"]["terminal"] == {"transfer_id": "proof"}
    assert "prefill" not in scheduler.falcon.lanes


@pytest.mark.parametrize(("asynchronous", "group"), [(False, 0), (True, 1)])
def test_missing_prefill_page_isolated_through_deferred_save(monkeypatch, asynchronous, group):
    from lmcache.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
    from vllm.v1.engine import FinishReason

    s = create(monkeypatch, [1024, 1024], p=True, mtp=True, asynchronous=asynchronous)
    for name in ("lost", "good"):
        req = request(name, 1025)
        req.max_tokens = req.sampling_params.max_tokens = 1
        s.add_request(req)
    active, io = install(monkeypatch, s, 0)
    worker = active.kv_connector.worker
    original = s.schedule()
    step = project(monkeypatch, active, original)
    lost, good = step.kv_connector_metadata.storage.requests
    epoch = worker.tables.rows["lost"][0].epoch
    # P's shared page preflight marks the row on both writer and passive ranks.
    io.sparse_layout = worker.api.layout
    io._step_recompute_fallback_req_ids = set()
    io._prime_dense_prefix_retrievers = LMCacheConnectorV1Impl._prime_dense_prefix_retrievers
    io._set_worker_retrieve_state = lambda *args: None

    def unavailable(context):
        assert not LMCacheConnectorV1Impl._prime_dense_prefix_for_request(
            io, lost, NS(), {"incomplete_prefill": True}, iter([0, 1]), iter([0, 1])
        )

    io.start_load_kv = unavailable
    # Worker order differs from scheduler order. A failed row may neither
    # read the old bank contents nor redirect the healthy peer to page zero.
    pages = torch.ones(7, 2, 9, dtype=torch.int32)
    worker.runtime = NS(staging=NS(pages=pages, signature=object()), graph=None)
    inputs = NS(idx_mapping=None, req_ids=["good", "lost"], num_tokens=2)
    active.pre_forward(step, inputs, {})
    assert lost.incomplete_prefill_load and not lost.save_spec.can_save
    assert good.save_spec.can_save and not good.incomplete_prefill_load
    assert pages[:, 0].eq(1).all() and not pages[:, 1].any()
    assert worker.runtime.staging.signature is None
    # Completion of the drained generator must not turn the same known
    # short read into an unscoped physical block failure.
    mask = torch.ones(1024, dtype=torch.bool)
    LMCacheConnectorV1Impl._validate_dense_retrieve_result(
        io, lost, ~mask, kv_group=group, expected_mask=mask, recalc_last_applied=False
    )
    active.finish_forward()
    out = active.post_forward(set(), defer_finalize=True)
    active.finalize_step()
    report = out.kv_connector_worker_meta
    assert report.failed_prefills == {("lost", epoch)}
    report = pickle.loads(pickle.dumps(report.aggregate(report)))
    assert not out.invalid_block_ids
    result = update(s, original, report, ids=[[11], [22]])
    by_req = {r.request_id: r for r in result[0].outputs}
    assert by_req["lost"].finish_reason == FinishReason.ERROR
    assert not by_req["lost"].new_token_ids and not by_req["lost"].kv_transfer_params
    assert by_req["good"].new_token_ids == [22]
    assert not s.falcon.lanes
    releases = tuple((req, item[0], r) for req, item in s.falcon.retiring.items() for r in range(8))
    update(s, s.schedule(), Report(released=releases))
    assert s.kv_cache_manager.usage == 0
    active.no_forward(project(monkeypatch, active, s.schedule()))
    assert not worker.failed_prefills


def test_async_prefill_rejects_already_queued_chunk_once(monkeypatch):
    from vllm.v1.engine import FinishReason

    s = create(monkeypatch, [1024], p=True, asynchronous=True)
    s.add_request(request("lost", 5500))
    active, io = install(monkeypatch, s, 2)
    worker = active.kv_connector.worker
    first, queued = s.schedule(), s.schedule()
    assert first.num_scheduled_tokens == {"lost": 4096}
    assert queued.num_scheduled_tokens == {"lost": 380}
    step = project(monkeypatch, active, first)
    pages = torch.ones(6, 1, 44, dtype=torch.int32)
    worker.runtime = NS(staging=NS(pages=pages, signature=object()), graph=None)
    inputs = NS(idx_mapping=None, req_ids=["lost"], num_tokens=4096)
    row = step.kv_connector_metadata.storage.requests[0]
    row.incomplete_prefill_load = True
    active.pre_forward(step, inputs, {})
    out = active.post_forward(set())
    report = out.kv_connector_worker_meta
    key = ("lost", worker.tables.rows["lost"][0].epoch)
    assert report.failed_prefills == {key}
    step = project(monkeypatch, active, queued)
    assert not step.kv_connector_metadata.storage.requests
    pages.fill_(3)
    inputs.num_tokens = 380
    active.pre_forward(step, inputs, {})
    assert not pages.any()
    late = active.post_forward(set())
    failed = update(s, first, report)
    assert [o.finish_reason for o in failed[0].outputs] == [FinishReason.ERROR]
    assert not any(
        x.outputs for x in update(s, queued, late.kv_connector_worker_meta, [[18]]).values()
    )
    releases = tuple((*key, rank) for rank in range(8))
    update(s, s.schedule(), Report(released=releases))
    assert not s.requests and not s.kv_cache_manager.usage


def test_stale_prefill_miss_does_not_fail_new_allocation(monkeypatch):
    s = create(monkeypatch, [0], p=True)
    s.add_request(request("live", 32))
    step = s.schedule()
    epoch = s.falcon.lanes["live"].epoch
    stale = Report(failed_prefills=frozenset({("live", epoch - 1)}))
    result = update(s, step, stale, [[41]])
    assert result[0].outputs[0].new_token_ids == [41]


def test_remote_fill_is_scoped_to_healthy_tp0_and_checks_local_dp(monkeypatch):
    from vllm.distributed import kv_transfer

    from falcon_sparse.integration.vllm.placement import Placement

    scheduler = create(monkeypatch, [])
    active, io = install(monkeypatch, scheduler, 0)
    monkeypatch.setattr(kv_transfer, "get_kv_transfer_group", lambda: active.kv_connector)
    rank = scheduler.vllm_config.parallel_config
    rank.data_parallel_rank_local = 0
    rank.local_engines_only = True
    rank.data_parallel_index = 2
    worker = NS(vllm_config=scheduler.vllm_config)
    advertised = {
        "enabled": True,
        "dp_rank": 2,
        "tp_rank": 0,
        "destination_remote_session": "segment",
    }
    io.lmcache_engine.get_remote_fill_placement_info = lambda: advertised
    assert Placement.get_mooncake_placement_info(worker) == {
        "dp_rank": 2,
        "api_dp_rank": 0,
        "segment": "segment",
        "remote_fill": advertised,
    }
    advertised["dp_rank"] = 1
    with pytest.raises(RuntimeError, match="different"):
        Placement.get_mooncake_placement_info(worker)
    active.kv_connector.worker.rank = 1
    assert Placement.get_mooncake_placement_info(worker) is None
    io.lmcache_engine.remote_fill_requires_paired_restart = lambda: True
    with pytest.raises(SystemExit) as captured:
        project(monkeypatch, active, scheduler.schedule())
    assert captured.value.code == 86 and not active.kv_connector.store.api.has_connector_metadata()
