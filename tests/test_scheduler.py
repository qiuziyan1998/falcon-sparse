# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Exercise both v0.34 schedulers, the connector factory and Falcon-KV descriptors."""

import pickle
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from test_manager import EngineOptions, cache, request
from vllm.config import CacheConfig, KVTransferConfig, SchedulerConfig
from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import FinishReason
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from falcon_sparse.core.transfers import Receipt
from falcon_sparse.integration.vllm.protocol import Report
from falcon_sparse.integration.vllm.scheduler import AsyncPrefillScheduler, PrefillScheduler
from falcon_sparse.integration.vllm_ascend.scheduler import AsyncDecodeScheduler, DecodeScheduler
from falcon_sparse.storage.falcon_kv import Storage

pytestmark = pytest.mark.engine


class Scripted:
    """Supply lookup outcomes and record ownership transfers, without a device."""

    def __init__(self, hits):
        self.hits = iter(hits)
        self.calls = []
        self.cleaned = []

    resident_cold_load_enabled = True

    def has_pending_control(self):
        return False

    def prefill(self, *args):
        from lmcache.integration.vllm.sparse_session import make_prefill

        return make_prefill(*args, block=128, chunk=1024)

    def lookup(self, req, tokens, settings, generation):
        self.calls.append((req, len(tokens), generation))
        return next(self.hits)

    def prefetch(self, req, tokens, settings):
        self.calls.append((req, len(tokens), "prepare"))

    def claim(self, req):
        return ("ticket", req)

    def cleanup(self, req):
        self.cleaned.append(req)

    def close(self):
        pass


def serving_config(*, p=False, asynchronous=False, parents=512, mtp=False):
    engine = EngineOptions(
        role="kv_producer" if p else "kv_consumer", dcp=1 if p else 8, sharded=not p
    )
    if not mtp:
        engine.speculative_config = None
    else:
        engine.speculative_config = NS(
            num_speculative_tokens=1,
            num_speculative_tokens_per_batch_size=None,
            uses_target_hidden_states=True,
            use_eagle_block_drop=lambda: False,
            needs_eagle_block_drop=lambda: False,
            max_num_new_slots_for_drafting=0,
        )
    worker = cache(engine, parents)
    memory = generate_scheduler_kv_cache_config([worker])
    engine.scheduler_config = SchedulerConfig(
        max_num_seqs=8,
        max_model_len=engine.length,
        max_num_batched_tokens=4096,
        enable_chunked_prefill=True,
        async_scheduling=asynchronous,
        watermark=0.0,
        is_encoder_decoder=False,
    )
    engine.cache_config = CacheConfig(block_size=128, enable_prefix_caching=False)
    engine.cache_config.num_gpu_blocks = memory.num_blocks
    engine.model_config = NS(
        max_model_len=engine.length,
        uses_mrope=False,
        is_encoder_decoder=False,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
    )
    engine.parallel_config = NS(
        decode_context_parallel_size=engine.dcp,
        prefill_context_parallel_size=1,
        tensor_parallel_size=8,
        data_parallel_rank=0,
        data_parallel_index=0,
        data_parallel_size=1,
        pipeline_parallel_size=1,
    )
    engine.kv_transfer_config = KVTransferConfig(
        kv_connector=("FalconPrefillConnector" if p else "FalconDecodeConnector"),
        kv_connector_module_path="falcon_sparse.integration.vllm.connector",
        kv_role=engine.role,
        kv_load_failure_policy="fail",
        kv_connector_extra_config=engine.kv_transfer_config.kv_connector_extra_config,
    )
    engine.ec_transfer_config = engine.lora_config = engine.kv_events_config = (
        engine.watermark_config
    ) = None
    engine.observability_config = NS(
        per_request_spec_decode_metrics="none",
        kv_cache_metrics=False,
        enable_logging_iteration_details=False,
        enable_mfu_metrics=False,
    )
    engine.ec_manager_config = NS(get_encoder_cache_manager_obj=lambda: None)
    engine.aux_output_config = NS(enabled=False)
    engine.is_mm_encoder_only = False
    engine.max_concurrent_batches = 2 if asynchronous else 1
    engine.num_speculative_tokens = engine.num_lookahead_tokens = int(mtp)
    engine.num_prefill_lookahead_tokens = engine.num_hash_lookahead_tokens = 0
    engine.max_in_flight_tokens = 4
    return engine, memory


def create(
    monkeypatch,
    hits,
    *,
    p=False,
    strict=False,
    asynchronous=False,
    window=0,
    parents=512,
    mtp=False,
):
    engine, memory = serving_config(p=p, asynchronous=asynchronous, parents=parents, mtp=mtp)
    api = Scripted(hits)

    def connect(self, config, role, cache, worker):
        self.options = replace(cache.geometry.options, require_prefix=strict)
        self.api = api
        self.async_saves = True
        self.checkpoint = not p
        self.window = window
        self.admission = None
        self.chunk = 1024
        self.timeout = 60

    monkeypatch.setattr(Storage, "__init__", connect)
    cls = (
        (AsyncPrefillScheduler if asynchronous else PrefillScheduler)
        if p
        else (AsyncDecodeScheduler if asynchronous else DecodeScheduler)
    )
    return cls(
        engine,
        memory,
        NS(accept_tokens=lambda *args: True),
        block_size=128 * engine.dcp,
        hash_block_size=128,
    )


def update(s, step, report=None, ids=None):
    result = ModelRunnerOutput(
        req_ids=list(step.num_scheduled_tokens),
        sampled_token_ids=ids or [[] for _ in step.num_scheduled_tokens],
        kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=report),
    )
    return s.update_from_output(step, result)


ALL_RANKS = range(8)


def votes(key, ranks=ALL_RANKS, failed=(), status="failed"):
    return Report(tuple(Receipt(key, r, status if r in failed else "ready") for r in ranks))


@pytest.mark.parametrize("asynchronous", [False, True])
def test_pending_full_page_split_rank_completion_and_retirement(monkeypatch, asynchronous):
    s = create(monkeypatch, [None, 61441], asynchronous=asynchronous)
    r = request("id", 61441)
    s.add_request(r)
    poll = s.schedule()
    assert poll.total_num_scheduled_tokens == 0 and not s.kv_cache_manager.usage
    update(s, poll)
    step = s.schedule()
    msg = pickle.loads(pickle.dumps(step.kv_connector_metadata))
    (key,) = msg.loads
    (row,) = msg.storage.requests
    assert msg.storage.dsa_cold_compact_load_pending and len(row.dcp_indexer_pages) == 481
    assert row.load_spec.dsa_committed_end == 61441
    assert row.load_spec.dsa_remap_frontier == r.num_computed_tokens == 61440
    assert not step.num_scheduled_tokens
    update(s, step, votes(key, range(4)))
    next_step = s.schedule()
    update(s, next_step, votes(key, [0, 4, 5, 6]))
    assert not s.finished_recving_kv_req_ids
    update(s, s.schedule(), votes(key, [7]))
    promote = s.schedule()
    assert promote.num_scheduled_tokens == {"id": 1}
    assert promote.kv_connector_metadata.admits == (key,)
    update(s, promote, ids=[[34]])
    s.finish_requests(["id"], RequestStatus.FINISHED_ABORTED)
    cleanup = s.schedule()
    assert cleanup.kv_connector_metadata.releases == (("id", key.epoch),)
    update(s, cleanup, Report(released=tuple(("id", key.epoch, i) for i in range(8))))
    assert not s.kv_cache_manager.usage
    assert not s.requests


def test_strict_zero_returns_one_error(monkeypatch):
    s = create(monkeypatch, [0], strict=True)
    s.add_request(request("bad", 512))
    step = s.schedule()
    assert not step.num_scheduled_tokens
    result = update(s, step)
    assert result[0].outputs[0].finish_reason == FinishReason.ERROR
    assert not s.requests and not s.kv_cache_manager.usage
    assert not any(r.outputs for r in update(s, s.schedule()).values())


def test_four_bank_miss_followed_by_chunk_reload(monkeypatch):
    s = create(monkeypatch, [0], p=True)
    r = request("p", 4300)
    s.add_request(r)
    step = s.schedule()
    (row,) = step.kv_connector_metadata.storage.requests
    assert row.load_spec is None and len(row.block_ids_by_bank) == 4
    assert len(row.token_ids) == 4096
    update(s, step)
    last = s.schedule()
    (row,) = last.kv_connector_metadata.storage.requests
    assert row.load_spec.lmcache_cached_tokens == 4096 and row.save_spec.can_save
    assert len(row.token_ids) == 4300 and row.prefill_dma_num_slots == 4300
    update(s, last, ids=[[18]])


@pytest.mark.parametrize("asynchronous", [False, True])
def test_full_prefill_step_only_prepares_next_prefix(monkeypatch, asynchronous):
    s = create(monkeypatch, [0, 2048], p=True, asynchronous=asynchronous)
    c = s.falcon
    c.can_prefetch = lambda req: req != "third"
    for req, n in (("active", 9000), ("next", 2048), ("third", 128)):
        s.add_request(request(req, n))
    step = s.schedule()
    assert c.store.api.calls == [("active", 9000, 0), ("next", 2048, "prepare")]
    assert list(c.pool.active) == ["active"]
    assert step.num_scheduled_tokens == {"active": 4096}
    assert [r.req_id for r in step.kv_connector_metadata.storage.requests] == ["active"]
    assert s.waiting.peek_request().request_id == "next"
    update(s, step)
    update(s, s.schedule())
    assert len(c.store.api.calls) == 2
    step = s.schedule()
    assert step.num_scheduled_tokens == {"active": 808, "next": 1}
    assert c.store.api.calls[-1] == ("next", 2048, 0)
    assert "third" not in c.lanes
    assert not step.kv_connector_metadata.loads


@pytest.mark.parametrize("blocked", ["off", "paused", "bounded", "abort"])
def test_prefill_lookahead_respects_waiting_request_lifetime(monkeypatch, blocked):
    s = create(monkeypatch, [0], p=True)
    s.add_request(request("active", 13000))
    update(s, s.schedule())
    r = request("next", 1024)
    s.add_request(r)
    if blocked != "off":
        s.falcon.can_prefetch = lambda req: True
    if blocked == "paused":
        s.set_pause_state(PauseState.PAUSED_NEW)
    if blocked == "bounded":
        r.prefix_cache_hit_limit = 0
    update(s, s.schedule())
    api = s.falcon.store.api
    if blocked == "abort":
        assert api.calls[-1] == ("next", 1024, "prepare")
        s.finish_requests("next", RequestStatus.FINISHED_ABORTED)
        assert api.cleaned == ["next"]
    else:
        assert api.calls == [("active", 13000, 0)]
    assert "next" not in s.falcon.lanes
    assert "next" not in s.falcon.pool.active


@pytest.mark.parametrize("aborted", [True, False])
@pytest.mark.parametrize("status", ["failed", "unknown"])
def test_failed_receive_and_abort_are_drained_exactly_once(monkeypatch, aborted, status):
    s = create(monkeypatch, [16384])
    r = request("cold", 16384)
    s.add_request(r)
    first = s.schedule()
    (key,) = first.kv_connector_metadata.loads
    if aborted:
        s.finish_requests(["cold"], RequestStatus.FINISHED_ABORTED)
    update(s, first, votes(key, range(7), [2], status))
    assert s.kv_cache_manager.usage > 0 and not s.falcon.retiring
    result = update(s, s.schedule(), votes(key, [7]))
    if not aborted:
        assert result[0].outputs[0].finish_reason == FinishReason.ERROR
    assert not s.falcon.retiring and not s.requests and s.kv_cache_manager.usage == 0
    assert not s.falcon.pending
    assert not s.schedule().kv_connector_metadata.releases


@pytest.mark.parametrize("n,hit", [(61441, 61440), (2048, 2048), (4096, 1350)])
def test_short_prefix_and_dense_placements(monkeypatch, n, hit):
    s = create(monkeypatch, [hit])
    r = request("b", n)
    s.add_request(r)
    step = s.schedule()
    (row,) = step.kv_connector_metadata.storage.requests
    (key,) = step.kv_connector_metadata.loads
    assert row.load_spec.dsa_cold_resident_load == (n < 61441)
    if n < 61441:
        assert row.dsa_dcp_load.world_size == 8
    update(s, step, votes(key))
    schedule = s.schedule()
    assert schedule.num_scheduled_tokens["b"] == n - min(hit, n - 1)
    assert len(s.falcon.pool.active["b"].index) == (n + 127) // 128


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("checkpoint,outputs", [(True, 1), (False, 4)])
def test_reset_without_sealable_tail(monkeypatch, asynchronous, checkpoint, outputs):
    s = create(monkeypatch, [16384, 16384], asynchronous=asynchronous, mtp=True, strict=True)
    s.falcon.store.checkpoint = checkpoint
    r = request("early", 16384)
    s.add_request(r)
    step = s.schedule()
    (first,) = step.kv_connector_metadata.loads
    update(s, step, votes(first))
    for _ in range(outputs):
        update(s, s.schedule(), ids=[[34]])
    assert s.reset_prefix_cache(reset_running_requests=True)
    assert r.num_preemptions == 1 and r.drop_stale_output
    step = s.schedule()
    assert not step.kv_connector_metadata.storage.preemption_captures
    if outputs == 1:
        (reload,) = step.kv_connector_metadata.loads
        assert reload.epoch != first.epoch and not reload.checkpoint
        update(s, step, votes(reload))
        assert s.schedule().num_scheduled_tokens == {"early": 2}  # Last input plus one MTP row.
    else:
        (out,) = update(s, step)[0].outputs
        assert out.request_id == r.request_id and out.finish_reason == FinishReason.ERROR
        assert not s.requests and not s.kv_cache_manager.usage


@pytest.mark.parametrize("reset", [False, True])
def test_mtp_padded_last_token_and_resume_checkpoint(monkeypatch, reset):
    from lmcache.integration.vllm.preemption_checkpoint import CheckpointResult

    s = create(monkeypatch, [16384, 16385], mtp=True)
    r = request("c", 16384)
    s.add_request(r)
    step = s.schedule()
    (op,) = step.kv_connector_metadata.loads
    update(s, step, votes(op))
    replay = s.schedule()
    assert replay.num_scheduled_tokens["c"] == 2
    update(s, replay, ids=[[33]])
    for _ in range(2):
        update(s, s.schedule(), ids=[[34]])
    assert r.num_tokens == 16387
    if reset:
        assert s.reset_prefix_cache(reset_running_requests=True)
        assert r.drop_stale_output
    else:
        s.running.remove(r)
        assert s._preempt_or_recompute(r, 0)
    assert r.num_preemptions == 1
    step = s.schedule()
    (capture,) = step.kv_connector_metadata.storage.preemption_captures
    assert capture.dcp_write_layout.live_origin == 0
    assert capture.end == 16386
    update(s, step, Report(checkpoints=(CheckpointResult("c", 1, "captured", 16385),)))
    step = s.schedule()
    (seal,) = step.kv_connector_metadata.storage.preemption_seals
    assert len(seal.tokens) == 16385
    update(s, step, Report(checkpoints=(CheckpointResult("c", 1, "ready", 16385),)))
    restore = s.schedule()
    (key,) = restore.kv_connector_metadata.loads
    assert key.checkpoint == 1 and key.epoch != op.epoch
    update(s, restore, votes(op))
    assert not s.finished_recving_kv_req_ids
    update(s, s.schedule(), votes(key))
    resume = s.schedule()
    assert resume.num_scheduled_tokens == {"c": 2}
    assert resume.kv_connector_metadata.storage.preemption_releases == (("c", 1, key.attempt),)
    assert resume.kv_connector_metadata.admits == (key,)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("reset", [False, True])
def test_restore_changes_owner_without_accepting_stale_rank_votes(monkeypatch, asynchronous, reset):
    from lmcache.integration.vllm.preemption_checkpoint import CheckpointResult

    n = 61441
    s = create(monkeypatch, [n, 512, n + 3], strict=True, asynchronous=asynchronous)
    r = request("migrate", n)
    s.add_request(r)
    step = s.schedule()
    (old,) = step.kv_connector_metadata.loads
    old_tables = s.falcon.pool.tables(s.falcon.pool.active[old.req])
    assert old_tables.owner == 0
    update(s, step, votes(old))
    for _ in range(5):
        update(s, s.schedule(), ids=[[34]])
    if reset:
        assert s.reset_prefix_cache(reset_running_requests=True)
    else:
        s.running.remove(r)
        assert s._preempt_or_recompute(r, 0)
    # Another import reuses this owner's resources on the capture step.
    s.add_request(request("other", 512))
    step = s.schedule()
    meta = step.kv_connector_metadata
    (capture,) = meta.storage.preemption_captures
    assert (old.req, old.epoch) in meta.retired and old.req in meta.victims
    assert capture.dcp_write_layout.indexer_owner == 0
    assert capture.dcp_write_layout.allocation_epoch == old.epoch
    assert capture.blocks[1] == old_tables.index[0]
    assert capture.end == n + 4 and capture.resident_start == n - 1
    runs = [run for rank in ALL_RANKS for run in capture.dcp_write_layout.runs(n - 1, n + 4, rank)]
    assert runs == [(n - 1, old_tables.live[0][60] * 128, 5)]
    (other,) = meta.loads
    assert s.falcon.pool.active[other.req].owner == 0
    sealed = n + 3
    ack = CheckpointResult(old.req, 1, "captured", sealed)
    update(s, step, replace(votes(other), checkpoints=(ack,)))
    step = s.schedule()
    assert len(step.kv_connector_metadata.storage.preemption_seals[0].tokens) == sealed
    update(s, step, Report(checkpoints=(replace(ack, status="ready"),)), ids=[[35]])

    step = s.schedule()
    meta = step.kv_connector_metadata
    (job,) = meta.loads
    (row,) = meta.storage.requests
    assert row.dcp_indexer_owner == 1
    assert job.epoch == row.dcp_allocation_epoch and job.epoch != old.epoch
    assert job.checkpoint == 1 and row.load_spec.dsa_committed_end == sealed
    update(s, step, votes(old).aggregate(votes(job, range(7))), ids=[[36]])
    blocked = s.schedule()
    assert old.req not in blocked.num_scheduled_tokens and not blocked.kv_connector_metadata.admits
    update(s, blocked, votes(job, [7]), ids=[[37]])
    resume = s.schedule()
    assert resume.kv_connector_metadata.admits == (job,)
    assert resume.num_scheduled_tokens[old.req] == 1
    assert [x.req_id for x in resume.scheduled_new_reqs] == [old.req]
    update(s, resume)
    s.finish_requests([old.req, other.req], RequestStatus.FINISHED_ABORTED)
    released = tuple((key.req, key.epoch, i) for key in (other, job) for i in ALL_RANKS)
    update(s, s.schedule(), Report(released=released))
    assert not s.kv_cache_manager.usage and not s.falcon.pool.pages


def _checkpoint_miss_setup(monkeypatch, *, strict, extent):
    from lmcache.integration.vllm.preemption_checkpoint import CheckpointResult

    s = create(monkeypatch, [16384, extent, 16386], strict=strict)
    r = request("restore", 16384)
    s.add_request(r)
    first = s.schedule()
    update(s, first, votes(first.kv_connector_metadata.loads[0]))
    for _ in range(6):
        update(s, s.schedule(), ids=[[34]])
    s.running.remove(r)
    assert s._preempt_or_recompute(r, 0)
    snapshot = s.schedule()
    (capture,) = snapshot.kv_connector_metadata.storage.preemption_captures
    assert capture.end == 16389
    for step, status in ((snapshot, "captured"), (None, "ready")):
        update(
            s,
            step or s.schedule(),
            Report(checkpoints=(CheckpointResult(r.request_id, 1, status, 16388),)),
        )
    return s, r


def test_strict_resume_cannot_shorten_sealed_promise(monkeypatch):
    s, r = _checkpoint_miss_setup(monkeypatch, strict=True, extent=16387)
    step = s.schedule()
    assert not step.kv_connector_metadata.loads
    assert s.falcon.checkpoints[r.request_id].sealed_end == 16388
    assert update(s, step)[0].outputs[0].finish_reason == FinishReason.ERROR
    assert not s.kv_cache_manager.usage


def test_impossible_checkpoint_replay_does_not_block_waiting_queue(monkeypatch):
    from lmcache.integration.vllm.preemption_checkpoint import CaptureSpec, PendingCheckpoint

    # A short dense prompt grew before preemption. Only the first 2K were
    # sealed, so the compact restore needs both scratch and a long live tail.
    s = create(monkeypatch, [2048, 512], strict=True, parents=47)
    r = request("tail", 2047)
    r.max_tokens = 50000
    r.append_output_token_ids([34] * (40000 - r.num_tokens))
    r.num_preemptions = 1
    r.status = RequestStatus.PREEMPTED
    capture = CaptureSpec(r.request_id, 1, 1024, 39999, 1024, ((), ()), prefix_end=2047)
    s.falcon.checkpoints[r.request_id] = PendingCheckpoint(
        capture, status="ready", end=2048, sealed_end=2048
    )
    s.add_request(r)
    s.add_request(request("next", 512))
    step = s.schedule()
    assert "checkpoint replay needs" in step.kv_connector_metadata.errors[0][1]
    assert [key.req for key in step.kv_connector_metadata.loads] == ["next"]
    assert update(s, step)[0].outputs[0].finish_reason == FinishReason.ERROR
    assert r.request_id not in s.falcon.pool.active


@pytest.mark.parametrize("strict", [False, True])
def test_checkpoint_restore_miss_unanimous_retry(monkeypatch, strict):
    from lmcache.integration.vllm.preemption_checkpoint import CheckpointResult

    s, r = _checkpoint_miss_setup(monkeypatch, strict=strict, extent=16388)
    step = s.schedule()
    (op,) = step.kv_connector_metadata.loads
    miss = CheckpointResult(r.request_id, 1, "restore_miss", 16386, load_generation=op.attempt)
    result = update(
        s, step, replace(votes(op, failed=ALL_RANKS, status="retry"), checkpoints=(miss,))
    )
    if strict:
        assert result[0].outputs[0].finish_reason == FinishReason.ERROR
        assert not s.kv_cache_manager.usage
        return
    retry = s.schedule()
    (next_op,) = retry.kv_connector_metadata.loads
    assert next_op.checkpoint == op.checkpoint and next_op.epoch != op.epoch
    assert next_op.attempt > op.attempt
    assert r.num_computed_tokens == 16386
    assert retry.kv_connector_metadata.storage.preemption_releases == (
        (r.request_id, 1, op.attempt),
    )
    update(s, retry, votes(next_op))
    resume = s.schedule()
    assert resume.num_scheduled_tokens == {r.request_id: 4}
    assert resume.kv_connector_metadata.admits == (next_op,)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("hit", [61439, 61440])
def test_decode_window_advances_only_after_commit(monkeypatch, asynchronous, hit):
    s = create(monkeypatch, [hit], window=1024, asynchronous=asynchronous)
    r = request("window", 61440)
    s.add_request(r)
    step = s.schedule()
    (op,) = step.kv_connector_metadata.loads
    update(s, step, votes(op))
    first = s.schedule()
    assert not first.kv_connector_metadata.windows
    update(s, first, ids=[[53]])
    store = s.schedule()
    (save,) = store.kv_connector_metadata.windows
    assert (save.start, save.end) == (60416, 61440)
    assert s.falcon.lanes[r.request_id].coverage.visible == 61439
    assert save.restored == (hit == 61440)
    if hit == 61440:
        assert not store.kv_connector_metadata.storage.requests
    else:
        (descriptor,) = store.kv_connector_metadata.storage.requests
        assert descriptor.save_spec.can_save_indexer
        assert descriptor.dcp_indexer_owner == s.falcon.pool.active[r.request_id].owner
    lane = s.falcon.lanes[r.request_id]
    before = replace(lane.coverage)
    with pytest.raises(RuntimeError, match="accepted prefix"):
        s.falcon.commit_window(save, save.end - 1)
    assert lane.saving == save and lane.coverage == before and not s.falcon.advances
    # An old completion for the same ID cannot release this generation.
    stale = replace(save, epoch=op.epoch + 5)
    update(s, store, Report(windows=(stale,)), ids=[[54]])
    assert s.falcon.lanes[r.request_id].saving == save
    assert not s.reset_prefix_cache(reset_running_requests=True)
    assert r in s.running and not r.num_preemptions
    hold = s.schedule()
    assert not hold.kv_connector_metadata.windows
    update(s, hold, Report(windows=(save,)), ids=[[55]])
    next_step = s.schedule()
    assert next_step.kv_connector_metadata.advances == ((r.request_id, op.epoch, save.end),)
    assert s.falcon.lanes[r.request_id].coverage.visible == save.end
    assert s.falcon.pool.active[r.request_id].released == 60


@pytest.mark.parametrize("n", [32767, 32768, 32769])
def test_compact_admission_covers_padded_replay_and_draft(monkeypatch, n):
    from vllm.v1.core.kv_cache_planning import _max_memory_usage_bytes_from_groups

    from falcon_sparse.integration.vllm_ascend.cache import FalconCacheBuilder, bytes_per_parent

    engine = EngineOptions(length=32772)
    engine.attention_config = NS(hisparse_config=None)
    config = cache(engine)
    required = _max_memory_usage_bytes_from_groups(
        FalconCacheBuilder(), engine, config.kv_cache_groups
    )
    budget = required // bytes_per_parent(config.geometry) + 1
    s = create(monkeypatch, [n], mtp=True, parents=budget)
    r = request("boundary", n)
    s.add_request(r)
    first = s.schedule()
    (load,) = first.kv_connector_metadata.loads
    a = s.falcon.pool.active[r.request_id]
    assert a.scratch and a.width == (n + 1023) // 1024
    assert r.num_computed_tokens == n - 1
    update(s, first, votes(load))
    replay = s.schedule()
    assert replay.num_scheduled_tokens == {r.request_id: 2}
    assert len(s.falcon.pool.active[r.request_id].index) == (n + 2 + 127) // 128


@pytest.mark.parametrize(
    "limit,streaming,resident", [(999, False, True), (1000, False, False), (99, True, False)]
)
def test_residency_uses_full_draft_horizon(monkeypatch, limit, streaming, resident):
    s = create(monkeypatch, [31768], mtp=True)
    r = request("resident", 31768)
    r.max_tokens = limit
    r.resumable = streaming
    s.add_request(r)
    step = s.schedule()
    (row,) = step.kv_connector_metadata.storage.requests
    a = s.falcon.pool.active[r.request_id]
    assert row.load_spec.dsa_cold_resident_load == resident
    assert bool(a.scratch) != resident
    assert bool(a.offer.frontier) != resident
    if resident:
        assert all(a.live) and row.dsa_dcp_load is not None
    assert r.num_computed_tokens == r.num_tokens - 1


def test_engine_owns_victim_order_and_excludes_pending_readers(monkeypatch):
    from vllm.v1.core.sched.request_queue import SchedulingPolicy

    s = create(monkeypatch, [], asynchronous=True)
    s.running = [request(name, 10) for name in ("early", "a", "b", "saving", "busy", "other")]
    for i, r in enumerate(s.running):
        r.priority = 50 if i == 0 else i
        r.last_sched_seq = 5 if r.request_id == "busy" else 4
    s.defer_block_free = True
    s.processed_step_seq = 4
    s.falcon.lanes["saving"] = NS(saving=object())
    monkeypatch.setattr(s.falcon.pool, "helpful", lambda req, victim: victim != "other")
    current = s.running[1]
    s.policy = SchedulingPolicy.FCFS
    assert s._preemption_victim_index(current, 1) == 2
    assert s._preemption_victim_index(current, 3) is None
    s.policy = SchedulingPolicy.PRIORITY
    assert s._preemption_victim_index(current, 1) == 0
    s.running[0].priority = 0
    assert s._preemption_victim_index(current, 1) == 2
    s.processed_step_seq = 5
    assert s._preemption_victim_index(current, 1) == 4


def test_detached_pages_are_not_reused_until_last_reader(monkeypatch):
    s = create(monkeypatch, [], asynchronous=True)
    s.defer_block_free = True
    s.processed_step_seq = 3
    r = request("held", 8)
    r.last_sched_seq = 5
    returned = []
    monkeypatch.setattr(s.kv_cache_manager.block_pool, "free_blocks", returned.extend)
    pages = [s.kv_cache_manager.block_pool.null_block]
    s.release_retained_kv_blocks(r, pages)
    s.processed_step_seq = 4
    s._drain_deferred_frees()
    assert not returned
    s.processed_step_seq = 5
    s._drain_deferred_frees()
    s._drain_deferred_frees()
    assert returned == pages


def test_release_in_progress_avoids_spurious_preemption(monkeypatch):
    s = create(monkeypatch, [0, 0], parents=11)
    r = request("grow", 2048)
    f = request("done", 64)
    f.max_tokens = 1
    s.add_request(r)
    s.add_request(f)
    update(s, s.schedule(), ids=[[11], [22]])
    assert s.connector.has_pending_block_frees()
    attempts = []
    s._preemption_victim_index = lambda req, index: attempts.append(req.request_id)
    wait = s.schedule()
    assert not attempts and not wait.num_scheduled_tokens
    ((req, epoch),) = wait.kv_connector_metadata.releases
    update(s, wait, Report(released=tuple((req, epoch, i) for i in range(8))))
    assert not s.connector.has_pending_block_frees()
    assert s.schedule().num_scheduled_tokens == {"grow": 1}


@pytest.mark.parametrize("source", ["failed", "lookup", "restore"])
def test_nonstrict_checkpoint_failure_restores_prompt_only(monkeypatch, source):
    from lmcache.integration.vllm.preemption_checkpoint import CheckpointResult

    s, r = _checkpoint_miss_setup(monkeypatch, strict=False, extent=16388)
    api = s.falcon.store.api
    if source == "failed":
        s.falcon.checkpoints[r.request_id].status = "failed"
    else:
        api.hits = iter([16384 if source == "lookup" else 16388])
        step = s.schedule()
        report = None
        if source == "restore":
            (op,) = step.kv_connector_metadata.loads
            miss = CheckpointResult(
                r.request_id, 1, "restore_miss", 16384, load_generation=op.attempt
            )
            report = replace(votes(op, failed=ALL_RANKS, status="retry"), checkpoints=(miss,))
        update(s, step, report)
    api.hits = iter([16384])
    restore = s.schedule()
    assert not r.is_finished()
    assert api.calls[-1] == (r.request_id, r.num_prompt_tokens, 0)
    (key,) = restore.kv_connector_metadata.loads
    assert not key.checkpoint and not s.falcon.checkpoints
    assert r.num_computed_tokens == r.num_prompt_tokens
    update(s, restore, votes(key))
    assert s.schedule().num_scheduled_tokens == {r.request_id: 1}


@pytest.mark.parametrize("mutate", [False, True])
def test_prefill_reuses_only_verified_lookup_hashes(monkeypatch, mutate):
    from lmcache.integration.vllm.sparse_session import SparseSession
    from lmcache.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
    from lmcache.v1.lookup_client.lmcache_lookup_client import LMCacheLookupClient

    s = create(monkeypatch, [], p=True)
    store = s.falcon.store
    session = store.api = SparseSession.__new__(SparseSession)
    session.layout = NS(banks=4)
    client = LMCacheLookupClient.__new__(LMCacheLookupClient)
    client.lookup_cache = lambda req: -1
    client.clear_lookup_status = client._drop_lookup_chunk_hashes

    def lookup(tokens, lookup_id, request_configs):
        ids = list(tokens)
        if mutate:
            ids[200] += 1
        client._stash_lookup_chunk_hashes(
            lookup_id, ids, range(5), (1024,) * 4 + (2,), [ids[-1]] * 5
        )
        return 0

    client.lookup = lookup
    session.block, session.chunk = 128, store.chunk
    io = session.io = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    io.__dict__.update(
        _manager=NS(lookup_client=client),
        kv_role="kv_both",
        _unfinished_requests={},
        _stashed_lookup_hashes={},
        _block_size=128,
        _lmcache_chunk_size=1024,
        _layerwise_prefill_p_node=True,
        _layerwise_prefill_dma=True,
        _discard_partial_chunks=False,
        _dsa_dcp_size=None,
        enable_sparse_attention=True,
        config=NS(save_decode_cache=False, dsa_two_groups=True, use_layerwise=True),
        store_async=True,
    )
    io._scheduler_supports_shared_dense_seed = lambda: True
    s.add_request(request("hashes", 4098))
    step = s.schedule()
    for size in (4096, 4098):
        (row,) = pickle.loads(pickle.dumps(step.kv_connector_metadata.storage)).requests
        assert len(row.token_ids) == size
        if mutate:
            assert row.prefill_chunk_hashes is None and row.token_ids[200] == 1024
        else:
            assert sum(row.prefill_chunk_offsets) == size
            assert row.prefill_chunk_hashes == tuple(range((size + 1023) // 1024))
            assert row.token_ids.prefix_len == 4096
        if size == 4096:
            update(s, step)
            step = s.schedule()
    assert not io._stashed_lookup_hashes
