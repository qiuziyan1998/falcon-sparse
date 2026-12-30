# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Scheduler-local admission, transfer epochs and accepted-prefix accounting."""

from dataclasses import dataclass
from itertools import count
from time import monotonic
from typing import Any

from vllm.logger import init_logger

from falcon_sparse.core.policy import Coverage, Offer, Rejected, admit, ceil_div
from falcon_sparse.core.transfers import LoadKey, Pending
from falcon_sparse.storage.falcon_kv import request_config

from .protocol import Report, Step, Window

logger = init_logger(__name__)


def accepted_kv_end(request) -> int:
    """V2 counts scheduled tokens early. A sampled correction has no KV yet."""
    completed = request.num_computed_tokens - request.num_in_flight_tokens
    return min(request.num_tokens - 1, completed)


@dataclass(slots=True)
class Lane:
    settings: dict
    epoch: int = 0
    lookup_end: int = 0
    checkpoint: int = 0
    committed_end: int = 0
    attempt: LoadKey | None = None
    coverage: Coverage | None = None
    next_save: int = 0
    saving: Window | None = None
    publication: dict | None = None
    tokens: list[int] | None = None
    allocated: bool = False
    received: bool = False
    terminal: str = ""

    def detach(self):
        self.allocated = False
        self.coverage = self.attempt = None


class Controller:
    """One owner of the scheduling decisions. Never retain engine Request objects."""

    def __init__(self, store, world):
        self.store = store
        self.options = store.options
        self.can_prefetch = getattr(store.api, "can_prefetch", None)
        self.world = world
        self.lanes: dict[str, Lane] = {}
        self.pending: dict[str, Pending] = {}
        self.retiring: dict[str, tuple[int, set[int]]] = {}
        self.retries: set[str] = set()
        self.pending_source_fences = False
        self.checkpoints: dict[str, Any] = {}
        self.attempts = count(1)
        self.serial = count(1)
        self.batch = store.batch()
        self.loads = []
        self.admits = []
        self.captures = []
        self.cancels = []
        self.releases = []
        self.advances = []
        self.errors = []

    def bind(self, manager):
        self.coord = manager.coordinator
        self.pool = self.coord.pool
        self.promotion_end = manager.promotion_end
        self.resident = self.store.resident_geometry(
            self.pool.layout.latent_blocks_per_bundle, manager.max_model_len
        )

    def busy(self):
        return bool(
            self.pending
            or self.retiring
            or self.pending_source_fences
            or self.cancels
            or self.releases
            or self.checkpoints
            or self.coord.retired
            or self.store.api.has_pending_control()
        )

    def _discard_checkpoint(self, req, lane, reason):
        if self.options.require_prefix:
            raise Rejected(reason)
        cp = self.checkpoints.pop(req)
        self.cancels.append((req, cp.capture.generation))
        if lane.tokens is not None:
            self.store.api.cleanup(req)
            lane.tokens = None
        logger.warning("Falcon retrying %s from ordinary KV (%s)", req, reason)

    def _lookup(self, r, lane, local, lookahead) -> Offer | None:
        req = r.request_id
        if lane.terminal:
            return None
        if local or r.mm_features or r.prompt_embeds is not None:
            raise Rejected("Falcon requires a token prompt without local APC")
        if self.options.prefill and lane.settings.get("lmcache.skip_save"):
            raise Rejected("four-bank prefill requires KV saves")
        if self.store.admission is not None:
            allowed, error, _ = self.store.admission.admit(req, r.num_prompt_tokens)
            if error:
                raise Rejected(error)
            if not allowed:
                return None
        if self.pending:
            # The process-mode direct importer has one Group-1 staging slot.
            return None
        offer = self.coord.offers.get(req)
        if offer:
            return offer
        cp = self.checkpoints.get(req)
        if cp is not None:
            if cp.capture.generation != r.num_preemptions:
                raise Rejected("checkpoint_generation_mismatch")
            cp.expire(monotonic(), self.store.timeout)
            if cp.status == "failed":
                self._discard_checkpoint(req, lane, "checkpoint_unavailable")
                cp = None
            elif cp.status != "ready":
                return None
        if lane.tokens is None:
            end = r.num_tokens
            if not self.options.prefill and r.num_preemptions:
                if r.num_stale_output_tokens or r.num_in_flight_tokens:
                    return None
                # Ordinary recovery can use a confirmed window, never unsealed
                # generated history from the failed checkpoint generation.
                end = max(r.num_prompt_tokens, lane.committed_end)
            lane.lookup_end = cp.end if cp else end
            lane.checkpoint = cp.capture.generation if cp else 0
            lane.tokens = r.all_token_ids[: lane.lookup_end]
        if lookahead:
            self.store.api.prefetch(req, lane.tokens, lane.settings)
            return None
        found = self.store.lookup(req, lane.tokens, lane.settings, lane.checkpoint)
        if found is None:
            return None
        if not 0 <= found <= lane.lookup_end:
            raise Rejected("invalid_storage_extent")
        if cp and found <= r.num_prompt_tokens:
            self._discard_checkpoint(req, lane, "missing_checkpoint_tail")
            return None
        if cp and found < cp.end:
            # Keep the sealed promise even if storage returned a shorter prefix.
            cp.end = found
        offer = admit(
            self.options,
            r.num_tokens,
            found,
            local=local,
            sealed=cp.sealed_end if cp else None,
            resume_hit=bool(r.num_preemptions and cp is None and found == lane.lookup_end),
            compact=not (
                self.resident
                and self.resident.fits(
                    found, r.num_tokens, r.max_tokens, r.num_output_tokens, r.resumable
                )
            ),
        )
        if self.options.require_prefix and offer.reusable < r.num_tokens - 1:
            # A checkpoint can leave more than one token to replay. Reject
            # only if even an empty pool cannot fit that tail on its owner.
            need = self.pool.demand(offer, self.promotion_end(r, offer))
            cost = self.pool.cost(req, need)
            required = cost.common + ceil_div(
                cost.index_pages, self.pool.layout.indexer_blocks_per_bundle
            )
            if required > self.pool.capacity:
                raise Rejected(
                    f"checkpoint replay needs {required} KV bundles, capacity {self.pool.capacity}"
                )
        self.coord.offers[req] = offer
        return offer

    def match(self, r, local, *, lookahead=False):
        req = r.request_id
        if self.can_prefetch and not self.can_prefetch(req):
            return None, False
        lane = self.lanes.get(req)
        if lane is None:
            lane = self.lanes[req] = Lane(request_config(r.kv_transfer_params))
        try:
            offer = self._lookup(r, lane, local, lookahead)
        except Rejected as error:
            lane.terminal = str(error)
            self.errors.append((req, lane.terminal))
            logger.warning("Falcon rejected %s before allocation (%s)", req, error)
            return None, False
        if offer is None:
            return None, False
        return offer.reusable - local, bool(offer.restore and not self.options.prefill)

    def allocated(self, r):
        req = r.request_id
        a = self.pool.active[req]
        lane = self.lanes[req]
        if lane.allocated:
            if lane.epoch != a.epoch:
                raise RuntimeError("Stale Falcon allocation")
            return
        lane.allocated = True
        lane.epoch = a.epoch
        offer = self.coord.offers.pop(req)
        ticket = self.store.api.claim(req)
        tokens, lane.tokens = lane.tokens, None
        if not self.options.prefill and offer.restore:
            if self.pending:
                raise RuntimeError("Concurrent direct imports bypassed the staging gate")
            key = LoadKey(req, a.epoch, next(self.attempts), lane.checkpoint)
            self.store.load(
                self.batch,
                key,
                tokens if len(tokens) == offer.restore else tokens[: offer.restore],
                r.num_prompt_tokens,
                self.pool.tables(a),
                ticket,
                offer.frontier,
                lane.settings,
            )
            lane.attempt = key
            lane.received = False
            self.pending[req] = Pending(key, self.world)
            self.loads.append(key)
        if offer.frontier:
            lane.coverage = Coverage(offer.restore, offer.frontier)
            lane.next_save = offer.frontier // self.store.chunk * self.store.chunk

    def prepare_reset(self, running):
        # A window save still reads the allocation. Refuse the whole reset
        # before touching any request, so the caller can retry after its fence.
        if any(self.lanes[r.request_id].saving for r in running):
            return False
        for r in running:
            if not self.preempt(r, r.num_computed_tokens):
                # No sealable tail. Let normal admission validate the prefix.
                self.lanes[r.request_id].detach()
        return True

    def preempt(self, r, end):
        req = r.request_id
        lane = self.lanes.get(req)
        a = self.pool.active.get(req)
        if (
            not self.store.checkpoint
            or a is None
            or not lane
            or lane.saving
            or req in self.pending
            or lane.settings.get("lmcache.skip_save", False)
        ):
            return False
        end = min(end, r.num_tokens - 1)
        if end <= r.num_prompt_tokens:
            return False
        frontier = lane.coverage.visible if lane.coverage else 0
        cp = self.store.snapshot(
            req,
            r.num_preemptions + 1,
            r.num_prompt_tokens,
            end,
            frontier,
            self.pool.tables(a),
            lane.settings,
        )
        self.checkpoints[req] = cp
        self.captures.append(cp.capture)
        lane.detach()
        return True

    def _checkpoint_controls(self, requests):
        if self.captures:
            self.batch.preemption_captures = tuple(self.captures)
            self.captures.clear()
        if self.checkpoints:
            seals = []
            for req, cp in self.checkpoints.items():
                if cp.status == "captured":
                    r = requests.get(req)
                    if r and not r.num_stale_output_tokens and not r.num_in_flight_tokens:
                        seal = self.store.seal(cp, r.all_token_ids)
                        if seal:
                            seals.append(seal)
                if cp.cancel_pending:
                    self.cancels.append((req, cp.capture.generation))
                    cp.cancel_pending = False
            self.batch.preemption_seals = tuple(seals)
        if self.cancels:
            self.batch.preemption_cancels = tuple(self.cancels)
            self.cancels.clear()
        if self.releases:
            self.batch.preemption_releases = tuple(self.releases)
            self.releases.clear()

    def _prefill(self, schedule, requests):
        for req in schedule.preempted_req_ids or ():
            lane = self.lanes.get(req)
            if lane:
                lane.allocated = False
                self.store.api.cleanup(req)
        for req, n in schedule.num_scheduled_tokens.items():
            r = requests[req]
            a = self.pool.active[req]
            lane = self.lanes[req]
            end = min(r.num_tokens, r.num_computed_tokens + n)
            self.store.prefill(
                self.batch,
                req,
                r.all_token_ids[:end],
                r.num_prompt_tokens,
                self.pool.tables(a),
                a.offer.verified,
                r.num_computed_tokens,
                lane.settings,
            )

    def _windows(self, schedule, requests):
        saves = []
        for req in schedule.num_scheduled_tokens:
            lane = self.lanes[req]
            end = lane.next_save + self.store.window
            if lane.coverage is None or lane.saving is not None:
                continue
            r = requests[req]
            if end > accepted_kv_end(r):
                continue
            a = self.pool.active[req]
            # A complete hit can include the replayed final input. Storage
            # promotes only longer prefixes. Never rewrite an imported window.
            restored = end == lane.coverage.backed
            if not restored:
                self.store.save(
                    self.batch,
                    req,
                    r.all_token_ids[:end],
                    self.pool.tables(a),
                    lane.next_save,
                    lane.settings,
                )
            lane.saving = Window(req, a.epoch, lane.next_save, end, restored=restored)
            saves.append(lane.saving)
        return tuple(saves)

    def plan(self, schedule, requests) -> Step:
        if self.options.prefill:
            self._prefill(schedule, requests)
        windows = self._windows(schedule, requests) if self.store.window else ()
        self._checkpoint_controls(requests)
        releases = tuple(
            (req, self.retiring[req][0])
            for req in schedule.finished_req_ids
            if req in self.retiring
        )
        step = Step(
            next(self.serial),
            self.batch,
            tuple(self.coord.changes),
            tuple(self.coord.retired),
            frozenset(schedule.preempted_req_ids or ()),
            tuple(self.loads),
            tuple(self.admits),
            windows,
            tuple(self.advances),
            tuple(self.errors),
            releases,
        )
        self.batch = self.store.batch()
        self.coord.changes.clear()
        self.coord.retired.clear()
        self.loads.clear()
        self.admits.clear()
        self.advances.clear()
        self.errors.clear()
        return step

    def _results(self, meta: Report):
        p = meta.publication
        if p is not None:
            if self.store.admission is not None:
                self.store.admission.update(p.prefill_admission)
            for req, terminal in p.remote_fill_results.items():
                if req in self.lanes:
                    self.lanes[req].publication = terminal
        for result in meta.checkpoints:
            cp = self.checkpoints.get(result.req_id)
            if cp is None or result.generation != cp.capture.generation:
                continue
            if result.status == "restore_miss":
                op = self.pending.get(result.req_id)
                if op and op.key.attempt == result.load_generation:
                    op.available = (
                        result.end if op.available is None else min(result.end, op.available)
                    )
            else:
                cp.accept(result)

    def before_update(self, out):
        """Expose only safe terminal jobs to vLLM. This output is scheduler-local."""
        meta = out.kv_connector_worker_meta if out else None
        self.pending_source_fences = bool(meta and meta.pending_source_fences)
        if not meta:
            return ()
        self._results(meta)
        if meta.failed_prefills:
            out.failed_recving = {
                req
                for req, epoch in meta.failed_prefills
                if (lane := self.lanes.get(req)) and lane.allocated and lane.epoch == epoch
            }
        for req, epoch, rank in meta.released:
            held = self.retiring.get(req)
            if not held or epoch != held[0]:
                continue
            if not 0 <= rank < self.world:
                raise ValueError("Invalid storage retirement rank")
            held[1].add(rank)
            if len(held[1]) == self.world:
                del self.retiring[req]
                out.finished_sending = (out.finished_sending or set()) | {req}
        for receipt in meta.loads:
            key = receipt.key
            req = key.req
            op = self.pending.get(req)
            if not op or (status := op.record(receipt)) is None:
                continue
            self.pending.pop(req)
            self.store.api.cleanup(req)
            out.finished_recving = (out.finished_recving or set()) | {req}
            if key.checkpoint:
                self.releases.append((req, key.checkpoint, key.attempt))
            if op.cancelled:
                continue
            if status == "retry" and not self.options.require_prefix:
                cp = self.checkpoints[req]
                cp.retry_shorter(self.store.chunk, available_end=op.available)
                # A unanimous pre-DMA miss may fall back to the ordinary
                # prompt lookup after the one shorter checkpoint retry.
                self.retries.add(req)
                continue
            if status != "ready":
                out.failed_recving = (out.failed_recving or set()) | {req}
            else:
                self.lanes[req].received = True
                self.admits.append(key)
                self.checkpoints.pop(req, None)
        return meta.windows

    def commit_window(self, save: Window, accepted: int):
        """Publish one matching completion. The scheduler owns the reader fence."""
        req = save.req
        lane = self.lanes.get(req)
        if not lane or lane.epoch != save.epoch or lane.saving != save:
            return []
        if save.end > accepted or lane.coverage.backed > save.end:
            raise RuntimeError("A decode save exceeded the accepted prefix")
        visible = lane.coverage.commit(save.start, save.end, accepted)
        lane.saving = None
        lane.next_save = lane.committed_end = visible
        blocks = self.coord.release_covered(req, save.epoch, visible)
        self.advances.append((req, save.epoch, visible))
        return blocks

    def retry(self, r):
        req = r.request_id
        self.retries.remove(req)
        self.lanes[req].detach()
        r.num_computed_tokens = 0

    def finish(self, r):
        req = r.request_id
        lane = self.lanes.pop(req, None)
        self.retries.discard(req)
        self.coord.offers.pop(req, None)
        if self.store.admission:
            self.store.admission.finish(req)
        cp = self.checkpoints.pop(req, None)
        if cp:
            self.cancels.append((req, cp.capture.generation))
        if req in self.pending:
            self.pending[req].cancelled = True
            return False, None  # vLLM retains aborted async destinations through receive.
        if lane is None:
            return False, None
        self.store.api.cleanup(req)
        # An async load failure is already freed by the core's receive callback.
        # Never arm a second release on the send channel for that allocation.
        if lane.attempt and self.admits:
            self.admits[:] = [k for k in self.admits if k != lane.attempt]
        if lane.allocated and self.store.async_saves and (not lane.attempt or lane.received):
            self.retiring[req] = (lane.epoch, set())
        first = r.output_token_ids[0] if r.output_token_ids else None
        params = r.kv_transfer_params or {}
        result = self.store.handoff(params, lane.publication, first)
        if self.options.prefill and result is not None and params.get("do_remote_decode"):
            # v0.34 fills this field only for do_remote_prefill. The Falcon
            # proxy asks P for do_remote_decode and replays the last token on D.
            a = self.pool.active.get(req)
            if a is not None:
                result["remote_prefill_cached_tokens"] = a.offer.reusable
        return req in self.retiring, result
