# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Exercise Falcon-KV's actual pointer and lease protocol with CPU tensor storage."""

import pickle
from types import SimpleNamespace as NS

import pytest
import torch
from lmcache.v1.device_connector.sparse import PreparedSparseSource, PreparedSparseSourceLayer
from lmcache.v1.npu_connector import sparse_graph
from lmcache.v1.shared_cpu_cache import LocalLeaseHandle

from falcon_sparse.storage.graph import GraphSources

pytestmark = pytest.mark.engine


def test_mixed_lane_binding_retirement_and_capacity_change(monkeypatch):
    stream = object()
    events, released = [], []

    class Fence:
        ready = False

        def record(self, on):
            assert on is stream
            events.append(self)

        def query(self):
            return self.ready

        def synchronize(self):
            self.ready = True

    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: stream, Event=Fence), raising=False)
    monkeypatch.setattr(sparse_graph, "prepare_sparse_direct_destination_state", lambda *args: None)
    names = ("a", "b")
    planes = tuple(torch.zeros(2, 128, 1, d, dtype=torch.bfloat16) for d in (512, 64))
    graph = GraphSources(dict.fromkeys(names, planes), names, 4, 4096, 1024, "cpu")

    def new(num):
        lease = LocalLeaseHandle(
            lease_id=str(num),
            mapping=object(),
            retire=lambda key, proof: released.append((key, proof)),
        )
        layers = tuple(
            PreparedSparseSourceLayer((), torch.tensor([num * 4096 + i, num * 4096 + i + 1]))
            for i in (0, 2)
        )
        return PreparedSparseSource(layers, 1031, (1024, 7), torch.device("cpu"), owner_lease=lease)

    a, b = new(1), new(2)
    pointers = [v.ptrs.data_ptr() for v in graph.view(4)]
    for n, row in [(4, (a, None, b)), (4, (b, None, a)), (4, (b, a)), (2, (b, a)), (4, (a, b))]:
        leases = tuple(s.owner_lease.lease_id if s else "empty" for s in row)
        views = graph.bind(n, leases, row)
        assert [v.ptrs.data_ptr() for v in views] == pointers
        for layer, v in enumerate(views):
            for j in range(n):
                src = row[j] if j < len(row) else None
                columns = v.ptrs[:, j * 4 : (j + 1) * 4]
                if src is None:
                    assert not columns.any()
                    assert not v.valid_tokens[j].item()
                    continue
                values = src.layers[layer].chunk_ptrs_npu
                assert columns[0, :2].tolist() == values.tolist()
                assert (
                    columns[1, :2].tolist()
                    == (values + torch.tensor([1024 * 1024, 7 * 1024])).tolist()
                )
                assert v.valid_tokens[j].item() == 1031
                assert not columns[:, 2:].any()
        graph.collect({"1": a, "2": b})
        assert not events, "pure row changes must not enqueue a stream fence"

    a.owner_lease.release("fenced")
    graph.collect({"2": b})
    assert len(events) == 1 and not released
    # Repeating the last row order must not bypass the retirement fence.
    with pytest.raises(RuntimeError, match="after retirement"):
        graph.bind(4, ("1", "2"), (a, b))
    graph.bind(4, ("2",), (b,))
    graph.collect({"2": b})
    assert not released
    events[0].ready = True
    graph.collect({"2": b})
    assert released == [("1", "fenced")]
    b.owner_lease.release("fenced")
    graph.close()
    assert released == [("1", "fenced"), ("2", "fenced")]
    assert graph.lifetime.sources_drained()


def test_ownerless_source_rejected_before_upload(monkeypatch):
    monkeypatch.setattr(torch, "npu", NS(current_stream=object, Event=object), raising=False)
    monkeypatch.setattr(sparse_graph, "prepare_sparse_direct_destination_state", lambda *args: None)
    planes = tuple(torch.empty(2, 128, 1, d) for d in (512, 64))
    graph = GraphSources({"key": planes}, ["key"], 1, 1024, 1024, "cpu")
    with pytest.raises(RuntimeError, match="import lease"):
        graph.bind(1, ["id"], [NS(binding_token=object(), owner_lease=None)])
    assert not graph.view(1)[0].valid_tokens.any()
    graph.close()


def test_final_source_is_polled_after_last_request(monkeypatch):
    from test_scheduler import create
    from test_worker import install, project
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator

    scheduler = create(monkeypatch, [])
    workers = [install(monkeypatch, scheduler, i)[0] for i in range(8)]
    last = workers[-1].kv_connector.worker
    retired = []
    stream = object()

    class Fence:
        ready = False

        def record(self, on):
            assert on is stream

        def query(self):
            return self.ready

    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: stream, Event=Fence), raising=False)
    monkeypatch.setattr(sparse_graph, "prepare_sparse_direct_destination_state", lambda *args: None)
    planes = tuple(torch.empty(2, 128, 1, d) for d in (512, 64))
    graph = GraphSources({"layer": planes}, ["layer"], 1, 1024, 1024, "cpu")
    last.runtime = NS(graph=graph)
    lease = LocalLeaseHandle(
        lease_id="final", mapping=object(), retire=lambda key, proof: retired.append((key, proof))
    )
    source = PreparedSparseSource(
        (PreparedSparseSourceLayer((), torch.tensor([4096])),),
        1024,
        (1024,),
        torch.device("cpu"),
        owner_lease=lease,
    )
    graph.bind(1, ["final"], [source])
    lease.release("fenced")
    # Dropping the last scheduler allocation must not strand the graph's
    # additional read hold if its event isn't ready on the control-only step.
    scheduler.kv_cache_manager.coordinator.retired.append(("final", 1))
    combine = KVOutputAggregator(8)

    def poll():
        step = scheduler.schedule()
        assert not step.num_scheduled_tokens
        # Simulate the graph lifetime check also on the final idle step.
        results = []
        for active in workers:
            local = project(monkeypatch, active, step)
            if active.kv_connector.worker is last and step.kv_connector_metadata.retired:
                graph.collect(last.sources)
            # The real aggregator receives independent process messages and
            # may mutate rank zero's copy of EMPTY_MODEL_RUNNER_OUTPUT.
            results.append(pickle.loads(pickle.dumps(active.no_forward(local))))
        scheduler.update_from_output(step, combine.aggregate(results))

    poll()
    assert not retired
    assert scheduler.has_requests()
    Fence.ready = True
    poll()
    assert retired == [("final", "fenced")]
    assert not scheduler.has_requests()
    graph.close()
