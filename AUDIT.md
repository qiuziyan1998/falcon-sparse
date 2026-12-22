# Falcon Sparse 0.34 audit

**Decision · 21 December 2026**

Proceed to controlled Ascend qualification. Keep the original Falcon deployment
as the performance and output reference. The host checks do not establish
CANN build compatibility, hardware ordering, numerical equivalence or TTFT
and TPOT parity. This review made no deployment changes.

## Scope and source boundaries

The source kit captures the local changes on `feat/falcon-sparse-offload`.
Apply its three patches to the exact revisions in `BASES.txt`. The standalone
package is supplied as source. The comparison branches serve as references
and are separate from the patch bases.

| Component | Reviewed baseline | Responsibility in this port |
| --- | --- | --- |
| vLLM | `62d4bc3c7e`, v0.34.0 | Request and token progress, queues, slot life, deferred frees, model runner and graph execution. Two protected factories and one optional full-graph layout interface. |
| vLLM-Ascend | `799cc9d37`, releases/v0.34.0 | Platform, SFA and indexer selection, recompute policy hooks, V2 metadata and execution order. |
| Falcon-KV | Patch base `16e7a22a`, checked through `7888bf02` | Storage session, shared pages, DMA, tickets, process RPC, publication, checkpoint capture, writeback and reclamation. |
| Falcon-Infer | Original extraction `e4ba7b3ac`, checked through `503544674` | Reference on `feat/decoder-dcp-optimization`. Its newer recursive tensor-signature cleanup applies to the old graph implementation. The V2 port has no copy of that closure. |
| Falcon Sparse | Local package, ABI 2 | Admission, physical placement, per-rank tables, resident planning, source lifetimes and the adapters to the two engines. |

The selected trial uses GLM DSA, BF16 latent/RoPE, BF16 and/or C8 index keys,
FP16 scale sidecars, 128-token pages and Top-2048. P uses TP8, DCP1,
four rotating banks, eager chunked prefill and a persistent draft lane when
MTP is present. D uses process storage, asynchronous restore and one fixed
draft token in the examples. DCP1 with replicated G1 and TP=DCP 2/4/8 with
replicated or request-owned G1 are separate placements. Validate each target
topology independently. See [the launch contract](README.md#supported-first-trial).

Falcon is selected by its external connector. The installed package has no
global activation hook. Local APC, HiSparse and the other Ascend sparse
offloader stay off for this trial. Prefill DCP, mixed P/D in a single engine,
PCP or PP above one, wider/adaptive drafts and final-hidden-state bootstrap
are outside the reviewed contract. The separate experimental prefill-DCP
branch was not a donor.

## Findings and corrections

| Trigger and observed fault | Correction and validation |
| --- | --- |
| An exception partway through physical page installation stranded parents or invented reusable G1 slots. A failed scheduler wrapper left 517 non-null handles and one table delta. Retrying returned two empty rows. | [Allocator](src/falcon_sparse/core/allocator.py) and [manager](src/falcon_sparse/integration/vllm/manager.py) roll back the physical reservation, handles and deltas together. Faults at pages 2, 66 and 75 restored the initial 504 free parents on the simulated ranks. A retry produced 61 G0 and 481 G1 columns. Growth publishes appended columns only. See `test_pool.py` and `test_manager.py`. |
| A cold hit near a bundle boundary could be admitted without space for last-token replay, MTP padding and lookahead. Other short histories unnecessarily selected compact retrieval. | [Sizing](src/falcon_sparse/integration/vllm_ascend/cache.py) and admission cover the scratch header and the live parent boundary. The storage adapter reuses Falcon-KV's resident fit calculation with the output horizon. Tested at 18,432 and around 32,768 tokens, including streaming. |
| A delayed storage release could provoke another preemption. The final source lease could remain held forever if the last device event completed after the scheduler went idle. | Report in-progress block frees and poll outstanding [source retirements](src/falcon_sparse/storage/graph.py) on control-only steps. Tests delayed the final rank and last reader independently. No device-wide wait was added to service steps. |
| A failed or expired checkpoint could terminate even a non-strict resume. Treating a shortened restore as fully verified would also break the original checkpoint promise. | [Admission and reconciliation](src/falcon_sparse/integration/vllm/controller.py) preserve the sealed end for strict requests. Non-strict recovery uses a shorter valid checkpoint when available or a fresh lookup bounded by a confirmed window or the prompt. Mixed or post-DMA failures still fail closed. Tests cover ownership changes, stale generations, cancellation, split receipts and delayed release. |
| A fixed-slot page lost after P lookup made the external session raise for the whole worker. Flat invalid block IDs are ambiguous with two groups. P is already running during reload. | For a preflight-confirmed miss, [the worker](src/falcon_sparse/integration/vllm/worker.py) points that row's reads at reserved null pages, drains the bank protocol, suppresses publication and excludes queued chunks of the same allocation. The scheduler checks the request and epoch, discards its output and uses the configured error policy. Other requests finish. Unidentified transfer failures still raise. Tested both groups, reordered rows, an async follow-up chunk, stale reports, and legacy block feedback in Falcon-KV. |
| P omitted the cache-hit field expected by the handoff and repeatedly serialized the prompt prefix after lookup. | Return the reusable prefix for remote decode. Claim cached hashes and digests before clearing the lookup and reuse the existing CRC, alignment and configuration checks. Mutation tests force the normal full-metadata fallback. |
| V2 sampler warmup scheduled synthetic request IDs absent from Falcon's tables. A warmup OOM could leave the connector disabled. | [The runner](src/falcon_sparse/integration/vllm_ascend/runner.py) warms ordinary V2 table kernels and uses dummy physical attention rows while transfer is disabled. The Ascend OOM handler restores the connector. Exercised both roles and the worker exception path. |
| Balanced owner batches used a full packet per rank. Simply narrowing all graphs would overflow on skewed owners. | [Graph variants](src/falcon_sparse/integration/vllm_ascend/graphs.py) pre-capture a balanced layout for eligible uniform batches and retain the full shape. Selection follows actual request order, row counts and busiest owner including empty peers. Tests use V2 dispatch and capture code with CPU stand-ins, including failed capture, release and recapture. **Cost** is extra graph memory and capture time. |
| Shared-index consumers delayed the query all-gather behind the incoming copy. One-step MTP also waited for a CPU length round trip despite already exact device positions. | Launch the gather before the consumer's first KV access, retaining the copy fence before writes. The length shortcut requires reusable target metadata, single fixed draft, no FIA and no PP count sync. A 68-case CPU comparison covered rejection, padding and reordered requests. Producer and ordinary Ascend ordering stay unchanged. |
| Repeated slot preparation built unused bank/precision combinations. Odd token capacities could change the alignment of subsequent planes. V2 also re-resolved the connector during replay. | [Staging](src/falcon_sparse/runtime/staging.py) groups actual planes, keeps aligned strides and stable buffers, and refreshes addresses on a row signature change. The provider is cached on the transfer config and keyed by connector name and module. Tests check odd sizes, data addresses, disabled discovery, serialization and connector changes. |
| The extracted planners omitted the optional DCP free-slot-first behavior. | Restored both replicated and request-owned variants in the private native namespace. The option defaults off. CMake source generation, dispatcher schemas, tensor alias declarations and Meta dispatch passed on host. Native execution remains a device check. |
| With GC disabled the older Falcon-KV integration accumulated references during RPC encoding and deferred cache hits after process lookups. | Brought over the donor cleanup from `aeb8bd6a`. Five donor regressions exposed the omissions, including payload references growing from 3 to 35 over 32 encodes. The corrected RPC and CPU runtime tests pass with GC off. |

The original C8 destination-layout and page-error test fixtures had drifted
from the donor interfaces. They now use the current layout, explicit owner
lease and the specific unavailable-page exception. Fault assertions remain in
place. The legacy path still reports Group-1 block IDs when appropriate.

## Host evidence

These are selected suites run on Windows with Python 3.11 and CPU torch.
The target image is Linux aarch64 with Python 3.12. The local harness used
the checked-out engine and storage Python code, scripted storage results,
device import stubs, CPU tensor oracles and stand-ins for graph recording,
events and streams. Some storage tests extract individual functions from the
source. The storage suites also include real subprocess and IPC tests. The
HTTP timing tests use a loopback server. No device binary was compiled here.

| Suite | Passed | Exclusions |
| --- | ---: | --- |
| Falcon Sparse | 146 | Includes real scheduler, connector, CLI and V2 dispatch paths. |
| vLLM | 108 | One CUDA/ROCm memory-profiling test skipped. |
| vLLM-Ascend | 917 | One unavailable fixed-token scoring case skipped. Worker tests used their configuration fixture. |
| Falcon-KV | 2,267 | One NPU upload and two Linux Gloo cases skipped. Four historical byte-plan cases deselected because their referenced Git object was absent. Includes donor-specific compatibility tests with the legacy engine sources. |

The following are comparisons to the **pre-audit plugin snapshot**. They
measure work in host fixtures and cannot establish a speedup over Falcon-Infer.

* A 79-layer, 22-indexer fixture, eight requests and two query rows per
  request reduced counted tensor operations in repeated metadata preparation.
  P went from 198 to 18. DCP8 with request owners went from 68 to 33,
  DCP8 replicated from 38 to 20 and DCP1 from 36 to 18. View, allocation
  and slicing operations were excluded. These counts do not equal device launches.
* For balanced DCP8 with eight requests, two queries per request and
  Top-2048 INT32 IDs, the planned indexer packet fell from 16 to 2 rows per
  rank. Gathered storage fell from 1 MiB to 128 KiB per rank. Skew may
  still select the full shape.
* Pickled storage metadata across fifteen 4,096-token P chunks for a
  61,440-token synthetic prompt fell from 1,615,697 to 315,485 bytes.
  This is a serialization proxy. It excludes transport overhead and KV payloads.
* After the first provider lookup, 40 repeated calls made zero connector
  factory calls. A host microbenchmark went from about 2.0 to 0.18 µs per
  lookup. This is a small CPU change.

## Hardware release gates

1. **Build and identify the stack.** Follow the [build guide](README.md#build-on-each-target).
   Rebuild the private planner libraries for ABI 2 and the target torch/CANN
   combination. Run `tools/check_install.py` on both roles and confirm worker
   library paths. Keep Falcon-Infer out of the new Python environment.
2. **Check native correctness.** Run [the device probes](README.md#2-exercise-the-native-attention-chain-without-model-weights).
   Compare rank-local IDs, valid counts, both KV planes, empty shards and
   attention output against the CPU oracle. Exercise balanced and full
   packets, optional free-slot-first, graph replay and eager mode. V0.34
   uses its head-major query and FP32 max/sum exchange as a matched pair.
   The old fused packet kernel, legacy graph dispatcher and independent-DP
   guardian are not part of this implementation. Measure the whole path.
3. **Exercise the service.** Compare every token against the resident
   reference for fresh, repeated and partial prefixes. Run multi-host
   Mooncake and the placement-aware RemoteFill proxy separately. Check
   identical page fingerprints, delayed bank DMA through reuse, failed
   publication, cancellation, preemption, sealed checkpoint restore and
   reclamation under pressure. Inspect peak and retired HBM and CPU memory.
   Repeat with the actual DP and EP topology, changing batch sizes and
   uneven ranks. Check the JIT cache and per-rank launch gaps after warmup.
4. **Measure the regression gate.** Use [the paired streaming client](README.md#4-compare-streaming-performance).
   The default 20K run can remain dense. Use a 65,536 model limit on P
   and D and 61,440 input tokens to exercise compact DCP8. Compare median
   and p95 TTFT and TPOT, output IDs, finish reasons, cache coverage,
   speculation acceptance, throughput and peak memory. Record startup and
   graph capture separately. Any divergence or slowdown requires investigation
   before rollout. A host pass or a faster isolated kernel cannot clear this gate.
