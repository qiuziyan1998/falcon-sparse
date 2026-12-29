# Falcon Sparse interface and porting guide

This change keeps the v0.34 scheduling loop, V2 runner, Ascend attention, HCCL and storage engines. Falcon Sparse owns the meaning of a sparse read and the lifetime of the pages it allocates. A new replacement policy using the same model, KV representation and kernel interface should require changes only in Falcon Sparse.

## Ownership

| Question | Authority | Boundary |
| --- | --- | --- |
| Which tokens were accepted, and which steps have finished reading? | vLLM | The scheduler adapter reads the accepted end after reconciliation. `release_retained_kv_blocks` uses the engine's existing reader fence. |
| Which requests may be preempted, and in what order? | vLLM-Ascend | The recompute scheduler owns queue order, priority and immediate freeability. Its optional filter asks about a candidate request ID only under allocation pressure. |
| How much HBM is needed and where are pages placed? | Falcon Sparse | `Geometry`, `QueryPlan`, `Demand`, `Pool` and the cache builder account for the physical parents, aliasing and workspace. |
| What do each rank's attention rows mean? | Falcon Sparse | The V2 adapter passes final request IDs, persistent slots, offsets, rank and local tables to staging. A graph descriptor keeps its engine fields and gets an opaque layout key. |
| Which tokens should attention read? | Falcon Sparse | An index producer supplies logical IDs. A resident method returns attention IDs and transfer destinations. A compiled layer schedule shares the result with the correct consumers. |
| What is durably backed or still being read? | Falcon-KV | `SparseSession` owns the transport, lookup ticket, transfer feedback, layer fences and checkpoint acknowledgements. Source leases run through the final device read. |

No new launcher option or global registration is required. This work adds no per-layer collective, device copy or synchronization. A program using neither Falcon connector continues through the engine's existing providers. The Ascend provider API accepts version 1 and unversioned legacy providers. A mismatched explicit version fails during discovery.

### Separate the three kinds of state

1. **History.** The scheduler owns accepted sequence positions. `Coverage.backed` is the contiguous external extent and `visible` is the boundary usable by the current model step. They can differ by one even on a complete hit. All ends are exclusive. A sampled correction still needs its forward pass.
2. **Residency.** A `Tables` snapshot describes an allocation epoch and table version. A `Change` carries replacement or append data with the expected prior version. G0 live pages, protected scratch, the G1 owner and the consumer's rank are distinct. A batch reorder cannot transfer ownership.
3. **Selection.** A producer's current causal Top-K is temporary. A change to a resident slot or selection never changes accepted history or authorizes page release. Logical IDs saved for a later consumer must remain valid even if the attention kernel needs local remapped slots.

## Lifecycle

### Reserve and restore

The optional [layer-grouped decoder pool](docs/layer-grouped-bundles.md) derives the packing factor from each layer's stored key width, the physical producer count and the latent page layout. It budgets scale storage separately. The 54-page result is one mixed-precision example. Model compatibility checks stay separate from physical placement.

The startup plan derives target rows, draft invocations and scratch geometry from a single shape declaration. Physical reservation rounds up to the allocator's bundle size. Only the usable portion is exposed. Four-bank prefill reserves no decode scratch. At DCP1 the protected leading live columns serve as scratch on compact loads. At DCP greater than one the scratch header is separate from the live table. Dense restores expose an empty scratch tuple. The DCP dense admission test includes worst-case output growth. For example, 32 scratch pages × 128 tokens × 8 ranks covers 32,768 global positions. A 16,385-token input with 1,000 requested outputs and one draft token fits that budget and can use complete local shards. A 32,769-token input requires the compact route on a complete hit.

The scheduler obtains a verified lookup and reserves both groups before issuing an import. A worker first orders preemption captures against the old tables, then installs changes. `WorkerTables.load_target` freezes a rank-local page tuple with a request ID, allocation epoch, load attempt, checkpoint generation and frontier. `SparseSession.validate_load` checks the bound storage descriptor before a cold submission. The local table supplies the epoch for every layout. Only owner-sharded descriptors also carry an independent storage epoch.

Pending imports retain their target until a matching completion. Reader safety, source readiness and checkpoint acknowledgement are separate obligations. A rejected or cancelled transfer still needs the existing completion and release path. A readiness vote from one rank cannot authorize the entire group. Canonical P/D keys contain no scratch page, owner, rank or batch row.

### Execute

Resolve the provider at initialization and include its resident method identity in the decoder compilation signature. Capture and execution use the same static dimensions. Profile persistent workspace before assigning the remaining budget to KV. Providers declaring `accounts_for_physical_pool=True` already charge shared allocations once. Unversioned providers keep their previous accounting.

V2 owns batch compaction. The adapter submits tuples in the final row order to `Staging`. Scratch, source and routing buffers retain their device addresses across replay. The narrow all-gather layout is captured for balanced ownership. The wide layout remains available for skew and zero-owner ranks. The layout key augments an engine descriptor via `dataclasses.replace`. No engine descriptor is reconstructed from a list of assumed fields.

Each index producer gets one persistent state. `layer_schedule` precomputes producer, ordinal and optional next-follower copy edge at initialization. Only a follower's private scratch may be filled early. Its first conflicting access waits for the copy. Prefetch cannot cross a producer or draft boundary. For short owner-sharded rows the native planner reads the gathered packet and inverse row map directly. Replicated and long-row paths keep their existing packing rules. No placeholder owner map is needed on the replicated route.

### Publish and retire

For a decode window, only submit an end already covered by the accepted forward. At an exact chunk boundary the restored source can already include the replayed input. Each rank then revalidates the same admitted source and extent, avoiding a duplicate write. A genuine extension still needs confirmation for both groups. Every DCP rank advances its expected next window after the paired save. Only the writer reports the completion to the scheduler. Advancing the writer alone can leave it inside the next collective while its peers return to the model loop. A matching storage completion must still refer to the active epoch and exact pending window. After the engine reconciles speculative results, validate the end again before mutation. Then advance coverage and detach whole covered parents. The engine releases the detached handles after the last scheduled reader. Falcon-KV independently holds old source memory until its device-use fence completes.

On preemption, preserve capture before overwrite, waiting for outstanding sampling before sealing, matching the checkpoint generation and limiting restore to the sealed promise. On prefill, wait for every relevant plane, record the last device read, schedule the saves, then refill the rotating bank. Deferred finalization drains the late publication report once.

## Replacing a resident method

An attention-time replacement policy can use the existing connector and native attention. Supply a provider subclass in the plugin or an external adapter. The decoder connector's `get_ascend_sfa_provider()` returns that provider. Keep the normal connector name when selecting a different module via `kv_connector_module_path`.

```python
from falcon_sparse.integration.vllm.connector import FalconDecodeConnector as Base
from falcon_sparse.integration.vllm_ascend.provider import Provider


class MyProvider(Provider):
    resident_method = "my_package.methods.ExamplePlanner"


class FalconDecodeConnector(Base):
    @classmethod
    def get_ascend_sfa_provider(cls):
        return MyProvider()
```

This example shows the selection boundary. The implementation of `ExamplePlanner` belongs to the new method. Its qualified name must point to installed code. The runner imports it once during construction on the decoder.

| Operation | Required behavior |
| --- | --- |
| Construct with `capacity, width, world, rank, device, free_slot_first=...` | Allocate the method's shared workspace under profiling. Reject unsupported shapes before capture. |
| `allocate_state()` | Return independent persistent state for one producer. Key entries by persistent slot and epoch, never by model row. |
| Optional `register_warmup(geometry, rank)` | Register additional kernel specializations inside the existing startup registry. This hook concerns JIT only. |
| `run(state, topk, batch, *, packet=None, published=None)` | Return a `Payload` with attention IDs, misses, counts and destination slots. See `backends/ascend/pipeline.py` and `resident.py`. |

On the direct owner route, `packet` is the immutable rank-major all-gather result. `batch.inverse` maps model rows to its rows, and `topk` is writable output storage. `published`, when present, must get unmapped logical IDs in model order. On the packed route, `topk` contains the packed model queries and can be remapped in place. The method must honor per-row validity, causal bounds, request boundaries, rank placement and padding. Only transfer misses may write scratch. The pipeline remains responsible for copy ordering. See `tests/test_plan.py` for an executable test of this seam.

Methods that require a new KV encoding, change retained history or own additional persistent ranges must also update the memory and publication contracts. A replacement policy alone cannot express those operations. Distinguish the provider interface version from the compiled shape/format ABI. Bump the latter for incompatible state or kernel changes even when a class name is unchanged.

## Unmerged work reviewed

Both repositories were checked against their organization remotes. Each branch below has commits beyond Falcon-Infer `a20dcbd29` and Falcon-KV `aeb8bd6a7` on `main`. Commit pairs list Falcon-Infer first. This refactor does not activate these branches.

| Work | Interface now available | Still required before activation |
| --- | --- | --- |
| `feat/glm53-mtp-decode` at `be0ef52c5` / `bcf26df19` and the `_1221` variant at `5225595de` / `02217639f` | The shape calculation can describe four target rows and draft invocations of 4, 1 and 1 rows per request, with 8,192 logical scratch slots at Top-2048. | Add native specializations, accepted-row selection, recurrent hidden state and Top-K ownership, causal positions for mixed acceptance, separate graph keys and kernel warmup for each draft pass. Validate replay and checkpoint coverage at every rejection depth. |
| Prompt warmup and fixed residency in `dev-fh` at `028f4a7ce` / `5fbf01e8e`, `dev-lmy` at `3b4aa81c6` / `cc078301c` and `feat/fixed-prompt-kv-fused` at `105ed4abf` / `49b365b6a` | A worker-local `LoadTarget` identifies usable scratch at cold submission independent of later table growth. Submission and completion retain separate identities and fences. | Reserve persistent head/tail pages separately when required. Start optional DMA only after a real ticket and writable destination exist. Pace against the prior copy, fence the first reader, validate covered positions and publish residency only on success. Cancellation must drain issued copies before page reuse. |
| `feat/async-decode-offload` at `caa06e8c0` / `d986945da` | Accepted logical coverage, local addresses, storage acknowledgement and the engine's reader fence are independent. | Add ring slot generations, writer ownership, backpressure, bounded lookahead and all-rank installation of a new view before releasing the old view. A logical alias does not own a second copy of the physical parent. |

MTP3 is a planning example. The serving configuration continues to accept zero or one draft token. Prompt warmup into scratch and asynchronous ring management are separate from startup kernel warmup and the current decode-window policy.

## Porting checklist

Run `python tools/check_install.py decode --tp-size 8 --config /path/to/decode.yaml` with the intended runtime before loading weights. Use the matching prefiller YAML and `prefill` on the producer. The check verifies provider and hook compatibility before uncommon capture, release or preemption paths are reached.

* Compare the engine's accepted-token accounting, deferred frees and output order with `integration/vllm/{controller,scheduler,forward}.py`. Test a rejection, a cancelled restore, a reuse of the same request ID, a stale save and a preemption with a pending step.
* Verify preemption ordering, deferred readers and the KV-memory budget on an ordinary engine launch and a plugin launch. Validate the provider version and the memory accounting flag before caching it.
* Confirm V2's final batch slots, offsets and cache registration. Test a slotted descriptor with an extra field, target/draft capture and recapture, reordered rows, skewed owners, an empty rank and a padded final query.
* Keep the manifest in `storage/falcon_kv.py` aligned with `SparseSession`. A change to canonical positions or physical representation requires coordinated producer, decoder and storage validation.
* Run the plugin suite, Falcon-KV transfer and checkpoint tests, then `tools/verify_npu.py` on the target devices. Compare concurrent P/D through the proxy, and alternate full-model decoders over the same published pages. Report TTFT, TPOT, throughput, graph coverage, MTP acceptance and correctness separately. A truncated model can validate transport but cannot establish answer quality.
