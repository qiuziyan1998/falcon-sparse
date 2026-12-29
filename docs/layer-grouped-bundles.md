# Layer-grouped bundles for DSA decoders

**Falcon Sparse v0.34.** The decoder resolves the packing once from the physical cache layers that the attention backend creates. This plan describes the shared HBM allocations, tensor views and page IDs on every decoder rank. GLM-5.3 is a worked example. The layer count, index sharing pattern, quantization mix and grouping factor are inputs or results of the plan.

This is a decoder optimization for sparse attention with a latent/RoPE cache (G0) and a persistent indexer cache (G1). Keep the existing four-bank prefiller. Plain MLA has no G1 to pack and should use its own supported backend. Selecting this two-group connector for a model with no indexer must produce a clear configuration error.

## Select the layout from actual cache formats

A weight label such as W4A8 or W8A8 affects the HBM left after loading weights. It does not specify the KV representation. Ascend resolves the stored key dtype and scales **per indexer layer** in `vllm_ascend/attention/indexer.py::_build_cache_spec`. Some layers can stay BF16 even when the requested indexer dtype is INT8. The loaded target and draft can differ.

### Separate model compatibility from byte placement

1. **Provider and attention adapter.** Validate the model's attention semantics, shared-Top-K dependencies, RoPE, local heads, supported draft method, DCP and native kernels. [`Provider.signature`](../src/falcon_sparse/integration/vllm_ascend/provider.py) currently requires `glm_moe_dsa`, 512+64, a 128-wide indexer and Top-2048. Replace the model-name gate only as equivalent backend capabilities are established. Matching byte counts alone cannot qualify a different model. Carry the effective Top-K and draft depth into [`QueryPlan`](../src/falcon_sparse/core/plan.py) for scratch sizing. Keep native width limits explicit.
2. **Cache builder.** In [`FalconCacheBuilder.get_kv_cache_groups`](../src/falcon_sparse/integration/vllm_ascend/cache.py), normalize each `AscendMLAAttentionSpec` and `AscendSFAIndexerCacheSpec` into an ordered manifest before wrapping the two vLLM groups. Include draft layers once. Count each physical producer once, regardless of how many layers reuse its Top-K. Resolve each producer's main layer explicitly. Keep [`Geometry.sibling`](../src/falcon_sparse/config.py) as the adapter for today's naming convention. Supply the same producer map to `layer_schedule`, worker registration and the allocator. Never infer one producer every four layers.
3. **Physical plan.** A pure, immutable calculation in Falcon Sparse consumes the normalized manifest. It has no dependency on a model name, checkpoint path, weight label or device state. Use the same result for memory estimates and tensor construction. Preserve the model's logical layer order independently of how layers share backing storage.
4. **Storage and execution adapters.** Verify the resolved representations against Ascend attention, indexer writes, zeroing, Falcon-KV restore and checkpoint support. An unsupported format must fail before serving. Only a supported format can fall back to its existing layout.

Grouping covers all-BF16, all-INT8 and mixed BF16/INT8 indexers with the existing split BF16 G0 contract. Both replicated and request-owned G1 use the same per-rank packing. An INT8 key has one FP16 scale per token here. Ascend also describes FP8 keys with FP32 scales and packed four-bit keys with multiple scales. These need distinct format adapters. Falcon's current [key writer](../src/falcon_sparse/backends/ascend/ops.py), [resident kernels](../csrc/bindings.cpp), and Falcon-KV's `IndexerC8State` and `SparseLayout.c8` cannot be assumed to support those formats. Packed or differently quantized G0 also needs a validated attention and transfer path.

### What the manifest must record

| Input | Rule |
| --- | --- |
| G0 | Ordered physical main layers, draft flags, tokens per physical page, local KV heads, separate NoPE and RoPE widths, storage dtypes, per-plane strides and alignment. Verify the split against the actual spec. A total head size alone cannot define the split. |
| G1 | Ordered physical indexers, exact producer mapping, stored key width and dtype, scale count and dtype, any other auxiliary planes, quantization method and address convention. Preserve the layer mask even for two manifests with identical counts. |
| Local storage | Normalize the Ascend G1 replication multiplier to one physical copy before costing each rank, as the builder does today. The upstream page size can include both scales and DCP replication. Derive the planes separately to avoid double counting. |
| Eligibility | Require a common G0 geometry, compatible logical page lengths, integral per-plane mappings, stable contiguous views and a supported map for every precision. Reject unhandled compression, padding, strides or ambiguous producers. Preserve the legacy path where it is valid. |

Only key bytes share G0 storage. Count scale or other separately allocated bytes at their actual physical size. For example the current 128-wide INT8 format stores 128 key bytes plus 2 scale bytes per token. An FP8 format with the same key width and one FP32 scale would use 128 + 4. Representing both as a single `c8=True` loses information. Keep the existing boolean mask as a projection for the formats Falcon-KV can encode today.

## Resolve the factor once

A *parent* is the shared allocator's unit of ownership on a rank. A *region* is one main layer's contribution to a parent. Start with the existing validated [base layout](../src/falcon_sparse/core/layout.py) for the resolved format, before grouping. It determines the G0 pages per parent `a`. Grouping leaves this count unchanged.

* `L` is the physical main-layer count. For one region, `X` and `Y` are the bytes in `a` NoPE and RoPE pages. Set `R = X + Y`. For a new planar format with per-page plane sizes `x` and `y`, the smallest integral `a` is the LCM of `k[i] / gcd(k[i], x)` and `k[i] / gcd(k[i], y)` over all indexers. The backend must support that size and its exact page map before it can be used.
* For each physical indexer `i`, `k[i]` is key bytes per page and `s[i]` is separate auxiliary bytes per page. Use stored dimensions after any packing. For this split-plane mapping, both `X` and `Y` must be divisible by `k[i]`. Otherwise adjacent parents could share a physical key page.
* One region holds `u[i] = R / k[i]` key pages. The smallest common number of pages is `Q0 = lcm(u[i])`. It must match the registered base layout's indexer page count and addressing rules. Each indexer needs `w[i] = Q0 / u[i]` regions per set.
* The maximum number of sets fitting in G0 storage is `f_max = floor(L / sum(w))`. For a chosen factor `f >= 2`, one G1 parent holds `Q = f × Q0` pages across every indexer layer. Indexer `i` uses `f × w[i]` main-layer regions. The remaining `L - f × sum(w)` regions stay available to G0 whenever it owns that parent.

Set `"indexer_bundle_factor": "auto"` under the decoder's `kv_connector_extra_config` to choose the largest feasible factor. If fewer than two complete sets fit, the decoder keeps the original geometry, including any extra BF16 bank. Use an integer from 2 through the validated maximum for controlled comparisons. Invalid overrides fail during startup. Omitting the option or using integer `1` preserves the legacy path.

This policy maximizes indexer pages per parent. It does not guarantee maximum throughput. Larger factors increase scale storage and can keep a parent occupied longer with only a few live pages. Compare smaller factors when churn or G0 pressure matters. Keep selection independent of request order, instantaneous free memory and batch size.

For today's supported formats, each INT8 layer uses one region per set. Each BF16 layer uses one in a homogeneous layout or two in a mixed layout. `Geometry` uses this closed form of the following calculation after format validation.

```python
from math import lcm

def packing(L, X, Y, key_bytes):
    if not key_bytes:
        raise ValueError("The two-group decoder needs an indexer")
    if any(k <= 0 or X % k or Y % k for k in key_bytes):
        raise ValueError("A key page would cross a component boundary")
    per_region = [(X + Y) // k for k in key_bytes]
    pages_per_set = lcm(*per_region)
    widths = [pages_per_set // n for n in per_region]
    return pages_per_set, widths, L // sum(widths)
```

A zero maximum means the current layout needs extra backing beyond the main regions. Keep that legacy allocation in this case. Do not use a zero-page parent.

### Examples derived from the current planar formats

All rows use the same 128-token, single-head BF16 latent/RoPE geometry. Counts include any actual draft layers. The last column is the isolated owner charge for 1,048,576 tokens, excluding G0 and pool-wide overhead. The examples are synthetic capacity checks.

| Main layers | INT8 / BF16 indexers | G0 pages per parent | G1 pages per set | Auto factor | G1 pages per parent | G1 GiB, current → proposed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 79 | 21 / 1 | 2 | 18 | 3 | 54 | 10.061 → 3.339 |
| 79 | 22 / 0 | 1 | 9 | 3 | 27 | 9.926 → 3.341 |
| 79 | 0 / 22 | 2 | 9 | 3 | 27 | 19.767 → 6.596 |
| 79 | 14 / 8 | 2 | 18 | 2 | 36 | 10.924 → 4.975 |
| 60 | 5 / 5 | 2 | 18 | 4 | 72 | 8.151 → 1.888 |
| 64 | 0 / 64 | 2 | 9 | Legacy | 9 | 16.014 → 16.014 |

For all-INT8 keys the two G0 planes in **one** page are 128 KiB and 16 KiB. Both are divisible by a 16 KiB INT8 key page. A BF16 key page takes 32 KiB, so a single 16 KiB RoPE page is too small. Pairing two G0 pages makes both planes integral. In the mixed case this gives 18 INT8 or nine BF16 key pages per region. The common set of 18 needs one region per INT8 layer and two per BF16 layer. With 14 INT8 and eight BF16 layers, a set needs 30 regions and only two sets fit in 79. The base page count and grouping factor must be computed together.

## Construct and address the views

A parent on a rank is exclusively G0 or G1 until all references are released. When assigned to G0 it supplies every main layer. When assigned to G1 it supplies all indexers, and any remaining main regions are unavailable on that rank until the parent returns to the pool. G1 pages within that parent can belong to different requests. There is no per-layer allocator or additional graph-visible table per physical group.

### Deterministic grouping

1. Reserve each indexer's own main-layer sibling as the first member of its group. Queue the main layers without an indexer in manifest order. Walk the producers in main-layer order, drawing `f × w[i] - 1` members for each group. Keep leftover G0 layers in individual allocations.
2. For each group allocate one flat buffer. Lay out all NoPE segments first, then all RoPE segments, then the scale plane if present. [`allocate_views`](../src/falcon_sparse/backends/ascend/memory.py) selects a distinct contiguous slice for each main layer by ordinal. Only the first member shares the indexer's base pointer.
3. Give each indexer a contiguous key view of all its region bytes. Build the logical layer dictionary in original execution order. No tensor is concatenated during decode.

Let `P` be usable parents, `S = P + 1` count physical slots including null parent 0 and `T = f × S`. A group with `m = f × w[i]` members has `m × S × X` NoPE bytes and `m × S × Y` RoPE bytes. Their sum must equal `S × Q × k[i]`. Separately allocate `S × Q × s[i]` auxiliary bytes in that buffer. Each main layer has `a × S` rows per plane. Each key and scale tensor has `Q × S` rows, even when their per-token widths differ.

For the 79-layer, 21 INT8 + one BF16 example, 21 groups use three main layers each, one group uses six and ten main layers remain independent. That yields 32 allocations.

```text
INT8 group    [ N0 N1 N2 ][ R0 R1 R2 ][ FP16 scales ]
BF16 group    [ N0 N1 N2 N3 N4 N5 ][ R0 R1 R2 R3 R4 R5 ]
G0-only       [ N0 ][ R0 ]

Each N occupies 256 KiB × S. Each R occupies 32 KiB × S.
```

For example, suppose layer A has an INT8 indexer and layers B and C have none. When parent 7 holds G0, all three layers have their own data at that offset. When parent 7 holds G1, the same bytes store three sets of layer A's keys. Other indexers use the same page numbers in their own buffers. Parent 8 in these buffers can simultaneously hold live G0.

### Page IDs

The layout uses `P` parents for G0 and enumerates G1 as if it had `T - 1` virtual parents. The implementation calculates the following addresses directly without a second allocator.

```python
# base and virtual are ungrouped layouts with the same format.
def indexer_pages(parent, S, factor, virtual):
    assert 1 <= parent < S
    for j in range(factor):
        v = j * S + parent
        yield from virtual.block_ids_for_bundle(INDEX, v)
```

* G0 still uses `base.block_ids_for_bundle(LATENT, parent)`. The allocator has `P` physical parents. Do not multiply `slots_per_parent`, scratch length, layer count or rank count by `f`.
* Inverse lookup first validates `0 < page < Q × S`. Compute `v = virtual.bundle_id_for_block(INDEX, page)`, then `parent = v % S`. Reject zero. All virtual slots `j × S` are reserved. Use this inverse only on canonical IDs.
* Homogeneous INT8 and homogeneous BF16 use the ordinary split-plane enumeration with no permutation. For today's mixed layout, use `paired_bank_indexer_block_map(T)` once per consumer. Its `18T = Q × S` entries include padding. The scheduler records canonical BF16 IDs. Apply the map once to the INT8 keys and their scales, leaving BF16 IDs unchanged. A new format needs its own proven mapping or an identity layout.
* Validate page and token-slot maxima against the integer widths used by the native consumers. The physical slots, canonical IDs and post-map IDs must all agree on capacity.

**Mixed example.** With `S=8`, `f=3`, parent 2 and `j=1`, the virtual slot is 10 and `T=24`. BF16 IDs are `80–87, 272–279, 394, 418`. The corresponding INT8 IDs are `160–175, 404, 405`. These cover G0 pages 4 and 5 in the contributing layer segments. No other G0 parent is touched.

## Size the physical pool

Use the grouped formulas only when `f >= 2`. The stride `B` includes auxiliary storage even while a parent serves G0. For `I` physical indexers and `K` raw allocations,

```text
K = I + L - f × sum(w)
B = L × R + Q × sum(s)
  = sum over i of (f × w[i] × R + Q × s[i]) + (K - I) × R
```

Each layer region is charged once. In the mixed example, `B = 79 × 294,912 + 21 × 54 × 256 = 23,588,352` bytes. The old dedicated BF16-only region disappears because both BF16 banks now use real main layers.

Align each group's base and each main-layer NoPE view. [The memory tests](../tests/test_memory.py) check each NoPE pointer. Its segment stride `S × X` must be a multiple of backing alignment `A`. With 2 MiB alignment the slot quantum `q` is 8 for the mixed and BF16 cases and 16 for all INT8. Validate other required plane alignments separately and combine any additional quanta by LCM.

For the current backing allocator let `H` be the KV budget in bytes and `N` vLLM's final nominal block count after worker reconciliation. Use the actual final count for worker allocation, including any explicit block override.

```text
q = A / gcd(A, X) if A else 1
N = floor(H / B)                         # before overrides
overhead = ceil(K × A / B)
S = round_down(max(0, N - overhead), q)
usable_parents = max(0, S - 1)
required_nominal_blocks(U) = round_up(U + 1, q) + overhead
```

The worker allocates `S × B + K × A` bytes including alignment allowances. Require a nonempty live pool and preserve the existing null-only profiler path. Never pass the nominal block count to the permutation.

* For a single request let `U` be the combined G0 and G1 parent demand on its busiest rank. Compute both charges from one helper. In [`cache.py`](../src/falcon_sparse/integration/vllm_ascend/cache.py), charge `G1 = ceil(ceil(max_model_len / page_tokens) / Q)` to `IndexSpec` and `required_nominal_blocks(U) - 1 - G1` to `MainSpec`. Core already subtracts one null block. Keep the logical table widths unchanged.
* Derive G0 scratch from `QueryPlan.reserved_pages(a) / a`. Preserve the strict-prefix boundary and replay allowance, DCP1 scratch aliasing and permissive dense bound. In the current MTP1 example the 32 scratch pages take 16 parents for mixed or BF16 indexers, but 32 parents for all INT8. Continue to charge actual generated growth and uncovered checkpoint tails at admission and replay.
* For 1M, MTP1, strict DCP2 and 21 INT8 + one BF16, `U = 16 + 2 + 152 = 170`. The projected minimum is `179 × B = 3.932 GiB` per rank, versus 10.634 GiB with the current compact startup fix. This is the KV-only startup minimum for one request. Leave headroom for concurrent requests and generated tails.

## Implementation boundaries

Use this decoder example inside the existing `kv_connector_extra_config`.

```json
{
  "indexer_layout": "request",
  "require_prefix": true,
  "indexer_bundle_factor": "auto"
}
```

| Code | Responsibility |
| --- | --- |
| [Options](../src/falcon_sparse/integration/vllm/options.py) and [provider](../src/falcon_sparse/integration/vllm_ascend/provider.py) | Validate the policy and include it and the layout revision in the early compilation signature. Layer specs are available later. Check the ordered resolved manifest, including producer identities and per-layer dtypes, on projection and before binding caches. Require new capture if the local layout changes. |
| [Geometry](../src/falcon_sparse/config.py) | Hold the resolved groups, `a`, `Q`, widths, strides, alignment quantum and map type in one immutable plan. Use it for `backing()`, memory checks, `KVCacheTensor` descriptors and allocation. Preserve prefill and the legacy decoder exactly. |
| [Physical layout](../src/falcon_sparse/core/layout.py) | Wrap the existing base layout and virtual page enumerator. Report `Q` to all page-count callers. Keep the native bank count distinct from the packing factor. Count the scale plane for every physical page. Keep legacy byte estimators off the grouped path. |
| [Cache builder](../src/falcon_sparse/integration/vllm_ascend/cache.py) and [memory](../src/falcon_sparse/backends/ascend/memory.py) | Use the existing provider allocation hook. Slice views by group membership and component offsets. Reconcile the smallest worker budget before computing final addresses. Assert that the profiled and allocated manifests match. |
| [Allocator](../src/falcon_sparse/core/allocator.py) | Keep `Pool.cost`, `choose`, `_budget`, `reserve_future`, `helpful` and release semantics. Reuse existing holes first. A partially occupied parent stays G1 until its final page and deferred reader references are gone. |
| [Runtime](../src/falcon_sparse/integration/vllm_ascend/runtime.py), [staging](../src/falcon_sparse/runtime/staging.py), [zeroing](../src/falcon_sparse/integration/vllm_ascend/zero.py) and [storage](../src/falcon_sparse/storage/falcon_kv.py) | Use `indexer_ids(g, usable_parents)` consistently. Keep one canonical request table and only the distinct physical planes required by the format. Continue skipping zeroing of incoming DMA destinations. |
| Deployment | The `Falcon KV decode` line includes the effective factor and G0/G1 page counts when grouping is requested. Capacity tools should use the logged factor, usable capacity and layer counts, including draft layers. A missing factor means legacy layout. |

### Graph, transfer and checkpoint invariants

**Admission stays rank-aware.** For incremental demand `d`, a candidate owner `r` needs `d.common + ceil(max(0, d.index_pages - holes[r]) / Q)` free parents. Every other rank needs `d.common`. For replicated indexing every rank pays the G1 charge. Use the reservation-adjusted budget, apply watermarks once and retain the current workload tie-breaker. Keep the owner fixed through growth.

**Keep the steady-state layer path unchanged.** Calculate physical IDs when acquiring pages. Each request still needs `ceil(history / page_tokens)` indexer entries. Keep `Staging._addresses` on table changes, fixed graph inputs and the existing `slot_ids` operation. Do not add a per-layer lookup, remap kernel, copy, collective or JIT variant. Keep Lightning Indexer, DCP exchange, resident planning, H2D retrieval and SFA unchanged for supported formats.

**P and D must agree on the canonical KV representation.** Check physical layer order, precision, scale semantics, logical token positions, draft membership and page payloads. HBM grouping, physical IDs and local permutations belong only to the worker. Do not include them in remote cache keys. A precision mismatch must fail validation before loading pages. Changing weights alone does not authorize reuse of another model's KV.

For mixed storage, Falcon-KV's `SparseLayout.indexer_map` supplies the permutation. Direct restore uses `storage_process.run_indexer` → `load_group1_pages_direct` → `_plan_direct_page_buffers`. The native checkpoint transfer uses `IndexerC8State` with the same map on INT8 layers. Its slot factor stays **one** since both representations expose `Q × S` rows. Homogeneous formats use their existing unmapped transfer paths. Only the selected owner writes sharded G1.

Keep [`Worker.begin`](../src/falcon_sparse/integration/vllm/worker.py) ordering. Capture victims before any destination can be overwritten, retire the matching epochs, install table changes, validate the load attempt and wait for the existing rank votes before admission. A resumed request may receive another owner and physical IDs. Never put the old physical addresses into a durable checkpoint. Validate pointer registration and teardown for multiple tensor views of a single allocation.

## Worked deployment example — GLM-5.3, 21 INT8 and one BF16 indexer

With the MTP layer included, the indexer stores `21 × (128 + 2) + 256 = 2,986` bytes **per token** across all indexer layers. A 128-token page therefore holds 382,208 useful bytes. The present allocator assigns the same bundle ID across all 79 attention layers. For an indexer allocation, 57 of those layers have no indexer view.

| One request on its indexer owner | Current | Grouped |
| --- | ---: | ---: |
| Indexer pages per parent | 18 | 54 |
| Indexer tokens per parent | 2,304 | 6,912 |
| Bytes per physical parent, including scale storage | 23,689,728 | 23,588,352 |
| 60,000 input tokens, 469 indexer pages | 27 parents, 0.596 GiB | 9 parents, 0.198 GiB |
| 1,048,576 input tokens, 8,192 indexer pages | 456 parents, 10.061 GiB | 152 parents, 3.339 GiB |

The last two rows assume an empty pool and charge only indexer parents. The 1M payload is 2.916 GiB. Grouping saves 6.721 GiB, or **66.8% of the old indexer charge**. That recovers 94.1% of the gap between the old charge and the payload. The remaining gap comes from ten unused regions on indexer parents and rounding to whole parents. Other requests on the same rank can fill unused indexer pages.

### Effect on a decoder instance

With a 12 GiB KV budget **per rank**, 12 requests per DP instance, six requests owned by each rank, MTP1, a 65,536-token limit and decode-window retirement disabled, both layouts yield 535 usable parents per rank after alignment. These are CPU allocation simulations. They measure occupied capacity inside the preallocated pool. The process can still retain its entire KV allocation in HBM.

| Input + generated tokens per request | Latent parents per rank | Indexer parents per rank, old → grouped | Total occupied per rank, old → grouped |
| --- | ---: | ---: | ---: |
| 60,000 + 700 | 216 | 159 → 53 | 8.27 → 5.91 GiB (70.09% → 50.28%) |
| 61,440 + 4,096 | 300 | 171 → 57 | 10.39 → 7.84 GiB (88.04% → 66.73%) |

For the first row the projected end is 60,702 including two lookahead positions. Each request uses 16 scratch parents and two retained/live parents on both ranks. Each owner needs `6 × ceil(60,702 / 128) = 2,850` indexer pages. Partial parents are shared, so round **after** summing pages for that rank. Skew, fragmentation and longer generated tails can reduce admission capacity. The service's `max_num_seqs` and proxy limits remain separate.

### Cold-load efficiency for this example

The page order in the pseudocode is intentional. Enumerating six BF16 regions in memory order splits C8 destination runs. In this specific mixed example the base enumerator yields the 18-page paired order three times. It preserves the observed descriptor counts for contiguous allocations and leaves `Pool._acquire` unchanged.

| Input tokens | Current | Naive six-region order | Recommended paired order | Optional four-parent order |
| --- | ---: | ---: | ---: | ---: |
| 60,000 | 4,259 | 5,891 | 4,259 | 2,711 |
| 65,536 | 4,607 | 6,493 | 4,607 | 3,059 |
| 1,048,576 | 74,197 | 107,457 | 74,197 | 45,559 |

These are destination pointer/length pairs from Falcon-KV's Python planning logic with 1,024-token chunks, contiguous fresh parents and synthetic base addresses. The byte count is identical across the four orders. Actual DMA latency and hardware launch counts require profiling.

## Optional experiment for contiguous cold imports

Derive the page order from the **resolved layout and storage chunk size**. Keep this experiment independent of the capacity change. Four consecutive parents are only one possible choice.

1. For a chunk of `h = chunk_tokens / page_tokens` whole pages, a run of `t` complete parents ends on a chunk boundary when `t × Q` is divisible by `h`. The smallest such run is `t_min = h / gcd(h, Q)`. Without integral, aligned chunks keep the base order.
2. At initialization, evaluate multiples of `t_min` up to `h`. Compare the base order, canonical physical ID order and, for mixed precision, mapped INT8 ID order. For each chunk count contiguous runs separately in each address plane, including the scales. Sum across layers and divide by the number of parents. Discard alternatives that increase the worst per-chunk count. Keep the base order on a tie, otherwise prefer the shortest equally efficient run.
3. Cache the winning permutation of **relative handle positions**. Apply it only before publishing an initial import into fresh, consecutive, complete parents at a chunk boundary. Preserve physical parent identity, the rollback journal and reference counts. Keep the base order for holes, growth, fragmented allocations and partial tails. No per-layer sort, live data movement or additional NPU operation is needed.

At 1,024 tokens per chunk, `h=8`. For `Q=54`, four parents cover 216 pages or 27 chunks. The mapped INT8 order supplies 192 NoPE-derived pages followed by 24 RoPE-derived pages. For `Q=27`, the shortest aligned run is eight parents. For 14 INT8 and eight BF16 indexers with `Q=36`, two parents align but four give a better balance of descriptor counts.

I checked the descriptor calculation against Falcon-KV's isolated Python planner for six layouts and five chunk sizes using synthetic base addresses. Enable a different order only after measuring TTFT and TPOT on the target hardware.

## Verification and rollout

**Host evidence.** A CPU sweep exercised 582 synthetic manifests across 8–128 main layers, different producer positions and counts, and draft on/off. It covered 126 homogeneous INT8 cases, 126 homogeneous BF16 cases and 330 mixed cases. There were 296 grouped plans and 286 legacy fallbacks. Checks included capacity rounding, invalid overrides, canonical IDs, inverses, null exclusion and per-format byte coverage. These synthetic manifests exercise allocation geometry independently of model execution support.

Thirteen CPU tensor configurations with factors 2, 3, 4 and 8 passed aligned view, padding and live G0 preservation checks for both ordinary and fragmented destinations. The test invoked Falcon-KV's isolated Python layout and destination-planning functions with test bindings and wrote patterns at the returned offsets. The allocator also passed 2,500 randomized operations across DCP1/2/4/8, including 97 injected rollbacks.

1. In `test_memory.py` verify each mapped page touches only the corresponding parent's bytes. Cover both homogeneous paths, mixed masks with identical counts in different orders, nulls, scales, NoPE alignment, draft layers, partial final pages and buffer reuse. Test grouped layers independently of existing sibling-only alias assertions.
2. In `test_pool.py`, `test_manager.py` and `test_scheduler.py` check `Q-1`, `Q` and `Q+1` pages, mixed-length churn, owner pressure, shared holes, retained readers, generation growth, window release and checkpoint migration. Verify rollback and stale receipts. In `test_activation.py` check exact budget boundaries and one byte below, worker budgets of different sizes, unsupported formats, factor 1 and four-bank prefill.
3. Run [`tools/verify_npu.py --compare-bundles`](../tools/verify_npu.py) with multiple layers. Its C8 graph check compares ordered Top-K IDs and attention outputs exactly against factor 1. Test mixed-precision storage with the real layer manifest, including the MTP layer. Check key and scale bytes, empty owners, skew, preemption and new JIT artifacts after startup.
4. Compare the existing TP2/DCP2 deployment at batches 1/4/8/12 with 60,000 + 700 and 61,440 + 4,096 workloads. Isolate cold, repeat-hit and preempt/resume trials. Record per-rank parent use, unused G1 pages in live parents, transfers, preemptions, TTFT, TPOT and throughput. Measure the slowest rank and p50/p95/p99. Repeat with a different precision mix under the same budget.
5. Retain factor 1 as rollback until parity, memory savings and performance are confirmed. Drain outstanding loads and captures before restarting D with a different layout. Raise concurrency only after the fixed-batch comparison.
