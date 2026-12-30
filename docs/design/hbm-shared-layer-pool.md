# Temporal DSA layer pool

## Goal

Decoder DSA currently gives every latent and indexer layer its own physical
bundle. A compact decode step needs only the bundle for the layer being
executed, so this multiplies the resident scratch footprint by the number of
layers. The temporal pool keeps one bundle per logical block on each rank and
lets every layer reuse it in model order.

## Layout

The cache builder emits one `KVCacheTensor` whose `shared_by` list contains all
latent layers followed by all indexer layers. Its stride is the existing DSA
bundle size, including the C8 scale sidecar when present. The existing worker
allocator and `reshape_dsa_shared_pool_raw` then create the normal latent and
indexer views from the same raw bundle. No block-table, slot-mapping, DCP rank,
or checkpoint format changes are needed.

The raw layout still contains the latent pages and indexer pages at their
existing physical offsets. Sharing is temporal across layers, not an overlap
between the two cache kinds. A layer sees its own latent and indexer rows while
it runs, then the next layer may overwrite those rows after attention has
finished reading them.

## Safety contract

The feature is opt-in with `VLLM_ASCEND_DSA_SHARED_LAYER_POOL=1` and is
decode-only. It requires `indexer_bundle_factor=1`, because grouped indexer
regions use a wider per-layer physical layout that the current graph ABI does
not expose as a temporal pool. Prefill and four-bank layerwise DMA retain their
existing per-layer allocation.

The pool is intended for compact resident decode. That path does not save the
current decode layer asynchronously when the decode-window save size is zero.
The normal layer order therefore gives the required reuse fence. Deployments
that enable asynchronous decode-window saves must leave this switch off until a
save-completion event is added to the connector interface.

Request allocation, DCP ownership, null blocks, preemption, and checkpoint
identity remain unchanged. A request still owns the same logical block IDs on
all layers. Only the physical layer multiplier changes, so the scheduler's
capacity and the worker's `num_blocks` continue to describe the same parent
bundle pool.

## Planner accounting

The vLLM DSA planner receives the same switch. It charges one latent/indexer
bundle and one alignment per parent instead of multiplying the bundle by the
number of layers. Falcon's `Geometry`, the planner layout, and the worker raw
allocation therefore agree on the byte count. C8 scales remain charged once
per physical bundle.

## Validation

The CPU tests cover the opt-in backing manifest, byte accounting, and rejection
of prefill or grouped-indexer configurations. The existing worker reshape tests
continue to validate the physical views. An NPU smoke test should use a small
model or a low `max_num_seqs`, verify that all layer views alias one raw tensor,
then run a two-request decode and compare logits with the feature disabled.
