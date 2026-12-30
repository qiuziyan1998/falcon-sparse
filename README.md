# Falcon Sparse for vLLM 0.34

This is an experimental source port for Ascend910B2 and Ascend910B3. The installation uses
vLLM Model Runner V2, the Ascend SFA attention backend, and Falcon-KV. Select
Falcon by the external KV connector in [examples/serve.sh](examples/serve.sh).
Installing this package creates no global hooks. A launch without a Falcon
connector continues to use the engine's normal scheduler and attention.

The [interface guide](DESIGN.md) explains memory ownership, capture layouts,
resident method replacement and the limits of future MTP and scratch plans.

Read the [audit report](AUDIT.md) for exact baselines, corrected defects,
test coverage and the remaining device checks. The default 20K launcher is
a smoke test. Use the [long-context comparison](#4-compare-streaming-performance)
to exercise sparse H2D on DCP8.

**Verification status.** Host tests exercise the Python engine interfaces,
a scripted storage boundary and CPU address and attention oracles. The native
chain has also run on four Ascend910B2 devices. Qualify the service with the
intended weights, topology and traffic before drawing performance conclusions.

## What to install

Use four source directories with the matching changes applied. The two
upstream checkouts and Falcon-KV need their integration changes even when
installing the new package from a wheel.

| Directory | Base revision | Responsibility |
| --- | --- | --- |
| `vllm` | `62d4bc3c7e`, tag `v0.34.0` | Own request progress, queues and fences. Two protected factories select the manager and coordinator. An optional V2 hook captures alternative full-graph input layouts. |
| `vllm-ascend` | `799cc9d37` on `releases/v0.34.0` | Resolve the connector's optional SFA provider, choose the scheduler, cache builder and runner, and expose replay and preemption decisions. |
| `falcon-kv` | `16e7a22a` | Own LMCache storage, lookup tickets, native transfers, shared memory, publication, checkpoints and reclamation. |
| `falcon-sparse` | This package | Own placement, sparse policy, physical row translation, graph bindings and the resident planner. |

The algorithm and AscendC planner come from Falcon-Infer
`feat/decoder-dcp-optimization`. The original port used `e4ba7b3ac` and the review checked `503544674` plus Falcon-KV `7888bf02`. The Falcon-Infer checkout also installs a
package named `vllm`. Keep it out of this environment and out of `PYTHONPATH`.
The same applies to an independent LMCache distribution that shadows Falcon-KV.
Leave the stock Ascend sparse offload setting and HiSparse disabled.

### Supported first trial

* Use the **same local GLM DSA model and path** on P and D. The model type is
  `glm_moe_dsa`, with BF16 latent/RoPE dimensions 512+64, 128-wide indexer
  keys, Top-2048 and single KV heads. The indexer can have BF16 and int8
  layers with FP16 scales. The sample command assumes Ascend-quantized weights.
* P uses TP8, DCP1, eager chunked prefill and four rotating banks. With MTP,
  the trailing draft layer has its own persistent lane. D uses TP8=DCP8,
  request-owned G1 by default, 128-token pages and 128-token DCP stripes.
  Each request has one indexer owner. Its G0 latent and RoPE history stays
  sharded. Use `replicated` for the same decoder with G1 on all ranks.
  Uniform DCP decode graphs capture both the balanced owner capacity and
  the original full capacity for skewed placements. This costs extra startup
  time and graph memory. The runtime selects the shape from the worker's
  final row order. No rank skips an indexer collective.
* To pack more G1 pages into each shared HBM allocation, add
  `"indexer_bundle_factor": "auto"` to **D's** `kv_connector_extra_config`.
  The [grouped layout](docs/layer-grouped-bundles.md) uses the actual BF16
  and INT8 layer counts, including MTP. The decoder logs the effective
  factor and pages per parent at startup. A supported positive integer
  fixes the factor. Omitting it or setting `1` keeps the original layout.
  Drain and restart D to change it. P and the stored KV format stay unchanged.
  With the [four-host launch template](examples/ansible/templates/run_falcon.sh),
  add `-e indexer_bundle_factor=auto` to the Ansible `--tags sync` or
  `--tags configure` command. Run `--tags start` after the template is rendered.
  Use the matching playbook and role YAMLs from the deployment release.
* The optional DCP resident policy uses unallocated slots before evicting
  previously selected tokens. Set `"free_slot_first":true` inside D's
  `kv_connector_extra_config` to opt in. The default is false. Keep it the
  same on both sides of a performance comparison. The old Falcon-Infer
  environment flags do not configure this package.
* The model can use zero or one fixed speculative token. The launcher enables
  one. A change in MTP requires matching P and D model manifests. Keep PCP and
  pipeline parallelism at 1. Disable local prefix caching. The examples use
  one DP instance per host. Wider drafts, prefill DCP, local prefix sharing,
  final-hidden-state bootstrap and mixed P/D in one engine are outside this trial.
* D's strict prefix check is explicit in the example. A fresh prompt needs
  at least its first N−1 positions verified. A zero hit fails. A preempted
  request must meet the original sealed checkpoint end. D replays the last
  input token. Never append P's first sampled output to D's prompt in this test.
* Set `"require_prefix": true` in D's `kv_connector_extra_config` for compact
  startup sizing. The planner budgets the full index on its owner, scratch
  and up to two live latent bundles for replay. Generated KV grows on demand.
  Setting strict admission only in LMCache leaves the dense startup budget
  in place because the engine sizes the pool before opening storage.

## Build on each target

Start in an activated Linux aarch64 Python 3.12 environment with CANN
`9.3.0` (the pinned Ascend tree specifies `9.3.0_20261128161700`), torch
`2.13.0`, torch-npu `2.13.0.post1`, triton-ascend
`3.6.0+dev20261215`, transformers `5.19.0`, the matching Ascend Mooncake
store and transfer engine, HIXL, a C++ compiler and the dependencies from the
three base repositories. Source CANN's `set_env.sh` first. The commands assume
that the dependencies, build tools including CMake, Ninja, pybind11 and
setuptools, and pinned submodule materials are available in the test environment.
They avoid replacing the installed torch ABI. Python 3.11 selects Falcon-KV's
older Falcon-Infer build profile. For a 910B2 build, use Python 3.12 and
CANN 9.3, set `SOC_VERSION=ascend910b2` and pass `Ascend910B2` to
`tools/build_kernels.sh`. Rebuild the native components when switching SoCs.

```bash
set -euo pipefail
ROOT=/workspace/falcon-v034
V="$ROOT/vllm"
A="$ROOT/vllm-ascend"
K="$ROOT/falcon-kv"
F="$ROOT/falcon-sparse"
export PYTHON="$VIRTUAL_ENV/bin/python"
export SOC_VERSION=ascend910b3 COMPILE_CUSTOM_KERNELS=1
export PYTHONHASHSEED=0
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"

git -C "$A" submodule update --init --recursive
git -C "$K" submodule update --init --recursive
install_local() {
    uv pip install --python "$PYTHON" --no-build-isolation --no-deps --no-index -e "$1"
}
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.34.0 install_local "$V"
install_local "$A"
VLLM_TARGET_DEVICE=ascend USE_HIXL=1 install_local "$K"
cd "$F"
bash tools/build_kernels.sh Ascend910B3
install_local "$F"
```

Falcon-KV uses the pinned `third_party/kvcache-ops` at `9f18d233`. The
Ascend checkout pins Catlass at `41bf90da`. Use a clean build directory for
the selected stack. The Falcon build generates five native variants for
replicated, striped and owner-directed planning, including both DCP
free-slot-first planners. Rebuild the plugin libraries when upgrading
from the three-variant build. It installs two libraries
under `src/falcon_sparse/_native/` and loads the private `torch.ops.falcon_sparse`
namespace. Rebuild these libraries after changes to `csrc/` or the torch/CANN
ABI. A source-only wheel cannot run the decoder. Python-only changes in an
editable install require a process restart.

## Verify in increasing order of scope

### 1. Check the installation and host contracts

Edit the two YAMLs before starting the services. Replace the example addresses
`192.0.2.10` and `192.0.2.11`, point both sides to the same reachable
Mooncake master, and set each host's own `extra_config.local_hostname`. Use
the appropriate network interface for HCCL and Gloo. On each host set
`VLLM_HOST_IP` to the same reachable address as `local_hostname` so the
shared transfer engine advertises the intended NIC. These are example limits,
with 128 GiB shared CPU cache per host and a separate 64,000,000,000-byte
Mooncake segment. Check container RAM, free `/dev/shm`, locked-memory limits
and remaining OS memory. Adjust the YAMLs for the actual machine.

For a single-host P/D smoke test on 910B2 with CANN 9.3, use disjoint
device groups, set `HCCL_INTRA_ROCE_ENABLE=1` on both roles and check that
the selected cards have RoCE addresses. The tested setup also used
`PYTORCH_NPU_ALLOC_CONF=expandable_segments:False`. The process-mode decoder
gives HIXL a second virtual address for the existing CPU slab. This lets HIXL
register the same physical pages that the decoder already mapped for H2D.
The sender also uses separate mappings on this stack when Ascend remote
storage and intra-host RoCE are enabled. Rebuild Falcon-KV after changing
the registration code or the native kernel build flags.
Set D's `remote_fill_control_host` and `remote_fill_control_advertise_host`
to a reachable private address if Mooncake uses loopback. The advertised
control address must be routable.

The [four-host deployment](examples/ansible/cluster-run.yml) keeps the shared CPU
cache interleaved across the container's allowed memory nodes. It mounts that
container's private tmpfs with `huge=always` and the matching interleave policy.
This works even when Docker restricts `set_mempolicy`. Check the actual page
distribution in the workers' `/proc/<pid>/numa_maps` under load. The kernel may
fall back to another node when a node is short of free pages.

The four-host launcher uses `python -m falcon_sparse.serve vllm serve ...` with
`LMCACHE_CONFIG_FILE` set. It prepares one shared CPU slab per local TP group
during initialization. Each worker registers a view on its own device. The
decoder storage service still owns the slab and its readiness gate. Rebuild the
Falcon-KV wheel for this launcher. Plain `vllm serve` uses the original startup
order.

On the TP4 prefiller, the launcher sets `prefill_query_parallel: true` in the
connector options. The plugin defaults to false outside this example. For
large prefill steps, TP ranks exchange query rows so each rank runs attention
with all heads on its own rows. They send the outputs back before projection.
The four banks, Top-K selection and P/D page format stay unchanged. Short
requests and prefix hits with fewer than 2,048 query rows keep the original
layout. Compare with `-e prefill_query_parallel=false` when rendering a stopped
deployment, or run the operator and communication comparison with
`torchrun --standalone --nproc-per-node=4 tools/benchmark_prefill_exchange.py`.

To overlap a waiting request's prefix read with a full prefill step, render
with `-e prefill_cpu_prefetch=true` after updating both Falcon packages.
This is opt-in. One pending or ready prefix per P instance uses the existing
shared CPU budget. TP rank 0 checks both page groups and prepares them before
admission. HBM allocation and four-bank loads still happen at scheduling
and execution time. Ordinary matches can join the current batch. A lone
request has no preceding step to overlap. The persistent direct-HBM layout
checks the contiguous prefix of complete page pairs even with sampled lookup.

The managed Mooncake master uses a 120-second read lease
(`--default_kv_lease_ttl=120000`). Apply the same value separately if the
master is managed elsewhere. It takes effect at master startup. Longer
leases can delay eviction, so monitor store occupancy and failed writes.
The 30-second metadata lookup deadline is independent of payload transfer.

For an A/B run with the earlier four-repository runtime settings, render
with `-e four_repo_runtime=true`. This restores the original CPU affinity
and ten OpenMP threads, expandable NPU allocations, Ascend aggregation and
operator settings, long-context override, Mooncake logging, sampled
layerwise lookup, free-slot-first replacement and the 32-token decoder
budget. The ordinary v0.34 defaults remain eight threads, fixed segments,
full lookup, ordinary replacement and a 256-token decoder budget.
`decode_token_budget`, `free_slot_first` and `sampled_lookup` can each
override the preset. The total number of decoder slots stays at 48 per host.
Leave `ASCEND_BUFFER_POOL` unset. Mooncake client-server mode rejects the
older `4:8` setting when installing the Ascend transfer engine.

The profiler (`-e enable_profiler=true`) and LMCache internal API
(`-e enable_lmcache_internal_api=true`) remain explicit choices. The API
uses the inventory IP and base port `6999 + 100 × local_slot`. Limit access
to trusted clients. Pass the same extra variables each time you render
or synchronize the templates.

```bash
cd "$F"
uv run --no-project --python "$PYTHON" python tools/check_install.py decode
uv run --no-project --python "$PYTHON" python -m pytest -q tests
```

Use `prefill` instead of `decode` on P. Pass `--config PATH` or export
`LMCACHE_CONFIG_FILE` to test a separate YAML. The check reports the resolved
Python module and native library paths, device and shared memory.
This checks the invoking process. Confirm the same libraries in each serving
worker's `/proc/<pid>/maps` before interpreting a benchmark.
For an isolated CPU run with NumPy, torch, pytest and CMake, select
`tests/test_pool.py tests/test_memory.py tests/test_rows.py tests/test_native.py
tests/test_device_rows.py`. The remaining integration tests import the patched
engine and storage packages.

### 2. Exercise the native attention chain without model weights

Use idle cards. Run this before serving. With a smaller group, pass
`--tp-size 2` or `--tp-size 4` to the installation check and use that many
local ranks in the probe. If Docker already limits the visible cards, check
their local numbering before setting `ASCEND_RT_VISIBLE_DEVICES`.
The static IPv4 rendezvous avoids a
dependency on the container's hostname. Keep a single test process group on
the selected devices.

```bash
cd "$F"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=256
probe() {
    local ranks="$1"
    shift
    uv run --no-project --python "$PYTHON" python -m torch.distributed.run \
        --rdzv-backend=static --rdzv-endpoint=127.0.0.1:29571 \
        --nnodes=1 --node-rank=0 --nproc-per-node="$ranks" \
        tools/verify_npu.py "$@"
}
probe 1 --requests 1 --rows 1 --layout replicated --eager
probe 8 --requests 2 --rows 2 --history 8195 --eager
probe 8 --requests 8 --rows 2 --history 61440 --layout request
probe 8 --requests 8 --rows 2 --history 61440 --layout request --owner-packet full
# Compare legacy and grouped C8 storage under both indexer placements.
probe 2 --requests 3 --rows 2 --history 16385 --compare-bundles
# Only needed for the optional DCP slot policy
probe 8 --requests 8 --rows 2 --history 61440 --free-slot-first
for batch in 1 2 4 8; do
    probe 8 --requests "$batch" --rows 2 --history 16384 --steps 30
done
```

The default multicard test runs the replicated and request-owned layouts on
identical seeded data. Each rank validates selected IDs, the remapped live and
scratch bytes in both planes, outputs against BF16 history with FP32 reference
attention, a changed request order, stationary replay misses and lease
retirement. By default a different Top-K order also fails the comparison.
For a separate membership check, `--allow-reordered-topk` accepts a permutation
only when each row has the same IDs and every layer output matches exactly.
`topk_order_differences` counts the changed positions across verification replays.
Inspect rank zero's
`slowest_rank_us_per_group` for the four-layer chain. It includes C8 selection,
DCP communication, planning, H2D and attention. It excludes projections, MoE,
sampling, host metadata staging and service transport. Timing is a measurement
on the target, with no preset pass threshold. Add DCP2/4 and partial-page
lengths before extrapolating to other topologies. With enough history, an
untimed trial excludes all keys on the last attention rank. The verifier
checks each DCP row's selected count and contiguous `-1` tail. The default
`--owner-packet auto` models production's balanced capacity with a full-size
fallback. The `full` control keeps the same sharding and changes only the
packet capacity. This probe directly builds compact rows, bypassing service
admission.

### 3. Verify P/D publication, reuse and numerical parity

Run the ordinary resident service first on an idle host. Keep the model path,
weights, tokenizer, seed and generation length identical in all runs.

Check the effective indexer layout on P and D. On 910B2, requesting
`indexer_kv_dtype=int8` with only `W8A8_DYNAMIC` projection descriptors can
leave the cache in BF16. For a checkpoint intended for dynamic C8, check its
per-layer `indexer.quant_type` entries and confirm the expected `c8_layers`
in the LMCache startup metadata. Match the Mooncake payload signatures
across roles. Local NPU slot factors can differ between P and D.

Test both a fully resident restore and a compact restore with real weights.
With TP8/DCP8, Top-2048, one draft and 128-token pages, try 16K and 60K
prompts with a 128-token output limit and a 65,536-token context. The
compact replay probe above bypasses the resident BF16 transfer dispatcher.
Falcon-KV's `tests/standalone/test_dcp_bf16_restore.py` checks that dispatcher
on one idle NPU, including both latent and RoPE pages.

```bash
MODEL=/workspace/models/GLM-5.3-w4a8c8
bash examples/serve.sh reference "$MODEL"
# In a second shell on that host
uv run --no-project --python "$PYTHON" python tools/verify_pd.py \
    --decode http://127.0.0.1:7930 --write-reference /tmp/falcon-reference.json
```

Stop the reference service before reusing those cards. Start the shared
Mooncake master separately. Run the following commands on their respective
hosts. The launcher defaults to loopback. Bind only to a trusted private
interface or use port forwarding.

```bash
# P host
bash examples/serve.sh prefill "$MODEL" --host "$P_IP"
# D host
bash examples/serve.sh decode "$MODEL" --host "$D_IP"
```

On a client that has the reference JSON, run the following with the actual
private addresses. For the first strict miss use an empty cache or a new seed
and its corresponding reference.

```bash
uv run --no-project --python "$PYTHON" python tools/verify_pd.py \
    --prefill "http://$P_IP:7910" --decode "http://$D_IP:7920" \
    --reference /tmp/falcon-reference.json --expect-miss
```

The client submits a synthetic 8,193-token request, the identical prompt,
then a changed tail. It checks the strict negative control, the repeat and
partial P hits, D's verified prefix, P's first token and every generated
token against the reference. It prints timings for complete HTTP responses.
These are not streaming TPOT measurements. Remove `--expect-miss` when the
prefix is already present. If `OPENAI_API_KEY` is set, the client sends it
only to the specified endpoints. Repeat with `replicated` and `dcp1` on D.
If results differ, preserve the first divergent token, the role-specific
configs, worker log, and the exact package paths from the install check.

This smoke path uses canonical Mooncake pages. Direct RemoteFill with the
existing placement-aware proxy needs its own run. The decoder includes the
placement worker extension for that purpose. Keep collective RPC restricted
to a trusted environment. For a production decision also force preemption
and cancellation under pressure, verify sealed-end restore, compare source
page fingerprints across hosts, and capture TTFT, steady TPOT, HBM, H2D and
JIT cache creation with the same workload and hardware.


### 4. Compare streaming performance

The default `--max-model-len 20000` can keep a short DCP8 history in HBM.
For the example with one speculative token, 32 scratch pages × 128 tokens
× 8 ranks cover 32,768 global positions. A 16K input with a small output
budget generally takes the dense cold-load path. Use a 61,440-token
prompt with the model limit raised on **both roles** to measure actual
compact retrieval. Check free HBM, shared CPU memory and Mooncake capacity
before scaling concurrency. The sample YAMLs are starting budgets.

```bash
# On P and D respectively, replacing the example host addresses
bash examples/serve.sh prefill "$MODEL" --host "$P_IP" --max-model-len 65536
bash examples/serve.sh decode  "$MODEL" --host "$D_IP" --max-model-len 65536
```

Use the **same client** against the private Falcon-Infer deployment and
the v0.34 deployment. Run the token comparison above first. Enable
`--enable-prompt-tokens-details` on both original services too. Start
each build with an equivalent isolated prefix population. Change the seed
between independent runs. Keep each paired run's seed identical. The
`--setup` value is a label you choose for independently verified equal
conditions. It cannot inspect the remote servers.

```bash
# Client, from the new falcon-sparse directory
compare_pd() {
    local p="$1" d="$2" batch="$3"
    shift 3
    python3 tools/benchmark_pd.py --prefill "$p" --decode "$d" \
        --model falcon-glm --setup glm53-tp8-dcp8-c8-mtp1 \
        --tokens 61440 --generate 256 --concurrency "$batch" \
        --warmup 1 --rounds 5 --seed "$((81000 + 1000*batch))" "$@"
}
# Run against Falcon-Infer first
for b in 1 2 4 8; do
    compare_pd "$OLD_P_URL" "$OLD_D_URL" "$b" --output "original-$b.json"
done
# After switching builds, keep the same hardware and settings
for b in 1 2 4 8; do
    compare_pd "$NEW_P_URL" "$NEW_D_URL" "$b" \
        --baseline "original-$b.json" --output "v034-$b.json"
done
```

Use complete URLs such as `http://192.0.2.10:7910`. For decoder-only
timing, add `--decoder-only` to both commands and use a fresh paired seed.
This waits for all P publications before timing the wave. To measure a
real proxy, pass its URL as `--decode` and omit `--prefill`. Keep each mode
in separate result files. Proxy results alone cannot validate the two
caches. The direct client uses ordinary shared Mooncake pages, without
negotiating RemoteFill.

The client records a new prompt, a repeat, and a 17-token tail change.
Direct pairs must report D coverage through at least the first N−1 tokens,
a fresh P lookup, P reuse on repeat, and a partial hit when a full shared
chunk exists. Compare median and p95 TTFT and TPOT plus median wave
throughput. Default TTFT ends at the first nonempty text event. TPOT
divides time from first to last nonempty text by the number of generated
tokens minus one. Streaming can group tokens or buffer special tokens.
For strict token arrival and ID checks use `--token-ids` on both runs.
That option can also include prompt IDs in the first event.

A mismatched workload, cache coverage, output digest or finish reason
invalidates the comparison. A slower latency metric or lower throughput
returns a failure by default. `--max-regression-pct` sets an explicit
allowance. Inspect the JSON and repeat borderline results with more
rounds and reversed run order. Small samples are a screening test.
Use the same model, tokenizer, quantization, TP/DCP/DP/EP topology,
MTP, cache sizing, HCCL mode, logging and profiling state on both builds.
Collect the cold-start and steady-state evidence listed in [AUDIT.md](AUDIT.md).

## Temporal decoder layer pool

Set `VLLM_ASCEND_DSA_SHARED_LAYER_POOL=1` to make decoder DSA layers reuse one
physical bundle per logical block. Use this only with compact resident decode,
`VLLM_ASCEND_DSA_SHRINK_LATENT=2`, and
`LMCACHE_DECODE_WINDOW_SAVE_WINDOW_SIZE=0`. Keep prefill and layerwise P-node
processes on the existing layout, keep `VLLM_ASCEND_DSA_SHARED_POOL=1`, and
keep `indexer_bundle_factor=1`. The default remains the per-layer allocation.
