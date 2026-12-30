#!/usr/bin/env bash
# Rendered by cluster-run.yml. This is the one place to edit inference flags.
set -eo pipefail
{% set p = node_kind == 'P' %}
{% set original = four_repo_runtime | default(false) | bool %}
{% set peers = groups.prefill_nodes if p else groups.decode_nodes %}
root={{ workspace_root | quote }}
model={{ model_path | quote }}
served={{ served_model_name | quote }}
role={{ node_kind }}
local_ip={{ local_ip | quote }}
nic={{ nic_name | default('enp67s0f5') | quote }}
instances={{ local_instances | int }}
tp={{ 4 if p else 2 }}
dcp={{ 1 if p else 2 }}
dp={{ 4 if p else 8 }}
first_rank={{ peers.index(inventory_hostname) * (local_instances | int) }}
primary={{ hostvars[peers[0]].local_ip | quote }}
rpc_port={{ dp_rpc_port | int }}
http_base={{ service_port | int }}
master_ip={{ master_ip | quote }}
proxy_ip={{ proxy_ip | quote }}

# Shared prompt + generation limit for both roles and the proxy.
max_len={{ max_model_len | default(1048576) | int }}
p_seqs=4
p_tokens={{ prefill_token_budget | default(16384) | int }}
# The four banks and MTP lane fit one full 1M GLM-5.3 prompt per P instance.
# Shorter requests can share the pool up to p_seqs.
p_kv_gib={{ prefill_kv_cache_gib | default(8) | int }}
d_seqs=12
d_tokens={{ decode_token_budget | default(32 if original else 256) | int }}
gpu_util=0.93
# One draft gives two query tokens per request. Graph sizes here are token counts.
graphs='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,12,16,24]}'

# The toolkit scripts can read unset variables.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/Ascend/cann/set_env.sh
set -Eeuo pipefail

run="$root/run"
venv="$root/venv"
ascend="$root/vllm-ascend"
use_venv() {
    source "$venv/bin/activate"
    export PYTHON="$venv/bin/python"
}

# Compilers and torch come from the pinned base image. This venv is private to this deployment.
build_stack() {
    local soc=$1 jobs=$2 build_ascend=$3 build_kv=$4 build_sparse=$5
    export SOC_VERSION=${soc,,} MAX_JOBS="$jobs" CMAKE_BUILD_PARALLEL_LEVEL="$jobs"
    export OMP_NUM_THREADS=2 CMAKE_POLICY_VERSION_MINIMUM=3.5 COMPILE_CUSTOM_KERNELS=1
    export GIT_CONFIG_GLOBAL="$run/build.gitconfig" PYTHONHASHSEED=0
    export PIP_DISABLE_PIP_VERSION_CHECK=1 UV_OFFLINE=1
    export UV_CACHE_DIR="$root/.uv-cache"
    if [[ ! -x "$venv/bin/python" ]]; then
        python3 -m venv --system-site-packages "$venv"
    fi
    use_venv
    # Install only the supplemental ARM64 wheels. Keep the image torch and CANN ABI.
    local -a index=()
    local arm_wheels=""
    if [[ ${6:-0} == 1 ]]; then
        arm_wheels=$(mktemp -d)
        tar -xf "$run/wheels.tar" -C "$arm_wheels"
        index=(--no-index --find-links "$arm_wheels")
    elif [[ -d "$root/wheels" ]]; then
        index=(--no-index --find-links "$root/wheels")
    fi
    python -m pip install "${index[@]}" --only-binary=:all: --no-deps \
        uv==0.14.0 redis==8.2.1 caio==1.0.0 awscrt==0.38.3 aiofile==3.14.0 \
        opentelemetry-exporter-prometheus==1.12.0rc1 sortedcontainers==2.4.0
    if [[ -n "$arm_wheels" ]]; then rm -f -- "$arm_wheels"/*.whl; rmdir "$arm_wheels"; fi
    export PIP_NO_INDEX=1
    local -a install=(uv pip install --python "$PYTHON" --no-build-isolation --no-index --no-deps --reinstall)
    VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.34.0 "${install[@]}" -e "$root/vllm"
    if [[ $build_ascend == 1 ]]; then
        # Reuse the exact image's CANN third-party materials. Catlass comes from the pinned Git link.
        local dep
        for dep in abseil-cpp ascend_protobuf json makeself pkg; do
            if [[ ! -d "$ascend/csrc/third_party/$dep" ]]; then
                cp -a "/vllm-workspace/vllm-ascend/csrc/third_party/$dep" "$ascend/csrc/third_party/"
            fi
        done
        SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0rc1.post179+g799cc9d37.falconsparse \
            "${install[@]}" -e "$ascend"
    fi
    if [[ $build_kv == 1 ]]; then
        # This wheel owns the lmcache namespace. Always reinstall after Falcon-KV edits.
        local wheels
        wheels=$(mktemp -d "$run/wheels.XXXXXXXX")
        (cd "$root/falcon-kv" && VLLM_TARGET_DEVICE=ascend USE_HIXL=1 \
            python -B setup.py bdist_wheel --dist-dir "$wheels")
        "${install[@]}" "$wheels"/lmcache-*.whl
        git -C "$root/falcon-kv" rev-parse HEAD > "$run/kv-wheel.rev"
    fi
    [[ $(cat "$run/kv-wheel.rev") == "$(git -C "$root/falcon-kv" rev-parse HEAD)" ]] ||
        { echo 'Falcon-KV wheel is stale. Run sync with build_falcon_kv=true.' >&2; exit 1; }
    if [[ $build_sparse == 1 ]]; then
        bash "$root/falcon-sparse/tools/build_kernels.sh" "$soc"
    fi
    "${install[@]}" -e "$root/falcon-sparse"
}

logs="$ascend/tp2_dp8_ep16_logs"
mkdir -p "$logs" "$run/logs"
# Avoid inherited HTTP proxies and old Falcon-Infer import paths in serving processes.
if [[ ${1:-} != build ]]; then
    unset http_proxy HTTP_PROXY https_proxy HTTPS_PROXY all_proxy ALL_PROXY
fi
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip" HCCL_SOCKET_IFNAME="$nic"
export GLOO_SOCKET_IFNAME="$nic" TP_SOCKET_IFNAME="$nic"
# Ascend A2, CANN 9.3. Keep the communication and allocator modes paired with HIXL.
export TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=256
export HCCL_INTRA_ROCE_ENABLE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:{{ 'True' if original else 'False' }}
export OMP_PROC_BIND=false OMP_NUM_THREADS={{ 10 if original else 8 }}
export VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=90
export VLLM_LOG_STATS_INTERVAL=1 PD_SERVING_PERF=1
export LMCACHE_CONFIG_FILE="$run/lmcache.yaml"
unset MOONCAKE_CONFIG_PATH LMCACHE_MAX_LOCAL_CPU_SIZE LMCACHE_EXTRA_CONFIG

# Never put the unmodified vLLM packages from the image ahead of these checkouts.
runtime_env() {
    use_venv
    export PYTHONPATH="$root/vllm:$ascend:$root/falcon-sparse/src${PYTHONPATH:+:$PYTHONPATH}"
    cd "$run"
}

slot_env() {
    local slot=$1 start=$((tp * $1))
    rank=$((first_rank + slot))
    port=$((http_base + slot))
    instance="falcon-${role,,}-dp$rank"
    # The Mooncake Store registers separate host segments with RoCE.
    # LMCache's shared slab uses THP on the container /dev/shm mount.
    export MC_STORE_USE_HUGEPAGE=1 MC_STORE_HUGEPAGE_SIZE=2MB
    export ASCEND_RT_VISIBLE_DEVICES
    ASCEND_RT_VISIBLE_DEVICES=$(seq -s, "$start" "$((start + tp - 1))")
    # VLLM_PORT reserves a process-local range, separate from the HTTP and DP RPC ports.
    export VLLM_PORT=$((47100 + 100 * slot))
    export LMCACHE_LMCACHE_INSTANCE_ID="$instance"
    # LMCache uses the base for the scheduler and adds 1 + TP rank for workers.
    export LMCACHE_INTERNAL_API_SERVER_PORT_START=$((6999 + 100 * slot))
{% if original %}
    # Mooncake client-server mode rejects the old nonzero ASCEND_BUFFER_POOL.
    export CPU_AFFINITY_CONF=1
    export ASCEND_AGGREGATE_ENABLE=1 ASCEND_TRANSPORT_PRINT=1 ACL_OP_INIT_MODE=1
    export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
    # Keep Mooncake logging separate from vLLM throughput statistics.
    export MC_LOG_LEVEL=INFO MC_LOG_DIR="$run/logs/mooncake"
    export GLOG_alsologtostderr=1 GLOG_minloglevel=1
    mkdir -p "$MC_LOG_DIR"
{% endif %}
    export VLLM_CACHE_ROOT="$run/cache/$instance/vllm" TRITON_CACHE_DIR="$run/cache/$instance/triton"
    export TMPDIR="/tmp/fs-${role}$rank"
    mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"
}

serve_rank() {
    slot_env "$1"
    local -a opts=()
    local connector
    if [[ $role == P ]]; then
        # DCP1. Four reusable banks plus the persistent MTP lane.
        connector='{"kv_connector":"FalconPrefillConnector","kv_role":"kv_producer",
          "kv_connector_module_path":"falcon_sparse.integration.vllm.connector",
          "kv_load_failure_policy":"fail","engine_id":"'"$instance"'",
          "kv_connector_extra_config":{"banks":4,
          "prefill_query_parallel":{{ prefill_query_parallel | default(true) | bool | lower }}}}'
        if (( p_kv_gib > 0 )); then
            opts+=(--kv-cache-memory-bytes "$((p_kv_gib << 30))")
        fi
{% if prefill_flashcomm | default(true) | bool %}
        # Remove uneven DP padding before the prefiller's expert computation.
        opts+=(--additional-config '{"enable_flashcomm1":true}')
{% endif %}
        # --enforce-eager also disables startup JIT warmup in vLLM 0.34.
        opts+=(--compilation-config '{"mode":"NONE","cudagraph_mode":"NONE"}'
               --max-num-seqs "$p_seqs" --max-num-batched-tokens "$p_tokens")
    else
        # The trusted proxy discovers RemoteFill placement through /collective_rpc.
        export VLLM_SERVER_DEV_MODE=1
        # DCP2. One indexer owner per request, strict prefix coverage, full decode graphs.
        connector='{"kv_connector":"FalconDecodeConnector","kv_role":"kv_consumer",
          "kv_connector_module_path":"falcon_sparse.integration.vllm.connector",
          "kv_load_failure_policy":"fail","engine_id":"'"$instance"'",
          "kv_connector_extra_config":{"indexer_layout":"request","require_prefix":true,
          "indexer_bundle_factor":{{ '"auto"' if indexer_bundle_factor | default('auto') == 'auto' else indexer_bundle_factor | int }},
          "free_slot_first":{{ free_slot_first | default(original) | bool | lower }}}}'
        opts=(--max-num-seqs "$d_seqs" --max-num-batched-tokens "$d_tokens"
              --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true}}'
              --compilation-config "$graphs"
              --worker-extension-cls falcon_sparse.integration.vllm.placement.Placement)
    fi
{% if enable_profiler | default(false) | bool %}
    # Only collect traces when /start_profile is requested. Separate every DP rank.
    mkdir -p "$run/profile/$instance"
    opts+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"'"$run/profile/$instance"'",
            "torch_profiler_with_stack":false,"torch_profiler_with_memory":false,"ignore_frontend":true}')
{% endif %}
    # Each HTTP backend runs one externally balanced DP rank. EP spans TP x DP in its own role.
    # One launcher per TP group prepares its CPU slab while vLLM initializes.
    local -a cmd=("$venv/bin/python" -m falcon_sparse.serve vllm serve "$model"
        --host "$local_ip" --port "$port" --served-model-name "$served"
        --disable-access-log-for-endpoints /metrics
        --tensor-parallel-size "$tp" --decode-context-parallel-size "$dcp"
        --data-parallel-size "$dp" --data-parallel-size-local 1 --data-parallel-rank "$rank"
        --data-parallel-address "$primary" --data-parallel-rpc-port "$rpc_port"
        --enable-expert-parallel --block-size 128 --cp-kv-cache-interleave-size 128
        --dtype bfloat16 --quantization ascend --gpu-memory-utilization "$gpu_util"
        --max-model-len "$max_len" --enable-chunked-prefill --no-enable-prefix-caching
        --attention-config '{"indexer_kv_dtype":"int8"}'
        --speculative-config '{"method":"mtp","num_speculative_tokens":1,"draft_decode_context_parallel_size":'"$dcp"'}'
        --seed 1024 --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45
        --enable-prompt-tokens-details --shutdown-timeout 120
        --kv-transfer-config "$connector" "${opts[@]}")
    if [[ $action == plan ]]; then
        printf '%s %s ' "$instance" "$ASCEND_RT_VISIBLE_DEVICES"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return
    fi
    exec >"$logs/${role}_dp${rank}_port${port}.log" 2>&1
    echo "Starting $instance TP=$tp DCP=$dcp DP=$rank/$dp EP=$((tp*dp)) devices=$ASCEND_RT_VISIBLE_DEVICES HTTP=$local_ip:$port max_len=$max_len"
    exec "${cmd[@]}"
}

{% if inventory_hostname in groups.proxy %}
# All ranks are listed explicitly. Rank order must follow the inventory within each role.
p_hosts=({% for h in groups.prefill_nodes %}{{ hostvars[h].local_ip }} {{ hostvars[h].local_ip }} {% endfor %})
p_ports=({% for h in groups.prefill_nodes %}{{ hostvars[h].service_port | int }} {{ hostvars[h].service_port | int + 1 }} {% endfor %})
d_hosts=({% for h in groups.decode_nodes %}{% for i in range(4) %}{{ hostvars[h].local_ip }} {% endfor %}{% endfor %})
d_ports=({% for h in groups.decode_nodes %}{% for i in range(4) %}{{ hostvars[h].service_port | int + i }} {% endfor %}{% endfor %})
proxy() {
    cd "$run/proxy"
    exec python -u load_balance_proxy_server_enhanced.py \
        --host "$proxy_ip" --port 8080 \
        --prefiller-hosts "${p_hosts[@]}" --prefiller-ports "${p_ports[@]}" \
        --decoder-hosts "${d_hosts[@]}" --decoder-ports "${d_ports[@]}" \
        --model-name "$served" --max-model-len "$max_len" \
        --chat-template "$model/chat_template.jinja" \
        --disable-metrics-polling --disable-tokenizer-analysis --log-level INFO \
        --context-length-margin 1 --enable-remote-lmcache-store --enable-prefix-affinity-routing \
        --decoder-route-policy {{ decoder_route_policy | default('global') | quote }} --decoder-route-capacity "$d_seqs" \
        --decoder-route-poll-seconds 5 --decoder-route-max-age 8 \
        --backend-request-timeout 6000 --decoder-read-timeout 6000 --request-count-slack 0
}
{% endif %}

# Record process start ticks to avoid signalling a reused PID.
ticks() {
    awk '{sub(/^.*\) /,""); if ($1!="Z") print $20}' "/proc/$1/stat" 2>/dev/null
}
alive() {
    local saved
    read -r pid saved < "$run/$1.pid" 2>/dev/null || return 1
    [[ $pid =~ ^[1-9][0-9]*$ && -n $saved && $(ticks "$pid") == "$saved" ]]
}
stop_service() {
    local name=$1
    if [[ -s "$run/$name.pid" ]] && alive "$name"; then
        kill -TERM "$pid" 2>/dev/null || true
        for ((n=0;n<180;n++)); do
            if ! alive "$name"; then return; fi
            sleep 1
        done
        echo "$name still draining after 180s. Docker will finish stopping the dedicated container." >&2
    fi
}

action=${1:?Specify an action}
shift
case "$action" in
    build) build_stack "$@"; exit ;;
    stop) stop_service "$1"; exit ;;
    plan) for ((i=0;i<instances;i++)); do (serve_rank "$i"); done; exit ;;
esac
runtime_env
case "$action" in
    check)
        slot_env 0
        check_role=prefill
        if [[ $role == D ]]; then check_role=decode; fi
        python - "$instances" "$model" "$run" <<'PY'
import json, os, sys
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path(os.environ["LMCACHE_CONFIG_FILE"]).read_text())
n = int(sys.argv[1])
slabs = n * int(cfg["max_local_cpu_size"]) * (1 << 30)
extra = cfg["extra_config"]
page = 2 << 20
pages = n * sum((extra[k] + page - 1) // page for k in ("global_segment_size", "local_buffer_size"))
pool = Path("/sys/kernel/mm/hugepages/hugepages-2048kB")
def count(key):
    return int((pool / key).read_text())
def check_limit(prefix, needed):
    # Linux cgroup v2 and v1 respectively.
    for stem, limit, used in ((prefix, ".max", ".current"),
                              (prefix.split(".")[0] + "/" + prefix, ".limit_in_bytes", ".usage_in_bytes")):
        base = Path("/sys/fs/cgroup")
        f = base / (stem + limit)
        if f.is_file() and (value := f.read_text().strip()).isdigit():
            if int(value) - int((base / (stem + used)).read_text()) < needed:
                sys.exit(f"Insufficient cgroup allowance at {f} for {needed / 2**30:g} GiB")
stat = os.statvfs("/dev/shm")
free = stat.f_bavail * stat.f_frsize
available = int(next(x for x in Path("/proc/meminfo").read_text().splitlines()
                     if x.startswith("MemAvailable:")).split()[1])*1024
if not pool.is_dir():
    sys.exit("2 MiB HugeTLB is unavailable in the container")
hp_free = count("free_hugepages") - count("resv_hugepages")
print(f"Per host: LMCache={slabs/2**30:g} GiB shm_free={free/2**30:.1f} GiB "
      f"Mooncake={pages/512:g} GiB hugepages_free={hp_free}/{pages} ordinary_RAM={available/2**30:.1f} GiB")
if hp_free < pages:
    sys.exit("Insufficient free 2 MiB HugeTLB pages for Mooncake. Run --tags hugepages on idle hosts.")
# HugeTLB pages have already been removed from normal available RAM.
if free < slabs or available < slabs + (128 << 30):
    sys.exit("Insufficient /dev/shm or ordinary RAM for the LMCache slabs plus 128 GiB headroom")
check_limit("memory", slabs + (128 << 30))
check_limit("hugetlb.2MB", pages * page)
check_limit("hugetlb.2MB.rsvd", pages * page)
model = Path(sys.argv[2])
hf = json.loads((model/"config.json").read_text())
text = hf.get("text_config",hf)
if text.get("model_type") != "glm_moe_dsa":
    sys.exit("This deployment expects a GLM MoE DSA checkpoint.")
idx = model/"model.safetensors.index.json"
if idx.is_file():
    missing = [s for s in set(json.loads(idx.read_text())["weight_map"].values()) if not (model/s).is_file()]
    if missing:
        sys.exit("Missing checkpoint shard " + missing[0])
PY
        python "$root/falcon-sparse/tools/check_install.py" "$check_role" --tp-size "$tp"
        exit ;;
    capacity)
        # Use the plugin's allocator on CPU. Reconstruct the layer counts from the
        # running pool, including the persistent MTP lane. No model or NPU allocation.
        python - "$role" "$first_rank" "$instances" "$http_base" "$local_ip" "$logs" \
            "$p_seqs" "$d_seqs" "$@" <<'PY'
import json, re, sys, urllib.request
from pathlib import Path
from falcon_sparse.config import Geometry, Options
from falcon_sparse.core.allocator import Pool
from falcon_sparse.core.policy import admit

role, first, count, port, ip, logs, p_seqs, d_seqs, prompt, output, full = sys.argv[1:]
p = role == "P"
prompt, output = int(prompt), int(output)
if prompt <= 0 or output <= 0:
    sys.exit("Expected positive prompt and output lengths")
limit = 1 if int(full) else int(p_seqs if p else d_seqs)
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
pattern = re.compile(r"Falcon KV (\w+): DCP=(\d+) parents=\d+ usable=(\d+) bytes_per_parent=(\d+) "
                     r"main_layers=(\d+) indexers=(\d+) c8=(\d+) banks=(\d+)")
ok = True
for i in range(int(count)):
    rank, endpoint = int(first)+i, int(port)+i
    with http.open(f"http://{ip}:{endpoint}/v1/models", timeout=10) as r:
        maximum = int(json.load(r)["data"][0]["max_model_len"])
    if prompt + output > maximum:
        sys.exit(f"{role} DP{rank} needs {prompt+output} tokens, running context is {maximum}")
    path = Path(logs) / f"{role}_dp{rank}_port{endpoint}.log"
    match = None
    with path.open(errors="replace") as log:
        for line in log:
            if "Falcon KV " in line and (found := pattern.search(line)):
                match = found
    if not match:
        sys.exit(f"Missing Falcon KV sizing in {path}")
    kind, *numbers = match.groups()
    dcp, usable, stride, layers, indexers, c8, banks = map(int, numbers)
    opts = Options("prefill", 1, 1, banks=4) if p else Options("decode", 2, 1, "request", require_prefix=True)
    # Use the running decoder's effective layout, including its MTP layer.
    factor = re.search(r"\bindexer_bundle_factor=(\d+)", match.string)
    if factor:
        from dataclasses import replace
        opts = replace(opts, indexer_bundle_factor=int(factor[1]))
    if (kind, dcp, banks) != (opts.role, opts.dcp, opts.banks) or not 0 < indexers <= layers:
        sys.exit(f"Unexpected pool topology in {path}")
    main = tuple(f"layer.{j}.attn" for j in range(layers))
    keys = tuple(Geometry.sibling(k) for k in main[:indexers-1]+main[-1:])
    g = Geometry(opts, main, keys, frozenset(keys[:c8]), frozenset((main[-1],keys[-1])))
    if stride != g.slots_per_parent * sum(n for _, n in g.backing()):
        sys.exit(f"Unexpected physical layout in {path}")
    pool = Pool(g, usable)
    offer = admit(opts, prompt, 0 if p else prompt)
    end = min(maximum, prompt + (0 if p else output + 2))
    fit = 0
    for j in range(limit):
        with pool.reserve(str(j), offer, pool.demand(offer, end), prompt * 2) as row:
            if row is None:
                break
        fit += 1
    print(f"{role} DP{rank} context={maximum} usable_parents={usable} C8={c8}/{indexers} "
          f"empty_pool_fit={fit}/{limit} prompt={prompt} output={output}", flush=True)
    ok &= fit == limit
if not ok:
    sys.exit("The empty KV pool cannot fit the requested concurrency. Reduce the batch before testing.")
PY
        exit ;;
    test_60k)
        # Arguments: result ID, prompt count, concurrency, input tokens, output tokens, seed.
        mkdir -p "$run/results"
        vllm bench serve --backend vllm --base-url "http://$proxy_ip:8080" --endpoint /v1/completions \
            --model "$model" --served-model-name "$served" --tokenizer "$model" \
            --dataset-name random --random-input-len "$4" --random-output-len "$5" \
            --random-range-ratio 0 --random-prefix-len 0 --num-prompts "$2" --max-concurrency "$3" \
            --ignore-eos --seed "$6" --percentile-metrics ttft,tpot,itl --metric-percentiles 50,95,99 \
            --save-result --result-dir "$run/results" --result-filename "$1.json" 2>&1 | tee "$run/results/$1.log"
        python -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r["completed"]==int(sys.argv[2]) else "Incomplete benchmark")' \
            "$run/results/$1.json" "$2"
        exit ;;
    ready)
        # Local role health and TP0 identity, once, before the proxy registers any endpoint.
        python - "$local_ip" "$http_base" "$first_rank" "$instances" "$role" "$1" "$run" "$logs" <<'PY'
import json, os, sys, time, urllib.request
from pathlib import Path
from urllib.parse import urlsplit
import yaml
ip, base, first, count, role, timeout, run, logs = sys.argv[1:]
deadline = time.monotonic() + int(timeout)
pending = {int(first)+i: int(base)+i for i in range(int(count))}
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
config = yaml.safe_load(Path(run, "lmcache.yaml").read_text())
while pending:
    status = Path(run, "models.pid")
    if status.is_file():
        pid, tick = status.read_text().split()[:2]
        proc = Path("/proc", pid, "stat")
        if not proc.exists() or proc.read_text().rsplit(") ",1)[1].split()[19] != tick:
            sys.exit(f"Model launcher exited. Check {run}/logs/models.log and {logs}")
    for rank, port in list(pending.items()):
        url = f"http://{ip}:{port}"
        try:
            with opener.open(url+"/health", timeout=3) as r:
                if r.status != 200:
                    continue
        except OSError:
            continue
        if role == "D":
            rpc = urllib.request.Request(url+"/collective_rpc",
                b'{"method":"get_mooncake_placement_info"}', {"Content-Type":"application/json"})
            with opener.open(rpc, timeout=60) as r:
                rows = [row for row in json.load(r)["results"] if row]
            if len(rows) != 1:
                sys.exit(f"Expected exactly one TP0 placement at {url}")
            row = rows[0]
            x = row.get("remote_fill") or {}
            addr = x.get("control_endpoint","")
            endpoint = urlsplit(addr if "://" in addr else "//"+addr)
            if (row.get("dp_rank"), row.get("api_dp_rank"), x.get("enabled"), x.get("tp_rank"),
                x.get("dp_rank"), x.get("destination_tp_size"), x.get("destination_dp_size"),
                endpoint.hostname, endpoint.port) != (
                rank, 0, True, 0, rank, 2, 8, ip, config["remote_fill_control_port_start"]+rank):
                sys.exit(f"Invalid placement at {url} for D rank {rank}. Check TP0, DP index and control address")
        print(role, rank, url, "ready", flush=True)
        del pending[rank]
    if pending:
        if time.monotonic() >= deadline:
            sys.exit(f"Startup deadline reached for {pending}. See {logs}")
        time.sleep(3)
PY
        exit ;;
    master|proxy|models)
        exec >>"$run/logs/$action.log" 2>&1
        echo "--- $(date -Is) $action ---"
        exec 9>"$run/$action.lock"
        flock -n 9 || { echo "$action already running"; exit 1; }
        printf '%s %s\n' "$$" "$(ticks "$$")" > "$run/$action.pid.new"
        mv -f "$run/$action.pid.new" "$run/$action.pid" ;;
    *) echo "Unknown action $action" >&2; exit 2 ;;
esac
case "$action" in
    master)
        exec mooncake_master --rpc_address="$master_ip" --rpc_port=58888 --default_kv_lease_ttl=120000 \
            --metrics_host=127.0.0.1 --metrics_port=58889 \
            --http_metadata_server_host=127.0.0.1 --http_metadata_server_port=58890 --logtostderr ;;
    proxy) proxy ;;
esac

# Start all local peers together. A peer cannot finish rendezvous before its siblings exist.
children=()
shutdown() {
    trap - EXIT TERM INT
    kill -TERM "${children[@]}" 2>/dev/null || true
    wait || true
}
trap shutdown EXIT
trap 'exit 143' TERM INT
for ((i=0;i<instances;i++)); do
    serve_rank "$i" &
    children+=("$!")
done
rc=0
wait -n "${children[@]}" || rc=$?
echo "A $role server exited (rc=$rc). Inspect $logs." >&2
exit "$((rc == 0 ? 1 : rc))"
