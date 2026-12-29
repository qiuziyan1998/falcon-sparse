#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One TP8 worker group. Run one role per host with the same model and tokenizer.
set -euo pipefail
role=${1:?Usage: serve.sh prefill|decode|replicated|dcp1|reference MODEL [vLLM options...]}
model=${2:?Set the local GLM DSA model path}
shift 2
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONHASHSEED=0
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1800}

# Use a stock, fully resident one-host service as the numerical reference.
# All P/D tests replay the original prompt at D, with no local vLLM prefix sharing.
case "$role" in
  prefill)
    export LMCACHE_CONFIG_FILE="${LMCACHE_CONFIG_FILE:-$here/prefill.yaml}"
    dcp=1
    port=7910
    opts=(
      # Keep prefill eager while allowing Triton warmup before serving.
      --compilation-config '{"mode":"NONE","cudagraph_mode":"NONE"}'
      --kv-transfer-config '{"kv_connector":"FalconPrefillConnector","kv_connector_module_path":"falcon_sparse.integration.vllm.connector","kv_role":"kv_producer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"banks":4}}'
    )
    ;;
  decode|replicated|dcp1)
    export LMCACHE_CONFIG_FILE="${LMCACHE_CONFIG_FILE:-$here/decode.yaml}"
    dcp=8
    port=7920
    placement=request
    if [[ $role != decode ]]; then placement=replicated; fi
    if [[ $role == dcp1 ]]; then dcp=1; fi
    opts=(
      --additional-config '{"scheduler_config":{"recompute_scheduler_enable":true}}'
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16]}'
      --worker-extension-cls falcon_sparse.integration.vllm.placement.Placement
      --kv-transfer-config "{\"kv_connector\":\"FalconDecodeConnector\",\"kv_connector_module_path\":\"falcon_sparse.integration.vllm.connector\",\"kv_role\":\"kv_consumer\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"indexer_layout\":\"$placement\",\"require_prefix\":true}}"
    )
    ;;
  reference)
    dcp=1
    port=7930
    opts=(--enforce-eager)
    ;;
  *) echo "Unknown role: $role" >&2; exit 2 ;;
esac

# Draft and target share one logical placement and physical DCP group.
exec vllm serve "$model" \
  --host 127.0.0.1 --port "$port" --served-model-name falcon-glm \
  --tensor-parallel-size 8 --decode-context-parallel-size "$dcp" \
  --block-size 128 --cp-kv-cache-interleave-size 128 \
  --max-model-len 20000 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 --dtype bfloat16 --quantization ascend \
  --enable-expert-parallel --no-enable-prefix-caching --enable-chunked-prefill \
  --enable-prompt-tokens-details \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --speculative-config "{\"num_speculative_tokens\":1,\"method\":\"mtp\",\"draft_decode_context_parallel_size\":$dcp}" \
  "${opts[@]}" "$@"
