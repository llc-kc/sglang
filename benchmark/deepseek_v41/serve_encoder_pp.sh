#!/usr/bin/env bash
# Run from a checkout with a CUDA SGLang environment.
set -euo pipefail

pp=${1:-4}
if (( $# )); then shift; fi
case "$pp" in
    2) partition=10,10 ;;
    4) partition=5,5,5,5 ;;
    *) echo "Usage: $0 [2|4] [extra sglang serve arguments...]" >&2; exit 2 ;;
esac

root=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_DSV4_KV_LAYOUT="${SGLANG_DSV4_KV_LAYOUT:-v41}" SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_PP_COMM_OVERLAP=1 SGLANG_PP_LAYER_PARTITION="$partition"
export SGLANG_RUST_BUILD_MODE=never SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
unset SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT
unset SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS

warmup=(--warmups dsv41_replicas)
for arg in "$@"; do
    if [[ "$arg" == --disaggregation-mode* ]]; then warmup=(); fi
done

exec sglang serve \
    --model-path "${MODEL_PATH:-/data0/models/DeepSeek-V4.1-Flash-1214}" \
    --served-model-name DeepSeek-V4.1-Flash-1017 \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-12121}" \
    --language-model-only "${warmup[@]}" \
    --engram-config '{"placement":"cpu","replication":"per_node"}' \
    --moe-runner-backend auto --moe-a2a-backend none \
    --dsv4-attn-backend flashmla --fp8-gemm-backend flashinfer_cutlass \
    --kv-cache-dtype fp8_e4m3 --context-length 196608 \
    --swa-full-tokens-ratio 0.5 --mem-fraction-static 0.86 \
    --dsv41-encoder-only-prefill \
    --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
    --enable-metrics --enable-cache-report --enable-request-time-stats-logging \
    --disable-flashinfer-autotune --log-level info --disable-overlap-schedule \
    --random-seed 4217 --pp-async-batch-depth 1 \
    --enable-dsv41-pp-front-replication --pp-cuda-ipc-slot-mib 1280 \
    --dp-size 1 --pp-size "$pp" --tp 1 --ep-size 1 --attn-dp-size 1 \
    --max-prefill-tokens 18432 --chunked-prefill-size 18432 \
    --max-total-tokens 294912 --max-running-requests 12 \
    --pp-max-micro-batch-size 2 "$@"
