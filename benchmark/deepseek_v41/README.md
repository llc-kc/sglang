# DeepSeek-V4.1 Flash asymmetric PD on SGLang v1.0.1

This backport follows [RFC 39963](https://github.com/sgl-project/sglang/issues/39963)
and [PR 45265](https://github.com/sgl-project/sglang/pull/45265) at
`9960db5f1c5c15fa8cd13acf9f74ddbb691faa60`.

Enable `--dsv41-encoder-only-prefill` on **both** Mooncake workers.
For N prompt tokens, prefill processes the largest even prefix no longer than
`max(0, N - 128)`. It loads layers 0–19 and the layer 20 input norm, compressor
and Indexer-K. Decode keeps the full model, extends the remaining prompt
and samples the first token. Prompts of at most 129 tokens transfer metadata
only. Use early decode allocation, GPU receive, fixed PD roles, PP=1 and CP=1.
Leave decoder SWA bounded replay enabled on decode. Disable speculative
decoding on prefill. Decode radix cache and KV offload are unsupported.

## Run from the checkout in Linux or WSL

Replace the model directory in the bind mount. Mounting the checkout and
setting PYTHONPATH selects this branch over the image's bundled Python code.

```bash
docker run --rm -it --gpus all --ipc=host \
  -v "$PWD:/workspace/sglang" -w /workspace/sglang \
  -v "/path/to/DeepSeek-V4.1-Flash:/model:ro" \
  -e PYTHONPATH=/workspace/sglang/python \
  hub-cn-northwest-1.kce.ksyun.com/kai-inference/lmsysorg/sglang:v1.0.1 bash
```

Inside the container, check the import path and run the focused tests.

```bash
python -c 'import sglang; print(sglang.__file__)'
python -m pytest -q \
  test/registered/unit/disaggregation/test_dsv41_tail_extend_schedule.py \
  test/registered/unit/models/test_deepseek_v41_encoder_only_weights.py \
  test/registered/unit/server_args/test_dsv41_encoder_only_prefill_args.py \
  test/registered/unit/model_executor/test_encoder_swa_replay.py
CUDA_VISIBLE_DEVICES=0 python benchmark/deepseek_v41/encoder_only_smoke.py /model/config.json
```

The single-GPU test uses random weights with the Flash layer dimensions.
It compares fused KV and Indexer-K cache writes with padded metadata against
the full indexer with live metadata, then checks projection similarity across
prompt splits. It uses local tensors for the pool and skips distributed setup.

## End-to-end validation

The integration fixture launches TP4 prefill on GPUs 0–3, TP4 decode on
GPUs 4–7 and a router. Use a complete checkpoint, eight GPUs with enough
memory (upstream targets B300), and a working Mooncake setup. Set
`SGLANG_TEST_PD_DISAGG_DEVICES` to your RDMA devices if needed.

```bash
export DSV41_FLASH_MODEL_PATH=/model
export SGLANG_TEST_PD_DISAGG_BACKEND=mooncake
python -m pytest -v -s test/registered/disaggregation/test_disaggregation_dsv41_encoder_only_prefill.py
```

The suite covers serial and concurrent window boundaries, retraction and
GSM8K. Use `-k window_boundaries` for a shorter initial check. The boundary
test checks completion lengths and finish reasons. It does not establish
token-level equivalence with a baseline.

## Experimental SM120 Hybrid MegaMoE prefill

Use the FP4 DeepSeek-V4.1 Flash checkpoint with 384 routed experts, TP = attention
DP = EP = 4, no shared expert fusion, and eager execution. Set these
variables on every prefill rank only.

```bash
export SGLANG_FLASHINFER_MEGAMOE_CPU_EXPERTS=32
export SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK=6144
```

Use `--moe-a2a-backend flashinfer_megamoe` and omit the explicit runner.
Keep `--cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled`.
With `--dsv41-encoder-only-prefill`, use the PD setup above. For 6144 tokens per
rank, set `--chunked-prefill-size` to 24576. For 4096 use 16384. Keep the per-rank
maximum at least as large as the largest local chunk. Disable the feature with CPU expert count 0.

The count is global per layer (32, 48, or 64). Each rank owns an equal share.
By default each rank owns a contiguous range, with the highest IDs of that
range in pinned host memory. To change the placement, set
`SGLANG_FLASHINFER_MEGAMOE_PLACEMENT` to the path of the same JSON file on
all ranks. Generate a reproducible example with the following script.

```python
import json
import random

world, count = 4, 32
def layout(seed):
    ids = list(range(384))
    random.Random(seed).shuffle(ids)
    width, cold = 384 // world, count // world
    return [
        dict(gpu=ids[i:i+width-cold], cpu=ids[i+width-cold:i+width])
        for i in range(0, 384, width)
    ]

with open("placement.json", "w") as f:
    json.dump({"default": layout(11), "3": layout(23)}, f)
```

Array position is EP rank. Layer 3 overrides the default. Each logical ID
must occur exactly once. Leave SGLang's expert location at `trivial`.
Weights load into host RAM first, so allow room for the full local checkpoint,
including widened scales, alongside CPU Engram. The normal post-load pass
converts one layer at a time. The resulting packs are inference-only.
Weight updates, state-dict export, CUDA graphs, decode, concurrent forwards
on a rank, EPLB and redundant experts are unsupported.

CUDA VMM maps two alternating physical tails after each layer's resident
prefix. Layer 0's CPU experts are staged and synchronized during weight
loading. An auxiliary stream then prefetches all CPU experts of the next
layer, wrapping from the last layer to layer 0 so the next prefill starts
with its weights ready or already in flight. If the last layer and layer 0
share a slot (odd layer count), the refill is queued after the final kernel's
consumed event rather than overlapping that kernel.
Scales remain on device. A 5120 x 2304 SwiGLU expert transfers 16.875 MiB.
For 20 MoE layers the ideal per-GPU net saving in MiB is
`18 * 16.875 * count / world`, before page rounding and workspace overhead.
Use CPU affinity local to the GPU NUMA node. PCIe links shared by multiple
GPUs can limit throughput. EP4 uses one CAKE launch for 96 local experts.
Use the patched FlashInfer source in both server and benchmark processes to
use its shared VMM pipeline. Verify the actual loaded module before timing.

```bash
export PYTHONPATH="$PWD/python:$PWD/../flashinfer:${PYTHONPATH:-}"
python - <<'PYCODE'
from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake import hybrid_weights
print(hybrid_weights.__file__)
PYCODE
```

### Distributed operator benchmark

```bash
torchrun --standalone --nproc-per-node=4 \
  benchmark/deepseek_v41/hybrid_megamoe.py --baseline
```

This compares the hybrid output with the resident CAKE path on identical
weights, activations and routes. It checks rank boundaries, the final expert
on each rank, the kernel protocol flag, and the streamed tail against host
memory.
The optional synthetic baseline times a BF16
all-gather, MXFP8 input quantization, routed FlashInfer MXFP4 and BF16
reduce-scatter with precomputed routes. It excludes the router, attention,
service scheduling and KV transfer. Use a full PD run to measure application
throughput and downstream accuracy.

### Historical EP4 operator measurements

Synthetic operator time in milliseconds per layer (20 iterations, slowest
rank, one run). The host had pairs of GPUs behind PCIe switches. EP4 used
GPUs 4–7 with local CPU affinity. Other host activity and
PCIe contention can affect results.

| EP | CPU experts per layer | 4096 tokens per rank | 6144 tokens per rank |
| --- | ---: | ---: | ---: |
| 4 | 32 | 8.57 | 11.34 |
| 4 | 48 | 10.27 | 12.95 |
| 4 | 64 | 12.00 | 14.62 |
| 4 | 0 (resident CAKE) | 5.93–5.94 | 8.73–8.76 |

The EP4 output matched resident CAKE on the sampled inputs. This check
does not measure end-to-end model accuracy. At 6144 tokens the EP4 32-expert
case took about 29% longer than resident CAKE. The table measures consecutive
MoE layers, so it excludes overlap with attention in a full prefill.

### Encoder-only HTTP smoke test

The following is a short-context test configuration for this checkout.
Use an idle NUMA-local GPU group, set the matching NICs and keep the
disaggregation ports separate from any production endpoints.

```bash
export PYTHONPATH="$PWD/python:$PWD/../flashinfer:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=4,5,6,7
export SGLANG_FLASHINFER_MEGAMOE_CPU_EXPERTS=32
export SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK=6144
export SGLANG_MAX_NEW_TOKENS_LIMIT=0 NCCL_DEBUG=WARN SGLANG_RUST_BUILD_MODE=never
export SGLANG_SIMULATE_UNIFORM_EXPERTS=0 SGLANG_DP_USE_GATHERV=1
export SGLANG_OPT_UNIFIED_CACHE_FREE_FINISHED_OUT_OF_WINDOW_SLOTS=1
export SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=1 SGLANG_OPT_DSV41_FUSED_MEGA_GATE=1
export SGLANG_OPT_DSV41_BF16_INDEX_LOGITS=1 SGLANG_OPT_DSV41_DEEPINFER_INDEX_LOGITS=1
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS=0
world=4
sglang serve --model-path /data0/models/DeepSeek-V4.1-Flash-1214 \
  --trust-remote-code --engram-config '{"placement":"cpu"}' \
  --host 127.0.0.1 --port 32121 --tp "$world" --attn-dp-size "$world" \
  --ep-size "$world" --enable-dp-lm-head --moe-a2a-backend flashinfer_megamoe \
  --dsa-topk-backend flashinfer --cuda-graph-backend-prefill disabled \
  --cuda-graph-backend-decode disabled --mem-fraction-static 0.78 \
  --max-total-tokens 32768 --context-length 32768 --watchdog-timeout 3600 \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
  --disaggregation-mode prefill --disaggregation-bootstrap-port 28998 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_bond0x,mlx5_bond1x,mlx5_bond2x,mlx5_bond3x \
  --chunked-prefill-size "$((6144*world))" --max-prefill-tokens 6144 \
  --schedule-policy shortest-prefill-first --swa-prefix-tails 2048 \
  --language-model-only --enable-encoder-swa-bounded-replay --dsv41-encoder-only-prefill
```

In another shell run the following once per fresh server or change the seed
to avoid cache hits. The client uses the fake bootstrap host, checks that each response processed the expected
uncached prefix, and measures five batches after one warm-up batch.

```bash
python benchmark/deepseek_v41/hybrid_prefill.py --world 4
```

EP4 with contiguous placement and 32 CPU experts used 39.45 GiB per GPU.
With four requests the two five-batch medians varied from 17,142 to 17,698
tokens/s at 4096 and from 17,736 to 32,020 at 6144. With
`--world 4 --batch-size 24 --repeats 1`, the single measured batches reached
29,877 and 28,585 tokens/s. These measurements include HTTP and scheduling.
The initial 4096-token 24-request warm-up took 22.1 seconds.

### Historical EP4 comparison with 32 CPU experts

| EP | Tokens per rank | Hybrid (ms) | Gather + CUTLASS + reduce-scatter (ms) | Resident CAKE (ms) |
| --- | ---: | ---: | ---: | ---: |
| 4 | 4096 | 8.56 | 12.76 | 5.75 |
| 4 | 6144 | 11.31 | 18.64 | 8.60 |

EP4 is faster than that path but does not reach all-resident performance.
The baseline uses separate random weights with constant scales, so it is
only a timing comparison. The test host reported NCCL cleanup warnings at
process exit. GPU allocations were released.
