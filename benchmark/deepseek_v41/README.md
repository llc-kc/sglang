# DeepSeek-V4.1 Flash asymmetric PD on SGLang v1.0.1

This backport follows [RFC 39963](https://github.com/sgl-project/sglang/issues/39963)
and [PR 45265](https://github.com/sgl-project/sglang/pull/45265) at
`9960db5f1c5c15fa8cd13acf9f74ddbb691faa60`.

Enable `--dsv41-encoder-only-prefill` on **both** Mooncake workers.
For N prompt tokens, prefill processes the largest even prefix no longer than
`max(0, N - 128)`. It loads layers 0–19 and the layer 20 input norm, compressor
and Indexer-K. Decode keeps the full model, extends the remaining prompt
and samples the first token. Prompts of at most 129 tokens transfer metadata
only. Use early decode allocation, GPU receive, fixed PD roles, PP=1 on decode and CP=1.
Leave decoder SWA bounded replay enabled on decode. Disable speculative
decoding on prefill. Decode radix cache and KV offload are unsupported.

## Pipeline-parallel Flash encoder on RTX PRO 6000

From the repository root, run one of the following commands. Use an unused
port. Set `HOST` to the serving address for remote clients. The script defaults
to loopback and the `DeepSeek-V4.1-Flash-1214` checkpoint under `/data0/models`.

```bash
CUDA_VISIBLE_DEVICES=4,5 PORT=55197 bash benchmark/deepseek_v41/serve_encoder_pp.sh 2
CUDA_VISIBLE_DEVICES=4,5,6,7 PORT=55197 bash benchmark/deepseek_v41/serve_encoder_pp.sh 4
```

The standalone server processes the prompt through the encoder, including
the boundary cache write. It returns zero completion tokens. Use it to measure
prefill and cache reuse. It cannot generate text or return logprobs.

```bash
python benchmark/deepseek_v41/encoder_pp_smoke.py --url http://127.0.0.1:55197 --pp-size 4
```

For asymmetric PD, use the same checkout for both workers. Run the full PP1
decode worker with the same encoder-only flag and unset
`SGLANG_PP_LAYER_PARTITION` on decode. Below is a local prefill check. Use the
appropriate serving address, bootstrap port and RDMA devices for deployment.

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 PORT=55198 bash benchmark/deepseek_v41/serve_encoder_pp.sh 4 \
  --disaggregation-mode prefill --disaggregation-bootstrap-port 55199 \
  --disaggregation-transfer-backend mooncake

# In a separate shell, simulate a peer without transferring to a decode worker.
python benchmark/deepseek_v41/encoder_pp_smoke.py --url http://127.0.0.1:55198 --pp-size 4 --pd-prefill
```

For PP2, pass `--pp-size 2` to the smoke test. The PD check covers an empty
handoff and an even encoder prefix. It does not check the remote KV contents
or generated text.

| Encoder | Full blocks per stage | C2 sources relayed across edges |
| --- | --- | --- |
| PP2 | 10,10 | 8 |
| PP4 | 5,5,5,5 | 2,8,14 |

Partition counts exclude the partial layer 20, which always lives on the last
rank. Each stage runs TP1 with eager CUDA. A consumer imports compressed rows
and translates Top-K positions into local pages. Only the producer sends the
corresponding Main-KV and Indexer-K buffers to decode. Use FlashMLA with
`SGLANG_DSV4_KV_LAYOUT=v41` (matching B200/B300 `flashmla_mega` decode for
heterogeneous PD) or `v4` for these splits.

The script uses CPU Engram tables and two 1280 MiB CUDA IPC slots per sending
stage. IPC requires peer access on adjacent GPUs and
`SGLANG_PP_COMM_OVERLAP=1`. Set `--pp-cuda-ipc-slot-mib 0` to use the default
PP transport. The legacy `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` is accepted
with `--enable-dsv41-pp-front-replication` when no Engram config is supplied.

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

## RTX PRO 6000 prefill and B200 decode on separate hosts

For the 1214 checkpoint, use GPUs 0–3 on each host. Set `MODEL` to the local
checkpoint and `HOST_IP` to the worker's reachable IP. Set `ROLE=prefill`
on the RTX PRO 6000 and
`ROLE=decode` on the B200. Run from the checkout with the v1.0.1 dependencies.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$PWD/python"
export SGLANG_DSV4_KV_LAYOUT=v41 SGLANG_SM120_FLASHMLA_BACKEND=flashinfer
export SGLANG_ENABLE_JIT_DEEPGEMM_PRECOMPILE=0
export MOONCAKE_PROTOCOL=tcp MC_FORCE_TCP=1
case "$ROLE" in
  prefill) extra=(--ep-size 4 --mem-fraction-static 0.95) ;;
  decode)  extra=(--mem-fraction-static 0.88) ;;
  *) exit 1 ;;
esac
python3 -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --host "$HOST_IP" --port 31432 --tp 4 "${extra[@]}" \
  --disaggregation-mode "$ROLE" --disaggregation-bootstrap-port 31433 \
  --disaggregation-transfer-backend mooncake \
  --dsv41-encoder-only-prefill --cuda-graph-backend-prefill disabled \
  --cuda-graph-backend-decode disabled --context-length 8192 \
  --max-total-tokens 32768 --max-running-requests 16 --chunked-prefill-size 4096 \
  --watchdog-timeout 900 --skip-server-warmup
```

The SM120 FlashInfer MXFP4 MoE kernel requires a multiple of 128 per
partition. EP4 keeps the 2304-wide expert intact. With TP4 alone the
partition would be 576. Use the same V4.1 KV layout on both workers and a
FlashInfer build with DSV4_1 sparse MLA support on SM120.

This example uses Mooncake TCP. On a shared RDMA fabric, unset
`MOONCAKE_PROTOCOL` and `MC_FORCE_TCP` and pass
`--disaggregation-ib-device` with the local comma-separated device list on
each host. Use the prefill IP and port 31433 for bootstrap.
