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
