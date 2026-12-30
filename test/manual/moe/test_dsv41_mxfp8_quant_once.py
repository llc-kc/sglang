"""SM120 regression test for the shared and routed MXFP8 input contract.

Run with CUDA_VISIBLE_DEVICES=0 python test/manual/moe/test_dsv41_mxfp8_quant_once.py
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "requires SM120",
)
class TestMxfp8QuantOnce(CustomTestCase):
    def test_quant_once(self):
        import flashinfer

        from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as fi
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.quantization.fp8_utils import (
            flashinfer_mxfp8_blockscaled_linear as linear,
        )
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

        torch.manual_seed(42)
        k, n, e = 5120, 2304, 8
        device = "cuda"
        weight, sf = flashinfer.mxfp8_quantize(
            torch.randn(n, k, device=device, dtype=torch.bfloat16)
        )
        gate = SimpleNamespace(weight=weight)
        moe = SimpleNamespace(
            _try_mxfp8_quant_once=True,
            _accepts_mxfp8_quant_once=True,
            shared_experts=SimpleNamespace(gate_up_proj=gate),
            _moe_quant_once_enabled=lambda: False,
        )
        prepare = DeepseekV2MoE._maybe_quant_moe_input_once
        probe = torch.zeros(2, k, device=device, dtype=torch.bfloat16)
        with patch.object(moe, "_try_mxfp8_quant_once", False):
            self.assertIsNone(prepare(moe, probe))
        with patch.object(moe, "_accepts_mxfp8_quant_once", False):
            self.assertIsNone(prepare(moe, probe))
        self.assertIsNone(prepare(moe, probe[:0]))
        self.assertIsNone(prepare(moe, probe.float()))
        self.assertIsNone(prepare(moe, probe[:, ::2]))
        self.assertIsNone(prepare(moe, probe[:, ::2].contiguous()))

        placement = SimpleNamespace(
            moe_tp_size=1, moe_tp_rank=0, moe_ep_size=2, moe_ep_rank=0
        )
        config = MoeRunnerConfig(layer=placement)
        quant = fi.FlashInferCutlassMxfp4MoeQuantInfo(
            w13_weight=torch.randint(
                256, (e, 2 * n, k // 2), device=device, dtype=torch.uint8
            ),
            w2_weight=torch.randint(
                256, (e, k, n // 2), device=device, dtype=torch.uint8
            ),
            w13_weight_scale=torch.full(
                (e, 2 * n, k // 32), 119, device=device, dtype=torch.uint8
            ),
            w2_weight_scale=torch.full(
                (e, k, n // 32), 119, device=device, dtype=torch.uint8
            ),
            mxfp4_weight_global_scale=torch.ones(e, device=device),
        )
        with (
            patch.object(
                fi, "get_parallel", return_value=SimpleNamespace(tp_group=None)
            ),
            patch.object(fi, "is_allocation_symmetric", return_value=False),
            patch.object(fi, "_cutlass_moe_tune_max_num_tokens", return_value=8192),
        ):
            for m in (1, 127, 128, 129, 6144, 12288, 24576):
                with self.subTest(rows=m):
                    x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
                    x[0, :32] = 0
                    pair = prepare(moe, x)
                    self.assertIsInstance(pair, Mxfp8SwizzledInput)
                    # FlashInfer auto (routed) vs SGLang's CuTe-DSL (shared).
                    for actual, ref in zip(pair, flashinfer.mxfp8_quantize(x)):
                        self.assertTrue(
                            torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
                        )
                    q, scale = pair
                    self.assertTrue(
                        torch.equal(
                            linear(x, weight, sf).view(torch.uint8),
                            linear(q, weight, sf, input_scale=scale).view(torch.uint8),
                        )
                    )
                    scores = torch.randn(m, 2 * e, device=device)
                    values, ids = scores.topk(4)
                    topk = StandardTopKOutput(values.softmax(-1), ids.int(), scores)
                    dispatch = StandardDispatchOutput(x, None, topk)
                    run = fi._fused_experts_flashinfer_mxfp4_cutlass
                    baseline = run(dispatch, quant, config).hidden_states
                    with patch.object(
                        flashinfer,
                        "mxfp8_quantize",
                        side_effect=AssertionError("duplicate quantization"),
                    ):
                        result = run(
                            dispatch._replace(hidden_states_pre_quant=pair),
                            quant,
                            config,
                        )
                    self.assertTrue(
                        torch.equal(
                            baseline.view(torch.uint8),
                            result.hidden_states.view(torch.uint8),
                        )
                    )
                    if m == 129:
                        # A group-128 tuple must never be treated as swizzled MXFP8.
                        unrelated = (torch.zeros_like(q), torch.zeros_like(scale))
                        fallback = run(
                            dispatch._replace(hidden_states_pre_quant=unrelated),
                            quant,
                            config,
                        )
                        self.assertTrue(torch.equal(baseline, fallback.hidden_states))


if __name__ == "__main__":
    unittest.main()
