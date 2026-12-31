"""SM120 fused inverse-RoPE + MXFP8 wo_a and Dense MXFP8 dispatch tests."""

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis
from sglang.kernels.ops.attention.dsv4.wo_a_mxfp8_sm120 import (
    apply_wo_a_mxfp8_sm120,
    fused_invrope_mxfp8_wo_a_quant_sm120,
    prepare_wo_a_mxfp8_weight_scales_sm120,
)
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    get_device_sm() not in (120, 121),
    reason="SM12x DeepSeek-V4.1 MXFP8 wo_a kernel tests",
)


@pytest.mark.parametrize("num_tokens", [1, 17, 128, 1568, 1613, 2049])
@pytest.mark.parametrize("apply_inv_rope", [False, True])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_fused_invrope_mxfp8_wo_a_quant_bitwise(num_tokens, apply_inv_rope, pos_dtype):
    from flashinfer.fp8_quantization import mxfp8_quantize

    torch.manual_seed(42 + num_tokens + int(apply_inv_rope))
    dev = "cuda"
    G, H_per_G, Dh = 8, 8, 512
    D = H_per_G * Dh
    H = G * H_per_G

    o = torch.randn(num_tokens, H, Dh, dtype=torch.bfloat16, device=dev)
    freqs_cis = precompute_freqs_cis(
        dim=64, seqlen=4096, original_seq_len=0, base=10000.0, factor=1.0, beta_fast=32, beta_slow=1
    ).to(dev)
    positions = torch.randint(0, 4096, (num_tokens,), dtype=pos_dtype, device=dev)

    ref_o = o.clone()
    if apply_inv_rope:
        fused_rope_inplace(
            ref_o[..., -64:], None, freqs_cis, positions=positions, inverse=True
        )
    ref_o = ref_o.view(num_tokens, G, D)

    t_pad = ((num_tokens + 127) // 128) * 128
    ref_q_list, ref_sf_list = [], []
    for g in range(G):
        padded = torch.zeros(t_pad, D, dtype=torch.bfloat16, device=dev)
        padded[:num_tokens] = ref_o[:, g, :]
        rq, rsf = mxfp8_quantize(padded, is_sf_swizzled_layout=True, alignment=32)
        ref_q_list.append(rq)
        ref_sf_list.append(rsf.reshape(-1))
    ref_q = torch.stack(ref_q_list, dim=1)  # [t_pad, G, D]
    ref_sf = torch.cat(ref_sf_list, dim=0)

    out_q, out_sf = fused_invrope_mxfp8_wo_a_quant_sm120(
        o.view(num_tokens, G, D),
        freqs_cis=freqs_cis if apply_inv_rope else None,
        positions=positions if apply_inv_rope else None,
    )

    assert out_q.shape == (t_pad, G, D)
    assert out_sf.shape == ref_sf.shape
    assert torch.equal(out_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(out_sf, ref_sf)


@pytest.mark.parametrize("num_tokens", [1, 17, 1568, 1600, 1613, 6400])
@pytest.mark.parametrize("apply_inv_rope", [False, True])
def test_apply_wo_a_mxfp8_sm120_e2e(num_tokens, apply_inv_rope):
    from flashinfer.fp8_quantization import mxfp8_quantize

    torch.manual_seed(99 + num_tokens)
    dev = "cuda"
    G, R, D = 8, 1024, 4096
    H, Dh = 64, 512

    o = torch.randn(num_tokens, H, Dh, dtype=torch.bfloat16, device=dev)
    freqs_cis = precompute_freqs_cis(
        dim=64, seqlen=8192, original_seq_len=0, base=10000.0, factor=1.0, beta_fast=32, beta_slow=1
    ).to(dev)
    positions = torch.randint(0, 8192, (num_tokens,), dtype=torch.int64, device=dev)

    # Create exact [32, 32] block-FP8 ue8m0 weights
    w_bf16 = torch.randn(G * R, D, dtype=torch.bfloat16, device=dev)
    blocks = w_bf16.float().view(G * R // 32, 32, D // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    scale_fp32 = torch.pow(2.0, exp)
    scale_exp = scale_fp32[:, None, :, None]
    w_fp8 = (
        (blocks / scale_exp)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(G * R, D)
        .contiguous()
    )
    w_dequant = (
        (w_fp8.float().view(G * R // 32, 32, D // 32, 32) * scale_exp)
        .reshape(G, R, D)
        .to(torch.bfloat16)
    )
    bmm_scale = prepare_wo_a_mxfp8_weight_scales_sm120(scale_fp32, G, R, D)

    ref_o = o.clone()
    if apply_inv_rope:
        fused_rope_inplace(
            ref_o[..., -64:], None, freqs_cis, positions=positions, inverse=True
        )
    ref_out = torch.einsum("tgd,grd->tgr", ref_o.view(num_tokens, G, D), w_dequant)

    out = apply_wo_a_mxfp8_sm120(
        o,
        w_fp8,
        bmm_scale,
        num_groups=G,
        o_lora_rank=R,
        freqs_cis=freqs_cis if apply_inv_rope else None,
        positions=positions if apply_inv_rope else None,
    )

    assert out.shape == (num_tokens, G, R)
    assert out.dtype == torch.bfloat16
    assert not torch.isnan(out).any()
    cos = F.cosine_similarity(out.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos > 0.999, f"Expected cos > 0.999, got {cos}"


def test_sm120_mxfp8_linear_backend_routing(monkeypatch):
    from sglang.srt.layers.quantization import fp8_utils

    seen = []

    def fake_linear(input, weight, *args, backend=None, pin_tactic=False, **kwargs):
        seen.append((input.shape[0], weight.shape[0], weight.shape[1], backend, pin_tactic))
        return torch.empty(
            (input.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=input.device
        )

    monkeypatch.setattr(fp8_utils, "flashinfer_mxfp8_blockscaled_linear", fake_linear)

    # Large compute-bound prefill shapes (wo_b, wqkv_a, engram_v) route to cuDNN
    # when autotuning is allowed (pin_tactic=False) and M >= 4096.
    w_large = torch.empty((6144, 8192), dtype=torch.float8_e4m3fn, device="cuda")
    x_large = torch.empty((6400, 8192), dtype=torch.bfloat16, device="cuda")
    fp8_utils._sm120_mxfp8_linear(x_large, w_large, None, pin_tactic=False)
    assert seen[-1][3:] == ("cudnn", False)

    # Pinned/deterministic mode stays on CUTLASS even for large M.
    fp8_utils._sm120_mxfp8_linear(x_large, w_large, None, pin_tactic=True)
    assert seen[-1][3:] == ("cutlass", True)

    # Smaller M (e.g. high-hit low-concurrency prefill M=1568) stays on CUTLASS.
    x_small = torch.empty((1568, 8192), dtype=torch.bfloat16, device="cuda")
    fp8_utils._sm120_mxfp8_linear(x_small, w_large, None, pin_tactic=False)
    assert seen[-1][3:] == ("cutlass", False)

    # Narrow-K shapes (e.g. wq_b 32768x1280) stay on CUTLASS even at M=7168.
    w_narrow_k = torch.empty((32768, 1280), dtype=torch.float8_e4m3fn, device="cuda")
    x_narrow_k = torch.empty((7168, 1280), dtype=torch.bfloat16, device="cuda")
    fp8_utils._sm120_mxfp8_linear(x_narrow_k, w_narrow_k, None, pin_tactic=False)
    assert seen[-1][3:] == ("cutlass", False)


def test_wo_a_mxfp8_sm120_enabled():
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.models.deepseek_v4 import (
        wo_a_fp8_gemm_enabled,
        wo_a_mxfp8_sm120_enabled,
    )

    qc_v41 = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[32, 32],
        scale_fmt="ue8m0",
    )
    assert wo_a_mxfp8_sm120_enabled(qc_v41)
    assert wo_a_fp8_gemm_enabled(qc_v41)

    qc_fp32_scale = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[32, 32],
        scale_fmt=None,
    )
    assert not wo_a_mxfp8_sm120_enabled(qc_fp32_scale)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
