"""SM120 single-pass Mega-mHC prefill boundary and DP>1 prefill fusion tests."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.layernorm.mhc_mega_sm120 import mhc_mega_sm120
from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
    mhc_post_combine_norm_decode,
)
from sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill import (
    mhc_post_combine_norm_prefill,
)
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HIDDEN = 5120
HC_MULT = 4
MIX = (2 + HC_MULT) * HC_MULT
SINKHORN_ITERS = 20
RMS_EPS = 1e-6
HC_EPS = 1e-6
NORM_EPS = 1e-6

pytestmark = pytest.mark.skipif(
    get_device_sm() not in (120, 121),
    reason="SM12x Mega-mHC prefill kernel tests",
)


def _reference_mhc_boundary(
    x, residual, pre, post, comb, fn, scale, base, weight, rms_eps, hc_eps, norm_eps
):
    xf = x.float()
    rf = residual.float()
    upd = (
        post.unsqueeze(-1) * xf.unsqueeze(1)
        + (comb.unsqueeze(-1) * rf.unsqueeze(2)).sum(dim=1)
    ).to(torch.bfloat16)

    collapsed = (pre.unsqueeze(-1) * upd.float()).sum(dim=1).to(torch.bfloat16)
    cf = collapsed.float()
    inv_rms = torch.rsqrt(cf.square().mean(dim=-1, keepdim=True) + norm_eps)
    y_bf16 = (cf * inv_rms * weight.float()).to(torch.bfloat16)

    flat = upd.flatten(1).double()
    wd = fn.double()
    z = (flat @ wd.T) * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    npre = (
        torch.sigmoid(z[:, :HC_MULT] * scale[0].double() + base[:HC_MULT].double())
        + hc_eps
    ).float()
    npost = (
        2.0
        * torch.sigmoid(
            z[:, HC_MULT : 2 * HC_MULT] * scale[1].double()
            + base[HC_MULT : 2 * HC_MULT].double()
        )
    ).float()
    cm = (z[:, 2 * HC_MULT :] * scale[2].double() + base[2 * HC_MULT :].double()).reshape(
        -1, HC_MULT, HC_MULT
    )
    cm = (cm - cm.amax(-1, keepdim=True)).exp()
    cm = cm / cm.sum(-1, keepdim=True) + hc_eps
    cm = cm / (cm.sum(-2, keepdim=True) + hc_eps)
    for _ in range(SINKHORN_ITERS - 1):
        cm = cm / (cm.sum(-1, keepdim=True) + hc_eps)
        cm = cm / (cm.sum(-2, keepdim=True) + hc_eps)
    return upd, y_bf16, (npre, npost, cm.float())


@pytest.mark.parametrize("num_tokens", [1, 15, 16, 17, 64, 65, 127, 128, 129, 1024, 2049])
@pytest.mark.parametrize("quant", [False, True])
def test_mhc_mega_sm120_accuracy(num_tokens, quant):
    torch.manual_seed(100 + num_tokens)
    dev = "cuda"
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device=dev)
    res = torch.randn(num_tokens, HC_MULT, HIDDEN, dtype=torch.bfloat16, device=dev)
    pre = torch.rand(num_tokens, HC_MULT, dtype=torch.float32, device=dev)
    post = torch.rand(num_tokens, HC_MULT, dtype=torch.float32, device=dev)
    comb = torch.rand(num_tokens, HC_MULT, HC_MULT, dtype=torch.float32, device=dev)
    fn = torch.randn(MIX, HC_MULT * HIDDEN, dtype=torch.float32, device=dev) * 0.01
    scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32, device=dev)
    base = torch.randn(MIX, dtype=torch.float32, device=dev) * 0.1
    w = torch.randn(HIDDEN, dtype=torch.bfloat16, device=dev)

    ref_upd, ref_y, (ref_pre, ref_post, ref_comb) = _reference_mhc_boundary(
        x, res, pre, post, comb, fn, scale, base, w, RMS_EPS, HC_EPS, NORM_EPS
    )
    upd, y, (npre, npost, ncomb), y_fp8, y_sf = mhc_mega_sm120(
        x, res, pre, post, comb, fn, scale, base, w,
        RMS_EPS, HC_EPS, NORM_EPS, SINKHORN_ITERS, quant=quant,
    )

    assert not torch.isnan(upd).any() and not torch.isnan(y).any()
    assert not torch.isnan(npre).any() and not torch.isnan(npost).any() and not torch.isnan(ncomb).any()
    assert F.cosine_similarity(upd.float().flatten(), ref_upd.float().flatten(), dim=0) > 0.99999
    assert F.cosine_similarity(y.float().flatten(), ref_y.float().flatten(), dim=0) > 0.99999
    torch.testing.assert_close(npre, ref_pre, rtol=1e-4, atol=5e-5)
    torch.testing.assert_close(npost, ref_post, rtol=1e-4, atol=5e-5)
    torch.testing.assert_close(ncomb, ref_comb, rtol=1e-4, atol=5e-5)

    if quant:
        assert y_fp8 is not None and y_sf is not None
        if num_tokens <= 2048:
            _, _, dec_q, dec_sf = mhc_post_combine_norm_decode(
                x, res, post, comb, pre, w, NORM_EPS, quant=True
            )
            assert (y_sf == dec_sf).float().mean().item() > 0.999
            assert (
                (y_fp8.view(torch.uint8) == dec_q.view(torch.uint8)).float().mean().item()
                > 0.995
            )
    else:
        assert y_fp8 is None and y_sf is None


def test_mhc_post_combine_norm_prefill_relaxed_rows():
    """Prefill fused post+combine+norm supports rows > DECODE_POST_COMBINE_MAX_ROWS (e.g. 2049)."""
    torch.manual_seed(7)
    dev = "cuda"
    T = 2049
    x = torch.randn(T, HIDDEN, dtype=torch.bfloat16, device=dev)
    res = torch.randn(T, HC_MULT, HIDDEN, dtype=torch.bfloat16, device=dev)
    pre = torch.rand(T, HC_MULT, dtype=torch.float32, device=dev)
    post = torch.rand(T, HC_MULT, dtype=torch.float32, device=dev)
    comb = torch.rand(T, HC_MULT, HC_MULT, dtype=torch.float32, device=dev)
    w = torch.randn(HIDDEN, dtype=torch.bfloat16, device=dev)

    upd, y = mhc_post_combine_norm_prefill(x, res, post, comb, pre, w, NORM_EPS)
    assert upd.shape == res.shape and y.shape == x.shape
    assert not torch.isnan(upd).any() and not torch.isnan(y).any()


@pytest.mark.parametrize("num_tokens", [1, 17, 256, 2049])
@pytest.mark.parametrize("has_pre", [False, True])
@pytest.mark.parametrize("quant", [False, True])
def test_mhc_mega_closed_seam_sm120(num_tokens: int, has_pre: bool, quant: bool):
    from sglang.kernels.ops.layernorm.mhc_mega_sm120 import mhc_mega_closed_seam_sm120

    torch.manual_seed(123 + num_tokens + int(has_pre))
    dev = "cuda"
    res = torch.randn(num_tokens, HC_MULT, HIDDEN, dtype=torch.bfloat16, device=dev)
    pre = torch.rand(num_tokens, HC_MULT, dtype=torch.float32, device=dev) if has_pre else None
    fn = torch.randn(MIX, HC_MULT * HIDDEN, dtype=torch.float32, device=dev) * 0.02
    scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32, device=dev)
    base = torch.randn(MIX, dtype=torch.float32, device=dev) * 0.1
    weight = (torch.randn(HIDDEN, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0).to(torch.bfloat16)

    eff_pre = pre if pre is not None else torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(num_tokens, 4)
    combined = (eff_pre.unsqueeze(-1) * res.float()).sum(dim=1).to(torch.bfloat16)
    inv_rms = torch.rsqrt(combined.float().pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
    ref_norm = (combined.float() * inv_rms * weight.float()).to(torch.bfloat16)

    flat = res.reshape(num_tokens, -1).float()
    hc_inv = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
    proj = (flat @ fn.t()) * hc_inv
    ref_pre = torch.sigmoid(proj[:, :4] * scale[0] + base[:4]) + HC_EPS
    ref_post = 2.0 * torch.sigmoid(proj[:, 4:8] * scale[1] + base[4:8]) + HC_EPS
    logits = (proj[:, 8:] * scale[2] + base[8:]).view(num_tokens, 4, 4)
    logits = logits - logits.amax(dim=-1, keepdim=True)
    m = torch.exp(logits)
    for _ in range(SINKHORN_ITERS):
        m = m / m.sum(dim=-1, keepdim=True).clamp_min(HC_EPS)
        m = m / m.sum(dim=-2, keepdim=True).clamp_min(HC_EPS)

    norm_out, (np_, npo, ncb), y_fp8, y_sf = mhc_mega_closed_seam_sm120(
        res, pre, fn, scale, base, weight, RMS_EPS, HC_EPS, NORM_EPS, SINKHORN_ITERS,
        quant=quant,
    )
    if quant:
        assert y_fp8 is not None and y_sf is not None
        from flashinfer.fp8_quantization import mxfp8_quantize

        ref_q, ref_sf = mxfp8_quantize(
            norm_out, is_sf_swizzled_layout=True, alignment=32
        )
        assert (y_sf == ref_sf.view(-1)).all()
        assert (y_fp8.view(torch.uint8) == ref_q.view(torch.uint8)).all()
    else:
        assert y_fp8 is None and y_sf is None
    cos = torch.nn.functional.cosine_similarity(
        norm_out.float().flatten(), ref_norm.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999
    torch.testing.assert_close(norm_out.float(), ref_norm.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(np_, ref_pre, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(npo, ref_post, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(ncb, m, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("cp_prefill", [False, True])
def test_post_fusion_dispatch_sm120(cp_prefill: bool):
    """Verify _post_fusion and mega_closed_seam use mhc_mega_sm120 under DP>1 and CP prefill."""
    from sglang.srt.environ import envs
    from sglang.srt.models import deepseek_v4_mhc as model_mhc
    from sglang.srt.runtime_context import override_platform

    dev = "cuda"
    T = 2049
    cfg = model_mhc.HcConfig(
        HC_MULT, SINKHORN_ITERS, HC_EPS, RMS_EPS, HIDDEN, True, cp_prefill
    )
    w = torch.ones(HIDDEN, dtype=torch.bfloat16, device=dev)
    norm = SimpleNamespace(
        weight=w,
        variance_epsilon=NORM_EPS,
        cast_x_before_out_mul=False,
        variance_size_override=None,
    )
    fn = torch.randn(MIX, HC_MULT * HIDDEN, dtype=torch.float32, device=dev) * 0.01
    scale = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32, device=dev)
    base = torch.zeros(MIX, dtype=torch.float32, device=dev)
    hc = model_mhc.HcSubLayer(cfg=cfg, fn=fn, scale=scale, base=base, norm=norm)

    x = torch.randn(T, HIDDEN, dtype=torch.bfloat16, device=dev)
    res = torch.randn(T, HC_MULT, HIDDEN, dtype=torch.bfloat16, device=dev)
    pre = torch.rand(T, HC_MULT, dtype=torch.float32, device=dev)
    post = torch.rand(T, HC_MULT, dtype=torch.float32, device=dev)
    comb = torch.rand(T, HC_MULT, HC_MULT, dtype=torch.float32, device=dev)
    boundary = model_mhc.make_boundary(norm, accepts_mxfp8=True, hc=hc, extend=True)

    fake_parallel = SimpleNamespace(attn_dp_size=2 if not cp_prefill else 1)
    fake_forward = SimpleNamespace(sp_active=False, is_extend_in_batch=True)

    with (
        override_platform(is_sm90=False, is_sm100=False, is_sm120=True, is_blackwell=True),
        patch.object(model_mhc, "get_parallel", return_value=fake_parallel),
        patch.object(model_mhc, "get_forward", return_value=fake_forward),
    ):
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True):
            st = model_mhc._post_fusion(hc, x, res, (pre, post, comb), boundary)
            assert st.stats is not None
            assert isinstance(st.input, model_mhc.HcQuantized)

            assert model_mhc.can_use_mega_closed_seam(hc)
            closed = model_mhc.mega_closed_seam(
                hc, model_mhc.HcState(res, pre), extend=True, accepts_mxfp8=True
            )
            assert closed.stats is not None
            assert isinstance(closed.input, model_mhc.HcQuantized)

        with envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(False):
            st_prefill = model_mhc._post_fusion(hc, x, res, (pre, post, comb), boundary)
            assert st_prefill.stats is None
            assert isinstance(st_prefill.input, model_mhc.HcNormed)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
