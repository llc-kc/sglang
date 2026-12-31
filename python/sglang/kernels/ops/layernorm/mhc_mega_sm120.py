"""SM120 single-pass fused mHC prefill boundary kernel.

Replaces the 4-kernel sequence (mhc_post + hc_combine_norm + hc_mix_stats_partial
+ hc_mix_reduce_sinkhorn) and optional MXFP8 quantization with a single JIT CUDA
kernel using warp-per-row 512B coalesced I/O, L2 cache policies, and TF32x2 MMA.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

_DEFAULT_CTAS_PER_SM = 2


@cache_once
def _module(quant: bool):
    args = make_cpp_args(quant, is_arch_support_pdl())
    return load_jit(
        "mhc_mega_sm120",
        *args,
        cuda_files=["deepseek_v4/mhc_mega_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"MhcMegaSm120<{args}>::run"),
            ("run_closed_seam", f"MhcMegaSm120<{args}>::run_closed_seam"),
        ],
    )


@register_custom_op(
    mutates_args=[
        "updated",
        "normalized",
        "next_pre",
        "next_post",
        "next_comb",
        "y_fp8",
        "y_sf",
    ]
)
def _mhc_mega_sm120(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    weight: torch.Tensor,
    updated: torch.Tensor,
    normalized: torch.Tensor,
    next_pre: torch.Tensor,
    next_post: torch.Tensor,
    next_comb: torch.Tensor,
    y_fp8: Optional[torch.Tensor],
    y_sf: Optional[torch.Tensor],
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
    quant: bool,
    ctas_per_sm: int,
) -> None:
    _module(quant).run(
        x,
        residual,
        pre,
        post,
        comb,
        fn,
        scale,
        base,
        weight,
        updated,
        normalized,
        next_pre,
        next_post,
        next_comb,
        y_fp8,
        y_sf,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        ctas_per_sm,
    )


def mhc_mega_sm120(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
    *,
    quant: bool = False,
    ctas_per_sm: int = _DEFAULT_CTAS_PER_SM,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Run fused SM120 Mega-mHC boundary.

    Returns ``(updated_residual, normalized_bf16, (next_pre, next_post, next_comb),
    y_fp8, y_sf)``. ``y_fp8`` and ``y_sf`` are ``None`` unless ``quant=True``.
    """
    x = x.contiguous()
    residual = residual.contiguous()
    pre = pre.contiguous()
    post = post.contiguous()
    comb = comb.contiguous()
    rows = x.shape[0]
    hc = residual.shape[1]
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    next_pre = torch.empty((rows, hc), device=x.device, dtype=torch.float32)
    next_post = torch.empty_like(next_pre)
    next_comb = torch.empty_like(comb)
    if quant:
        y_fp8 = torch.empty((rows, 5120), device=x.device, dtype=torch.float8_e4m3fn)
        y_sf = torch.empty(
            (rows + 127) // 128 * 128 * 160, device=x.device, dtype=torch.uint8
        )
    else:
        y_fp8 = None
        y_sf = None
    _mhc_mega_sm120(
        x,
        residual,
        pre,
        post,
        comb,
        fn,
        scale,
        base,
        weight,
        updated,
        normalized,
        next_pre,
        next_post,
        next_comb,
        y_fp8,
        y_sf,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        quant,
        ctas_per_sm,
    )
    return updated, normalized, (next_pre, next_post, next_comb), y_fp8, y_sf


@register_custom_op(
    mutates_args=[
        "normalized",
        "next_pre",
        "next_post",
        "next_comb",
        "y_fp8",
        "y_sf",
    ]
)
def _mhc_mega_closed_seam_sm120(
    residual: torch.Tensor,
    pre: Optional[torch.Tensor],
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    weight: torch.Tensor,
    normalized: torch.Tensor,
    next_pre: torch.Tensor,
    next_post: torch.Tensor,
    next_comb: torch.Tensor,
    y_fp8: Optional[torch.Tensor],
    y_sf: Optional[torch.Tensor],
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
    quant: bool,
    ctas_per_sm: int,
) -> None:
    _module(quant).run_closed_seam(
        residual,
        pre,
        fn,
        scale,
        base,
        weight,
        normalized,
        next_pre,
        next_post,
        next_comb,
        y_fp8,
        y_sf,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        ctas_per_sm,
    )


def mhc_mega_closed_seam_sm120(
    residual: torch.Tensor,
    pre: Optional[torch.Tensor],
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
    *,
    quant: bool = False,
    ctas_per_sm: int = _DEFAULT_CTAS_PER_SM,
) -> Tuple[
    torch.Tensor,
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Run fused SM120 no-post Mega-mHC at a closed seam (layer 0 or Engram)."""
    residual = residual.contiguous()
    if pre is not None:
        pre = pre.contiguous()
    rows, hc, hidden = residual.shape
    normalized = torch.empty((rows, hidden), device=residual.device, dtype=residual.dtype)
    next_pre = torch.empty((rows, hc), device=residual.device, dtype=torch.float32)
    next_post = torch.empty_like(next_pre)
    next_comb = torch.empty((rows, hc, hc), device=residual.device, dtype=torch.float32)
    if quant:
        y_fp8 = torch.empty((rows, 5120), device=residual.device, dtype=torch.float8_e4m3fn)
        y_sf = torch.empty(
            (rows + 127) // 128 * 128 * 160, device=residual.device, dtype=torch.uint8
        )
    else:
        y_fp8 = None
        y_sf = None
    _mhc_mega_closed_seam_sm120(
        residual,
        pre,
        fn,
        scale,
        base,
        weight,
        normalized,
        next_pre,
        next_post,
        next_comb,
        y_fp8,
        y_sf,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        quant,
        ctas_per_sm,
    )
    return normalized, (next_pre, next_post, next_comb), y_fp8, y_sf
