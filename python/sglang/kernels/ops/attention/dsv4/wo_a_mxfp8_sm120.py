"""SM120 fused inverse-RoPE + MXFP8 batched GEMM for DeepSeek-V4.1 wo_a.

Fuses inverse RoPE (trailing 64 dims of each 512-dim head) with token-major
MXFP8 activation quantization (FP8 E4M3 codes [T_pad, G, D] + per-group
F8_128x4 swizzled UE8M0 scales) and runs FlashInfer's cuDNN ``bmm_mxfp8``
directly on strided token-major input and output views (zero DRAM transpose).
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


@cache_once
def _module(apply_inv_rope: bool):
    args = make_cpp_args(apply_inv_rope, is_arch_support_pdl())
    return load_jit(
        "fused_invrope_mxfp8_wo_a_sm120",
        *args,
        cuda_files=["deepseek_v4/fused_invrope_mxfp8_wo_a_sm120.cuh"],
        cuda_wrappers=[("run", f"FusedInvRopeMxfp8WoASm120<{args}>::run")],
    )


@register_custom_op(mutates_args=["out_q", "out_sf"])
def _fused_invrope_mxfp8_wo_a_quant_sm120(
    o: torch.Tensor,
    freqs_cis: Optional[torch.Tensor],
    positions: Optional[torch.Tensor],
    out_q: torch.Tensor,
    out_sf: torch.Tensor,
    apply_inv_rope: bool,
) -> None:
    _module(apply_inv_rope).run(o, freqs_cis, positions, out_q, out_sf)


def fused_invrope_mxfp8_wo_a_quant_sm120(
    o: torch.Tensor,
    *,
    freqs_cis: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``o [T, G, D]`` BF16 (with optional fused inverse RoPE) into
    token-major FP8 ``[T_pad, G, D]`` and 1D per-group F8_128x4 swizzled scales."""
    o = o.contiguous()
    t, g, d = o.shape
    t_pad = ((t + 127) // 128) * 128
    out_q = torch.empty((t_pad, g, d), dtype=torch.float8_e4m3fn, device=o.device)
    out_sf = torch.empty((g * t_pad * (d // 32),), dtype=torch.uint8, device=o.device)
    apply_inv_rope = freqs_cis is not None and positions is not None
    if apply_inv_rope:
        if torch.is_complex(freqs_cis):
            freqs_cis = torch.view_as_real(freqs_cis).flatten(1)
        freqs_cis = freqs_cis.contiguous()
        positions = positions.contiguous()
    if t > 0:
        _fused_invrope_mxfp8_wo_a_quant_sm120(
            o,
            freqs_cis if apply_inv_rope else None,
            positions if apply_inv_rope else None,
            out_q,
            out_sf,
            apply_inv_rope,
        )
    return out_q, out_sf


def prepare_wo_a_mxfp8_weight_scales_sm120(
    weight_scale_inv: torch.Tensor,
    num_groups: int,
    o_lora_rank: int,
    group_dim: int,
) -> torch.Tensor:
    """Convert ``wo_a.weight_scale_inv`` ([G*R//32, D//32] fp32 block-32 ue8m0
    or [G*R, D//32] uint8 e8m0) into a 1D per-group F8_128x4 swizzled uint8
    scale tensor consumed by FlashInfer ``bmm_mxfp8(backend='cudnn')``."""
    from flashinfer import block_scale_interleave

    from sglang.srt.layers.quantization.fp8_utils import block_fp8_scale_to_mxfp8_e8m0

    n_total = num_groups * o_lora_rank
    if weight_scale_inv.dtype in (torch.uint8, torch.float8_e8m0fnu):
        scale_u8 = (
            weight_scale_inv.detach()
            .view(torch.uint8)
            .reshape(n_total, group_dim // 32)
            .contiguous()
        )
    else:
        scale_u8 = block_fp8_scale_to_mxfp8_e8m0(
            weight_scale_inv, (n_total, group_dim), [32, 32]
        )
    scale_g = scale_u8.view(num_groups, o_lora_rank, group_dim // 32)
    per_group = [
        block_scale_interleave(scale_g[g].contiguous()).reshape(-1)
        for g in range(num_groups)
    ]
    return torch.cat(per_group, dim=0).contiguous()


def apply_wo_a_mxfp8_sm120(
    o: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    num_groups: int,
    o_lora_rank: int,
    freqs_cis: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run fused inverse-RoPE + MXFP8 quant + cuDNN strided ``bmm_mxfp8`` for
    DeepSeek-V4.1 ``wo_a``: ``o [T, G, D] @ weight [G, R, D]^T -> [T, G, R]``."""
    from flashinfer.gemm import bmm_mxfp8

    t = o.shape[0]
    if t == 0:
        return o.new_empty((0, num_groups, o_lora_rank))
    d = weight.shape[-1]
    out_q, out_sf = fused_invrope_mxfp8_wo_a_quant_sm120(
        o.view(t, num_groups, d),
        freqs_cis=freqs_cis,
        positions=positions,
    )
    t_pad = out_q.shape[0]
    out_tm = torch.empty((t_pad, num_groups, o_lora_rank), dtype=o.dtype, device=o.device)
    bmm_mxfp8(
        out_q.transpose(0, 1),
        weight.view(num_groups, o_lora_rank, d).transpose(1, 2),
        out_sf,
        weight_scale,
        o.dtype,
        out=out_tm.transpose(0, 1),
        backend="cudnn",
    )
    return out_tm if t == t_pad else out_tm[:t]
