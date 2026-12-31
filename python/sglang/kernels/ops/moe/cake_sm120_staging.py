"""Fused Triton activation quantization and routing staging for SM120 CAKE MegaMoE.

Replaces FlashInfer's eager PyTorch ``quantize_activations_k32`` + 4 DtoD copies
with a single Triton launch that writes k32 MXFP8 E4M3 codes, UE8M0 block scales,
widened int64 ``topk_ids``, and float32 ``topk_weights`` directly into the CAKE
workspace's input buffers (100% bitwise identical to ``cake_staging.py``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _cake_sm120_fused_stage_kernel(
    x_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    out_fp8_ptr,
    out_sf_ptr,
    out_ids_ptr,
    out_weights_ptr,
    stride_x_row,
    stride_ids_row,
    stride_wts_row,
    stride_fp8_row,
    stride_sf_row,
    stride_out_ids_row,
    stride_out_wts_row,
    routed_scaling_factor,
    NUM_BLOCKS_K: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    BLOCKS_PER_CTA: tl.constexpr,
):
    row = tl.program_id(0)
    k_tile = tl.program_id(1)

    if k_tile == 0:
        tk = tl.arange(0, TOP_K_PAD)
        tk_mask = tk < TOP_K
        ids = tl.load(topk_ids_ptr + row * stride_ids_row + tk, mask=tk_mask, other=0)
        wts = (
            tl.load(
                topk_weights_ptr + row * stride_wts_row + tk, mask=tk_mask, other=0.0
            ).to(tl.float32)
            * routed_scaling_factor
        )
        tl.store(
            out_ids_ptr + row * stride_out_ids_row + tk,
            ids.to(tl.int64),
            mask=tk_mask,
        )
        tl.store(
            out_weights_ptr + row * stride_out_wts_row + tk,
            wts,
            mask=tk_mask,
        )

    kb_offs = k_tile * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA)
    kb_mask = kb_offs < NUM_BLOCKS_K
    col_offs = kb_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = kb_mask[:, None]

    vals = tl.load(
        x_ptr + row * stride_x_row + col_offs, mask=mask, other=0.0
    ).to(tl.float32)
    amax = tl.max(tl.abs(vals), axis=1)
    bits = (amax / 448.0).to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) + 0x7FFFFF) >> 23)
    exp = tl.maximum(0, tl.minimum(254, exp))
    inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
    q_u8 = (vals * inv[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    tl.store(out_fp8_ptr + row * stride_fp8_row + col_offs, q_u8, mask=mask)
    tl.store(out_sf_ptr + row * stride_sf_row + kb_offs, exp.to(tl.uint8), mask=kb_mask)


def cake_sm120_fused_stage(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    x_fp8_out: torch.Tensor,
    x_sf_out: torch.Tensor,
    topk_idx_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> int:
    """Quantize BF16/FP16/FP32 activations to k32 MXFP8 and stage routing tensors.

    Coverage: CUDA SM12x, contiguous-last-dim 2-D ``hidden_states`` with
    ``H % 32 == 0`` and ``1 <= top_k <= 16``. Matches FlashInfer's
    ``cake_staging.quantize_activations_k32`` bit-for-bit.
    """
    rows = int(hidden_states.shape[0])
    if rows == 0:
        return 0
    if hidden_states.dim() != 2 or hidden_states.shape[1] % 32 != 0:
        raise ValueError(
            "cake_sm120_fused_stage requires 2-D hidden_states with H % 32 == 0, "
            f"got {tuple(hidden_states.shape)}"
        )
    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    if topk_ids.stride(-1) != 1:
        topk_ids = topk_ids.contiguous()
    if topk_weights.stride(-1) != 1:
        topk_weights = topk_weights.contiguous()

    hidden = int(hidden_states.shape[1])
    top_k = int(topk_ids.shape[1])
    if not (1 <= top_k <= 16):
        raise ValueError(f"cake_sm120_fused_stage requires 1 <= top_k <= 16, got {top_k}")
    top_k_pad = triton.next_power_of_2(top_k)
    num_blocks_k = hidden // 32
    blocks_per_cta = 32
    grid = (rows, triton.cdiv(num_blocks_k, blocks_per_cta))

    _cake_sm120_fused_stage_kernel[grid](
        hidden_states,
        topk_ids,
        topk_weights,
        x_fp8_out,
        x_sf_out,
        topk_idx_out,
        topk_weights_out,
        hidden_states.stride(0),
        topk_ids.stride(0),
        topk_weights.stride(0),
        x_fp8_out.stride(0),
        x_sf_out.stride(0),
        topk_idx_out.stride(0),
        topk_weights_out.stride(0),
        float(routed_scaling_factor),
        NUM_BLOCKS_K=num_blocks_k,
        TOP_K=top_k,
        TOP_K_PAD=top_k_pad,
        BLOCKS_PER_CTA=blocks_per_cta,
        num_warps=4,
    )
    return rows
