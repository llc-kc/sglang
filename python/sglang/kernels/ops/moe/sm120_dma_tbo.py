"""Fused Triton kernels for SM120 Hardware-DMA P2P TBO MoE (EP4 / EP2 / EP8).

Provides the full zero-copy data movement + quantization suite:
1. ``sm120_dma_tbo_quant_once``: quantizes BF16/FP16 activations ONCE to k32 MXFP8,
   writing BOTH row-major UE8M0 scales (for dedup dispatch packing) AND 128x4
   swizzled UE8M0 scales (shared with ``shared_experts.gate_up_proj``).
2. ``sm120_dma_tbo_dedup_plan``: GPU-only per-peer deduplicated routing index &
   count builder (zero ``torch.nonzero`` host syncs).
3. ``sm120_dma_tbo_pack_dispatch``: gathers pre-quantized ``(x_fp8, x_sf_row, ids, wts)``
   directly into a peer's flat DMA send slot.
4. ``sm120_dma_tbo_unpack_swizzle``: unpacks remote peers' DMA receive slots plus
   local self tokens directly into contiguous ``(moe_in_fp8, moe_in_sf_swiz, ids, wts)``
   for a single ``cutlass_fused_moe`` invocation per microbatch.
5. ``sm120_dma_tbo_quant_pack_combine``: quantizes remote MoE BF16 outputs directly
   into flat k32 MXFP8 DMA combine slots.
6. ``sm120_dma_tbo_reduce``: fuses remote MXFP8 dequantization (or BF16 load),
   exact BF16 self output, and optional ``shared_experts`` output into the final BF16 tensor.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _quant_once_row_and_swiz_kernel(
    x_ptr,
    out_fp8_ptr,
    out_sf_row_ptr,
    out_sf_swiz_ptr,
    stride_x_row,
    T,
    H: tl.constexpr,
    NUM_BLOCKS_K: tl.constexpr,
    PAD_K: tl.constexpr,
    BLOCKS_PER_CTA: tl.constexpr,
):
    row = tl.program_id(0)
    k_tile = tl.program_id(1)
    if row >= T:
        return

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
    sf_u8 = exp.to(tl.uint8)

    tl.store(out_fp8_ptr + row * H + col_offs, q_u8, mask=mask)
    tl.store(out_sf_row_ptr + row * NUM_BLOCKS_K + kb_offs, sf_u8, mask=kb_mask)

    row_tile = row // 128
    r_in_tile = row % 128
    r0 = r_in_tile // 32
    r1 = r_in_tile % 32
    k_tile_4 = kb_offs // 4
    k_in_4 = kb_offs % 4
    num_k_tiles = PAD_K // 4
    dst_sf_off = (
        (row_tile * num_k_tiles + k_tile_4) * 512 + r1 * 16 + r0 * 4 + k_in_4
    )
    tl.store(out_sf_swiz_ptr + dst_sf_off, sf_u8, mask=kb_mask)


def sm120_dma_tbo_quant_once(
    x: torch.Tensor,
    *,
    out_fp8: torch.Tensor | None = None,
    out_sf_row: torch.Tensor | None = None,
    out_sf_swiz: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``x [T, H]`` once into ``(x_fp8 [T, H], sf_row [T, H//32], sf_swiz [pad_T * pad_K])``."""
    T, H = int(x.shape[0]), int(x.shape[1])
    if x.stride(-1) != 1:
        x = x.contiguous()
    num_blocks_k = H // 32
    pad_t = ((T + 127) // 128) * 128
    pad_k = ((num_blocks_k + 3) // 4) * 4
    if out_fp8 is None:
        out_fp8 = torch.empty((T, H), dtype=torch.uint8, device=x.device)
    if out_sf_row is None:
        out_sf_row = torch.empty((T, num_blocks_k), dtype=torch.uint8, device=x.device)
    if out_sf_swiz is None:
        out_sf_swiz = torch.zeros((pad_t * pad_k,), dtype=torch.uint8, device=x.device)
    if T == 0:
        return out_fp8, out_sf_row, out_sf_swiz

    blocks_per_cta = 32
    grid = (T, triton.cdiv(num_blocks_k, blocks_per_cta))
    _quant_once_row_and_swiz_kernel[grid](
        x,
        out_fp8,
        out_sf_row,
        out_sf_swiz,
        x.stride(0),
        T,
        H=H,
        NUM_BLOCKS_K=num_blocks_k,
        PAD_K=pad_k,
        BLOCKS_PER_CTA=blocks_per_cta,
        num_warps=4,
    )
    return out_fp8, out_sf_row, out_sf_swiz


@triton.jit
def _dedup_plan_ep_kernel(
    topk_ids_ptr,
    send_idx_ptr,
    tok_pos_ptr,
    counts_ptr,
    T,
    E_LOCAL: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs < T

    for r in tl.static_range(WORLD_SIZE):
        hit = tl.zeros((BLOCK_T,), dtype=tl.int32)
        for k in tl.static_range(TOP_K):
            eid = tl.load(topk_ids_ptr + offs * TOP_K + k, mask=t_mask, other=-1)
            valid = (eid >= 0) & t_mask
            hit = tl.where(valid & ((eid // E_LOCAL) == r), 1, hit)
        total_r = tl.sum(hit, axis=0)
        exc = tl.cumsum(hit, axis=0) - hit
        base_r = tl.atomic_add(counts_ptr + r, total_r)
        pos = tl.where(hit > 0, base_r + exc, -1)
        tl.store(tok_pos_ptr + offs * WORLD_SIZE + r, pos, mask=t_mask)
        tl.store(send_idx_ptr + r * T + pos, offs, mask=(hit > 0) & t_mask)


def sm120_dma_tbo_dedup_plan(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    world_size: int,
    counts_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-peer deduplicated send indices ``[W, T]`` and token positions ``[T, W]``."""
    T, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    send_idx = torch.empty((world_size, T), dtype=torch.int32, device=topk_ids.device)
    tok_pos = torch.empty((T, world_size), dtype=torch.int32, device=topk_ids.device)
    if T == 0:
        return send_idx, tok_pos
    if topk_ids.stride(-1) != 1 or topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32).contiguous()
    _dedup_plan_ep_kernel[(triton.cdiv(T, 256),)](
        topk_ids,
        send_idx,
        tok_pos,
        counts_out,
        T,
        E_LOCAL=num_local_experts,
        WORLD_SIZE=world_size,
        TOP_K=top_k,
        BLOCK_T=256,
        num_warps=4,
    )
    return send_idx, tok_pos


@triton.jit
def _pack_prequant_dispatch_kernel(
    x_fp8_ptr,
    x_sf_ptr,
    ids_ptr,
    wts_ptr,
    src_idx_ptr,
    dst_pack_ptr,
    H: tl.constexpr,
    NUM_BLOCKS_K: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BLOCKS_PER_CTA: tl.constexpr,
):
    dst_row = tl.program_id(0)
    k_tile = tl.program_id(1)
    src_row = tl.load(src_idx_ptr + dst_row)
    row_base = dst_row * ROW_BYTES

    if k_tile == 0:
        tk = tl.arange(0, TOP_K_PAD)
        tk_mask = tk < TOP_K
        ids = tl.load(ids_ptr + src_row * TOP_K + tk, mask=tk_mask, other=0)
        wts = tl.load(wts_ptr + src_row * TOP_K + tk, mask=tk_mask, other=0.0)
        ids_dst = (dst_pack_ptr + row_base + H + NUM_BLOCKS_K).to(
            tl.pointer_type(tl.int32)
        )
        wts_dst = (dst_pack_ptr + row_base + H + NUM_BLOCKS_K + TOP_K * 4).to(
            tl.pointer_type(tl.float32)
        )
        tl.store(ids_dst + tk, ids.to(tl.int32), mask=tk_mask)
        tl.store(wts_dst + tk, wts.to(tl.float32), mask=tk_mask)

    kb_offs = k_tile * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA)
    kb_mask = kb_offs < NUM_BLOCKS_K
    col_offs = kb_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = kb_mask[:, None]

    q_u8 = tl.load(x_fp8_ptr + src_row * H + col_offs, mask=mask, other=0)
    sf_u8 = tl.load(x_sf_ptr + src_row * NUM_BLOCKS_K + kb_offs, mask=kb_mask, other=0)
    tl.store(dst_pack_ptr + row_base + col_offs, q_u8, mask=mask)
    tl.store(dst_pack_ptr + row_base + H + kb_offs, sf_u8, mask=kb_mask)


def sm120_dma_tbo_pack_dispatch(
    x_fp8: torch.Tensor,
    x_sf_row: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    src_idx: torch.Tensor,
    dst_pack: torch.Tensor,
    count: int,
    row_bytes: int,
) -> None:
    if count <= 0:
        return
    H = int(x_fp8.shape[1])
    num_blocks_k = H // 32
    top_k = int(topk_ids.shape[1])
    top_k_pad = triton.next_power_of_2(top_k)
    blocks_per_cta = 32
    _pack_prequant_dispatch_kernel[(count, triton.cdiv(num_blocks_k, blocks_per_cta))](
        x_fp8,
        x_sf_row,
        topk_ids,
        topk_weights,
        src_idx,
        dst_pack,
        H=H,
        NUM_BLOCKS_K=num_blocks_k,
        TOP_K=top_k,
        TOP_K_PAD=top_k_pad,
        ROW_BYTES=row_bytes,
        BLOCKS_PER_CTA=blocks_per_cta,
        num_warps=4,
    )


@triton.jit
def _unpack_remote_plus_self_prequant_kernel(
    recv_buf_ptr,
    x_fp8_self_ptr,
    x_sf_self_ptr,
    ids_self_ptr,
    wts_self_ptr,
    self_idx_ptr,
    out_fp8_ptr,
    out_sf_ptr,
    out_ids_ptr,
    out_wts_ptr,
    seg_ends_ptr,
    slot_offs_ptr,
    n_rem,
    n_total,
    NUM_REM: tl.constexpr,
    H: tl.constexpr,
    NUM_BLOCKS_K: tl.constexpr,
    PAD_K: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BLOCKS_PER_CTA: tl.constexpr,
):
    row = tl.program_id(0)
    k_tile = tl.program_id(1)
    if row >= n_total:
        return

    kb_offs = k_tile * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA)
    kb_mask = kb_offs < NUM_BLOCKS_K
    col_offs = kb_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = kb_mask[:, None]

    if row >= n_rem:
        self_i = row - n_rem
        src_row = tl.load(self_idx_ptr + self_i)
        if k_tile == 0:
            tk = tl.arange(0, TOP_K_PAD)
            tk_mask = tk < TOP_K
            tl.store(
                out_ids_ptr + row * TOP_K + tk,
                tl.load(ids_self_ptr + src_row * TOP_K + tk, mask=tk_mask, other=0),
                mask=tk_mask,
            )
            tl.store(
                out_wts_ptr + row * TOP_K + tk,
                tl.load(wts_self_ptr + src_row * TOP_K + tk, mask=tk_mask, other=0.0),
                mask=tk_mask,
            )
        q_u8 = tl.load(x_fp8_self_ptr + src_row * H + col_offs, mask=mask, other=0)
        sf_u8 = tl.load(
            x_sf_self_ptr + src_row * NUM_BLOCKS_K + kb_offs, mask=kb_mask, other=0
        )
    else:
        seg_prev = 0
        src_base = tl.zeros((), dtype=tl.int64)
        for p in tl.static_range(NUM_REM):
            seg_end = tl.load(seg_ends_ptr + p)
            in_seg = (row >= seg_prev) & (row < seg_end)
            slot_off = tl.load(slot_offs_ptr + p)
            cand = slot_off + (row - seg_prev).to(tl.int64) * ROW_BYTES
            src_base = tl.where(in_seg, cand, src_base)
            seg_prev = seg_end
        if k_tile == 0:
            tk = tl.arange(0, TOP_K_PAD)
            tk_mask = tk < TOP_K
            ids_src = (recv_buf_ptr + src_base + H + NUM_BLOCKS_K).to(
                tl.pointer_type(tl.int32)
            )
            wts_src = (recv_buf_ptr + src_base + H + NUM_BLOCKS_K + TOP_K * 4).to(
                tl.pointer_type(tl.float32)
            )
            tl.store(
                out_ids_ptr + row * TOP_K + tk,
                tl.load(ids_src + tk, mask=tk_mask, other=0),
                mask=tk_mask,
            )
            tl.store(
                out_wts_ptr + row * TOP_K + tk,
                tl.load(wts_src + tk, mask=tk_mask, other=0.0),
                mask=tk_mask,
            )
        q_u8 = tl.load(recv_buf_ptr + src_base + col_offs, mask=mask, other=0)
        sf_u8 = tl.load(recv_buf_ptr + src_base + H + kb_offs, mask=kb_mask, other=0)

    tl.store(out_fp8_ptr + row * H + col_offs, q_u8, mask=mask)
    row_tile = row // 128
    r_in_tile = row % 128
    r0 = r_in_tile // 32
    r1 = r_in_tile % 32
    k_tile_4 = kb_offs // 4
    k_in_4 = kb_offs % 4
    num_k_tiles = PAD_K // 4
    dst_sf_off = (
        (row_tile * num_k_tiles + k_tile_4) * 512 + r1 * 16 + r0 * 4 + k_in_4
    )
    tl.store(out_sf_ptr + dst_sf_off, sf_u8, mask=kb_mask)


def sm120_dma_tbo_unpack_swizzle(
    ipc_recv_buf: torch.Tensor,
    x_fp8_self: torch.Tensor,
    x_sf_self: torch.Tensor,
    ids_self: torch.Tensor,
    wts_self: torch.Tensor,
    self_idx: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf_swiz: torch.Tensor,
    out_ids: torch.Tensor,
    out_wts: torch.Tensor,
    seg_ends: torch.Tensor,
    slot_offs: torch.Tensor,
    n_rem: int,
    n_total: int,
    row_bytes: int,
    pad_k: int,
) -> None:
    if n_total <= 0:
        return
    H = int(out_fp8.shape[1])
    num_blocks_k = H // 32
    top_k = int(out_ids.shape[1])
    top_k_pad = triton.next_power_of_2(top_k)
    num_rem = int(seg_ends.shape[0])
    blocks_per_cta = 32
    _unpack_remote_plus_self_prequant_kernel[
        (n_total, triton.cdiv(num_blocks_k, blocks_per_cta))
    ](
        ipc_recv_buf,
        x_fp8_self,
        x_sf_self,
        ids_self,
        wts_self,
        self_idx,
        out_fp8,
        out_sf_swiz,
        out_ids,
        out_wts,
        seg_ends,
        slot_offs,
        n_rem,
        n_total,
        NUM_REM=num_rem,
        H=H,
        NUM_BLOCKS_K=num_blocks_k,
        PAD_K=pad_k,
        TOP_K=top_k,
        TOP_K_PAD=top_k_pad,
        ROW_BYTES=row_bytes,
        BLOCKS_PER_CTA=blocks_per_cta,
        num_warps=4,
    )


@triton.jit
def _quant_pack_combine_mxfp8_kernel(
    x_ptr,
    dst_pack_ptr,
    H: tl.constexpr,
    NUM_BLOCKS_K: tl.constexpr,
    COMB_ROW_BYTES: tl.constexpr,
    BLOCKS_PER_CTA: tl.constexpr,
):
    row = tl.program_id(0)
    k_tile = tl.program_id(1)
    kb_offs = k_tile * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA)
    kb_mask = kb_offs < NUM_BLOCKS_K
    col_offs = kb_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = kb_mask[:, None]

    vals = tl.load(x_ptr + row * H + col_offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(vals), axis=1)
    bits = (amax / 448.0).to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) + 0x7FFFFF) >> 23)
    exp = tl.maximum(0, tl.minimum(254, exp))
    inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
    q_u8 = (vals * inv[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    row_base = row * COMB_ROW_BYTES
    tl.store(dst_pack_ptr + row_base + col_offs, q_u8, mask=mask)
    tl.store(dst_pack_ptr + row_base + H + kb_offs, exp.to(tl.uint8), mask=kb_mask)


def sm120_dma_tbo_quant_pack_combine(
    out_bf16: torch.Tensor,
    dst_pack: torch.Tensor,
    comb_row_bytes: int,
) -> None:
    rows = int(out_bf16.shape[0])
    if rows <= 0:
        return
    H = int(out_bf16.shape[1])
    num_blocks_k = H // 32
    blocks_per_cta = 32
    _quant_pack_combine_mxfp8_kernel[(rows, triton.cdiv(num_blocks_k, blocks_per_cta))](
        out_bf16,
        dst_pack,
        H=H,
        NUM_BLOCKS_K=num_blocks_k,
        COMB_ROW_BYTES=comb_row_bytes,
        BLOCKS_PER_CTA=blocks_per_cta,
        num_warps=4,
    )


@triton.jit
def _dequant_reduce_mxfp8_kernel(
    comb_recv_ptr,
    self_out_ptr,
    tok_pos_ptr,
    shared_ptr,
    out_ptr,
    slot_offs_ptr,
    SELF_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    H: tl.constexpr,
    NUM_BLOCKS_K: tl.constexpr,
    COMB_ROW_BYTES: tl.constexpr,
    BLOCKS_PER_CTA: tl.constexpr,
    ADD_SHARED: tl.constexpr,
):
    row = tl.program_id(0)
    k_tile = tl.program_id(1)
    kb_offs = k_tile * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA)
    kb_mask = kb_offs < NUM_BLOCKS_K
    col_offs = kb_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = kb_mask[:, None]

    if ADD_SHARED:
        acc = tl.load(shared_ptr + row * H + col_offs, mask=mask, other=0.0).to(
            tl.float32
        )
    else:
        acc = tl.zeros((BLOCKS_PER_CTA, 32), dtype=tl.float32)

    self_pos = tl.load(tok_pos_ptr + row * WORLD_SIZE + SELF_RANK)
    if self_pos >= 0:
        acc += tl.load(self_out_ptr + self_pos * H + col_offs, mask=mask, other=0.0).to(
            tl.float32
        )

    for r in tl.static_range(WORLD_SIZE):
        if r != SELF_RANK:
            pos = tl.load(tok_pos_ptr + row * WORLD_SIZE + r)
            if pos >= 0:
                slot_off = tl.load(slot_offs_ptr + r)
                base = slot_off + pos.to(tl.int64) * COMB_ROW_BYTES
                q_u8 = tl.load(comb_recv_ptr + base + col_offs, mask=mask, other=0)
                sf_u8 = tl.load(
                    comb_recv_ptr + base + H + kb_offs, mask=kb_mask, other=127
                )
                scale = (sf_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
                acc += (
                    q_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                    * scale[:, None]
                )

    tl.store(out_ptr + row * H + col_offs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _reduce_bf16_kernel(
    comb_recv_ptr,
    self_out_ptr,
    tok_pos_ptr,
    shared_ptr,
    out_ptr,
    slot_offs_ptr,
    SELF_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    H: tl.constexpr,
    COMB_ROW_BYTES: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ADD_SHARED: tl.constexpr,
):
    row = tl.program_id(0)
    col_tile = tl.program_id(1)
    col_offs = col_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = col_offs < H

    if ADD_SHARED:
        acc = tl.load(shared_ptr + row * H + col_offs, mask=mask, other=0.0).to(
            tl.float32
        )
    else:
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    self_pos = tl.load(tok_pos_ptr + row * WORLD_SIZE + SELF_RANK)
    if self_pos >= 0:
        acc += tl.load(self_out_ptr + self_pos * H + col_offs, mask=mask, other=0.0).to(
            tl.float32
        )

    for r in tl.static_range(WORLD_SIZE):
        if r != SELF_RANK:
            pos = tl.load(tok_pos_ptr + row * WORLD_SIZE + r)
            if pos >= 0:
                slot_off = tl.load(slot_offs_ptr + r)
                base_ptr = (
                    comb_recv_ptr + slot_off + pos.to(tl.int64) * COMB_ROW_BYTES
                ).to(tl.pointer_type(tl.bfloat16))
                acc += tl.load(base_ptr + col_offs, mask=mask, other=0.0).to(tl.float32)

    tl.store(out_ptr + row * H + col_offs, acc.to(tl.bfloat16), mask=mask)


def sm120_dma_tbo_reduce(
    comb_recv_buf: torch.Tensor,
    self_out_bf16: torch.Tensor,
    tok_pos: torch.Tensor,
    shared_out: torch.Tensor | None,
    out_bf16: torch.Tensor,
    slot_offs: torch.Tensor,
    self_rank: int,
    world_size: int,
    comb_row_bytes: int,
    combine_mxfp8: bool,
) -> None:
    T_mb = int(out_bf16.shape[0])
    if T_mb <= 0:
        return
    H = int(out_bf16.shape[1])
    add_shared = shared_out is not None
    shared_arg = shared_out if add_shared else out_bf16
    if combine_mxfp8:
        num_blocks_k = H // 32
        blocks_per_cta = 32
        _dequant_reduce_mxfp8_kernel[
            (T_mb, triton.cdiv(num_blocks_k, blocks_per_cta))
        ](
            comb_recv_buf,
            self_out_bf16,
            tok_pos,
            shared_arg,
            out_bf16,
            slot_offs,
            SELF_RANK=self_rank,
            WORLD_SIZE=world_size,
            H=H,
            NUM_BLOCKS_K=num_blocks_k,
            COMB_ROW_BYTES=comb_row_bytes,
            BLOCKS_PER_CTA=blocks_per_cta,
            ADD_SHARED=add_shared,
            num_warps=4,
        )
    else:
        _reduce_bf16_kernel[(T_mb, triton.cdiv(H, 1024))](
            comb_recv_buf,
            self_out_bf16,
            tok_pos,
            shared_arg,
            out_bf16,
            slot_offs,
            SELF_RANK=self_rank,
            WORLD_SIZE=world_size,
            H=H,
            COMB_ROW_BYTES=comb_row_bytes,
            BLOCK_H=1024,
            ADD_SHARED=add_shared,
            num_warps=8,
        )
