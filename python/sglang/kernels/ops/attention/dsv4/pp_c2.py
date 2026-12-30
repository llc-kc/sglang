"""Relocate V4/V4.1 pair latents and logical selections across native PP stages.

Block-split layouts store [all data rows][all scale rows] followed by page
alignment, while interleaved layouts store each token's data and scales
back-to-back. No host readback, pool copy, page identity check or cached
physical pointer.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

ROW_BYTES = KVLayout.V4.bytes_per_token


def _parse_layout(kv_layout) -> KVLayout:
    layout = KVLayout.parse(kv_layout)
    if layout not in (
        KVLayout.V4,
        KVLayout.V41,
        KVLayout.V41_FP4,
        KVLayout.V41_NEW,
        KVLayout.V41_FP4_NEW,
    ):
        raise ValueError(f"Unsupported PP C2 KV layout: {layout}")
    return layout


def dummy_c2_inputs(source, selections, kv_layout=KVLayout.V4):
    """Produce empty logical selections and zeroed KV, never stale page data."""
    if selections is None or selections.ndim != 2 or selections.dtype != torch.int32:
        raise ValueError("C2 dummy forward requires row-wise int32 selection metadata")
    layout = _parse_layout(kv_layout)
    return {
        f"c2_indices_{source}": selections.new_full(selections.shape, -1),
        f"c2_rows_{source}": selections.new_zeros(
            (len(selections), layout.bytes_per_token), dtype=torch.uint8
        ),
    }


@triton.jit
def _relocate(
    cache,
    locations,
    payload,
    capacity,
    stride,
    PAGE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    STORE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(locations + row).to(tl.int64)
    valid = (slot > 0) & (slot < capacity)
    page = slot // PAGE
    offset = slot % PAGE
    col = tl.arange(0, BLOCK)
    byte = tl.where(
        col < DATA_BYTES,
        offset * DATA_STRIDE + col,
        SCALE_BASE + offset * SCALE_STRIDE + col - DATA_BYTES,
    )
    physical = cache + page * stride + byte
    wire = payload + row * ROW_BYTES + col
    if STORE:
        data = tl.load(wire, mask=col < ROW_BYTES, other=0)
        tl.store(physical, data, mask=(col < ROW_BYTES) & valid)
    else:
        data = tl.load(physical, mask=(col < ROW_BYTES) & valid, other=0)
        tl.store(wire, data, mask=col < ROW_BYTES)


def relocate(cache, locations, page_size, payload=None, *, kv_layout=KVLayout.V4):
    """Pack or install the just-written C2 rows. Incomplete pairs stay masked."""
    layout = _parse_layout(kv_layout)
    row_bytes = layout.bytes_per_token
    n = locations.numel()
    if not (
        cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_cuda
        and cache.stride(1) == 1
        and cache.shape[1] >= page_size * row_bytes
        and page_size > 0
        and locations.device == cache.device
        and locations.dtype in (torch.int32, torch.int64)
        and locations.ndim == 1
        and locations.is_contiguous()
    ):
        raise ValueError(
            f"Expected packed {layout.value} C2 pages and a vector of local C2 slots"
        )
    store = payload is not None
    if not store:
        payload = cache.new_empty((n, row_bytes))
    elif not (
        payload.shape == (n, row_bytes)
        and payload.device == cache.device
        and payload.dtype == torch.uint8
        and payload.is_contiguous()
    ):
        raise ValueError("PP C2 payload and receiving token rows disagree")
    if n:
        data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
        _relocate[(n,)](
            cache,
            locations,
            payload,
            cache.shape[0] * page_size,
            cache.stride(0),
            PAGE=page_size,
            DATA_BYTES=layout.data_bytes,
            ROW_BYTES=row_bytes,
            DATA_STRIDE=data_stride,
            SCALE_BASE=scale_base,
            SCALE_STRIDE=scale_stride,
            BLOCK=triton.next_power_of_2(row_bytes),
            STORE=store,
        )
    return payload


@triton.jit
def _invert_table(
    table,
    lengths,
    inverse,
    pages,
    pitch,
    capacity,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    logical = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    limit = tl.load(lengths + row) // 2
    live = (logical < pages) & (logical * PAGE < limit)
    physical = tl.load(table + row * pitch + logical, mask=live, other=-1)
    tl.store(
        inverse + row * capacity + physical,
        logical,
        mask=live & (physical >= 0) & (physical < capacity),
    )


@triton.jit
def _translate(
    src,
    table,
    lengths,
    dst,
    cols,
    pitch,
    capacity,
    PAGE: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    TO_LOCAL: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    i = row * TOPK + j
    selection = tl.load(src + i, mask=j < TOPK, other=-1)
    page, offset = selection // PAGE, selection % PAGE
    valid = (selection >= 0) & (page < cols)
    mapped = tl.load(table + row * pitch + page, mask=valid, other=-1)
    result = mapped * PAGE + offset
    limit = tl.load(lengths + row) // 2
    logical = selection if TO_LOCAL else result
    valid = valid & (mapped >= 0) & (mapped < capacity) & (logical < limit)
    tl.store(dst + i, tl.where(valid, result, -1), mask=j < TOPK)


def translate(src, pages, lengths, page_size, physical_pages, *, to_local, out=None):
    """Transform selected slots per query. Inversion is only needed for decode."""
    if not (
        src.is_cuda
        and src.device == lengths.device == pages.device
        and src.dtype == torch.int32
        and src.is_contiguous()
        and src.ndim == 2
        and pages.ndim == 2
        and pages.stride(1) == 1
        and pages.dtype in (torch.int32, torch.int64)
        and lengths.dtype in (torch.int32, torch.int64)
        and lengths.is_contiguous()
        and lengths.numel() == len(src) == len(pages)
        and 0 < src.shape[-1] <= 16384
        and page_size > 0
        and physical_pages > 0
    ):

        def describe(t):
            return (tuple(t.shape), t.stride(), t.dtype, t.device)

        raise ValueError(
            "Expected row-wise C2 selections, page table and lengths "
            f"(shape, stride, dtype, device): indices={describe(src)} "
            f"pages={describe(pages)} lengths={describe(lengths)} "
            f"page_size={page_size} capacity={physical_pages} to_local={to_local}"
        )
    if out is None:
        out = torch.empty_like(src)
    elif not (
        out.device == src.device
        and out.is_contiguous()
        and out.shape == src.shape
        and out.dtype == src.dtype
    ):
        raise ValueError("PP C2 selection shape or dtype disagrees with local metadata")
    if len(src) == 0:
        return out
    table, capacity = pages, physical_pages
    if not to_local:
        # Decode only has physical top-k slots. Build a bounded inverse for
        # the *current* per-query page tables, including shared prefixes.
        table = src.new_full((len(src), physical_pages), -1)
        capacity = pages.shape[1]
        if capacity:
            _invert_table[(len(src), triton.cdiv(capacity, 256))](
                pages,
                lengths,
                table,
                capacity,
                pages.stride(0),
                physical_pages,
                PAGE=page_size,
                BLOCK=256,
            )
    topk = src.shape[-1]
    _translate[(len(src),)](
        src,
        table,
        lengths,
        out,
        table.shape[1],
        table.stride(0),
        capacity,
        PAGE=page_size,
        TOPK=topk,
        BLOCK=triton.next_power_of_2(topk),
        TO_LOCAL=to_local,
    )
    return out
