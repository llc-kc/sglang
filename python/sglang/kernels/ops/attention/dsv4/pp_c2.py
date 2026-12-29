"""Relocate V4 pair latents and logical selections across native PP stages.

The paged V4 layout is [all 576-byte vectors][all 8-byte scale footers]
followed by page alignment. A view with a 584-byte token stride is incorrect.
No host readback, pool copy, page identity check or cached physical pointer.
"""

import torch
import triton
import triton.language as tl

ROW_BYTES = 576 + 8


def dummy_c2_inputs(source, selections):
    """Produce empty logical selections and zeroed KV, never stale page data."""
    if selections is None or selections.ndim != 2 or selections.dtype != torch.int32:
        raise ValueError("C2 dummy forward requires row-wise int32 selection metadata")
    return {
        f"c2_indices_{source}": selections.new_full(selections.shape, -1),
        f"c2_rows_{source}": selections.new_zeros(
            (len(selections), ROW_BYTES), dtype=torch.uint8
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
    STORE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(locations + row).to(tl.int64)
    valid = (slot > 0) & (slot < capacity)
    page = slot // PAGE
    offset = slot % PAGE
    col = tl.arange(0, 1024)
    byte = tl.where(col < 576, offset * 576 + col, PAGE * 576 + offset * 8 + col - 576)
    physical = cache + page * stride + byte
    wire = payload + row * 584 + col
    if STORE:
        data = tl.load(wire, mask=col < 584, other=0)
        tl.store(physical, data, mask=(col < 584) & valid)
    else:
        data = tl.load(physical, mask=(col < 584) & valid, other=0)
        tl.store(wire, data, mask=col < 584)


def relocate(cache, locations, page_size, payload=None):
    """Pack or install the just-written C2 rows. Incomplete pairs stay masked."""
    n = locations.numel()
    if not (
        cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_cuda
        and cache.stride(1) == 1
        and cache.shape[1] >= page_size * ROW_BYTES
        and page_size > 0
        and locations.device == cache.device
        and locations.dtype in (torch.int32, torch.int64)
        and locations.ndim == 1
        and locations.is_contiguous()
    ):
        raise ValueError("Expected packed V4 C2 pages and a vector of local C2 slots")
    store = payload is not None
    if not store:
        payload = cache.new_empty((n, ROW_BYTES))
    elif not (
        payload.shape == (n, ROW_BYTES)
        and payload.device == cache.device
        and payload.dtype == torch.uint8
        and payload.is_contiguous()
    ):
        raise ValueError("PP C2 payload and receiving token rows disagree")
    if n:
        _relocate[(n,)](
            cache,
            locations,
            payload,
            cache.shape[0] * page_size,
            cache.stride(0),
            PAGE=page_size,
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
