"""Native SM120 paged MegaAttention and its grouped MXFP8 output projection."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "dsv41_mega_sm120",
        cuda_files=["deepseek_v4/mega_sm120.cuh"],
        cuda_wrappers=[("run", "sglang::mega120::run")],
        extra_cuda_cflags=["-O3"],
    )


def _source(cache, indices, lengths, rows):
    idx = indices.reshape(rows, -1).int()
    if idx.stride(1) != 1:
        idx = idx.contiguous()
    if lengths is None:
        lengths = torch.full(
            (rows,), idx.shape[1], dtype=torch.int32, device=idx.device
        )
    return cache.view(torch.uint8), idx, lengths.reshape(rows).int().contiguous()


def mega_attention(
    q,
    positions,
    table,
    sink,
    scale,
    swa,
    swa_idx,
    swa_len,
    extra=None,
    extra_idx=None,
    extra_len=None,
    *,
    interleaved=False,
):
    """Read V41/V41_FP4 pages and write group-major E4M3 plus 128x4 UE8M0."""
    rows, heads, _ = q.shape
    groups = heads // 8
    data = torch.empty((groups, rows, 4096), device=q.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(
        groups * ((rows + 127) // 128) * 16384, device=q.device, dtype=torch.uint8
    )
    if rows:
        main = _source(swa, swa_idx, swa_len, rows)
        compressed = (
            main if extra is None else _source(extra, extra_idx, extra_len, rows)
        )
        _module().run(
            q.contiguous(),
            positions.int().contiguous(),
            table,
            sink.float().contiguous(),
            *main,
            *compressed,
            data.view(torch.uint8),
            scales,
            float(scale),
            interleaved,
            extra is not None,
        )
    return data, scales


def prepare_wo_a(weight):
    from flashinfer import mxfp8_quantize

    groups, rank, width = weight.shape
    if width != 4096 or rank % 128 or weight.dtype != torch.bfloat16:
        raise ValueError("SM120 MegaAttention expects BF16 wo_a [groups, 128*n, 4096]")
    data, sf = mxfp8_quantize(
        weight.reshape(groups * rank, width).contiguous(), is_sf_swizzled_layout=True
    )
    return data.view(groups, rank, width).transpose(1, 2), sf.reshape(-1)


def project_wo_a(data, scales, weights, out=None):
    """Consume the fused output without dequantizing or re-quantizing it."""
    from flashinfer import bmm_mxfp8, mm_mxfp8

    weight, weight_sf = weights
    groups, rows, _ = data.shape
    rank = weight.shape[2]
    if not rows:
        return (
            out
            if out is not None
            else data.new_empty((0, groups, rank), dtype=torch.bfloat16)
        )
    # SM120 CUTLASS BMM validates round_up(G*M, 128) scales but the device
    # reads G * round_up(M, 128). Use a separate GEMM for unaligned batches.
    if groups == 1 or rows % 128 == 0:
        result = bmm_mxfp8(
            data, weight, scales, weight_sf, torch.bfloat16, backend="cutlass"
        )
    else:
        result = torch.empty(
            (groups, rows, rank), device=data.device, dtype=torch.bfloat16
        )
        sf = scales.view(groups, -1)
        wsf = weight_sf.view(groups, -1)
        for g in range(groups):
            mm_mxfp8(
                data[g], weight[g], sf[g], wsf[g], out=result[g], backend="cutlass"
            )
    result = result.transpose(0, 1)
    return result.contiguous() if out is None else out.copy_(result)
