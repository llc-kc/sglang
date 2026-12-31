"""Bitwise-exact tests for CP-local V4.1 SWA FP8 pack and direct FlashMLA scatter."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.norm_rope import (
    fused_k_norm_rope_flashmla,
    fused_k_norm_rope_pack_v41_fp8,
    scatter_cp_v41_fp8_to_flashmla,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

if not torch.cuda.is_available():
    pytest.skip("CUDA required for V4.1 SWA FP8 pack/scatter", allow_module_level=True)

PAGE = 256


@pytest.mark.parametrize("layout", [KVLayout.V41, KVLayout.V41_NEW])
@pytest.mark.parametrize("total_tokens", [128, 7171])
@pytest.mark.parametrize("use_gather_index", [False, True])
def test_cp_swa_fp8_pack_scatter_matches_fused_store(
    layout, total_tokens, use_gather_index
):
    torch.manual_seed(0)
    device = "cuda"
    cp_size = 4
    num_pages = (total_tokens // PAGE) + 4
    page_bytes = layout.page_bytes(PAGE)

    kvcache_ref = torch.zeros(
        (num_pages, page_bytes), dtype=torch.uint8, device=device
    )
    kvcache_opt = torch.zeros_like(kvcache_ref)

    # Non-contiguous slice matching DeepSeek-V4.1 qkv_a[..., q_lora_rank:].
    qkv_a = torch.randn((total_tokens, 1792), dtype=torch.bfloat16, device=device)
    kv_global = qkv_a[:, 1280:]
    kv_weight = torch.randn((512,), dtype=torch.bfloat16, device=device)
    freqs_cis = torch.polar(
        torch.ones((16384, 32), dtype=torch.float32, device=device),
        torch.randn((16384, 32), dtype=torch.float32, device=device),
    )
    positions = torch.randint(0, 16384, (total_tokens,), dtype=torch.int64, device=device)
    out_loc = torch.randperm(num_pages * PAGE, device=device, dtype=torch.int32)[
        :total_tokens
    ]
    out_loc[7] = -1

    fused_k_norm_rope_flashmla(
        kv=kv_global,
        kv_weight=kv_weight,
        eps=1e-6,
        freqs_cis=freqs_cis,
        positions=positions,
        out_loc=out_loc,
        kvcache=kvcache_ref,
        page_size=PAGE,
        layout=layout,
    )

    physical_rank_len = (total_tokens + cp_size - 1) // cp_size
    shards = []
    for r in range(cp_size):
        kv_local = kv_global[r::cp_size]
        pos_local = positions[r::cp_size].contiguous()
        shards.append(
            fused_k_norm_rope_pack_v41_fp8(
                kv_local,
                kv_weight,
                1e-6,
                freqs_cis,
                pos_local,
                valid_tokens=kv_local.shape[0],
                padded_tokens=physical_rank_len,
            )
        )
    gathered = torch.cat(shards, dim=0)

    gather_index = None
    if use_gather_index:
        flat = torch.arange(total_tokens, device=device, dtype=torch.int64)
        gather_index = (flat % cp_size) * physical_rank_len + (flat // cp_size)

    scatter_cp_v41_fp8_to_flashmla(
        gathered,
        out_loc,
        kvcache_opt,
        page_size=PAGE,
        layout=layout,
        cp_size=cp_size,
        physical_rank_len=physical_rank_len,
        gather_index=gather_index,
    )
    assert torch.equal(kvcache_ref, kvcache_opt)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
