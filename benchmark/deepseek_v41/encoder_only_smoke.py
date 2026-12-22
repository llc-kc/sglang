"""Check V4.1 PD boundary projections on CUDA using a local HF config only."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.configs.deepseek_v41 import DeepseekV41Config
from sglang.srt.disaggregation.utils import dsv41_encoder_prefix_len
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.models.deepseek_v4 import DeepseekV41EncoderBoundaryLayer


def check_cache_writes(attn, full, rows):
    """Compare actual fused cache stores with padded and live metadata."""
    from types import SimpleNamespace
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import INDEX_K_SLOT_BYTES
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend

    page = 256
    layout = KVLayout.V41
    pos = torch.arange(len(rows), device=rows.device)

    def write(indexer, padding):
        kv = torch.zeros(
            2, layout.page_bytes(page), dtype=torch.uint8, device=rows.device
        )
        keys = torch.zeros(
            2, page * INDEX_K_SLOT_BYTES, dtype=torch.uint8, device=rows.device
        )
        pool = SimpleNamespace(
            get_extra_key_buffer=lambda _: kv,
            get_extra_key_page_size=lambda _: page,
            uniform_fp8=False,
            get_extra_key_layout=lambda _: layout,
            low_ratio_index_k_is_split=lambda _: False,
            get_index_k_with_scale_buffer=lambda _: keys,
        )
        slots = torch.arange(len(rows) + padding, device=rows.device) + page
        core = SimpleNamespace(raw_out_loc=slots, c1_out_loc=slots)
        backend = SimpleNamespace(
            token_to_kv_pool=pool, forward_metadata=SimpleNamespace(core_metadata=core)
        )
        with patch.object(attn, "indexer", indexer):
            DeepseekV4AttnBackend._low_ratio_compress_fused(
                backend, attn, rows, None, pos
            )
        assert kv[1].any() and keys[1].any()
        return kv, keys

    torch.testing.assert_close(write(attn.indexer, 64), write(full, 0), atol=0, rtol=0)
    print("Fused main KV and Indexer-K stores match byte-for-byte")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = DeepseekV41Config(**json.loads(args.config.read_text()))
    boundary = max(config.kv_source_layer_ids)
    config.max_position_embeddings = 4096
    torch.manual_seed(42)
    with torch.device("cuda"), patch(
        "sglang.srt.models.deepseek_v4.is_dsa_enable_prefill_cp", return_value=False
    ):
        layer = DeepseekV41EncoderBoundaryLayer(config, boundary)
        full = DeepseekV41Indexer(config, boundary, config.head_dim, None, "")
    attn = layer.self_attn
    attn.indexer.load_state_dict(full.state_dict(), strict=False)
    assert not hasattr(attn.indexer, "wq_b")
    assert attn.compress_ratio == 1
    layer.bfloat16()
    full.bfloat16()
    check_cache_writes(
        attn,
        full,
        torch.randn(128, config.hidden_size, device="cuda", dtype=torch.bfloat16),
    )
    for n in (127, 128, 129, 130, 131, 384, 385, 4096):
        s = dsv41_encoder_prefix_len(n, 128)
        rows = torch.randn(n, config.hidden_size, device="cuda", dtype=torch.bfloat16)

        def project(x, start, indexer):
            kv, _ = attn.compressor.project(x)
            latent = attn.compressor.finish(kv)
            return latent, indexer.index_keys(
                latent, attn.freqs_cis[start : start + len(x)]
            )

        expected = project(rows, 0, full)
        parts = [project(rows[:s], 0, attn.indexer)] if s else []
        if s:
            # The full and key-only paths must agree for identical GEMM shapes.
            torch.testing.assert_close(
                parts[0], project(rows[:s], 0, full), rtol=0, atol=0
            )
        parts.append(project(rows[s:], s, full))
        # Splitting changes GEMM shapes and therefore BF16 rounding. Index
        # keys additionally pass through FP4 quantization.
        similarities = []
        for ref, pieces in zip(expected, zip(*parts)):
            sim = torch.nn.functional.cosine_similarity(
                torch.cat(pieces).float(), ref.float(), dim=-1
            )
            similarities.append(sim.min().item())
        print(
            f"{torch.cuda.get_device_name()} N={n} prefix={s} min_cosine_kv={similarities[0]:.7f} min_cosine_index={similarities[1]:.7f}"
        )
        assert similarities[0] > 0.999 and similarities[1] > 0.98


if __name__ == "__main__":
    main()
