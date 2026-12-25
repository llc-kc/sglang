"""SM120 CUDA MegaAttention vs independent V4.1 page and dense attention oracles."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.mega_sm120 import (
    mega_attention,
    prepare_wo_a,
    project_wo_a,
)
from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
    dequantize_k_cache_v41,
    dequantize_k_cache_v41_fp4,
    interleave_pages,
    quantize_k_cache_v41,
    quantize_k_cache_v41_fp4,
)


def make_source(rows, page, width, fp4, interleaved):
    k = torch.randn(4, page, 512, device="cuda", dtype=torch.bfloat16)
    if fp4:
        raw = quantize_k_cache_v41_fp4(k)
        dense = dequantize_k_cache_v41_fp4(raw, page)
        data, sf = 256, 32
    else:
        raw = quantize_k_cache_v41(k)
        dense = dequantize_k_cache_v41(raw, page)
        data, sf = 512, 16
    if interleaved:
        raw = interleave_pages(raw, page, data, sf)
    cache = raw[:, : page * (data + sf)].view(4, page, 1, data + sf)
    idx = torch.randint(
        0, page * 4, (rows, width + 7), device="cuda", dtype=torch.int32
    )[:, :width]
    idx[:, 5::11] = -1
    idx[1:2, :16] = -1
    lengths = torch.randint(0, width + 1, (rows,), device="cuda", dtype=torch.int32)
    lengths[0] = 0 if rows > 1 else width
    lengths[1:2] = width
    mask = (idx >= 0) & (torch.arange(width, device="cuda") < lengths[:, None])
    return (
        (cache, idx, lengths),
        dense.flatten(0, 1)[idx.clamp_min(0).long()].float(),
        mask,
    )


def rotate(x, phase):
    z = torch.view_as_complex(x[..., 448:].contiguous().reshape(*x.shape[:-1], 32, 2))
    return torch.cat(
        [x[..., :448], torch.view_as_real(z * phase[:, None]).flatten(-2)], -1
    )


def unpack(data, sf):
    groups, rows, width = data.shape
    scales = sf.view(groups, -1, width // 128, 32, 4, 4).permute(0, 1, 4, 3, 2, 5)
    scales = scales.reshape(groups, -1, width // 32)[:, :rows].float()
    return (
        data.float().view(groups, rows, -1, 32) * torch.exp2(scales - 127).unsqueeze(-1)
    ).flatten(2)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "requires SM120",
)
class TestMegaAttention(unittest.TestCase):
    def test_paged_attention_and_projection(self):
        torch.manual_seed(42)
        for rows, heads, page, fp4, interleaved in [
            (1, 8, 64, True, False),
            (17, 16, None, False, False),
            (67, 32, 2, False, True),
            (128, 64, 128, True, False),
            (131, 16, 2, True, True),
            (33, 16, 2, True, False),
        ]:
            with self.subTest(
                rows=rows, heads=heads, page=page, fp4=fp4, interleaved=interleaved
            ):
                positions = torch.randint(0, 512, (rows,), device="cuda")
                angle = torch.randn(512, 32, device="cuda")
                table = torch.cat([angle.cos(), angle.sin()], 1)
                phase = torch.polar(torch.ones_like(angle), angle)[positions]
                q = torch.randn(rows, heads, 512, device="cuda", dtype=torch.bfloat16)
                sink = torch.linspace(-5, 5, heads, device="cuda")
                sink[0] = -torch.inf
                main, kv, mask = make_source(rows, 256, 33, False, interleaved)
                extra = ()
                if page:
                    extra, other, valid = make_source(rows, page, 49, fp4, interleaved)
                    kv = torch.cat([kv, other], 1)
                    mask = torch.cat([mask, valid], 1)
                scale = 512**-0.5
                data, sf = mega_attention(
                    q,
                    positions,
                    table,
                    sink,
                    scale,
                    *main,
                    *extra,
                    interleaved=interleaved,
                )
                query = rotate(q.float(), phase).bfloat16().float()
                scores = (query @ kv.transpose(1, 2)) * scale
                scores.masked_fill_(~mask[:, None], -torch.inf)
                logits = torch.cat(
                    [scores, sink[None, :, None].expand(rows, -1, 1)], -1
                )
                probs = logits.softmax(-1)[..., :-1].nan_to_num()
                expected = rotate(probs @ kv, phase.conj())
                actual = unpack(data, sf)
                ref = expected.view(rows, heads // 8, 4096).transpose(0, 1)
                self.assertLess(((actual - ref).norm() / ref.norm()).item(), 0.04)
                if rows > 1:
                    self.assertEqual(actual[:, 0].count_nonzero().item(), 0)
                weights = prepare_wo_a(
                    torch.randn(
                        heads // 8, 128, 4096, device="cuda", dtype=torch.bfloat16
                    )
                )
                out = torch.empty(
                    rows, heads // 8, 128, device="cuda", dtype=torch.bfloat16
                )
                projected = project_wo_a(data, sf, weights, out)
                self.assertIs(out, projected)
                w = unpack(weights[0].transpose(1, 2), weights[1])
                expected_proj = (actual @ w.transpose(1, 2)).transpose(0, 1)
                self.assertLess(
                    (
                        (out.float() - expected_proj).norm() / expected_proj.norm()
                    ).item(),
                    0.01,
                )


if __name__ == "__main__":
    unittest.main()
