"""Check C2 cache transport with different slot assignments on every PP stage."""

import unittest

import torch
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.pp_c2 import dummy_c2_inputs, relocate, translate
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

_LAYOUTS = (
    KVLayout.V4,
    KVLayout.V41,
    KVLayout.V41_FP4,
    KVLayout.V41_NEW,
    KVLayout.V41_FP4_NEW,
)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class C2RelocateTest(CustomTestCase):
    def test_stage_local_warmup(self):
        for layout in _LAYOUTS:
            for n in (0, 1, 23):
                selections = torch.full((n, 17), 78, dtype=torch.int32)
                data = dummy_c2_inputs(8, selections, kv_layout=layout)
                self.assertEqual(data["c2_indices_8"].shape, selections.shape)
                self.assertTrue((data["c2_indices_8"] == -1).all())
                self.assertTrue((selections == 78).all())
                self.assertEqual(
                    data["c2_rows_8"].shape, (n, layout.bytes_per_token)
                )
                self.assertEqual(data["c2_rows_8"].dtype, torch.uint8)
                self.assertEqual(data["c2_rows_8"].count_nonzero(), 0)
        with self.assertRaisesRegex(ValueError, "selection"):
            dummy_c2_inputs(2, None)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            dummy_c2_inputs(2, torch.zeros((1, 4), dtype=torch.int32), KVLayout.UNIFORM_FP8)

    def test_byte_layout(self):
        torch.manual_seed(119)
        for layout in _LAYOUTS:
            for page in [8, 128]:
                with self.subTest(layout=layout, page=page):
                    page_bytes = layout.page_bytes(page)
                    cache = torch.randint(
                        0, 256, (8, page_bytes), device="cuda", dtype=torch.uint8
                    )
                    dst = torch.full_like(cache, 55)
                    ref = dst.clone()
                    sent = [
                        -1,
                        0,
                        page,
                        page + 1,
                        3 * page - 1,
                        7 * page + 5,
                        8 * page - 1,
                    ]
                    got = [
                        -1,
                        0,
                        5 * page,
                        5 * page + 1,
                        4 * page - 1,
                        6 * page + 5,
                        3 * page - 1,
                    ]
                    wire = relocate(
                        cache,
                        torch.tensor(sent, device="cuda"),
                        page,
                        kv_layout=layout,
                    )
                    self.assertEqual(wire.shape, (len(sent), layout.bytes_per_token))
                    self.assertTrue(torch.equal(wire[:2], torch.zeros_like(wire[:2])))
                    relocate(
                        dst,
                        torch.tensor(got, device="cuda"),
                        page,
                        wire,
                        kv_layout=layout,
                    )
                    data_stride, scale_base, scale_stride = layout.row_addressing(page)
                    for src, loc in zip(sent[2:], got[2:]):
                        a, i = divmod(src, page)
                        b, j = divmod(loc, page)
                        ref[
                            b,
                            j * data_stride : j * data_stride + layout.data_bytes,
                        ] = cache[
                            a,
                            i * data_stride : i * data_stride + layout.data_bytes,
                        ]
                        ref[
                            b,
                            scale_base + j * scale_stride : scale_base
                            + j * scale_stride
                            + layout.scale_bytes,
                        ] = cache[
                            a,
                            scale_base + i * scale_stride : scale_base
                            + i * scale_stride
                            + layout.scale_bytes,
                        ]
                    self.assertTrue(torch.equal(ref, dst))

    def test_cross_rank_indices(self):
        # Logical page zero is shared, suffix pages differ. Trailing metadata
        # beyond each query may contain stale slot IDs, including duplicates.
        for n in [1, 7, 129]:
            dev = "cuda"
            ids = torch.arange(n, device=dev)
            pages_a = torch.stack(
                (
                    torch.full_like(ids, 7),
                    2 * ids + 10,
                    2 * ids + 11,
                    torch.full_like(ids, 7),
                ),
                dim=1,
            ).int()
            pages_b = torch.stack(
                (
                    torch.full_like(ids, 5),
                    2 * ids + 13,
                    2 * ids + 12,
                    torch.full_like(ids, 5),
                ),
                dim=1,
            ).int()
            lengths = (torch.arange(n, device=dev) * 197 + 515) % 767
            logical = torch.tensor(
                [0, 1, 61, 127, 128, 129, 255, 256, 257, 382, 383, -1, -1],
                device=dev,
                dtype=torch.int32,
            ).repeat(n, 1)
            logical.masked_fill_(logical >= (lengths // 2)[:, None], -1)

            def expected(table):
                return torch.where(
                    logical < 0,
                    -1,
                    table.gather(1, (logical.clamp_min(0) // 128).long()) * 128
                    + logical % 128,
                )

            a = expected(pages_a)
            raw = translate(a, pages_a, lengths, 128, 2 * n + 50, to_local=False)
            self.assertTrue(torch.equal(raw, logical))
            dest = torch.empty_like(raw)
            translate(raw, pages_b, lengths, 128, 2 * n + 59, to_local=True, out=dest)
            self.assertTrue(torch.equal(dest, expected(pages_b)))

    def test_bad_payload(self):
        cache = torch.zeros((10, 128 * 584), dtype=torch.uint8, device="cuda")
        loc = torch.ones(11, dtype=torch.int32, device="cuda")
        with self.assertRaises(ValueError):
            relocate(cache, loc, 128, cache[:1])
        with self.assertRaises(ValueError):
            relocate(cache[:, :124], loc, 128)
        with self.assertRaises(ValueError):
            relocate(
                torch.zeros((10, 128 * 288), dtype=torch.uint8, device="cuda"),
                loc,
                128,
                torch.zeros((11, 584), dtype=torch.uint8, device="cuda"),
                kv_layout=KVLayout.V41_FP4,
            )


if __name__ == "__main__":
    unittest.main()
