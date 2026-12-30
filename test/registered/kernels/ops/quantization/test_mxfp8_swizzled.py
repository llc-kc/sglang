"""The swizzled MXFP8 quantizer against ``flashinfer.mxfp8_quantize``: payload and
the swizzled E8M0 scale buffer, padding included, byte for byte."""

import sys

import pytest
import torch

from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
    can_use_mxfp8_swizzled,
    dequant_fp8_mxfp8_swizzled,
    mxfp8_quantize_swizzled,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.mxfp8 import assert_matches_flashinfer_mxfp8

register_cuda_ci(est_time=3, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

ROWS, HIDDEN = 333, 5376  # rows and scale columns both need padding


def test_quantize_swizzled_is_byte_exact() -> None:
    g = torch.Generator(device="cuda").manual_seed(1)
    x = (torch.randn((ROWS, HIDDEN), device="cuda", generator=g) * 3).to(torch.bfloat16)
    x[0, :32] = 0  # an all-zero block takes the minimum exponent
    assert can_use_mxfp8_swizzled(x)
    assert_matches_flashinfer_mxfp8(mxfp8_quantize_swizzled(x), x)


@pytest.mark.parametrize("rows", [0, 1, 127, 128, 129, 6016, 12160, 24576])
def test_dequant_fp8_mxfp8_swizzled(rows: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn((rows, 5120), device="cuda", generator=g).to(torch.float8_e4m3fn)
    scales = torch.rand((rows, 40), device="cuda", generator=g)
    if rows:
        # Exercise zero padding, distinct group-128 scales and the 448 boundary.
        x.view(torch.uint8)[0, :128] = 0
        x[0, 128:256] = (
            torch.tensor([448, 224, 112, 56], device="cuda")
            .repeat_interleave(32)
            .to(x.dtype)
        )
        scales[0, 1] = 1
    out = torch.empty_like(x, dtype=torch.bfloat16)
    pair = dequant_fp8_mxfp8_swizzled(x, scales, out)
    expected = (
        (x.float().view(rows, 40, 128) * scales[..., None]).bfloat16().view_as(out)
    )
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
    if rows:
        assert_matches_flashinfer_mxfp8(pair, expected)
    else:
        assert pair[0].shape == x.shape and pair[1].numel() == 0


def test_predicates_reject_unsupported_input() -> None:
    assert not can_use_mxfp8_swizzled(
        torch.randn(4, 64, device="cuda", dtype=torch.float16)
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
