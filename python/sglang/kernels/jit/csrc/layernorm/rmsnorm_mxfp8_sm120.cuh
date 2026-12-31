// JIT CUDA RMSNorm + MXFP8 E4M3 quantization with F8_128x4 swizzled UE8M0 scales.
//
// Specialized for DeepSeek-V4.1 q_norm (K = 1280) and general K % 128 == 0:
// Each CTA processes one row using K / 8 threads (e.g. 160 threads = 5 warps for
// K = 1280, zero wasted lanes). Each thread handles 8 contiguous bf16 elements
// (16B coalesced loads/stores); every 4 lanes form a 32-element MXFP8 group with
// 2 warp shuffles for amax and direct F8_128x4 swizzled scale write. Trailing
// CTAs [M, ceil128(M)) zero-pad the F8_128x4 scale tile cleanly.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {

struct RmsNormMxfp8Params {
  const bf16_t* __restrict__ x;
  const bf16_t* __restrict__ w;
  bf16_t* __restrict__ y;
  uint8_t* __restrict__ q;
  uint8_t* __restrict__ s;
  int64_t x_stride;
  int64_t m;
  float eps;
};

template <int kHidden, bool kUsePDL>
__global__ __launch_bounds__(kHidden / 8, 4) void rmsnorm_mxfp8_kernel(
    const __grid_constant__ RmsNormMxfp8Params p) {
  using namespace device;
  using V = AlignedVector<bf16x2_t, 4>;

  static_assert(kHidden % 256 == 0, "kHidden must be a multiple of 256 (whole warps of 8 elems/lane)");
  constexpr int kThreads = kHidden / 8;
  constexpr int kWarps = kThreads / 32;
  constexpr int kGroups = kHidden / 32;
  constexpr int kTileBytes = (kGroups / 4) * 512;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = threadIdx.x;
  const int warp = tx >> 5;
  const int lane = device::get_lane_id();

  const int64_t sf_row_base =
      (row / 128) * kTileBytes + ((row % 32) * 4 + ((row / 32) % 4)) * 4;

  PDLWaitPrimary<kUsePDL>();

  if (row >= p.m) {
    if ((lane & 3) == 0) {
      const int grp = tx >> 2;
      const int64_t off = sf_row_base + (grp / 4) * 512 + (grp % 4);
      p.s[off] = 0u;
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  V vx, vw;
  *reinterpret_cast<uint4*>(&vx) = *reinterpret_cast<const uint4*>(p.x + row * p.x_stride + tx * 8);
  *reinterpret_cast<uint4*>(&vw) = *reinterpret_cast<const uint4*>(p.w + tx * 8);

  float xf[8], wf[8];
  float local_ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto [x0, x1] = cast<fp32x2_t>(vx[i]);
    const auto [w0, w1] = cast<fp32x2_t>(vw[i]);
    xf[2 * i] = x0;
    xf[2 * i + 1] = x1;
    wf[2 * i] = w0;
    wf[2 * i + 1] = w1;
    local_ss += x0 * x0 + x1 * x1;
  }

  __shared__ float s_warp_ss[kWarps];
  const float wsum = warp::reduce_sum(local_ss);
  if (lane == 0) s_warp_ss[warp] = wsum;
  __syncthreads();

  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < kWarps; ++i) {
    ss += s_warp_ss[i];
  }
  const float inv = rsqrtf(ss * (1.0f / static_cast<float>(kHidden)) + p.eps);

  V vy;
  float yf[8];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a = xf[2 * i] * inv * wf[2 * i];
    const float b = xf[2 * i + 1] * inv * wf[2 * i + 1];
    vy[i] = cast<bf16x2_t>(fp32x2_t{a, b});
    // Quantize from bf16-rounded values to match rmsnorm_mxfp8.py bit-for-bit.
    const auto [ra, rb] = cast<fp32x2_t>(vy[i]);
    yf[2 * i] = ra;
    yf[2 * i + 1] = rb;
    amax = fmaxf(amax, fmaxf(fabsf(ra), fabsf(rb)));
  }
  *reinterpret_cast<uint4*>(p.y + row * kHidden + tx * 8) = *reinterpret_cast<const uint4*>(&vy);

  // 4 lanes per 32-element MXFP8 group.
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  const float normalized = __fmul_rn(amax, 1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(normalized);
  const int exponent = (bits >> 23) & 255;
  const uint32_t mantissa = bits & 0x7FFFFFu;
  const bool bump = (mantissa != 0u) && !((exponent == 0) && (mantissa <= 0x400000u));
  const int sf = normalized <= 0.0f ? 0 : min(exponent + static_cast<int>(bump), 254);
  const float scale_inv = sf == 0 ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - sf) << 23);

  uint16_t packed[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a = fminf(fmaxf(__fmul_rn(yf[2 * i], scale_inv), -448.0f), 448.0f);
    const float b = fminf(fmaxf(__fmul_rn(yf[2 * i + 1], scale_inv), -448.0f), 448.0f);
    packed[i] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2*>(p.q + row * kHidden + tx * 8) = make_uint2(
      packed[0] | (static_cast<uint32_t>(packed[1]) << 16),
      packed[2] | (static_cast<uint32_t>(packed[3]) << 16));

  if ((lane & 3) == 0) {
    const int grp = tx >> 2;
    const int64_t off = sf_row_base + (grp / 4) * 512 + (grp % 4);
    p.s[off] = static_cast<uint8_t>(sf);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kHidden, bool kUsePDL>
struct RmsNormMxfp8Kernel {
  static void run(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView s,
      float eps) {
    using namespace host;
    auto M = SymbolicSize{"m"};
    auto SX = SymbolicSize{"sx"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    TensorMatcher({M, kHidden})  //
        .with_strides({SX, 1})
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({kHidden})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(w);
    TensorMatcher({M, kHidden})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(y);
    TensorMatcher({M, kHidden})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(dev)
        .ensure_alignment(8)
        .verify(q);

    const int64_t m = M.unwrap();
    const int64_t padded_m = ((m + 127) / 128) * 128;
    const int64_t expected_s = padded_m * (kHidden / 32);
    TensorMatcher({expected_s})  //
        .with_dtype<uint8_t>()
        .with_device(dev)
        .verify(s);

    if (m == 0) return;

    const RmsNormMxfp8Params params{
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(w.data_ptr()),
        static_cast<bf16_t*>(y.data_ptr()),
        static_cast<uint8_t*>(q.data_ptr()),
        static_cast<uint8_t*>(s.data_ptr()),
        SX.unwrap(),
        m,
        eps,
    };
    LaunchKernel(static_cast<uint32_t>(padded_m), static_cast<uint32_t>(kHidden / 8), dev.unwrap())  //
        .enable_pdl(kUsePDL)(rmsnorm_mxfp8_kernel<kHidden, kUsePDL>, params);
  }
};

}  // namespace sglang
