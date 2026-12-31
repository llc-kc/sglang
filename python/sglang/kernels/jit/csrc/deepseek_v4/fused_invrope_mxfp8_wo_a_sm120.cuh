// SM120 fused inverse-RoPE + token-major MXFP8 activation quantization for
// DeepSeek-V4.1 wo_a batched GEMM (FlashInfer bmm_mxfp8 cuDNN backend).
//
// Input:  o [T, G, D] BF16 (contiguous, D = heads_per_group * 512, e.g. G=8, D=4096).
// Output: out_q  [T_pad, G, D] FP8 E4M3 (contiguous token-major, T_pad = ceil(T/128)*128;
//                passed to bmm_mxfp8(cudnn) via out_q.transpose(0, 1) with zero DRAM transpose).
//         out_sf [G * T_pad * (D / 32)] uint8 (1D per-group F8_128x4 swizzled UE8M0 scales).
//
// When kApplyInvRope is true, applies inverse RoPE in registers to the trailing
// 64 elements of each 512-dim head before MXFP8 quantization (rounding through BF16
// to match fused_rope_inplace + mxfp8_quantize bit-for-bit). Padded rows [T, T_pad)
// are zeroed in both out_q and out_sf so uninitialized FP8 NaN encodings cannot
// pollute padded MMA tiles.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {

struct FusedInvRopeMxfp8WoAParams {
  const bf16_t* __restrict__ o;          // [T, G, D]
  const float* __restrict__ freqs_cis;   // [max_pos, 64] or nullptr
  const void* __restrict__ positions;    // [T] int32/int64 or nullptr
  uint8_t* __restrict__ out_q;           // [T_pad, G, D]
  uint8_t* __restrict__ out_sf;          // [G * T_pad * (D / 32)]
  int64_t num_tokens;
  int64_t padded_tokens;
  int32_t num_groups;
  int32_t heads_per_group;
};

template <bool kApplyInvRope, bool kUsePDL, typename IndexType>
__global__ __launch_bounds__(256, 4) void fused_invrope_mxfp8_wo_a_sm120_kernel(
    const __grid_constant__ FusedInvRopeMxfp8WoAParams p) {
  using namespace device;
  using V = AlignedVector<bf16x2_t, 4>;

  constexpr int kHeadDim = 512;
  constexpr int kRopeDim = 64;
  constexpr int kGroupSize = 32;
  constexpr int kGroupsPerHead = kHeadDim / kGroupSize;  // 16

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int g = static_cast<int>(blockIdx.y);
  const int warp = threadIdx.x >> 5;
  const int lane = device::get_lane_id();

  if (warp >= p.heads_per_group) return;

  const int64_t D = static_cast<int64_t>(p.heads_per_group) * kHeadDim;
  const int64_t D_groups = D / kGroupSize;
  const int64_t kTileBytes = ((D_groups + 3) / 4) * 512;
  const int64_t group_sf_bytes = (p.padded_tokens / 128) * kTileBytes;

  const int64_t head_col_base = static_cast<int64_t>(warp) * kHeadDim;
  const int64_t out_q_base =
      (row * static_cast<int64_t>(p.num_groups) + static_cast<int64_t>(g)) * D + head_col_base;
  const int64_t sf_row_base =
      static_cast<int64_t>(g) * group_sf_bytes +
      (row / 128) * kTileBytes +
      ((row % 32) * 4 + ((row / 32) % 4)) * 4;
  const int grp_head_base = warp * kGroupsPerHead;

  PDLWaitPrimary<kUsePDL>();

  if (row >= p.num_tokens) {
    const uint2 zero_q = make_uint2(0u, 0u);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int col = it * 256 + lane * 8;
      *reinterpret_cast<uint2*>(p.out_q + out_q_base + col) = zero_q;
      if ((lane & 3) == 0) {
        const int grp = grp_head_base + it * 8 + (lane >> 2);
        const int64_t off = sf_row_base + (grp / 4) * 512 + (grp % 4);
        p.out_sf[off] = 0u;
      }
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int64_t in_base =
      (row * static_cast<int64_t>(p.num_groups) + static_cast<int64_t>(g)) * D + head_col_base;

  int64_t pos = 0;
  if constexpr (kApplyInvRope) {
    pos = static_cast<int64_t>(static_cast<const IndexType*>(p.positions)[row]);
  }

  // Two 256-element chunks per 512-dim head: 32 lanes x 8 bf16 = 512B coalesced load,
  // 256B coalesced FP8 store, 4 lanes per 32-element MXFP8 group.
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int col = it * 256 + lane * 8;
    V v;
    *reinterpret_cast<uint4*>(&v) = *reinterpret_cast<const uint4*>(p.o + in_base + col);

    float yv[8];
    if constexpr (kApplyInvRope) {
      if (it == 1 && lane >= 24) {
        // Lanes 24..31 hold d = 448..511 (4 complex pairs per lane).
        const int pair_base = (lane - 24) * 4;
        const auto* freq_ptr =
            reinterpret_cast<const fp32x2_t*>(p.freqs_cis + pos * kRopeDim) + pair_base;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const auto [xr, xi] = cast<fp32x2_t>(v[k]);
          const auto [fr, fi] = __ldg(freq_ptr + k);
          // Inverse RoPE: (xr + i*xi) * (fr - i*fi)
          const float yr = xr * fr + xi * fi;
          const float yi = xi * fr - xr * fi;
          // Match fused_rope_inplace BF16 rounding before MXFP8 quantization.
          const auto rounded = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{yr, yi}));
          yv[2 * k] = rounded.x;
          yv[2 * k + 1] = rounded.y;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const auto vf = cast<fp32x2_t>(v[k]);
          yv[2 * k] = vf.x;
          yv[2 * k + 1] = vf.y;
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const auto vf = cast<fp32x2_t>(v[k]);
        yv[2 * k] = vf.x;
        yv[2 * k + 1] = vf.y;
      }
    }

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      amax = fmaxf(amax, fabsf(yv[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));

    const float normalized = __fmul_rn(amax, 1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(normalized);
    const int exponent = (bits >> 23) & 255;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    const bool bump = (mantissa != 0u) && !((exponent == 0) && (mantissa <= 0x400000u));
    const int sf = normalized <= 0.0f ? 0 : min(exponent + static_cast<int>(bump), 254);
    const float scale_inv =
        sf == 0 ? 0.0f : __uint_as_float(static_cast<uint32_t>(254 - sf) << 23);

    uint16_t packed[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float a = fminf(fmaxf(__fmul_rn(yv[2 * k], scale_inv), -448.0f), 448.0f);
      const float b = fminf(fmaxf(__fmul_rn(yv[2 * k + 1], scale_inv), -448.0f), 448.0f);
      packed[k] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint2*>(p.out_q + out_q_base + col) = make_uint2(
        packed[0] | (static_cast<uint32_t>(packed[1]) << 16),
        packed[2] | (static_cast<uint32_t>(packed[3]) << 16));

    if ((lane & 3) == 0) {
      const int grp = grp_head_base + it * 8 + (lane >> 2);
      const int64_t off = sf_row_base + (grp / 4) * 512 + (grp % 4);
      p.out_sf[off] = static_cast<uint8_t>(sf);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kApplyInvRope, bool kUsePDL>
struct FusedInvRopeMxfp8WoASm120 {
  static void run(
      tvm::ffi::TensorView o,
      tvm::ffi::Optional<tvm::ffi::TensorView> freqs_cis,
      tvm::ffi::Optional<tvm::ffi::TensorView> positions,
      tvm::ffi::TensorView out_q,
      tvm::ffi::TensorView out_sf) {
    using namespace host;
    auto t = SymbolicSize{"num_tokens"};
    auto t_pad = SymbolicSize{"padded_tokens"};
    auto g = SymbolicSize{"num_groups"};
    auto d = SymbolicSize{"group_dim"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    TensorMatcher({t, g, d})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(o);
    TensorMatcher({t_pad, g, d})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(dev)
        .ensure_alignment(8)
        .verify(out_q);

    const int64_t rows = t.unwrap();
    const int64_t padded_rows = t_pad.unwrap();
    const int64_t num_groups = g.unwrap();
    const int64_t group_dim = d.unwrap();
    CHECK_HOST(group_dim % 512 == 0) << "group_dim must be a multiple of 512, got " << group_dim;
    const int64_t heads_per_group = group_dim / 512;
    CHECK_HOST(heads_per_group >= 1 && heads_per_group <= 8)
        << "heads_per_group must be in [1, 8], got " << heads_per_group;
    CHECK_HOST(padded_rows == ((rows + 127) / 128) * 128)
        << "padded_tokens mismatch: " << padded_rows << " vs ceil128(" << rows << ")";
    CHECK_HOST((group_dim / 32) % 4 == 0) << "group_dim / 32 must be a multiple of 4";

    const int64_t expected_sf = num_groups * padded_rows * (group_dim / 32);
    TensorMatcher({expected_sf})  //
        .with_dtype<uint8_t>()
        .with_device(dev)
        .verify(out_sf);

    const float* freqs_ptr = nullptr;
    const void* pos_ptr = nullptr;
    bool pos_i32 = false;
    if constexpr (kApplyInvRope) {
      CHECK_HOST(freqs_cis.has_value() && positions.has_value())
          << "kApplyInvRope requires freqs_cis and positions";
      TensorMatcher({-1, 64})  //
          .with_dtype<float>()
          .with_device(dev)
          .verify(freqs_cis.value());
      auto pos_dtype = SymbolicDType{};
      TensorMatcher({t})  //
          .with_dtype<int32_t, int64_t>(pos_dtype)
          .with_device(dev)
          .verify(positions.value());
      pos_i32 = pos_dtype.is_type<int32_t>();
      freqs_ptr = static_cast<const float*>(freqs_cis.value().data_ptr());
      pos_ptr = positions.value().data_ptr();
    }

    if (rows == 0) return;

    const FusedInvRopeMxfp8WoAParams params{
        static_cast<const bf16_t*>(o.data_ptr()),
        freqs_ptr,
        pos_ptr,
        static_cast<uint8_t*>(out_q.data_ptr()),
        static_cast<uint8_t*>(out_sf.data_ptr()),
        rows,
        padded_rows,
        static_cast<int32_t>(num_groups),
        static_cast<int32_t>(heads_per_group),
    };

    const dim3 grid(static_cast<uint32_t>(padded_rows), static_cast<uint32_t>(num_groups));
    const uint32_t threads = static_cast<uint32_t>(heads_per_group * 32);
    if constexpr (kApplyInvRope) {
      if (pos_i32) {
        LaunchKernel(grid, threads, dev.unwrap())
            .enable_pdl(kUsePDL)(fused_invrope_mxfp8_wo_a_sm120_kernel<true, kUsePDL, int32_t>, params);
      } else {
        LaunchKernel(grid, threads, dev.unwrap())
            .enable_pdl(kUsePDL)(fused_invrope_mxfp8_wo_a_sm120_kernel<true, kUsePDL, int64_t>, params);
      }
    } else {
      LaunchKernel(grid, threads, dev.unwrap())
          .enable_pdl(kUsePDL)(fused_invrope_mxfp8_wo_a_sm120_kernel<false, kUsePDL, int64_t>, params);
    }
  }
};

}  // namespace sglang
