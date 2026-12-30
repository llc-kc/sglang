// SM120 single-pass fused mHC prefill boundary kernel (v3: 512B/warp BK=256 + L2 cache policy):
//   1. Post residual update: updated[t, i, h] = bf16(post[t, i]*x[t, h] + sum_j comb[t, j, i]*res[t, j, h])
//   2. Shifted combine:      collapsed[t, h]  = bf16(sum_i pre[t, i] * updated[t, i, h])
//   3. Next mix stats:       proj[t, k]       = sum_{i,h} updated[t, i, h] * fn[k, i*H + h] (TF32x2 MMA)
//                            hc_sq[t]         = sum_{i,h} updated[t, i, h]^2
//   4. RMSNorm (+ optional FlashInfer 128x4 swizzled MXFP8 quant) of collapsed -> y_bf16 (, y_fp8, y_sf)
//   5. Affine + sigmoid + Sinkhorn-Knopp -> (next_pre, next_post, next_comb)
//
// Performance architecture for SM120 (RTX PRO 6000: 188 SMs, 128 MB L2, 100 KB SMEM/SM):
//   - 8 warps (256 threads), BM = 16 rows/tile, BK = 256 cols/chunk (only 20 chunks across H = 5120).
//   - Warp-per-row 512B contiguous DRAM I/O (32 lanes x 16B = 4 full 128B cache lines per instruction).
//   - Persistent grid of 2 CTAs/SM keeps total live collapsed rows <= 60 MB (< 128 MB L2).
//   - Explicit PTX L2 cache policies: evict_first on x/residual/residual_out, evict_last on collapsed
//     and fn so Pass 2B reads collapsed from L2 with near-zero DRAM overhead.
//   - Zero global scratch, zero cross-CTA barriers, 47 KB static SMEM -> 2 CTAs/SM (512 threads/SM).
#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda_fp8.h>

namespace sglang {

namespace device::ptx {

SGL_DEVICE uint64_t createpolicy_l2_evict_first() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

SGL_DEVICE uint64_t createpolicy_l2_evict_last() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

SGL_DEVICE uint4 ld_global_ef_u4(const void* ptr, uint64_t policy) {
  uint4 v;
  asm volatile("ld.global.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr), "l"(policy));
  return v;
}

SGL_DEVICE void st_global_ef_u4(void* ptr, const uint4& v, uint64_t policy) {
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
               : "memory");
}

SGL_DEVICE void st_global_el_u4(void* ptr, const uint4& v, uint64_t policy) {
  asm volatile("st.global.wb.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
               : "memory");
}

SGL_DEVICE float4 ld_global_nc_el_f4(const void* ptr, uint64_t policy) {
  float4 v;
  asm volatile("ld.global.nc.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr), "l"(policy));
  return v;
}

SGL_DEVICE uint32_t cvt_rna_tf32_f32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

SGL_DEVICE void mma_m16n8k8_tf32(
    float (&d)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace device::ptx

struct MhcMegaSm120Params {
  const bf16_t* __restrict__ x;          // [T, 5120]
  const bf16_t* __restrict__ residual;   // [T, 4, 5120]
  const float* __restrict__ pre;         // [T, 4]
  const float* __restrict__ post;        // [T, 4]
  const float* __restrict__ comb;        // [T, 4, 4]
  const float* __restrict__ fn;          // [24, 20480]
  const float* __restrict__ scale;       // [3]
  const float* __restrict__ base;        // [24]
  const bf16_t* __restrict__ weight;     // [5120]
  bf16_t* __restrict__ residual_out;     // [T, 4, 5120]
  bf16_t* __restrict__ y_bf16;           // [T, 5120]
  float* __restrict__ next_pre;          // [T, 4]
  float* __restrict__ next_post;         // [T, 4]
  float* __restrict__ next_comb;         // [T, 4, 4]
  uint8_t* __restrict__ y_fp8;           // [T, 5120] or nullptr
  uint8_t* __restrict__ y_sf;            // [ceil(T/128)*128*160] or nullptr
  int64_t num_tokens;
  float rms_eps;
  float hc_eps;
  float norm_eps;
  int32_t sinkhorn_iters;
};

template <bool kQuant, bool kUsePDL, bool kHasPost = true>
__global__ __launch_bounds__(256, 2) void mhc_mega_sm120_kernel(
    const __grid_constant__ MhcMegaSm120Params p) {
  using namespace device;
  using V = AlignedVector<bf16x2_t, 4>;

  constexpr int kHidden = 5120;
  constexpr int kHc = 4;
  constexpr int kMix = 24;
  constexpr int kFlatHidden = kHc * kHidden;  // 20480
  constexpr int kBlockM = 16;
  constexpr int kWarps = 8;
  constexpr int kThreads = 256;
  constexpr int kBlockK = 256;
  constexpr int kChunks = kHidden / kBlockK;  // 20
  constexpr int kUStride = 264;               // 264 bf16 = 528B = 132 banks (4-bank stride/row -> zero conflict)
  constexpr int kFnStride = 132;              // 132 fp32 = 528B = 132 banks (4-bank stride/row -> zero conflict)
  constexpr int kGroups = kHidden / 32;       // 160
  constexpr int64_t kTileBytes = ((kGroups + 3) / 4) * 512;  // 20480 B per 128-row tile

  static_assert(kHidden % kBlockK == 0, "kHidden must be a multiple of 256");

  union SharedStage {
    struct {
      bf16_t u[kHc][kBlockM][kUStride];  // 33,792 B
      float fn[kMix][kFnStride];         // 12,672 B -> total 46,464 B
    } pass1;
    float proj[kWarps][kBlockM][kMix];   // 12,288 B
  };

  __shared__ __align__(16) SharedStage smem;
  __shared__ float smem_coeff[kBlockM][24];  // 1,536 B
  __shared__ float smem_inv_rms[kBlockM];    //    64 B
  __shared__ float smem_hc_inv_rms[kBlockM]; //    64 B  -> Total static SMEM: 48,128 B (47 KB)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = device::get_lane_id();
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const uint64_t ef = ptx::createpolicy_l2_evict_first();
  const uint64_t el = ptx::createpolicy_l2_evict_last();

  const float scale0 = __ldg(p.scale + 0);
  const float scale1 = __ldg(p.scale + 1);
  const float scale2 = __ldg(p.scale + 2);
  const float base_lane = lane < kMix ? __ldg(p.base + lane) : 0.0f;

  const int64_t num_tiles = (p.num_tokens + kBlockM - 1) / kBlockM;

  PDLWaitPrimary<kUsePDL>();

  // Persistent tile loop: 2 CTAs/SM keeps live collapsed rows <= 60 MB (< 128 MB L2).
  for (int64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int64_t row_base = tile * kBlockM;

    // Load coefficients for this tile's 16 rows.
    if constexpr (kHasPost) {
      for (int idx = tid; idx < kBlockM * 24; idx += kThreads) {
        const int r = idx / 24;
        const int c = idx % 24;
        const int64_t row = row_base + r;
        float val = 0.0f;
        if (row < p.num_tokens) {
          if (c < 16) {
            val = __ldg(p.comb + row * 16 + c);
          } else if (c < 20) {
            val = __ldg(p.post + row * 4 + (c - 16));
          } else {
            val = __ldg(p.pre + row * 4 + (c - 20));
          }
        }
        smem_coeff[r][c] = val;
      }
    } else {
      for (int idx = tid; idx < kBlockM * kHc; idx += kThreads) {
        const int r = idx >> 2;
        const int i = idx & 3;
        const int64_t row = row_base + r;
        float val = 0.0f;
        if (row < p.num_tokens) {
          if (p.pre != nullptr) {
            val = __ldg(p.pre + row * kHc + i);
          } else {
            val = (i == 0) ? 1.0f : 0.0f;
          }
        }
        smem_coeff[r][20 + i] = val;
      }
    }
    __syncthreads();

    float acc_hi[3][4];
    float acc_lo[3][4];
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        acc_hi[nt][q] = 0.0f;
        acc_lo[nt][q] = 0.0f;
      }
    }
    float y_sq[2] = {0.0f, 0.0f};
    float hc_sq[2] = {0.0f, 0.0f};

    // Pass 1: 20 chunks of BK = 256 columns (512 contiguous bytes per warp!).
#pragma unroll 1
    for (int chunk = 0; chunk < kChunks; ++chunk) {
      const int col_base = chunk * kBlockK;
      const int col_io = col_base + lane * 8;

      // 1A. Warp-per-row 512B contiguous DRAM I/O (2 rows per warp across 8 warps = 16 rows).
#pragma unroll
      for (int r_sub = 0; r_sub < 2; ++r_sub) {
        const int r_local = warp * 2 + r_sub;
        const int64_t row = row_base + r_local;
        if (row < p.num_tokens) {
          V rv[kHc];
#pragma unroll
          for (int j = 0; j < kHc; ++j) {
            *reinterpret_cast<uint4*>(&rv[j]) =
                ptx::ld_global_ef_u4(p.residual + row * kFlatHidden + j * kHidden + col_io, ef);
          }

          float combined[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

          if constexpr (kHasPost) {
            V xv;
            *reinterpret_cast<uint4*>(&xv) = ptx::ld_global_ef_u4(p.x + row * kHidden + col_io, ef);
#pragma unroll
            for (int i = 0; i < kHc; ++i) {
              const float post_i = smem_coeff[r_local][16 + i];
              const float pre_i = smem_coeff[r_local][20 + i];
              const float c0 = smem_coeff[r_local][i];
              const float c1 = smem_coeff[r_local][4 + i];
              const float c2 = smem_coeff[r_local][8 + i];
              const float c3 = smem_coeff[r_local][12 + i];

              V upd;
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const auto xx = cast<fp32x2_t>(xv[k]);
                const auto r0 = cast<fp32x2_t>(rv[0][k]);
                const auto r1 = cast<fp32x2_t>(rv[1][k]);
                const auto r2 = cast<fp32x2_t>(rv[2][k]);
                const auto r3 = cast<fp32x2_t>(rv[3][k]);
                float a = __fmaf_rn(post_i, xx.x, __fmul_rn(c0, r0.x));
                float b = __fmaf_rn(post_i, xx.y, __fmul_rn(c0, r0.y));
                a = __fmaf_rn(c1, r1.x, a);
                b = __fmaf_rn(c1, r1.y, b);
                a = __fmaf_rn(c2, r2.x, a);
                b = __fmaf_rn(c2, r2.y, b);
                a = __fmaf_rn(c3, r3.x, a);
                b = __fmaf_rn(c3, r3.y, b);
                upd[k] = cast<bf16x2_t>(fp32x2_t{a, b});
                const auto rounded = cast<fp32x2_t>(upd[k]);
                combined[2 * k] = __fmaf_rn(pre_i, rounded.x, combined[2 * k]);
                combined[2 * k + 1] = __fmaf_rn(pre_i, rounded.y, combined[2 * k + 1]);
                hc_sq[r_sub] = __fmaf_rn(rounded.x, rounded.x, hc_sq[r_sub]);
                hc_sq[r_sub] = __fmaf_rn(rounded.y, rounded.y, hc_sq[r_sub]);
              }
              ptx::st_global_ef_u4(
                  p.residual_out + row * kFlatHidden + i * kHidden + col_io,
                  *reinterpret_cast<const uint4*>(&upd),
                  ef);
              *reinterpret_cast<uint4*>(&smem.pass1.u[i][r_local][lane * 8]) =
                  *reinterpret_cast<const uint4*>(&upd);
            }
          } else {
#pragma unroll
            for (int i = 0; i < kHc; ++i) {
              const float pre_i = smem_coeff[r_local][20 + i];
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const auto rv_f = cast<fp32x2_t>(rv[i][k]);
                combined[2 * k] = __fmaf_rn(pre_i, rv_f.x, combined[2 * k]);
                combined[2 * k + 1] = __fmaf_rn(pre_i, rv_f.y, combined[2 * k + 1]);
                hc_sq[r_sub] = __fmaf_rn(rv_f.x, rv_f.x, hc_sq[r_sub]);
                hc_sq[r_sub] = __fmaf_rn(rv_f.y, rv_f.y, hc_sq[r_sub]);
              }
              *reinterpret_cast<uint4*>(&smem.pass1.u[i][r_local][lane * 8]) =
                  *reinterpret_cast<const uint4*>(&rv[i]);
            }
          }

          V c_bf16;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            c_bf16[k] = cast<bf16x2_t>(fp32x2_t{combined[2 * k], combined[2 * k + 1]});
            const auto cv = cast<fp32x2_t>(c_bf16[k]);
            y_sq[r_sub] = __fmaf_rn(cv.x, cv.x, y_sq[r_sub]);
            y_sq[r_sub] = __fmaf_rn(cv.y, cv.y, y_sq[r_sub]);
          }
          // Pin collapsed row in L2 (evict_last) for Pass 2B.
          ptx::st_global_el_u4(
              p.y_bf16 + row * kHidden + col_io,
              *reinterpret_cast<const uint4*>(&c_bf16),
              el);
        } else {
          const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int i = 0; i < kHc; ++i) {
            *reinterpret_cast<uint4*>(&smem.pass1.u[i][r_local][lane * 8]) = zero4;
          }
        }
      }

      // 1B. Stream fn[24][128] x 2 halves per stream (3 coalesced float4/thread -> 8 warps x 2 K-steps MMA).
#pragma unroll
      for (int i = 0; i < kHc; ++i) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int half_col = half * 128;
          const int fn_col_base = i * kHidden + col_base + half_col;
          // 24 rows x 32 float4s = 768 float4s / 256 threads = 3 iterations.
#pragma unroll
          for (int step = 0; step < 3; ++step) {
            const int idx = step * kThreads + tid;
            const int fn_r = idx >> 5;         // 0..23
            const int fn_c = (idx & 31) << 2;  // 0, 4, ..., 124
            const float4 fv = ptx::ld_global_nc_el_f4(
                p.fn + static_cast<int64_t>(fn_r) * kFlatHidden + fn_col_base + fn_c, el);
            *reinterpret_cast<float4*>(&smem.pass1.fn[fn_r][fn_c]) = fv;
          }
          __syncthreads();

          const int ck_fn_base = warp * 16;
          const int ck_u_base = half_col + ck_fn_base;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int ck_u = ck_u_base + ks * 8;
            const int ck_fn = ck_fn_base + ks * 8;
            const uint32_t a0 = __float_as_uint(cast<fp32_t>(smem.pass1.u[i][g][ck_u + t]));
            const uint32_t a1 = __float_as_uint(cast<fp32_t>(smem.pass1.u[i][g + 8][ck_u + t]));
            const uint32_t a2 = __float_as_uint(cast<fp32_t>(smem.pass1.u[i][g][ck_u + t + 4]));
            const uint32_t a3 = __float_as_uint(cast<fp32_t>(smem.pass1.u[i][g + 8][ck_u + t + 4]));

#pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
              const int fn_r = nt * 8 + g;
              const float w0 = smem.pass1.fn[fn_r][ck_fn + t];
              const float w1 = smem.pass1.fn[fn_r][ck_fn + t + 4];
              const uint32_t w0_hi = ptx::cvt_rna_tf32_f32(w0);
              const uint32_t w1_hi = ptx::cvt_rna_tf32_f32(w1);
              const uint32_t w0_lo = ptx::cvt_rna_tf32_f32(w0 - __uint_as_float(w0_hi));
              const uint32_t w1_lo = ptx::cvt_rna_tf32_f32(w1 - __uint_as_float(w1_hi));

              ptx::mma_m16n8k8_tf32(acc_hi[nt], a0, a1, a2, a3, w0_hi, w1_hi);
              ptx::mma_m16n8k8_tf32(acc_lo[nt], a0, a1, a2, a3, w0_lo, w1_lo);
            }
          }
          __syncthreads();
        }
      }
    }

    // In-warp 32-lane reduction of y_sq and hc_sq for this warp's 2 rows.
#pragma unroll
    for (int r_sub = 0; r_sub < 2; ++r_sub) {
      float ys = y_sq[r_sub];
      float hs = hc_sq[r_sub];
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        ys += __shfl_xor_sync(0xffffffff, ys, off);
        hs += __shfl_xor_sync(0xffffffff, hs, off);
      }
      if (lane == 0) {
        const int r_local = warp * 2 + r_sub;
        smem_inv_rms[r_local] = rsqrtf(ys * (1.0f / static_cast<float>(kHidden)) + p.norm_eps);
        smem_hc_inv_rms[r_local] = rsqrtf(hs * (1.0f / static_cast<float>(kFlatHidden)) + p.rms_eps);
      }
    }

    // Publish per-warp MMA partials into unioned smem.proj.
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
      const int n0 = nt * 8 + t * 2;
      smem.proj[warp][g][n0] = acc_hi[nt][0] + acc_lo[nt][0];
      smem.proj[warp][g][n0 + 1] = acc_hi[nt][1] + acc_lo[nt][1];
      smem.proj[warp][g + 8][n0] = acc_hi[nt][2] + acc_lo[nt][2];
      smem.proj[warp][g + 8][n0 + 1] = acc_hi[nt][3] + acc_lo[nt][3];
    }
    __syncthreads();

    // Pass 2A (Sinkhorn) & Pass 2B (RMSNorm + optional MXFP8), 2 rows per warp.
#pragma unroll
    for (int r_sub = 0; r_sub < 2; ++r_sub) {
      const int r = warp * 2 + r_sub;
      const int64_t row = row_base + r;
      if (row >= p.num_tokens) break;

      // Sinkhorn-Knopp -> next_{pre,post,comb}
      const float hc_inv_rms = smem_hc_inv_rms[r];
      float proj_val = 0.0f;
      if (lane < kMix) {
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) {
          proj_val += smem.proj[wp][r][lane];
        }
      }

      const bool is_pre = lane < 4;
      const bool is_post = lane >= 4 && lane < 8;
      const bool is_comb = lane >= 8 && lane < 24;

      float val = 0.0f;
      if (lane < kMix) {
        const float sc = is_pre ? scale0 : (is_post ? scale1 : scale2);
        const float affine = proj_val * hc_inv_rms * sc + base_lane;
        if (is_pre || is_post) {
          const float sig = 1.0f / (1.0f + __expf(-affine));
          val = is_pre ? (sig + p.hc_eps) : (2.0f * sig);
        } else {
          val = affine;
        }
      }

      float cm = is_comb ? val : 0.0f;
      float rmax = cm;
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, 2));
      cm = is_comb ? __expf(cm - rmax) : 0.0f;

      float rsum = cm;
      rsum += __shfl_xor_sync(0xffffffff, rsum, 1);
      rsum += __shfl_xor_sync(0xffffffff, rsum, 2);
      cm = is_comb ? (cm / rsum + p.hc_eps) : 0.0f;

      float csum = cm + __shfl_xor_sync(0xffffffff, cm, 4);
      csum += __shfl_xor_sync(0xffffffff, csum, 24);
      cm = is_comb ? (cm / (csum + p.hc_eps)) : 0.0f;

#pragma unroll 1
      for (int iter = 1; iter < p.sinkhorn_iters; ++iter) {
        rsum = cm;
        rsum += __shfl_xor_sync(0xffffffff, rsum, 1);
        rsum += __shfl_xor_sync(0xffffffff, rsum, 2);
        cm = is_comb ? (cm / (rsum + p.hc_eps)) : 0.0f;

        csum = cm + __shfl_xor_sync(0xffffffff, cm, 4);
        csum += __shfl_xor_sync(0xffffffff, csum, 24);
        cm = is_comb ? (cm / (csum + p.hc_eps)) : 0.0f;
      }

      if (is_pre) {
        p.next_pre[row * 4 + lane] = val;
      } else if (is_post) {
        p.next_post[row * 4 + (lane - 4)] = val;
      } else if (is_comb) {
        p.next_comb[row * 16 + (lane - 8)] = cm;
      }

      // RMSNorm (+ optional FlashInfer 128x4 swizzled MXFP8 quant) reading L2-hot collapsed row.
      const float inv_rms = smem_inv_rms[r];
      bf16_t* y_row = p.y_bf16 + row * kHidden;

#pragma unroll 1
      for (int vid = lane; vid < 640; vid += 32) {
        V v, w, out;
        *reinterpret_cast<uint4*>(&v) = ptx::ld_global_ef_u4(y_row + vid * 8, ef);
        w.load(p.weight, vid);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const auto vf = cast<fp32x2_t>(v[k]);
          const auto wf = cast<fp32x2_t>(w[k]);
          out[k] = cast<bf16x2_t>(fp32x2_t{
              __fmul_rn(__fmul_rn(vf.x, inv_rms), wf.x),
              __fmul_rn(__fmul_rn(vf.y, inv_rms), wf.y)});
        }
        ptx::st_global_ef_u4(y_row + vid * 8, *reinterpret_cast<const uint4*>(&out), ef);

        if constexpr (kQuant) {
          float yv[8];
          float amax = 0.0f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const auto vf = cast<fp32x2_t>(out[k]);
            yv[2 * k] = vf.x;
            yv[2 * k + 1] = vf.y;
            amax = fmaxf(amax, fmaxf(fabsf(vf.x), fabsf(vf.y)));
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
          *reinterpret_cast<uint2*>(p.y_fp8 + row * kHidden + vid * 8) = make_uint2(
              packed[0] | (static_cast<uint32_t>(packed[1]) << 16),
              packed[2] | (static_cast<uint32_t>(packed[3]) << 16));
          if ((vid & 3) == 0) {
            const int grp = vid >> 2;
            const int64_t off = (row / 128) * kTileBytes + (grp / 4) * 512 +
                                ((row % 32) * 4 + ((row / 32) % 4)) * 4 + (grp % 4);
            p.y_sf[off] = static_cast<uint8_t>(sf);
          }
        }
      }
    }

    if constexpr (kQuant) {
      const int first_pad = static_cast<int>(p.num_tokens % 128);
      if (first_pad != 0 && tile == num_tiles - 1) {
        auto* tile_ptr = reinterpret_cast<uint32_t*>(p.y_sf + (p.num_tokens / 128) * kTileBytes);
        for (int i = tid; i < kTileBytes / 4; i += kThreads) {
          if ((i % 4) * 32 + (i % 128) / 4 >= first_pad) {
            tile_ptr[i] = 0u;
          }
        }
      }
    }

    __syncthreads();
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kQuant, bool kUsePDL>
struct MhcMegaSm120 {
  static void run(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView pre,
      tvm::ffi::TensorView post,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView fn,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView base,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView y_bf16,
      tvm::ffi::TensorView next_pre,
      tvm::ffi::TensorView next_post,
      tvm::ffi::TensorView next_comb,
      tvm::ffi::Optional<tvm::ffi::TensorView> y_fp8,
      tvm::ffi::Optional<tvm::ffi::TensorView> y_sf,
      float rms_eps,
      float hc_eps,
      float norm_eps,
      int32_t sinkhorn_iters,
      int32_t ctas_per_sm) {
    using namespace host;
    auto m = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    TensorMatcher({m, 5120})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(x)
        .verify(y_bf16);
    TensorMatcher({m, 4, 5120})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(residual)
        .verify(residual_out);
    TensorMatcher({m, 4})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(pre)
        .verify(post)
        .verify(next_pre)
        .verify(next_post);
    TensorMatcher({m, 4, 4})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(comb)
        .verify(next_comb);
    TensorMatcher({24, 20480})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(fn);
    TensorMatcher({3})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(scale);
    TensorMatcher({24})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(base);
    TensorMatcher({5120})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(weight);

    const int64_t rows = m.unwrap();
    CHECK_HOST(sinkhorn_iters >= 1) << "sinkhorn_iters must be >= 1, got " << sinkhorn_iters;
    CHECK_HOST(
        residual_out.data_ptr() != residual.data_ptr() && residual_out.data_ptr() != x.data_ptr() &&
        y_bf16.data_ptr() != residual.data_ptr() && y_bf16.data_ptr() != x.data_ptr() &&
        y_bf16.data_ptr() != residual_out.data_ptr())
        << "outputs must not alias inputs or each other";

    uint8_t* y_fp8_ptr = nullptr;
    uint8_t* y_sf_ptr = nullptr;
    if constexpr (kQuant) {
      CHECK_HOST(y_fp8.has_value() && y_sf.has_value()) << "kQuant requires y_fp8 and y_sf";
      const int64_t padded_rows = (rows + 127) / 128 * 128;
      TensorMatcher({m, 5120})  //
          .with_dtype<fp8_e4m3_t>()
          .with_device(dev)
          .ensure_alignment(8)
          .verify(y_fp8.value());
      TensorMatcher({padded_rows * 160})  //
          .with_dtype<uint8_t>()
          .with_device(dev)
          .verify(y_sf.value());
      y_fp8_ptr = static_cast<uint8_t*>(y_fp8.value().data_ptr());
      y_sf_ptr = static_cast<uint8_t*>(y_sf.value().data_ptr());
    }

    if (rows == 0) return;

    const MhcMegaSm120Params params{
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(pre.data_ptr()),
        static_cast<const float*>(post.data_ptr()),
        static_cast<const float*>(comb.data_ptr()),
        static_cast<const float*>(fn.data_ptr()),
        static_cast<const float*>(scale.data_ptr()),
        static_cast<const float*>(base.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        static_cast<bf16_t*>(residual_out.data_ptr()),
        static_cast<bf16_t*>(y_bf16.data_ptr()),
        static_cast<float*>(next_pre.data_ptr()),
        static_cast<float*>(next_post.data_ptr()),
        static_cast<float*>(next_comb.data_ptr()),
        y_fp8_ptr,
        y_sf_ptr,
        rows,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters};

    const uint32_t num_tiles = static_cast<uint32_t>(div_ceil(rows, static_cast<int64_t>(16)));
    const uint32_t num_sms = runtime::get_sm_count(dev.unwrap().device_id);
    const uint32_t grid =
        ctas_per_sm > 0 ? std::min(num_tiles, num_sms * static_cast<uint32_t>(ctas_per_sm)) : num_tiles;
    LaunchKernel(dim3(grid), 256, dev.unwrap())
        .enable_pdl(kUsePDL)(mhc_mega_sm120_kernel<kQuant, kUsePDL, true>, params);
  }

  static void run_closed_seam(
      tvm::ffi::TensorView residual,
      tvm::ffi::Optional<tvm::ffi::TensorView> pre,
      tvm::ffi::TensorView fn,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView base,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView y_bf16,
      tvm::ffi::TensorView next_pre,
      tvm::ffi::TensorView next_post,
      tvm::ffi::TensorView next_comb,
      tvm::ffi::Optional<tvm::ffi::TensorView> y_fp8,
      tvm::ffi::Optional<tvm::ffi::TensorView> y_sf,
      float rms_eps,
      float hc_eps,
      float norm_eps,
      int32_t sinkhorn_iters,
      int32_t ctas_per_sm) {
    using namespace host;
    auto m = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    TensorMatcher({m, 4, 5120})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(residual);
    TensorMatcher({m, 5120})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(y_bf16);
    TensorMatcher({m, 4})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(next_pre)
        .verify(next_post);
    TensorMatcher({m, 4, 4})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(next_comb);
    const float* pre_ptr = nullptr;
    if (pre.has_value()) {
      TensorMatcher({m, 4})  //
          .with_dtype<float>()
          .with_device(dev)
          .verify(pre.value());
      pre_ptr = static_cast<const float*>(pre.value().data_ptr());
    }
    TensorMatcher({24, 20480})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(fn);
    TensorMatcher({3})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(scale);
    TensorMatcher({24})  //
        .with_dtype<float>()
        .with_device(dev)
        .verify(base);
    TensorMatcher({5120})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(weight);

    const int64_t rows = m.unwrap();
    CHECK_HOST(sinkhorn_iters >= 1) << "sinkhorn_iters must be >= 1, got " << sinkhorn_iters;
    CHECK_HOST(y_bf16.data_ptr() != residual.data_ptr())
        << "y_bf16 must not alias residual";

    uint8_t* y_fp8_ptr = nullptr;
    uint8_t* y_sf_ptr = nullptr;
    if constexpr (kQuant) {
      CHECK_HOST(y_fp8.has_value() && y_sf.has_value()) << "kQuant requires y_fp8 and y_sf";
      const int64_t padded_rows = (rows + 127) / 128 * 128;
      TensorMatcher({m, 5120})  //
          .with_dtype<fp8_e4m3_t>()
          .with_device(dev)
          .ensure_alignment(8)
          .verify(y_fp8.value());
      TensorMatcher({padded_rows * 160})  //
          .with_dtype<uint8_t>()
          .with_device(dev)
          .verify(y_sf.value());
      y_fp8_ptr = static_cast<uint8_t*>(y_fp8.value().data_ptr());
      y_sf_ptr = static_cast<uint8_t*>(y_sf.value().data_ptr());
    }

    if (rows == 0) return;

    const MhcMegaSm120Params params{
        nullptr,
        static_cast<const bf16_t*>(residual.data_ptr()),
        pre_ptr,
        nullptr,
        nullptr,
        static_cast<const float*>(fn.data_ptr()),
        static_cast<const float*>(scale.data_ptr()),
        static_cast<const float*>(base.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        nullptr,
        static_cast<bf16_t*>(y_bf16.data_ptr()),
        static_cast<float*>(next_pre.data_ptr()),
        static_cast<float*>(next_post.data_ptr()),
        static_cast<float*>(next_comb.data_ptr()),
        y_fp8_ptr,
        y_sf_ptr,
        rows,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters};

    const uint32_t num_tiles = static_cast<uint32_t>(div_ceil(rows, static_cast<int64_t>(16)));
    const uint32_t num_sms = runtime::get_sm_count(dev.unwrap().device_id);
    const uint32_t grid =
        ctas_per_sm > 0 ? std::min(num_tiles, num_sms * static_cast<uint32_t>(ctas_per_sm)) : num_tiles;
    LaunchKernel(dim3(grid), 256, dev.unwrap())
        .enable_pdl(kUsePDL)(mhc_mega_sm120_kernel<kQuant, kUsePDL, false>, params);
  }
};

}  // namespace sglang
