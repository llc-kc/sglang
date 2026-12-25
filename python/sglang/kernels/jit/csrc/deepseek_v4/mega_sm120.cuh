#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.h>
#include <math_constants.h>
#include <sgl_kernel/utils.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <tvm/ffi/container/tensor.h>

namespace sglang::mega120 {

using BF = __nv_bfloat16;
using TV = tvm::ffi::TensorView;

struct Pages {
  const uint8_t* bytes;
  const int32_t* indices;
  const int32_t* lengths;
  int64_t stride;
  int page, width, index_stride, count;
  bool fp4, interleaved;
};

struct Params {
  const BF* query;
  const int32_t* positions;
  const float* table;
  const float* sink;
  Pages src[2];
  uint8_t* data;
  uint8_t* scales;
  int rows, heads, table_rows;
  float log2_scale;
};

__device__ __forceinline__ unsigned pair_bits(float x, float y) {
  return unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(x))) |
         (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(y))) << 16);
}

__device__ __forceinline__ float e4m3(uint8_t x) {
  __nv_fp8_e4m3 v;
  v.__x = x;
  return float(v);
}

__device__ __forceinline__ float e2m1(unsigned code) {
  // Exponent bias 1, subnormals 0 and 0.5. Low nibble holds the even lane.
  int mag = code & 7;
  float x = mag < 2 ? 0.5f * mag : __uint_as_float((126u + (mag >> 1)) << 23 | ((mag & 1) << 22));
  return code & 8 ? -x : x;
}

__device__ __forceinline__ unsigned read_pair(const Pages& p, int id, int d) {
  if (id < 0) return 0;
  const int slot = id % p.page;
  const auto* base = p.bytes + int64_t(id / p.page) * p.stride;
  const int payload = p.fp4 ? 256 : 512;
  const int sf = p.fp4 ? 32 : 16;
  const auto* data = base + slot * (p.interleaved ? payload + sf : payload);
  const auto* scales = p.interleaved ? data + payload : base + p.page * payload + slot * sf;
  if (p.fp4) {
    const unsigned packed = data[d >> 1];
    const float s = e4m3(scales[d >> 4]);
    return pair_bits(e2m1(packed) * s, e2m1(packed >> 4) * s);
  }
  const float s = __uint_as_float(unsigned(scales[d >> 5]) << 23);
  return pair_bits(e4m3(data[d]) * s, e4m3(data[d + 1]) * s);
}

// A is row major, B column major. Each lane owns two neighboring columns
// of rows lane/4 and lane/4 + 8. Both products accumulate in FP32.
__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned column(const unsigned kv[][33], int k, int n) {
  const unsigned shift = (n & 1) * 16;
  return ((kv[k][n / 2] >> shift) & 65535u) | ((kv[k + 1][n / 2] >> shift) << 16);
}

// One CTA per query and 16 heads. Eight warps split the 512 channels.
// Keeping V and the running output local to their warp avoids inter-warp
// traffic on the 512-wide output. Only QK partials and P cross warps.
__global__ __launch_bounds__(256) void attention(const __grid_constant__ Params p) {
  const int t = threadIdx.x, w = t / 32, lane = t % 32;
  const int r = lane / 4, j = lane % 4, row = blockIdx.x, h0 = blockIdx.y * 16;
  const int head = h0 + t / 16, col = t % 16;
  const int pos = p.positions[row];
  const float* table = p.table + int64_t(pos >= 0 && pos < p.table_rows ? pos : 0) * 64;
  union Scratch {
    unsigned kv[8][16][33];
    float output[8][16][64];
  };
  __shared__ Scratch scratch;
  __shared__ float partial[8][256], alpha[16], inv[16];
  __shared__ unsigned prob[16][8];
  __shared__ int ids[16];
  auto& kv = scratch.kv[w];
  unsigned q[4][4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int h = h0 + r + (i & 1) * 8;
      int d = w * 64 + k * 16 + (i / 2) * 8 + j * 2;
      unsigned v = 0;
      if (h < p.heads) {
        const BF* a = p.query + (int64_t(row) * p.heads + h) * 512 + d;
        v = *reinterpret_cast<const unsigned*>(a);
        if (w == 7) {
          int f = (d - 448) / 2;
          float x = float(a[0]), y = float(a[1]), c = table[f], s = table[32 + f];
          v = pair_bits(x * c - y * s, x * s + y * c);
        }
      }
      q[k][i] = v;
    }
  }

  float acc[8][4] = {};
  float sink = head < p.heads ? p.sink[head] * 1.44269504089f : 0.f;
  float m = fmaxf(-1.e30f, sink), sum = exp2f(sink - m);
  for (int source = 0; source < 2; ++source) {
    const Pages& src = p.src[source];
    int len = min(src.width, src.lengths[row]);
    for (int start = 0; start < len; start += 16) {
      if (t < 16) {
        int id = start + t < len ? src.indices[int64_t(row) * src.index_stride + start + t] : -1;
        ids[t] = id >= 0 && id / src.page < src.count ? id : -1;
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 16; ++i)
        kv[i][lane] = read_pair(src, ids[i], w * 64 + lane * 2);
      __syncwarp();
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        float z[4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k)
          mma(z, q[k], kv[n * 8 + r][k * 8 + j], kv[n * 8 + r][k * 8 + j + 4]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          partial[w][(r + 8 * (i / 2)) * 16 + n * 8 + 2 * j + i % 2] = z[i];
      }
      __syncthreads();
      float score = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) score += partial[i][t];
      score = ids[col] < 0 ? -CUDART_INF_F : score * p.log2_scale;
      float next = fmaxf(m, score);
#pragma unroll
      for (int i = 8; i; i >>= 1) next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, i, 16));
      float a = exp2f(m - next), b = exp2f(score - next);
      float odd = __shfl_xor_sync(0xffffffff, b, 1);
      if (!(col & 1)) prob[t / 16][col / 2] = pair_bits(b, odd);
      if (!col) alpha[t / 16] = a;
#pragma unroll
      for (int i = 8; i; i >>= 1) b += __shfl_xor_sync(0xffffffff, b, i, 16);
      sum = sum * a + b;
      m = next;
      __syncthreads();
      unsigned pa[4] = {prob[r][j], prob[r + 8][j], prob[r][j + 4], prob[r + 8][j + 4]};
#pragma unroll
      for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] *= alpha[r + (i / 2) * 8];
        mma(acc[n], pa, column(kv, j * 2, n * 8 + r), column(kv, j * 2 + 8, n * 8 + r));
      }
      __syncthreads();
    }
  }
  if (!col) inv[t / 16] = sum > 0.f ? 1.f / sum : 0.f;
  __syncthreads();
#pragma unroll
  for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int h = r + 8 * (i / 2);
      scratch.output[w][h][n * 8 + 2 * j + i % 2] = acc[n][i] * inv[h];
    }
  }
  __syncwarp();
  // One half warp per MXFP8 block. Inverse RoPE and cast happen before
  // the only global output write. Scales use CUTLASS 128x4 swizzling.
  for (int h = 0; h < 16 && h0 + h < p.heads; ++h) {
    float x = scratch.output[w][h][lane * 2], y = scratch.output[w][h][lane * 2 + 1];
    if (w == 7) {
      float c = table[lane], s = table[lane + 32];
      float tmp = x * c + y * s;
      y = y * c - x * s;
      x = tmp;
    }
    float peak = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
    for (int i = 8; i; i >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i, 16));
    unsigned bits = __float_as_uint(peak * (1.f / 448.f));
    unsigned e = bits ? min(254u, max(1u, (bits + 0x7fffffu) >> 23)) : 127u;
    float scale = __uint_as_float((254u - e) << 23);
    int g = (h0 + h) / 8, d = (h % 8) * 512 + w * 64 + lane * 2;
    const int64_t off = (int64_t(g) * p.rows + row) * 4096 + d;
    *reinterpret_cast<uint16_t*>(p.data + off) =
        __nv_cvt_float2_to_fp8x2(make_float2(x * scale, y * scale), __NV_SATFINITE, __NV_E4M3);
    if (!(lane & 15)) {
      int block = d / 32;
      int tile = g * ((p.rows + 127) / 128) + row / 128;
      p.scales[tile * 16384 + (block / 4) * 512 + (row % 32) * 16 + ((row / 32) % 4) * 4 + block % 4] = e;
    }
  }
}

inline void run(TV q, TV pos, TV table, TV sink, TV main, TV si, TV sl, TV extra, TV ei, TV el,
                TV out, TV scales, double scale, bool interleaved, bool has_extra) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  auto rows = SymbolicSize{"rows"};
  auto heads = SymbolicSize{"heads"};
  TensorMatcher({rows, heads, 512}).with_dtype<bf16_t>().with_device(dev).verify(q);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(dev).verify(pos);
  TensorMatcher({-1, 64}).with_dtype<float>().with_device(dev).verify(table);
  TensorMatcher({heads}).with_dtype<float>().with_device(dev).verify(sink);
  const int64_t m = rows.unwrap(), h = heads.unwrap();
  RuntimeCheck(h > 0 && h % 8 == 0 && table.size(0) > 0, "Invalid MegaAttention dimensions");
  TensorMatcher({h / 8, m, 4096}).with_dtype<uint8_t>().with_device(dev).verify(out);
  TensorMatcher({h / 8 * ((m + 127) / 128) * 16384}).with_dtype<uint8_t>().with_device(dev).verify(scales);
  auto pages = [&](TV cache, TV index, TV lengths) {
    TensorMatcher({-1, -1, 1, -1}).with_strides({-1, -1, -1, 1}).with_dtype<uint8_t>().with_device(dev).verify(cache);
    TensorMatcher({m, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(dev).verify(index);
    TensorMatcher({m}).with_dtype<int32_t>().with_device(dev).verify(lengths);
    const int64_t b = cache.size(3);
    RuntimeCheck((b == 528 || b == 288) && cache.size(1) > 0 &&
                 cache.stride(0) >= cache.size(1) * b, "Invalid V4.1 page");
    return Pages{static_cast<const uint8_t*>(cache.data_ptr()), static_cast<const int32_t*>(index.data_ptr()),
                 static_cast<const int32_t*>(lengths.data_ptr()), cache.stride(0), int(cache.size(1)),
                 int(index.size(1)), int(index.stride(0)), int(cache.size(0)), b == 288, interleaved};
  };
  Pages swa = pages(main, si, sl), compressed = has_extra ? pages(extra, ei, el) : swa;
  if (!has_extra) compressed.width = 0;
  if (!m) return;
  Params p{static_cast<const BF*>(q.data_ptr()), static_cast<const int32_t*>(pos.data_ptr()),
           static_cast<const float*>(table.data_ptr()), static_cast<const float*>(sink.data_ptr()),
           {swa, compressed}, static_cast<uint8_t*>(out.data_ptr()), static_cast<uint8_t*>(scales.data_ptr()),
           int(m), int(h), int(table.size(0)), float(scale * 1.4426950408889634)};
  LaunchKernel(dim3(m, (h + 15) / 16), 256, dev.unwrap())(attention, p);
}

}  // namespace sglang::mega120
