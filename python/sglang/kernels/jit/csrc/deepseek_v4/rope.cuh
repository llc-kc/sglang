#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

using DType = bf16_t;
constexpr int64_t kRopeDim = 64;
constexpr uint32_t kBlockSize = 128;
constexpr uint32_t kNumWarps = kBlockSize / device::kWarpThreads;

struct FusedQKRopeParams {
  void* __restrict__ q;
  void* __restrict__ k;
  const float* __restrict__ freqs_cis;
  const void* __restrict__ positions;
  int64_t q_stride_batch;
  int64_t k_stride_batch;
  int64_t q_stride_head;
  int64_t k_stride_head;
  uint32_t num_q_heads;
  uint32_t num_k_heads;
  uint32_t batch_size;
};

template <bool kUsePDL, bool kInverse, typename IndexType>
__global__ __launch_bounds__(kBlockSize, 16)  //
    void deepseek_rope_kernel(const __grid_constant__ FusedQKRopeParams param) {
  using namespace device;
  using DType2 = packed_t<DType>;

  const auto warp_id = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto global_warp_id = blockIdx.x * kNumWarps + warp_id;

  const auto& [
    q, k, freqs_cis, positions, //
    q_stride_batch, k_stride_batch, q_stride_head, k_stride_head, //
    num_q_heads, num_k_heads, batch_size
  ] = param;

  const auto num_total_heads = num_q_heads + num_k_heads;
  const auto head_id = global_warp_id % num_total_heads;
  const auto batch_id = global_warp_id / num_total_heads;
  if (batch_id >= batch_size) return;

  const auto position = static_cast<const IndexType*>(positions)[batch_id];
  const auto is_q = head_id < num_q_heads;
  const auto local_head = is_q ? head_id : (head_id - num_q_heads);
  const auto stride_batch = is_q ? q_stride_batch : k_stride_batch;
  const auto stride_head = is_q ? q_stride_head : k_stride_head;
  const auto base_ptr = is_q ? q : k;
  const auto input = static_cast<DType2*>(pointer::offset(base_ptr, batch_id * stride_batch, local_head * stride_head));

  const auto freq_ptr = reinterpret_cast<const fp32x2_t*>(freqs_cis + position * kRopeDim);
  const auto [f_real, f_imag] = freq_ptr[lane_id];
  PDLWaitPrimary<kUsePDL>();

  const auto data = input[lane_id];
  const auto [x_real, x_imag] = cast<fp32x2_t>(data);
  fp32x2_t output;
  if constexpr (kInverse) {
    // (a + bi) * (c - di) = (ac + bd) + (bc - ad)i
    output = {
        x_real * f_real + x_imag * f_imag,
        x_imag * f_real - x_real * f_imag,
    };
  } else {
    // (a + bi) * (c + di) = (ac - bd) + (ad + bc)i
    output = {
        x_real * f_real - x_imag * f_imag,
        x_real * f_imag + x_imag * f_real,
    };
  }
  input[lane_id] = cast<DType2>(output);

  PDLTriggerSecondary<kUsePDL>();
}

// Token-parallel 128-bit vectorized Q-only RoPE: 1 CTA (256 threads) per token.
// Each group of 8 lanes handles one 64-dim head (8 x 16B = 128B coalesced line);
// 256 threads cover 32 heads per iteration (64 heads in 2 iterations), loading
// freqs_cis[position] once per token instead of once per head and avoiding
// per-warp integer div/mod.
template <bool kUsePDL, bool kInverse, typename IndexType>
__global__ __launch_bounds__(256, 4) void deepseek_q_rope_vec_kernel(
    const __grid_constant__ FusedQKRopeParams param) {
  using namespace device;
  using Vec = AlignedVector<bf16x2_t, 4>;

  const uint32_t batch_id = blockIdx.x;
  const uint32_t sub = threadIdx.x & 7u;        // 0..7 -> 4 complex pairs (8 bf16)
  const uint32_t head_lane = threadIdx.x >> 3;  // 0..31 -> head offset within CTA

  const auto position = static_cast<const IndexType*>(param.positions)[batch_id];
  const auto* freq_ptr = reinterpret_cast<const fp32x2_t*>(param.freqs_cis + position * kRopeDim) + sub * 4u;
  fp32x2_t f[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[i] = __ldg(freq_ptr + i);
  }

  auto* q_row = static_cast<uint8_t*>(pointer::offset(param.q, batch_id * param.q_stride_batch));
  const uint32_t num_heads = param.num_q_heads;
  const int64_t head_stride = param.q_stride_head;

  PDLWaitPrimary<kUsePDL>();

  for (uint32_t h = head_lane; h < num_heads; h += 32u) {
    auto* hp = reinterpret_cast<bf16x2_t*>(q_row + h * head_stride) + sub * 4u;
    Vec v;
    *reinterpret_cast<uint4*>(&v) = *reinterpret_cast<const uint4*>(hp);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto [x_real, x_imag] = cast<fp32x2_t>(v[i]);
      fp32x2_t output;
      if constexpr (kInverse) {
        output = {
            x_real * f[i].x + x_imag * f[i].y,
            x_imag * f[i].x - x_real * f[i].y,
        };
      } else {
        output = {
            x_real * f[i].x - x_imag * f[i].y,
            x_real * f[i].y + x_imag * f[i].x,
        };
      }
      v[i] = cast<bf16x2_t>(output);
    }
    *reinterpret_cast<uint4*>(hp) = *reinterpret_cast<const uint4*>(&v);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct FusedQKRopeKernel {
  // 4 kernel variants: {forward, inverse} x {int32, int64}
  static constexpr auto kernel_fwd_i32 = deepseek_rope_kernel<kUsePDL, false, int32_t>;
  static constexpr auto kernel_fwd_i64 = deepseek_rope_kernel<kUsePDL, false, int64_t>;
  static constexpr auto kernel_inv_i32 = deepseek_rope_kernel<kUsePDL, true, int32_t>;
  static constexpr auto kernel_inv_i64 = deepseek_rope_kernel<kUsePDL, true, int64_t>;
  static constexpr auto vec_fwd_i32 = deepseek_q_rope_vec_kernel<kUsePDL, false, int32_t>;
  static constexpr auto vec_fwd_i64 = deepseek_q_rope_vec_kernel<kUsePDL, false, int64_t>;
  static constexpr auto vec_inv_i32 = deepseek_q_rope_vec_kernel<kUsePDL, true, int32_t>;
  static constexpr auto vec_inv_i64 = deepseek_q_rope_vec_kernel<kUsePDL, true, int64_t>;

  static void forward(
      const tvm::ffi::TensorView q,
      const tvm::ffi::Optional<tvm::ffi::TensorView> k,
      const tvm::ffi::TensorView freqs_cis,
      const tvm::ffi::TensorView positions,
      bool inverse) {
    using namespace host;

    auto B = SymbolicSize{"batch_size"};
    auto Q = SymbolicSize{"num_q_heads"};
    auto K = SymbolicSize{"num_k_heads"};
    constexpr auto D = kRopeDim;
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, Q, D})  //
        .with_strides({-1, -1, 1})
        .with_dtype<DType>()
        .with_device(device_)
        .verify(q);
    if (k.has_value()) {
      TensorMatcher({B, K, D})  //
          .with_strides({-1, -1, 1})
          .with_dtype<DType>()
          .with_device(device_)
          .verify(k.value());
    } else {
      K.set_value(0);
    }
    TensorMatcher({-1, D})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(freqs_cis);

    auto pos_dtype = SymbolicDType{};
    TensorMatcher({B})  //
        .with_dtype<int32_t, int64_t>(pos_dtype)
        .with_device(device_)
        .verify(positions);
    const bool pos_i32 = pos_dtype.is_type<int32_t>();

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    if (batch_size == 0) return;

    const auto num_q_heads = static_cast<uint32_t>(Q.unwrap());
    const auto num_k_heads = static_cast<uint32_t>(K.unwrap());
    const auto num_total_heads = num_q_heads + num_k_heads;
    const auto total_warps = batch_size * num_total_heads;
    const auto num_blocks = div_ceil(total_warps, kNumWarps);

    const auto elem_size = static_cast<int64_t>(sizeof(DType));
    const auto params = FusedQKRopeParams{
        .q = q.data_ptr(),
        .k = k ? k.value().data_ptr() : nullptr,
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .positions = positions.data_ptr(),
        .q_stride_batch = q.stride(0) * elem_size,
        .k_stride_batch = k ? k.value().stride(0) * elem_size : 0,
        .q_stride_head = q.stride(1) * elem_size,
        .k_stride_head = k ? k.value().stride(1) * elem_size : 0,
        .num_q_heads = num_q_heads,
        .num_k_heads = num_k_heads,
        .batch_size = batch_size,
    };

    const bool use_vec_q =
        num_k_heads == 0 && num_q_heads >= 16 &&
        (reinterpret_cast<uintptr_t>(params.q) & 15u) == 0 &&
        (params.q_stride_head & 15) == 0 &&
        (params.q_stride_batch & 15) == 0;
    if (use_vec_q) {
      using VecKernelType = decltype(vec_fwd_i32);
      const VecKernelType vkernel =
          inverse ? (pos_i32 ? vec_inv_i32 : vec_inv_i64) : (pos_i32 ? vec_fwd_i32 : vec_fwd_i64);
      LaunchKernel(batch_size, 256u, device_.unwrap())  //
          .enable_pdl(kUsePDL)(vkernel, params);
      return;
    }

    // dispatch: {inverse} x {pos_i32}
    using KernelType = decltype(kernel_fwd_i32);
    const KernelType kernel =
        inverse ? (pos_i32 ? kernel_inv_i32 : kernel_inv_i64) : (pos_i32 ? kernel_fwd_i32 : kernel_fwd_i64);
    LaunchKernel(num_blocks, kBlockSize, device_.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
