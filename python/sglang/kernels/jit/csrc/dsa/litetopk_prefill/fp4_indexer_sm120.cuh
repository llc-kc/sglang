// fp4 (MX e2m1) DSA prefill indexer with sampled-threshold candidate filtering (SM120).
//
// Scores every visible key of each query row using SM120 warp-level block-scaled
// mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64 (following
// DeepGEMM's sm120_fp4_mqa_logits thread/scale mapping for exact score parity),
// rounds head-reduced scores to nearest-even bf16, and writes only keys at or
// above a per-row sampled threshold into a compact candidate slab for
// topk_candidates_bf16. Short-row blocks (max_len <= 6144) store every score
// directly in key order without sampling.
//
// Design choices for SM120 (99 KB SMEM, 65536 regs/SM):
// - BLOCK_Q = 128 / kNumHeads (4 rows at 32 heads, 2 rows at 64 heads) keeps B
//   fragments in registers across the entire KV loop (eliminating inner-loop
//   ldmatrix.x2 SMEM traffic) while reading head weights from SMEM for zero
//   register spills.
// - Phase-1 sample scores are staged in the row's L2-resident cand_scores slab
//   (overwritten in Phase 2), saving 16-32 KB SMEM and allowing up to 4096
//   samples/row (matching SM100 strides up to 1M context) with 6 KV TMA stages.
#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang {

namespace device::fp4_indexer_sm120 {

namespace ptx {

template <uint32_t kNumRegs>
SGL_DEVICE void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kNumRegs));
}
template <uint32_t kNumRegs>
SGL_DEVICE void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kNumRegs));
}

SGL_DEVICE void ldmatrix_x4(uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
               : "r"(smem_addr)
               : "memory");
}

SGL_DEVICE void ldmatrix_x2(uint32_t& d0, uint32_t& d1, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(d0), "=r"(d1)
               : "r"(smem_addr)
               : "memory");
}

SGL_DEVICE void mma_mxf4_m16n8k64(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint16_t sfa, uint16_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]),
        "r"(a[1]),
        "r"(a[2]),
        "r"(a[3]),
        "r"(b[0]),
        "r"(b[1]),
        "r"(static_cast<uint32_t>(sfa)),
        "n"(static_cast<uint16_t>(0)),
        "n"(static_cast<uint16_t>(0)),
        "r"(static_cast<uint32_t>(sfb)),
        "n"(static_cast<uint16_t>(0)),
        "n"(static_cast<uint16_t>(0)));
#endif
}

}  // namespace ptx

// 64B TMA swizzle (Swizzle<2, 4, 3>) for 64-byte rows aligned to 1024 B:
// row bits [1..2] XOR into 16B chunk bits [4..5].
SGL_DEVICE uint32_t swizzle64_offset(uint32_t row, uint32_t col_byte) {
  return (row << 6) + (col_byte ^ (((row >> 1) & 3u) << 4));
}

SGL_DEVICE uint16_t extract_sf_pair(uint32_t packed, uint32_t first_byte_idx) {
  return static_cast<uint16_t>((packed >> (first_byte_idx * 8u)) & 0xFFFFu);
}

SGL_DEVICE uint32_t bf16_code(uint32_t h) {
  return h ^ ((h & 0x8000u) ? 0xFFFFu : 0x8000u);
}

SGL_DEVICE float code_to_bf16_float(uint32_t code) {
  const uint32_t h = code ^ ((code & 0x8000u) ? 0x8000u : 0xFFFFu);
  return __uint_as_float(h << 16);
}

SGL_DEVICE uint16_t float_to_bf16_bits(float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return __bfloat16_as_ushort(b);
}

template <typename WeightT>
SGL_DEVICE float load_weight_f32(const WeightT* ptr, uint32_t idx) {
  if constexpr (std::is_same_v<WeightT, fp32_t>) {
    return ptr[idx];
  } else {
    return __bfloat162float(ptr[idx]);
  }
}

struct Fp4IndexerSm120Params {
  CUtensorMap tmap_q;        // q_fp4 as [rows * heads, 64] u8, 64B swizzle, 128 rows/box
  CUtensorMap tmap_q_sf;     // q_sf as [rows, heads] i32, BLOCK_Q rows/box
  CUtensorMap tmap_weights;  // weights as [rows, heads] WeightT, BLOCK_Q rows/box
  CUtensorMap tmap_kv;       // kv_fp4 as [keys, 64] u8, 64B swizzle, 128 rows/box
  CUtensorMap tmap_sf_kv;    // kv_sf as [1, keys] i32, 128 keys/box
  CUtensorMap tmap_kv_strided[6];
  const int32_t* __restrict__ kv_sf;
  const int32_t* __restrict__ ks;
  const int32_t* __restrict__ ke;
  uint16_t* __restrict__ cand_scores;
  int32_t* __restrict__ cand_indices;
  int32_t* __restrict__ cand_count;
  int32_t* __restrict__ cand_overflow;
  float* __restrict__ row_thresholds;
  int32_t* __restrict__ row_samples;
  uint32_t num_rows;
  uint32_t num_kv;
  uint32_t sample_limit[6];
  uint32_t topk;
  uint32_t* __restrict__ sched;
};

template <typename WeightT, uint32_t kNumHeads, uint32_t kNumKVStages>
struct Fp4IndexerSm120Impl {
  static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
  static_assert(kNumHeads == 32 || kNumHeads == 64);
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kKeyBytes = kHeadDim / 2;  // 64 B packed e2m1
  static constexpr uint32_t MMA_M = 16;
  static constexpr uint32_t MMA_N = 8;
  static constexpr uint32_t MMA_K = 64;
  static constexpr uint32_t kKSteps = kHeadDim / MMA_K;  // 2
  static constexpr uint32_t kNTilesPerQ = kNumHeads / MMA_N;
  static constexpr uint32_t kNumMathWarps = 8;
  static constexpr uint32_t kNumMathThreads = kNumMathWarps * 32;  // 256
  static constexpr uint32_t kNumLoadThreads = 128;                 // 1 warpgroup for setmaxnreg
  static constexpr uint32_t kNumThreads = kNumMathThreads + kNumLoadThreads;  // 384
  static constexpr uint32_t kTileKeys = kNumMathWarps * MMA_M;     // 128 keys per KV tile
  static constexpr uint32_t kTileBytes = kTileKeys * kKeyBytes;    // 8192 B
  static constexpr uint32_t kQRows = 128;
  static constexpr uint32_t kQBytes = kQRows * kKeyBytes;          // 8192 B
  static constexpr uint32_t kNumQStages = 2;
  static constexpr uint32_t kSampleTilesMax = 32;                  // 4096 samples/row (staged in L2 cand_scores)
  static constexpr uint32_t kMaxSamples = kSampleTilesMax * kTileKeys;
  static constexpr uint32_t kCap = 12288;
  static constexpr uint32_t kDenseLen = 6144;
  static constexpr uint32_t kShortSampleSpan = 65536;
  static_assert(kDenseLen <= kCap && kMaxSamples <= kCap);
  static constexpr uint32_t kMathRegs = 200;
  static constexpr uint32_t kLoadRegs = 40;
  static_assert(kNumMathThreads * kMathRegs + kNumLoadThreads * kLoadRegs <= 65536);

  static constexpr uint32_t kSchedDepth = 4;
  static constexpr uint32_t kSchedEnd = 0xFFFFFFFFu;
  static constexpr uint32_t kSchedConsumers = kNumMathWarps;
  enum Barrier { BAR_MATH = 1 };

  static constexpr uint32_t sample_stride(uint32_t m) {
    // Match SM100 odd sample strides: 33 up to 49152 keys, then 65/101/129/193/257 up to 1M keys.
    return m == 0 ? 33u : m == 1 ? 65u : m == 2 ? 101u : m == 3 ? 129u : m == 4 ? 193u : 257u;
  }

  struct alignas(16) BlockPlan {
    uint32_t kv_base;
    uint32_t span;
    uint32_t num_tiles;
    uint32_t num_samples;
    uint32_t sample_stride;
    uint32_t sample_base;
    uint32_t sample_map;
    uint32_t sample_limit;
    uint32_t start[BLOCK_Q];
    uint32_t len[BLOCK_Q];
    bool dense;
  };

  struct Smem {
    alignas(1024) uint8_t kv[kNumKVStages][kTileBytes];
    alignas(1024) uint8_t q[kNumQStages][kQBytes];
    alignas(128) uint32_t sf_kv[kNumKVStages][kTileKeys];
    alignas(128) uint32_t sf_q[kNumQStages][kQRows];
    alignas(128) WeightT weights[kNumQStages][kQRows];
    alignas(16) uint32_t hist[BLOCK_Q][256];
    alignas(16) float thr_vals[BLOCK_Q];
    alignas(16) uint32_t sample_counts[BLOCK_Q];
    alignas(16) uint32_t row_count[BLOCK_Q];
    uint32_t sched_ids[kSchedDepth];
    BlockPlan sched_plans[kSchedDepth];
    uint64_t sched_full[kSchedDepth], sched_empty[kSchedDepth];
    uint64_t full_q[kNumQStages], empty_q[kNumQStages];
    uint64_t full_kv[kNumKVStages], empty_kv[kNumKVStages];
  };
  static constexpr uint32_t kSmemBytes = sizeof(Smem);
  static_assert(kSmemBytes <= 101376, "SM120 shared memory exceeds the 99 KB opt-in limit");

  template <uint32_t kNumStages>
  struct Ring {
    uint32_t stage = 0, phase = 0;
    SGL_DEVICE void advance() {
      stage += 1;
      if (stage >= kNumStages) {
        stage = 0;
        phase ^= 1u;
      }
    }
  };

  SGL_DEVICE static uint32_t sample_key(const BlockPlan& plan, uint32_t i) {
    return plan.sample_base + i * plan.sample_stride;
  }

  SGL_DEVICE static BlockPlan make_block_plan(const Fp4IndexerSm120Params& p, uint32_t block_idx) {
    BlockPlan plan;
    uint32_t lo = 0xFFFFFFFFu, hi = 0, max_len = 0;
#pragma unroll
    for (uint32_t i = 0; i < BLOCK_Q; ++i) {
      const uint32_t row = block_idx * BLOCK_Q + i;
      uint32_t s = 0, e = 0;
      if (row < p.num_rows) {
        s = static_cast<uint32_t>(__ldg(p.ks + row));
        e = max(static_cast<uint32_t>(__ldg(p.ke + row)), s);
      }
      plan.start[i] = s;
      plan.len[i] = e - s;
      lo = min(lo, s);
      hi = max(hi, e);
      max_len = max(max_len, e - s);
    }
    plan.kv_base = lo & ~3u;
    plan.span = hi > plan.kv_base ? hi - plan.kv_base : 0u;
    plan.num_tiles = host::div_ceil(plan.span, kTileKeys);
    plan.num_samples = 0;
    plan.sample_stride = 0;
    plan.sample_base = 0;
    plan.sample_map = 0;
    plan.sample_limit = 0;
    plan.dense = max_len <= kDenseLen;
    if (!plan.dense) {
      uint32_t m = 0;
      if (plan.span > kShortSampleSpan) {
        m = 1;
        while (m < 5 && host::div_ceil(plan.span, sample_stride(m)) > kMaxSamples) {
          ++m;
        }
      }
      plan.sample_stride = sample_stride(m);
      plan.sample_map = m;
      plan.sample_limit = p.sample_limit[m];
      plan.sample_base = plan.kv_base + ((block_idx * 2654435761u) >> 8) % plan.sample_stride;
      const uint32_t n = plan.sample_base < hi ? host::div_ceil(hi - plan.sample_base, plan.sample_stride) : 1u;
      plan.num_samples = min(host::div_ceil(n, kTileKeys), kSampleTilesMax);
    }
    return plan;
  }

  SGL_DEVICE static uint32_t sched_peek(Smem& smem, uint32_t k) {
    device::ptx::mbar_wait_parity_suspend(&smem.sched_full[k % kSchedDepth], (k / kSchedDepth) & 1u);
    return smem.sched_ids[k % kSchedDepth];
  }

  SGL_DEVICE static uint32_t take_block(Smem& smem, uint32_t k, uint32_t lane_id, BlockPlan& plan) {
    const uint32_t b = sched_peek(smem, k);
    if (b != kSchedEnd) plan = smem.sched_plans[k % kSchedDepth];
    __syncwarp();
    if (lane_id == 0) device::ptx::mbar_arrive(&smem.sched_empty[k % kSchedDepth]);
    return b;
  }

  struct BlockProducer {
    uint32_t* sched = nullptr;
    uint32_t published = 0;
    bool forward = false;
    bool ended = false;

    SGL_DEVICE void init(const Fp4IndexerSm120Params& params, uint32_t num_blocks) {
      sched = params.sched;
      forward = make_block_plan(params, 0).num_tiles > make_block_plan(params, num_blocks - 1).num_tiles;
    }

    SGL_DEVICE uint32_t block_at(uint32_t i, uint32_t num_blocks) const {
      return forward ? i : num_blocks - 1 - i;
    }

    SGL_DEVICE void publish_to(
        const Fp4IndexerSm120Params& params, Smem& smem, uint32_t j, uint32_t lane_id, uint32_t num_blocks) {
      for (; !ended && published <= j; ++published) {
        const uint32_t s = published % kSchedDepth;
        device::ptx::mbar_wait_parity_suspend(&smem.sched_empty[s], ((published / kSchedDepth) & 1u) ^ 1u);
        uint32_t b = kSchedEnd;
        if (lane_id == 0) {
          const uint32_t i = published == 0 ? blockIdx.x : gridDim.x + atomicAdd(sched, 1u);
          if (i < num_blocks) {
            b = block_at(i, num_blocks);
            smem.sched_plans[s] = make_block_plan(params, b);
          }
          smem.sched_ids[s] = b;
          device::ptx::mbar_arrive(&smem.sched_full[s]);
        }
        ended = __shfl_sync(device::warp::kFullMask, b, 0) == kSchedEnd;
      }
    }
  };

  SGL_DEVICE static bool
  find_rank_bin(const uint32_t* hist, uint32_t rank, uint32_t lane_id, uint32_t& bin, uint32_t& rank_in_bin) {
    device::AlignedVector<uint32_t, 4> lo, hi;
    lo.load(hist + 8 * lane_id);
    hi.load(hist + 8 * lane_id + 4);
    uint32_t count[8];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      count[i] = lo[i];
      count[i + 4] = hi[i];
    }
    uint32_t local = 0;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      local += count[i];
    }
    uint32_t above = local;
#pragma unroll
    for (uint32_t offset = 1; offset < device::kWarpThreads; offset <<= 1) {
      const auto t = __shfl_down_sync(device::warp::kFullMask, above, offset);
      if (lane_id + offset < device::kWarpThreads) above += t;
    }
    const uint32_t total = __shfl_sync(device::warp::kFullMask, above, 0);
    above -= local;
    if (rank > total || rank == 0) return false;
    const bool found = above < rank && rank <= above + local;
    uint32_t found_bin = 0, found_rank = 0;
    uint32_t c = above;
#pragma unroll
    for (int32_t j = 7; j >= 0; --j) {
      const uint32_t next = c + count[j];
      if (c < rank && rank <= next) {
        found_bin = 8 * lane_id + j;
        found_rank = rank - c;
      }
      c = next;
    }
    const uint32_t src = __ffs(__ballot_sync(device::warp::kFullMask, found)) - 1;
    bin = __shfl_sync(device::warp::kFullMask, found_bin, src);
    rank_in_bin = __shfl_sync(device::warp::kFullMask, found_rank, src);
    return true;
  }

  SGL_DEVICE static void run(const Fp4IndexerSm120Params& params, Smem& smem) {
    const uint32_t warp_id = __shfl_sync(device::warp::kFullMask, threadIdx.x / 32u, 0);
    const uint32_t lane_id = device::warp::get_lane_id();
    const uint32_t num_blocks = host::div_ceil(params.num_rows, BLOCK_Q);
    constexpr uint32_t WARP_LOAD = kNumMathWarps;

    if (warp_id == 0) {
      if (lane_id < kNumQStages) {
        device::ptx::mbar_init(&smem.full_q[lane_id], 1);
        device::ptx::mbar_init(&smem.empty_q[lane_id], kNumMathWarps);
      }
      if (lane_id < kNumKVStages) {
        device::ptx::mbar_init(&smem.full_kv[lane_id], 1);
        device::ptx::mbar_init(&smem.empty_kv[lane_id], kNumMathWarps);
      }
      if (lane_id < kSchedDepth) {
        device::ptx::mbar_init(&smem.sched_full[lane_id], 1);
        device::ptx::mbar_init(&smem.sched_empty[lane_id], kSchedConsumers);
      }
      for (uint32_t i = lane_id; i < sizeof(smem.hist) / sizeof(uint32_t); i += 32u) {
        (&smem.hist[0][0])[i] = 0;
      }
      device::ptx::fence_barrier_init();
    } else if (warp_id == 1 && lane_id == 0) {
      device::ptx::prefetch_tensormap(&params.tmap_q);
      device::ptx::prefetch_tensormap(&params.tmap_q_sf);
      device::ptx::prefetch_tensormap(&params.tmap_weights);
      device::ptx::prefetch_tensormap(&params.tmap_kv);
      device::ptx::prefetch_tensormap(&params.tmap_sf_kv);
    }
    __syncthreads();

    if (warp_id == WARP_LOAD) {
      ptx::setmaxnreg_dec<kLoadRegs>();
      Ring<kNumQStages> q_ring;
      Ring<kNumKVStages> kv_ring;
      BlockProducer producer;
      producer.init(params, num_blocks);
      producer.publish_to(params, smem, 0, lane_id, num_blocks);

      const auto load_q = [&](uint32_t block_idx) {
        device::ptx::mbar_wait_parity_suspend(&smem.empty_q[q_ring.stage], q_ring.phase ^ 1u);
        if (device::warp::elect_one_lane()) {
          const auto qs = q_ring.stage;
          const auto bar = &smem.full_q[qs];
          const auto row0 = static_cast<int32_t>(block_idx * BLOCK_Q);
          device::ptx::cp_async_bulk_tensor_2d(
              device::ptx::to_shared(smem.q[qs]), &params.tmap_q, 0, row0 * static_cast<int32_t>(kNumHeads), bar);
          device::ptx::cp_async_bulk_tensor_2d(
              device::ptx::to_shared(smem.sf_q[qs]), &params.tmap_q_sf, 0, row0, bar);
          device::ptx::cp_async_bulk_tensor_2d(
              device::ptx::to_shared(smem.weights[qs]), &params.tmap_weights, 0, row0, bar);
          device::ptx::mbar_arrive_expect_tx(
              bar, kQBytes + sizeof(smem.sf_q[0]) + sizeof(smem.weights[0]));
        }
        __syncwarp();
        q_ring.advance();
      };

      const auto prepare_next = [&](uint32_t k) {
        producer.publish_to(params, smem, k + 1, lane_id, num_blocks);
        const auto next = sched_peek(smem, k + 1);
        if (next < num_blocks) load_q(next);
      };

      load_q(producer.block_at(blockIdx.x, num_blocks));
      for (uint32_t k = 0, block_idx = sched_peek(smem, 0); block_idx < num_blocks;
           block_idx = sched_peek(smem, ++k)) {
        const BlockPlan plan = smem.sched_plans[k % kSchedDepth];
        for (uint32_t t = 0; t < plan.num_samples; ++t) {
          device::ptx::mbar_wait_parity_suspend(&smem.empty_kv[kv_ring.stage], kv_ring.phase ^ 1u);
          const auto stage = kv_ring.stage;
          const auto bar = &smem.full_kv[stage];
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t key = sample_key(plan, t * kTileKeys + lane_id * 4 + j);
            device::ptx::cp_async_ca_4B(
                device::ptx::to_shared(&smem.sf_kv[stage][lane_id * 4 + j]),
                params.kv_sf + (key < plan.sample_limit ? key : 0u));
          }
          device::ptx::cp_async_mbarrier_arrive(bar);
          __syncwarp();
          if (device::warp::elect_one_lane()) {
            device::ptx::mbar_arrive_expect_tx(bar, kTileBytes);
            const uint32_t key0 = sample_key(plan, t * kTileKeys);
            device::ptx::cp_async_bulk_tensor_3d(
                device::ptx::to_shared(smem.kv[stage]),
                &params.tmap_kv_strided[plan.sample_map],
                0,
                static_cast<int32_t>(key0 % plan.sample_stride),
                static_cast<int32_t>(key0 / plan.sample_stride),
                bar);
          }
          __syncwarp();
          kv_ring.advance();
        }
        for (uint32_t t = 0; t < plan.num_tiles; ++t) {
          device::ptx::mbar_wait_parity_suspend(&smem.empty_kv[kv_ring.stage], kv_ring.phase ^ 1u);
          if (device::warp::elect_one_lane()) {
            const auto stage = kv_ring.stage;
            const auto bar = &smem.full_kv[stage];
            const auto key = static_cast<int32_t>(plan.kv_base + t * kTileKeys);
            device::ptx::mbar_arrive_expect_tx(bar, kTileBytes + kTileKeys * sizeof(uint32_t));
            device::ptx::cp_async_bulk_tensor_2d(
                device::ptx::to_shared(smem.kv[stage]), &params.tmap_kv, 0, key, bar);
            device::ptx::cp_async_bulk_tensor_2d(
                device::ptx::to_shared(smem.sf_kv[stage]), &params.tmap_sf_kv, key, 0, bar);
          }
          __syncwarp();
          kv_ring.advance();
          if (t == 0) prepare_next(k);
        }
        if (plan.num_tiles == 0) prepare_next(k);
      }
      if (lane_id == 0) atomicCAS(params.sched, num_blocks, 0u);
    } else if (warp_id > WARP_LOAD) {
      ptx::setmaxnreg_dec<kLoadRegs>();
    } else {
      ptx::setmaxnreg_inc<kMathRegs>();
      math_warps(params, smem, warp_id, lane_id, num_blocks);
    }
  }

  SGL_DEVICE static void math_warps(
      const Fp4IndexerSm120Params& params, Smem& smem, uint32_t warp_id, uint32_t lane_id, uint32_t num_blocks) {
    const uint32_t g = lane_id >> 2;
    const uint32_t t_lane = lane_id & 3u;
    const uint32_t a_row = (lane_id & 7u) + ((lane_id >> 3) & 1u) * 8u + warp_id * MMA_M;
    const uint32_t a_col0 = (lane_id >> 4) * 16u;
    const uint32_t a_col1 = a_col0 + 32u;
    const uint32_t a_off0 = swizzle64_offset(a_row, a_col0);
    const uint32_t a_off1 = swizzle64_offset(a_row, a_col1);
    const uint32_t b_col0 = ((lane_id >> 3) & 1u) * 16u;
    const uint32_t b_col1 = b_col0 + 32u;
    const bool is_key_owner = t_lane < 2u;
    const uint32_t local_key_idx = warp_id * MMA_M + g + (t_lane & 1u) * 8u;
    const uint32_t lane_lt_mask = (1u << lane_id) - 1u;

    Ring<kNumQStages> q_ring;
    Ring<kNumKVStages> kv_ring;
    BlockPlan plan;

    for (uint32_t k = 0, block_idx = take_block(smem, 0, lane_id, plan); block_idx < num_blocks;
         block_idx = take_block(smem, ++k, lane_id, plan)) {
      const uint32_t qs = q_ring.stage;
      device::ptx::mbar_wait_parity_suspend(&smem.full_q[qs], q_ring.phase);
      const uint32_t smem_q_base = device::ptx::to_shared(smem.q[qs]);

      // Preload head weights (32 regs), Q scales (16 regs), and B fragments (64 regs) into
      // registers so the inner KV loop performs zero Q/SF_Q/weight SMEM reads and releases the
      // Q stage immediately.
      float w_reg[BLOCK_Q][kNTilesPerQ][2];
      uint32_t sf_q_reg[BLOCK_Q][kNTilesPerQ];
      uint32_t b_frag_reg[BLOCK_Q][kNTilesPerQ][kKSteps][2];
#pragma unroll
      for (uint32_t qi = 0; qi < BLOCK_Q; ++qi) {
#pragma unroll
        for (uint32_t nt = 0; nt < kNTilesPerQ; ++nt) {
          const uint32_t h0 = qi * kNumHeads + nt * MMA_N + t_lane * 2u;
          w_reg[qi][nt][0] = load_weight_f32(smem.weights[qs], h0);
          w_reg[qi][nt][1] = load_weight_f32(smem.weights[qs], h0 + 1u);
          sf_q_reg[qi][nt] = smem.sf_q[qs][qi * kNumHeads + nt * MMA_N + g];
          const uint32_t b_row = (lane_id & 7u) + (qi * kNTilesPerQ + nt) * MMA_N;
          ptx::ldmatrix_x2(
              b_frag_reg[qi][nt][0][0],
              b_frag_reg[qi][nt][0][1],
              smem_q_base + swizzle64_offset(b_row, b_col0));
          ptx::ldmatrix_x2(
              b_frag_reg[qi][nt][1][0],
              b_frag_reg[qi][nt][1][1],
              smem_q_base + swizzle64_offset(b_row, b_col1));
        }
      }
      device::ptx::fence_proxy_async_shared();
      __syncwarp();
      if (lane_id == 0) device::ptx::mbar_arrive(&smem.empty_q[qs]);
      q_ring.advance();

      const auto score_next_kv_tile = [&](uint16_t (&out_bf16)[BLOCK_Q]) {
        const uint32_t stage = kv_ring.stage;
        device::ptx::mbar_wait_parity_suspend(&smem.full_kv[stage], kv_ring.phase);
        const uint32_t smem_kv_base = device::ptx::to_shared(smem.kv[stage]);
        const uint32_t sf_kv_packed = smem.sf_kv[stage][local_key_idx];
        const uint16_t sfa0 = extract_sf_pair(sf_kv_packed, 0);
        const uint16_t sfa1 = extract_sf_pair(sf_kv_packed, 2);

        uint32_t a_frag0[4], a_frag1[4];
        ptx::ldmatrix_x4(a_frag0[0], a_frag0[1], a_frag0[2], a_frag0[3], smem_kv_base + a_off0);
        ptx::ldmatrix_x4(a_frag1[0], a_frag1[1], a_frag1[2], a_frag1[3], smem_kv_base + a_off1);

        device::ptx::fence_proxy_async_shared();
        __syncwarp();
        if (lane_id == 0) device::ptx::mbar_arrive(&smem.empty_kv[stage]);
        kv_ring.advance();

#pragma unroll
        for (uint32_t qi = 0; qi < BLOCK_Q; ++qi) {
          float partial_0 = 0.0f;
          float partial_1 = 0.0f;
#pragma unroll
          for (uint32_t nt = 0; nt < kNTilesPerQ; ++nt) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t sf_q_packed = sf_q_reg[qi][nt];
            ptx::mma_mxf4_m16n8k64(d, a_frag0, b_frag_reg[qi][nt][0], sfa0, extract_sf_pair(sf_q_packed, 0));
            ptx::mma_mxf4_m16n8k64(d, a_frag1, b_frag_reg[qi][nt][1], sfa1, extract_sf_pair(sf_q_packed, 2));
            const float w0 = w_reg[qi][nt][0];
            const float w1 = w_reg[qi][nt][1];
            partial_0 += fmaxf(d[0], 0.0f) * w0 + fmaxf(d[1], 0.0f) * w1;
            partial_1 += fmaxf(d[2], 0.0f) * w0 + fmaxf(d[3], 0.0f) * w1;
          }
          float v0 = partial_0;
          float v1 = partial_1;
          v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
          v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
          v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
          v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
          out_bf16[qi] = float_to_bf16_bits(t_lane == 0u ? v0 : v1);
        }
      };

      if (plan.dense) {
        for (uint32_t t = 0; t < plan.num_tiles; ++t) {
          uint16_t b_scores[BLOCK_Q];
          score_next_kv_tile(b_scores);
          if (is_key_owner) {
            const uint32_t key = plan.kv_base + t * kTileKeys + local_key_idx;
#pragma unroll
            for (uint32_t qi = 0; qi < BLOCK_Q; ++qi) {
              const uint32_t slot = key - plan.start[qi];
              if (slot < plan.len[qi]) {
                const int64_t off = static_cast<int64_t>(block_idx * BLOCK_Q + qi) * kCap + slot;
                params.cand_scores[off] = b_scores[qi];
              }
            }
          }
        }
        if (warp_id == 0 && lane_id < BLOCK_Q) {
          const uint32_t row = block_idx * BLOCK_Q + lane_id;
          uint32_t len_i = 0;
#pragma unroll
          for (uint32_t qi = 0; qi < BLOCK_Q; ++qi) {
            if (qi == lane_id) len_i = plan.len[qi];
          }
          if (row < params.num_rows) {
            params.cand_count[row] = static_cast<int32_t>(len_i);
            params.cand_overflow[row] = 0;
            params.row_thresholds[row] = -INFINITY;
            params.row_samples[row] = 0;
          }
        }
        continue;
      }

      // ---- Phase 1: Sample tiles + high-byte histogram ----
      for (uint32_t t = 0; t < plan.num_samples; ++t) {
        uint16_t b_scores[BLOCK_Q];
        score_next_kv_tile(b_scores);
        if (is_key_owner) {
          const uint32_t sample_idx = t * kTileKeys + local_key_idx;
          const uint32_t key = sample_key(plan, sample_idx);
          const bool in_limit = key < plan.sample_limit;
#pragma unroll
          for (uint32_t qi = 0; qi < BLOCK_Q; ++qi) {
            const uint32_t row = block_idx * BLOCK_Q + qi;
            if (in_limit && (key - plan.start[qi] < plan.len[qi])) {
              params.cand_scores[static_cast<int64_t>(row) * kCap + sample_idx] = b_scores[qi];
              atomicAdd(&smem.hist[qi][bf16_code(b_scores[qi]) >> 8], 1u);
            }
          }
        }
      }

      device::ptx::bar_sync(BAR_MATH, kNumMathThreads);

      // ---- Threshold selection: 1 warp per row (warps 0 .. BLOCK_Q - 1) ----
      if (warp_id < BLOCK_Q) {
        const uint32_t qi = warp_id;
        const uint32_t row = block_idx * BLOCK_Q + qi;
        const uint32_t row_start = plan.start[qi];
        const uint32_t row_len = plan.len[qi];
        device::AlignedVector<uint32_t, 4> lo, hi;
        lo.load(&smem.hist[qi][8 * lane_id]);
        hi.load(&smem.hist[qi][8 * lane_id + 4]);
        uint32_t local_sum = 0;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          local_sum += lo[j] + hi[j];
        }
        const uint32_t samples = device::warp::reduce_sum(local_sum);
        float thr = -INFINITY;
        uint32_t pivot = 0xFFFFFFFFu;
        uint32_t pivot_rank = 0;
        if (row_len > params.topk && samples > 0) {
          const float jf =
              static_cast<float>(params.topk) * static_cast<float>(samples) / static_cast<float>(row_len);
          const float alpha = 4.5f * sqrtf(2.0f / jf);
          const uint32_t rank = static_cast<uint32_t>(ceilf((1.0f + alpha) * jf));
          uint32_t bin = 0, rank_in_bin = 0;
          if (find_rank_bin(&smem.hist[qi][0], rank, lane_id, bin, rank_in_bin)) {
            pivot = bin;
            pivot_rank = rank_in_bin;
          }
        }
        device::AlignedVector<uint32_t, 4> zeros;
        zeros.fill(0);
#pragma unroll
        for (uint32_t v = lane_id; v < 256 / 4; v += 32u) {
          zeros.store(&smem.hist[qi][v * 4]);
        }
        __syncwarp();
        if (pivot != 0xFFFFFFFFu) {
          const uint16_t* row_samples_ptr = params.cand_scores + static_cast<int64_t>(row) * kCap;
          const uint32_t total_sample_slots = plan.num_samples * kTileKeys;
          for (uint32_t idx = lane_id; idx < total_sample_slots; idx += 32u) {
            const uint32_t key = sample_key(plan, idx);
            if (key < plan.sample_limit && (key - row_start < row_len)) {
              const uint32_t code = bf16_code(row_samples_ptr[idx]);
              if ((code >> 8) == pivot) {
                atomicAdd(&smem.hist[qi][code & 0xFFu], 1u);
              }
            }
          }
          __syncwarp();
          uint32_t bin = 0, rank_in_bin = 0;
          if (find_rank_bin(&smem.hist[qi][0], pivot_rank, lane_id, bin, rank_in_bin)) {
            thr = code_to_bf16_float((pivot << 8) | bin);
          }
#pragma unroll
          for (uint32_t v = lane_id; v < 256 / 4; v += 32u) {
            zeros.store(&smem.hist[qi][v * 4]);
          }
        }
        if (lane_id == 0) {
          smem.thr_vals[qi] = thr;
          smem.sample_counts[qi] = samples;
          smem.row_count[qi] = 0;
        }
      }

      device::ptx::bar_sync(BAR_MATH, kNumMathThreads);

      float thr_reg[BLOCK_Q];
#pragma unroll
      for (uint32_t qi = 0; qi < BLOCK_Q; ++qi) {
        thr_reg[qi] = smem.thr_vals[qi];
      }

      // Compute interior tile range [in_lo, in_hi) where every row in the block is in-bounds.
      uint32_t row_lo = 0, row_hi = 0xFFFFFFFFu;
      bool all_rows = true;
#pragma unroll
      for (uint32_t qi = 0; qi < BLOCK_Q; ++qi) {
        all_rows &= plan.len[qi] > 0;
        if (plan.len[qi] > 0) {
          row_lo = max(row_lo, plan.start[qi]);
          row_hi = min(row_hi, plan.start[qi] + plan.len[qi]);
        }
      }
      const uint32_t in_lo = (all_rows && row_hi > row_lo)
                                 ? min(host::div_ceil(row_lo - plan.kv_base, kTileKeys), plan.num_tiles)
                                 : plan.num_tiles;
      const uint32_t in_hi =
          (all_rows && row_hi > row_lo) ? max(min((row_hi - plan.kv_base) / kTileKeys, plan.num_tiles), in_lo) : in_lo;

      const auto filter_tile = [&](uint32_t t, auto interior_t) {
        constexpr bool kInterior = decltype(interior_t)::value;
        uint16_t b_scores[BLOCK_Q];
        score_next_kv_tile(b_scores);
        const uint32_t key = plan.kv_base + t * kTileKeys + local_key_idx;
#pragma unroll
        for (uint32_t qi = 0; qi < BLOCK_Q; ++qi) {
          const uint32_t rel_key = key - plan.start[qi];
          const float f_val = __uint_as_float(static_cast<uint32_t>(b_scores[qi]) << 16);
          bool pass = is_key_owner && (f_val >= thr_reg[qi]);
          if constexpr (!kInterior) pass = pass && (rel_key < plan.len[qi]);
          const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
          if (mask != 0u) {
            const uint32_t n_hits = __popc(mask);
            uint32_t base = 0;
            if (lane_id == 0) base = atomicAdd(&smem.row_count[qi], n_hits);
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (pass) {
              const uint32_t slot = base + __popc(mask & lane_lt_mask);
              if (slot < kCap) {
                const int64_t off = static_cast<int64_t>(block_idx * BLOCK_Q + qi) * kCap + slot;
                params.cand_scores[off] = b_scores[qi];
                params.cand_indices[off] = static_cast<int32_t>(rel_key);
              }
            }
          }
        }
      };

      // ---- Phase 2: Main tiles with in-register threshold filtering ----
      for (uint32_t t = 0; t < in_lo; ++t) {
        filter_tile(t, std::false_type{});
      }
      for (uint32_t t = in_lo; t < in_hi; ++t) {
        filter_tile(t, std::true_type{});
      }
      for (uint32_t t = in_hi; t < plan.num_tiles; ++t) {
        filter_tile(t, std::false_type{});
      }

      device::ptx::bar_sync(BAR_MATH, kNumMathThreads);

      if (warp_id == 0 && lane_id < BLOCK_Q) {
        const uint32_t row = block_idx * BLOCK_Q + lane_id;
        if (row < params.num_rows) {
          const uint32_t c = smem.row_count[lane_id];
          params.cand_count[row] = static_cast<int32_t>(c);
          params.cand_overflow[row] = c > kCap ? 1 : 0;
          params.row_thresholds[row] = smem.thr_vals[lane_id];
          params.row_samples[row] = static_cast<int32_t>(smem.sample_counts[lane_id]);
        }
      }
      device::ptx::bar_sync(BAR_MATH, kNumMathThreads);
    }
  }
};

template <typename Impl>
__global__ void __launch_bounds__(Impl::kNumThreads)
    fp4_indexer_sm120_kernel(const __grid_constant__ Fp4IndexerSm120Params params) {
  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  Impl::run(params, *reinterpret_cast<typename Impl::Smem*>(smem_buffer));
}

}  // namespace device::fp4_indexer_sm120

template <typename WeightT, uint32_t kNumHeads, uint32_t kNumKVStages>
struct Fp4IndexerSm120Kernel {
  using Impl = device::fp4_indexer_sm120::Fp4IndexerSm120Impl<WeightT, kNumHeads, kNumKVStages>;

  static void run(
      tvm::ffi::TensorView q_fp4,
      tvm::ffi::TensorView q_sf,
      tvm::ffi::TensorView kv_fp4,
      tvm::ffi::TensorView kv_sf,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView ks,
      tvm::ffi::TensorView ke,
      tvm::ffi::TensorView cand_scores,
      tvm::ffi::TensorView cand_indices,
      tvm::ffi::TensorView cand_count,
      tvm::ffi::TensorView cand_overflow,
      tvm::ffi::TensorView row_thresholds,
      tvm::ffi::TensorView row_samples,
      tvm::ffi::TensorView sched,
      int64_t topk,
      int64_t num_ctas) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto N = SymbolicSize{"keys"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, kNumHeads, Impl::kKeyBytes})  //
        .with_dtype<int8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_fp4);
    TensorMatcher({R, kNumHeads})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_sf);
    TensorMatcher({N, Impl::kKeyBytes})  //
        .with_dtype<int8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_fp4);
    TensorMatcher({N})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_sf);
    TensorMatcher({R, kNumHeads})  //
        .with_dtype<WeightT>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(weights);
    TensorMatcher({R})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(ks)
        .verify(ke)
        .verify(cand_count)
        .verify(cand_overflow)
        .verify(row_samples);
    TensorMatcher({R, Impl::kCap})  //
        .with_dtype<bf16_t>()
        .with_device(device_)
        .verify(cand_scores);
    TensorMatcher({R, Impl::kCap})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(cand_indices);
    TensorMatcher({R})  //
        .with_dtype<fp32_t>()
        .with_device(device_)
        .verify(row_thresholds);
    TensorMatcher({1})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(sched);

    const auto num_rows = static_cast<uint32_t>(R.unwrap());
    const auto num_kv = static_cast<uint32_t>(N.unwrap());
    const DLDevice device = device_.unwrap();
    CHECK_HOST(num_rows > 0 && num_kv > 0 && topk > 0);
    CHECK_HOST(num_kv % 4 == 0) << "the scale tensor map needs a multiple of 4 keys";

    constexpr CUtensorMapDataType kWeightMapType =
        std::is_same_v<WeightT, fp32_t> ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;

    device::fp4_indexer_sm120::Fp4IndexerSm120Params params{};
    params.tmap_q = tma::make_map(
        q_fp4.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Impl::kKeyBytes, static_cast<uint64_t>(num_rows) * kNumHeads},
        {Impl::kKeyBytes},
        {Impl::kKeyBytes, Impl::kQRows},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
    params.tmap_q_sf = tma::make_map(
        q_sf.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_INT32,
        {kNumHeads, num_rows},
        {kNumHeads * 4ull},
        {kNumHeads, Impl::BLOCK_Q});
    params.tmap_weights = tma::make_map(
        weights.data_ptr(),
        kWeightMapType,
        {kNumHeads, num_rows},
        {kNumHeads * sizeof(WeightT)},
        {kNumHeads, Impl::BLOCK_Q});
    params.tmap_kv = tma::make_map(
        kv_fp4.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Impl::kKeyBytes, num_kv},
        {Impl::kKeyBytes},
        {Impl::kKeyBytes, Impl::kTileKeys},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
    params.tmap_sf_kv = tma::make_map(
        kv_sf.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, {num_kv, 1}, {num_kv * 4ull}, {Impl::kTileKeys, 1});
    for (uint32_t m = 0; m < 6; ++m) {
      const uint64_t stride = Impl::sample_stride(m);
      params.tmap_kv_strided[m] = tma::make_map(
          kv_fp4.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {Impl::kKeyBytes, stride, std::max<uint64_t>(num_kv / stride, 1)},
          {Impl::kKeyBytes, stride * Impl::kKeyBytes},
          {Impl::kKeyBytes, 1, Impl::kTileKeys},
          {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
      params.sample_limit[m] = static_cast<uint32_t>(num_kv / stride * stride);
    }
    params.kv_sf = static_cast<const int32_t*>(kv_sf.data_ptr());
    params.ks = static_cast<const int32_t*>(ks.data_ptr());
    params.ke = static_cast<const int32_t*>(ke.data_ptr());
    params.cand_scores = static_cast<uint16_t*>(cand_scores.data_ptr());
    params.cand_indices = static_cast<int32_t*>(cand_indices.data_ptr());
    params.cand_count = static_cast<int32_t*>(cand_count.data_ptr());
    params.cand_overflow = static_cast<int32_t*>(cand_overflow.data_ptr());
    params.row_thresholds = static_cast<float*>(row_thresholds.data_ptr());
    params.row_samples = static_cast<int32_t*>(row_samples.data_ptr());
    params.num_rows = num_rows;
    params.num_kv = num_kv;
    params.topk = static_cast<uint32_t>(topk);
    params.sched = static_cast<uint32_t*>(sched.data_ptr());

    static constexpr auto kernel = device::fp4_indexer_sm120::fp4_indexer_sm120_kernel<Impl>;
    runtime::set_max_dynamic_smem_per_device<kernel>(device, Impl::kSmemBytes);
    const auto num_sms = runtime::get_sm_count(device.device_id);
    const uint32_t num_blocks = div_ceil(num_rows, Impl::BLOCK_Q);
    const uint32_t grid = std::min(num_ctas > 0 ? static_cast<uint32_t>(num_ctas) : num_sms, num_blocks);
    LaunchKernel(grid, Impl::kNumThreads, device, Impl::kSmemBytes)(kernel, params);
  }
};

}  // namespace sglang
