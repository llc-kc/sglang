# RTX PRO 6000 (SM120) DeepSeek-V4.1 `v41` KV 格式极致性能优化实施方案

> 本文档面向 **NVIDIA RTX PRO 6000 Blackwell (SM120)** 部署 DeepSeek-V4.1-Flash（`SGLANG_DSV4_KV_LAYOUT=v41`，`--dsv41-encoder-only-prefill`，兼容 B300/SM103 PD 互联 KV 协议）的三大核心性能瓶颈，分别制定可落地的最优实现方案，供拆分为 **3 个独立开发 Session** 并行实施与验收。

---

## 0. 实测基线与性能收益总览

### 0.1 硬件与测试口径
- **环境**：`kis-qy-llc-test-pro6000-decode-0`，2× RTX PRO 6000 Blackwell Server Edition（96 GB GDDR7，SM120，1,792 GB/s），FlashInfer `0.7.7`
- **模型与并发**：`DeepSeek-V4.1-Flash-1214`（encoder-only prefill 执行 layers 0..20，其中 2 层纯 SWA + 18 层 SWA+compressed ratio 1/2，`H=64, d_qk=512, swa_k=128, extra_k=512`，`kv_source_layer_ids=[2, 8, 14, 20]`，`index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36]`），TP2 / Attn-DP2 / EP2，`chunked_prefill_size=18432`，`max_prefill_tokens=9216/GPU`

### 0.2 实测端到端吞吐与 GPU Kernel 拆解（9216 tok/step/GPU，32k 随机无缓存输入）

| 配置 | 32k×12 整机吞吐 | 单卡满载 Batch 峰值吞吐 | 每步 GPU Kernel 耗时 | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| **配置 0（原始 `v41`，无 `--fp8-gemm-backend`）** | 18,610.7 tok/s | ~8,255 tok/s (~1,116 ms/step) | ~1,070+ ms | 全部 105 次稠密 FP8 GEMM 回退未调优 Triton |
| **配置 0 + `--fp8-gemm-backend flashinfer_cutlass`** | 25,385.5 tok/s | ~13,100 tok/s (~703 ms/step) | **660.85 ms** | 稠密 GEMM 恢复为 `b12x`，但 Attention 仍走 `PREFILL_SG` BF16 QK |
| **配置 1（`v4` + `--fp8-gemm-backend flashinfer_cutlass`）** | 30,640.2 tok/s | ~18,000–20,154 tok/s (~457–512 ms/step) | **622.56 ms** | Attention 走 `PREFILL_MG_DUAL` FP8 QK（127.8 ms/step） |

**`v41 + flashinfer_cutlass`（660.85 ms/step）的完整 GPU 耗时分布（Torch Profiler 3 步均值）**：

| 模块 | 每步耗时 (ms) | 占比 | 关键瓶颈核函数 |
| :--- | :---: | :---: | :--- |
| **Attention** | **188.43** | **28.5%** | `sparse_mla_prefill_kernel<DSV4_1, QkComputeMode=0, Dsv41MixedCachePrefill>`（185.4 ms，10.30 ms/层） |
| MoE | 146.18 | 22.1% | CUTLASS MXFP4 Grouped GEMM（122.7 ms）+ Routing/Act（23.4 ms） |
| **Dense GEMM + Quant** | **132.24** | **20.0%** | `b12xDenseGemmKernel`（88.1 ms）+ **`wo_a` BF16 CUTLASS SM80 GEMM（29.8 ms）** + `MXFP8Quantize`（7.3 ms） |
| NCCL | 92.26 | 14.0% | `Reduce_bf16`（60.3 ms）+ `AllGather`（20.9 ms）+ `Broadcast`（7.4 ms） |
| **mHC** | **60.45** | **9.1%** | `_hc_mix_stats_partial`（22.8 ms）+ `mhc_post_tilelang`（21.3 ms）+ `_hc_combine_norm`（13.8 ms）+ `sinkhorn`（2.1 ms） |
| Other | 26.21 | 4.0% | elementwise add/cast + `deepseek_rope_kernel`（6.4 ms）+ dequant（2.6 ms） |
| Engram | 12.39 | 1.9% | `_engram_gather_kernel` |
| **Indexer + TopK** | **3.98** | **0.6%** | `batched_topk`（1.84 ms）+ `sm120_fp4_mqa_logits`（1.67 ms）；**注意：Decode/全层 128k–1M 长上下文下放大显著** |
| KVWrite + Compress | 0.36 | 0.1% | `fused_k_norm_rope_flashmla_v41` |

### 0.3 三个独立 Session 的优化目标汇总

| Session | 针对问题 | 涉及仓库 | 预期单步收益（9216 tok/GPU） | 落地后单卡满载吞吐预期 |
| :--- | :--- | :--- | :---: | :---: |
| **Session 1** | **SM120 `v41` Prefill Attention 优化** | `sglang_llc_github` / `flashinfer_llc` | **-103 ~ -110 ms/step**（188.4 → ~80 ms） | ~16,500–17,500 tok/s |
| **Session 2** | **SM120 Dense Block-FP8 默认路径修复 + `wo_a`/Quant 融合** | `sglang_llc_github` | 修复默认 **-413 ms/step**；再优化 **-18 ~ -25 ms/step** | +5% 额外增益 |
| **Session 3** | **SM120 Fused Mega-mHC + V4.1 Candidate Indexer 稀疏化** | `sglang_llc_github` / `DeepGEMM` | mHC **-35 ~ -42 ms/step**；Indexer 长上下文/Decode 显著提速 | **总计 ~490–510 ms/step（~18,000–19,500+ tok/s/GPU，反超 `v4`）** |

---

## 1. Session 1：SM120 `v41` Prefill Attention 极致优化方案

### 1.1 根因精确定位
在 FlashInfer `0.7.7` 的 `data/csrc/sparse_mla_sm120/prefill_dispatch.cu` 中，高速 3-Warpgroup Warp-Specialized CuTe FP8 Prefill 内核（`cute_prefill/prefill_fp8.cuh`）的路由条件为：
```cpp
// flashinfer/data/csrc/sparse_mla_sm120/prefill_dispatch.cu
if (is_dsv41(mt) && !m.extra_fp4 &&
    (m.heads % 32 == 0 || plan.implementation == execution::Implementation::Dsv4Fp8Decode) &&
    plan.numeric == execution::NumericRoute::FP8 && ...) {
    using namespace cute_prefill::integrated;
    ...
}
```
- **核心矛盾**：
  1. `SGLANG_DSV4_KV_LAYOUT=v41` 在 [deepseek_v4_memory_pool.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L217-L218) 中默认将 `compress_ratio in (1, 2)` 的层设为 `KVLayout.V41_FP4`（`extra_fp4=True`，每 token 288B：256B E2M1 + 32B E4M3_g16 scale）。
  2. FlashInfer 0.7.7 **已经内置了极其高效的 `cute_prefill/prefill_fp8.cuh`**（实测 `v41` + `extra_fp4=False` 仅需 **4.553 ms/层**，比 `v4` 的 `PREFILL_MG_DUAL` 7.112 ms/层还快 **36%**！），且同目录已有 `nvfp4_gather.cuh` / `nvfp4_copy.cuh` / `nvfp4_mma.cuh`。
  3. 但 `prefill_dispatch.cu` 因 `&& !m.extra_fp4` 拒绝了 `V41_FP4` 混合缓存，使其跌落到 `dispatch_dsv41_sg<DSV4_1, Dsv41MixedCachePrefillSchedule>`（单组 `PREFILL_SG` + `QkComputeMode=0` 片上反量化 BF16 QK），单层暴涨至 **10.30–11.72 ms**（慢 **2.57×**）。

### 1.2 双阶段最优实现方案

#### 方案 1A（快速通道，纯 SGLang 侧改造，零 FlashInfer 重编，100% 保持 PD `V41_FP4` 显存协议）
**核心思路**：利用 DeepSeek-V4.1 的 **KV 源层共享特性**——全模型仅 `kv_source_layer_ids = [2, 8, 14, 20]` 拥有独立 `extra_kv`（encoder-only prefill 的 18 个压缩层仅对应 3 个 source layer，每 **6 层共享同一份 `extra_kv`**）！

1. **按源层 + 按触及页（Touched Pages）增量转换 `V41_FP4 → V41_FP8`**：
   - 在 `flash_mla_sm120.py` 中新增轻量级 JIT CUDA / Triton 算子 `convert_v41_fp4_pages_to_v41_fp8(src_fp4_cache, dst_fp8_buf, touched_page_ids, page_size)`：
     - 复用 `_page_mark_kernel` 的思路，对 `extra_indices` 标记本 step 实际引用的物理页（`mask[idx // page_size] = 1`）；
     - 每个物理页由 1 个 CTA / 若干 warp 并行转换：读取 `256B E2M1 + 32B E4M3_g16`，每 32 维（2 个 g16 group）合并计算统一 `UE8M0` scale（取两个 E4M3 scale 的较大 2 的幂次或精确重缩放），写出标准 `528B V41_FP8` 页（`512B E4M3 + 16B UE8M0_g32`）。
   - **带宽与耗时估算**：32k 上下文（ratio=2 → 16k tokens = 64 页）仅读 `4.6 MB` + 写 `8.4 MB` = `13 MB`，在 PRO 6000（1,792 GB/s）上耗时 **~0.015 ms**，由 6 个共享层均摊每层仅 **~0.0025 ms**！
2. **源层结果复用与失效机制**：
   - 在 `ForwardMetadata`（单 step 生命周期）中维护 `sm120_v41_extra_fp8_cache: Dict[int, Tuple[Tensor, Tensor]]`（key 为 `source_layer_id`）：
     - 首次遇到某 `source_layer_id`（或 `save_kv_cache` 刚更新该源层）时，收集该源层下 touched page mask（或一次性按请求逻辑页转换）并写入持久复用的 scratch buffer；
     - 后续 5 个 consumer 层如果额外命中了新的 page，仅增量转换新标记的 page（`new_mask = cur_mask & ~converted_mask`），零重复工作！
   - 调用 `_sparse_mla_sm120_paged_attention(..., extra_kv_cache=fp8_scratch, extra_fp4=False)` → **直接命中 `cute_prefill/prefill_fp8.cuh`**（4.55 ms/层）！
3. **超长上下文（1M）显存安全边界**：
   - 为避免按物理 pool 全量分配 `fp8_scratch` 占用过多显存，采用 **Compact Virtual Page Remapping**（仅分配 `max_touched_pages_per_step` 页，例如上限 1024 页 = `1024 × 256 × 528B ≈ 138 MB`，通过 `phys_to_virt_page[phys_page]` 映射重排 `extra_indices`）；当单步触及页超过预算时自动回退原生 `extra_fp4=True`。

#### 方案 1B（终极原生方案，FlashInfer `flashinfer_llc` 侧改造，零额外显存、支持 1M 上下文 + Mega 融合）
**核心思路**：直接在 `flashinfer/data/include/flashinfer/attention/sparse_mla_sm120/kernels/cute_prefill/prefill_fp8.cuh` 中原生支持 `ExtraFp4=true`！

1. **模板扩展**：
   - 将 `cute_prefill::integrated::prefill` 模板签名扩展为：
     ```cpp
     template <bool Mega, int PQuantGroup = 32, bool FullHeadTiles = false,
               bool Inline = true, bool ExtraFp4 = false>
     __global__ __launch_bounds__(384, 1) void prefill(Params p)
     ```
2. **Producer Warpgroup (`WG2`: `load_k` / `load_v`) 支持 `ExtraFp4`**：
   - 当 `tile < main_tiles`：保持现有逻辑，从 `p.kv`（528B FP8+UE8M0_g32）异步加载到 `sm.k` / `sm.v` 与 `sm.k_sf` / `sm.v_sf`。
   - 当 `ExtraFp4 && tile >= main_tiles`：
     - 从 `p.extra_kv`（288B：`256B E2M1 + 32B E4M3_g16`）加载（参考同目录 `nvfp4_gather.cuh` / `nvfp4_copy.cuh`）；
     - **方案 B1（推荐首期，精度与算力最佳平衡）**：在 `WG2` 寄存器中将每 32 维（2 个 g16 FP4 group：`s0_e4m3, s1_e4m3`）实时转换为 `E4M3` + 共享 `UE8M0_g32` scale：
       - 计算 `max_abs = max(max_e2m1_0 * s0, max_e2m1_1 * s1)` → 取上界 2 的幂次作为 `ue8m0_scale`（`2^E`）；
       - 利用 `cvt.rn.f16x2.e2m1x2` 展开 E2M1 → BF16/FP16，乘以 `s_i * 2^{-E}`，再用 `cvt.rn.satfinite.e4m3x2.f16x2` 打包为 E4M3 写入 `sm.k` / `sm.v`（`Swizzle<3,4,3>` 布局完全不变！），`ue8m0_scale` 写入 `sm.k_sf` / `sm.v_sf`；
       - **优势**：`WG0`（FP8 `mma_qk`）与 `WG1`（FP8 `mma_pv` + online softmax）**100% 零改动**；全局显存读取量相比 FP8 extra **直接减半（288B vs 528B）**，且 `WG2` 的转换完全被 `WG0`/`WG1` 的 MMA 流水线掩盖！
     - **方案 B2（远期极致）**：在 `tile >= main_tiles` 时切换到 `nvfp4_mma.cuh` 的原生 FP4 MMA，需评估 Q 量化为 NVFP4 的精度影响（KL 散度）。
3. **同步解锁 `Mega=true` 融合 RoPE + Epilogue（额外红利）**：
   - `cute_prefill/prefill_fp8.cuh` 已经实现了 `Mega=true`（融合 Q RoPE + Output InvRoPE + FP8 输出量化）；
   - 在 `deepseek_v4_backend.py` 与 `flash_mla_sm120.py` 中打通 `positions` / `cos_sin_cache` 传递，可直接消除每层独立的 `deepseek_rope_kernel`（~6.4 ms/step）并衔接 Session 2 的 `wo_a` FP8 输入。
4. **修改 `prefill_dispatch.cu` 与 `attention_resolve.cu`**：
   - 解除 `if (is_dsv41(mt) && !m.extra_fp4 && ...)` 中的 `!m.extra_fp4` 限制，当 `m.extra_fp4 == true` 时分发到 `prefill<Mega, 32, FullHeadTiles, Inline, /*ExtraFp4=*/true>`。

### 1.3 关键代码位置与验收标准
- **SGLang 侧**：[flash_mla_sm120.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/ops/attention/flash_mla_sm120.py)、[deepseek_v4_backend.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L4720-L4752)
- **FlashInfer 侧**：`flashinfer_llc/include/flashinfer/attention/sparse_mla_sm120/kernels/cute_prefill/prefill_fp8.cuh`、`csrc/sparse_mla_sm120/prefill_dispatch.cu`、`csrc/sparse_mla_sm120/attention_resolve.cu`
- **验收指标**：
  - 数值精度：对比当前 `Dsv41MixedCachePrefill`（BF16 QK）与参考实现，cosine similarity > 0.9995，端到端 GSM8K / MMLU / KL-consistency 测试通过；
  - 单算子性能：`T=9216, H=64, swa_k=128, ext_k=512, extra_fp4=True` 单层耗时从 **11.72 ms → ≤ 4.8 ms**；
  - 端到端性能：`v41 + flashinfer_cutlass` 在 32k 压测下单步 Attention 总耗时从 **188.4 ms → ≤ 85 ms**，整机 32k 吞吐达到 **≥ 31,000 tok/s**。

---

## 2. Session 2：SM120 Dense `[32, 32]` UE8M0 Block-FP8 GEMM 默认路径修复与 MXFP8 深度优化

### 2.1 根因精确定位（含已加 `--fp8-gemm-backend flashinfer_cutlass` 后的实测瓶颈）
即使已经加上 `--fp8-gemm-backend flashinfer_cutlass`，`DenseGEMM + Quant` 仍占 **132.24 ms/step（20.0% 总 GPU 耗时）**，按实测 profiler 与源码拆解存在 **4 个明确瓶颈**：

1. **默认路径静默回退 Triton（不传参数时 +413 ms/step 退化）**：
   - [fp8_utils.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/quantization/fp8_utils.py#L1560-L1574) 中 `initialize_fp8_gemm_config()` 在 SM120 上将 `auto` 改写为 `cutlass`，而 `resolve_block_fp8_mxfp8_backend()`（L1089–L1106）拒绝 `cutlass`，导致未显式传 `--fp8-gemm-backend flashinfer_cutlass` 时全部回退未调优 Triton。
2. **`b12x` 在大 M Prefill 仅跑出 ~600 TFLOPS（占 88.1 ms/step，受 `pin_tactic=True` 与 `use_prefetch=False` 拖累）**：
   - 实测各热点 MXFP8 矩阵耗时与等效算力（`M=9216`）：
     - `[9216, 6144] × [6144, 25600]`：`4.749 ms` → **610 TFLOPS**
     - `[9216, 1280] × [1280, 32768]`（`wq_b`）：`1.314 ms` → **588 TFLOPS**
     - `[9216, 8192] × [8192, 5120]`（`wo_b`）：`1.276 ms` → **606 TFLOPS**
     - `[18432, 5120] × [5120, 2304]`（`shared_gate_up`）：`0.797 ms` → **544 TFLOPS**
   - 源码定位：
     - [fp8_utils.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/quantization/fp8_utils.py#L1121-L1127) 中 `_b12x_or_cutlass_mxfp8_linear` 强制传了 `pin_tactic=True`；
     - [fp8_utils.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/quantization/fp8_utils.py#L2680) 在 `pin_tactic=True` 下进入 `with autotune(False, skip_ops={"mxfp8_gemm"}):`，传 `tactic=None`；
     - `flashinfer_llc/flashinfer/gemm/gemm_mm_mxfp8_cute_dsl.py` L204–L212 在 `tactic is None` 时将 **`use_prefetch` 硬编码为 `False`**，既关闭了 TMA 预取又禁用了 `(64,128)/(128,128)` tile 与 `cutlass`/`cudnn` 跨后端调优！
3. **`wo_a` 双重退化为 `torch.einsum` + BF16 CUTLASS SM80 GEMM（占 29.8 ms/step = 4.5%）**：
   - 第一重退化：[deepseek_v4.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4.py#L313-L322) 中 `wo_a_fp8_gemm_enabled()` 对 `[32, 32]` 仅放行 ROCm，SM120 加载时直接把 `wo_a` 反量化为 **BF16**；
   - 第二重退化：[deepseek_v4.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4.py#L581) 的 `_apply_wo_a_bf16_matmul` 快速路径硬编码了 `o.shape[1:] == (2, 4096)`（仅限 TP4 的 2 组），在 TP2/DP2（`G=8` 组）下直接跌落到 L628 的 `torch.einsum("tgd,grd->tgr", o, wo_a)`，引发额外转置拷贝 + SM80 BF16 GEMM（仅 **415 TFLOPS**，`1.49 ms/层 × 20 层 = 29.8 ms/step`）。
4. **重复的独立 `MXFP8QuantizeSwizzledKernel`（占 7.34 ms/step，每步 105 次调用）**：
   - 每次线性层独立做 `BF16 → MXFP8 + 128×4 swizzle`，包括 `q_norm` 输出给 `wq_b` 和 `indexer.wq` 的重复量化、mHC/RMSNorm 后的独立量化、以及 `silu_and_mul` 后的独立量化。

### 2.2 四层最优实现方案

#### 方案 2A（基础修复：消除不传 `--fp8-gemm-backend` 时的 Triton 回退）
- 在 [fp8_utils.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/quantization/fp8_utils.py#L1560-L1574) 中保留 `AUTO` 语义（不在初始化期提前覆盖为 `cutlass`），并在 `resolve_block_fp8_mxfp8_backend()` 中对 SM120 + `auto` 自动返回 `FLASHINFER_CUTLASS`；`[128, 128]` 权重仍走原 `_dispatch_auto_backend() → cutlass`。

#### 方案 2B（已加 `flashinfer_cutlass` 后最高收益 #1：解锁 `b12x` / `cutlass` / `cudnn` 大 M 调优与 TMA Prefetch，预计省 **20–30 ms/step**）
1. **解除非确定性模式下的 `pin_tactic=True`**：
   - 核查 [fp8_utils.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/quantization/fp8_utils.py#L1126) 为什么传 `pin_tactic=True`（源码注释显示 `pin_tactic` 是为 `batch_invariant` 准备的，非确定性推理无需禁用 autotune！）。
   - 改为 `pin_tactic=False`（仅在 `batch_invariant` 开启时锁定），让 FlashInfer AutoTuner 在启动期对 DeepSeek-V4.1 的大 M 形状自动搜索 **`use_prefetch=True`** 以及 `(128, 128)` / `(64, 128)` tile（同时可缓存到 `/ksp/preset/.../flashinfer/autotune/`）。
2. **大 M 区间跨后端基准测试（`b12x` vs `cutlass` vs `cudnn`）**：
   - 在 PRO 6000 上针对 6 个热点大形状（`M=4096, 9216, 18432`）直接 microbenchmark 对比：
     - `mm_mxfp8(backend="b12x")`（`use_prefetch=False` vs `True`，各 tile）；
     - `mm_mxfp8(backend="cutlass")`（开启 autotune）；
     - `mm_mxfp8(backend="cudnn")`（若可用）；
     - `mm_mxfp8(backend="auto")`（FlashInfer 内置多后端联合调优）。
   - 根据实测交叉点建立 **M-threshold 分流策略**（例如小 M Decode 走 `b12x`，大 M Prefill 走实测 TFLOPS 最高的后端/tactic），目标将大矩阵算力从 **~600 TFLOPS 提升至 850–1,000+ TFLOPS**（88.1 ms/step → **~58–68 ms/step**）。

#### 方案 2C（已加 `flashinfer_cutlass` 后最高收益 #2：用 FlashInfer 原生 `bmm_mxfp8` 替换 `wo_a` BF16 `einsum`，预计省 **15–20 ms/step**）
1. **立即可用的 FlashInfer 原生 API**：
   - `flashinfer_llc/flashinfer/gemm/gemm_base.py:15535` 已经提供了 **`flashinfer.gemm.bmm_mxfp8`**，文档明确注明 **SM120/121 上 `backend="cutlass"`（即 `"auto"`）原生支持** 1D `F8_128x4` swizzled scale！
2. **具体改造步骤**：
   - 在 [deepseek_v4.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4.py#L313) 中为 SM120 启用 `wo_a` MXFP8 权重保留（不反量化为 BF16，加载时转为 `B = [G, 4096, 1024]` 列主序视图 + 每组 `F8_128x4` swizzled `B_scale`，显存立减 50%）；
   - Prefill 前向中，将 Attention 输出 `o [T, G, 4096]`（先与 `invRoPE` 融合，直接按 `[G, T, 4096]` 输出 MXFP8 + `F8_128x4` swizzled `A_scale`，**一举省掉 `torch.einsum` 的转置拷贝和独立 invRoPE 访存！**）送入单次 `flashinfer.gemm.bmm_mxfp8(A, B, A_scale, B_scale, dtype=torch.bfloat16, backend="cutlass")`；
   - **进阶（消除 `wo_b` 前的转置和量化）**：在 `flashinfer_llc` 中为 `b12x` 或 SM120 `bmm_mxfp8` 支持 **token-major strided output**（`out = y.view(T, G, R).transpose(0, 1)`，对齐 SM107 `cute-dsl` 已定义的接口）及 **epilogue MXFP8 量化输出 `out_scale`**，让 `wo_b` 直接免拷贝、免量化消费！
   - **收益估算**：`wo_a` 从 **29.8 ms/step → ~10–14 ms/step**（净省 **15–20 ms/step**）。

#### 方案 2D（精细压榨：消除冗余 `MXFP8QuantizeSwizzledKernel` 7.34 ms/step，预计省 **5–7 ms/step**）
1. **Quant-Once 共享**：`q_norm` 输出改为融合 `rmsnorm_mxfp8`（输出 `F8_128x4` swizzled `Mxfp8SwizzledInput`），同时复用于 `wq_b` 和 `indexer.wq`（避免同一 `[9216, 1280]` 激活量化 2 次）。
2. **上游融合输出 MXFP8**：
   - `input_layernorm` / `post_attention_layernorm`（配合 Session 3 的 `mhc_mega_sm120`）直接产出 `Mxfp8SwizzledInput` 给 `wqkv_a` 和 `shared_expert.gate_up`；
   - `shared_expert` 的 `silu_and_mul` 融合 MXFP8 swizzled 量化直接喂给 `shared_expert.down_proj`（消除 `M=18432` 的大张量独立量化）。

### 2.3 关键代码位置与验收标准
- **文件**：[fp8_utils.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/quantization/fp8_utils.py#L1089-L1145)、[fp8_utils.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/quantization/fp8_utils.py#L2655-L2715)、[deepseek_v4.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4.py#L313-L325)、[deepseek_v4.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4.py#L530-L630)、`flashinfer_llc/flashinfer/gemm/gemm_mm_mxfp8_cute_dsl.py`
- **验收指标**：
  - 不传 `--fp8-gemm-backend` 启动配置 0，Triton 回退告警为 **0**；
  - 针对 6 个大 M（9216/18432）热点矩阵，`mm_mxfp8` 算力从 **~600 TFLOPS → ≥ 850 TFLOPS**（总稠密 GEMM 从 88.1 ms → ≤ 65 ms/step）；
  - `wo_a` 切到 `bmm_mxfp8` 后，profiler 中 `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16` 消失，`wo_a` 从 **29.8 ms → ≤ 14 ms/step**；
  - `DenseGEMM + Quant` 总耗时从 **132.2 ms/step → ≤ 85 ms/step**（在已加 `flashinfer_cutlass` 基础上再净省 **~45–50 ms/step**！）。

---

## 3. Session 3：SM120 mHC Prefill 单遍融合 + V4.1 Candidate Indexer 稀疏化方案

> **重要实测发现**：在 encoder-only prefill（layers 0..20，32k 上下文）中，**mHC 占用了高达 60.45 ms/step（9.1% 总 GPU 时间！）**，远高于 Indexer（仅 3.98 ms/step）；而 **Candidate Indexer 的回退瓶颈主要爆发在 Decode 节点（layers 21..39 消费层）以及 128k–1M 超长上下文**。因此本 Session 按优先级分为 **3A（mHC Prefill 融合，立即带来 ~35–42 ms/step 收益）** 与 **3B（Candidate Indexer SM120 稀疏化，攻克长上下文与 Decode 瓶颈）**。

---

### 3.1 子任务 3A：SM120 mHC Prefill 单遍融合（目标：60.5 ms/step → ~18–22 ms/step）

#### 根因精确定位
1. 配置 0/1 虽已设置 `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=1`，但 [deepseek_v4_mhc.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4_mhc.py#L799-L811) 的 `_can_use_mega_mhc()` 仅放行 `is_sm100`（DeepGEMM `mega_mhc`）与 ROCm `gfx950`（`flydsl_mega_mhc`）。
2. 同时，仓库中**已经存在**一个专为 Blackwell 编写的 JIT CUDA 融合核 [mhc_post_combine_norm_prefill.cuh](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh)，但 [deepseek_v4_mhc.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4_mhc.py#L772) 和 [L1001](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4_mhc.py#L1001) 中存在硬编码门控 `get_parallel().attn_dp_size == 1`，导致 TP2+DP2 部署下该融合核也被跳过！
3. 结果 SM120 每个子层（每层 2 次 × 20 层 = 40 次/step）执行 **4 个完全分离的 kernel**，把 `[9216, 4, 5120]` BF16 residual（**377 MB**）反复读写 4 遍（总冗余流量 **> 15 GB/step**）：
   - `mhc_post_tilelang_kernel`：21.33 ms/step
   - `_hc_combine_norm_prefill`：13.81 ms/step
   - `_hc_mix_stats_partial_kernel`（Triton 补偿投影）：22.84 ms/step
   - `_hc_mix_reduce_sinkhorn_kernel`：2.14 ms/step

#### 分步最优实现方案

##### Step 3A-1（立即可验证，预计省 ~15–20 ms/step）：解除 `mhc_post_combine_norm_prefill` 的 `attn_dp_size == 1` 限制
- **检查依据**：[mhc_post_combine_norm_prefill.cuh](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh#L26-L120) 是纯逐行局部计算（`row = blockIdx.x`），不涉及任何跨卡通信；在 `attn_dp_size > 1` 时，`attn_hc -> ffn_hc` 处于 DP gather 之前、`ffn_hc -> attn_hc` 处于 DP scatter 之后，输入 `y` 与 `residual` 均为本 rank 局部 token（`T = 9216`）。
- **改造内容**：
  1. 核查 `can_fuse_post()`（L772）与 `_post_fusion()`（L1001）中 `attn_dp_size == 1` 的历史原因（通常仅因为 TP all-reduce 融合与 DP scatter 的边界区分；对纯局部 `_post_fusion` 无此限制，且需确认 `next` boundary 的行数是局部 token 数而非 gathered token 数）；
  2. 将下限从 `4096 <= y.shape[0]` 放宽至 `y.shape[0] > DECODE_POST_COMBINE_MAX_ROWS`（覆盖所有 prefill chunk 尺寸）；
  3. 立即将 `mhc_post_tilelang`（21.3 ms）+ `_hc_combine_norm_prefill`（13.8 ms）= **35.1 ms** 压缩为单遍访存 **~16–19 ms**！

##### Step 3A-2（终极方案，预计再省 ~20–25 ms/step）：SM120 原生单遍 `mhc_mega_sm120`（融合 Post + Combine + RMSNorm + MixStats/Sinkhorn + 可选 MXFP8 Quant）
1. **为何 `_hc_mix_stats_partial_kernel` 这么慢（22.8 ms/step）？**
   - 每个子层要计算 `updated_residual [T, 20480] @ fn.T [20480, 24]`（纯 memory-bound 矩阵乘，算术强度仅 ~24 FLOPs/2B = 12，完全受限于读取 377 MB 的 `updated_residual`！）。
   - 如果把 `updated_residual @ fn.T` 直接融合进写出 `updated_residual` 的同一个 kernel 中，**这 377 MB 的读取成本直接归零**（从寄存器直接消费刚算出来的 `updated[0..3]`）！
2. **SM120 JIT CUDA 内核设计 (`python/sglang/kernels/jit/csrc/deepseek_v4/mhc_mega_sm120.cuh`)**：
   - **Grid / Block**：`grid = (T,)`（每 token 1 CTA），`block = 256`（8 warps，适配 SM120 128KB/SM 共享内存，保持高 occupancy）；
   - **Pass 1（流式单遍，0 额外全局读）**：
     - 沿 `hidden = 5120` 向量化分块加载 `x [5120]` 与 `residual[0..3][5120]`（`uint4` / 128-bit 向量加载），每个 8-elem tile 在寄存器内：
       1. 计算 4 路 `updated_r[i] = post[i] * x + sum_j comb[j, i] * r[j]`，异步写回全局 `updated_residual`；
       2. 同步累加 `collapsed = sum_i pre[i] * updated_r[i]` 存入 SMEM `collapsed[5120]`，并顺手做平方和归约 `sum_sq`；
       3. **关键融合**：同时流式读取对应列的 `fn[0..23, i*5120 + col]`（仅 `24 × 20480 × 2B = 960 KB`，所有 CTA 共享驻留 **L2 Cache**！RTX PRO 6000 L2 高达 128 MB，960 KB 命中率 100%！），在寄存器内直接完成 `proj[0..23] += updated_r[i] * fn[k, i*5120+col]`（使用 FP32 FMA 或 SM120 warp-level `mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32`）以及 `updated_r` 的 L2-norm 平方和！
   - **Pass 2（CTA 内完成 RMSNorm + Sinkhorn + 可选 MXFP8 Quant）**：
     - Warp 归约 `sum_sq` → 计算 `inv_rms`，遍历 SMEM `collapsed[5120]` 乘以 `weight` 写出 `y_bf16`；
     - 若下游接受 MXFP8（`y_fp8 != nullptr`），同一遍对每 32 维做 warp-shuffle max-abs 计算 `UE8M0` scale，直接以 **FlashInfer swizzled 128×4 布局** 写出 `y_fp8` 和 `y_sf`（同步消除 Session 2 的独立 `MXFP8QuantizeSwizzledKernel`！）；
     - 同步由 warp 0 对归约后的 24 维 `proj[0..23]` 执行 RMS 归一化、缩放加偏置、`sigmoid` 与 **20 轮寄存器内 Sinkhorn-Knopp 迭代**，直接写出下一子层 `(next_pre[4], next_post[4], next_comb[4,4])`！
3. **收益估算**：
   - 将 4 次全局读写 `[9216, 4, 5120]` 合并为 **1 次读 + 1 次写**，L2 命中全部 `fn` 权重；
   - 单次调用耗时从 `0.57 + 0.53 + 0.35 + 0.05 = 1.50 ms` 压降至 **~0.45–0.55 ms**（40 次/step：**60.5 ms → ~18–22 ms/step**，净省 **~38–42 ms/step**！）。

---

### 3.2 子任务 3B：SM120 V4.1 Candidate Indexer 稀疏化（面向长上下文 128k–1M & Decode 节点）

#### 根因精确定位
- 在 [v41_indexer/__init__.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/attention/dsv4/v41_indexer/__init__.py#L152-L170) 中：
  ```python
  # Stays strict SM100 on purpose: the sparse-table path needs DeepGEMM's
  # paged sparse mqa-logits, whose kernels assert arch == 10
  if not is_sm100() or candidate_topk_blocks <= 0:
      return dense_blocks, dense_blocks
  ```
- 在 DeepSeek-V4.1-Flash 中，layer 20 是 `candidate_source_layer_id`（发布 `candidate_topk_blocks = 2048`，`block_size = 8`，即最多 16,384 个候选 KV 槽位），layers 24 / 28 / 32 / 36 是 candidate consumers：
  - **B300 (SM103)** 使用 `SparseTableBackend`：通过 DeepGEMM 的 `paged_sparse_mqa_logits` 按块表间接打分，消费层计算量恒定在 $O(2048 \times 8)$，不随上下文长度 $L$ 增长；
  - **PRO 6000 (SM120)** 回退到 `DenseBlocksBackend`：在长上下文（128k–1M）下无法直接对 sparse block 表做 paged MQA logits，被迫对全序列或大范围 compact 拷贝打分，导致 Decode 节点与长上下文全层 Prefill 延迟随上下文线性劣化。

#### 最优实现方案

##### Step 3B-1（核心改造，DeepGEMM + SGLang）：为 SM120 补齐 `paged_sparse_mqa_logits` 并解锁 `SparseTableBackend`
1. **DeepGEMM 侧（`DeepGEMM` 仓库）**：
   - 以现有已验证可用的 `deep_gemm::legacy::sm120_fp4_mqa_logits`（SM120 FP8×FP4 MQA logits 内核，实测 32k 单层仅 0.55 ms）为底座，新增 `sm120_fp4_paged_sparse_mqa_logits`（或为其增加 `candidate_block_ids` 模板分支）：
     - 在 K-tile 遍历循环中，将原先连续的逻辑块索引 `kv_blk = tile_idx` 替换为间接查表 `phys_blk = candidate_block_ids[req_id, tile_idx]`（跳过 `-1` padding，直接定位 `block_size=8` 连续的 FP4 Indexer-K 槽位及 scale）；
     - 保持 SM120 兼容的 `split_kv = 128` 调度元数据（复用 [deepseek_v4_backend.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L1674-L1682) 中已有的 `force_deep_gemm_metadata` 路径）；
     - 解除 `paged_sparse_mqa_logits` 中对 `arch == 10` 的硬断言，注册 `arch == 12`（SM120）分发。
2. **SGLang 侧**：
   - 将 [v41_indexer/__init__.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/attention/dsv4/v41_indexer/__init__.py#L157) 的门控由 `if not is_sm100()` 放宽为 `if not is_sm100_or_newer()`（配合 `DEEPGEMM_PAGED_SPARSE_MQA_LOGITS` 能力探测）；
   - 验证 [sparse_table.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/attention/dsv4/v41_indexer/sparse_table.py) 在 SM120 上 Prefill（publish + consume）和 Decode（CUDA Graph 捕获兼容）两条路径的端到端正确性。

##### Step 3B-2（轻量化增效）：评估 SM120 `Prefill Lite-TopK` 融合算子
- 在 [v41_indexer/__init__.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/attention/dsv4/v41_indexer/__init__.py#L97-L110) 中，当前 `use_prefill_lite_topk` 要求 `selector.backend.is_sgl_kernel()`，而部署脚本使用了 `--dsa-topk-backend flashinfer`，因此走的是未融合的 `device_batched_topk_kernel`（32k 下 1.84 ms/step，128k+ 下随序列长度增长）。
- 验证在 SM120 上支持 `SGLANG_OPT_USE_PREFILL_LITE_TOPK=1`（或将 `litetopk_prefill` 从 `sgl_kernel` 门控解耦为独立优化开关），在 64k–256k 长上下文 prefill 下实测对比 `litetopk_prefill` vs `flashinfer` Top-K 耗时与召回率。

### 3.3 关键代码位置与验收标准
- **mHC 文件**：[deepseek_v4_mhc.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4_mhc.py)、[mhc_post_combine_norm_prefill.cuh](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh)、新增 `mhc_mega_sm120.cuh` + `mhc_mega_sm120.py`
- **Indexer 文件**：[v41_indexer/__init__.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/attention/dsv4/v41_indexer/__init__.py)、[sparse_table.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/attention/dsv4/v41_indexer/sparse_table.py)、`DeepGEMM` 中 SM120 FP4 MQA logits 内核
- **验收指标**：
  - **mHC**：数值误差与原 4-kernel 路径一致（BF16 max abs diff ≤ 1 ULP / cosine > 0.99999）；单步 mHC 总耗时从 **60.5 ms → ≤ 22 ms**；
  - **Indexer**：在 128k / 256k 上下文全层（40 层）Prefill 与 Decode 基准中，`SparseTableBackend` 在 SM120 稳定运行且 CUDA Graph 捕获无报错，消费层 Indexer 耗时相比 `DenseBlocksBackend` 显著下降且 Top-K 索引完全一致。

---

## 4. 多 Session 并行开发与集成验证规范

### 4.1 仓库与文件修改边界（零冲突并行）

| Session | 独占修改模块 | 依赖关系 | 建议推进顺序 |
| :--- | :--- | :--- | :--- |
| **Session 1** | `flash_mla_sm120.py`, `deepseek_v4_backend.py` (SM120 分支), `flashinfer_llc` (`cute_prefill/`) | 独立，无前置依赖 | 先落地 **1A** 快速拿 +105 ms/step，再推进 **1B** 原生内核 |
| **Session 2** | `fp8_utils.py`, `fp8.py`, `deepseek_v4.py` (`wo_a` 分支) | 独立；2C 的 RMSNorm+MXFP8 可复用 Session 3A-2 的 `y_fp8` 输出接口 | 先落地 **2A** 修复默认退化，再推进 **2B** (`wo_a` MXFP8) 与 **2C** |
| **Session 3** | `deepseek_v4_mhc.py`, `kernels/jit/csrc/deepseek_v4/mhc_*`, `v41_indexer/`, `DeepGEMM` | 独立；3A-2 的 `y_fp8` 输出协议遵循现有 `Mxfp8SwizzledInput` | 先落地 **3A-1** + **3A-2** 拿 ~40 ms/step，再推进 **3B** 攻克长上下文与 Decode |

### 4.2 统一远端验证基准（`kis-qy-llc-test-pro6000-decode-0`，GPU 0,1）
每个 Session 完成后均按以下统一口径在 PRO 6000 上回归验证：
1. **正确性验证**：
   - 单算子 UT（对比 BF16 / 原路径精度，检查 `NaN/Inf`、边界长度如 `T=1, 64, 65, 1024, 9216` 及 `topk=0`）；
   - 服务级精度验证（固定 seed 输出一致性 / KL 一致性测试 / PD 跨卡互联测试）。
2. **性能回归基准（与本文档第 0.2 节同口径）**：
   - 使用原始**配置 0 启动脚本**（注意验证 Session 2 后无需手写 `--fp8-gemm-backend`）；
   - 压测随机无缓存 `len=16384 (reqs=16, conc=8)` 与 `len=32768 (reqs=12, conc=8)`，同时加测长上下文 `len=131072 (reqs=4, conc=4)`；
   - 开启 `--admin-api-key` + `SGLANG_TORCH_PROFILER_DIR` 抓取 3-step profile，确认目标模块耗时达到预期目标且无新引入的同步气泡或回退内核。
