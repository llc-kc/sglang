# DeepSeek-V4.1-Flash 4× RTX PRO 6000 (SM120) TP4+CP4+EP4 极致性能优化分析与模块级验证报告

> **测试与验证平台**：`kis-qy-llc-test-pro6000-decode-0` 前 4 卡（4× NVIDIA RTX PRO 6000 Blackwell Server Edition，SM120，96 GB GDDR7/卡，188 SMs，128 MB L2，无 NVLink；PCIe Gen5 x16 拓扑为 `(GPU0, GPU1)` PIX、`(GPU2, GPU3)` PIX、跨组 `{0,1}↔{2,3}` NODE，全部 GPU 对支持 P2P `OK`，NIC1 `mlx5_bond0x` 与 GPU0/1 为 PIX、NIC2 `mlx5_bond1x` 与 GPU2/3 为 PIX）。
>
> **软件栈基线**：PyTorch `2.15.0+cu134`（CUDA `13.4`）、FlashInfer `0.7.7`、Triton `3.9.0`、NCCL `2.30.7`、`sglang` 分支 `pro_opt_v1.0.1.v41_cache`（HEAD `0ea12e1e03`）。
>
> **模型配置**：`DeepSeek-V4.1-Flash-1214`（`--dsv41-encoder-only-prefill` 激活 layers `0..19` 完整计算 + layer `20` KV/Index-K 边界层，共 20 层 Attention+MoE、4 个 KV 源层 `[2,8,14,20]`、3 个 Indexer 评分层 `[2,8,14]`、2 个 Engram 层 `[1,14]`；`H=64, D=512, q_lora=1280, o_lora=1024, o_groups=8, hidden=5120, moe_inter=2304, 384 experts, top_k=6, swa=128, index_heads=32, index_topk=512, hc_mult=4`；`SGLANG_DSV4_KV_LAYOUT=v41`，每 full token 仅占 `890 B`，KV 池容量 `36.43M tokens`，静态权重加载后每卡余 `21.86 GB` 可用显存）。
>
> **优化双目标**：
> - **核心目标 B（最高优先级）**：**64k–128k 输入长度、90%–95% KV Cache 命中率**下的极限吞吐（有效 tok/s 与低并发 TTFT）。
> - **重要目标 A**：**64k–128k 输入长度、0% KV Cache 命中率**打满 Prefill 的极限吞吐。

---

## 0. 实测基线与端到端收益总览

### 0.1 4× RTX PRO 6000（TP4+CP4+EP4）参考配置实测吞吐基线

| 测试场景 | 输入长度 | 实测缓存命中率 | 并发 / Uncached Tokens | 实测耗时 | 4 卡有效吞吐 (`effective tok/s`) | 4 卡 Uncached 计算吞吐 (`tok/s`) | 单卡 Uncached 吞吐 (`tok/s/GPU`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1: 64k 无缓存（无 Prof）** | 60k–64k | 0.0% | `conc=6` (361.7k) | 8.997 s | 40,206 | **40,206** | **10,051** |
| **A2: 128k 无缓存（无 Prof）** | 121k–128k | 0.0% | `conc=4` (484.9k) | 13.820 s | 35,085 | **35,085** | **8,771** |
| **B1: 64k 高命中（主目标）** | 64k | **92.4%** | `conc=6` (29.95k unc) | 0.850 s | **461,584** | 35,229 | 8,807（比 A1 低 12.4%） |
| **B2-c4: 128k 95% 命中满批（主目标）** | 128k | **95.2%** | `conc=4` (25.09k unc) | 0.768 s | **681,691** | 32,652 | 8,163（比 A1 低 18.8%） |
| **B2-c1: 128k 95% 命中单并发（主目标）** | 128k | **95.2%** | `conc=1` (6.27k unc) | 0.221 s | **591,447** | 28,329 | 7,082（比 A1 低 29.5%） |
| **B-极高命中探测（99.9%）** | 128k | 99.9% | `conc=4` (仅 512 SWA replay) | 0.280 s | 1,872,689 | 1,831 | 暴露了 **280 ms 固定调度/框架底噪** |

### 0.2 Torch Profiler 真实 GPU Kernel 耗时拆解（0% 命中 vs 92.4%–95% 高命中）

| 模块 / Kernel 类别 | `zero128`（128k 0% 命中，3 步均值，**714.2 ms/step**） | `hit64`（64k 92.4% 命中，3 步均值） | `hit128_95pct`（128k 95% 命中，2 步合计 678.4 ms GPU） | 高命中下变化特征 |
| :--- | :---: | :---: | :---: | :--- |
| **MoE (`cake_megamoe_m128_copier`)** | **256.3 ms (36.2%)** | 36.8% | **37.2%** | 第一大瓶颈！实测比均匀路由慢 **+4.0 ms/层（+80 ms/step）** |
| **Attention (`sparse_mla_prefill_kernel`)** | **147.8 ms (20.8%)** | 20.7% | **20.5%** | 第二大瓶颈！18 层 `extra_fp4=True` 回退 `PREFILL_SG` BF16 QK |
| **NCCL 通信（全部退化 `RING_LL` + `SHM`）** | **99.8 ms (14.1%)** | 13.9% | **13.7%** | 第三大瓶颈！含 2×Engram AR (32.8ms) + Embed AR (13.8ms) + 4×Comp AG (30.1ms) |
| **Dense MXFP8 GEMM (`b12x` 锁定未调优)** | **76.7 ms (10.8%)** | 11.3% | **10.6%** | `pin_tactic=True` 禁用 `cudnn`/`cutlass` 调优 |
| **mHC（4 个未融合核）** | **46.9 ms (6.6%)** | 6.4% | **6.0%** | `or cfg.cp_prefill` 误杀了已写好的 `mhc_mega_sm120`！ |
| **PyTorch 逐算子量化 / Elementwise** | **29.4 ms (4.2%)** | 4.0% | **3.4%** | 主体是 `cake_staging.py` 5 个逐算子 `at::native::*`（~18–24 ms/step） |
| **`wo_a` BF16 SM80 GEMM (`torch.einsum`)** | **23.2 ms (3.3%)** | 3.0% | **3.4%** | 权重反量化为 BF16 + CP4 `G=8` 错过快速路径 |
| **Engram Host UVA Gather** | **9.4 ms (1.3%)** | 1.4% | **1.5%** | 阻塞式 PCIe UVA 随机读（SM120 硬编码 `ROWS=1`） |
| **Indexer (`mqa_logits`) + TopK (`CUB`)** | **7.1 ms (1.0%)** | 0.9% | **2.3%（↑2.3×！）** | **95% 命中下每 Q 注意全量 64k KV（无三角减半），优化其它项后跃升至 6%–8%！** |
| **RoPE + Quant + CP_Reorder + SiLU** | **11.4 ms (1.7%)** | 1.5% | **1.3%** | 小粒度融合与 Triton→CUDA 空间 |
| **GPU 空闲气泡（CPU/调度/Radix 匹配）** | **0.8%（5.9 ms/step）** | **14.0%（80 ms/step！）** | **5.6%（20 ms/step！）** | **90–95% 高命中专属大杀手：1–2 步即结束导致 CPU 气泡剧增！** |

---

## 1. 按性能提升幅度排序的优化点全景总表

> 下表严格按**实测验证的端到端潜在性能提升幅度**从大到小排序，并明确区分**目标 B（64k–128k 90–95% 高命中，最重要）**与**目标 A（64k–128k 0% 命中）**的收益、精度影响及落地阶段。

| 排名 | 优化方向 | 模块级实测加速比（4× PRO 6000） | 目标 B 收益：128k 95% 命中 (`c4: 768ms` / `c1: 221ms`) | 目标 A 收益：128k 0% 命中 (`714ms/step`) | 精度影响 | 参考 B300 / 超越 B300 | 落地难度 |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **#1** | **MoE & EP4 全栈重架构**：① 融合 CUDA/Triton `cake_staging`；② 开启 EPLB 冗余专家消除负载不均衡；③ CAKE MegaMoE FP8/MXFP8 Combine + `-DMOE_SHARED_EXPERT=1`（或 TBO 双微批 `Dedup FP8+FP8 A2A + cutlass_fused_moe`） | Staging **22.6×** (`0.918→0.041ms`)；不均衡占 **+80ms**；本地 `cutlass_fused_moe` `6.04ms/L` + `Dedup FP8+FP8 A2A` `4.17ms/L`（TBO 理论下界 `~6.5ms/L`） | **c4: -95 ~ -130 ms**<br>(**+14% ~ +20%**)<br>**c1: -20 ~ -32 ms**<br>(**+10% ~ +17%**) | **-110 ~ -145 ms/step**<br>(**+18% ~ +25%**) | ①② 无损；<br>③ FP8 Combine **极轻微有损** (`cos>0.9993`) | 参考 B300 `COMBINE_DTYPE=mxfp8` + Shared 融合；针对 PCIe 无 NVLink 定制 TBO/EPLB | ①② **低**；<br>③ **中–高** |
| **#2** | **SM120 `v41` Attention 接入 FlashInfer 0.7.7 内置 `cake_dsv41_mixed`（并进一步融合 `Mega` RoPE）** | `7168`: `8.993→2.645ms/L` (**3.40×**)<br>`6400`: `8.173→2.369ms/L` (**3.45×**)<br>`1600`: `2.097→0.670ms/L` (**3.13×**) | **c4: -95 ~ -105 ms**<br>(**+14% ~ +16%**)<br>**c1: -25.7 ms**<br>(**+13%**) | **-100 ~ -114 ms/step**<br>(**+16% ~ +19%**) | **完全无损**（BF16 精度计算，原生支持 `V41_FP4`，零转换显存，兼容 PD！） | **超越旧方案**：比 FP4→FP8 转 `cute_prefill` 还快 **22%**！ | **极低**（FlashInfer 已内置，SGLang ~20 行接入！） |
| **#3** | **NCCL PCIe 拓扑修复 + CP4 冗余通信消除**：① `NCCL_P2P_LEVEL=SYS`+`Simple`+`16ch`；② Engram `replication="per_node"`；③ Compressor 本地投影 `wkv` 再 AG（10×–20× 减量）+ 融合 CUDA `c2/c1.cuh`；④ `embed_tokens` CP-local/全卡复制；⑤ SWA KV FP8 AG | NCCL `99.8 → 7.1~13.6ms/step` (**7.3×–14×**!)；Ratio-2 Fused Compressor `1.076→0.128ms/L` (**8.41×**!) | **c4: -73 ~ -80 ms**<br>(**+10.5% ~ +11.5%**)<br>**c1: -19 ~ -21 ms**<br>(**+9.5% ~ +10.5%**) | **-82 ~ -90 ms/step**<br>(**+13% ~ +14.5%**) | ①–④ **完全无损**；<br>⑤ FP8 SWA AG **极轻微有损**（本就存 FP8） | 专攻 SM120 PCIe + CP4 特有通信退化 | ①② **零代码**；<br>③④⑤ **低–中** |
| **#4** | **【高命中核心专属】CPU/调度/Radix 匹配气泡消除 + PD Mooncake 多卡 RDMA 与 Decode 端 Prefix Cache** | `hit64` 空闲气泡 **14.0%（80ms）**，`hit128` 气泡 **5.6%（20ms）**；99.9% 命中仍耗时 **280ms**；PD 单卡 TCP `118MB/req` 在 1.5M+ tok/s 下直接打爆带宽 | **气泡消除：+5% ~ +14%**<br>**PD 传输：4×–20× 带宽解除硬墙！** | **+1% ~ +1.5%**（0% 命中 GPU busy 已 99.2%） | **完全无损** | 90–95% 高命中与 PD 分离场景的核心系统瓶颈 | RDMA+多卡 **零代码**；调度/Decode Cache **中** |
| **#5** | **解除 `cfg.cp_prefill` 误杀，解锁 `mhc_mega_sm120` + 持久化 `ctas_per_sm=2` + `closed_seam` + 融合 MXFP8 输出** | `50.3ms → 25.37ms/step` (**2.0×**，`cos=1.000000`，`100%` 字节一致)；`ctas=2` 比 `ctas=0` 再快 **+9.1%** | **c4: -18 ~ -21 ms**<br>(**+2.5% ~ +2.8%**)<br>**c1: -5.0 ms**<br>(**+2.3%**) | **-22 ~ -25 ms/step**<br>(**+3.2% ~ +3.6%**) | **完全无损**（`cos=1.000000`，MXFP8 100% bit-match） | 对齐 B300 DeepGEMM `mega_mhc`，内核已在仓库中 | **极低**（改门控 + `_DEFAULT_CTAS_PER_SM=2`） |
| **#6** | **Dense MXFP8 GEMM 解锁 `cudnn`/`auto` 调优 + 重构 `wo_a` 高性能 SM120 融合内核** | Dense GEMM：`b12x(pin) 65.43 → cudnn/auto 51.43ms` (**1.27×**, 省 **14.0ms**!)；`wo_a` 实测证伪 `cutlass bmm_mxfp8` 仅 379 TFLOPS，定制融合 InvRoPE+MXFP8 BMM 可省 `12–14ms` | **c4: -12 ~ -25 ms**<br>(**+1.6% ~ +3.4%**)<br>**c1: -3.5 ~ -7 ms** | **-14 ms（立得）~ -28 ms/step**<br>(**+2.0% ~ +4.1%**) | Dense `cudnn` **无损**；`wo_a` MXFP8 **极轻微有损** (`cos=0.99929`) | 参考 B300 `mega_wo_a` + FlashInfer 自动调优 | Dense **极低**；`wo_a` **中** |
| **#7** | **【高命中 & 长上下文放大】Indexer + TopK 极致优化**：切 `--dsa-topk-backend sgl-kernel` + 移植 SM100 `litetopk_prefill/fp4_indexer.cuh` 至 SM120 + 粗细粒度索引 | `topk_transform_ragged_v2` 比 FlashInfer 快 **1.83×**；LiteTopK 6144 slab 使 TopK 快 **26.3×** (`3.58→0.14ms`) 并消除 `2.52 GB/step` HBM 读写 | **c4: -5 ~ -8 ms**（优化 #1–#6 后占比升至 **6–8%**；256k–1M 下达 **15–30%！**）<br>**c1: -2 ~ -3 ms** | **-2 ~ -6 ms/step** | `sgl-kernel` & `litetopk_prefill` **完全无损**（Exact BF16 Top-K）；步长采样为 **轻微有损** | 移植 B300/SM100 `litetopk_prefill` 至 SM120 `mma.mxf4` | 切 TopK **零代码**；移植 LiteTopK **中–高** |
| **#8** | **Engram CPU 异步 Staging（解锁 CP4 `EngramRowStager`）+ `ROWS=16` + 融合 Extend Hash** | 实测 `per_node` + `ROWS=16` UVA `16.8→1.67ms`；16 线程异步 Staging 重叠后 GPU 关键路径仅 **0.23 ms/step**（BIT-EQ，同时规避 `shmem_enabled=never` 的 TLB 退化！） | **c4: -7 ~ -9 ms**<br>**c1: -2.0 ms** | **-8 ~ -10 ms/step**（另不含 #3 中已省的 33ms AR） | **完全无损（BIT-EXACT）** | 移植 B300 Host Staging 并补齐 CP4 支持 | **低**（~20 行改造 `engram_staging.py`） |
| **#9** | **残余小算子融合与 Triton→CUDA 升级**：Q/InvRoPE 融合、CP `_interleave_rows` 融合进 KV Store、`moe_fused_gate` 直出 `int64` + SM120 `bf16_mega_gate`、`q_norm` 融合 | 消除 RoPE (`5.0ms`) + `_interleave_rows` (`1.8ms`) + `topk_ids.to(int64)` + `gate` + `q_norm` 合计 **8–12 ms/step** | **c4: -7 ~ -10 ms**<br>**c1: -2.5 ms** | **-8 ~ -12 ms/step**（占优化后 ~3–4%） | **完全无损** | 对齐 B300 `bf16_mega_gate` & `MegaAttention` | **中** |

> **端到端综合预期（去重累加，不含任何重复计算）**：
> - **第一阶段（零代码/低成本快赢，1–3 天可落地）**：接入 `cake_dsv41_mixed` + NCCL PCIe P2P 调优 + Engram `per_node`/CP4 Staging + 解锁 CP4 `mhc_mega_sm120` + 融合 `cake_staging` + Dense GEMM `cudnn` + `sgl-kernel` TopK + EPLB 冗余专家 → 单步从 **714 ms 降至 ~430–450 ms（端到端提速 ~1.60×–1.65×）**。
> - **第二阶段（核心内核与通信重构，1–3 周）**：叠加上 CP4 Compressor 本地投影 + `embed_tokens` 复制 + MoE EP4（FP8 Combine / TBO 流水线 + Shared 融合）+ `wo_a` MXFP8 定制核 + SM120 `litetopk_prefill` + 高命中调度/气泡消除 & RDMA 多卡传输：
>   - **目标 B（128k, 95% KV 命中, conc=4）**：单批 wall time 从 **768 ms → ~255–285 ms（2.7×–3.0×）**，有效吞吐从 **682k → ~1.84M–2.05M effective tok/s**；单并发 TTFT 从 **221 ms → ~78–92 ms（2.4×–2.8×）**！
>   - **目标 B（64k, 92.4% KV 命中, conc=6）**：有效吞吐从 **462k → ~1.25M–1.40M effective tok/s（2.7×–3.0×）**！
>   - **目标 A（64k–128k, 0% 命中）**：128k 吞吐从 **35.1k → ~82k–91k tok/s（2.34×–2.60×）**，64k 吞吐从 **40.2k → ~92k–102k tok/s**！

---

## 2. 逐项深度分析与 4× PRO 6000 模块级实测验证

---

### 优化 #1（收益最大，预计 -110 ~ -145 ms/step）：MoE & EP4 全栈重架构（Staging 融合 + EPLB + FP8 Combine / TBO 流水线 + Shared 融合）

#### 1.1 根因精确定位（Profiler + 源码 + 4 卡实测）
在 4× PRO 6000 基线中，MoE 相关耗时高达 **~280 ms/step（占总 GPU 时间 39.5%–40.3%）**，由 **4 个叠加问题** 导致：
1. **`cake_staging.py` 逐算子 PyTorch Eager 量化（占 ~18–24 ms/step）**：
   - FlashInfer 0.7.7 的 `flashinfer/moe_ep/backends/mega/kernel/sm120/mxfp4_mxfp8_bf16_cake/cake_staging.py` 中，`quantize_activations_k32()` 用纯 PyTorch 依次执行 `x.float()` → `abs()` → `amax()` → `div` → 位运算 → `mul` → `to(fp8)`，随后 `stage_inputs()` 再做 4 次独立 `Memcpy DtoD`（`x_fp8`, `x_sf`, `topk_ids`, `topk_weights`）。
   - SGLang [flashinfer_megamoe.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/moe/flashinfer_megamoe.py#L161) 还每层额外执行一次 `tensors.topk_ids.to(torch.int64)`。
2. **真实路由专家负载不均衡（占 +80.1 ms/step，+45% 劣化！）**：
   - 对比 4 卡均匀路由实测与真实模型 Torch Profiler（同为 `T_local=7168`，`transport_table=all_lsa`）：
     - 均匀路由 `cake_megamoe_m128_copier`：**8.81 ms/层（176.2 ms/step）**；
     - 真实推理 `cake_megamoe_m128_copier`（`SGLANG_SIMULATE_UNIFORM_EXPERTS=0`，未开 EPLB）：**12.81 ms/层（256.3 ms/step）**！
   - 原因：`cake_megamoe` 是全卡 188 SM 协作持久化内核（cooperative grid），任一 rank 出现热门专家就会拖慢全部 4 卡的 combine barrier；而当前 4 卡有 **21.86 GB/卡空闲显存**却未开启 `--enable-eplb` 与 `--ep-num-redundant-experts`！
3. **PCIe Gen5 上 BF16 Combine 流量过大 + `MOE_LSA_COPIERS=3` 限制**：
   - FlashInfer 编译日志显示当前内核参数为 `-DMOE_SHARED_EXPERT=0 -DMOE_LSA_COPIERS=3`：
     - 仅用 3 个 Copier CTA 通过 PCIe P2P 传输数据；
     - Combine 阶段回传 **BF16（10,240 B/tok）**，而 B300/SM100 已有 `SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE=mxfp8` 将 Combine 流量减半；
     - 实测 `transport_table="tuned"` 会误选 `all_gin`（25.4 ms/层，慢 **2.88×**），因此**切勿使用 `all_gin` 或 `tuned`**，保持 `all_lsa`（4 卡全对 P2P `OK`）才是正确传输方式。
4. **`shared_experts` 与 `flashinfer_megamoe` 完全串行执行**：
   - [deepseek_v2.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v2.py#L1134-L1143) 的 `_enable_a2a_moe` 漏掉了 `is_flashinfer_megamoe()`，使 `shared_experts`（`~17.6 ms/step`）与 `cake_megamoe` 串行；且 `cake_megamoe` 占满全部 188 SM，单纯用 side-stream 重叠实测效率仅 26.7%（省 5.4 ms/step），必须通过 `-DMOE_SHARED_EXPERT=1` 内核内融合或在 TBO 双微批中与 A2A 重叠才能吃满收益。

#### 1.2 4× RTX PRO 6000 模块级实测数据（`verify_moe_module.py`）

**A. 融合 Triton `cake_staging` vs FlashInfer Eager（100% Bitwise Exact！）**

| `T_local` | Baseline `stage_inputs` | **融合 Triton `quant+stage`** | **加速比** | **20 层/步节省** | 有效显存带宽 | 精度校验 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,600 | 0.171 ms | **0.032 ms** | **5.35×** | **2.79 ms** | 782 GB/s | **100% BITWISE** |
| 6,400 | 0.801 ms | **0.040 ms** | **20.19×** | **15.23 ms** | 2,527 GB/s | **100% BITWISE** |
| 7,168 | 0.918 ms | **0.041 ms** | **22.63×** | **17.55 ms** | 2,768 GB/s | **100% BITWISE** |

**B. 4 卡 EP4 MoE 计算下界与 PCIe Gen5 A2A 传输下界（开启 `NCCL_P2P_LEVEL=SYS` 后实测单向 P2P 达 `45.6 GB/s`！）**

| `T_local` | 真实 Profiler `cake_megamoe` | 均匀路由 `cake_megamoe` (`all_lsa`) | 本地 `cutlass_fused_moe` (96 experts) | `Dedup A2A` (FP8 Disp + BF16 Comb) | **`Dedup A2A` (FP8 Disp + FP8 Comb)** | **TBO 双微批理论下界** (`max(GEMM, FP8-A2A)`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,600 | ~3.3 ms/L | 2.61 ms/L | **1.85 ms/L** (37.5 ms/20L) | 1.41 ms/L (28.2 ms) | **0.99 ms/L** (19.7 ms) | **~2.0 ms/L (40 ms/20L)** |
| 6,400 | ~11.5 ms/L | 8.21 ms/L | **5.63 ms/L** (113.2 ms/20L) | 5.43 ms/L (108.6 ms) | **3.75 ms/L** (75.0 ms) | **~6.0 ms/L (120 ms/20L)** |
| 7,168 | **12.81 ms/L** (256.3 ms) | 8.81 ms/L (176.2 ms) | **6.04 ms/L** (121.5 ms/20L) | 6.06 ms/L (121.1 ms) | **4.17 ms/L** (83.3 ms) | **~6.5 ms/L (130 ms/20L)** |

*(注：未设 `NCCL_P2P_LEVEL=SYS` 时 `dist.all_to_all_single` 仅 `24.3 GB/s`；设 `NCCL_P2P_LEVEL=SYS` 后翻倍至 **`45.6 GB/s`**！同时验证了 `all_gin` 需 `24.6 ms/L`、`lsa_pairs` 需 `19.9 ms/L`，均远差于 `all_lsa` 的 `8.81 ms/L`。)*

#### 1.3 具体实施方案
1. **短期立得（-60 ~ -78 ms/step，零精度损失）**：
   - 将 `cake_staging.py` 的 `quantize_activations_k32 + 4×copy_` 替换为单次融合 CUDA/Triton 内核（或直接由 `mhc_mega_sm120` 写出 k32 MXFP8 至 MegaMoE workspace），立省 **17.6 ms/step**；
   - 开启 `--enable-eplb --ep-num-redundant-experts 16`（或 32，仅增 ~1.5–3 GB 显存/卡），利用空闲显存消除 4 卡热专家木桶效应（预计追回 **45–60 ms/step**）；
   - 开启 `NCCL_P2P_LEVEL=SYS`。
2. **中期深度重构（再省 -55 ~ -70 ms/step，极轻微精度损失）**：
   - **路线 A（升级 FlashInfer SM120 CAKE MegaMoE）**：① 为 SM120 CAKE 增加 **MXFP8/FP8 Combine**（对齐 SM100 `combine_dtype="mxfp8"`，Combine PCIe 流量减半，实测 `cos > 0.9993`）；② 开启并打通已预留编译宏 **`-DMOE_SHARED_EXPERT=1`**，在 MegaMoE 内核内融合共享专家（消除 17.6 ms/step 串行开销）；③ 调优 `MOE_LSA_COPIERS`（如 6–8 个）并按目标 rank 去重 dispatch/combine。
   - **路线 B（双微批 TBO + `Dedup FP8+FP8 A2A` + `cutlass_fused_moe`）**：在 Prefill 阶段将单步拆为 2 个微批（如 `2 × 3584 tok/GPU`），微批 A 的 `Dedup FP8+FP8 A2A`（`2.08 ms`）与微批 B 的 `cutlass_fused_moe`（`3.02 ms`）+ `shared_experts`（`0.45 ms`）双向异步重叠，总耗时压至 `~6.5 ms/层`（`~130 ms/step`），**较当前 `256.3 + 18.4 = 274.7 ms` 接近翻倍提速**！

---

### 优化 #2（性价比最高，预计 -100 ~ -114 ms/step，极低改动！）：SM120 `v41` Attention 接入 FlashInfer 内置 `cake_dsv41_mixed`

#### 2.1 根因精确定位与重大突破发现
- 在当前代码 [flash_mla_sm120.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/ops/attention/flash_mla_sm120.py#L372-L415) 中，18 个压缩层以 `extra_fp4=True` 调用 `_sparse_mla_sm120_paged_attention`，被 FlashInfer `prefill_dispatch.cu:28` 的 `&& !m.extra_fp4` 拒之门外，跌落到单组 `PREFILL_SG` BF16 QK 慢路径（**8.05–8.99 ms/层**，18 层合计 **145–162 ms/step**，占总 GPU 时间 **20.5%–20.8%**）。
- **本次审计与实测的重大发现**：已安装的 **FlashInfer `0.7.7` 已经内置了专门为 SM120 DeepSeek-V4.1 混合缓存（`V41_FP8` main 528B + `V41_FP4` extra 288B）生成的原生 CAKE 内核**——`flashinfer.mla._sparse_mla_sm120.cake_dsv41_mixed`（入口 `cake_sparse_mla_sm120_dsv41_mixed_decode` / `SparseMLASm120Wrapper(..., backend="cake")`），支持 `heads=64`、`runtime_page=256`、`compute_precision="bf16"`，且**完全未被 SGLang 接入**！

#### 2.2 RTX PRO 6000 模块级实测数据（`verify_attn_module.py`，`H=64, D=512, swa_k=128, ext_k=512, page_size=256`，128k 池）

| `T_local` | Baseline (`extra_fp4=True` `PREFILL_SG`) | **方案 B（最强！）：FlashInfer 内置 `cake_dsv41_mixed`（原生 FP4 extra）** | 方案 A：Touched-Page FP4→FP8 + `cute_prefill` | 方案 C：`V41_NEW` (`ue8m0_g32_inline`) + `cute_prefill` | `Wrapper.run_mega`（融合 Q-RoPE + InvRoPE + FP8 输出） |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1,600** (128k 95% c1) | 2.097 ms (18L=37.7ms) | **0.670 ms（3.13×！18L=12.1ms，省 25.7ms）** | 0.855 ms（2.45×，省 22.4ms） | 0.756 ms（2.77×） | 0.781 ms（inline）/ 0.884 ms（footer） |
| **6,400** (128k 95% c4) | 8.173 ms (18L=147.1ms) | **2.369 ms（3.45×！18L=42.6ms，省 104.5ms）** | 3.044 ms（2.68×，省 92.3ms） | 2.669 ms（3.06×） | 2.775 ms（inline）/ 3.139 ms（footer） |
| **7,168** (128k 0% c2) | 8.993 ms (18L=161.9ms) | **2.645 ms（3.40×！18L=47.6ms，省 114.3ms）** | 3.401 ms（2.64×，省 100.7ms） | 2.974 ms（3.02×） | 3.126 ms（inline）/ 3.510 ms（footer） |
| **精度对比 FP32 Oracle** | `cos=0.99925, rel_L2=0.0388` | **`cos=0.99925, rel_L2=0.0390`（与 Baseline 同级无损！）** | `cos=0.99925`（vs Base `cos=1.000000`） | `cos=1.000000` vs 1A | 含 RoPE+FP8 融合 |

*(注：方案 A 的 256 页 64k extra KV 的 Triton FP4→FP8 转换实测仅需 `0.0409 ms`，6 层共享摊销 `0.0068 ms/层`；但方案 B **`cake_dsv41_mixed` 无需任何转换、零额外显存、原生读取 `V41_FP4`，且比方案 A 快 22%、比 `V41_NEW` 快 11%！**)*

#### 2.3 具体实施方案
1. **立即落地（~20 行 SGLang 改动，零 FlashInfer 重编，100% 兼容 PD 协议）**：
   - 在 [flash_mla_sm120.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/ops/attention/flash_mla_sm120.py#L296-L380) 的 `_flash_mla_flashinfer_dsv41()` 中，当 `extra_fp4=True` 且 `kv_layout == KVLayout.V41_FP8` 时，直接分发至 `flashinfer.mla._sparse_mla_sm120.cake_dsv41_mixed.cake_sparse_mla_sm120_dsv41_mixed_decode`（`num_splits=1`，自动选中最优 variant `sa+ip+pw+el+e2m1_nomul`）。
   - **单步直省 `104.5–114.3 ms/step`**（128k 95% 命中 conc=1 直省 `25.7 ms`）！
2. **进阶融合（额外红利）**：
   - 为 `cake_dsv41_mixed` 或 `cute_prefill/prefill_fp8.cuh`（`Mega=true`）打通 Q-RoPE + Output InvRoPE + MXFP8 输出融合（消除每层独立 `deepseek_rope_kernel` ~5.0 ms/step 并直接喂给下游 `wo_a` MXFP8）。

---

### 优化 #3（预计 -82 ~ -90 ms/step，且大部分零代码/低代码）：NCCL PCIe 拓扑修复 + CP4 冗余通信彻底消除

#### 3.1 根因精确定位（Profiler + NCCL Init 日志实证）
基线中 NCCL 耗时高达 **99.8 ms/step（14.1%）**，经 4 卡实测揪出 **5 重叠加浪费**：
1. **NCCL 未开 `NCCL_P2P_LEVEL=SYS` 导致跨 PCIe Host Bridge 退化为 CPU `SHM/direct`（仅 4 通道、`RING_LL` 协议！）**：
   - NCCL 初始化日志实证：默认配置下 `1->2` 和 `3->0` 走 `SHM/direct`（CPU 内存拷贝中转），仅开 4 channels，BusBW 仅 **29–32 GB/s**；
   - 加上 **`NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=16`** 后，全部 4 卡切为 16 通道 **`P2P/CUMEM`**，BusBW 飙升至 **41–42 GB/s（+31% ~ +40% 零代码提速！）**。
2. **Engram `replication="none"` 引发 2 次 352 MB 全量 BF16 AllReduce（占 32.8 ms/step = 4.6%！）**：
   - [engram.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/engram.py#L1662-L1673) 在 CP4 下先 AllGather 全量 `T_global` 个 hash IDs，再对 `[28672, 24, 256]` BF16（**352.3 MB**）做 TP AllReduce，**然后直接扔掉 75% 的结果**！
   - 改为 `--engram-config '{"placement": "cpu", "replication": "per_node"}'` 后，4 卡共享同一份主机内存 `memfd`（**总 Host RAM 占用完全不变 = 1×！**），2 次 AllReduce + 2 次 hash AllGather **直接归零（-33.2 ms/step）**！
3. **CP4 压缩器 AllGather 全量 5120 维 `x` + 运行未融合 PyTorch（占 30.1 + 3.8 = 33.9 ms/step = 4.8%！）**：
   - [deepseek_v4_backend.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L3787-L3793) 在 4 个 KV 源层（2, 8, 14, 20）直接 AllGather 全量 `[28672, 5120]` BF16（**293.6 MB × 4 = 1.17 GB/step**），并在 4 卡重复执行未融合 `_low_ratio_compress_torch`！
   - **优化**：每卡先在本地对 `T_local` 投影 `wkv`（512 维，**4× 更少 GEMM**），再仅 AllGather `[28672, 512]`（**10× 更小**，若 FP8 则 **20× 更小**），随后改用仓库现成的融合 CUDA 核 `c2_prefill_norm_rope_store` / `c1_decode_norm_rope_store` + `index_k_norm_rope_pack_store`！
4. **`embed_tokens` 对全量 `28,672` tokens 做 AllReduce（占 13.8 ms/step = 1.9%！）**：
   - `VocabParallelEmbedding` 在 CP4 下对全局 `[28672, 5120]` BF16（293.6 MB）做 AllReduce，耗时 `13.78 ms`；
   - **优化 A**：先按 CP 切片再对本地 `[7168, 5120]` 做 AllReduce（降至 `2.68 ms`，省 `11.1 ms`）；
   - **优化 B（推荐！）**：`embed_tokens` 全表仅 `129,280 × 5,120 × 2B = 1.32 GB`（当前有 21.86 GB 空闲显存！），直接全卡复制后 **AllReduce 归零（省 `13.78 ms/step`）**！
5. **20 层 SWA KV AllGather 改用 FP8 传输（省 7.4–9.6 ms/step）**：
   - SWA KV 在存入 `RequestWindow` 时本身就会被量化为 `V41_FP8`（`E4M3 + UE8M0_g32`）；若每卡本地先做 `Norm + RoPE + V41_FP8 量化`（或 FP8 压缩），再 AllGather 528B/tok（vs BF16 1024B/tok），20 层 AllGather 流量直接减半（**从 15.56 ms → 5.94 ms，无额外精度损失！**），且省去 4 卡重复做 20 层全量 Norm+RoPE！

#### 3.2 4× RTX PRO 6000 实测验证数据（`verify_comm_indexer_engram.py`）

| 通信项（单步调用次数） | 基线默认 NCCL (`SHM` 4ch) @ `T=28672` | 仅加 `NCCL_P2P_LEVEL=SYS + Simple + 16ch` | 优化后架构 + 调优 NCCL（BF16 KV / **FP8 KV**） | **单步净省 (`T=28672`)** | **单步净省 (`T=25600` 95% hit c4)** | **单步净省 (`T=6400` 95% hit c1)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2× Engram AR (`24×256`) + 2× IDs AG** | **33.15 ms** | 25.62 ms | **0.00 ms** (`per_node`) | **-33.15 ms** | **-29.69 ms** | **-7.63 ms** |
| **4× Compressor `x` AG (`5120→512`)** | **30.12 ms** | 21.55 ms | **2.26 ms** / **1.19 ms** | **-27.86 ~ -28.93 ms** | **-24.86 ~ -25.80 ms** | **-6.26 ~ -6.50 ms** |
| **1× `embed_tokens` AR (`5120`)** | **13.78 ms** | 10.55 ms | **2.68 ms** (CP-local) / **0.00 ms** (复制) | **-11.10 ~ -13.78 ms** | **-10.00 ~ -12.40 ms** | **-2.53 ~ -3.15 ms** |
| **20× SWA KV AG (`512`)** | **15.56 ms** | 11.32 ms | 11.32 ms / **5.94 ms** | **-4.24 ~ -9.62 ms** | **-3.80 ~ -8.52 ms** | **-1.04 ~ -2.24 ms** |
| **NCCL 合计** | **92.61 ms** | **69.04 ms** | **16.26 ms / 7.13 ms** | **-76.4 ~ -85.5 ms** | **-68.4 ~ -76.4 ms** | **-17.5 ~ -19.5 ms** |
| **+ 4× Ratio-2 压缩器融合 CUDA (`c2.cuh`)** | 4.30 ms (`1.076ms/L`) | 4.30 ms | **0.51 ms** (`0.128ms/L`, **8.41×**) | **-3.79 ms** | **-3.33 ms** | **-0.93 ms** |

---

### 优化 #4（【主目标 90–95% 高命中专属】）：CPU/调度/Radix 匹配气泡消除 + PD Mooncake 多卡 RDMA 与 Decode 端 Prefix Cache

#### 4.1 为什么这是 90%–95% 高命中场景的生死瓶颈？
1. **实测 GPU 空闲气泡随命中率飙升**：
   - 0% 命中（`zero128`）：每个请求跑 9–18 个满步，GPU 利用率 **99.2%**（仅 5.9 ms 气泡）；
   - **95% 命中（`hit128_95pct`）**：请求 1 步完成，GPU 利用率降至 **94.4%**（气泡 **20 ms/step**）；
   - **92.4% 命中（`hit64`）**：GPU 利用率骤降至 **86.0%**（**80 ms/step = 14.0% 算力白白空转！**，实测主气泡为步骤间 194 ms 的 Host 调度/Radix 匹配 + `HtoD` 等待）；
   - **99.9% 命中极限测试**：4 个 128k 请求仅需算 512 个 SWA replay token，但端到端仍耗时 **280 ms**！
   - **更严峻的放大效应**：当 #1–#3 优化将 GPU 计算从 640 ms 压至 **~250 ms** 后，原本的 80–120 ms CPU/调度底噪占比会从 14% 暴涨至 **30%–40%**！
2. **PD 分离下 Mooncake KV 传输在 90–95% 高命中下成为硬墙（源码定位）**：
   - [deepseek_v4_hook.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L397) 禁止 `--dsv41-encoder-only-prefill` 的 Decode 端开启 Radix Cache，导致即使 Prefill 命中 **95%**，Mooncake 仍必须把 **100% 全量 64k–128k KV（`v41` 布局下 128k = `118 MB/请求`）** 传给 Decode！
   - 更致命的是 [environ.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/environ.py#L893) 默认 **`SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=0`**，导致 CP1/2/3 全部空转，**100% KV 传输全挤在 GPU0 一张卡上**；且参考脚本开了 **`MC_FORCE_TCP=1`**，白白浪费了与 GPU0/1、GPU2/3 呈 PIX 直连的高速 RDMA 网卡（`mlx5_bond0x`, `mlx5_bond1x`）！
   - 算一笔账：优化后 128k 95% 命中有效吞吐达 **1.8M–2.0M tok/s ≈ 15 req/s**，全量 KV 传输带宽需求 = `15 × 118 MB = 1.77 GB/s`（若为 64k 或并发突发则需 `3–5 GB/s`），单卡 TCP 直接卡死流水线！

#### 4.2 具体实施方案
1. **PD KV 传输解除硬墙（高命中吞吐翻倍前提）**：
   - **立即可配（零代码）**：关闭 `MC_FORCE_TCP=1`，启用 RDMA（`--disaggregation-transfer-backend mooncake --disaggregation-ib-device mlx5_bond0x,mlx5_bond1x`）并开启 **`export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1`**（将待传 KV 页按 4 个 CP rank 均匀条带化，利用 GPU0/1→NIC1 + GPU2/3→NIC2 双通道并发，带宽提速 **2×–4×**）；
   - 确保 `SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1`（默认开）配合提前 bootstrap，让 95% 命中的前缀 KV 在 5% 后缀计算开始前即并行 RDMA 发送，实现 **通信 100% 掩盖**；
   - **架构级突破（10×–20× 传输减量）**：为 `--dsv41-encoder-only-prefill` 解锁 Decode 端 Radix Prefix Cache（仅同步 4 个 KV 源层和 Index-K 的前缀树元数据），使 95% 命中请求仅传输 **5% 新增后缀（`~6 MB` vs `118 MB`）**！
2. **消除高命中 CPU/调度/Metadata 气泡（+5% ~ +14% 实得吞吐）**：
   - **Overlap Scheduler & 异步 Metadata Prep**：在当前 Prefill step 的 GPU 计算期间，CPU 后台线程提前完成下一批请求的 Radix Tree 匹配、`make_core_attn_metadata`、`RequestWindow` 索引构建与 `HtoD` 拷贝（避免在步骤间串行卡顿 20–194 ms）；
   - **批量 Token ID 传递与零拷贝 Tokenizer**：高命中下每请求 64k–128k 文本的 HTTP JSON 反序列化与多进程 IPC 拷贝（`tokenizer_worker_num=8`）占比极高，开启 `--enable-token-space-processor` / 共享内存零拷贝 IPC 与 Rust 侧分词流水线；
   - **动态 `chunked_prefill_size` 适配**：90–95% 命中时单请求仅 `3.2k–12.8k` 新增 token，保持 `chunked_prefill_size=28672` 可将 4–8 个高命中请求拼满一个高效大 Batch；注意参考脚本中的 `--max-prefill-tokens 7168` 已被 [memory_hook.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/arg_groups/memory_hook.py#L33-L65) 静默覆盖为 `28672`，且 `--swa-prefix-tails 2048` 在 `--enable-encoder-swa-bounded-replay` 下完全是 **no-op**（实际仅重算 ≤128 token，开销仅 1–4%）。

---

### 优化 #5（预计 -22 ~ -25 ms/step，极低改动！）：解除 `cfg.cp_prefill` 误杀，解锁 `mhc_mega_sm120`

#### 5.1 根因精确定位
- 仓库在 commit `602563a699` 已实现了极其高效的 SM120 单遍融合内核 [mhc_mega_sm120.cuh](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/jit/csrc/deepseek_v4/mhc_mega_sm120.cuh)，且参考脚本已设 `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=1`；
- **但 [deepseek_v4_mhc.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4_mhc.py#L807) 硬编码了 `if not envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get() or cfg.cp_prefill: return False`**（L773 `can_fuse_post` 和 L933 `_can_use_decode_post_combine` 也同样被 `not cfg.cp_prefill` 拦截），导致 CP4 下**全部 40 处 mHC 边界都回退到 4 个未融合核（`46.94 ms/step`）**！
- **实证可安全解锁**：在 `TP4+CP4+EP4 + flashinfer_megamoe` 下，Attention (`attn_tp=1`) 与 MoE (`Layout.sharded_over(ATTN_CP)`) 的全部输入/输出/residual 均为完全逐行局部的 `[T_local, 4, 5120]`，**不涉及任何跨卡归约**，所有 37+ 处开放边界与 3 处闭合边界（layer 0、Engram layers 1/14）均 100% 适配 `mhc_mega_sm120`！
- **额外发现两个低级遗漏**：
  1. [mhc_mega_sm120.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/ops/layernorm/mhc_mega_sm120.py#L23) 的 `_DEFAULT_CTAS_PER_SM = 0` 放弃了 `.cuh` 设计的 **持久化 `2 CTAs/SM`**（L2 常驻设计），实测白白慢了 **9.1%**；
  2. `mhc_mega_closed_seam_sm120` 未接入 CUDA `DeepseekV4CudaDecoderLayer`。

#### 5.2 RTX PRO 6000 模块级实测数据（`verify_dense_mhc_module.py`）

| `M` (`T_local`) | 真实 Profiler 基线（TileLang+Triton 4 核 + Quant） | `mhc_mega_sm120` (`quant=True, ctas=0`) | **`mhc_mega_sm120` (`quant=True, ctas=2`)** | **`mhc_mega_closed_seam` (`quant=True, ctas=2`)** | 精度校验（vs Unfused） | **40 边界/步节省** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1,600** | ~11.5 ms | 6.55 ms | **6.47 ms** (`0.162 ms/seam`) | 0.124 ms/seam | `cos=1.000000`, `q/sf=100%` | **~5.0 ms/step** |
| **6,400** | ~45.0 ms | 26.87 ms | **25.05 ms** (`0.626 ms/seam`) | 0.401 ms/seam | `cos=1.000000`, `q/sf=100%` | **~20.0 ms/step** |
| **7,168** | **50.30 ms** (`46.94+3.36`) | 27.69 ms | **25.37 ms** (`0.634 ms/seam`) | 0.406 ms/seam | `cos=1.000000`, `q/sf=100%` | **~24.9 ms/step（2.0×）** |

#### 5.3 具体实施方案
- 在 `deepseek_v4_mhc.py` 中当 CP4 搭配局部行 MoE（`flashinfer_megamoe` / `deepep`）时放行 `cfg.cp_prefill`；
- 将 `_DEFAULT_CTAS_PER_SM` 改为 `2`；
- 将 `mhc_mega_closed_seam_sm120` 接入 `HcReadCall`（覆盖 layer 0 和 Engram 闭合边界）；
- 扩展 `mhc_mega_sm120(quant=True)` 支持同时输出 `y_bf16`（给 Router）与 k32 MXFP8（给 `shared_experts.gate_up` + `cake_megamoe` workspace，一举联动优化 #1！）。

---

### 优化 #6（预计 -14 ~ -28 ms/step）：Dense MXFP8 GEMM 切 `cudnn`/`auto` 调优 + `wo_a` 重构

#### 6.1 根因精确定位与实测证伪
1. **Dense MXFP8 GEMM 被锁定在低效 `b12x`（实测直接可省 `14.0 ms/step`！）**：
   - [fp8_utils.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/quantization/fp8_utils.py#L1121-L1127) 对 SM120 `[32, 32]` 权重强制走 `b12x` + `pin_tactic=True`；且 [deepseek_v4.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4.py#L1279) / [L1436](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4.py#L1436) / [L5350](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4.py#L5350) 仅判断 `FLASHINFER_CUTEDSL` 漏掉了 `FLASHINFER_CUTLASS`，导致 `autotune_prefill_kernels` 与 `q_norm` `rmsnorm_mxfp8` 全部被静默跳过！
   - **RTX PRO 6000 实测验证（`verify_dense_mhc_module.py`，20 层 5 组 Dense GEMM 合计 `M=7168`）**：
     - `b12x (pin_tactic=True)`（当前基线）：**65.43 ms/step**
     - `b12x (autotune=True)`：**65.37 ms/step**（仅微调 `b12x` 几乎无收益）
     - `cutlass (autotune=True)`：**53.22 ms/step（1.23×，省 12.21 ms/step）**
     - **`cudnn (autotune=True)`**：**51.57 ms/step（1.27×，省 13.86 ms/step）**（如 `shared_down` 从 `531 → 706 TFLOPS`，提速 **1.33×**！）
     - **`auto (autotune=True)`**：**51.43 ms/step（1.27×，省 14.00 ms/step！精度 `cos=0.99929` 与 `b12x` 完全一致）**
2. **`wo_a` BF16 `torch.einsum`（占 23.2–24.0 ms/step）—— 实测证伪直接套用 `bmm_mxfp8(cutlass)`！**：
   - **重要实测证伪**：旧方案曾预期直接调用 `flashinfer.gemm.bmm_mxfp8(backend="cutlass")` 可将 `wo_a` 从 24 ms 压至 10–14 ms；但在 PRO 6000 上实测 `o [7168, 8, 4096] @ wo_a [8, 1024, 4096]` 发现：
     - `torch.einsum` BF16 基线：`1.200 ms`（400.8 TFLOPS，20 层 `24.00 ms`）；
     - `_wo_a_bf16_bmm_token_major`：`1.207 ms`（与 einsum 持平）；
     - **`bmm_mxfp8(backend="cutlass")`**：纯 BMM 仅 **379.3 TFLOPS（`1.268 ms`）**，加上 `transpose_in (0.71ms) + quant (0.51ms) + transpose_out (0.20ms)` 端到端高达 **`2.579 ms`（反慢 2.15×！）**，且 `M=1600`（非 128 倍数）还触发 FlashInfer #3604 跨 batch 128×4 scale 错位 bug！
   - **正确优化路径**：
     - 利用已验证在 SM120 达 **700+ TFLOPS** 的 `cudnn` / SM120 CuTe-DSL 编写/调用 **token-major strided `wo_a` MXFP8 Grouped GEMM**，并在上游将 **Attention Output InvRoPE + 转置 + MXFP8 量化融合为一趟内核**（消除 `0.71 + 0.51 = 1.22 ms` 拷贝与量化开销），目标将 `wo_a` 从 `24.0 ms` 压至 **~10–12 ms/step（省 `12–14 ms/step`，`cos=0.99929` 极轻微有损）**。

---

### 优化 #7（【高命中 & 长上下文放大项】）：Indexer + TopK 极致优化（`sgl-kernel` + 移植 SM100 `litetopk_prefill` + 采样索引）

#### 7.1 为什么 90%–95% 高命中下必须重点攻坚 Indexer + TopK？
- **物理放大机制**：0% 命中时，因为因果遮罩（causal mask），每个 query 平均仅对 `S/2` 个压缩 key 打分；但在 **95% 命中（128k）** 下，每个新增 query 都要对几乎全量 `64,000` 个压缩 key 打分（单位 query 计算量与 HBM 读写量直接 **翻倍**！），同时 Attention/MLP 计算量随新增 token 缩小，导致 Indexer+TopK 占比从 `zero128` 的 **1.0%** 飙升至 `hit128_95pct` 的 **2.3%**，且在 #1–#6 优化落地后将跃升至 **6%–8%**（若上下文延展到 256k–1M 则飙升至 **15%–30%+**）！
- **当前 SM120 存在 4 个落后于 B300 (SM100) 的差距**：
  1. 参考脚本用了 `--dsa-topk-backend flashinfer`，在 SM120 上回退 CUB `device_batched_topk_kernel`，且 `deep_select` 因 SM120 SMEM 仅 100 KB（`smem_size * TARGET_OCCUPANCY <= 100KB` 断言失败）无法运行；
  2. `deep_gemm.fp8_fp4_mqa_logits` 在 SM120 上仅允许 `fp32` 权重（`/deepgemm/csrc/apis/attention.hpp:563` 硬编码 `arch_major == 10` 才放行 bf16 权重），且必须把 **`[6400, 65536]` BF16 = 838.9 MB/层（3 层 2.52 GB 写 + 2.52 GB 读 = 5.03 GB HBM 流量/步！）** 全量落盘再喂给 TopK；
  3. B300 杀手锏 **`litetopk_prefill/fp4_indexer.cuh`**（采样阈值过滤融合 FP4 Indexer，**完全不写出 `[Q, 64k]` logits 矩阵**，直接输出 `<6144` 候选 slab，保证 **Exact BF16 Top-K 零精度损失**！）仅支持 SM100 (`tcgen05`)；
  4. `SparseTableBackend`（用于全层 40 层 / Decode 节点的 candidate 稀疏打分）也仅限 SM100 (`arch == 10`)。

#### 7.2 RTX PRO 6000 模块级实测数据（`verify_comm_indexer_engram.py`，`KV_c2 = 65536` [128k], `k=512`）

| `Q_local` | `mqa_logits` (`w=fp32, out=bf16`) 3 层合计 | Baseline TopK (`fi.top_k_page_table`) 3 层 | **零代码切 `--dsa-topk-backend sgl-kernel` (`topk_transform_ragged_v2`)** | **移植 `litetopk_prefill` 6144 slab 后 TopK (`topk_transform_bf16_small`)** | 精度校验 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1,600** (128k 95% c1) | 3.60 ms (210 MB/L) | 1.00 ms | **0.60 ms（1.68×）** | **0.052 ms（19.3×！）** | `sum_rel_err = 0.0` |
| **6,400** (128k 95% c4) | 10.79 ms (839 MB/L) | 3.58 ms | **1.95 ms（1.83×，省 1.63ms）** | **0.136 ms（26.3×！省 3.44ms）** | `sum_rel_err = 0.0` |
| **7,168** (128k 0% c2) | 12.01 ms (940 MB/L) | 3.98 ms | **2.18 ms（1.82×，省 1.80ms）** | **0.148 ms（26.8×！省 3.83ms）** | `sum_rel_err = 0.0` |

*(注：实测对比 `logits=fp32` vs `logits=bf16` 时，`fi.top_k_page_table` 在 fp32 下高达 `11.55 ms/step`，而 `bf16` 降至 `3.58 ms/step`——说明参考脚本开启 `SGLANG_OPT_DSV41_BF16_INDEX_LOGITS=1` 是正确的，**务必保留**！)*

#### 7.3 具体实施方案
1. **立即可配（零代码，无损）**：将 `--dsa-topk-backend flashinfer` 改为 **`--dsa-topk-backend sgl-kernel`**，直接启用 `topk_transform_ragged_v2`（TopK 提速 **1.83×**）；同时保持 `SGLANG_OPT_DSV41_BF16_INDEX_LOGITS=1`。
2. **核心 CUDA 移植（零精度损失，面向 128k–1M 高命中）**：将 [fp4_indexer.cuh](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/jit/csrc/dsa/litetopk_prefill/fp4_indexer.cuh) 的 SM100 `tcgen05` MXFP4 MMA 替换为 SM120 原生 `mma.sync.aligned.kind::mxf4.block_scale.m16n8k64`，并适配 SM120 100 KB SMEM 调整 `kv_stages`/`drain_slots`，即可彻底消除 2.52 GB/步 logits 读写并把 TopK 压缩 **26.3×**（128k 95% 命中可省 **5–8 ms/step**，256k–1M 下省 **15–40+ ms/step**）。
3. **轻微精度有损的进阶探索（面向 90–95% 高命中长前缀）**：
   - 在已命中的 64k–128k 历史前缀上，对 Indexer-K 采用 **2× 块级粗筛（block-max / strided sampling）→ 精算候选块**（或两级稀疏 `SparseTableBackend` 扩展至 SM120），可将 `mqa_logits` FLOPs 直接再砍半（需在 GSM8K/LongBench 上验证 top-512 召回率 > 98%）。
   - 修复 `deep_select` SM120 SMEM 断言（将 `TARGET_OCCUPANCY` 在 SM120 下调为 1）作为未迁移 `litetopk_prefill` 时的更强通用 TopK。

---

### 优化 #8（预计 -8 ~ -10 ms/step，零精度损失）：Engram CPU 异步 Staging（解锁 CP4 `EngramRowStager`）+ `ROWS=16`

#### 8.1 根因与重要系统陷阱（`shmem_enabled = [never]`！）
- 实测 pod 内核参数 `/sys/kernel/mm/transparent_hugepage/shmem_enabled = [never]`！
  - 这意味着如果单纯把 `--engram-config` 改为 `replication="per_node"`（底层用共享 `memfd`）而**不开启 `EngramRowStager`**，GPU UVA 访问 `memfd` 无法获得 2MB 大页，存在 4KB TLB miss 暴跌风险！
- **完美解法**：将 `replication="per_node"` 与 **`SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1`（`EngramRowStager`）** 组合，并在 [engram_staging.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/engram_staging.py#L69-L74) 中解除 `or get_parallel().attn_cp_size > 1` 限制（CP4 下每 rank 仅切片自己对应的 `T_local = T/4` 行做 16 线程 CPU `index_select` → pinned buffer → `copy_stream` 异步 H2D，完全重叠在 Layer 0 / Layers 2..13 计算中！）。
- 同时补齐 [engram_gather.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/kernels/ops/embeddings/engram_gather.py#L216-L219) 对 SM120 的 `ROWS=16`（当前仅放行 SM103/107）并开启 `SGLANG_OPT_ENGRAM_EXTEND_HASH=1`。

#### 8.2 RTX PRO 6000 模块级实测数据（`verify_comm_indexer_engram.py`，MXFP4 `24×256`）

| `T_local` (单卡行数) | 基线 CP4 无 `per_node` UVA (`T_global`, `ROWS=1`) | `per_node` + `ROWS=1` | **`per_node` + `ROWS=16` UVA** | **`per_node` + CP4 16 线程异步 `EngramRowStager`（GPU 关键路径）** | 精度校验 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1,600** (38.4k rows) | ~2.0 ms (2 层) | 0.87 ms | **0.53 ms** | **0.082 ms**（CPU 2.0ms + H2D 0.10ms 全掩盖） | **BIT-EQ** |
| **6,400** (153.6k rows) | ~7.5 ms (2 层) | 2.69 ms | **1.52 ms** | **0.213 ms**（CPU 1.89ms + H2D 0.38ms 全掩盖） | **BIT-EQ** |
| **7,168** (172.0k rows) | **8.10–16.77 ms** (2 层) | 3.04 ms | **1.67 ms** | **0.233 ms**（CPU 1.97ms + H2D 0.43ms 全掩盖） | **BIT-EQ** |

---

### 优化 #9（预计 -8 ~ -12 ms/step，无损）：残余小粒度算子大融合与 Triton → CUDA 替换

当上述大头优化将单步压缩到 ~280–300 ms 时，剩余小内核合计占比升至 **~3–4%**，可逐项清理：
1. **Q-RoPE / InvRoPE 融合（省 ~5.0 ms/step）**：基线 `deepseek_rope_kernel`（正/逆各 20 次）占 `5.0 ms/step`；接入 FlashInfer `SparseMLASm120Wrapper.run_mega`（实测 `ue8m0_g32_inline` 下融合 RoPE+InvRoPE+FP8 仅增 `0.15 ms/层`，净省独立 RoPE + 量化），或在 `cake_dsv41_mixed` 中合入 Q-RoPE + InvRoPE。
2. **CP `_interleave_rows_kernel` 融合进 KV Store（省 ~1.8 ms/step）**：20 层 SWA KV 与 4 层 Compressor 在 AllGather 后均调用 Triton `_interleave_rows_kernel` 做 rank-major → token-major 重排拷贝；将重排索引直接融入 `main_norm_rope.cuh` 与 `c2.cuh`/`c1.cuh` 即可零拷贝消除。
3. **Router `gate` + `moe_fused_gate` 融合 & 直出 `int64`（省 ~1.5–2.5 ms/step）**：
   - 让 `moe_fused_gate` 直接输出 `int64` `topk_ids`，消除 [flashinfer_megamoe.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/layers/moe/flashinfer_megamoe.py#L161) 每层的 `to(int64)`；
   - 将 B300/SM100 的 `bf16_mega_gate`（融合 Router GEMM + `sqrtsoftplus` + `noaux_tc` Top-6）移植至 SM120。
4. **`q_norm` + MXFP8 融合（省 ~0.1–0.5 ms/step）**：在 [deepseek_v4.py](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4.py#L1436) 放行 `FLASHINFER_CUTLASS`，启用 `rmsnorm_mxfp8`（实测 `cos=1.000000, 100%` 字节一致；`M=1600` 时提速 **1.33×**；若再替换为 JIT CUDA 可在 `M=7168` 下进一步省 0.3–0.4 ms）。
5. **共享专家 `silu_and_mul_clamp + MXFP8` 融合说明（实测防坑！）**：实测用 Triton 写的融合版（`0.038 ms`）略慢于已高度优化的 JIT CUDA `silu_and_mul_clamp` + FlashInfer `mxfp8_quantize`（`0.029 ms`），**切勿用 Triton 替换**，应直接用 **JIT CUDA** 融合或直接并入 `-DMOE_SHARED_EXPERT=1`！

---

## 3. 参考启动脚本专项审计与立即可用优化配置

### 3.1 当前参考启动脚本中的无效 / 冗余 / 次优配置项

| 当前参考配置 | 实际状态 | 源码依据与建议 |
| :--- | :---: | :--- |
| `SGLANG_OPT_DSV41_FUSED_MEGA_GATE=1` | **不存在 / 无效** | 仓库中无此环境变量（真实 SM100 变量为 `SGLANG_OPT_DEEPGEMM_MEGA_GATE`），建议删除 |
| `SGLANG_OPT_DSV41_DEEPINFER_INDEX_LOGITS=1` | **不存在 / 无效** | 仓库中无此环境变量，建议删除 |
| `SGLANG_OPT_DSV41_MOE_MXFP8_QUANT_ONCE=1`<br>`SGLANG_OPT_DSV41_FUSED_DP_GATHER_MXFP8=1` | **不存在 / 无效** | 仓库无此 env；内部 `_try_mxfp8_quant_once` 硬编码仅限 `TP2+DP2+EP2, a2a=none`，CP4 下完全不触发 |
| `SGLANG_ENABLE_DP_GATHER_FP8=1`<br>`SGLANG_DP_USE_GATHERV=1` | **CP4 下无效** | CP4 时 `attn_dp_size=1`，不走 DP gather 路径 |
| `SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS=0` | **SM120 无效** | 仅作用于 SM100 DeepGEMM MegaMoE，不作用于 SM120 CAKE MegaMoE |
| `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=1` | **当前被 CP4 误杀！** | [deepseek_v4_mhc.py:807](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/models/deepseek_v4_mhc.py#L807) `or cfg.cp_prefill` 使其失效，解除门控后立即生效（省 **25 ms/step**） |
| `--swa-prefix-tails 2048` | **No-op** | [pool_configurator.py:1713](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/model_executor/pool_configurator.py#L1713) 在 `--enable-encoder-swa-bounded-replay` 下强制 `swa_cap_tokens=0` |
| `--max-prefill-tokens 7168` | **被静默改写为 28672** | [memory_hook.py:55](file:///home/luchangli/project/pro6000_pot/pro6000_agent_opt/sglang_llc_github/python/sglang/srt/arg_groups/memory_hook.py#L55) 取 `max(chunked_prefill_size, max_prefill_tokens)` |
| `--dsa-topk-backend flashinfer` | **次优（慢 1.83×）** | 立即改为 **`--dsa-topk-backend sgl-kernel`** |
| `--engram-config '{"placement": "cpu"}'` | **严重瓶颈（+33ms AR）** | 改为 **`'{"placement": "cpu", "replication": "per_node"}'`**（配合开启 `EngramRowStager` CP4 支持） |
| 缺失 `NCCL_P2P_LEVEL=SYS` 等 | **严重瓶颈（退化 SHM）** | 立即补充 **`NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=16 TORCH_SYMM_MEM_DISABLE_MULTICAST=1`** |
| `MC_FORCE_TCP=1` + 缺失 `ALL_CP_RANKS_TRANSFER=1` | **高命中 PD 硬墙** | 生产 PD 部署切换 RDMA (`mlx5_bond0x,mlx5_bond1x`) + **`SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1`** |
| 缺失 `--enable-eplb` | **+80ms/step 负载不均衡** | 利用 21.8 GB 空闲显存开启 **`--enable-eplb --ep-num-redundant-experts 16`** |

### 3.2 立即可用（仅需第一阶段小改动配合）的推荐启动脚本片段

```bash
# === 1. PCIe 4卡 NCCL P2P 调优（零代码：+31%~+40% 通信带宽，消除 SHM/direct 退化）===
export NCCL_P2P_LEVEL=SYS
export NCCL_PROTO=Simple
export NCCL_MIN_NCHANNELS=16
export TORCH_SYMM_MEM_DISABLE_MULTICAST=1
export NCCL_DEBUG=WARN

# === 2. DeepSeek-V4.1 SM120 核心开关 ===
export CUDA_VISIBLE_DEVICES=0,1,2,3
export SGLANG_DSV4_KV_LAYOUT=v41
export SGLANG_SM120_FLASHMLA_BACKEND=flashinfer
export SGLANG_OPT_DSV41_BF16_INDEX_LOGITS=1
export SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=1          # 解除 deepseek_v4_mhc.py cfg.cp_prefill 后生效
export SGLANG_OPT_ENGRAM_EXTEND_HASH=1              # 融合 Engram extend hash
export SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1       # 解除 engram_staging.py CP4 门控后生效
export SGLANG_OPT_UNIFIED_CACHE_FREE_FINISHED_OUT_OF_WINDOW_SLOTS=1
export SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK=7168
export SGLANG_FLASHINFER_MEGAMOE_SM120_TRANSPORT_TABLE=all_lsa  # 避免 tuned 误选 all_gin

# === 3. 生产 PD 分离高命中必开（4卡多 NIC RDMA 并发传输）===
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1
export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1
# 生产环境建议去掉 MC_FORCE_TCP=1，改为 --disaggregation-transfer-backend mooncake --disaggregation-ib-device mlx5_bond0x,mlx5_bond1x

sglang serve \
    --model-path /data0/models/DeepSeek-V4.1-Flash-1214 \
    --trust-remote-code \
    --served-model-name DeepSeek-V4.1-Flash \
    --engram-config '{"placement": "cpu", "replication": "per_node"}' \
    --tp 4 \
    --enable-prefill-cp --cp-strategy interleave \
    --ep-size 4 \
    --moe-a2a-backend flashinfer_megamoe \
    --enable-eplb --ep-num-redundant-experts 16 \
    --fp8-gemm-backend flashinfer_cutlass \
    --dsa-topk-backend sgl-kernel \
    --dsv41-encoder-only-prefill \
    --mem-fraction-static 0.78 \
    --chunked-prefill-size 28672 \
    --schedule-policy shortest-prefill-first \
    --language-model-only \
    --enable-encoder-swa-bounded-replay \
    --cuda-graph-backend-prefill disabled \
    --cuda-graph-backend-decode disabled \
    --context-length 1048320 \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device mlx5_bond0x,mlx5_bond1x \
    --base-gpu-id 0 ...
```

---

## 4. 分阶段实施路线图与端到端性能预期

| 阶段 | 包含优化项 | 128k 0% 命中单步耗时 / 4 卡吞吐 | **128k 95% 命中 (conc=4) 有效吞吐** | **128k 95% 命中 (conc=1) TTFT** | 64k 92.4% 命中 (conc=6) 有效吞吐 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **当前实测基线** | 参考启动脚本 | 714 ms / **35.1k tok/s** | **682k tok/s** (`768 ms`) | **221 ms** | **462k tok/s** |
| **Phase 1（1–3 天快赢）** | #2 `cake_dsv41_mixed` + #3 NCCL P2P + Engram `per_node`/CP4 Staging + #5 `mhc_mega_sm120` + #1 Staging 融合 & EPLB + #6 Dense `cudnn` + #7 `sgl-kernel` TopK | ~435 ms / **~57k tok/s** (**1.63×**) | **~1.12M–1.20M tok/s** (**1.65–1.75×**) | **~130–140 ms** (**1.6×**) | **~750k–800k tok/s** (**1.65–1.73×**) |
| **Phase 2（1–3 周重构）** | + #1 MoE FP8 Combine / TBO + Shared 融合 + #3 Compressor 本地投影 & Embed 复制 & FP8 SWA AG + #4 高命中 CPU 气泡消除 & RDMA 多卡/Decode Cache + #6 `wo_a` 定制核 + #7 SM120 `litetopk_prefill` + #9 RoPE/CP 融合 | **~275–305 ms / ~82k–91k tok/s（2.34×–2.60×！）** | **~1.84M–2.05M tok/s（2.70×–3.00×！）** | **~78–92 ms（2.40×–2.83×！）** | **~1.25M–1.40M tok/s（2.70×–3.03×！）** |
