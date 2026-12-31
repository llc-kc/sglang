"""SM120 Hardware-DMA P2P Two-Batch-Overlap (TBO) EP MoE backend.

Designed for PCIe-connected Blackwell SM120 (e.g. 4x RTX PRO 6000) without NVLink:
- Uses CUDA IPC + hardware DMA Copy Engine (``cudaMemcpyAsync`` across per-peer
  DMA streams) instead of SM-consuming NCCL A2A, achieving ~50 GB/s PCIe P2P
  with ~100% overlap alongside ``cutlass_fused_moe``.
- Quantizes input activations ONCE at MoE entry into k32 MXFP8 + 128x4 swizzled
  scales, shared by ``shared_experts``, remote dispatch packing, and local self
  tokens.
- Deduplicates dispatch AND combine per unique ``(token, dest_rank)`` pair (~1.82x
  traffic reduction at EP4, top_k=6), keeps self-rank tokens exact in BF16 with
  zero DMA, and optionally compresses remote combine traffic to MXFP8 (~2x
  smaller PCIe combine).
- Uses ``Mxfp4FlashinferCutlassMoEMethod`` checkpoint-packed weights directly,
  preserving 100% native dynamic EPLB (``--enable-eplb``) support.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.ipc_a2a import load_ipc_a2a_sync
from sglang.kernels.ops.moe.sm120_dma_tbo import (
    sm120_dma_tbo_dedup_plan,
    sm120_dma_tbo_pack_dispatch,
    sm120_dma_tbo_quant_once,
    sm120_dma_tbo_quant_pack_combine,
    sm120_dma_tbo_reduce,
    sm120_dma_tbo_unpack_swizzle,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.mxfp8_input import (
    Mxfp8SwizzledInput,
    accepts_mxfp8_swizzled_input,
)
from sglang.srt.runtime_context import get_parallel, get_schedule, max_prefill_buffer_tokens

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

logger = logging.getLogger(__name__)

# 600s device-side wait deadline (mirrors CAKE MegaMoE fail-closed trap).
_WAIT_DEADLINE_NS = 600 * 1_000_000_000
_CUDA_MEMCPY_DEVICE_TO_DEVICE = 3


class _CudaIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


class _CudaArrayWrapper:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


class Sm120DmaTboWorkspace:
    """Process-wide double-buffered CUDA IPC hardware-DMA workspace for EP MoE."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        max_tokens_per_mb: int,
        hidden_size: int,
        top_k: int,
        combine_mxfp8: bool,
        group: Any,
    ):
        self.rank = rank
        self.world_size = world_size
        self.max_tokens_per_mb = max_tokens_per_mb
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.combine_mxfp8 = combine_mxfp8
        self.group = group
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.destroyed = False

        self.cudart = ctypes.CDLL("libcudart.so")
        self.cudart.cudaIpcOpenMemHandle.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            _CudaIpcMemHandle,
            ctypes.c_uint,
        ]
        self.cudart.cudaIpcOpenMemHandle.restype = ctypes.c_int
        self.sync_mod = load_ipc_a2a_sync()

        cur_dev = torch.cuda.current_device()
        for dev_idx in range(torch.cuda.device_count()):
            if dev_idx != cur_dev:
                # Ignore cudaErrorPeerAccessAlreadyEnabled (704).
                self.cudart.cudaDeviceEnablePeerAccess(
                    ctypes.c_int(dev_idx), ctypes.c_uint(0)
                )

        H = hidden_size
        # Dispatch row: [fp8: H] [sf: H//32] [ids: top_k*4] [wts: top_k*4]
        raw_disp_row = H + H // 32 + top_k * 8
        self.disp_row_bytes = ((raw_disp_row + 15) // 16) * 16
        # Combine row: MXFP8 = H + H//32 (aligned 32B); BF16 = 2*H
        self.comb_row_bytes = (H + H // 32) if combine_mxfp8 else (2 * H)

        self.max_slot_disp = (
            (max_tokens_per_mb * self.disp_row_bytes + 255) // 256
        ) * 256
        self.max_slot_comb = (
            (max_tokens_per_mb * self.comb_row_bytes + 255) // 256
        ) * 256

        self.off_disp = [0, world_size * self.max_slot_disp]
        base_comb = 2 * world_size * self.max_slot_disp
        self.off_comb = [base_comb, base_comb + world_size * self.max_slot_comb]
        self.off_sig = base_comb + 2 * world_size * self.max_slot_comb
        total_bytes = self.off_sig + 4096

        self.local_ipc_ptr = ctypes.c_void_p()
        ret = self.cudart.cudaMalloc(
            ctypes.byref(self.local_ipc_ptr), ctypes.c_size_t(total_bytes)
        )
        if ret != 0:
            raise RuntimeError(
                f"Sm120DmaTboWorkspace cudaMalloc({total_bytes}) failed: {ret}"
            )
        self.cudart.cudaMemset(self.local_ipc_ptr, 0, ctypes.c_size_t(total_bytes))
        self.ipc_tensor = torch.as_tensor(
            _CudaArrayWrapper(self.local_ipc_ptr.value, total_bytes),
            device=self.device,
        )

        # Exchange IPC handles across EP ranks.
        handle = _CudaIpcMemHandle()
        ret = self.cudart.cudaIpcGetMemHandle(
            ctypes.byref(handle), self.local_ipc_ptr
        )
        if ret != 0:
            raise RuntimeError(f"cudaIpcGetMemHandle failed: {ret}")
        my_h = torch.tensor(
            list(handle.reserved), dtype=torch.uint8, device=self.device
        )
        all_h = [torch.empty_like(my_h) for _ in range(world_size)]
        dist.all_gather(all_h, my_h, group=group)

        self.peer_base_ptrs = [0] * world_size
        self.peer_base_ptrs[rank] = self.local_ipc_ptr.value
        for peer in range(world_size):
            if peer != rank:
                hb = _CudaIpcMemHandle()
                for i, b in enumerate(all_h[peer].cpu().tolist()):
                    hb.reserved[i] = b
                ptr = ctypes.c_void_p()
                ret = self.cudart.cudaIpcOpenMemHandle(
                    ctypes.byref(ptr), hb, ctypes.c_uint(1)
                )
                if ret != 0:
                    raise RuntimeError(
                        f"cudaIpcOpenMemHandle(peer={peer}) failed: {ret}. "
                        "SM120 DMA-TBO requires single-node P2P-capable GPUs."
                    )
                self.peer_base_ptrs[peer] = ptr.value

        # Double-buffered local send staging buffers.
        self.disp_send = [
            torch.empty(
                (world_size, max_tokens_per_mb, self.disp_row_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(2)
        ]
        self.comb_send = [
            torch.empty(
                (world_size, max_tokens_per_mb, self.comb_row_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(2)
        ]

        # Dedicated per-peer DMA streams (zero SM usage) + aux pack stream.
        self.dma_streams = [
            torch.cuda.Stream(device=self.device) for _ in range(world_size)
        ]
        self.aux_stream = torch.cuda.Stream(device=self.device)

        # 8 monotonic signal banks:
        # 0..1: disp_ready[buf], 2..3: comb_ready[buf],
        # 4..5: disp_free[buf],  6..7: comb_free[buf]
        self.epochs = [0] * 8

        # Pre-allocated scratch for merged remote+self cutlass_fused_moe.
        max_n_total = world_size * max_tokens_per_mb
        pad_n = ((max_n_total + 127) // 128) * 128
        self.pad_k = ((H // 32 + 3) // 4) * 4
        self.moe_in_fp8 = torch.empty(
            (max_n_total, H), dtype=torch.uint8, device=self.device
        )
        self.moe_in_sf = torch.empty(
            (pad_n * self.pad_k,), dtype=torch.uint8, device=self.device
        )
        self.moe_in_ids = torch.empty(
            (max_n_total, top_k), dtype=torch.int32, device=self.device
        )
        self.moe_in_wts = torch.empty(
            (max_n_total, top_k), dtype=torch.float32, device=self.device
        )
        # Double-buffered moe_out so mb(m-1)'s exact BF16 self slice stays live
        # while mb(m) computes cutlass_fused_moe.
        self.moe_outs = [
            torch.empty((max_n_total, H), dtype=torch.bfloat16, device=self.device)
            for _ in range(2)
        ]

        # Pre-computed remote peer ordering (ring offset avoids PCIe incast) &
        # device-side slot offset tables for both double-buffer slots.
        self.rem_peers = [(rank + s) % world_size for s in range(1, world_size)]
        self.disp_slot_offs = [
            torch.tensor(
                [self.off_disp[b] + p * self.max_slot_disp for p in self.rem_peers],
                dtype=torch.int64,
                device=self.device,
            )
            for b in range(2)
        ]
        self.comb_slot_offs = [
            torch.tensor(
                [self.off_comb[b] + r * self.max_slot_comb for r in range(world_size)],
                dtype=torch.int64,
                device=self.device,
            )
            for b in range(2)
        ]

        dist.barrier(group=group)

    def _sig_bank_ptr(self, peer: int, bank: int) -> int:
        return self.peer_base_ptrs[peer] + self.off_sig + bank * 64

    def push_dispatch_dma(
        self, buf_idx: int, send_counts: list[int], wait_event: torch.cuda.Event
    ) -> None:
        bank_ready = buf_idx
        bank_free = 4 + buf_idx
        self.epochs[bank_ready] += 1
        ep = self.epochs[bank_ready]
        for peer in self.rem_peers:
            st = self.dma_streams[peer]
            st.wait_event(wait_event)
            if ep > 1:
                self.sync_mod.wait_peers_u32(
                    self._sig_bank_ptr(self.rank, bank_free),
                    self.world_size,
                    self.rank,
                    ep - 1,
                    _WAIT_DEADLINE_NS,
                    st.cuda_stream,
                )
            cnt = send_counts[peer]
            if cnt > 0:
                nbytes = cnt * self.disp_row_bytes
                dst_ptr = (
                    self.peer_base_ptrs[peer]
                    + self.off_disp[buf_idx]
                    + self.rank * self.max_slot_disp
                )
                src_ptr = self.disp_send[buf_idx][peer].data_ptr()
                self.cudart.cudaMemcpyAsync(
                    ctypes.c_void_p(dst_ptr),
                    ctypes.c_void_p(src_ptr),
                    ctypes.c_size_t(nbytes),
                    ctypes.c_int(_CUDA_MEMCPY_DEVICE_TO_DEVICE),
                    ctypes.c_void_p(st.cuda_stream),
                )
            self.sync_mod.write_signal(
                self._sig_bank_ptr(peer, bank_ready) + self.rank * 4,
                ep,
                st.cuda_stream,
            )

    def wait_dispatch_ready(self, buf_idx: int, stream: torch.cuda.Stream) -> None:
        self.sync_mod.wait_peers_u32(
            self._sig_bank_ptr(self.rank, buf_idx),
            self.world_size,
            self.rank,
            self.epochs[buf_idx],
            _WAIT_DEADLINE_NS,
            stream.cuda_stream,
        )

    def signal_dispatch_free(self, buf_idx: int, stream: torch.cuda.Stream) -> None:
        bank_free = 4 + buf_idx
        ep = self.epochs[buf_idx]
        for peer in self.rem_peers:
            self.sync_mod.write_signal(
                self._sig_bank_ptr(peer, bank_free) + self.rank * 4,
                ep,
                stream.cuda_stream,
            )

    def push_combine_dma(
        self, buf_idx: int, recv_counts: list[int], wait_event: torch.cuda.Event
    ) -> None:
        bank_ready = 2 + buf_idx
        bank_free = 6 + buf_idx
        self.epochs[bank_ready] += 1
        ep = self.epochs[bank_ready]
        for peer in self.rem_peers:
            st = self.dma_streams[peer]
            st.wait_event(wait_event)
            if ep > 1:
                self.sync_mod.wait_peers_u32(
                    self._sig_bank_ptr(self.rank, bank_free),
                    self.world_size,
                    self.rank,
                    ep - 1,
                    _WAIT_DEADLINE_NS,
                    st.cuda_stream,
                )
            cnt = recv_counts[peer]
            if cnt > 0:
                nbytes = cnt * self.comb_row_bytes
                dst_ptr = (
                    self.peer_base_ptrs[peer]
                    + self.off_comb[buf_idx]
                    + self.rank * self.max_slot_comb
                )
                src_ptr = self.comb_send[buf_idx][peer].data_ptr()
                self.cudart.cudaMemcpyAsync(
                    ctypes.c_void_p(dst_ptr),
                    ctypes.c_void_p(src_ptr),
                    ctypes.c_size_t(nbytes),
                    ctypes.c_int(_CUDA_MEMCPY_DEVICE_TO_DEVICE),
                    ctypes.c_void_p(st.cuda_stream),
                )
            self.sync_mod.write_signal(
                self._sig_bank_ptr(peer, bank_ready) + self.rank * 4,
                ep,
                st.cuda_stream,
            )

    def wait_combine_ready(self, buf_idx: int, stream: torch.cuda.Stream) -> None:
        bank_ready = 2 + buf_idx
        self.sync_mod.wait_peers_u32(
            self._sig_bank_ptr(self.rank, bank_ready),
            self.world_size,
            self.rank,
            self.epochs[bank_ready],
            _WAIT_DEADLINE_NS,
            stream.cuda_stream,
        )

    def signal_combine_free(self, buf_idx: int, stream: torch.cuda.Stream) -> None:
        bank_free = 6 + buf_idx
        ep = self.epochs[2 + buf_idx]
        for peer in self.rem_peers:
            self.sync_mod.write_signal(
                self._sig_bank_ptr(peer, bank_free) + self.rank * 4,
                ep,
                stream.cuda_stream,
            )

    def destroy(self) -> None:
        if self.destroyed:
            return
        self.destroyed = True
        try:
            for peer in range(self.world_size):
                if peer != self.rank and self.peer_base_ptrs[peer]:
                    self.cudart.cudaIpcCloseMemHandle(
                        ctypes.c_void_p(self.peer_base_ptrs[peer])
                    )
            if self.local_ipc_ptr.value:
                self.cudart.cudaFree(self.local_ipc_ptr)
        except Exception:
            pass


_WORKSPACES: dict[tuple[int, int, int, bool], Sm120DmaTboWorkspace] = {}


def _cleanup_workspaces() -> None:
    for ws in list(_WORKSPACES.values()):
        ws.destroy()
    _WORKSPACES.clear()


atexit.register(_cleanup_workspaces)


def _resolve_combine_mxfp8() -> bool:
    dtype = envs.SGLANG_SM120_DMA_TBO_COMBINE_DTYPE.get().strip().lower()
    if dtype not in ("mxfp8", "bf16"):
        raise ValueError(
            f"SGLANG_SM120_DMA_TBO_COMBINE_DTYPE must be 'mxfp8' or 'bf16', got {dtype!r}"
        )
    return dtype == "mxfp8"


def _resolve_num_microbatches(max_tokens_per_rank: int) -> int:
    configured = envs.SGLANG_SM120_DMA_TBO_NUM_MICROBATCHES.get()
    if configured > 0:
        return min(configured, max(1, max_tokens_per_rank))
    # Empirical crossover on 4x RTX PRO 6000 (SM120):
    # <=2560 local tokens: mb=1 avoids extra cutlass_fused_moe launch overhead.
    # >2560 local tokens: mb=2 hides ~100% of dispatch & combine DMA behind MoE GEMM.
    return 2 if max_tokens_per_rank > 2560 else 1


def _default_max_tokens_per_mb(ep_size: int) -> int:
    chunk = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens or 28672
    per_rank = max(1024, (chunk + ep_size - 1) // ep_size)
    # Round up to 256; for typical 28672/4 = 7168, mb=2 needs 3584, mb=1 up to 2560.
    return ((per_rank + 255) // 256) * 256


def get_sm120_dma_tbo_workspace(
    *,
    ep_rank: int,
    ep_size: int,
    hidden_size: int,
    top_k: int,
    min_tokens_per_mb: int,
    group: Any,
) -> Sm120DmaTboWorkspace:
    combine_mxfp8 = _resolve_combine_mxfp8()
    key = (ep_size, hidden_size, top_k, combine_mxfp8)
    ws = _WORKSPACES.get(key)
    if ws is not None and ws.max_tokens_per_mb >= min_tokens_per_mb:
        return ws
    if ws is not None:
        torch.cuda.synchronize()
        dist.barrier(group=group)
        ws.destroy()
    cap = max(min_tokens_per_mb, _default_max_tokens_per_mb(ep_size))
    cap = ((cap + 255) // 256) * 256
    ws = Sm120DmaTboWorkspace(
        rank=ep_rank,
        world_size=ep_size,
        max_tokens_per_mb=cap,
        hidden_size=hidden_size,
        top_k=top_k,
        combine_mxfp8=combine_mxfp8,
        group=group,
    )
    _WORKSPACES[key] = ws
    return ws


def _collective_max_tokens_per_rank(local_tokens: int) -> int:
    parallel = get_parallel()
    if parallel.attn_cp_size == parallel.tp_size > 1:
        return local_tokens
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

    counts = get_dp_global_num_tokens()
    if counts is not None:
        return max(counts, default=0)
    return local_tokens


def forward_sm120_dma_tbo_moe(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Any = None,
    *,
    gemm_output_zero_allocator: Any = None,
    input_ids_global: Optional[torch.Tensor] = None,
    skip_shared_experts: bool = False,
    use_vision_topk: bool = False,
) -> torch.Tensor:
    """Execute one MoE layer via SM120 hardware-DMA P2P TBO + cutlass_fused_moe."""
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    from sglang.srt.layers.moe.topk import TopKOutputChecker

    experts = moe.experts
    qm = experts.quant_method
    ep_size = int(experts.moe_ep_size)
    ep_rank = int(experts.moe_ep_rank)
    num_local_experts = int(experts.num_local_experts)
    H = int(experts.hidden_size)
    top_k = int(experts.top_k)
    group = get_parallel().moe_ep_group.device_group

    T_local = int(hidden_states.shape[0])
    max_T = _collective_max_tokens_per_rank(T_local)
    if max_T == 0:
        return hidden_states

    num_mb = _resolve_num_microbatches(max_T)
    max_mb_tokens = (max_T + num_mb - 1) // num_mb

    ws = get_sm120_dma_tbo_workspace(
        ep_rank=ep_rank,
        ep_size=ep_size,
        hidden_size=H,
        top_k=top_k,
        min_tokens_per_mb=max_mb_tokens,
        group=group,
    )

    device = hidden_states.device
    main_s = torch.cuda.current_stream(device)

    # 1. Router + TopK (includes EPLB logical->physical remapping & load recording).
    if T_local > 0:
        topk_output = moe.gate_and_topk(
            hidden_states,
            gemm_output_zero_allocator,
            input_ids_global,
            use_vision_topk,
        )
        if TopKOutputChecker.format_is_bypassed(topk_output):
            topk_output = topk_output.to_standard()
        topk_ids = topk_output.topk_ids.to(torch.int32).contiguous()
        topk_wts = topk_output.topk_weights.to(torch.float32).contiguous()
        if (
            not experts.should_fuse_routed_scaling_factor_in_topk
            and moe.routed_scaling_factor is not None
            and moe.routed_scaling_factor != 1.0
        ):
            topk_wts = topk_wts * float(moe.routed_scaling_factor)
    else:
        topk_ids = torch.empty((0, top_k), dtype=torch.int32, device=device)
        topk_wts = torch.empty((0, top_k), dtype=torch.float32, device=device)

    # 2. Single-Quantize-Once: produce k32 MXFP8 + row-major sf + 128x4 swizzled sf
    #    ONCE for shared_experts, dispatch packing, and local self tokens!
    x_fp8, x_sf_row, x_sf_swiz = sm120_dma_tbo_quant_once(hidden_states)

    # Split into num_mb microbatches along token dimension.
    # Handle T_local < num_mb safely by splitting into explicit slices.
    boundaries = [(m * T_local) // num_mb for m in range(num_mb + 1)]
    chunks_fp8 = [x_fp8[boundaries[m] : boundaries[m + 1]] for m in range(num_mb)]
    chunks_sf = [x_sf_row[boundaries[m] : boundaries[m + 1]] for m in range(num_mb)]
    chunks_ids = [topk_ids[boundaries[m] : boundaries[m + 1]] for m in range(num_mb)]
    chunks_wts = [topk_wts[boundaries[m] : boundaries[m + 1]] for m in range(num_mb)]

    # 3. GPU-only dedup plans for all microbatches + 1 tiny count exchange across EP ranks.
    counts_all = torch.zeros((num_mb, ep_size), dtype=torch.int32, device=device)
    plans = []
    for m in range(num_mb):
        send_idx, tok_pos = sm120_dma_tbo_dedup_plan(
            chunks_ids[m], num_local_experts, ep_size, counts_all[m]
        )
        plans.append((send_idx, tok_pos))

    send_c_4m = counts_all.t().contiguous()
    recv_c_4m = torch.empty_like(send_c_4m)
    dist.all_to_all_single(recv_c_4m, send_c_4m, group=group)
    both_cpu = torch.cat([counts_all, recv_c_4m.t()], dim=0).cpu().tolist()
    send_counts = both_cpu[:num_mb]
    recv_counts = both_cpu[num_mb:]

    # CUTLASS MXFP4 weights (read directly from layer params -> 100% dynamic EPLB safe).
    fc1_w = experts.w13_weight.view(torch.int64)
    fc2_w = experts.w2_weight.view(torch.int64)
    w_gs = qm._mxfp4_weight_global_scale_tensor
    quant_scales = [
        experts.w13_weight_scale_inv.view(torch.int32),
        w_gs,
        experts.w2_weight_scale_inv.view(torch.int32),
        w_gs,
    ]
    swiglu_limit = qm._swiglu_limit_tensor
    act_type = (
        ActivationType.SwigluStep if qm._use_swiglu_step else ActivationType.Swiglu
    )
    tune_max = max(max_prefill_buffer_tokens() or 28672, max_T * ep_size)

    def pack_and_push_dispatch(m: int) -> None:
        buf_idx = m & 1
        send_idx, _ = plans[m]
        sc = send_counts[m]
        with torch.cuda.stream(ws.aux_stream):
            ws.aux_stream.wait_stream(main_s)
            for peer in ws.rem_peers:
                cnt = sc[peer]
                if cnt > 0:
                    sm120_dma_tbo_pack_dispatch(
                        chunks_fp8[m],
                        chunks_sf[m],
                        chunks_ids[m],
                        chunks_wts[m],
                        send_idx[peer],
                        ws.disp_send[buf_idx][peer],
                        cnt,
                        ws.disp_row_bytes,
                    )
            ev_packed = torch.cuda.Event()
            ev_packed.record(ws.aux_stream)
        ws.push_dispatch_dma(buf_idx, sc, ev_packed)

    def run_merged_moe(m: int) -> torch.Tensor:
        buf_idx = m & 1
        rc = recv_counts[m]
        rem_counts = [rc[p] for p in ws.rem_peers]
        n_rem = sum(rem_counts)
        n_self = send_counts[m][ep_rank]
        n_total = n_rem + n_self

        ws.wait_dispatch_ready(buf_idx, main_s)

        if n_total > 0:
            seg_ends_list = []
            acc = 0
            for c in rem_counts:
                acc += c
                seg_ends_list.append(acc)
            seg_ends = torch.tensor(seg_ends_list, dtype=torch.int32, device=device)
            send_idx, _ = plans[m]
            pad_n = ((n_total + 127) // 128) * 128
            sf_slice = ws.moe_in_sf[: pad_n * ws.pad_k]
            sm120_dma_tbo_unpack_swizzle(
                ws.ipc_tensor,
                chunks_fp8[m],
                chunks_sf[m],
                chunks_ids[m],
                chunks_wts[m],
                send_idx[ep_rank],
                ws.moe_in_fp8,
                sf_slice,
                ws.moe_in_ids,
                ws.moe_in_wts,
                seg_ends,
                ws.disp_slot_offs[buf_idx],
                n_rem,
                n_total,
                ws.disp_row_bytes,
                ws.pad_k,
            )
        ws.signal_dispatch_free(buf_idx, main_s)

        out_all = ws.moe_outs[buf_idx][:n_total]
        if n_total > 0:
            pad_n = ((n_total + 127) // 128) * 128
            cutlass_fused_moe(
                input=ws.moe_in_fp8[:n_total].view(torch.float8_e4m3fn),
                token_selected_experts=ws.moe_in_ids[:n_total],
                token_final_scales=ws.moe_in_wts[:n_total],
                fc1_expert_weights=fc1_w,
                fc2_expert_weights=fc2_w,
                output_dtype=torch.bfloat16,
                quant_scales=quant_scales,
                input_sf=ws.moe_in_sf[: pad_n * ws.pad_k]
                .view(torch.float8_e8m0fnu)
                .reshape(pad_n, ws.pad_k),
                swiglu_limit=swiglu_limit,
                tp_size=1,
                tp_rank=0,
                ep_size=ep_size,
                ep_rank=ep_rank,
                use_w4_group_scaling=False,
                use_mxfp8_act_scaling=True,
                activation_type=act_type,
                tune_max_num_tokens=tune_max,
                output=out_all,
                use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
            )
            off = 0
            for peer in ws.rem_peers:
                cnt = rc[peer]
                if cnt > 0:
                    peer_slice = out_all[off : off + cnt]
                    if ws.combine_mxfp8:
                        sm120_dma_tbo_quant_pack_combine(
                            peer_slice,
                            ws.comb_send[buf_idx][peer],
                            ws.comb_row_bytes,
                        )
                    else:
                        ws.comb_send[buf_idx][peer][:cnt].view(torch.bfloat16).copy_(
                            peer_slice
                        )
                    off += cnt
        ev_comb = torch.cuda.Event()
        ev_comb.record(main_s)
        ws.push_combine_dma(buf_idx, rc, ev_comb)
        return out_all[n_rem:n_total]

    # --- Pipelined Execution ---
    # Step 0: Fire Dispatch DMA(mb 0) while Main computes shared_experts(full x)
    # reusing the pre-quantized MXFP8 activation!
    pack_and_push_dispatch(0)

    shared_out = None
    if (
        not skip_shared_experts
        and moe.shared_experts is not None
        and moe.num_fused_shared_experts == 0
        and T_local > 0
    ):
        pre_quant = None
        if accepts_mxfp8_swizzled_input(moe.shared_experts.gate_up_proj):
            pre_quant = Mxfp8SwizzledInput(
                x_fp8.view(torch.float8_e4m3fn), x_sf_swiz
            )
        shared_out = moe._forward_shared_experts(
            hidden_states,
            gemm_output_zero_allocator=gemm_output_zero_allocator,
            pre_quant_input=pre_quant,
        )

    shared_chunks = (
        [shared_out[boundaries[m] : boundaries[m + 1]] for m in range(num_mb)]
        if shared_out is not None
        else [None] * num_mb
    )
    out = torch.empty_like(hidden_states)
    out_chunks = [out[boundaries[m] : boundaries[m + 1]] for m in range(num_mb)]
    self_outs: list[Optional[torch.Tensor]] = [None] * num_mb

    def finalize_mb(m: int) -> None:
        buf_idx = m & 1
        ws.wait_combine_ready(buf_idx, main_s)
        _, tok_pos = plans[m]
        sm120_dma_tbo_reduce(
            ws.ipc_tensor,
            self_outs[m],
            tok_pos,
            shared_chunks[m],
            out_chunks[m],
            ws.comb_slot_offs[buf_idx],
            ep_rank,
            ep_size,
            ws.comb_row_bytes,
            ws.combine_mxfp8,
        )
        ws.signal_combine_free(buf_idx, main_s)

    for m in range(num_mb):
        if m + 1 < num_mb:
            pack_and_push_dispatch(m + 1)
        self_outs[m] = run_merged_moe(m)
        if m > 0:
            finalize_mb(m - 1)

    finalize_mb(num_mb - 1)
    return out


def prewarm_sm120_dma_tbo_moe(model: torch.nn.Module) -> None:
    """Eagerly initialize IPC workspace and run FlashInfer AutoTuner for cutlass_fused_moe."""
    from flashinfer.autotuner import autotune
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    sample_moe: Optional[DeepseekV2MoE] = None
    for module in model.modules():
        if isinstance(module, DeepseekV2MoE):
            sample_moe = module
            break
    if sample_moe is None:
        return

    experts = sample_moe.experts
    qm = experts.quant_method
    ep_size = int(experts.moe_ep_size)
    ep_rank = int(experts.moe_ep_rank)
    H = int(experts.hidden_size)
    top_k = int(experts.top_k)
    group = get_parallel().moe_ep_group.device_group

    cap = _default_max_tokens_per_mb(ep_size)
    ws = get_sm120_dma_tbo_workspace(
        ep_rank=ep_rank,
        ep_size=ep_size,
        hidden_size=H,
        top_k=top_k,
        min_tokens_per_mb=cap,
        group=group,
    )

    # Autotune cutlass_fused_moe across the full prefill token range so serving
    # never falls back to tactic=-1.
    tune_max = max(max_prefill_buffer_tokens() or 28672, cap * ep_size)
    device = experts.w13_weight.device
    n_tune = min(cap, 4096)
    pad_n = ((n_tune + 127) // 128) * 128
    dummy_in = ws.moe_in_fp8[:n_tune].view(torch.float8_e4m3fn)
    dummy_sf = (
        ws.moe_in_sf[: pad_n * ws.pad_k]
        .view(torch.float8_e8m0fnu)
        .reshape(pad_n, ws.pad_k)
    )
    dummy_ids = torch.arange(n_tune * top_k, dtype=torch.int32, device=device).reshape(
        n_tune, top_k
    ) % int(experts.num_experts)
    dummy_wts = torch.full((n_tune, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    dummy_out = ws.moe_outs[0][:n_tune]
    w_gs = qm._mxfp4_weight_global_scale_tensor
    quant_scales = [
        experts.w13_weight_scale_inv.view(torch.int32),
        w_gs,
        experts.w2_weight_scale_inv.view(torch.int32),
        w_gs,
    ]
    act_type = (
        ActivationType.SwigluStep if qm._use_swiglu_step else ActivationType.Swiglu
    )
    with autotune(True):
        cutlass_fused_moe(
            input=dummy_in,
            token_selected_experts=dummy_ids,
            token_final_scales=dummy_wts,
            fc1_expert_weights=experts.w13_weight.view(torch.int64),
            fc2_expert_weights=experts.w2_weight.view(torch.int64),
            output_dtype=torch.bfloat16,
            quant_scales=quant_scales,
            input_sf=dummy_sf,
            swiglu_limit=qm._swiglu_limit_tensor,
            tp_size=1,
            tp_rank=0,
            ep_size=ep_size,
            ep_rank=ep_rank,
            use_w4_group_scaling=False,
            use_mxfp8_act_scaling=True,
            activation_type=act_type,
            tune_max_num_tokens=tune_max,
            output=dummy_out,
            use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
        )
    torch.cuda.synchronize()
    dist.barrier(group=group)
    if ep_rank == 0:
        logger.info(
            "Prewarmed SM120 Hardware-DMA P2P TBO MoE (ep=%d, cap=%d tok/mb, combine=%s, tune_max=%d).",
            ep_size,
            ws.max_tokens_per_mb,
            "mxfp8" if ws.combine_mxfp8 else "bf16",
            tune_max,
        )
