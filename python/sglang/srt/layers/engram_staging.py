"""Scheduler-side staging of DeepSeek-V4.1 engram rows from the shared host table.

Without ATS the forward's gather of random host rows is slow (_sorted_host_reads).
The scheduler knows an extend batch's tokens before its forward, so it snapshots
the token windows and hands hashing, 16-thread CPU gather into reused pinned host
buffers, and non-blocking H2D copy onto a background worker + side CUDA stream.
Because the worker starts immediately while the GPU executes embed_tokens and
layer 0 (and layers 2..13 before engram layer 14), both the CPU staging work and
the PCIe H2D transfer overlap behind GPU compute.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import InterleaveCPStrategy, get_cp_strategy
from sglang.srt.layers.engram import (
    Engram,
    EngramEmbedding,
    EngramHasher,
)
from sglang.srt.model_executor.encoder_swa_replay import replay_len
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)

_GATHER_THREADS = 16
# Ring of reusable (pinned host, device) buffer slots per engram layer so consecutive
# batches never allocate fresh pin_memory buffers or overwrite in-flight GPU reads.
_NUM_STAGING_SLOTS = 4


class StagedLayerHandle:
    """Async handle for one engram layer's staged (dev_rows, dev_scales, copied_event)."""

    __slots__ = ("_ready", "_result", "_error", "_consumed_event")

    def __init__(self, consumed_event: torch.cuda.Event) -> None:
        self._ready = threading.Event()
        self._result: Optional[tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]] = (
            None
        )
        self._error: Optional[BaseException] = None
        self._consumed_event = consumed_event

    def set_result(
        self, rows: torch.Tensor, scales: torch.Tensor, copied: torch.cuda.Event
    ) -> None:
        self._result = (rows, scales, copied)
        self._ready.set()

    def set_error(self, exc: BaseException) -> None:
        self._error = exc
        self._ready.set()

    def resolve(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, torch.cuda.Event]:
        self._ready.wait()
        if self._error is not None:
            raise self._error
        assert self._result is not None
        rows, scales, copied = self._result
        return rows, scales, copied, self._consumed_event


# Per engram layer: either a StagedLayerHandle or a resolved 3-tuple.
StagedRows = list[StagedLayerHandle]


class _LayerSlotBuffers:
    """Reusable pinned-host and GPU buffers for one (slot, engram_layer)."""

    def __init__(
        self, weight_cols: int, scale_cols: int, device: torch.device
    ) -> None:
        self.weight_cols = weight_cols
        self.scale_cols = scale_cols
        self.device = device
        self.capacity = 0
        self.host_w: Optional[torch.Tensor] = None
        self.host_s: Optional[torch.Tensor] = None
        self.dev_w: Optional[torch.Tensor] = None
        self.dev_s: Optional[torch.Tensor] = None
        self.consumed_event = torch.cuda.Event()
        self.has_pending_consume = False

    def ensure_capacity(self, num_rows: int) -> None:
        if num_rows <= self.capacity and self.host_w is not None:
            return
        # Round up to 1024-row granularity to avoid frequent reallocations while ramping.
        new_cap = max(num_rows, ((num_rows + 1023) // 1024) * 1024)
        self.host_w = torch.empty(
            (new_cap, self.weight_cols), dtype=torch.uint8, pin_memory=True
        )
        self.host_s = torch.empty(
            (new_cap, self.scale_cols), dtype=torch.uint8, pin_memory=True
        )
        self.dev_w = torch.empty(
            (new_cap, self.weight_cols), dtype=torch.uint8, device=self.device
        )
        self.dev_s = torch.empty(
            (new_cap, self.scale_cols), dtype=torch.uint8, device=self.device
        )
        self.capacity = new_cap


class EngramRowStager:
    def __init__(
        self,
        hasher: EngramHasher,
        embeds: list[EngramEmbedding],
        device: torch.device,
    ):
        self.hasher = hasher
        # fp8 and e8m0 have no CPU index_select; the gather moves bytes.
        self.tables = [
            (e.weight.data.view(torch.uint8), e.scale.data.view(torch.uint8))
            for e in embeds
        ]
        self.device = device
        self.pool = ThreadPoolExecutor(_GATHER_THREADS)
        # Single-worker FIFO coordinator overlaps CPU hash + 16-thread gather + async
        # H2D behind GPU layer 0 (and layers 2..13 before engram layer 14).
        self._coord = ThreadPoolExecutor(max_workers=1)
        # The schedule stream waits on the running forward (the WAR barrier), so
        # copies there would not overlap it; each layer waits on its copy's event.
        self.copy_stream = torch.cuda.Stream(device)
        self._slots = [
            [
                _LayerSlotBuffers(w.shape[1], s.shape[1], device)
                for w, s in self.tables
            ]
            for _ in range(_NUM_STAGING_SLOTS)
        ]
        self._slot_cursor = 0
        self._worker_device_init = False

    @classmethod
    def from_model(
        cls, model: torch.nn.Module, hasher: EngramHasher, device: torch.device
    ) -> Optional[EngramRowStager]:
        """A stager when every engram table is shared_host_table_without_ats."""
        if not envs.SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING.get():
            return None
        engrams = sorted(
            (m for m in model.modules() if isinstance(m, Engram)),
            key=lambda m: m.layer_hash_index,
        )
        embeds = [m.embed for m in engrams]
        cp_size = get_parallel().attn_cp_size
        if (
            not embeds
            or (
                cp_size > 1
                and not isinstance(get_cp_strategy(), InterleaveCPStrategy)
            )
            or not all(e.shared_host_table_without_ats for e in embeds)
        ):
            return None
        for e in embeds:
            e.enable_scheduler_staging()
        return cls(hasher, embeds, device)

    def stage(self, batch: ScheduleBatch) -> Optional[StagedRows]:
        """Snapshot an extend batch's token slices and launch async CPU hash +
        16-thread gather + H2D staging, returning per-layer handles immediately."""
        if not batch.forward_mode.is_extend_without_speculative():
            return None
        snapshot = self._snapshot_segments(batch)
        if snapshot is None:
            return None
        parallel = get_parallel()
        cp_size = parallel.attn_cp_size
        cp_rank = parallel.attn_cp_rank
        is_cp_extend = (
            cp_size > 1 and batch.forward_mode.is_context_parallel_extend()
        )
        slot_idx = self._slot_cursor
        self._slot_cursor = (self._slot_cursor + 1) % _NUM_STAGING_SLOTS
        slot_bufs = self._slots[slot_idx]
        handles = [StagedLayerHandle(buf.consumed_event) for buf in slot_bufs]
        debug = envs.SGLANG_DEBUG_ENGRAM_STAGING.get()
        self._coord.submit(
            self._stage_worker,
            snapshot,
            cp_size,
            cp_rank,
            is_cp_extend,
            slot_bufs,
            handles,
            debug,
        )
        return handles

    def _stage_worker(
        self,
        segments: list[tuple[np.ndarray, int, int]],
        cp_size: int,
        cp_rank: int,
        is_cp_extend: bool,
        slot_bufs: list[_LayerSlotBuffers],
        handles: list[StagedLayerHandle],
        debug: bool,
    ) -> None:
        try:
            if not self._worker_device_init:
                torch.cuda.set_device(self.device)
                self._worker_device_init = True
            t0 = time.perf_counter() if debug else 0.0
            tokens, blocked = self._build_windows(segments)
            pad_rows = 0
            if is_cp_extend and tokens.shape[0] >= cp_size:
                total = tokens.shape[0]
                # Each row already holds its lookback window, so slice before
                # hashing to do 1/cp_size of the CPU work per rank.
                tokens = tokens[cp_rank::cp_size].contiguous()
                blocked = blocked[cp_rank::cp_size].contiguous()
                max_rank_len = (total + cp_size - 1) // cp_size
                pad_rows = max_rank_len - tokens.shape[0]
            ids, _ = self.hasher.hash_windows(tokens, blocked)
            if pad_rows > 0:
                ids = torch.cat(
                    [ids, ids.new_zeros(pad_rows, *ids.shape[1:])], dim=0
                )
            t1 = time.perf_counter() if debug else 0.0
            for layer, ((weight, scale), buf, handle) in enumerate(
                zip(self.tables, slot_bufs, handles)
            ):
                if buf.has_pending_consume:
                    buf.consumed_event.synchronize()
                    buf.has_pending_consume = False
                layer_ids = ids[:, layer].reshape(-1)
                n_rows = layer_ids.numel()
                buf.ensure_capacity(n_rows)
                assert (
                    buf.host_w is not None
                    and buf.host_s is not None
                    and buf.dev_w is not None
                    and buf.dev_s is not None
                )
                host_w = buf.host_w[:n_rows]
                host_s = buf.host_s[:n_rows]
                self._gather_pair(weight, scale, layer_ids, host_w, host_s)
                dev_w = buf.dev_w[:n_rows]
                dev_s = buf.dev_s[:n_rows]
                with torch.cuda.stream(self.copy_stream):
                    dev_w.copy_(host_w, non_blocking=True)
                    dev_s.copy_(host_s, non_blocking=True)
                    copied = torch.cuda.Event()
                    copied.record()
                buf.has_pending_consume = True
                handle.set_result(dev_w, dev_s, copied)
            if debug:
                logger.info(
                    "engram async staging: %d tokens, hash %.1f ms, gather + copy issue %.1f ms",
                    ids.shape[0],
                    (t1 - t0) * 1e3,
                    (time.perf_counter() - t1) * 1e3,
                )
        except BaseException as exc:
            for handle in handles:
                if not handle._ready.is_set():
                    handle.set_error(exc)

    def _snapshot_segments(
        self, batch: ScheduleBatch
    ) -> Optional[list[tuple[np.ndarray, int, int]]]:
        """Copy only each request's active token slice on the scheduler thread so
        background windowing/hashing never races with later mutations to req."""
        lookback = self.hasher.max_ngram_size - 1
        resets = batch.encoder_swa_reset or []
        replay = [
            replay_len(p) if r else 0 for r, p in zip(resets, batch.prefix_lens)
        ]
        replay += [0] * (len(batch.reqs) - len(replay))
        segments: list[tuple[np.ndarray, int, int]] = []
        for req, prefix, extend, head in zip(
            batch.reqs, batch.prefix_lens, batch.extend_lens, replay, strict=True
        ):
            start, length = prefix - head, extend + head
            fill_ids = req.full_untruncated_fill_ids
            if start + length > len(fill_ids):
                # A decode row's newest token can still be on the device.
                return None
            if length == 0:
                continue
            lo = max(0, start - lookback)
            seg = np.asarray(fill_ids[lo : start + length], dtype=np.int64)
            segments.append((seg, start, length))
        return segments if segments else None

    def _build_windows(
        self, segments: list[tuple[np.ndarray, int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The host twin of the windows EngramHasher builds on the device: tokens
        [T, n], column s the s-th predecessor, and blocked [T, n], the look-back
        past the sequence start."""
        max_ngram_size = self.hasher.max_ngram_size
        lookback = max_ngram_size - 1
        tokens, positions = [], []
        for seg, start, length in segments:
            lo = max(0, start - lookback)
            pad_left = lookback - (start - lo)
            if pad_left > 0:
                seg = np.concatenate([np.zeros(pad_left, np.int64), seg])
            tokens.append(
                np.lib.stride_tricks.sliding_window_view(seg, max_ngram_size)[
                    :, ::-1
                ]
            )
            positions.append(np.arange(start, start + length))
        positions_t = torch.from_numpy(np.concatenate(positions))
        blocked = positions_t.unsqueeze(-1) < torch.arange(max_ngram_size)
        return torch.from_numpy(np.concatenate(tokens)), blocked

    def _gather_pair(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        ids: torch.Tensor,
        out_w: torch.Tensor,
        out_s: torch.Tensor,
    ) -> None:
        n = ids.numel()
        if n == 0:
            return
        step = -(-n // _GATHER_THREADS)

        def _gather_chunk(start: int, end: int) -> None:
            chunk_ids = ids[start:end]
            torch.index_select(weight, 0, chunk_ids, out=out_w[start:end])
            torch.index_select(scale, 0, chunk_ids, out=out_s[start:end])

        futs = [
            self.pool.submit(_gather_chunk, i, min(i + step, n))
            for i in range(0, n, step)
        ]
        for f in futs:
            f.result()
