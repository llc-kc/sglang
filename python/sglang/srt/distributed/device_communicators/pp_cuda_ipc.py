"""Single-host CUDA copy-engine transport for native PP tensor messages.

The PP scheduler still sends one typed dict on its normal CPU group. For a
supported payload the dict contains an IPC descriptor instead of tensors.
Only the producer allocates staging memory. The consumer pulls directly
into local PyTorch tensors on its receive stream. No GPU thread waits for
the other stage and no allocator-owned storage is exposed through IPC.

Each of two slots has one ready event and one consumed event. CUDA waits
capture the event's *last recorded* generation, so a wait alone is unsafe.
The existing message carries the ready generation forward. A tagged CPU
acknowledgement carries the consumed generation back. The acknowledgement
means "record enqueued", not "device finished". Reuse always waits on the
corresponding CUDA event as well. All waits are local to this PP edge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.distributed.parallel_state import TensorMetadata

logger = logging.getLogger(__name__)
_SLOTS = 2
# Separate Gloo tag from the tensor dictionary (0) and scheduler messages.
_ACK = 0x50504345
_KEY = "__pp_cuda_ipc__"


@dataclass(frozen=True)
class _Frame:
    sequence: int
    size: int
    fields: dict[str, TensorMetadata]


@dataclass
class _Ack:
    sequence: int
    value: torch.Tensor
    work: dist.Work

    def finish(self):
        self.work.wait()
        if self.value.item() != self.sequence:
            raise RuntimeError("Out-of-order PP CUDA IPC slot acknowledgement")


def _local_events():
    return [torch.cuda.Event(interprocess=True) for _ in range(_SLOTS)]


def _handles(events):
    return [event.ipc_handle() for event in events]


def _remote_events(device, handles):
    return [torch.cuda.Event.from_ipc_handle(device, h) for h in handles]


class PPCudaIPC:
    def __init__(self, group, slot_bytes: int):
        self.group = group
        self._kind = "proxy"
        self._label = "PP CUDA IPC"
        self._ack_tag = _ACK
        rank = group.rank_in_group
        self._prev = rank - 1 if rank else None
        self._next = rank + 1 if not group.is_last_rank else None
        self.device = torch.cuda.current_device()
        self.capacity = slot_bytes
        self.runtime = None
        self.local = self.remote = None
        self.sent = self.received = self.fallback = 0
        self.sent_bytes = self.received_bytes = 0
        self.tx: list[_Ack | None] = [None] * _SLOTS
        self.rx: list[_Ack | None] = [None] * _SLOTS

        topology = group.all_gather_object((self.device, slot_bytes))
        if (
            slot_bytes <= 0
            or slot_bytes > (2**63 - 1) // _SLOTS
            or any(size != slot_bytes for _, size in topology)
            or len({device for device, _ in topology}) != group.world_size
        ):
            raise ValueError("PP CUDA IPC requires distinct GPUs and equal slot sizes")
        # A rank-local allocation or import can fail. Agree on the outcome
        # of each step before anyone enters the next collective or sends.
        peers = self._collective_setup("export", self._export, topology)
        self._collective_setup("import", self._connect, peers)
        logger.info(
            "%s ready rank=%d slots=%d slot_bytes=%d owned_bytes=%d",
            self._label,
            rank,
            _SLOTS,
            slot_bytes,
            _SLOTS * slot_bytes if self.local else 0,
        )

    def _collective_setup(self, phase, operation, data):
        try:
            result = (None, operation(data))
        except Exception as exc:
            result = (f"{type(exc).__name__}: {exc}", None)
        reports = self.group.all_gather_object(result)
        for rank, (error, _) in enumerate(reports):
            if error is not None:
                self._release_mappings()
                raise RuntimeError(
                    f"PP CUDA IPC {phase} failed on PP rank {rank}: {error}"
                )
        return [value for _, value in reports]

    def _export(self, topology):
        if self._prev is not None and not torch.cuda.can_device_access_peer(
            self.device, topology[self._prev][0]
        ):
            raise ValueError("PP CUDA IPC requires P2P access and common CUDA ordinals")
        self.runtime = CudaRTLibrary()
        self.ready = _local_events() if self._next is not None else []
        self.consumed = _local_events() if self._prev is not None else []
        # Dedicated allocation, independent of PyTorch's expandable segments.
        handle = None
        if self._next is not None:
            self.local = self.runtime.cudaMalloc(_SLOTS * self.capacity)
            handle = self.runtime.cudaIpcGetMemHandle(self.local)
        return handle, _handles(self.ready), _handles(self.consumed)

    def _connect(self, peers):
        if self._prev is not None:
            self.remote = self.runtime.cudaIpcOpenMemHandle(peers[self._prev][0])
            self.peer_ready = _remote_events(self.device, peers[self._prev][1])
        if self._next is not None:
            self.peer_consumed = _remote_events(self.device, peers[self._next][2])

    def _ack(self, sequence: int, *, receive: bool):
        value = torch.tensor(
            [sequence if not receive else -1], dtype=torch.long, device="cpu"
        )
        op = dist.irecv if receive else dist.isend
        neighbor = self._next if receive else self._prev
        if neighbor is None:
            raise RuntimeError("Cannot acknowledge a missing PP peer")
        peer = self.group.ranks[neighbor]
        work = op(value, peer, group=self.group.cpu_group, tag=self._ack_tag)
        return _Ack(sequence, value, work)

    def pack(self, payload):
        """Return the unmodified NCCL path for a whole unsupported message."""
        if payload.get("__msg_type__") != self._kind:
            raise ValueError("PP CUDA IPC channel and message type disagree")
        fields = {}
        size = 0
        for key, t in payload.items():
            # Scheduler layout and failure metadata travel in the CPU dict.
            if not isinstance(t, torch.Tensor):
                continue
            if (
                not t.is_cuda
                or t.device.index != self.device
                or t.layout != torch.strided
                or not t.is_contiguous()
                or t.is_conj()
                or t.is_neg()
            ):
                break
            size += t.nbytes
            fields[key] = TensorMetadata("cuda", t.dtype, t.size())
        else:
            if size == 0:
                return payload
            if self.local and 0 < size <= self.capacity:
                self._stage(payload, fields)
                self.sent += 1
                self.sent_bytes += size
                return {
                    **{k: v for k, v in payload.items() if k not in fields},
                    _KEY: _Frame(self.sent - 1, size, fields),
                }
        self.fallback += 1
        if self.fallback == 1:
            logger.warning(
                "%s using NCCL for incompatible or oversized payload", self._label
            )
        return payload

    def _stage(self, payload, fields):
        i = self.sent % _SLOTS
        stream = torch.cuda.current_stream()
        if self.tx[i] is not None:
            self.tx[i].finish()
            stream.wait_event(self.peer_consumed[i])
        ptr = self.local.value + i * self.capacity
        for key in fields:
            t = payload[key]
            if t.nbytes:
                t.record_stream(stream)
                self.runtime.cudaMemcpyAsync(
                    ptr, t.data_ptr(), t.nbytes, stream.cuda_stream
                )
                ptr += t.nbytes
        self.ready[i].record(stream)
        # Post before publishing the descriptor. No CPU round trip is on
        # this frame's forward path. Wait only on slot reuse or shutdown.
        self.tx[i] = self._ack(self.sent, receive=True)

    def unpack(self, payload):
        if _KEY not in payload:
            return payload
        desc = payload[_KEY]
        if (
            not self.remote
            or not isinstance(desc, _Frame)
            or desc.sequence != self.received
            or payload.get("__msg_type__") != self._kind
            or not 0 < desc.size <= self.capacity
        ):
            raise RuntimeError("Invalid or out-of-order PP CUDA IPC descriptor")
        size = sum(v.size.numel() * v.dtype.itemsize for v in desc.fields.values())
        if size != desc.size:
            raise RuntimeError("PP CUDA IPC byte extent disagrees with metadata")
        i = self.received % _SLOTS
        if self.rx[i] is not None:
            self.rx[i].finish()
        stream = torch.cuda.current_stream()
        stream.wait_event(self.peer_ready[i])
        ptr = self.remote.value + i * self.capacity
        result = {k: v for k, v in payload.items() if k != _KEY}
        for key, meta in desc.fields.items():
            t = torch.empty(meta.size, dtype=meta.dtype, device=self.device)
            if t.nbytes:
                self.runtime.cudaMemcpyAsync(
                    t.data_ptr(), ptr, t.nbytes, stream.cuda_stream
                )
                ptr += t.nbytes
            result[key] = t
        self.consumed[i].record(stream)
        self.rx[i] = self._ack(self.received, receive=False)
        self.received += 1
        self.received_bytes += size
        return result

    def close(self):
        """Collective, called only after normal scheduler drain."""
        for ack in self.tx + self.rx:
            if ack is not None:
                ack.finish()
        torch.cuda.synchronize()
        self._release_mappings()
        logger.info(
            "%s drained rank=%d sent=%d received=%d bytes=%d rx_bytes=%d fallback=%d",
            self._label,
            self.group.rank_in_group,
            self.sent,
            self.received,
            self.sent_bytes,
            self.received_bytes,
            self.fallback,
        )

    def _release_mappings(self):
        if self.remote:
            self.runtime.cudaIpcCloseMemHandle(self.remote)
            self.remote = None
        # No owner may free before every peer has released its mapping.
        dist.monitored_barrier(
            group=self.group.cpu_group, timeout=timedelta(seconds=10)
        )
        if self.local:
            self.runtime.cudaFree(self.local)
            self.local = None
