"""SM120 prefill: stream packed MXFP4 tails into alternating CAKE workspaces."""

import dataclasses
import json
import logging
import weakref
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch

logger = logging.getLogger(__name__)


def placement(world, count, layer_id, path=""):
    """Return logical -> physical ID. Each rank stores its CPU experts last."""
    if world != 4 or count not in (32, 48, 64):
        raise ValueError("Expected EP4 and 32, 48 or 64 CPU experts per layer")
    if not path:
        return list(range(384))
    config = json.loads(Path(path).read_text())
    ranks = config.get(str(layer_id), config.get("default"))
    if not isinstance(ranks, list) or len(ranks) != world:
        raise ValueError(f"Expected {world} placements for layer {layer_id}")
    order = []
    for rank in ranks:
        gpu, cpu = rank["gpu"], rank["cpu"]
        if len(gpu) != (384 - count) // world or len(cpu) != count // world:
            raise ValueError(f"Unbalanced expert counts for layer {layer_id}")
        order.extend(gpu + cpu)
    if any(type(i) is not int for i in order) or sorted(order) != list(range(384)):
        raise ValueError("Expert IDs must partition 0..383 exactly once")
    inverse = [0] * 384
    for slot, logical in enumerate(order):
        inverse[logical] = slot
    return inverse


# A w13 parameter needs both gate/up shards; w2 needs the down shard.
_RAW_SHARDS = {
    "w13_weight": ("w1", "w3"),
    "w2_weight": ("w2",),
    "w13_weight_scale_inv": ("w1", "w3"),
    "w2_weight_scale_inv": ("w2",),
}


def defer_hybrid_weights(layer):
    """Retain parameter identity/loader attributes, not all layers' raw storage."""
    layer.hybrid_raw_shapes = {}
    for name in _RAW_SHARDS:
        param = getattr(layer, name)
        if param.device.type != "cpu":
            raise ValueError("Hybrid MegaMoE expects CPU checkpoint parameters")
        layer.hybrid_raw_shapes[name] = tuple(param.shape)
        param.data = param.data.new_empty(0)


class HybridLayerWeightLoader:
    """Consume layer-ordered routed weights, packing one rank-local layer at a time.

    Keep the existing FusedMoE weight loader and expert placement. Only change
    the lifetime of its raw checkpoint parameters. A broken/incomplete shard
    fails initialization instead of packing uninitialized weights.
    """

    def __init__(self, model):
        self.layers = {}
        self.params = {}
        for layer in model.modules():
            if not hasattr(layer, "hybrid_raw_shapes"):
                continue
            if layer.layer_id in self.layers:
                raise ValueError("Duplicate Hybrid MegaMoE layer id")
            self.layers[layer.layer_id] = layer
            for name in _RAW_SHARDS:
                self.params[id(getattr(layer, name))] = (layer, name)
        self.active = None
        self.pending = set()
        self.completed = set()
        if not self.layers:
            raise ValueError("Hybrid MegaMoE has no deferred expert layers")

    def _begin(self, layer):
        if self.active is not None:
            if layer.layer_id <= self.active.layer_id:
                raise ValueError("Hybrid MegaMoE checkpoint must be layer-ordered")
            self._finish_active()
        if layer.layer_id in self.completed:
            raise ValueError("Duplicate or reloaded Hybrid MegaMoE expert weights")
        if self.completed and layer.layer_id < max(self.completed):
            raise ValueError("Hybrid MegaMoE checkpoint must be layer-ordered")
        for name, shape in layer.hybrid_raw_shapes.items():
            param = getattr(layer, name)
            param.data = param.data.new_empty(shape)
            if name.endswith("_scale_inv"):
                param.data.fill_(1)
        self.pending = {
            (name, shard, expert)
            for name, shards in _RAW_SHARDS.items()
            for shard in shards
            for expert in range(layer.num_local_experts)
        }
        self.active = layer

    def load(self, param, weight, weight_name, *, shard_id, expert_id):
        entry = self.params.get(id(param))
        if entry is None:
            return False
        layer, name = entry
        # Nonlocal experts do not allocate or read CPU pages on this rank.
        local_ids = tuple(layer._weight_loader_expert_ids(param, expert_id))
        if not local_ids:
            return True
        if layer is not self.active:
            self._begin(layer)
        keys = {(name, shard_id, expert) for expert in local_ids}
        if not keys <= self.pending:
            raise ValueError(
                f"Unexpected or duplicate Hybrid MegaMoE weights in layer "
                f"{layer.layer_id}: {sorted(keys - self.pending)}"
            )
        param.weight_loader(
            param, weight, weight_name, shard_id=shard_id, expert_id=expert_id
        )
        self.pending.difference_update(keys)
        # Pack as soon as the last rank-local shard arrives, even if the
        # checkpoint still has nonlocal experts or other tensors in this layer.
        if not self.pending:
            self._finish_active()
        return True

    def _finish_active(self):
        if self.active is None:
            return
        layer = self.active
        if self.pending:
            raise ValueError(
                f"Missing {len(self.pending)} local Hybrid MegaMoE checkpoint "
                f"tensors in layer {layer.layer_id}: {sorted(self.pending)[:6]}"
            )
        self._pack(layer)
        self.completed.add(layer.layer_id)
        self.active = None

    @staticmethod
    def _pack(layer):
        from sglang.srt.model_loader.loader import device_loading_context

        device = torch.device("cuda", torch.cuda.current_device())
        with device_loading_context(layer, device):
            layer.quant_method.process_weights_after_loading(layer)
        if any(getattr(layer, name).numel() for name in _RAW_SHARDS):
            raise RuntimeError("Hybrid MegaMoE did not release raw expert weights")
        layer.hybrid_weights_prepared = True
        logger.info("Hybrid MegaMoE: loaded and packed layer %d", layer.layer_id)

    def finish(self):
        self._finish_active()
        missing = self.layers.keys() - self.completed
        if missing:
            raise ValueError(f"Missing Hybrid MegaMoE layers: {sorted(missing)}")


def _cuda(result):
    status, *values = result
    if status != 0:
        raise RuntimeError(f"Hybrid MegaMoE CUDA VMM operation failed: {status}")
    return values[0] if values else None


class _Tail:
    """One physical tail, mapped after a different hot allocation in each layer."""

    def __init__(self, source, count):
        from cuda.bindings import driver as cu

        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = source.device.index
        self.prop = prop
        self.access = cu.CUmemAccessDesc()
        self.access.location = prop.location
        self.access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.page = _cuda(
            cu.cuMemGetAllocationGranularity(
                prop,
                cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        )
        self.size = self.round_up(source[-count:].nbytes)
        self.handle = _cuda(cu.cuMemCreate(self.size, prop, 0))
        weakref.finalize(self, cu.cuMemRelease, self.handle)

    def round_up(self, size):
        return (size + self.page - 1) // self.page * self.page

    def bind(self, source, count):
        from cuda.bindings import driver as cu

        # Align the split, leaving padding only outside CAKE's visible range.
        hot = source[:-count]
        prefix = self.round_up(hot.nbytes)
        size = prefix + self.size
        with ExitStack() as cleanup:
            ptr = _cuda(cu.cuMemAddressReserve(size, 0, 0, 0))
            cleanup.callback(cu.cuMemAddressFree, ptr, size)
            handle = _cuda(cu.cuMemCreate(prefix, self.prop, 0))
            try:
                _cuda(cu.cuMemMap(ptr, prefix, 0, handle, 0))
            finally:
                cu.cuMemRelease(handle)
            cleanup.callback(cu.cuMemUnmap, ptr, prefix)
            tail = int(ptr) + prefix
            _cuda(cu.cuMemMap(tail, self.size, 0, self.handle, 0))
            cleanup.callback(cu.cuMemUnmap, tail, self.size)
            _cuda(cu.cuMemSetAccess(ptr, size, [self.access], 1))
            owner = _MappedArray()
            owner.__cuda_array_interface__ = dict(
                version=3,
                shape=tuple(source.shape),
                typestr="|u1",
                data=(tail - hot.nbytes, False),
                strides=None,
            )
            view = torch.as_tensor(owner, device=source.device)
            if view.data_ptr() != tail - hot.nbytes:
                raise RuntimeError("Expected a zero-copy CUDA array view")
            weakref.finalize(owner, cleanup.pop_all().close)
        view[:-count].copy_(hot)
        return view


class _MappedArray:
    """PyTorch retains the CUDA array owner for the lifetime of its storage."""


class _Slot:
    def __init__(self, weights, count):
        self.tails = tuple(_Tail(t, count) for t in weights)
        self.ready = torch.cuda.Event()
        self.consumed = torch.cuda.Event()
        self.owner = None


class _Pipeline:
    def __init__(self, weights, count):
        self.slots = [_Slot(weights, count), _Slot(weights, count)]
        self.stream = torch.cuda.Stream()
        self.layers = {}

    def stage(self, group):
        slot = group.slot
        if slot.owner is group:
            return
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(group.initialized)
            if slot.owner is not None:
                self.stream.wait_event(slot.consumed)
            for dst, src in zip(group.views, group.cold):
                dst[-len(src) :].copy_(src, non_blocking=True)
            slot.ready.record()
        slot.owner = group


class HybridMegaMoE:
    def __init__(self, layer, pipeline, group, hot, cold):
        self.layer_id = layer.layer_id
        self.pipeline = pipeline
        self.slot = pipeline.slots[self.layer_id % 2]
        self.views, self.cold = hot, cold
        self.group = group
        pipeline.layers[self.layer_id] = self
        self.initialized = torch.cuda.Event()
        self.initialized.record()
        # The final sentinel maps -1 padding to -1.
        self.expert_map = torch.tensor(
            layer.hybrid_placement + [-1], device=hot[0].device, dtype=torch.long
        )
        # Prime the first layer during post-load, outside the hot prefill path.
        # Subsequent layers only fill their private resident prefix at load time.
        if self.layer_id == 0:
            self.pipeline.stage(self)
            self.slot.ready.synchronize()

    def forward(self, tensors):
        from sglang.srt.layers.moe.flashinfer_megamoe import (
            _ensure_flashinfer_megamoe_layer,
            _forward_megamoe_bucketed,
        )

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Disable CUDA graphs for Hybrid MegaMoE prefill")
        self.pipeline.stage(self)
        following = self.pipeline.layers.get(self.layer_id + 1)
        if following is None:
            following = self.pipeline.layers.get(0)
        if following is not None and following.slot is not self.slot:
            self.pipeline.stage(following)
        group = self.group
        mega = _ensure_flashinfer_megamoe_layer(
            group,
            megakernel_config=group.config,
            transformed_weights=group.weights,
            bucketed_forward=True,
        )
        routed = dataclasses.replace(
            tensors, topk_ids=self.expert_map[tensors.topk_ids.long()]
        )
        torch.cuda.current_stream().wait_event(self.slot.ready)
        output = _forward_megamoe_bucketed(mega, routed)
        self.slot.consumed.record()
        # With an odd number of layers, the last layer and layer 0 share a
        # slot. Refill it as soon as the current kernel is done reading it.
        if (
            following is not None
            and following is not self
            and following.slot is self.slot
        ):
            self.pipeline.stage(following)
        return output


def prepare_hybrid(layer):
    from flashinfer.moe_ep import (
        MoEWeightPack,
        preprocess_sm120_mxfp4_mxfp8_cake_mega_weights,
    )
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.flashinfer_megamoe import _sm120_cake_megamoe_config
    from sglang.srt.runtime_context import get_buffer

    # Prefer the FlashInfer VMM implementation when using the patched release.
    # Stock 0.7.7 wheels still use the original local implementation.
    try:
        from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake.hybrid_weights import (
            HybridCakePipeline,
        )
    except ModuleNotFoundError as exc:
        if not exc.name or not exc.name.endswith(".hybrid_weights"):
            raise
        HybridCakePipeline = _Pipeline

    world = layer.moe_ep_size
    total_cpu_experts = envs.SGLANG_FLASHINFER_MEGAMOE_CPU_EXPERTS.get()
    if (
        world != 4
        or layer.num_local_experts != 96
        or total_cpu_experts not in (32, 48, 64)
    ):
        raise ValueError(
            "Hybrid MegaMoE needs EP4, 96 local experts and 32, 48 or 64 CPU experts"
        )
    count = total_cpu_experts // world
    params = [
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
    ]
    w1, w2, s1, s2 = [p.data for p in params]
    weights = preprocess_sm120_mxfp4_mxfp8_cake_mega_weights(
        MoEWeightPack(
            w13=w1.view(torch.uint8),
            w2=w2.view(torch.uint8),
            w13_scale=s1.to(torch.float8_e8m0fnu).view(torch.uint8),
            w2_scale=s2.to(torch.float8_e8m0fnu).view(torch.uint8),
        ),
        hidden_size=layer.hidden_size,
        intermediate_size=layer.intermediate_size_per_partition,
    )
    pair = weights.w1_fp4, weights.w2_fp4
    pipeline = get_buffer(
        f"hybrid_cake_{pair[0].device}_{w1.shape}_{world}_{count}",
        lambda: HybridCakePipeline(pair, count),
    )
    slot = pipeline.slots[layer.layer_id % 2]
    cold = tuple(
        torch.empty_like(t[-count:], device="cpu", pin_memory=True).copy_(t[-count:])
        for t in pair
    )
    hot = tuple(tail.bind(t, count) for tail, t in zip(slot.tails, pair))
    weights = dataclasses.replace(weights, w1_fp4=hot[0], w2_fp4=hot[1])
    group = SimpleNamespace(
        layer_id=layer.layer_id,
        moe_ep_size=world,
        moe_ep_rank=layer.moe_ep_rank,
        hidden_size=layer.hidden_size,
        num_experts=384,
        weights=weights,
        config=_sm120_cake_megamoe_config(layer),
    )
    # Prepared packs now own all live tensors. Release raw checkpoint slots
    # before post-load restores their original CPU placement.
    for param in params:
        param.data = param.data.new_empty(0)
    return HybridMegaMoE(layer, pipeline, group, hot, cold)
