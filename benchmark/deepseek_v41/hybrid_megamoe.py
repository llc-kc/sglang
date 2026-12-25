"""Run with torchrun --standalone --nproc-per-node=4 on SM120."""

import dataclasses
import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist


def make_none_baseline(t, rank, world):
    """Time a synthetic DP gather + FlashInfer routed MXFP4 + reduce-scatter."""
    from flashinfer import mxfp8_quantize
    from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
        _flashinfer_cutlass_fused_moe,
    )

    cutlass, activation = _flashinfer_cutlass_fused_moe()
    n = 384 // world

    def matrix(r, c):
        w = torch.randint(256, (n, r, c // 2), dtype=torch.uint8, device="cuda")
        s = torch.full((n, r, c // 32), 120, dtype=torch.uint8, device="cuda")
        return w.view(torch.int64), s.view(torch.int32)

    w1, s1 = matrix(4608, 5120)
    w2, s2 = matrix(5120, 2304)
    ones = torch.ones(n, device="cuda")
    limit = ones * 10
    rows = len(t.hidden_states) * world
    full = torch.empty((rows, 5120), device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(t.hidden_states)
    # Precompute global routes, excluding router and TopK from both methods.
    ids = torch.empty((rows, 6), device="cuda", dtype=torch.int32)
    scores = torch.empty((rows, 6), device="cuda")
    dist.all_gather_into_tensor(ids, t.topk_ids.int())
    dist.all_gather_into_tensor(scores, t.topk_weights)

    def run(_):
        dist.all_gather_into_tensor(full, t.hidden_states)
        x, scale = mxfp8_quantize(full, is_sf_swizzled_layout=True, alignment=32)
        y = torch.empty_like(full)
        cutlass(
            input=x,
            token_selected_experts=ids,
            token_final_scales=scores,
            fc1_expert_weights=w1,
            fc2_expert_weights=w2,
            output_dtype=torch.bfloat16,
            quant_scales=[s1, ones, s2, ones],
            input_sf=scale,
            swiglu_limit=limit,
            tp_size=1,
            tp_rank=0,
            ep_size=world,
            ep_rank=rank,
            use_w4_group_scaling=False,
            use_mxfp8_act_scaling=True,
            activation_type=activation.Swiglu,
            tune_max_num_tokens=8192,
            output=y,
        )
        dist.reduce_scatter_tensor(output, y)

    run(None)
    return run


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    world = dist.get_world_size()
    if world != 4:
        dist.destroy_process_group()
        raise ValueError("Hybrid MegaMoE benchmark requires four ranks")
    from flashinfer.moe_ep import MoEEpTensors
    from sglang.srt.environ import envs
    from sglang.srt.layers.dp_attention import _DpGatheredBufferWrapper
    from sglang.srt.layers.moe.flashinfer_megamoe import _forward_megamoe_bucketed
    from sglang.srt.layers.moe.hybrid_megamoe import prepare_hybrid
    from sglang.srt.runtime_context import get_parallel

    get_parallel().override_permanently(
        moe_ep_group=SimpleNamespace(device_group=dist.group.WORLD)
    )
    envs.SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK.set(6144)
    if envs.SGLANG_FLASHINFER_MEGAMOE_CPU_EXPERTS.get() == 0:
        envs.SGLANG_FLASHINFER_MEGAMOE_CPU_EXPERTS.set(32)
    torch.manual_seed(1234)
    perm = torch.randperm(384).tolist()
    torch.manual_seed(rank + 32)
    n = 384 // world

    def weight(rows, cols):
        return torch.randint(
            256, (n, rows, cols // 2), device="cuda", dtype=torch.uint8
        )

    layers = []
    for idx in range(4):
        layer = SimpleNamespace(
            layer_id=idx,
            moe_ep_size=world,
            moe_ep_rank=rank,
            hybrid_placement=perm,
            num_local_experts=n,
            hidden_size=5120,
            top_k=6,
            intermediate_size_per_partition=2304,
            moe_runner_config=SimpleNamespace(swiglu_limit=10),
            w13_weight=weight(4608, 5120),
            w2_weight=weight(5120, 2304),
            w13_weight_scale_inv=torch.full((n, 4608, 160), 1 / 128, device="cuda"),
            w2_weight_scale_inv=torch.full((n, 5120, 72), 1 / 128, device="cuda"),
        )
        layers.append(prepare_hybrid(layer))

    cases = [[128] * world, [4096] * world, [6144] * world]
    for counts in cases:
        rows = counts[rank]
        _DpGatheredBufferWrapper._global_num_tokens = counts
        physical = torch.rand(rows, 384, device="cuda").topk(6).indices
        # Exercise rank boundaries and the last expert on each rank.
        physical[:2] = torch.tensor(
            [[0, 95, 96, 191, 192, 287], [288, 383, 94, 190, 286, 382]],
            device="cuda",
        )
        logical = torch.tensor(perm, device="cuda").argsort()[physical]
        t = MoEEpTensors(
            hidden_states=torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16),
            topk_ids=logical,
            topk_weights=torch.rand(rows, 6, device="cuda").softmax(-1),
        )

        for idx, layer in enumerate(layers):
            out = layer.forward(t).clone()
            mega = layer.group._flashinfer_megamoe_layer
            assert mega._kernel.protocol_error(mega._workspace) == 0
            for dst, src in zip(layer.views, layer.cold):
                assert torch.equal(dst[-len(src) :].cpu(), src)
            ref = _forward_megamoe_bucketed(
                mega, dataclasses.replace(t, topk_ids=physical)
            )
            err = (ref.float() - out.float()).norm() / ref.float().norm()
            dist.all_reduce(err, op=dist.ReduceOp.MAX)
            if not rank:
                print(rows, idx, "max relative L2", err.item(), flush=True)
            assert err < 0.005

        if rows < 4096:
            continue

        def measure(fn, sequence=layers):
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                for layer in sequence:
                    fn(layer)
            torch.cuda.synchronize()
            ms = torch.tensor((time.perf_counter() - start) * 50, device="cuda")
            dist.all_reduce(ms, op=dist.ReduceOp.MAX)
            return ms.item()

        hybrid = measure(lambda layer: layer.forward(t))
        # Hold a fixed layer in the shared tail for the resident measurement.
        layers[0].forward(t)
        base = dataclasses.replace(t, topk_ids=physical)
        resident = measure(
            lambda _: _forward_megamoe_bucketed(
                layers[0].group._flashinfer_megamoe_layer, base
            )
        )
        if "--baseline" in sys.argv:
            baseline = measure(make_none_baseline(t, rank, world))
            if not rank:
                print(world, rows, "synthetic none ms", baseline, flush=True)
        if not rank:
            print(
                world,
                rows,
                "hybrid ms",
                hybrid,
                "resident ms",
                resident,
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
