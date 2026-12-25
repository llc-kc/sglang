import json
import random
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
from safetensors.torch import save_file

from sglang.srt.layers.moe import hybrid_megamoe
from sglang.srt.layers.moe.hybrid_megamoe import (
    HybridLayerWeightLoader,
    defer_hybrid_weights,
    placement,
)
from sglang.srt.model_loader.weight_utils import layered_safetensors_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestHybridPlacement(CustomTestCase):
    def test_layer_override_and_rank_local_cpu_tails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "placement.json"
            world = 4
            for count in (32, 48, 64):
                width, cold = 384 // world, count // world
                ids = list(range(384))
                random.Random(count).shuffle(ids)
                ranks = [
                    dict(
                        gpu=ids[i : i + width - cold],
                        cpu=ids[i + width - cold : i + width],
                    )
                    for i in range(0, 384, width)
                ]
                config = {"default": ranks, "5": ranks[::-1]}
                path.write_text(json.dumps(config))
                for layer in (0, 5):
                    mapping = placement(world, count, layer, path)
                    for rank, entry in enumerate(config.get(str(layer), ranks)):
                        for index, logical in enumerate(
                            entry["gpu"] + entry["cpu"]
                        ):
                            self.assertEqual(mapping[logical], rank * width + index)
                ranks[0]["cpu"][0] = ranks[-1]["gpu"][0]
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "exactly once"):
                    placement(world, count, 5, path)

    def test_default_layout(self):
        for count in (32, 48, 64):
            self.assertEqual(placement(4, count, 0), list(range(384)))

    def test_invalid_layout(self):
        for world, count in (
            (1, 32),
            (2, 32),
            (2, 48),
            (2, 64),
            (8, 64),
            (4, 0),
            (4, 33),
        ):
            with self.assertRaises(ValueError):
                placement(world, count, 1)


class TestHybridLayerLoading(CustomTestCase):
    @staticmethod
    def _model(num_layers=2):
        layers = []
        for layer_id in range(num_layers):
            layer = torch.nn.Module()
            layer.layer_id = layer_id
            layer.num_local_experts = 2

            # Simulate a custom placement: logical expert 0 goes to physical
            # slot 1, expert 1 goes to slot 0, and expert 2 is remote.
            def local_ids(param, expert_id):
                return (1 - expert_id,) if expert_id < 2 else ()

            def load(param, weight, name, *, shard_id, expert_id):
                slot = 1 - expert_id
                column = 1 if shard_id == "w3" else 0
                param.data[slot, column].copy_(weight)

            layer._weight_loader_expert_ids = local_ids
            for name, shards in hybrid_megamoe._RAW_SHARDS.items():
                param = torch.nn.Parameter(
                    torch.empty(2, len(shards)), requires_grad=False
                )
                param.weight_loader = load
                setattr(layer, name, param)
            original = layer.w13_weight
            defer_hybrid_weights(layer)
            assert layer.w13_weight is original
            assert layer.w13_weight.weight_loader is load
            layers.append(layer)
        return torch.nn.ModuleList(layers)

    @staticmethod
    def _load_layer(loader, layer):
        for name, shards in hybrid_megamoe._RAW_SHARDS.items():
            param = getattr(layer, name)
            for expert in (0, 1, 2):
                for i, shard in enumerate(shards):
                    loader.load(
                        param,
                        torch.tensor(float(10 * expert + i)),
                        name,
                        shard_id=shard,
                        expert_id=expert,
                    )

    def test_only_one_raw_layer_and_pack_immediately(self):
        model = self._model()
        loader = HybridLayerWeightLoader(model)
        packed = []

        def pack(layer):
            for other in model:
                if other is not layer:
                    self.assertTrue(all(p.numel() == 0 for p in other.parameters()))
            for name, shards in hybrid_megamoe._RAW_SHARDS.items():
                param = getattr(layer, name)
                torch.testing.assert_close(
                    param.data,
                    torch.tensor(
                        [
                            [10.0 + i for i in range(len(shards))],
                            [float(i) for i in range(len(shards))],
                        ]
                    ),
                )
                param.data = param.data.new_empty(0)
            packed.append(layer.layer_id)

        self.assertTrue(all(p.numel() == 0 for p in model.parameters()))
        with patch.object(loader, "_pack", side_effect=pack):
            self._load_layer(loader, model[0])
            self.assertEqual(packed, [0])
            self.assertTrue(all(p.numel() == 0 for p in model.parameters()))
            self._load_layer(loader, model[1])
            self.assertEqual(packed, [0, 1])
            loader.finish()
        self.assertTrue(all(p.numel() == 0 for p in model.parameters()))

    def test_missing_and_duplicate_local_shards(self):
        model = self._model()
        loader = HybridLayerWeightLoader(model)
        param = model[0].w13_weight
        loader.load(param, torch.tensor(1.0), "w13", shard_id="w1", expert_id=0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            loader.load(param, torch.tensor(1.0), "w13", shard_id="w1", expert_id=0)
        with self.assertRaisesRegex(ValueError, "Missing.*layer 0"):
            loader.load(
                model[1].w13_weight,
                torch.tensor(1.0),
                "w13",
                shard_id="w1",
                expert_id=0,
            )
        with self.assertRaisesRegex(ValueError, "Missing.*layer 0"):
            loader.finish()

    def test_missing_whole_layer(self):
        model = self._model()
        loader = HybridLayerWeightLoader(model)
        with self.assertRaisesRegex(ValueError, "Missing Hybrid MegaMoE layers"):
            loader.finish()

    def test_reader_orders_layers_across_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            first = str(Path(directory) / "a.safetensors")
            second = str(Path(directory) / "b.safetensors")
            save_file(
                {
                    "layers.10.ffn.experts.0.w1.weight": torch.tensor([10]),
                    "layers.2.ffn.experts.0.w1.weight": torch.tensor([2]),
                },
                first,
            )
            save_file(
                {
                    "model.layers.2.mlp.experts.0.down_proj.weight": torch.tensor([22]),
                    "layers.0.ffn.experts.0.w1.weight": torch.tensor([0]),
                    "embed.weight": torch.tensor([-1]),
                },
                second,
            )
            weights = list(layered_safetensors_weights_iterator([first, second]))
            self.assertEqual(
                [tensor.item() for _, tensor in weights], [-1, 0, 2, 22, 10]
            )


@dataclass
class _FakeTensors:
    topk_ids: object


class TestHybridPrefetch(CustomTestCase):
    def _check_schedule(self, num_layers):
        calls = []
        pipeline = SimpleNamespace(
            layers={},
            slots=[
                SimpleNamespace(owner=None, ready=Mock(), consumed=Mock())
                for _ in range(2)
            ],
        )

        def stage(layer):
            if layer.slot.owner is not layer:
                calls.append(("load", layer.layer_id))
                layer.slot.owner = layer

        pipeline.stage = stage
        fake_torch = MagicMock()
        fake_torch.cuda.is_current_stream_capturing.return_value = False
        fake_backend = SimpleNamespace(
            _ensure_flashinfer_megamoe_layer=lambda group, **kwargs: group.layer_id,
            _forward_megamoe_bucketed=lambda layer_id, tensors: calls.append(
                ("compute", layer_id)
            ),
        )

        with (
            patch.object(hybrid_megamoe, "torch", fake_torch),
            patch.dict(
                sys.modules,
                {"sglang.srt.layers.moe.flashinfer_megamoe": fake_backend},
            ),
        ):
            layers = [
                hybrid_megamoe.HybridMegaMoE(
                    SimpleNamespace(layer_id=i, hybrid_placement=list(range(384))),
                    pipeline,
                    SimpleNamespace(layer_id=i, config=None, weights=None),
                    [SimpleNamespace(device="cuda")],
                    [],
                )
                for i in range(num_layers)
            ]
            self.assertEqual(calls, [("load", 0)])
            pipeline.slots[0].ready.synchronize.assert_called_once()
            for layer in layers:
                layer.forward(_FakeTensors(topk_ids=Mock()))
            expected = [("load", 0)]
            for i in range(num_layers - 1):
                expected.extend([("load", i + 1), ("compute", i)])
            if num_layers % 2 == 0:
                expected.extend([("load", 0), ("compute", num_layers - 1)])
            else:
                expected.extend([("compute", num_layers - 1), ("load", 0)])
            self.assertEqual(calls, expected)
            self.assertIs(pipeline.slots[0].owner, layers[0])
            # Layer 0 is already staged when a second forward starts.
            calls.clear()
            layers[0].forward(_FakeTensors(topk_ids=Mock()))
            expected = [("compute", 0)]
            if num_layers > 3:
                expected.insert(0, ("load", 1))
            self.assertEqual(calls, expected)

    def test_even_layers_prefetch_zero_before_final_compute(self):
        self._check_schedule(4)

    def test_odd_layers_refill_zero_after_final_compute(self):
        self._check_schedule(3)


if __name__ == "__main__":
    unittest.main()
