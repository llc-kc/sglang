import json
import random
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.srt.layers.moe import hybrid_megamoe
from sglang.srt.layers.moe.hybrid_megamoe import placement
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
