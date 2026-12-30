"""CPU tests for source ownership. No checkpoint, CUDA or process groups."""

import itertools
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.models.deepseek_common.v41_pipeline import stage_range, v41_partition
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def model(n=40, kv=(2, 8, 14, 20)):
    return SimpleNamespace(
        model_type="deepseek_v41",
        num_hidden_layers=n,
        kv_source_layer_ids=kv,
        index_source_layer_ids=(*kv, *range(kv[-1] + 4, n, 4)),
        candidate_source_layer_id=kv[-1],
        hc_pre_from_prev_sublayer=True,
    )


class PipelineTest(CustomTestCase):
    def setUp(self):
        saved = patch.dict(os.environ)
        saved.start()
        self.addCleanup(saved.stop)
        os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)

    def test_native(self):
        cfg = model()
        self.assertEqual(v41_partition(cfg, 2), (0, 20, 40))
        self.assertEqual(v41_partition(cfg, 3), (0, 8, 20, 40))
        self.assertEqual(v41_partition(cfg, 4), (0, 8, 14, 20, 40))
        self.assertEqual(v41_partition(cfg, 5), (0, 2, 8, 14, 20, 40))
        with self.assertRaisesRegex(ValueError, "cannot place"):
            v41_partition(cfg, 6)

    def test_prefill_front_keeps_checkpoint_coordinates(self):
        cfg = model()
        cfg.compress_ratios = [0, 0] + [2] * 18 + [1] * 20
        for width, expected in ((2, (0, 10, 20)), (4, (0, 5, 10, 15, 20))):
            self.assertEqual(v41_partition(cfg, width, front=True), expected)
            for rank in range(width):
                self.assertEqual(
                    stage_range(cfg, rank, width, front=True),
                    expected[rank : rank + 2],
                )
        self.assertEqual(cfg.num_hidden_layers, 40)
        self.assertEqual(v41_partition(cfg, 2), (0, 20, 40))
        self.assertEqual(v41_partition(cfg, 1, front=True), (0, 20))
        os.environ["SGLANG_PP_LAYER_PARTITION"] = "6,6,6,22"
        with self.assertRaises(ValueError):
            v41_partition(cfg, 4, front=True)
        os.environ["SGLANG_PP_LAYER_PARTITION"] = "8,6,6"
        self.assertEqual(v41_partition(cfg, 3, front=True), (0, 8, 14, 20))

    def test_encoder_transfer_omits_consumer_copies(self):
        from sglang.srt.disaggregation.utils import build_transfer_entry_pairs
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
            collect_sources_by_ratio,
        )
        from sglang.srt.mem_cache.static_kv_storage import _static_owner_region

        def region(start, end):
            pool = object.__new__(DeepSeekV4TokenToKVPool)
            pool.start_layer = start
            pool.sources_by_ratio = collect_sources_by_ratio(
                [0, 0] + [2] * 18 + [1] * 20, [2, 8, 14, 20], range(start, end)
            )
            pool.kv_pools = dict.fromkeys(pool.sources_by_ratio)
            pool.index_pools = dict.fromkeys(
                pool.kv_pools, SimpleNamespace(index_k_with_scale_buffer=[])
            )
            entries = list(range(2 * sum(map(len, pool.sources_by_ratio.values()))))
            pool.get_contiguous_buf_infos = lambda: (entries, entries, entries)
            with patch(
                "sglang.srt.disaggregation.utils.dsv41_encoder_only_prefill_enabled",
                return_value=True,
            ):
                return _static_owner_region(pool)

        decode = region(0, 40)
        self.assertEqual(decode.layer_ids, (20, 20, 2, 8, 14, 2, 8, 14))
        self.assertEqual(region(5, 10).ptrs, (1, 3))
        for width in (2, 4):
            destinations = []
            for rank in range(width):
                start = rank * (20 // width)
                stage = region(start, start + 20 // width + int(rank == width - 1))
                pairs = build_transfer_entry_pairs(
                    stage.layer_ids, decode.layer_ids, len(stage.ptrs), len(decode.ptrs)
                )
                destinations.extend(j for _, j in pairs)
            self.assertEqual(sorted(destinations), list(range(8)))

    def test_index_registration_requires_producer_only(self):
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

        pool = object.__new__(DeepSeekV4TokenToKVPool)
        pool._stage_start = 5
        pool.sources_by_ratio = {2: [2, 8]}
        mirror = SimpleNamespace(data_ptr=lambda: 100)
        producer = SimpleNamespace(data_ptr=lambda: 101)
        pool.index_pools = {
            2: SimpleNamespace(
                page_size=64, contiguous_page_row_buffers=lambda: [mirror, producer]
            )
        }
        self.assertEqual(pool.pd_index_k_page_sizes([42, 101]), [0, 64])
        with self.assertRaisesRegex(ValueError, "Missing"):
            pool.pd_index_k_page_sizes([42, 100])

    def test_legacy_pp1_decode_layer_id_inference(self):
        from sglang.srt.disaggregation.base.conn import StateType
        from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

        pool = object.__new__(DeepSeekV4TokenToKVPool)
        pool.compression_ratios = [0, 0] + [2] * 18 + [1] * 20
        pool.kv_source_layers = [2, 8, 14, 20]
        pool.index_pools = {2: SimpleNamespace(index_k_with_scale_buffer=[])}
        kv_ids, swa_ids = pool.full_encoder_transfer_layer_ids()
        self.assertEqual(kv_ids, [20, 20, 2, 8, 14, 2, 8, 14])
        self.assertEqual(swa_ids, list(range(20)))

        mgr = object.__new__(MooncakeKVManager)
        mgr.kv_args = SimpleNamespace(
            kv_layer_ids=[8, 8],
            state_types=[StateType.SWA],
            state_layer_ids=[[5, 6, 7, 8, 9]],
            dsv41_full_kv_layer_ids=kv_ids,
            dsv41_full_swa_layer_ids=swa_ids,
        )
        info = SimpleNamespace(
            dst_kv_ptrs=list(range(8)),
            dst_kv_layer_ids=[],
            dst_state_data_ptrs=[list(range(20))],
            dst_state_layer_ids=[],
        )
        mgr._fill_legacy_dsv41_decode_layer_ids(info)
        self.assertEqual(info.dst_kv_layer_ids, kv_ids)
        self.assertEqual(info.dst_state_layer_ids, [swa_ids])

    def test_irregular_global_balance(self):
        # The last stage can mask an earlier peak. The best squared cost
        # for peak 6 is 85 (2, 3, 6, 6), not 87 (5, 5, 1, 6).
        cfg = model(31, (1, 2, 5, 10, 11, 17))
        self.assertEqual(v41_partition(cfg, 5), (0, 2, 5, 11, 17, 31))
        with self.assertRaisesRegex(ValueError, "positive"):
            v41_partition(cfg, 0)

    def test_all_small_partitions(self):
        def score(path):
            spans = [b - a for a, b in itertools.pairwise(path)]
            return max(spans), sum(x * x for x in spans), path

        for cuts in itertools.combinations(range(1, 10), 4):
            cfg = model(20, (*cuts, 10))
            for size in range(2, 7):
                options = ((0, *p, 10) for p in itertools.combinations(cuts, size - 2))
                expected = min(options, key=score)
                self.assertEqual(v41_partition(cfg, size), (*expected, 20))

    def test_remapped(self):
        cfg = model(19, (2, 4, 7, 10))
        cfg.index_source_layer_ids = (2, 4, 7, 10, 12, 13, 14, 15)
        self.assertEqual(v41_partition(cfg, 4), (0, 4, 7, 10, 19))
        self.assertEqual(stage_range(cfg, 2, 4), (7, 10))
        nano = model(12, (2, 3, 4, 6))
        nano.index_source_layer_ids = (2, 3, 4, 6, 8)
        self.assertEqual(v41_partition(nano, 4), (0, 2, 4, 6, 12))
        self.assertIsNone(stage_range(cfg, 0, 1))
        cfg.model_type = "deepseek_v4"
        self.assertIsNone(stage_range(cfg, 0, 2))

    def test_explicit(self):
        os.environ["SGLANG_PP_LAYER_PARTITION"] = "14,6,20"
        self.assertEqual(v41_partition(model(), 3), (0, 14, 20, 40))
        for value in ["10,10,20", "0,20,20", "14,-6,32", "9,31", "abc", "8,6,20"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                os.environ["SGLANG_PP_LAYER_PARTITION"] = value
                v41_partition(model(), 3)

    def test_stale_source_metadata(self):
        cfg = model()
        cfg.index_source_layer_ids = (2, 14, 20)
        self.assertEqual(v41_partition(cfg, 3), (0, 14, 20, 40))
        cfg.candidate_source_layer_id = 14
        with self.assertRaisesRegex(ValueError, "candidate"):
            v41_partition(cfg, 3)


if __name__ == "__main__":
    unittest.main()
