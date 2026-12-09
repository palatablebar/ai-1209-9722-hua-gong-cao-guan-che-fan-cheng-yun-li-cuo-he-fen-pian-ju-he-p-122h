"""Unit tests for corridor_parity_bench."""

from __future__ import annotations

import unittest

from tanker_backhaul.corridor_parity_bench import CorridorParityBenchService
from tanker_backhaul.tanker_ledger_wal import CompatibilityPolicy, DEFAULT_COMPAT_PAIRS


class TestCorridorParityBench(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = CorridorParityBenchService()
        self.pol = CompatibilityPolicy(1, "parity-v1", dict(DEFAULT_COMPAT_PAIRS))

    def test_five_way_parity_all_modes_match_within_tolerance(self) -> None:
        bids = self.bench.generate_sample_bids(count=35, seed=101, policy_version=1)
        report = self.bench.verify_five_way_parity(bids, self.pol, micro_batch_size=7)
        self.assertTrue(report.all_equal)
        self.assertEqual(len(report.modes), 5)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_bias_diff, 1e-12)
        self.assertLessEqual(report.max_loss_diff, 1e-12)

    def test_five_way_parity_under_large_baseline_offset(self) -> None:
        bids = self.bench.generate_sample_bids(count=28, seed=202, baseline_offset=1e8, policy_version=1)
        report = self.bench.verify_five_way_parity(bids, self.pol, micro_batch_size=5)
        self.assertTrue(report.all_equal)
        self.assertLessEqual(report.max_weight_diff, 1e-12)

    def test_fault_replay_suite_all_cases_pass(self) -> None:
        summary = self.bench.run_fault_replay()
        self.assertTrue(summary.all_passed)
        self.assertEqual(summary.passed_count, summary.total_count)
        self.assertGreaterEqual(summary.total_count, 6)

    def test_linear_bench_returns_bounded_memory_and_throughput(self) -> None:
        metrics = self.bench.run_linear_bench(items=300, batch_size=50)
        self.assertEqual(metrics.items_processed, 300)
        self.assertEqual(metrics.batches_run, 6)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreater(metrics.peak_traced_kib, 0.0)
        self.assertGreater(metrics.active_slots, 0)
        self.assertGreater(metrics.masked_slots, 0)

    def test_sample_generator_includes_padding_and_incompatible_pairs(self) -> None:
        bids = self.bench.generate_sample_bids(count=30, seed=55)
        self.assertTrue(any(b.is_padding for b in bids))
        self.assertTrue(any(b.wash_cert_level == "UNWASHED" for b in bids))
        self.assertGreater(len({b.corridor_id for b in bids}), 1)

    def test_bench_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.bench.run_linear_bench(items=0, batch_size=10)
        with self.assertRaises(ValueError):
            self.bench.run_linear_bench(items=100, batch_size=0)


if __name__ == "__main__":
    unittest.main()
