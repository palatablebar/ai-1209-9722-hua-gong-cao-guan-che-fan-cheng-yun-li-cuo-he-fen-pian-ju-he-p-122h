"""Unit tests for compat_safety_gate."""

from __future__ import annotations

from decimal import Decimal
import math
import unittest

from tanker_backhaul.compat_safety_gate import CompatSafetyGate
from tanker_backhaul.corridor_exact_red import CorridorReductionResult, CorridorShardSummary
from tanker_backhaul.match_grad_accum import StepUpdateResult
from tanker_backhaul.tanker_ledger_wal import StalePolicyError, TankerLedgerStore


def _make_step(applied: bool = True, weights: tuple[float, float, float, float] = (0.1, -0.05, 0.2, 0.0), leaks: int = 0) -> StepUpdateResult:
    return StepUpdateResult(
        policy_version=1,
        applied=applied,
        step_index=0,
        learning_rate=0.08,
        clipped=False,
        grad_norm=0.4,
        mean_loss=0.5,
        active_slots=4,
        masked_slots=1,
        skipped_empty_batches=0,
        masked_leak_count=leaks,
        prev_weights=(0.0, 0.0, 0.0, 0.0),
        prev_bias=0.0,
        new_weights=weights,
        new_bias=0.01,
        weights_delta_norm=0.23,
    )


def _make_reduction(
    batch_id: str = "gate-b1",
    policy_version: int = 1,
    leak_count: int = 0,
    shards: tuple[CorridorShardSummary, ...] = (),
) -> CorridorReductionResult:
    return CorridorReductionResult(
        batch_id=batch_id,
        policy_version=policy_version,
        active_count=4,
        masked_count=1,
        masked_non_zero_contributions=leak_count,
        loss_sum=Decimal("2.0"),
        grad_sum=(Decimal("0.4"), Decimal("-0.2"), Decimal("0.8"), Decimal("0.0")),
        bias_grad_sum=Decimal("0.1"),
        corridor_shards=shards,
        canonical_digest="gate-dig",
    )


class TestCompatSafetyGate(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = TankerLedgerStore(":memory:")
        self.gate = CompatSafetyGate(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_valid_batch_passes_gate_and_commits_checkpoint(self) -> None:
        shard = CorridorShardSummary("east-corridor", 4, 1, Decimal("2"), (Decimal("0.4"), Decimal("0"), Decimal("0"), Decimal("0")), Decimal("0"), Decimal("2.1"), Decimal("0.5"), 0)
        dec = self.gate.commit_with_gate("b-ok", 0, "dig-ok", _make_reduction(shards=(shard,)), _make_step())
        self.assertTrue(dec.committed)
        self.assertEqual(dec.status, "COMMITTED")
        self.assertEqual(dec.revision, 1)
        self.assertEqual(dec.checkpoint.weights, (0.1, -0.05, 0.2, 0.0))

    def test_masked_leak_triggers_quarantine_without_mutating_weights(self) -> None:
        red = _make_reduction(batch_id="b-leak", leak_count=2)
        dec = self.gate.commit_with_gate("b-leak", 0, "dig-leak", red, _make_step(leaks=2))
        self.assertFalse(dec.committed)
        self.assertEqual(dec.status, "QUARANTINED")
        self.assertEqual(dec.verdict.status, "QUARANTINED_COMPAT_LEAK")
        self.assertEqual(dec.checkpoint.weights, (0.0, 0.0, 0.0, 0.0))

    def test_corridor_spike_quarantined_while_cryogenic_long_tail_preserved(self) -> None:
        cryo_shard = CorridorShardSummary("cryo-corridor", 3, 0, Decimal("1"), (Decimal("0.1"), Decimal("0"), Decimal("0"), Decimal("0")), Decimal("0"), Decimal("8.0"), Decimal("0.6"), 3)
        cryo_dec = self.gate.commit_with_gate("b-cryo", 0, "dig-cryo", _make_reduction("b-cryo", shards=(cryo_shard,)), _make_step())
        self.assertTrue(cryo_dec.committed)
        self.assertIn("cryo-corridor", cryo_dec.verdict.long_tail_preserved_corridors)

        spike_shard = CorridorShardSummary("spike-corridor", 3, 0, Decimal("1"), (Decimal("10"), Decimal("0"), Decimal("0"), Decimal("0")), Decimal("0"), Decimal("18.5"), Decimal("4.0"), 0)
        spike_dec = self.gate.commit_with_gate("b-spike", cryo_dec.revision, "dig-spike", _make_reduction("b-spike", shards=(spike_shard,)), _make_step(weights=(9.0, 0.0, 0.0, 0.0)))
        self.assertFalse(spike_dec.committed)
        self.assertEqual(spike_dec.verdict.status, "QUARANTINED_SPIKE")
        self.assertIn("spike-corridor", spike_dec.verdict.quarantined_corridors)

    def test_stale_policy_version_rejected_by_safety_gate(self) -> None:
        self.ledger.publish_policy("hazmat-v2")
        stale_red = _make_reduction("b-stale", policy_version=1)
        with self.assertRaises(StalePolicyError):
            self.gate.commit_with_gate("b-stale", 0, "dig-stale", stale_red, _make_step())

    def test_non_finite_candidate_weight_quarantined(self) -> None:
        dec = self.gate.commit_with_gate("b-nan", 0, "dig-nan", _make_reduction("b-nan"), _make_step(weights=(math.nan, 0.0, 0.0, 0.0)))
        self.assertFalse(dec.committed)
        self.assertEqual(dec.verdict.status, "QUARANTINED_NON_FINITE")

    def test_all_masked_corridor_passes_with_zero_weight_drift(self) -> None:
        empty_shard = CorridorShardSummary("pad-corridor", 0, 5, Decimal("0"), (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")), Decimal("0"), Decimal("0"), Decimal("0"), 0)
        red = CorridorReductionResult("b-empty", 1, 0, 5, 0, Decimal("0"), (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")), Decimal("0"), (empty_shard,), "empty")
        step = _make_step(applied=False, weights=(0.0, 0.0, 0.0, 0.0))
        dec = self.gate.commit_with_gate("b-empty", 0, "dig-empty", red, step)
        self.assertTrue(dec.committed)
        self.assertEqual(dec.verdict.corridor_reports[0].disposition, "MASKED_EMPTY")


if __name__ == "__main__":
    unittest.main()
