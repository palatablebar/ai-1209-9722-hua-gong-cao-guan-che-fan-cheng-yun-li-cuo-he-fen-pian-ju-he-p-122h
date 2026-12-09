"""Unit tests for match_grad_accum."""

from __future__ import annotations

from decimal import Decimal
import unittest

from tanker_backhaul.corridor_exact_red import CorridorExactReducer, CorridorReductionResult
from tanker_backhaul.hazmat_bid_intake import TankerBidSlot
from tanker_backhaul.match_grad_accum import MatchGradAccumulator, VersionMismatchError
from tanker_backhaul.tanker_ledger_wal import CompatibilityPolicy, DEFAULT_COMPAT_PAIRS
from tanker_backhaul.wash_mask_norm import WashMaskNormalizer


def _policy(l2_clip: float = 5.0, lr_base: float = 0.1, lr_decay: float = 0.05) -> CompatibilityPolicy:
    return CompatibilityPolicy(
        policy_version=1,
        rule_name="accum-v1",
        compat_pairs=dict(DEFAULT_COMPAT_PAIRS),
        l2_clip_norm=l2_clip,
        lr_base=lr_base,
        lr_decay=lr_decay,
    )


def _bid(slot_id: str, km: float, rate: float, label: float, wash: str = "STEAM_FLUSH") -> TankerBidSlot:
    return TankerBidSlot(
        slot_id=slot_id,
        corridor_id="east-corridor",
        tanker_id="TK-7",
        prev_medium="methanol",
        target_medium="ethanol",
        wash_cert_level=wash,
        slot_kind="CANDIDATE",
        event_epoch_ms=10_000,
        deadhead_km=km,
        payload_ton=20.0 + km * 0.1,
        freight_rate_cny=rate,
        purity_ppm=4.0,
        relevance_label=label,
        policy_version=1,
    )


class TestMatchGradAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.pol = _policy()
        self.norm = WashMaskNormalizer()
        self.red = CorridorExactReducer()

    def test_micro_batch_accumulation_matches_full_batch_weights(self) -> None:
        slots = [_bid(f"s-{i}", 20.0 + i * 5.0, 200.0 + i * 15.0, float(i % 2)) for i in range(6)]
        moments = self.norm.compute_channel_moments(slots, self.pol)
        w0 = (0.05, -0.04, 0.12, 0.0)

        full_acc = MatchGradAccumulator(self.pol, weights=w0, bias=0.01)
        full_red = self.red.reduce_batch(self.norm.normalize_batch("full", slots, self.pol, moments), w0, 0.01, self.pol)
        full_acc.accumulate(full_red)
        full_step = full_acc.finalize_step()

        micro_acc = MatchGradAccumulator(self.pol, weights=w0, bias=0.01)
        for chunk in (slots[:2], slots[2:4], slots[4:]):
            r = self.red.reduce_batch(self.norm.normalize_batch("mb", chunk, self.pol, moments), w0, 0.01, self.pol)
            micro_acc.accumulate(r)
        micro_step = micro_acc.finalize_step()

        self.assertEqual(full_step.new_weights, micro_step.new_weights)
        self.assertEqual(full_step.new_bias, micro_step.new_bias)

    def test_all_masked_micro_batch_skipped_with_zero_update(self) -> None:
        masked_only = [_bid("m1", 10.0, 100.0, 1.0, wash="UNWASHED"), _bid("m2", 20.0, 200.0, 0.0, wash="PAD_FILL")]
        norm = self.norm.normalize_batch("empty", masked_only, self.pol)
        red = self.red.reduce_batch(norm, (0.3, -0.2, 0.1, 0.0), 0.05, self.pol)
        acc = MatchGradAccumulator(self.pol, weights=(0.3, -0.2, 0.1, 0.0), bias=0.05)
        acc.accumulate(red)
        step = acc.finalize_step()
        self.assertFalse(step.applied)
        self.assertEqual(step.skipped_empty_batches, 1)
        self.assertEqual(step.new_weights, (0.3, -0.2, 0.1, 0.0))
        self.assertEqual(step.weights_delta_norm, 0.0)

    def test_l2_norm_clipping_caps_large_gradient_step(self) -> None:
        tight_pol = _policy(l2_clip=0.25, lr_base=1.0, lr_decay=0.0)
        acc = MatchGradAccumulator(tight_pol, weights=(0.0, 0.0, 0.0, 0.0), bias=0.0)
        synthetic = CorridorReductionResult(
            batch_id="clip-test",
            policy_version=1,
            active_count=1,
            masked_count=0,
            masked_non_zero_contributions=0,
            loss_sum=Decimal("10"),
            grad_sum=(Decimal("3"), Decimal("4"), Decimal("0"), Decimal("0")),
            bias_grad_sum=Decimal("0"),
            corridor_shards=(),
            canonical_digest="abcd",
        )
        acc.accumulate(synthetic)
        step = acc.finalize_step()
        self.assertTrue(step.clipped)
        self.assertAlmostEqual(step.weights_delta_norm, 0.25, places=10)

    def test_learning_rate_decays_deterministically_across_steps(self) -> None:
        acc = MatchGradAccumulator(self.pol, weights=(0.0, 0.0, 0.0, 0.0), bias=0.0)
        red = CorridorReductionResult(
            batch_id="lr-test",
            policy_version=1,
            active_count=1,
            masked_count=0,
            masked_non_zero_contributions=0,
            loss_sum=Decimal("1"),
            grad_sum=(Decimal("0.5"), Decimal("0"), Decimal("0"), Decimal("0")),
            bias_grad_sum=Decimal("0"),
            corridor_shards=(),
            canonical_digest="lr01",
        )
        acc.accumulate(red)
        s0 = acc.finalize_step()
        acc.accumulate(red)
        s1 = acc.finalize_step()
        self.assertAlmostEqual(s0.learning_rate, 0.1, places=12)
        self.assertAlmostEqual(s1.learning_rate, 0.1 / 1.05, places=12)

    def test_policy_reset_purges_stale_half_accumulated_gradients(self) -> None:
        acc = MatchGradAccumulator(self.pol, weights=(0.1, 0.1, 0.1, 0.1), bias=0.0)
        red = CorridorReductionResult(
            batch_id="half",
            policy_version=1,
            active_count=2,
            masked_count=0,
            masked_non_zero_contributions=0,
            loss_sum=Decimal("2"),
            grad_sum=(Decimal("1"), Decimal("1"), Decimal("1"), Decimal("1")),
            bias_grad_sum=Decimal("0.5"),
            corridor_shards=(),
            canonical_digest="half",
        )
        acc.accumulate(red)
        self.assertEqual(acc.snapshot_buffer().active_slots, 2)
        pol_v2 = CompatibilityPolicy(2, "accum-v2", dict(DEFAULT_COMPAT_PAIRS))
        acc.reset_for_policy(pol_v2, (0.0, 0.0, 0.0, 0.0), 0.0, 0)
        buf = acc.snapshot_buffer()
        self.assertEqual(buf.policy_version, 2)
        self.assertEqual(buf.active_slots, 0)
        self.assertEqual(buf.grad_sum, (Decimal(0), Decimal(0), Decimal(0), Decimal(0)))

    def test_mismatched_policy_version_reduction_rejected(self) -> None:
        acc = MatchGradAccumulator(self.pol)
        stale_red = CorridorReductionResult(
            batch_id="stale",
            policy_version=9,
            active_count=1,
            masked_count=0,
            masked_non_zero_contributions=0,
            loss_sum=Decimal("1"),
            grad_sum=(Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")),
            bias_grad_sum=Decimal("0"),
            corridor_shards=(),
            canonical_digest="stale",
        )
        with self.assertRaises(VersionMismatchError):
            acc.accumulate(stale_red)


if __name__ == "__main__":
    unittest.main()
