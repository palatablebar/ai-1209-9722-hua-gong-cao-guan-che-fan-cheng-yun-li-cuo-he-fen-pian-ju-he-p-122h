"""Unit tests for wash_mask_norm."""

from __future__ import annotations

from decimal import Decimal
import math
import unittest

from tanker_backhaul.hazmat_bid_intake import TankerBidSlot
from tanker_backhaul.tanker_ledger_wal import CompatibilityPolicy, DEFAULT_COMPAT_PAIRS
from tanker_backhaul.wash_mask_norm import WashMaskNormalizer


def _policy(floor: float = 1e-4) -> CompatibilityPolicy:
    return CompatibilityPolicy(
        policy_version=1,
        rule_name="test-v1",
        compat_pairs=dict(DEFAULT_COMPAT_PAIRS),
        min_scale_floor=floor,
    )


def _bid(
    slot_id: str,
    prev_m: str = "methanol",
    targ_m: str = "ethanol",
    wash: str = "STEAM_FLUSH",
    kind: str = "CANDIDATE",
    km: float = 50.0,
    ton: float = 20.0,
    rate: float = 250.0,
    ppm: float = 4.0,
) -> TankerBidSlot:
    return TankerBidSlot(
        slot_id=slot_id,
        corridor_id="east-corridor",
        tanker_id="TK-10",
        prev_medium=prev_m,
        target_medium=targ_m,
        wash_cert_level=wash,
        slot_kind=kind,
        event_epoch_ms=10_000,
        deadhead_km=km,
        payload_ton=ton,
        freight_rate_cny=rate,
        purity_ppm=ppm,
        relevance_label=1.0,
        policy_version=1,
    )


class TestWashMaskNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = WashMaskNormalizer()
        self.pol = _policy()

    def test_incompatible_wash_and_unwashed_tanks_receive_zero_mask(self) -> None:
        slots = [
            _bid("ok-1", prev_m="methanol", targ_m="ethanol", wash="STEAM_FLUSH"),
            _bid("bad-pair", prev_m="sulfuric_acid", targ_m="caustic_soda", wash="STEAM_FLUSH"),
            _bid("unwashed", prev_m="methanol", targ_m="methanol", wash="UNWASHED"),
        ]
        res = self.norm.normalize_batch("b-wash", slots, self.pol)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.incompatible_wash_count, 2)
        self.assertEqual(res.slots[1].hard_mask, 0)
        self.assertEqual(res.slots[2].hard_mask, 0)
        self.assertEqual(res.slots[1].scaled_features, (Decimal(0), Decimal(0), Decimal(0), Decimal(0)))
        self.assertEqual(res.slots[2].scaled_features, (Decimal(0), Decimal(0), Decimal(0), Decimal(0)))

    def test_padding_slots_receive_zero_mask_and_do_not_shift_moments(self) -> None:
        base = [_bid("a", km=10.0), _bid("b", km=30.0)]
        with_pad = base + [_bid("pad", kind="PADDING", wash="PAD_FILL", km=9_000_000.0)]
        m_base = self.norm.compute_channel_moments(base, self.pol)
        m_pad = self.norm.compute_channel_moments(with_pad, self.pol)
        self.assertEqual(m_base[0].active_count, 2)
        self.assertEqual(m_pad[0].active_count, 2)
        self.assertEqual(m_base[0].mean, m_pad[0].mean)
        self.assertEqual(m_base[0].scale, m_pad[0].scale)

    def test_missing_sentinels_and_non_finite_values_isolated(self) -> None:
        slots = [
            _bid("ok-1", km=40.0),
            _bid("ok-2", km=60.0),
            _bid("sent-1", km=-9999.0),
            _bid("nan-1", km=math.nan),
            _bid("inf-1", rate=math.inf),
        ]
        res = self.norm.normalize_batch("b-sent", slots, self.pol)
        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.sentinel_isolated_count, 3)
        for s in res.slots[2:]:
            self.assertEqual(s.hard_mask, 0)
            self.assertEqual(s.scaled_features, (Decimal(0), Decimal(0), Decimal(0), Decimal(0)))

    def test_shifted_moments_resist_large_baseline_offset_cancellation(self) -> None:
        small = [_bid("s1", km=10.0), _bid("s2", km=14.0), _bid("s3", km=18.0)]
        large = [_bid("l1", km=1e9 + 10.0), _bid("l2", km=1e9 + 14.0), _bid("l3", km=1e9 + 18.0)]
        m_small = self.norm.compute_channel_moments(small, self.pol)
        m_large = self.norm.compute_channel_moments(large, self.pol)
        self.assertAlmostEqual(float(m_small[0].scale), float(m_large[0].scale), places=10)
        r_small = self.norm.normalize_batch("s", small, self.pol, m_small)
        r_large = self.norm.normalize_batch("l", large, self.pol, m_large)
        for a, b in zip(r_small.slots, r_large.slots):
            self.assertAlmostEqual(float(a.scaled_features[0]), float(b.scaled_features[0]), places=10)

    def test_zero_variance_channel_uses_min_scale_floor(self) -> None:
        slots = [_bid("c1", km=80.0), _bid("c2", km=80.0), _bid("c3", km=80.0)]
        res = self.norm.normalize_batch("b-const", slots, self.pol)
        self.assertGreater(float(res.moments[0].scale), 0.0)
        self.assertAlmostEqual(float(res.moments[0].scale), 1e-4, places=9)
        for s in res.slots:
            self.assertEqual(s.scaled_features[0], Decimal(0))

    def test_associative_moment_merge_matches_single_pass(self) -> None:
        slots = [_bid(f"m-{i}", km=1e8 + i * 7.5, ton=20.0 + i, rate=200.0 + i * 11.0) for i in range(9)]
        direct = self.norm.compute_channel_moments(slots, self.pol)
        parts = [
            self.norm.compute_channel_moments(slots[:2], self.pol),
            self.norm.compute_channel_moments(slots[2:5], self.pol),
            self.norm.compute_channel_moments(slots[5:], self.pol),
        ]
        merged = self.norm.merge_channel_moments(parts, self.pol.min_scale_floor)
        for ch in range(4):
            self.assertEqual(direct[ch].active_count, merged[ch].active_count)
            self.assertAlmostEqual(float(direct[ch].mean), float(merged[ch].mean), places=12)
            self.assertAlmostEqual(float(direct[ch].scale), float(merged[ch].scale), places=12)


if __name__ == "__main__":
    unittest.main()
