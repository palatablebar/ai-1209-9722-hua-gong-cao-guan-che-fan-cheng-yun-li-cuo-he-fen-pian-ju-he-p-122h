"""Unit tests for corridor_exact_red."""

from __future__ import annotations

from decimal import Decimal
import math
import unittest

from tanker_backhaul.corridor_exact_red import CorridorExactReducer
from tanker_backhaul.hazmat_bid_intake import TankerBidSlot
from tanker_backhaul.tanker_ledger_wal import CompatibilityPolicy, DEFAULT_COMPAT_PAIRS
from tanker_backhaul.wash_mask_norm import WashMaskNormalizer


def _policy() -> CompatibilityPolicy:
    return CompatibilityPolicy(1, "red-v1", dict(DEFAULT_COMPAT_PAIRS))


def _slot(slot_id: str, corridor_id: str, km: float, rate: float, wash: str = "STEAM_FLUSH", hazard: str = "FLAMMABLE") -> TankerBidSlot:
    return TankerBidSlot(
        slot_id=slot_id,
        corridor_id=corridor_id,
        tanker_id="TK-5",
        prev_medium="methanol",
        target_medium="ethanol" if hazard != "CRYOGENIC" else "methanol",
        wash_cert_level=wash,
        slot_kind="CANDIDATE",
        event_epoch_ms=10_000,
        deadhead_km=km,
        payload_ton=22.0,
        freight_rate_cny=rate,
        purity_ppm=3.0,
        relevance_label=1.0 if int(km) % 2 == 0 else 0.0,
        hazard_class=hazard,
        policy_version=1,
    )


class TestCorridorExactRed(unittest.TestCase):
    def setUp(self) -> None:
        self.pol = _policy()
        self.norm = WashMaskNormalizer()
        self.red = CorridorExactReducer()

    def test_masked_slots_contribute_exact_zero_loss_and_gradient(self) -> None:
        active_only = [
            _slot("a1", "east", 20.0, 300.0),
            _slot("a2", "east", 41.0, 350.0),
        ]
        with_masked = active_only + [
            _slot("m1", "east", 99.0, 999.0, wash="UNWASHED"),
        ]
        n1 = self.norm.normalize_batch("b1", active_only, self.pol)
        n2 = self.norm.normalize_batch("b2", with_masked, self.pol)
        r1 = self.red.reduce_batch(n1, (0.2, -0.1, 0.3, 0.0), 0.1, self.pol, include_slot_details=True)
        r2 = self.red.reduce_batch(n2, (0.2, -0.1, 0.3, 0.0), 0.1, self.pol, include_slot_details=True)
        self.assertEqual(r1.loss_sum, r2.loss_sum)
        self.assertEqual(r1.grad_sum, r2.grad_sum)
        self.assertEqual(r2.masked_non_zero_contributions, 0)
        masked_detail = [d for d in r2.slot_gradients if d.slot_id == "m1"][0]
        self.assertEqual(masked_detail.loss, Decimal(0))
        self.assertEqual(masked_detail.feature_grads, (Decimal(0), Decimal(0), Decimal(0), Decimal(0)))

    def test_extreme_logits_remain_finite_without_overflow(self) -> None:
        slots = [_slot("e1", "east", 10.0, 200.0), _slot("e2", "east", 50.0, 500.0)]
        norm = self.norm.normalize_batch("ext", slots, self.pol)
        res = self.red.reduce_batch(norm, (500.0, -500.0, 500.0, -500.0), 250.0, self.pol)
        self.assertTrue(math.isfinite(res.mean_loss))
        self.assertTrue(all(math.isfinite(float(g)) for g in res.grad_sum))

    def test_permutation_and_corridor_shard_split_invariance(self) -> None:
        slots = [
            _slot("s1", "east", 12.0, 210.0),
            _slot("s2", "south", 31.0, 310.0),
            _slot("s3", "east", 44.0, 410.0),
            _slot("s4", "south", 55.0, 510.0),
        ]
        m_global = self.norm.compute_channel_moments(slots, self.pol)
        n_full = self.norm.normalize_batch("full", slots, self.pol, m_global)
        n_rev = self.norm.normalize_batch("rev", list(reversed(slots)), self.pol, m_global)
        r_full = self.red.reduce_batch(n_full, (0.1, 0.2, -0.1, 0.05), 0.0, self.pol)
        r_rev = self.red.reduce_batch(n_rev, (0.1, 0.2, -0.1, 0.05), 0.0, self.pol)
        self.assertEqual(r_full.loss_sum, r_rev.loss_sum)
        self.assertEqual(r_full.grad_sum, r_rev.grad_sum)

        east_n = self.norm.normalize_batch("east", [s for s in slots if s.corridor_id == "east"], self.pol, m_global)
        south_n = self.norm.normalize_batch("south", [s for s in slots if s.corridor_id == "south"], self.pol, m_global)
        r_east = self.red.reduce_batch(east_n, (0.1, 0.2, -0.1, 0.05), 0.0, self.pol)
        r_south = self.red.reduce_batch(south_n, (0.1, 0.2, -0.1, 0.05), 0.0, self.pol)
        r_merged = self.red.merge_reductions("merged", [r_south, r_east])
        self.assertEqual(r_full.loss_sum, r_merged.loss_sum)
        self.assertEqual(r_full.grad_sum, r_merged.grad_sum)

    def test_canonical_digest_invariant_to_arrival_order(self) -> None:
        slots = [_slot("k2", "south", 20.0, 220.0), _slot("k1", "east", 10.0, 200.0)]
        m = self.norm.compute_channel_moments(slots, self.pol)
        r1 = self.red.reduce_batch(self.norm.normalize_batch("o1", slots, self.pol, m), (0.0, 0.0, 0.0, 0.0), 0.0, self.pol)
        r2 = self.red.reduce_batch(self.norm.normalize_batch("o2", list(reversed(slots)), self.pol, m), (0.0, 0.0, 0.0, 0.0), 0.0, self.pol)
        self.assertEqual(r1.canonical_digest, r2.canonical_digest)

    def test_cryogenic_active_count_tracked_per_corridor_shard(self) -> None:
        slots = [
            _slot("c1", "cryo-line", 18.0, 620.0, wash="NITROGEN_BLANKET", hazard="CRYOGENIC"),
            _slot("c2", "east", 24.0, 240.0, wash="STEAM_FLUSH", hazard="FLAMMABLE"),
        ]
        norm = self.norm.normalize_batch("cryo", slots, self.pol)
        red = self.red.reduce_batch(norm, (0.1, 0.1, 0.1, 0.1), 0.0, self.pol)
        by_cid = {cs.corridor_id: cs for cs in red.corridor_shards}
        self.assertEqual(by_cid["cryo-line"].cryogenic_active_count, 1)
        self.assertEqual(by_cid["east"].cryogenic_active_count, 0)

    def test_policy_version_mismatch_raises_in_reducer(self) -> None:
        slots = [_slot("v1", "east", 10.0, 200.0)]
        norm = self.norm.normalize_batch("b1", slots, self.pol)
        pol_v2 = CompatibilityPolicy(2, "red-v2", dict(DEFAULT_COMPAT_PAIRS))
        with self.assertRaises(ValueError):
            self.red.reduce_batch(norm, (0.0, 0.0, 0.0, 0.0), 0.0, pol_v2)


if __name__ == "__main__":
    unittest.main()
