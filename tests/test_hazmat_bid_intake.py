"""Unit tests for hazmat_bid_intake."""

from __future__ import annotations

import unittest

from tanker_backhaul.hazmat_bid_intake import (
    HazmatBidIntakeService,
    TankerBidSlot,
    WindowWatermark,
)


def _make_slot(slot_id: str, corridor_id: str = "east-corridor", epoch_ms: int = 10_000, slot_kind: str = "CANDIDATE", wash: str = "STEAM_FLUSH") -> TankerBidSlot:
    return TankerBidSlot(
        slot_id=slot_id,
        corridor_id=corridor_id,
        tanker_id="TK-01",
        prev_medium="methanol",
        target_medium="ethanol",
        wash_cert_level=wash,
        slot_kind=slot_kind,
        event_epoch_ms=epoch_ms,
        deadhead_km=42.0,
        payload_ton=24.0,
        freight_rate_cny=280.0,
        purity_ppm=5.0,
        relevance_label=1.0,
        policy_version=1,
    )


class TestHazmatBidIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = HazmatBidIntakeService()

    def test_valid_window_acceptance_and_micro_batch_slicing(self) -> None:
        wm = WindowWatermark(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=1_000)
        slots = [_make_slot(f"s-{i}", epoch_ms=10_000 + i * 500) for i in range(7)]
        rep = self.svc.ingest_batch("b-1", slots, wm, micro_batch_size=3, policy_version=1)
        self.assertEqual(len(rep.accepted_slots), 7)
        self.assertEqual(len(rep.slices), 3)
        self.assertEqual([len(s.slots) for s in rep.slices], [3, 3, 1])

    def test_future_window_leakage_is_blocked(self) -> None:
        wm = WindowWatermark(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=1_000)
        slots = [
            _make_slot("in-win", epoch_ms=20_000),
            _make_slot("future-win", epoch_ms=20_001),
        ]
        rep = self.svc.ingest_batch("b-future", slots, wm, micro_batch_size=4)
        self.assertEqual([s.slot_id for s in rep.accepted_slots], ["in-win"])
        self.assertEqual(rep.future_rejected_count, 1)
        self.assertEqual(rep.rejected[0].reason, "FUTURE_WINDOW_LEAKAGE")

    def test_expired_late_bid_rejected_while_grace_window_accepted(self) -> None:
        wm = WindowWatermark(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=2_000)
        slots = [
            _make_slot("grace-ok", epoch_ms=8_000),
            _make_slot("expired-drop", epoch_ms=7_999),
        ]
        rep = self.svc.ingest_batch("b-late", slots, wm, micro_batch_size=4)
        self.assertEqual([s.slot_id for s in rep.accepted_slots], ["grace-ok"])
        self.assertEqual(rep.expired_rejected_count, 1)
        self.assertEqual(rep.rejected[0].reason, "EXPIRED_LATE_BID")

    def test_padding_and_empty_tank_slots_counted_without_dropping(self) -> None:
        wm = WindowWatermark(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=0)
        slots = [
            _make_slot("cand-1", slot_kind="CANDIDATE"),
            _make_slot("pad-1", slot_kind="PADDING", wash="PAD_FILL"),
            _make_slot("empty-1", slot_kind="EMPTY_TANK", wash="UNWASHED"),
        ]
        rep = self.svc.ingest_batch("b-pad", slots, wm, micro_batch_size=5)
        self.assertEqual(len(rep.accepted_slots), 3)
        self.assertEqual(rep.padding_count, 2)
        self.assertEqual(rep.slices[0].candidate_count, 1)
        self.assertEqual(rep.slices[0].padding_count, 2)

    def test_corridor_sharding_groups_by_corridor_id(self) -> None:
        slots = [
            _make_slot("s1", corridor_id="south-corridor"),
            _make_slot("s2", corridor_id="east-corridor"),
            _make_slot("s3", corridor_id="south-corridor"),
        ]
        shards = self.svc.slice_by_corridor("b-shard", slots, policy_version=1)
        self.assertEqual(len(shards), 2)
        self.assertEqual(shards[0].corridor_ids, ("south-corridor",))
        self.assertEqual(len(shards[0].slots), 2)
        self.assertEqual(shards[1].corridor_ids, ("east-corridor",))

    def test_invalid_schema_slot_recorded_as_rejected(self) -> None:
        wm = WindowWatermark(window_start_ms=10_000, window_end_ms=20_000)
        raw = [
            {"slot_id": "", "corridor_id": "east-corridor", "event_epoch_ms": 15_000, "deadhead_km": 10.0, "payload_ton": 20.0, "freight_rate_cny": 100.0, "purity_ppm": 2.0},
            {"slot_id": "ok-1", "corridor_id": "east-corridor", "event_epoch_ms": 15_000, "deadhead_km": 10.0, "payload_ton": 20.0, "freight_rate_cny": 100.0, "purity_ppm": 2.0},
        ]
        rep = self.svc.ingest_batch("b-schema", raw, wm)
        self.assertEqual(rep.schema_rejected_count, 1)
        self.assertEqual(len(rep.accepted_slots), 1)


if __name__ == "__main__":
    unittest.main()
