"""Unit tests for segment_settlement: continuation settlement, idempotent retries, and rollback voiding."""

from __future__ import annotations

import contextlib
import io
import json
import random
import unittest

from tanker_backhaul import cli
from tanker_backhaul.coordinator import TankerBackhaulCoordinator
from tanker_backhaul.corridor_parity_bench import CorridorParityBenchService
from tanker_backhaul.http_api import TankerHTTPApp
from tanker_backhaul.segment_settlement import (
    SegmentSettlementService,
    SettlementSessionNotFoundError,
    SettlementSessionStateError,
)
from tanker_backhaul.tanker_ledger_wal import (
    IdempotencyConflictError,
    StalePolicyError,
    TankerLedgerStore,
)


def _window_of(slots: list[dict]) -> tuple[int, int]:
    epochs = [s["event_epoch_ms"] for s in slots]
    return min(epochs), max(epochs)


class TestSegmentSettlement(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = CorridorParityBenchService()
        self.coord = TankerBackhaulCoordinator(":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def _bids(self, count: int, seed: int, policy_version: int = 1) -> list[dict]:
        return [s.to_dict() for s in self.bench.generate_sample_bids(count=count, seed=seed, policy_version=policy_version)]

    def _open_payload(
        self, session_id: str, segment_id: str, slots: list[dict], expected: int,
        policy_version: int = 1, window: tuple[int, int] | None = None,
    ) -> dict:
        ws, we = window if window is not None else _window_of(slots)
        return {
            "session_id": session_id,
            "segment_id": segment_id,
            "expected_segments": expected,
            "window_start_ms": ws,
            "window_end_ms": we,
            "policy_version": policy_version,
            "slots": slots,
        }

    def test_out_of_order_segments_final_matches_whole_batch_exactly(self) -> None:
        slots = self._bids(60, seed=42)
        reference = self.coord.process_batch(
            {"batch_id": "whole", "policy_version": 1, "expected_revision": 0, "slots": slots}
        )

        other = TankerBackhaulCoordinator(":memory:")
        try:
            segs = [slots[i : i + 10] for i in range(0, 60, 10)]
            ws, we = _window_of(slots)
            for idx in [3, 0, 5, 1, 4, 2]:
                res = other.submit_segment(
                    {
                        "session_id": "S-parity",
                        "segment_id": f"seg-{idx}",
                        "expected_segments": 6,
                        "window_start_ms": ws,
                        "window_end_ms": we,
                        "policy_version": 1,
                        "slots": segs[idx],
                    }
                )
                self.assertEqual(res["status"], "ACCEPTED")
            decision = other.settle_session("S-parity", now_ms=we + 1)
        finally:
            other.close()

        self.assertEqual(decision["decision"], "FINAL")
        self.assertTrue(decision["committed"])
        self.assertEqual(decision["weights"], reference["weights"])
        self.assertEqual(decision["bias"], reference["bias"])
        self.assertEqual(decision["revision"], reference["revision"])
        self.assertGreater(decision["scores_emitted"], 0)

    def test_cross_slice_boundary_final_matches_whole_batch_exactly(self) -> None:
        slots = self._bids(600, seed=99)
        reference = self.coord.process_batch(
            {"batch_id": "whole-600", "policy_version": 1, "expected_revision": 0, "slots": slots}
        )
        other = TankerBackhaulCoordinator(":memory:")
        try:
            segs = [slots[i : i + 37] for i in range(0, 600, 37)]
            ws, we = _window_of(slots)
            order = list(range(len(segs)))
            random.Random(1).shuffle(order)
            for idx in order:
                other.submit_segment(
                    {
                        "session_id": "S-600",
                        "segment_id": f"seg-{idx}",
                        "expected_segments": len(segs),
                        "window_start_ms": ws,
                        "window_end_ms": we,
                        "policy_version": 1,
                        "slots": segs[idx],
                    }
                )
            decision = other.settle_session("S-600", now_ms=we + 1)
        finally:
            other.close()
        self.assertEqual(decision["weights"], reference["weights"])
        self.assertEqual(decision["bias"], reference["bias"])

    def test_segment_retry_same_payload_deduplicated(self) -> None:
        slots = self._bids(30, seed=7)
        payload = self._open_payload("S-retry", "seg-0", slots[:10], expected=3)
        first = self.coord.submit_segment(payload)
        self.assertEqual(first["status"], "ACCEPTED")
        self.assertEqual(first["arrived_segments"], 1)

        retry = self.coord.submit_segment(payload)
        self.assertEqual(retry["status"], "DEDUPLICATED")
        self.assertEqual(retry["arrived_segments"], 1)

        detail = self.coord.get_settlement("S-retry")
        self.assertEqual(detail["session"]["accepted_slots"], first["accepted_slots"])
        self.assertEqual(len(detail["segments"]), 1)

    def test_waybill_retry_under_new_segment_id_not_double_scored(self) -> None:
        slots = self._bids(30, seed=8)
        window = _window_of(slots)
        ws, we = window
        self.coord.submit_segment(self._open_payload("S-dup", "seg-0", slots[:10], expected=3, window=window))
        repackaged = self.coord.submit_segment(self._open_payload("S-dup", "seg-0-retry", slots[:10], expected=3, window=window))
        self.assertEqual(repackaged["status"], "ACCEPTED")
        self.assertEqual(repackaged["accepted_slots"], 0)
        self.assertEqual(repackaged["duplicate_slots"], 10)

        self.coord.submit_segment(self._open_payload("S-dup", "seg-2", slots[10:], expected=3, window=window))
        decision = self.coord.settle_session("S-dup", now_ms=we + 1)
        self.assertEqual(decision["decision"], "FINAL")

        other = TankerBackhaulCoordinator(":memory:")
        try:
            reference = other.process_batch(
                {"batch_id": "whole-dedup", "policy_version": 1, "expected_revision": 0, "slots": slots}
            )
        finally:
            other.close()
        self.assertEqual(decision["weights"], reference["weights"])
        detail = self.coord.get_settlement("S-dup")
        self.assertEqual(detail["session"]["accepted_slots"], 30)
        self.assertEqual(detail["session"]["duplicate_slots"], 10)

    def test_same_segment_id_different_payload_conflicts(self) -> None:
        slots = self._bids(20, seed=9)
        window = _window_of(slots)
        self.coord.submit_segment(self._open_payload("S-conflict", "seg-0", slots[:10], expected=2, window=window))
        with self.assertRaises(IdempotencyConflictError):
            self.coord.submit_segment(self._open_payload("S-conflict", "seg-0", slots[10:], expected=2, window=window))

    def test_session_capacity_rejects_extra_segments(self) -> None:
        slots = self._bids(20, seed=10)
        window = _window_of(slots)
        self.coord.submit_segment(self._open_payload("S-cap", "seg-0", slots[:10], expected=1, window=window))
        with self.assertRaises(SettlementSessionStateError):
            self.coord.submit_segment(self._open_payload("S-cap", "seg-1", slots[10:], expected=1, window=window))

    def test_decision_policy_hold_partial_then_final(self) -> None:
        slots = self._bids(30, seed=11)
        window = _window_of(slots)
        ws, we = window
        horizon = we + 300_000
        self.coord.submit_segment(self._open_payload("S-dec", "seg-0", slots[:10], expected=3, window=window))

        hold = self.coord.settle_session("S-dec", now_ms=we - 1)
        self.assertEqual(hold["decision"], "HOLD")
        self.assertEqual(hold["scores_emitted"], 0)

        below_quorum = self.coord.settle_session("S-dec", now_ms=horizon + 1)
        self.assertEqual(below_quorum["decision"], "HOLD")
        self.assertEqual(below_quorum["scores_emitted"], 0)

        self.coord.submit_segment(self._open_payload("S-dec", "seg-1", slots[10:20], expected=3, window=window))
        rev_before = self.coord.get_state()["revision"]
        partial = self.coord.settle_session("S-dec", now_ms=horizon + 2)
        self.assertEqual(partial["decision"], "PARTIAL")
        self.assertGreater(partial["scores_emitted"], 0)
        self.assertFalse(partial["committed"])
        self.assertEqual(self.coord.get_state()["revision"], rev_before)

        detail = self.coord.get_settlement("S-dec")
        self.assertGreater(detail["score_counts"].get("PROVISIONAL", 0), 0)

        self.coord.submit_segment(self._open_payload("S-dec", "seg-2", slots[20:], expected=3, window=window))
        final = self.coord.settle_session("S-dec", now_ms=horizon + 3)
        self.assertEqual(final["decision"], "FINAL")
        self.assertTrue(final["committed"])

        detail = self.coord.get_settlement("S-dec")
        self.assertEqual(detail["session"]["state"], "SETTLED_FINAL")
        self.assertGreater(detail["score_counts"].get("FINAL", 0), 0)
        self.assertGreater(detail["score_counts"].get("SUPERSEDED", 0), 0)
        self.assertEqual(detail["score_counts"].get("PROVISIONAL", 0), 0)

        replay = self.coord.settle_session("S-dec", now_ms=horizon + 4)
        self.assertEqual(replay["decision"], "FINAL")
        self.assertEqual(replay["revision"], final["revision"])
        self.assertEqual(self.coord.get_state()["revision"], final["revision"])

    def test_rollback_voids_unsettled_session_and_withdraws_scores(self) -> None:
        slots_v1 = self._bids(10, seed=12, policy_version=1)
        self.coord.submit_segment(self._open_payload("S-v1", "seg-0", slots_v1, expected=2, policy_version=1))

        self.coord.publish_policy({"rule_name": "v2"})
        slots_v2 = self._bids(12, seed=13, policy_version=2)
        window2 = _window_of(slots_v2)
        _, we2 = window2
        self.coord.submit_segment(self._open_payload("S-v2", "seg-0", slots_v2[:6], expected=2, policy_version=2, window=window2))
        partial = self.coord.settle_session("S-v2", now_ms=we2 + 300_001)
        self.assertEqual(partial["decision"], "PARTIAL")

        receipt = self.coord.rollback_policy(1, reason="rule_defect")
        self.assertIn("S-v2", receipt["voided_sessions"])
        self.assertNotIn("S-v1", receipt["voided_sessions"])
        self.assertGreater(receipt["withdrawn_scores"], 0)

        detail = self.coord.get_settlement("S-v2")
        self.assertEqual(detail["session"]["state"], "VOIDED")
        self.assertGreater(detail["score_counts"].get("WITHDRAWN", 0), 0)
        self.assertEqual(detail["score_counts"].get("PROVISIONAL", 0), 0)

        with self.assertRaises(SettlementSessionStateError):
            self.coord.settle_session("S-v2")
        with self.assertRaises(SettlementSessionStateError):
            self.coord.submit_segment(self._open_payload("S-v2", "seg-1", slots_v2[6:], expected=2, policy_version=2, window=window2))

        v1_detail = self.coord.get_settlement("S-v1")
        self.assertEqual(v1_detail["session"]["state"], "OPEN")

    def test_rollback_withdraws_final_scores_of_rolled_back_version(self) -> None:
        self.coord.publish_policy({"rule_name": "v2"})
        slots_v2 = self._bids(12, seed=14, policy_version=2)
        ws2, we2 = _window_of(slots_v2)
        self.coord.submit_segment(self._open_payload("S-v2-final", "seg-0", slots_v2, expected=1, policy_version=2))
        final = self.coord.settle_session("S-v2-final", now_ms=we2 + 1)
        self.assertEqual(final["decision"], "FINAL")
        self.assertTrue(final["committed"])

        receipt = self.coord.rollback_policy(1, reason="bad_rule")
        self.assertNotIn("S-v2-final", receipt["voided_sessions"])
        self.assertGreater(receipt["withdrawn_scores"], 0)
        detail = self.coord.get_settlement("S-v2-final")
        self.assertEqual(detail["session"]["state"], "SETTLED_FINAL")
        self.assertGreater(detail["score_counts"].get("WITHDRAWN", 0), 0)
        self.assertEqual(detail["score_counts"].get("FINAL", 0), 0)

    def test_out_of_window_waybills_rejected_and_never_scored(self) -> None:
        slots = self._bids(10, seed=15)
        window = _window_of(slots)
        ws, we = window
        future = dict(slots[0], slot_id="future-waybill", event_epoch_ms=we + 60_000)
        expired = dict(slots[1], slot_id="expired-waybill", event_epoch_ms=ws - 300_001)
        grace_ok = dict(slots[2], slot_id="grace-waybill", event_epoch_ms=ws - 300_000)
        payload = self._open_payload("S-window", "seg-0", slots + [future, expired, grace_ok], expected=1, window=window)
        res = self.coord.submit_segment(payload)
        self.assertEqual(res["rejected_slots"], 2)
        self.assertEqual(res["accepted_slots"], 11)

        decision = self.coord.settle_session("S-window", now_ms=we + 1)
        self.assertEqual(decision["decision"], "FINAL")
        detail = self.coord.get_settlement("S-window")
        scored_ids = {s["slot_id"] for s in detail["scores"]}
        self.assertNotIn("future-waybill", scored_ids)
        self.assertNotIn("expired-waybill", scored_ids)

    def test_stale_policy_session_settle_rejected_until_rollback_restores(self) -> None:
        slots = self._bids(10, seed=16)
        _, we = _window_of(slots)
        self.coord.submit_segment(self._open_payload("S-stale", "seg-0", slots, expected=1, policy_version=1))
        self.coord.publish_policy({"rule_name": "v2"})
        with self.assertRaises(StalePolicyError):
            self.coord.settle_session("S-stale", now_ms=we + 1)

        self.coord.rollback_policy(1, reason="restore_v1")
        decision = self.coord.settle_session("S-stale", now_ms=we + 1)
        self.assertEqual(decision["decision"], "FINAL")
        self.assertTrue(decision["committed"])

    def test_unknown_session_raises_not_found(self) -> None:
        with self.assertRaises(SettlementSessionNotFoundError):
            self.coord.settle_session("no-such-session")
        with self.assertRaises(SettlementSessionNotFoundError):
            self.coord.get_settlement("no-such-session")

    def test_settlement_bench_within_five_times_baseline(self) -> None:
        report = self.bench.run_segment_settlement_bench(items=1500, segment_size=50, max_allowed_ratio=5.0)
        self.assertEqual(report.items, 1500)
        self.assertEqual(report.decision, "FINAL")
        self.assertEqual(report.accepted_slots, 1500)
        self.assertLessEqual(report.time_ratio, 5.0)
        self.assertLessEqual(report.memory_ratio, 5.0)
        self.assertTrue(report.within_limits)


class TestSegmentSettlementHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = TankerBackhaulCoordinator(":memory:")
        self.app = TankerHTTPApp(self.coord)
        self.bench = CorridorParityBenchService()

    def tearDown(self) -> None:
        self.coord.close()

    def _slots(self, count: int, seed: int) -> list[dict]:
        return [s.to_dict() for s in self.bench.generate_sample_bids(count=count, seed=seed)]

    def test_http_segment_settle_and_query_flow(self) -> None:
        slots = self._slots(20, seed=21)
        ws = min(s["event_epoch_ms"] for s in slots)
        we = max(s["event_epoch_ms"] for s in slots)
        body = json.dumps(
            {
                "session_id": "http-S",
                "segment_id": "seg-0",
                "expected_segments": 1,
                "window_start_ms": ws,
                "window_end_ms": we,
                "slots": slots,
            }
        ).encode("utf-8")
        st1, r1 = self.app.dispatch("POST", "/api/v1/tanker/segments", body)
        self.assertEqual(st1, 200)
        self.assertEqual(r1["status"], "ACCEPTED")

        st2, r2 = self.app.dispatch("POST", "/api/v1/tanker/segments", body)
        self.assertEqual(st2, 200)
        self.assertEqual(r2["status"], "DEDUPLICATED")

        st3, r3 = self.app.dispatch(
            "POST", "/api/v1/tanker/settlements/settle", json.dumps({"session_id": "http-S", "now_ms": we + 1}).encode("utf-8")
        )
        self.assertEqual(st3, 200)
        self.assertEqual(r3["decision"], "FINAL")
        self.assertTrue(r3["committed"])

        st4, r4 = self.app.dispatch("GET", "/api/v1/tanker/settlements?session_id=http-S")
        self.assertEqual(st4, 200)
        self.assertEqual(r4["session"]["state"], "SETTLED_FINAL")
        self.assertGreater(len(r4["scores"]), 0)

        st5, r5 = self.app.dispatch("GET", "/api/v1/tanker/settlements")
        self.assertEqual(st5, 200)
        self.assertTrue(any(s["session_id"] == "http-S" for s in r5["sessions"]))

        st6, _ = self.app.dispatch("GET", "/routes")
        self.assertEqual(st6, 200)

    def test_http_unknown_session_404_and_bad_payload_400(self) -> None:
        st1, p1 = self.app.dispatch(
            "POST", "/api/v1/tanker/settlements/settle", json.dumps({"session_id": "ghost"}).encode("utf-8")
        )
        self.assertEqual(st1, 404)
        self.assertEqual(p1["error"], "session_not_found")

        st2, p2 = self.app.dispatch("GET", "/api/v1/tanker/settlements?session_id=ghost")
        self.assertEqual(st2, 404)
        self.assertEqual(p2["error"], "session_not_found")

        st3, p3 = self.app.dispatch(
            "POST", "/api/v1/tanker/segments", json.dumps({"session_id": "x", "segment_id": "y", "slots": []}).encode("utf-8")
        )
        self.assertEqual(st3, 400)
        self.assertEqual(p3["error"], "bad_request")

    def test_http_voided_session_returns_409(self) -> None:
        self.coord.publish_policy({"rule_name": "v2"})
        slots = [s.to_dict() for s in self.bench.generate_sample_bids(count=8, seed=22, policy_version=2)]
        ws = min(s["event_epoch_ms"] for s in slots)
        we = max(s["event_epoch_ms"] for s in slots)
        body = json.dumps(
            {
                "session_id": "http-void",
                "segment_id": "seg-0",
                "expected_segments": 2,
                "window_start_ms": ws,
                "window_end_ms": we,
                "policy_version": 2,
                "slots": slots[:4],
            }
        ).encode("utf-8")
        st1, _ = self.app.dispatch("POST", "/api/v1/tanker/segments", body)
        self.assertEqual(st1, 200)

        st_rb, _ = self.app.dispatch(
            "POST", "/api/v1/tanker/policies/rollback", json.dumps({"target_version": 1, "reason": "http_test"}).encode("utf-8")
        )
        self.assertEqual(st_rb, 200)

        st2, p2 = self.app.dispatch(
            "POST", "/api/v1/tanker/settlements/settle", json.dumps({"session_id": "http-void"}).encode("utf-8")
        )
        self.assertEqual(st2, 409)
        self.assertEqual(p2["error"], "session_state_conflict")

        st3, p3 = self.app.dispatch("POST", "/api/v1/tanker/segments", body)
        self.assertEqual(st3, 409)
        self.assertEqual(p3["error"], "session_state_conflict")


class TestSegmentSettlementCli(unittest.TestCase):
    def test_cli_settle_bench_exit_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["settle-bench", "--items", "1500", "--segment-size", "50"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["within_limits"])
        self.assertEqual(parsed["decision"], "FINAL")
        self.assertLessEqual(parsed["time_ratio"], 5.0)
        self.assertLessEqual(parsed["memory_ratio"], 5.0)


class TestSegmentSettlementPersistence(unittest.TestCase):
    def test_session_survives_ledger_reopen_and_retry_still_deduped(self) -> None:
        import tempfile
        from pathlib import Path

        bench = CorridorParityBenchService()
        slots = [s.to_dict() for s in bench.generate_sample_bids(count=10, seed=31)]
        ws = min(s["event_epoch_ms"] for s in slots)
        we = max(s["event_epoch_ms"] for s in slots)
        payload = {
            "session_id": "S-persist",
            "segment_id": "seg-0",
            "expected_segments": 2,
            "window_start_ms": ws,
            "window_end_ms": we,
            "slots": slots[:5],
        }
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "settle.sqlite3"
            store1 = TankerLedgerStore(db_path)
            svc1 = SegmentSettlementService(store1)
            r1 = svc1.submit_segment(payload)
            self.assertEqual(r1.status, "ACCEPTED")
            store1.close()

            store2 = TankerLedgerStore(db_path)
            try:
                svc2 = SegmentSettlementService(store2)
                r2 = svc2.submit_segment(payload)
                self.assertEqual(r2.status, "DEDUPLICATED")
                r3 = svc2.submit_segment(dict(payload, segment_id="seg-1", slots=slots[5:]))
                self.assertEqual(r3.status, "ACCEPTED")
                decision = svc2.settle("S-persist", now_ms=we + 1)
                self.assertEqual(decision.decision, "FINAL")
                self.assertTrue(decision.committed)
            finally:
                store2.close()


if __name__ == "__main__":
    unittest.main()
