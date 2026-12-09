"""Segmented bidding continuation settlement (竞价分段接续结算).

Cross-port backhaul bids arrive split into segments that may land out of order.
Segments are admitted incrementally into a settlement session with two-level
idempotency (segment digest + per-session waybill/slot dedup), so disconnect
retries never score the same waybill twice. The system alone decides when to
emit scores: HOLD while waiting would not stall loading unduly, PARTIAL
(provisional, weight-free) once the admission horizon passed with a quorum of
segments, and FINAL once all segments arrived. FINAL settlement recomputes the
whole deduplicated slot set in one canonical exact-Decimal pass, producing
weights bit-identical to the single whole-batch computation.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Mapping, Sequence

from tanker_backhaul.compat_safety_gate.service import CompatSafetyGate
from tanker_backhaul.corridor_exact_red.service import CorridorExactReducer
from tanker_backhaul.hazmat_bid_intake.contracts import TankerBidSlot, WindowWatermark
from tanker_backhaul.hazmat_bid_intake.service import HazmatBidIntakeService
from tanker_backhaul.match_grad_accum.service import MatchGradAccumulator
from tanker_backhaul.segment_settlement.contracts import (
    DECISION_FINAL,
    DECISION_HOLD,
    DECISION_PARTIAL,
    SCORE_FINAL,
    SCORE_PROVISIONAL,
    SESSION_OPEN,
    SESSION_SETTLED_FINAL,
    SESSION_VOIDED,
    SegmentSubmitResult,
    SettlementDecision,
    SettlementSessionNotFoundError,
    SettlementSessionStateError,
)
from tanker_backhaul.tanker_ledger_wal.contracts import (
    CompatibilityPolicy,
    IdempotencyConflictError,
    SettlementSessionRecord,
    StalePolicyError,
)
from tanker_backhaul.tanker_ledger_wal.service import TankerLedgerStore
from tanker_backhaul.wash_mask_norm.service import WashMaskNormalizer

DEFAULT_QUORUM_RATIO = 0.5
SETTLE_SLICE_SIZE = 250


class SegmentSettlementService:
    """Orchestrates continuation settlement sessions over the exact reduction pipeline."""

    def __init__(
        self,
        ledger: TankerLedgerStore,
        intake: HazmatBidIntakeService | None = None,
        normalizer: WashMaskNormalizer | None = None,
        reducer: CorridorExactReducer | None = None,
        gate: CompatSafetyGate | None = None,
        default_quorum_ratio: float = DEFAULT_QUORUM_RATIO,
    ) -> None:
        self._ledger = ledger
        self._intake = intake if intake is not None else HazmatBidIntakeService()
        self._normalizer = normalizer if normalizer is not None else WashMaskNormalizer()
        self._reducer = reducer if reducer is not None else CorridorExactReducer()
        self._gate = gate if gate is not None else CompatSafetyGate(ledger)
        self._default_quorum_ratio = min(1.0, max(0.0, float(default_quorum_ratio)))

    # ------------------------------------------------------------------ submit
    def submit_segment(self, payload: Mapping[str, Any]) -> SegmentSubmitResult:
        session_id = str(payload.get("session_id", "")).strip()
        segment_id = str(payload.get("segment_id", "")).strip()
        if not session_id or not segment_id:
            raise ValueError("session_id and segment_id must be non-empty strings")
        raw_slots = payload.get("slots", [])
        if not isinstance(raw_slots, Sequence) or isinstance(raw_slots, (str, bytes)):
            raise ValueError("slots must be a JSON array")
        now_ms = int(payload.get("now_ms", int(time.time() * 1000)))

        digest = self._segment_digest(session_id, segment_id, raw_slots)
        session = self._ledger.get_settlement_session(session_id)
        if session is None:
            session = self._open_session_from_payload(session_id, payload, raw_slots, now_ms)
        else:
            self._validate_session_params(session, payload)

        if session.state == SESSION_VOIDED:
            raise SettlementSessionStateError(
                f"Settlement session '{session_id}' was voided by policy rollback; segments are rejected"
            )
        if session.state == SESSION_SETTLED_FINAL:
            raise SettlementSessionStateError(
                f"Settlement session '{session_id}' is already finally settled"
            )

        existing = self._ledger.get_settlement_segment(session_id, segment_id)
        if existing is not None:
            if existing.segment_digest == digest:
                return SegmentSubmitResult(
                    session_id, segment_id, "DEDUPLICATED", session.policy_version, session.state,
                    session.arrived_segments, session.expected_segments,
                    0, 0, 0,
                )
            raise IdempotencyConflictError(
                f"Segment '{segment_id}' of session '{session_id}' was already submitted with a different payload"
            )

        if session.arrived_segments >= session.expected_segments:
            raise SettlementSessionStateError(
                f"Settlement session '{session_id}' already received all {session.expected_segments} segments"
            )

        watermark = WindowWatermark(session.window_start_ms, session.window_end_ms, session.late_grace_ms)
        report = self._intake.ingest_batch(
            f"{session_id}#{segment_id}", raw_slots, watermark,
            micro_batch_size=max(1, len(raw_slots)), policy_version=session.policy_version,
        )

        known_ids = self._ledger.list_settlement_slot_ids(session_id)
        seen: set[str] = set()
        new_slots: list[dict[str, Any]] = []
        duplicate_count = 0
        for slot in report.accepted_slots:
            if slot.slot_id in known_ids or slot.slot_id in seen:
                duplicate_count += 1
                continue
            seen.add(slot.slot_id)
            new_slots.append(slot.to_dict())

        self._ledger.record_settlement_segment(
            session_id=session_id,
            segment_id=segment_id,
            segment_digest=digest,
            accepted_slots=new_slots,
            slot_count=len(raw_slots),
            duplicate_count=duplicate_count,
            rejected_count=len(report.rejected),
            now_ms=now_ms,
        )
        updated = self._ledger.get_settlement_session(session_id)
        assert updated is not None
        return SegmentSubmitResult(
            session_id, segment_id, "ACCEPTED", updated.policy_version, updated.state,
            updated.arrived_segments, updated.expected_segments,
            len(new_slots), duplicate_count, len(report.rejected),
        )

    # ------------------------------------------------------------------ settle
    def settle(self, session_id: str, now_ms: int | None = None) -> SettlementDecision:
        session = self._ledger.get_settlement_session(session_id)
        if session is None:
            raise SettlementSessionNotFoundError(f"Settlement session '{session_id}' not found")
        if session.state == SESSION_VOIDED:
            raise SettlementSessionStateError(
                f"Settlement session '{session_id}' was voided by policy rollback; its scores were withdrawn"
            )
        now = int(now_ms) if now_ms is not None else int(time.time() * 1000)

        if session.state == SESSION_SETTLED_FINAL:
            return self._replay_final(session)

        active_policy = self._ledger.get_active_policy()
        if session.policy_version != active_policy.policy_version or active_policy.status != "ACTIVE":
            raise StalePolicyError(
                f"Settlement session '{session_id}' targets policy v{session.policy_version}, active is v{active_policy.policy_version}"
            )

        if session.arrived_segments >= session.expected_segments:
            return self._settle_final(session, active_policy, now)

        if now <= session.horizon_ms:
            return self._hold(session, f"waiting for {session.expected_segments - session.arrived_segments} missing segment(s) before admission horizon {session.horizon_ms}")
        ratio = session.arrived_segments / max(1, session.expected_segments)
        if session.accepted_slots <= 0:
            return self._hold(session, "admission horizon passed but no in-window waybills arrived; nothing scoreable yet")
        if ratio < session.quorum_ratio:
            return self._hold(session, f"admission horizon passed but arrival ratio {ratio:.2f} below quorum {session.quorum_ratio:.2f}; scoring now would risk mis-assignment")
        return self._settle_partial(session, active_policy, now)

    # ------------------------------------------------------------------ queries
    def get_settlement(self, session_id: str) -> dict[str, Any]:
        session = self._ledger.get_settlement_session(session_id)
        if session is None:
            raise SettlementSessionNotFoundError(f"Settlement session '{session_id}' not found")
        return self._session_detail(session)

    def list_settlements(self, limit: int = 100) -> dict[str, Any]:
        sessions = self._ledger.list_settlement_sessions(limit=limit)
        return {"sessions": [self._session_summary(s) for s in sessions]}

    # ------------------------------------------------------------------ internals
    def _open_session_from_payload(
        self, session_id: str, payload: Mapping[str, Any], raw_slots: Sequence[Any], now_ms: int
    ) -> SettlementSessionRecord:
        expected = int(payload.get("expected_segments", 0))
        if expected <= 0:
            raise ValueError("expected_segments must be a positive integer when opening a session")
        epochs = [
            int(s["event_epoch_ms"])
            for s in raw_slots
            if isinstance(s, Mapping) and "event_epoch_ms" in s
        ] or [s.event_epoch_ms for s in raw_slots if isinstance(s, TankerBidSlot)]
        window_start = int(payload.get("window_start_ms", min(epochs) if epochs else 0))
        window_end = int(payload.get("window_end_ms", max(epochs) if epochs else 0))
        late_grace = int(payload.get("late_grace_ms", 300_000))
        quorum = float(payload.get("quorum_ratio", self._default_quorum_ratio))
        policy_version = int(payload.get("policy_version", self._ledger.get_active_policy().policy_version))
        session, _created = self._ledger.open_settlement_session(
            session_id, policy_version, window_start, window_end, late_grace, expected, quorum, now_ms,
        )
        return session

    @staticmethod
    def _validate_session_params(session: SettlementSessionRecord, payload: Mapping[str, Any]) -> None:
        mismatched = []
        if "policy_version" in payload and int(payload["policy_version"]) != session.policy_version:
            mismatched.append("policy_version")
        if "expected_segments" in payload and int(payload["expected_segments"]) != session.expected_segments:
            mismatched.append("expected_segments")
        if "window_start_ms" in payload and int(payload["window_start_ms"]) != session.window_start_ms:
            mismatched.append("window_start_ms")
        if "window_end_ms" in payload and int(payload["window_end_ms"]) != session.window_end_ms:
            mismatched.append("window_end_ms")
        if mismatched:
            raise IdempotencyConflictError(
                f"Segment payload conflicts with session '{session.session_id}' on {', '.join(mismatched)}"
            )

    @staticmethod
    def _segment_digest(session_id: str, segment_id: str, raw_slots: Sequence[Any]) -> str:
        def _norm(slot: Any) -> dict[str, Any]:
            return slot.to_dict() if isinstance(slot, TankerBidSlot) else dict(slot)

        normalized = sorted(
            (_norm(s) for s in raw_slots),
            key=lambda d: (str(d.get("slot_id", "")), str(d.get("corridor_id", "")), int(d.get("event_epoch_ms", 0) or 0)),
        )
        blob = json.dumps(
            {"session_id": session_id, "segment_id": segment_id, "slots": normalized},
            sort_keys=True, default=str,
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:24]

    def _load_session_slots(self, session: SettlementSessionRecord) -> list[TankerBidSlot]:
        watermark = WindowWatermark(session.window_start_ms, session.window_end_ms, session.late_grace_ms)
        report = self._intake.ingest_batch(
            f"{session.session_id}#settle", self._ledger.iter_settlement_slots(session.session_id), watermark,
            micro_batch_size=SETTLE_SLICE_SIZE, policy_version=session.policy_version,
        )
        return list(report.accepted_slots)

    def _global_moments(self, session: SettlementSessionRecord, slices: list[list[TankerBidSlot]], policy: CompatibilityPolicy):
        return self._normalizer.merge_channel_moments(
            [self._normalizer.compute_channel_moments(sl, policy) for sl in slices],
            policy.min_scale_floor,
        )

    @staticmethod
    def _slices_of(slots: list[TankerBidSlot]) -> list[list[TankerBidSlot]]:
        if not slots:
            return [[]]
        return [slots[i : i + SETTLE_SLICE_SIZE] for i in range(0, len(slots), SETTLE_SLICE_SIZE)]

    def _score_slices(
        self, session: SettlementSessionRecord, slices: list[list[TankerBidSlot]], moments,
        policy: CompatibilityPolicy, weights: tuple[float, float, float, float], bias: float, tag: str,
    ) -> list[tuple[str, float]]:
        """Score active slots slice-by-slice so peak memory stays slice-bounded."""
        scores: list[tuple[str, float]] = []
        for idx, sl in enumerate(slices):
            if not sl:
                continue
            norm = self._normalizer.normalize_batch(f"{session.session_id}#{tag}-{idx}", sl, policy, moments=moments)
            score_red = self._reducer.reduce_batch(norm, weights, bias, policy, include_slot_details=True)
            scores.extend((sg.slot_id, float(sg.probability)) for sg in score_red.slot_gradients if sg.hard_mask == 1)
        return scores

    def _settle_final(self, session: SettlementSessionRecord, policy: CompatibilityPolicy, now_ms: int) -> SettlementDecision:
        slots = self._load_session_slots(session)
        slices = self._slices_of(slots)
        moments = self._global_moments(session, slices, policy)
        ckpt = self._ledger.get_latest_active_checkpoint(max_policy_version=policy.policy_version)
        accum = MatchGradAccumulator(policy, ckpt.weights, ckpt.bias, ckpt.step_count)
        slice_reductions = []
        for idx, sl in enumerate(slices):
            norm = self._normalizer.normalize_batch(f"{session.session_id}#final-{idx}", sl, policy, moments=moments)
            red = self._reducer.reduce_batch(norm, ckpt.weights, ckpt.bias, policy)
            accum.accumulate(red)
            slice_reductions.append(red)
        step = accum.finalize_step(apply_weights=False)
        gate_reduction = self._reducer.merge_reductions(f"{session.session_id}#final", slice_reductions)

        digest = hashlib.sha256(
            json.dumps(
                {"session_id": session.session_id, "slot_ids": sorted(s.slot_id for s in slots)},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:24]
        decision = self._gate.commit_with_gate(
            batch_id=f"{session.session_id}#final",
            expected_revision=self._ledger.get_current_revision(),
            payload_digest=digest,
            reduction=gate_reduction,
            step_result=step,
        )

        scores_emitted = 0
        if decision.committed:
            final_ckpt = decision.checkpoint
            existing_final = self._ledger.count_settlement_scores(session.session_id).get(SCORE_FINAL, 0)
            if existing_final == 0:
                scores = self._score_slices(session, slices, moments, policy, final_ckpt.weights, final_ckpt.bias, "score")
                if scores:
                    scores_emitted = self._ledger.emit_settlement_scores(
                        session.session_id, scores, SCORE_FINAL, decision.revision, now_ms
                    )
            else:
                scores_emitted = existing_final
        self._ledger.finalize_settlement_session(session.session_id, decision.revision, now_ms)
        self._ledger.record_settlement_audit(
            "SETTLEMENT_FINAL", session.session_id, session.policy_version,
            {"revision": decision.revision, "committed": decision.committed, "gate": decision.verdict.status, "scores_emitted": scores_emitted},
        )
        return SettlementDecision(
            session.session_id, DECISION_FINAL,
            "all segments arrived; settled in one canonical whole-batch pass" if decision.committed else f"final settlement gated: {decision.verdict.status}",
            session.policy_version, SESSION_SETTLED_FINAL,
            session.arrived_segments, session.expected_segments, session.accepted_slots,
            scores_emitted, SCORE_FINAL if decision.committed else "NONE",
            decision.committed, decision.revision,
            decision.checkpoint.weights, decision.checkpoint.bias, decision.checkpoint.step_count,
            decision.verdict.status,
        )

    def _settle_partial(self, session: SettlementSessionRecord, policy: CompatibilityPolicy, now_ms: int) -> SettlementDecision:
        slots = self._load_session_slots(session)
        slices = self._slices_of(slots)
        moments = self._global_moments(session, slices, policy)
        ckpt = self._ledger.get_latest_active_checkpoint(max_policy_version=policy.policy_version)
        scores = self._score_slices(session, slices, moments, policy, ckpt.weights, ckpt.bias, f"partial-{session.arrived_segments}")
        revision = self._ledger.get_current_revision()
        emitted = self._ledger.emit_settlement_scores(session.session_id, scores, SCORE_PROVISIONAL, revision, now_ms)
        self._ledger.record_settlement_audit(
            "SETTLEMENT_PARTIAL", session.session_id, session.policy_version,
            {"arrived_segments": session.arrived_segments, "expected_segments": session.expected_segments, "scores_emitted": emitted},
        )
        return SettlementDecision(
            session.session_id, DECISION_PARTIAL,
            f"admission horizon passed with {session.arrived_segments}/{session.expected_segments} segments; provisional scores emitted, weights untouched",
            session.policy_version, SESSION_OPEN,
            session.arrived_segments, session.expected_segments, session.accepted_slots,
            emitted, SCORE_PROVISIONAL,
            False, revision,
            None, None, None,
            "NOT_EVALUATED",
        )

    def _hold(self, session: SettlementSessionRecord, reason: str) -> SettlementDecision:
        return SettlementDecision(
            session.session_id, DECISION_HOLD, reason,
            session.policy_version, session.state,
            session.arrived_segments, session.expected_segments, session.accepted_slots,
            0, "NONE",
            False, self._ledger.get_current_revision(),
            None, None, None,
            "NOT_EVALUATED",
        )

    def _replay_final(self, session: SettlementSessionRecord) -> SettlementDecision:
        ckpt = self._ledger.get_checkpoint_at_revision(session.settled_revision)
        score_counts = self._ledger.count_settlement_scores(session.session_id)
        final_scores = score_counts.get(SCORE_FINAL, 0)
        return SettlementDecision(
            session.session_id, DECISION_FINAL,
            "session already finally settled; replaying stored outcome (idempotent)",
            session.policy_version, SESSION_SETTLED_FINAL,
            session.arrived_segments, session.expected_segments, session.accepted_slots,
            final_scores, SCORE_FINAL if final_scores else "NONE",
            ckpt is not None and ckpt.status == "ACTIVE", session.settled_revision,
            ckpt.weights if ckpt else None, ckpt.bias if ckpt else None, ckpt.step_count if ckpt else None,
            "REPLAY",
        )

    def _session_summary(self, session: SettlementSessionRecord) -> dict[str, Any]:
        return {
            "session_id": session.session_id,
            "policy_version": session.policy_version,
            "state": session.state,
            "window_start_ms": session.window_start_ms,
            "window_end_ms": session.window_end_ms,
            "late_grace_ms": session.late_grace_ms,
            "horizon_ms": session.horizon_ms,
            "expected_segments": session.expected_segments,
            "arrived_segments": session.arrived_segments,
            "accepted_slots": session.accepted_slots,
            "duplicate_slots": session.duplicate_slots,
            "rejected_slots": session.rejected_slots,
            "quorum_ratio": session.quorum_ratio,
            "settled_revision": session.settled_revision,
        }

    def _session_detail(self, session: SettlementSessionRecord) -> dict[str, Any]:
        segments = self._ledger.list_settlement_segments(session.session_id)
        scores = self._ledger.list_settlement_scores(session.session_id)
        return {
            "session": self._session_summary(session),
            "segments": [
                {
                    "segment_id": seg.segment_id,
                    "slot_count": seg.slot_count,
                    "accepted_count": seg.accepted_count,
                    "duplicate_count": seg.duplicate_count,
                    "rejected_count": seg.rejected_count,
                    "created_at_ms": seg.created_at_ms,
                }
                for seg in segments
            ],
            "scores": [
                {"slot_id": sc.slot_id, "score": sc.score, "status": sc.status, "revision": sc.revision}
                for sc in scores
            ],
            "score_counts": self._ledger.count_settlement_scores(session.session_id),
        }
