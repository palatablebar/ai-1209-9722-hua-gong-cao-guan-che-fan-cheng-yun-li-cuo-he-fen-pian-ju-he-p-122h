"""Contracts for segmented bidding continuation settlement (竞价分段接续结算)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SESSION_OPEN = "OPEN"
SESSION_SETTLED_FINAL = "SETTLED_FINAL"
SESSION_VOIDED = "VOIDED"

SCORE_PROVISIONAL = "PROVISIONAL"
SCORE_FINAL = "FINAL"
SCORE_SUPERSEDED = "SUPERSEDED"
SCORE_WITHDRAWN = "WITHDRAWN"

DECISION_HOLD = "HOLD"
DECISION_PARTIAL = "PARTIAL"
DECISION_FINAL = "FINAL"


class SettlementError(RuntimeError):
    """Base error for segmented continuation settlement failures."""


class SettlementSessionNotFoundError(SettlementError):
    """Raised when a settlement session id does not exist."""


class SettlementSessionStateError(SettlementError):
    """Raised when a session state (VOIDED / SETTLED_FINAL / capacity) forbids the operation."""


@dataclass(frozen=True)
class SegmentSubmitResult:
    """Outcome of submitting one bid segment into a settlement session."""

    session_id: str
    segment_id: str
    status: str
    policy_version: int
    session_state: str
    arrived_segments: int
    expected_segments: int
    accepted_slots: int
    duplicate_slots: int
    rejected_slots: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "segment_id": self.segment_id,
            "status": self.status,
            "policy_version": self.policy_version,
            "session_state": self.session_state,
            "arrived_segments": self.arrived_segments,
            "expected_segments": self.expected_segments,
            "accepted_slots": self.accepted_slots,
            "duplicate_slots": self.duplicate_slots,
            "rejected_slots": self.rejected_slots,
        }


@dataclass(frozen=True)
class SettlementDecision:
    """System-decided settlement outcome: HOLD, PARTIAL (provisional scores), or FINAL."""

    session_id: str
    decision: str
    reason: str
    policy_version: int
    session_state: str
    arrived_segments: int
    expected_segments: int
    accepted_slots: int
    scores_emitted: int
    score_status: str
    committed: bool
    revision: int
    weights: tuple[float, float, float, float] | None
    bias: float | None
    step_count: int | None
    gate_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "decision": self.decision,
            "reason": self.reason,
            "policy_version": self.policy_version,
            "session_state": self.session_state,
            "arrived_segments": self.arrived_segments,
            "expected_segments": self.expected_segments,
            "accepted_slots": self.accepted_slots,
            "scores_emitted": self.scores_emitted,
            "score_status": self.score_status,
            "committed": self.committed,
            "revision": self.revision,
            "weights": list(self.weights) if self.weights is not None else None,
            "bias": self.bias,
            "step_count": self.step_count,
            "gate_status": self.gate_status,
        }
