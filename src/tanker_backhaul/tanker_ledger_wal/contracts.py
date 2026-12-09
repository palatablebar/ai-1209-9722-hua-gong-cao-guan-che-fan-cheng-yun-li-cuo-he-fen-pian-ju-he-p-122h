"""Contracts and domain exceptions for the SQLite WAL tanker compatibility ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_COMPAT_PAIRS: dict[str, tuple[str, ...]] = {
    "methanol->ethanol": ("STEAM_FLUSH", "SOLVENT_PURGE"), "ethanol->methanol": ("STEAM_FLUSH", "SOLVENT_PURGE"),
    "xylene->toluene": ("SOLVENT_PURGE",), "toluene->xylene": ("SOLVENT_PURGE",),
    "acetic_acid->formic_acid": ("STEAM_FLUSH",), "caustic_soda->potassium_hydroxide": ("STEAM_FLUSH",),
    "liquid_nitrogen->liquid_argon": ("NITROGEN_BLANKET",), "liquid_argon->liquid_nitrogen": ("NITROGEN_BLANKET",),
    "propylene->ethylene": ("NITROGEN_BLANKET",), "ethylene->propylene": ("NITROGEN_BLANKET",),
}
SAME_MEDIUM_WASH_LEVELS: tuple[str, ...] = ("STEAM_FLUSH", "SOLVENT_PURGE", "NITROGEN_BLANKET")


class TankerLedgerError(RuntimeError):
    """Base error for tanker compatibility ledger failures."""


class VersionConflictError(TankerLedgerError):
    """Raised on optimistic lock revision mismatch."""


class StalePolicyError(TankerLedgerError):
    """Raised on superseded or rolled-back policy access."""


class IdempotencyConflictError(TankerLedgerError):
    """Raised on batch_id reuse with a different payload digest."""


@dataclass(frozen=True)
class CompatibilityPolicy:
    policy_version: int
    rule_name: str
    compat_pairs: dict[str, tuple[str, ...]]
    feature_anchors: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    min_scale_floor: float = 1e-4
    max_spike_ratio: float = 12.0
    l2_clip_norm: float = 5.0
    lr_base: float = 0.08
    lr_decay: float = 0.02
    status: str = "ACTIVE"

    def is_wash_compatible(self, prev_medium: str, target_medium: str, wash_cert_level: str) -> bool:
        wash = wash_cert_level.upper()
        if wash in {"UNWASHED", "PAD_FILL"}:
            return False
        prev_m, targ_m = prev_medium.lower().strip(), target_medium.lower().strip()
        return wash in SAME_MEDIUM_WASH_LEVELS if prev_m == targ_m else wash in self.compat_pairs.get(f"{prev_m}->{targ_m}", ())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version, "rule_name": self.rule_name,
            "compat_pairs": {k: list(v) for k, v in sorted(self.compat_pairs.items())},
            "feature_anchors": list(self.feature_anchors), "min_scale_floor": self.min_scale_floor,
            "max_spike_ratio": self.max_spike_ratio, "l2_clip_norm": self.l2_clip_norm,
            "lr_base": self.lr_base, "lr_decay": self.lr_decay, "status": self.status,
        }


@dataclass(frozen=True)
class PolicyCheckpoint:
    checkpoint_id: str
    policy_version: int
    revision: int
    weights: tuple[float, float, float, float]
    bias: float
    step_count: int
    cumulative_loss: str
    active_slots_total: int
    status: str
    payload_digest: str
    created_at_ms: int


@dataclass(frozen=True)
class BatchCommitRecord:
    batch_id: str
    policy_version: int
    revision: int
    checkpoint_id: str
    payload_digest: str
    status: str
    slot_count: int
    valid_count: int
    masked_count: int
    corridor_summary: dict[str, Any]
    committed_at_ms: int


@dataclass(frozen=True)
class CommitOutcome:
    outcome: str
    batch_id: str
    policy_version: int
    revision: int
    checkpoint: PolicyCheckpoint
    deduplicated: bool = False


@dataclass(frozen=True)
class PolicyRollbackReceipt:
    target_version: int
    rolled_back_versions: tuple[int, ...]
    frozen_batches: tuple[str, ...]
    frozen_checkpoints: tuple[str, ...]
    restored_checkpoint: PolicyCheckpoint
    voided_sessions: tuple[str, ...] = ()
    withdrawn_scores: int = 0


@dataclass(frozen=True)
class SettlementSessionRecord:
    """Persisted state of one segmented bidding continuation settlement session."""

    session_id: str
    policy_version: int
    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int
    expected_segments: int
    arrived_segments: int
    accepted_slots: int
    duplicate_slots: int
    rejected_slots: int
    quorum_ratio: float
    state: str
    settled_revision: int
    created_at_ms: int
    updated_at_ms: int

    @property
    def horizon_ms(self) -> int:
        return self.window_end_ms + max(0, self.late_grace_ms)


@dataclass(frozen=True)
class SettlementSegmentRecord:
    """Persisted record of one admitted (or deduplicated) bid segment."""

    session_id: str
    segment_id: str
    segment_digest: str
    slot_count: int
    accepted_count: int
    duplicate_count: int
    rejected_count: int
    created_at_ms: int


@dataclass(frozen=True)
class SettlementScoreRecord:
    """One emitted waybill score with its lifecycle status."""

    session_id: str
    slot_id: str
    score: float
    status: str
    revision: int
    created_at_ms: int


@dataclass(frozen=True)
class LedgerAuditEntry:
    seq: int
    event_type: str
    policy_version: int
    batch_id: str
    revision: int
    detail: dict[str, Any]
    created_at_ms: int
