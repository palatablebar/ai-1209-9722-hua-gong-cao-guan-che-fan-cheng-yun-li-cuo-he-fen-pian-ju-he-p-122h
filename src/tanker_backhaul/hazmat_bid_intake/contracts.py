"""Public contracts for chemical tanker backhaul bid ingestion and slicing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


VALID_SLOT_KINDS = frozenset({"CANDIDATE", "PADDING", "EMPTY_TANK"})
PADDING_SLOT_KINDS = frozenset({"PADDING", "EMPTY_TANK"})
VALID_WASH_LEVELS = frozenset(
    {"STEAM_FLUSH", "SOLVENT_PURGE", "NITROGEN_BLANKET", "UNWASHED", "PAD_FILL"}
)
VALID_HAZARD_CLASSES = frozenset({"FLAMMABLE", "CORROSIVE", "CRYOGENIC", "INERT", "PAD"})


@dataclass(frozen=True)
class TankerBidSlot:
    """Single candidate backhaul slot linking a tanker tank state to a cargo bid."""

    slot_id: str
    corridor_id: str
    tanker_id: str
    prev_medium: str
    target_medium: str
    wash_cert_level: str
    slot_kind: str
    event_epoch_ms: int
    deadhead_km: float
    payload_ton: float
    freight_rate_cny: float
    purity_ppm: float
    relevance_label: float
    hazard_class: str = "FLAMMABLE"
    policy_version: int = 1

    @property
    def is_padding(self) -> bool:
        return self.slot_kind in PADDING_SLOT_KINDS or self.wash_cert_level == "PAD_FILL"

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.corridor_id, self.slot_id, int(self.event_epoch_ms))

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "corridor_id": self.corridor_id,
            "tanker_id": self.tanker_id,
            "prev_medium": self.prev_medium,
            "target_medium": self.target_medium,
            "wash_cert_level": self.wash_cert_level,
            "slot_kind": self.slot_kind,
            "event_epoch_ms": self.event_epoch_ms,
            "deadhead_km": self.deadhead_km,
            "payload_ton": self.payload_ton,
            "freight_rate_cny": self.freight_rate_cny,
            "purity_ppm": self.purity_ppm,
            "relevance_label": self.relevance_label,
            "hazard_class": self.hazard_class,
            "policy_version": self.policy_version,
        }


@dataclass(frozen=True)
class WindowWatermark:
    """Time window bounds controlling admissible bid timestamps."""

    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 300_000

    @property
    def earliest_allowed_ms(self) -> int:
        return self.window_start_ms - max(0, self.late_grace_ms)

    def classify_epoch(self, event_epoch_ms: int) -> str:
        if event_epoch_ms > self.window_end_ms:
            return "FUTURE_LEAKAGE"
        if event_epoch_ms < self.earliest_allowed_ms:
            return "EXPIRED_LATE"
        return "ACCEPTED"


@dataclass(frozen=True)
class RejectedBidRecord:
    """Audit record for a slot rejected during intake window or schema gating."""

    slot_id: str
    corridor_id: str
    event_epoch_ms: int
    reason: str


@dataclass(frozen=True)
class IntakeBatchSlice:
    """Deterministic micro-batch slice produced by the intake service."""

    batch_id: str
    slice_index: int
    total_slices: int
    policy_version: int
    slots: tuple[TankerBidSlot, ...]
    candidate_count: int
    padding_count: int
    corridor_ids: tuple[str, ...]


@dataclass(frozen=True)
class IntakeReport:
    """Full intake outcome containing slices, rejections, and diagnostic counters."""

    batch_id: str
    policy_version: int
    watermark: WindowWatermark
    slices: tuple[IntakeBatchSlice, ...]
    accepted_slots: tuple[TankerBidSlot, ...]
    rejected: tuple[RejectedBidRecord, ...] = field(default_factory=tuple)
    future_rejected_count: int = 0
    expired_rejected_count: int = 0
    padding_count: int = 0
    schema_rejected_count: int = 0
