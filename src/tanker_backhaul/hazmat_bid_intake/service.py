"""Ingestion, watermark filtering, and deterministic micro-batch slicing for tanker bids."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterable, Mapping

from tanker_backhaul.hazmat_bid_intake.contracts import (
    IntakeBatchSlice,
    IntakeReport,
    RejectedBidRecord,
    TankerBidSlot,
    VALID_HAZARD_CLASSES,
    VALID_SLOT_KINDS,
    VALID_WASH_LEVELS,
    WindowWatermark,
)


class HazmatBidIntakeService:
    """Validates raw chemical tanker bid records, enforces watermarks, and slices batches."""

    def __init__(self, default_late_grace_ms: int = 300_000) -> None:
        self._default_late_grace_ms = max(0, int(default_late_grace_ms))

    def parse_slot(self, raw: Mapping[str, Any] | TankerBidSlot, default_policy_version: int = 1) -> TankerBidSlot:
        if isinstance(raw, TankerBidSlot):
            return raw
        slot_id = str(raw["slot_id"]).strip()
        corridor_id = str(raw["corridor_id"]).strip()
        wash_cert_level = str(raw.get("wash_cert_level", "STEAM_FLUSH")).strip().upper()
        slot_kind = str(raw.get("slot_kind", "CANDIDATE")).strip().upper()
        hazard_class = str(raw.get("hazard_class", "FLAMMABLE")).strip().upper()
        if not slot_id or not corridor_id:
            raise ValueError("slot_id and corridor_id must be non-empty")
        if slot_kind not in VALID_SLOT_KINDS:
            raise ValueError(f"Unsupported slot_kind: {slot_kind}")
        if wash_cert_level not in VALID_WASH_LEVELS:
            raise ValueError(f"Unsupported wash_cert_level: {wash_cert_level}")
        if hazard_class not in VALID_HAZARD_CLASSES:
            hazard_class = "FLAMMABLE"
        return TankerBidSlot(
            slot_id=slot_id, corridor_id=corridor_id,
            tanker_id=str(raw.get("tanker_id", "TANKER-UNKNOWN")).strip(),
            prev_medium=str(raw.get("prev_medium", "methanol")).strip().lower(),
            target_medium=str(raw.get("target_medium", "methanol")).strip().lower(),
            wash_cert_level=wash_cert_level, slot_kind=slot_kind,
            event_epoch_ms=int(raw["event_epoch_ms"]), deadhead_km=float(raw["deadhead_km"]),
            payload_ton=float(raw["payload_ton"]), freight_rate_cny=float(raw["freight_rate_cny"]),
            purity_ppm=float(raw["purity_ppm"]), relevance_label=float(raw.get("relevance_label", 0.0)),
            hazard_class=hazard_class, policy_version=int(raw.get("policy_version", default_policy_version)),
        )

    def ingest_batch(
        self, batch_id: str, raw_slots: Iterable[Mapping[str, Any] | TankerBidSlot], watermark: WindowWatermark,
        micro_batch_size: int = 8, policy_version: int = 1, canonical_sort: bool = False,
    ) -> IntakeReport:
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if watermark.window_end_ms < watermark.window_start_ms:
            raise ValueError("window_end_ms must be >= window_start_ms")

        accepted: list[TankerBidSlot] = []
        rejected: list[RejectedBidRecord] = []
        future_count, expired_count, schema_count, padding_count = 0, 0, 0, 0

        for idx, item in enumerate(raw_slots):
            try:
                slot = self.parse_slot(item, default_policy_version=policy_version)
            except (KeyError, TypeError, ValueError) as exc:
                slot_ref = str(item.get("slot_id", f"idx-{idx}")) if isinstance(item, Mapping) else f"idx-{idx}"
                corridor_ref = str(item.get("corridor_id", "unknown")) if isinstance(item, Mapping) else "unknown"
                rejected.append(RejectedBidRecord(slot_ref, corridor_ref, 0, f"SCHEMA_INVALID:{exc}"))
                schema_count += 1
                continue

            verdict = watermark.classify_epoch(slot.event_epoch_ms)
            if verdict == "FUTURE_LEAKAGE":
                future_count += 1
                rejected.append(RejectedBidRecord(slot.slot_id, slot.corridor_id, slot.event_epoch_ms, "FUTURE_WINDOW_LEAKAGE"))
                continue
            if verdict == "EXPIRED_LATE":
                expired_count += 1
                rejected.append(RejectedBidRecord(slot.slot_id, slot.corridor_id, slot.event_epoch_ms, "EXPIRED_LATE_BID"))
                continue

            if slot.is_padding:
                padding_count += 1
            accepted.append(slot)

        if canonical_sort:
            accepted.sort(key=lambda s: s.canonical_key)
        slices = self._build_slices(batch_id, accepted, micro_batch_size, policy_version)
        return IntakeReport(
            batch_id, policy_version, watermark, slices, tuple(accepted), tuple(rejected),
            future_count, expired_count, padding_count, schema_count,
        )

    def slice_by_corridor(
        self, batch_id: str, slots: Iterable[TankerBidSlot], policy_version: int = 1,
    ) -> tuple[IntakeBatchSlice, ...]:
        grouped: OrderedDict[str, list[TankerBidSlot]] = OrderedDict()
        for slot in slots:
            grouped.setdefault(slot.corridor_id, []).append(slot)
        total = len(grouped)
        result: list[IntakeBatchSlice] = []
        for idx, (corridor_id, items) in enumerate(grouped.items()):
            pad_n = sum(1 for item in items if item.is_padding)
            result.append(IntakeBatchSlice(batch_id, idx, total, policy_version, tuple(items), len(items) - pad_n, pad_n, (corridor_id,)))
        return tuple(result)

    @staticmethod
    def _build_slices(
        batch_id: str, slots: list[TankerBidSlot], micro_batch_size: int, policy_version: int,
    ) -> tuple[IntakeBatchSlice, ...]:
        if not slots:
            return ()
        chunks = [slots[i : i + micro_batch_size] for i in range(0, len(slots), micro_batch_size)]
        total = len(chunks)
        result: list[IntakeBatchSlice] = []
        for idx, chunk in enumerate(chunks):
            pad_n = sum(1 for item in chunk if item.is_padding)
            corridors = tuple(sorted({item.corridor_id for item in chunk}))
            result.append(IntakeBatchSlice(batch_id, idx, total, policy_version, tuple(chunk), len(chunk) - pad_n, pad_n, corridors))
        return tuple(result)
