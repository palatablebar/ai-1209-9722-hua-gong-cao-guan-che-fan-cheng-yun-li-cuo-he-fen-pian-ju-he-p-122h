"""Tank-wash hard-masking, sentinel isolation, and exact Decimal shifted scaling."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from tanker_backhaul.hazmat_bid_intake.contracts import TankerBidSlot
from tanker_backhaul.tanker_ledger_wal.contracts import CompatibilityPolicy
from tanker_backhaul.wash_mask_norm.contracts import (
    ChannelMoments,
    FEATURE_NAMES,
    MaskedNormalizationResult,
    NormalizedBidSlot,
    SENTINEL_VALUES,
)

DECIMAL_PREC = 50
ZERO_VEC: tuple[Decimal, Decimal, Decimal, Decimal] = (Decimal(0), Decimal(0), Decimal(0), Decimal(0))


class WashMaskNormalizer:
    """Applies compatibility hard masks, isolates sentinels, and computes shifted moments."""

    def __init__(self, extra_sentinels: Iterable[float] = ()) -> None:
        self._sentinels = set(SENTINEL_VALUES) | {float(v) for v in extra_sentinels}

    def is_slot_eligible(self, slot: TankerBidSlot, policy: CompatibilityPolicy) -> tuple[bool, str]:
        if slot.is_padding:
            return False, "PADDING_SLOT"
        coords = (slot.deadhead_km, slot.payload_ton, slot.freight_rate_cny, slot.purity_ppm, slot.relevance_label)
        if any(not math.isfinite(val) or float(val) in self._sentinels for val in coords):
            return False, "SENTINEL_OR_NON_FINITE"
        if slot.payload_ton <= 0.0 or slot.deadhead_km < 0.0 or slot.purity_ppm < 0.0:
            return False, "PHYSICAL_BOUND_VIOLATION"
        if not policy.is_wash_compatible(slot.prev_medium, slot.target_medium, slot.wash_cert_level):
            return False, "INCOMPATIBLE_WASH_MEDIUM"
        return True, "ACTIVE"

    def compute_channel_moments(
        self, slots: Sequence[TankerBidSlot], policy: CompatibilityPolicy,
    ) -> tuple[ChannelMoments, ChannelMoments, ChannelMoments, ChannelMoments]:
        active_rows = [
            (
                Decimal(str(float(s.deadhead_km))), Decimal(str(float(s.payload_ton))),
                Decimal(str(float(s.freight_rate_cny))), Decimal(str(float(s.purity_ppm))),
            )
            for s in slots if self.is_slot_eligible(s, policy)[0]
        ]
        min_floor = Decimal(str(max(1e-9, float(policy.min_scale_floor))))
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            results: list[ChannelMoments] = []
            for idx, name in enumerate(FEATURE_NAMES):
                if not active_rows:
                    anchor = Decimal(str(float(policy.feature_anchors[idx])))
                    results.append(ChannelMoments(name, 0, anchor, Decimal(0), Decimal(0), Decimal(0), min_floor))
                    continue
                anchor = min(row[idx] for row in active_rows)
                s_sum = sum((row[idx] - anchor for row in active_rows), Decimal(0))
                sq_sum = sum(((row[idx] - anchor) ** 2 for row in active_rows), Decimal(0))
                results.append(self._finalize_channel(name, len(active_rows), anchor, s_sum, sq_sum, min_floor))
        return (results[0], results[1], results[2], results[3])

    def merge_channel_moments(
        self, moment_tuples: Sequence[tuple[ChannelMoments, ChannelMoments, ChannelMoments, ChannelMoments]],
        min_scale_floor: float = 1e-4,
    ) -> tuple[ChannelMoments, ChannelMoments, ChannelMoments, ChannelMoments]:
        if not moment_tuples:
            raise ValueError("moment_tuples must not be empty")
        min_floor = Decimal(str(max(1e-9, float(min_scale_floor))))
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            merged: list[ChannelMoments] = []
            for ch_idx, name in enumerate(FEATURE_NAMES):
                non_empty = [m[ch_idx] for m in moment_tuples if m[ch_idx].active_count > 0]
                if not non_empty:
                    merged.append(ChannelMoments(name, 0, moment_tuples[0][ch_idx].anchor, Decimal(0), Decimal(0), Decimal(0), min_floor))
                    continue
                target_anchor = min(m.anchor for m in non_empty)
                total_n, total_s, total_sq = 0, Decimal(0), Decimal(0)
                for m in non_empty:
                    n = Decimal(m.active_count)
                    delta = m.anchor - target_anchor
                    total_n += m.active_count
                    total_s += m.shifted_sum + n * delta
                    total_sq += m.shifted_sq_sum + Decimal(2) * delta * m.shifted_sum + n * delta * delta
                merged.append(self._finalize_channel(name, total_n, target_anchor, total_s, total_sq, min_floor))
        return (merged[0], merged[1], merged[2], merged[3])

    def normalize_batch(
        self, batch_id: str, slots: Sequence[TankerBidSlot], policy: CompatibilityPolicy,
        moments: tuple[ChannelMoments, ChannelMoments, ChannelMoments, ChannelMoments] | None = None,
    ) -> MaskedNormalizationResult:
        active_moments = moments if moments is not None else self.compute_channel_moments(slots, policy)
        normalized: list[NormalizedBidSlot] = []
        active_count, sentinel_count, incompat_count, padding_count = 0, 0, 0, 0

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            for slot in slots:
                eligible, reason = self.is_slot_eligible(slot, policy)
                if not eligible:
                    if reason == "PADDING_SLOT":
                        padding_count += 1
                    elif reason == "SENTINEL_OR_NON_FINITE":
                        sentinel_count += 1
                    else:
                        incompat_count += 1
                    normalized.append(
                        NormalizedBidSlot(
                            slot.slot_id, slot.corridor_id, slot.tanker_id, slot.prev_medium, slot.target_medium,
                            slot.wash_cert_level, slot.hazard_class, slot.event_epoch_ms, policy.policy_version,
                            0, reason, Decimal(0), ZERO_VEC, (0.0, 0.0, 0.0, 0.0),
                        )
                    )
                    continue

                active_count += 1
                raw = (float(slot.deadhead_km), float(slot.payload_ton), float(slot.freight_rate_cny), float(slot.purity_ppm))
                scaled = tuple((Decimal(str(raw[i])) - active_moments[i].mean) / active_moments[i].scale for i in range(4))
                label_val = min(1.0, max(0.0, float(slot.relevance_label)))
                normalized.append(
                    NormalizedBidSlot(
                        slot.slot_id, slot.corridor_id, slot.tanker_id, slot.prev_medium, slot.target_medium,
                        slot.wash_cert_level, slot.hazard_class, slot.event_epoch_ms, policy.policy_version,
                        1, "ACTIVE", Decimal(str(label_val)), (scaled[0], scaled[1], scaled[2], scaled[3]), raw,
                    )
                )

        return MaskedNormalizationResult(
            batch_id, policy.policy_version, tuple(normalized), active_moments,
            active_count, len(slots) - active_count, sentinel_count, incompat_count, padding_count,
        )

    @staticmethod
    def _finalize_channel(
        name: str, count: int, anchor: Decimal, shifted_sum: Decimal, shifted_sq_sum: Decimal, min_floor: Decimal,
    ) -> ChannelMoments:
        n_dec = Decimal(count)
        shifted_mean = shifted_sum / n_dec
        mean = anchor + shifted_mean
        raw_var = (shifted_sq_sum / n_dec) - (shifted_mean * shifted_mean)
        variance = raw_var if raw_var > Decimal(0) else Decimal(0)
        std = variance.sqrt() if variance > Decimal(0) else Decimal(0)
        scale = std if std > min_floor else min_floor
        return ChannelMoments(name, count, anchor, shifted_sum, shifted_sq_sum, mean, scale)
