"""Contracts for tank-wash hard masking, sentinel filtering, and moment scaling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Tuple

FEATURE_NAMES: tuple[str, str, str, str] = (
    "deadhead_km",
    "payload_ton",
    "freight_rate_cny",
    "purity_ppm",
)

SENTINEL_VALUES: frozenset[float] = frozenset({-9999.0, -999.0, 999999.0})


@dataclass(frozen=True)
class ChannelMoments:
    """Exact Decimal shifted-anchor sufficient statistics for one feature channel."""

    channel_name: str
    active_count: int
    anchor: Decimal
    shifted_sum: Decimal
    shifted_sq_sum: Decimal
    mean: Decimal
    scale: Decimal


@dataclass(frozen=True)
class NormalizedBidSlot:
    """Normalized tanker bid slot carrying hard-mask state and Decimal feature vector."""

    slot_id: str
    corridor_id: str
    tanker_id: str
    prev_medium: str
    target_medium: str
    wash_cert_level: str
    hazard_class: str
    event_epoch_ms: int
    policy_version: int
    hard_mask: int
    mask_reason: str
    relevance_label: Decimal
    scaled_features: Tuple[Decimal, Decimal, Decimal, Decimal]
    raw_features: Tuple[float, float, float, float]

    @property
    def is_active(self) -> bool:
        return self.hard_mask == 1

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.corridor_id, self.slot_id, self.event_epoch_ms)


@dataclass(frozen=True)
class MaskedNormalizationResult:
    """Output of masking and normalizing a batch or slice under a policy version."""

    batch_id: str
    policy_version: int
    slots: tuple[NormalizedBidSlot, ...]
    moments: tuple[ChannelMoments, ChannelMoments, ChannelMoments, ChannelMoments]
    active_count: int
    masked_count: int
    sentinel_isolated_count: int
    incompatible_wash_count: int
    padding_masked_count: int
