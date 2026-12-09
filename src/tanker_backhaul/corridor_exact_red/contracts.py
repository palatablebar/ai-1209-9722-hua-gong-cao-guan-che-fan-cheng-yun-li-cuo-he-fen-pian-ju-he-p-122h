"""Contracts for canonical-key exact Decimal corridor and micro-batch reductions."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Tuple


@dataclass(frozen=True)
class SlotGradient:
    """Exact Decimal loss and gradient contribution for a single tanker bid slot."""

    slot_id: str
    corridor_id: str
    hard_mask: int
    logit: Decimal
    probability: Decimal
    loss: Decimal
    feature_grads: Tuple[Decimal, Decimal, Decimal, Decimal]
    bias_grad: Decimal
    max_abs_feature: Decimal


@dataclass(frozen=True)
class CorridorShardSummary:
    """Exact reduction totals and telemetry aggregated for one route corridor."""

    corridor_id: str
    active_count: int
    masked_count: int
    loss_sum: Decimal
    grad_sum: Tuple[Decimal, Decimal, Decimal, Decimal]
    bias_grad_sum: Decimal
    max_abs_feature: Decimal
    max_abs_grad: Decimal
    cryogenic_active_count: int


@dataclass(frozen=True)
class CorridorReductionResult:
    """Deterministic unnormalized exact Decimal reduction for a batch or merged shards."""

    batch_id: str
    policy_version: int
    active_count: int
    masked_count: int
    masked_non_zero_contributions: int
    loss_sum: Decimal
    grad_sum: Tuple[Decimal, Decimal, Decimal, Decimal]
    bias_grad_sum: Decimal
    corridor_shards: tuple[CorridorShardSummary, ...]
    canonical_digest: str
    slot_gradients: tuple[SlotGradient, ...] = ()

    @property
    def mean_loss(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(self.loss_sum / Decimal(self.active_count))
