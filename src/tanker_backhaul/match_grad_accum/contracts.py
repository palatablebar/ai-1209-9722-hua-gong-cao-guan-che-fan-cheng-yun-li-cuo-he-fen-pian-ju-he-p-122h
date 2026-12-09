"""Contracts for versioned matching ranking gradient accumulation and step updates."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Tuple


class VersionMismatchError(RuntimeError):
    """Raised when a reduction carries a policy version incompatible with the accumulator."""


@dataclass(frozen=True)
class AccumulatedBufferState:
    """Snapshot of the micro-batch gradient accumulation buffer."""

    policy_version: int
    step_count: int
    micro_batches_seen: int
    skipped_empty_batches: int
    active_slots: int
    masked_slots: int
    masked_leak_count: int
    loss_sum: Decimal
    grad_sum: Tuple[Decimal, Decimal, Decimal, Decimal]
    bias_grad_sum: Decimal


@dataclass(frozen=True)
class StepUpdateResult:
    """Outcome of finalizing one optimizer step over accumulated micro-batches."""

    policy_version: int
    applied: bool
    step_index: int
    learning_rate: float
    clipped: bool
    grad_norm: float
    mean_loss: float
    active_slots: int
    masked_slots: int
    skipped_empty_batches: int
    masked_leak_count: int
    prev_weights: Tuple[float, float, float, float]
    prev_bias: float
    new_weights: Tuple[float, float, float, float]
    new_bias: float
    weights_delta_norm: float
