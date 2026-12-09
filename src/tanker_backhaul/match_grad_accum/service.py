"""Deterministic micro-batch gradient accumulation and versioned optimizer stepping."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Sequence

from tanker_backhaul.corridor_exact_red.contracts import CorridorReductionResult
from tanker_backhaul.match_grad_accum.contracts import (
    AccumulatedBufferState,
    StepUpdateResult,
    VersionMismatchError,
)
from tanker_backhaul.tanker_ledger_wal.contracts import CompatibilityPolicy

DECIMAL_PREC = 50
ZERO = Decimal(0)
ONE = Decimal(1)


class MatchGradAccumulator:
    """Accumulates unnormalized Decimal gradients across micro-batches and steps once per batch."""

    def __init__(
        self,
        policy: CompatibilityPolicy,
        weights: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        bias: float = 0.0,
        step_count: int = 0,
    ) -> None:
        self._policy = policy
        self._weights: tuple[float, float, float, float] = (
            float(weights[0]),
            float(weights[1]),
            float(weights[2]),
            float(weights[3]),
        )
        self._bias: float = float(bias)
        self._step_count: int = int(step_count)
        self._reset_buffer()

    def _reset_buffer(self) -> None:
        self._micro_batches_seen = 0
        self._skipped_empty = 0
        self._active_slots = 0
        self._masked_slots = 0
        self._leak_count = 0
        self._loss_sum = ZERO
        self._grad_sum: tuple[Decimal, Decimal, Decimal, Decimal] = (ZERO, ZERO, ZERO, ZERO)
        self._bias_grad_sum = ZERO

    @property
    def policy_version(self) -> int:
        return self._policy.policy_version

    @property
    def weights(self) -> tuple[float, float, float, float]:
        return self._weights

    @property
    def bias(self) -> float:
        return self._bias

    @property
    def step_count(self) -> int:
        return self._step_count

    def snapshot_buffer(self) -> AccumulatedBufferState:
        return AccumulatedBufferState(
            policy_version=self._policy.policy_version,
            step_count=self._step_count,
            micro_batches_seen=self._micro_batches_seen,
            skipped_empty_batches=self._skipped_empty,
            active_slots=self._active_slots,
            masked_slots=self._masked_slots,
            masked_leak_count=self._leak_count,
            loss_sum=self._loss_sum,
            grad_sum=self._grad_sum,
            bias_grad_sum=self._bias_grad_sum,
        )

    def reset_for_policy(
        self,
        policy: CompatibilityPolicy,
        weights: Sequence[float],
        bias: float,
        step_count: int,
    ) -> None:
        self._policy = policy
        self._weights = (float(weights[0]), float(weights[1]), float(weights[2]), float(weights[3]))
        self._bias = float(bias)
        self._step_count = int(step_count)
        self._reset_buffer()

    def accumulate(self, reduction: CorridorReductionResult) -> AccumulatedBufferState:
        if reduction.policy_version != self._policy.policy_version:
            raise VersionMismatchError(
                f"Accumulating reduction for policy v{reduction.policy_version} while accumulator is bound to v{self._policy.policy_version}"
            )
        self._micro_batches_seen += 1
        self._masked_slots += reduction.masked_count
        self._leak_count += reduction.masked_non_zero_contributions

        if reduction.active_count <= 0:
            self._skipped_empty += 1
            return self.snapshot_buffer()

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            self._active_slots += reduction.active_count
            self._loss_sum += reduction.loss_sum
            self._grad_sum = (
                self._grad_sum[0] + reduction.grad_sum[0],
                self._grad_sum[1] + reduction.grad_sum[1],
                self._grad_sum[2] + reduction.grad_sum[2],
                self._grad_sum[3] + reduction.grad_sum[3],
            )
            self._bias_grad_sum += reduction.bias_grad_sum
        return self.snapshot_buffer()

    def finalize_step(self, apply_weights: bool = True) -> StepUpdateResult:
        prev_w = self._weights
        prev_b = self._bias
        active = self._active_slots
        masked = self._masked_slots
        skipped = self._skipped_empty
        leaks = self._leak_count

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            lr_dec = Decimal(str(self._policy.lr_base)) / (
                ONE + Decimal(str(self._policy.lr_decay)) * Decimal(self._step_count)
            )
            if active <= 0:
                self._reset_buffer()
                return StepUpdateResult(
                    policy_version=self._policy.policy_version,
                    applied=False,
                    step_index=self._step_count,
                    learning_rate=float(lr_dec),
                    clipped=False,
                    grad_norm=0.0,
                    mean_loss=0.0,
                    active_slots=0,
                    masked_slots=masked,
                    skipped_empty_batches=skipped,
                    masked_leak_count=leaks,
                    prev_weights=prev_w,
                    prev_bias=prev_b,
                    new_weights=prev_w,
                    new_bias=prev_b,
                    weights_delta_norm=0.0,
                )

            n_dec = Decimal(active)
            mean_loss_dec = self._loss_sum / n_dec
            g_mean = tuple(g / n_dec for g in self._grad_sum)
            b_mean = self._bias_grad_sum / n_dec

            norm_sq = sum((g * g for g in g_mean), ZERO) + (b_mean * b_mean)
            grad_norm_dec = norm_sq.sqrt() if norm_sq > ZERO else ZERO
            clip_limit = Decimal(str(max(1e-9, float(self._policy.l2_clip_norm))))
            clipped = grad_norm_dec > clip_limit
            if clipped:
                scale = clip_limit / grad_norm_dec
                g_mean = tuple(g * scale for g in g_mean)
                b_mean = b_mean * scale

            new_w_dec = tuple(
                Decimal(str(prev_w[i])) - lr_dec * g_mean[i]
                for i in range(4)
            )
            new_b_dec = Decimal(str(prev_b)) - lr_dec * b_mean

            delta_sq = sum(
                ((new_w_dec[i] - Decimal(str(prev_w[i]))) ** 2 for i in range(4)),
                ZERO,
            ) + (new_b_dec - Decimal(str(prev_b))) ** 2
            delta_norm = float(delta_sq.sqrt()) if delta_sq > ZERO else 0.0

            new_w = (float(new_w_dec[0]), float(new_w_dec[1]), float(new_w_dec[2]), float(new_w_dec[3]))
            new_b = float(new_b_dec)

        step_idx = self._step_count
        if apply_weights:
            self._weights = new_w
            self._bias = new_b
            self._step_count += 1
        self._reset_buffer()

        return StepUpdateResult(
            policy_version=self._policy.policy_version,
            applied=apply_weights,
            step_index=step_idx,
            learning_rate=float(lr_dec),
            clipped=clipped,
            grad_norm=float(grad_norm_dec),
            mean_loss=float(mean_loss_dec),
            active_slots=active,
            masked_slots=masked,
            skipped_empty_batches=skipped,
            masked_leak_count=leaks,
            prev_weights=prev_w,
            prev_bias=prev_b,
            new_weights=new_w,
            new_bias=new_b,
            weights_delta_norm=delta_norm,
        )
