"""Safety lock, corridor outlier vs long-tail arbitration, and ledger commit gate."""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Any

from tanker_backhaul.compat_safety_gate.contracts import (
    CommitGateDecision,
    CorridorAnomalyReport,
    GateVerdict,
)
from tanker_backhaul.corridor_exact_red.contracts import CorridorReductionResult
from tanker_backhaul.match_grad_accum.contracts import StepUpdateResult
from tanker_backhaul.tanker_ledger_wal.contracts import (
    CompatibilityPolicy,
    StalePolicyError,
)
from tanker_backhaul.tanker_ledger_wal.service import TankerLedgerStore


class CompatSafetyGate:
    """Enforces wash-mask zero-leak, policy freshness, spike quarantine, and atomic WAL commit."""

    def __init__(self, ledger: TankerLedgerStore) -> None:
        self._ledger = ledger

    def evaluate_gate(
        self,
        reduction: CorridorReductionResult,
        step_result: StepUpdateResult,
        active_policy: CompatibilityPolicy,
    ) -> GateVerdict:
        if reduction.policy_version != active_policy.policy_version or active_policy.status != "ACTIVE":
            raise StalePolicyError(
                f"Batch '{reduction.batch_id}' policy v{reduction.policy_version} does not match active v{active_policy.policy_version}"
            )

        if reduction.masked_non_zero_contributions > 0 or step_result.masked_leak_count > 0:
            return GateVerdict(
                passed=False,
                status="QUARANTINED_COMPAT_LEAK",
                reason="Masked incompatible tank-wash or padding slot produced non-zero feature/gradient contribution",
                policy_version=active_policy.policy_version,
                quarantined_corridors=tuple(cs.corridor_id for cs in reduction.corridor_shards),
                long_tail_preserved_corridors=(),
                corridor_reports=(),
            )

        for w in step_result.new_weights + (step_result.new_bias, step_result.mean_loss):
            if not math.isfinite(w):
                return GateVerdict(
                    passed=False,
                    status="QUARANTINED_NON_FINITE",
                    reason="Non-finite numerical value detected in candidate ranking weights",
                    policy_version=active_policy.policy_version,
                    quarantined_corridors=tuple(cs.corridor_id for cs in reduction.corridor_shards),
                    long_tail_preserved_corridors=(),
                    corridor_reports=(),
                )

        spike_limit = float(active_policy.max_spike_ratio)
        hard_spike_limit = spike_limit * 2.5
        quarantined: list[str] = []
        long_tail_preserved: list[str] = []
        reports: list[CorridorAnomalyReport] = []

        for cs in reduction.corridor_shards:
            max_feat = float(cs.max_abs_feature)
            max_grad = float(cs.max_abs_grad)
            if cs.active_count == 0:
                disposition = "MASKED_EMPTY"
                reason = "No active compatible tanker bids in corridor"
            elif max_feat > hard_spike_limit or (max_feat > spike_limit and cs.cryogenic_active_count == 0):
                disposition = "QUARANTINED"
                reason = f"Corridor feature spike {max_feat:.2f} exceeds safety threshold {spike_limit:.2f}"
                quarantined.append(cs.corridor_id)
            elif cs.cryogenic_active_count > 0 and max_feat > spike_limit * 0.4:
                disposition = "PRESERVED_LONG_TAIL"
                reason = "Cryogenic hazmat long-tail corridor preserved within physical bounds"
                long_tail_preserved.append(cs.corridor_id)
            else:
                disposition = "PASS"
                reason = "Within compatibility and numerical bounds"

            reports.append(
                CorridorAnomalyReport(
                    corridor_id=cs.corridor_id,
                    active_count=cs.active_count,
                    masked_count=cs.masked_count,
                    max_abs_feature=max_feat,
                    max_abs_grad=max_grad,
                    cryogenic_active_count=cs.cryogenic_active_count,
                    disposition=disposition,
                    reason=reason,
                )
            )

        if quarantined:
            return GateVerdict(
                passed=False,
                status="QUARANTINED_SPIKE",
                reason=f"Corridor anomaly detected in {', '.join(quarantined)}",
                policy_version=active_policy.policy_version,
                quarantined_corridors=tuple(quarantined),
                long_tail_preserved_corridors=tuple(long_tail_preserved),
                corridor_reports=tuple(reports),
            )

        return GateVerdict(
            passed=True,
            status="PASS",
            reason="All corridor shards cleared compatibility and numerical safety gate",
            policy_version=active_policy.policy_version,
            quarantined_corridors=(),
            long_tail_preserved_corridors=tuple(long_tail_preserved),
            corridor_reports=tuple(reports),
        )

    def commit_with_gate(
        self,
        batch_id: str,
        expected_revision: int,
        payload_digest: str,
        reduction: CorridorReductionResult,
        step_result: StepUpdateResult,
    ) -> CommitGateDecision:
        active_policy = self._ledger.get_active_policy()
        verdict = self.evaluate_gate(reduction, step_result, active_policy)
        latest_ckpt = self._ledger.get_latest_active_checkpoint(max_policy_version=active_policy.policy_version)

        corridor_summary: dict[str, Any] = {
            "verdict": verdict.status,
            "quarantined_corridors": list(verdict.quarantined_corridors),
            "long_tail_preserved": list(verdict.long_tail_preserved_corridors),
            "canonical_digest": reduction.canonical_digest,
        }

        if not verdict.passed:
            outcome = self._ledger.commit_batch_checkpoint(
                batch_id=batch_id,
                policy_version=active_policy.policy_version,
                expected_revision=expected_revision,
                payload_digest=payload_digest,
                weights=latest_ckpt.weights,
                bias=latest_ckpt.bias,
                step_count=latest_ckpt.step_count,
                cumulative_loss=latest_ckpt.cumulative_loss,
                active_slots_total=latest_ckpt.active_slots_total,
                slot_count=reduction.active_count + reduction.masked_count,
                valid_count=reduction.active_count,
                masked_count=reduction.masked_count,
                corridor_summary=corridor_summary,
                commit_status="QUARANTINED",
            )
            return CommitGateDecision(
                batch_id=batch_id,
                status=outcome.outcome,
                committed=False,
                deduplicated=outcome.deduplicated,
                policy_version=active_policy.policy_version,
                revision=outcome.revision,
                verdict=verdict,
                checkpoint=latest_ckpt,
                active_slots=reduction.active_count,
                masked_slots=reduction.masked_count,
            )

        prev_loss_dec = Decimal(latest_ckpt.cumulative_loss)
        new_loss_dec = prev_loss_dec + reduction.loss_sum
        new_active_total = latest_ckpt.active_slots_total + reduction.active_count

        outcome = self._ledger.commit_batch_checkpoint(
            batch_id=batch_id,
            policy_version=active_policy.policy_version,
            expected_revision=expected_revision,
            payload_digest=payload_digest,
            weights=step_result.new_weights,
            bias=step_result.new_bias,
            step_count=step_result.step_index + (1 if step_result.applied else 0),
            cumulative_loss=str(new_loss_dec),
            active_slots_total=new_active_total,
            slot_count=reduction.active_count + reduction.masked_count,
            valid_count=reduction.active_count,
            masked_count=reduction.masked_count,
            corridor_summary=corridor_summary,
            commit_status="COMMITTED",
        )
        return CommitGateDecision(
            batch_id=batch_id,
            status=outcome.outcome,
            committed=True,
            deduplicated=outcome.deduplicated,
            policy_version=active_policy.policy_version,
            revision=outcome.revision,
            verdict=verdict,
            checkpoint=outcome.checkpoint,
            active_slots=reduction.active_count,
            masked_slots=reduction.masked_count,
        )
