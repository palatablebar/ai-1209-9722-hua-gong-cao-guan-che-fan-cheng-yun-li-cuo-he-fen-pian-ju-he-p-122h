"""Exact Decimal canonical-key reduction engine for chemical tanker route corridors."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Any, Sequence

from tanker_backhaul.corridor_exact_red.contracts import (
    CorridorReductionResult,
    CorridorShardSummary,
    SlotGradient,
)
from tanker_backhaul.tanker_ledger_wal.contracts import CompatibilityPolicy
from tanker_backhaul.wash_mask_norm.contracts import MaskedNormalizationResult, NormalizedBidSlot

DECIMAL_PREC = 50
EXP_CLAMP = Decimal("60")
ZERO = Decimal(0)
ONE = Decimal(1)


def _new_bucket() -> dict[str, Any]:
    return {"active": 0, "masked": 0, "loss": ZERO, "g": [ZERO, ZERO, ZERO, ZERO], "bg": ZERO, "mf": ZERO, "mg": ZERO, "cryo": 0}


class CorridorExactReducer:
    """Performs canonical-key sorted exact Decimal loss and gradient reduction."""

    def reduce_batch(
        self, norm_result: MaskedNormalizationResult, weights: Sequence[float],
        bias: float, policy: CompatibilityPolicy, include_slot_details: bool = False,
    ) -> CorridorReductionResult:
        if norm_result.policy_version != policy.policy_version:
            raise ValueError(f"Policy version mismatch: slots v{norm_result.policy_version} vs policy v{policy.policy_version}")
        ordered = sorted(norm_result.slots, key=lambda s: s.canonical_key)
        return self._reduce_ordered_slots(norm_result.batch_id, ordered, weights, bias, policy.policy_version, include_slot_details)

    def merge_reductions(self, batch_id: str, shards: Sequence[CorridorReductionResult]) -> CorridorReductionResult:
        if not shards:
            raise ValueError("shards must not be empty")
        policy_ver = shards[0].policy_version
        if any(s.policy_version != policy_ver for s in shards):
            raise ValueError("Cannot merge corridor reductions across differing policy versions")

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            total_active, total_masked, total_leak = 0, 0, 0
            loss_sum, b_sum = ZERO, ZERO
            g_tot = [ZERO, ZERO, ZERO, ZERO]
            by_corridor: dict[str, dict[str, Any]] = {}

            for shard in shards:
                total_active += shard.active_count
                total_masked += shard.masked_count
                total_leak += shard.masked_non_zero_contributions
                loss_sum += shard.loss_sum
                b_sum += shard.bias_grad_sum
                for i in range(4):
                    g_tot[i] += shard.grad_sum[i]
                for cs in shard.corridor_shards:
                    acc = by_corridor.setdefault(cs.corridor_id, _new_bucket())
                    acc["active"] += cs.active_count
                    acc["masked"] += cs.masked_count
                    acc["loss"] += cs.loss_sum
                    acc["bg"] += cs.bias_grad_sum
                    for i in range(4):
                        acc["g"][i] += cs.grad_sum[i]
                    acc["mf"] = max(acc["mf"], cs.max_abs_feature)
                    acc["mg"] = max(acc["mg"], cs.max_abs_grad)
                    acc["cryo"] += cs.cryogenic_active_count

            summaries = self._build_summaries(by_corridor)
            digest = hashlib.sha256("|".join(sorted(s.canonical_digest for s in shards)).encode("utf-8")).hexdigest()[:16]
            return CorridorReductionResult(
                batch_id, policy_ver, total_active, total_masked, total_leak,
                loss_sum, (g_tot[0], g_tot[1], g_tot[2], g_tot[3]), b_sum, summaries, digest, (),
            )

    def _reduce_ordered_slots(
        self, batch_id: str, ordered_slots: Sequence[NormalizedBidSlot], weights: Sequence[float],
        bias: float, policy_version: int, include_slot_details: bool,
    ) -> CorridorReductionResult:
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            w_dec = tuple(Decimal(str(float(w))) for w in weights[:4])
            b_dec = Decimal(str(float(bias)))
            active_count, masked_count, leak_count = 0, 0, 0
            loss_sum, b_sum = ZERO, ZERO
            g_tot = [ZERO, ZERO, ZERO, ZERO]
            corridor_acc: dict[str, dict[str, Any]] = {}
            details: list[SlotGradient] = []
            hasher = hashlib.sha256()

            for slot in ordered_slots:
                hasher.update(f"{slot.corridor_id}:{slot.slot_id}:{slot.event_epoch_ms}:{slot.hard_mask};".encode("utf-8"))
                bucket = corridor_acc.setdefault(slot.corridor_id, _new_bucket())
                if slot.hard_mask == 0:
                    masked_count += 1
                    bucket["masked"] += 1
                    if any(v != ZERO for v in slot.scaled_features):
                        leak_count += 1
                    if include_slot_details:
                        details.append(SlotGradient(slot.slot_id, slot.corridor_id, 0, ZERO, ZERO, ZERO, (ZERO, ZERO, ZERO, ZERO), ZERO, ZERO))
                    continue

                active_count += 1
                bucket["active"] += 1
                if slot.hazard_class == "CRYOGENIC":
                    bucket["cryo"] += 1

                feats = slot.scaled_features
                logit = sum((w_dec[i] * feats[i] for i in range(4)), b_dec)
                prob, softplus = self._bounded_logistic(logit)
                loss = softplus - (slot.relevance_label * logit)
                err = prob - slot.relevance_label
                fgrads = (err * feats[0], err * feats[1], err * feats[2], err * feats[3])

                loss_sum += loss
                b_sum += err
                bucket["loss"] += loss
                bucket["bg"] += err
                for i in range(4):
                    g_tot[i] += fgrads[i]
                    bucket["g"][i] += fgrads[i]

                max_feat = max(abs(feats[i]) for i in range(4))
                max_grad = max(abs(fgrads[i]) for i in range(4))
                bucket["mf"] = max(bucket["mf"], max_feat)
                bucket["mg"] = max(bucket["mg"], max_grad)

                if include_slot_details:
                    details.append(SlotGradient(slot.slot_id, slot.corridor_id, 1, logit, prob, loss, fgrads, err, max_feat))

            return CorridorReductionResult(
                batch_id, policy_version, active_count, masked_count, leak_count,
                loss_sum, (g_tot[0], g_tot[1], g_tot[2], g_tot[3]), b_sum,
                self._build_summaries(corridor_acc), hasher.hexdigest()[:16], tuple(details),
            )

    @staticmethod
    def _build_summaries(acc_map: dict[str, dict[str, Any]]) -> tuple[CorridorShardSummary, ...]:
        return tuple(
            CorridorShardSummary(
                corridor_id=cid,
                active_count=acc["active"],
                masked_count=acc["masked"],
                loss_sum=acc["loss"],
                grad_sum=(acc["g"][0], acc["g"][1], acc["g"][2], acc["g"][3]),
                bias_grad_sum=acc["bg"],
                max_abs_feature=acc["mf"],
                max_abs_grad=acc["mg"],
                cryogenic_active_count=acc["cryo"],
            )
            for cid, acc in sorted(acc_map.items())
        )

    @staticmethod
    def _bounded_logistic(logit: Decimal) -> tuple[Decimal, Decimal]:
        if logit >= ZERO:
            if logit > EXP_CLAMP:
                return ONE, logit
            exp_neg = (-logit).exp()
            return ONE / (ONE + exp_neg), logit + (ONE + exp_neg).ln()
        if logit < -EXP_CLAMP:
            return ZERO, ZERO
        exp_pos = logit.exp()
        return exp_pos / (ONE + exp_pos), (ONE + exp_pos).ln()
