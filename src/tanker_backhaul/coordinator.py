"""Top-level pipeline coordinator wiring all 7 tanker backhaul domain subpackages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
from typing import Any

from tanker_backhaul.compat_safety_gate.service import CompatSafetyGate
from tanker_backhaul.corridor_exact_red.contracts import CorridorReductionResult
from tanker_backhaul.corridor_exact_red.service import CorridorExactReducer
from tanker_backhaul.corridor_parity_bench.service import CorridorParityBenchService
from tanker_backhaul.hazmat_bid_intake.contracts import WindowWatermark
from tanker_backhaul.hazmat_bid_intake.service import HazmatBidIntakeService
from tanker_backhaul.match_grad_accum.service import MatchGradAccumulator
from tanker_backhaul.segment_settlement.service import SegmentSettlementService
from tanker_backhaul.tanker_ledger_wal.contracts import CompatibilityPolicy
from tanker_backhaul.tanker_ledger_wal.service import TankerLedgerStore
from tanker_backhaul.wash_mask_norm.service import WashMaskNormalizer


class TankerBackhaulCoordinator:
    """Coordinates intake, wash masking, exact reduction, accumulation, gate, and WAL ledger."""

    def __init__(self, db_path: str | Path = ":memory:", default_micro_batch_size: int = 8) -> None:
        self._lock = threading.RLock()
        self._default_micro_batch_size = max(1, int(default_micro_batch_size))
        self._ledger = TankerLedgerStore(db_path)
        self._intake = HazmatBidIntakeService()
        self._normalizer = WashMaskNormalizer()
        self._reducer = CorridorExactReducer()
        self._gate = CompatSafetyGate(self._ledger)
        self._bench = CorridorParityBenchService()
        self._settlement = SegmentSettlementService(
            self._ledger, intake=self._intake, normalizer=self._normalizer, reducer=self._reducer, gate=self._gate
        )

        active_policy = self._ledger.get_active_policy()
        ckpt = self._ledger.get_latest_active_checkpoint(max_policy_version=active_policy.policy_version)
        self._accum = MatchGradAccumulator(active_policy, ckpt.weights, ckpt.bias, ckpt.step_count)

    def close(self) -> None:
        with self._lock:
            self._ledger.close()

    @property
    def ledger(self) -> TankerLedgerStore:
        return self._ledger

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            policy = self._ledger.get_active_policy()
            ckpt = self._ledger.get_latest_active_checkpoint(max_policy_version=policy.policy_version)
            return {
                "policy": policy.to_dict(),
                "revision": self._ledger.get_current_revision(),
                "checkpoint": {
                    "checkpoint_id": ckpt.checkpoint_id,
                    "policy_version": ckpt.policy_version,
                    "revision": ckpt.revision,
                    "weights": list(ckpt.weights),
                    "bias": ckpt.bias,
                    "step_count": ckpt.step_count,
                    "cumulative_loss": ckpt.cumulative_loss,
                    "active_slots_total": ckpt.active_slots_total,
                    "status": ckpt.status,
                },
                "frozen_batches_count": self._ledger.count_frozen_batches(),
            }

    def get_audit(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            commits = [
                {
                    "batch_id": c.batch_id, "policy_version": c.policy_version, "revision": c.revision,
                    "checkpoint_id": c.checkpoint_id, "status": c.status, "slot_count": c.slot_count,
                    "valid_count": c.valid_count, "masked_count": c.masked_count,
                    "corridor_summary": c.corridor_summary, "committed_at_ms": c.committed_at_ms,
                }
                for c in self._ledger.list_batch_commits()
            ]
            entries = [
                {
                    "seq": e.seq, "event_type": e.event_type, "policy_version": e.policy_version,
                    "batch_id": e.batch_id, "revision": e.revision, "detail": e.detail, "created_at_ms": e.created_at_ms,
                }
                for e in self._ledger.list_audit_entries(limit=limit)
            ]
            return {"batch_commits": commits, "audit_entries": entries}

    def publish_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            raw_pairs = payload.get("compat_pairs")
            compat_pairs = (
                {str(k): tuple(str(x) for x in v) for k, v in raw_pairs.items()}
                if isinstance(raw_pairs, dict)
                else None
            )
            policy = self._ledger.publish_policy(
                rule_name=str(payload.get("rule_name", "hazmat-compat-update")),
                compat_pairs=compat_pairs,
                min_scale_floor=float(payload.get("min_scale_floor", 1e-4)),
                max_spike_ratio=float(payload.get("max_spike_ratio", 12.0)),
                l2_clip_norm=float(payload.get("l2_clip_norm", 5.0)),
                lr_base=float(payload.get("lr_base", 0.08)),
                lr_decay=float(payload.get("lr_decay", 0.02)),
            )
            ckpt = self._ledger.get_latest_active_checkpoint(max_policy_version=policy.policy_version)
            self._accum.reset_for_policy(policy, ckpt.weights, ckpt.bias, ckpt.step_count)
            return policy.to_dict()

    def rollback_policy(self, target_version: int, reason: str = "manual_rollback") -> dict[str, Any]:
        with self._lock:
            receipt = self._ledger.rollback_policy(int(target_version), reason=reason)
            policy = self._ledger.get_active_policy()
            ckpt = receipt.restored_checkpoint
            self._accum.reset_for_policy(policy, ckpt.weights, ckpt.bias, ckpt.step_count)
            return {
                "target_version": receipt.target_version,
                "rolled_back_versions": list(receipt.rolled_back_versions),
                "frozen_batches": list(receipt.frozen_batches),
                "frozen_checkpoints": list(receipt.frozen_checkpoints),
                "voided_sessions": list(receipt.voided_sessions),
                "withdrawn_scores": receipt.withdrawn_scores,
                "restored_checkpoint": {
                    "checkpoint_id": ckpt.checkpoint_id, "policy_version": ckpt.policy_version,
                    "revision": ckpt.revision, "weights": list(ckpt.weights), "bias": ckpt.bias, "step_count": ckpt.step_count,
                },
            }

    def submit_segment(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self._settlement.submit_segment(payload).to_dict()

    def settle_session(self, session_id: str, now_ms: int | None = None) -> dict[str, Any]:
        with self._lock:
            decision = self._settlement.settle(session_id, now_ms=now_ms)
            if decision.committed:
                policy = self._ledger.get_active_policy()
                ckpt = self._ledger.get_latest_active_checkpoint(max_policy_version=policy.policy_version)
                self._accum.reset_for_policy(policy, ckpt.weights, ckpt.bias, ckpt.step_count)
            return decision.to_dict()

    def get_settlement(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            return self._settlement.get_settlement(session_id)

    def list_settlements(self, limit: int = 100) -> dict[str, Any]:
        with self._lock:
            return self._settlement.list_settlements(limit=limit)

    def retract_batch(self, batch_id: str, reason: str = "late_retraction") -> dict[str, Any]:
        with self._lock:
            receipt = self._ledger.retract_late_batch(batch_id, reason=reason)
            ckpt = receipt.restored_checkpoint
            self._accum.reset_for_policy(self._ledger.get_active_policy(), ckpt.weights, ckpt.bias, ckpt.step_count)
            return {
                "retracted_batch": batch_id, "frozen_batches": list(receipt.frozen_batches),
                "restored_checkpoint": ckpt.checkpoint_id, "weights": list(ckpt.weights), "bias": ckpt.bias,
            }

    def process_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            batch_id = str(payload.get("batch_id", "")).strip()
            if not batch_id:
                raise ValueError("batch_id must be a non-empty string")
            raw_slots = payload.get("slots", [])
            if not isinstance(raw_slots, list):
                raise ValueError("slots must be a JSON array")

            active_policy: CompatibilityPolicy = self._ledger.get_active_policy()
            latest_ckpt = self._ledger.get_latest_active_checkpoint(max_policy_version=active_policy.policy_version)
            self._accum.reset_for_policy(active_policy, latest_ckpt.weights, latest_ckpt.bias, latest_ckpt.step_count)

            req_ver = int(payload.get("policy_version", active_policy.policy_version))
            expected_rev = int(payload.get("expected_revision", self._ledger.get_current_revision()))
            micro_batch_size = int(payload.get("micro_batch_size", self._default_micro_batch_size))

            epochs = [int(s["event_epoch_ms"]) for s in raw_slots if isinstance(s, dict) and "event_epoch_ms" in s]
            wm = WindowWatermark(
                int(payload.get("window_start_ms", min(epochs) if epochs else 0)),
                int(payload.get("window_end_ms", max(epochs) if epochs else 0)),
                int(payload.get("late_grace_ms", 300_000)),
            )
            digest_obj = {"batch_id": batch_id, "policy_version": req_ver, "window_start_ms": wm.window_start_ms, "window_end_ms": wm.window_end_ms, "slots": raw_slots}
            payload_digest = hashlib.sha256(json.dumps(digest_obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]

            intake_rep = self._intake.ingest_batch(batch_id, raw_slots, wm, micro_batch_size, req_ver, False)
            merged_red = self._reduce_intake(batch_id, intake_rep, active_policy, req_ver)
            step_res = self._accum.finalize_step(apply_weights=False)
            decision = self._gate.commit_with_gate(batch_id, expected_rev, payload_digest, merged_red, step_res)
            if decision.committed and not decision.deduplicated:
                self._accum.reset_for_policy(active_policy, decision.checkpoint.weights, decision.checkpoint.bias, decision.checkpoint.step_count)

            return {
                "batch_id": decision.batch_id, "status": decision.status, "committed": decision.committed,
                "deduplicated": decision.deduplicated, "policy_version": decision.policy_version, "revision": decision.revision,
                "weights": list(decision.checkpoint.weights), "bias": decision.checkpoint.bias, "step_count": decision.checkpoint.step_count,
                "active_slots": decision.active_slots, "masked_slots": decision.masked_slots, "rejected_slots": len(intake_rep.rejected),
                "verdict": {
                    "passed": decision.verdict.passed, "status": decision.verdict.status, "reason": decision.verdict.reason,
                    "quarantined_corridors": list(decision.verdict.quarantined_corridors),
                    "long_tail_preserved_corridors": list(decision.verdict.long_tail_preserved_corridors),
                },
            }

    def _reduce_intake(self, batch_id: str, intake_rep: Any, active_policy: CompatibilityPolicy, req_ver: int) -> CorridorReductionResult:
        if not intake_rep.slices:
            empty_norm = self._normalizer.normalize_batch(batch_id, (), active_policy)
            red = self._reducer.reduce_batch(empty_norm, self._accum.weights, self._accum.bias, active_policy)
            if req_ver != active_policy.policy_version:
                red = CorridorReductionResult(batch_id, req_ver, 0, 0, 0, red.loss_sum, red.grad_sum, red.bias_grad_sum, (), red.canonical_digest)
            self._accum.accumulate(red)
            return red

        global_moments = self._normalizer.merge_channel_moments(
            [self._normalizer.compute_channel_moments(sl.slots, active_policy) for sl in intake_rep.slices],
            active_policy.min_scale_floor,
        )
        slice_reds: list[CorridorReductionResult] = []
        for idx, sl in enumerate(intake_rep.slices):
            norm_res = self._normalizer.normalize_batch(f"{batch_id}-s{idx}", sl.slots, active_policy, moments=global_moments)
            red = self._reducer.reduce_batch(norm_res, self._accum.weights, self._accum.bias, active_policy)
            if req_ver != active_policy.policy_version:
                red = CorridorReductionResult(red.batch_id, req_ver, red.active_count, red.masked_count, red.masked_non_zero_contributions, red.loss_sum, red.grad_sum, red.bias_grad_sum, red.corridor_shards, red.canonical_digest)
            self._accum.accumulate(red)
            slice_reds.append(red)
        return self._reducer.merge_reductions(batch_id, slice_reds)

    def run_demo(self) -> dict[str, Any]:
        with self._lock:
            bids_v1 = self._bench.generate_sample_bids(count=24, seed=77, policy_version=1)
            res1 = self.process_batch({"batch_id": "demo-corridor-b1", "policy_version": 1, "expected_revision": self._ledger.get_current_revision(), "micro_batch_size": 6, "slots": [s.to_dict() for s in bids_v1]})
            replay_res = self.process_batch({"batch_id": "demo-corridor-b1", "policy_version": 1, "expected_revision": self._ledger.get_current_revision(), "micro_batch_size": 6, "slots": [s.to_dict() for s in bids_v1]})
            parity = self._bench.verify_five_way_parity(bids_v1, self._ledger.get_active_policy())
            self.publish_policy({"rule_name": "demo-compat-v2"})
            bids_v2 = self._bench.generate_sample_bids(count=12, seed=88, policy_version=2)
            res2 = self.process_batch({"batch_id": "demo-corridor-b2", "policy_version": 2, "expected_revision": self._ledger.get_current_revision(), "micro_batch_size": 4, "slots": [s.to_dict() for s in bids_v2]})
            rollback_res = self.rollback_policy(1, reason="demo_verify_freeze")
            return {
                "batch_1": res1, "idempotent_replay": replay_res,
                "five_way_parity": {"all_equal": parity.all_equal, "max_weight_diff": parity.max_weight_diff},
                "batch_2_v2": res2, "rollback_to_v1": rollback_res, "final_state": self.get_state(),
            }
