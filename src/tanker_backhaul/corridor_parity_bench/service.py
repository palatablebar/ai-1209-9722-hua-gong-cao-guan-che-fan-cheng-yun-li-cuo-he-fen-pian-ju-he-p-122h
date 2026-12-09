"""Five-way parity verification, fault-replay scenarios, and linear memory benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from tanker_backhaul.compat_safety_gate.service import CompatSafetyGate
from tanker_backhaul.corridor_exact_red.service import CorridorExactReducer
from tanker_backhaul.corridor_parity_bench.contracts import (
    BenchMetricsReport,
    FaultReplayCaseResult,
    FaultReplaySummary,
    ParityComparisonReport,
    ParityModeResult,
    SegmentSettlementBenchReport,
)
from tanker_backhaul.hazmat_bid_intake.contracts import TankerBidSlot, WindowWatermark
from tanker_backhaul.hazmat_bid_intake.service import HazmatBidIntakeService
from tanker_backhaul.match_grad_accum.service import MatchGradAccumulator
from tanker_backhaul.segment_settlement.service import SegmentSettlementService
from tanker_backhaul.tanker_ledger_wal.contracts import CompatibilityPolicy, VersionConflictError
from tanker_backhaul.tanker_ledger_wal.service import TankerLedgerStore
from tanker_backhaul.wash_mask_norm.service import WashMaskNormalizer


class CorridorParityBenchService:
    """Runs 5-way parity checks, fault replays, and O(N) tracemalloc benchmarks."""

    def __init__(self) -> None:
        self._intake = HazmatBidIntakeService()
        self._normalizer = WashMaskNormalizer()
        self._reducer = CorridorExactReducer()

    def generate_sample_bids(
        self, count: int = 48, seed: int = 9722, baseline_offset: float = 0.0, policy_version: int = 1,
    ) -> list[TankerBidSlot]:
        rng = random.Random(seed)
        corridors = ("east-corridor", "south-corridor", "yangtze-corridor", "bohai-corridor")
        compat = (
            ("methanol", "ethanol", "STEAM_FLUSH", "FLAMMABLE"),
            ("xylene", "toluene", "SOLVENT_PURGE", "FLAMMABLE"),
            ("acetic_acid", "formic_acid", "STEAM_FLUSH", "CORROSIVE"),
            ("liquid_nitrogen", "liquid_argon", "NITROGEN_BLANKET", "CRYOGENIC"),
            ("caustic_soda", "caustic_soda", "STEAM_FLUSH", "CORROSIVE"),
        )
        incompat = (("sulfuric_acid", "caustic_soda", "STEAM_FLUSH", "CORROSIVE"), ("methanol", "methanol", "UNWASHED", "FLAMMABLE"))
        base_ts = 1_700_000_000_000
        slots: list[TankerBidSlot] = []
        for idx in range(count):
            corridor = corridors[idx % len(corridors)]
            if idx % 9 == 8:
                slots.append(
                    TankerBidSlot(
                        f"pad-{idx:05d}", corridor, f"TK-{100 + (idx % 12)}", "methanol", "ethanol",
                        "PAD_FILL", "PADDING", base_ts + idx * 1000, baseline_offset + 999.0, 99.0, 999.0, 500.0, 1.0, "PAD", policy_version,
                    )
                )
                continue
            prev_m, targ_m, wash, haz = incompat[idx % len(incompat)] if idx % 7 == 6 else compat[idx % len(compat)]
            slots.append(
                TankerBidSlot(
                    f"bid-{idx:05d}", corridor, f"TK-{200 + (idx % 20)}", prev_m, targ_m, wash, "CANDIDATE",
                    base_ts + idx * 1000, baseline_offset + 25.0 + rng.uniform(0.0, 180.0), 18.0 + rng.uniform(0.0, 22.0),
                    180.0 + rng.uniform(0.0, 420.0), 1.5 + rng.uniform(0.0, 35.0), 1.0 if idx % 2 == 0 else 0.0, haz, policy_version,
                )
            )
        return slots

    def verify_five_way_parity(
        self, slots: Sequence[TankerBidSlot], policy: CompatibilityPolicy,
        initial_weights: Sequence[float] = (0.12, -0.08, 0.21, -0.06),
        initial_bias: float = 0.02, micro_batch_size: int = 7, tolerance: float = 1e-12,
    ) -> ParityComparisonReport:
        if not slots:
            raise ValueError("slots must not be empty")
        wm = WindowWatermark(min(s.event_epoch_ms for s in slots), max(s.event_epoch_ms for s in slots), 0)
        shuffled = list(slots)
        random.Random(202611).shuffle(shuffled)
        modes = (
            self._run_sliced_mode("single_item", slots, wm, policy, initial_weights, initial_bias, 1),
            self._run_sliced_mode("micro_batch", slots, wm, policy, initial_weights, initial_bias, micro_batch_size),
            self._run_sliced_mode("full_batch", slots, wm, policy, initial_weights, initial_bias, len(slots)),
            self._run_sliced_mode("shuffled_order", shuffled, wm, policy, initial_weights, initial_bias, micro_batch_size),
            self._run_corridor_sharded_mode("corridor_sharded", slots, policy, initial_weights, initial_bias),
        )
        ref = modes[0]
        max_w = max((abs(m.weights[i] - ref.weights[i]) for m in modes[1:] for i in range(4)), default=0.0)
        max_b = max((abs(m.bias - ref.bias) for m in modes[1:]), default=0.0)
        max_l = max((abs(m.mean_loss - ref.mean_loss) for m in modes[1:]), default=0.0)
        counts_ok = all(m.active_slots == ref.active_slots and m.masked_slots == ref.masked_slots for m in modes[1:])
        return ParityComparisonReport(counts_ok and max_w <= tolerance and max_b <= tolerance and max_l <= tolerance, max_w, max_b, max_l, tolerance, modes)

    def run_fault_replay(self) -> FaultReplaySummary:
        cases: list[FaultReplayCaseResult] = []
        ledger = TankerLedgerStore(":memory:")
        try:
            policy = ledger.get_active_policy()
            base_bids = self.generate_sample_bids(count=36, seed=11, policy_version=policy.policy_version)
            shifted_bids = [TankerBidSlot(**{**b.to_dict(), "deadhead_km": b.deadhead_km + 1e8}) for b in base_bids]
            m1 = self._normalizer.compute_channel_moments(base_bids, policy)
            m2 = self._normalizer.compute_channel_moments(shifted_bids, policy)
            scale_diff = abs(float(m1[0].scale) - float(m2[0].scale))
            cases.append(FaultReplayCaseResult("large_offset_moments", scale_diff <= 1e-6, f"scale_diff={scale_diff:.3e}"))

            const_bids = [
                TankerBidSlot(f"const-{i}", "east-corridor", "TK-1", "methanol", "methanol", "STEAM_FLUSH", "CANDIDATE", 1_700_000_000_000 + i * 100, 120.0, 25.0, 300.0, 5.0, 1.0, policy_version=policy.policy_version)
                for i in range(6)
            ]
            norm_const = self._normalizer.normalize_batch("const-check", const_bids, policy)
            all_zero = all(all(v == 0 for v in s.scaled_features) for s in norm_const.slots)
            cases.append(FaultReplayCaseResult("zero_variance_floor", all_zero, f"scale={float(norm_const.moments[0].scale):.2e}"))

            parity = self.verify_five_way_parity(base_bids, policy)
            cases.append(FaultReplayCaseResult("five_way_parity", parity.all_equal, f"max_weight_diff={parity.max_weight_diff:.3e}"))

            wm = WindowWatermark(1_700_000_010_000, 1_700_000_020_000, 1000)
            boundary_bids = [
                TankerBidSlot(**{**base_bids[0].to_dict(), "slot_id": "future-1", "event_epoch_ms": 1_700_000_025_000}),
                TankerBidSlot(**{**base_bids[0].to_dict(), "slot_id": "expired-1", "event_epoch_ms": 1_700_000_005_000}),
                TankerBidSlot(**{**base_bids[0].to_dict(), "slot_id": "valid-1", "event_epoch_ms": 1_700_000_015_000}),
            ]
            rep = self._intake.ingest_batch("wm-test", boundary_bids, wm, 2, policy.policy_version)
            cases.append(FaultReplayCaseResult("watermark_gating", len(rep.accepted_slots) == 1 and rep.future_rejected_count == 1 and rep.expired_rejected_count == 1, f"accepted={len(rep.accepted_slots)}"))

            extreme_norm = self._normalizer.normalize_batch("extreme-z", base_bids, policy)
            extreme_red = self._reducer.reduce_batch(extreme_norm, (80.0, -80.0, 80.0, -80.0), 40.0, policy)
            finite_ok = math.isfinite(extreme_red.mean_loss) and all(math.isfinite(float(g)) for g in extreme_red.grad_sum)
            cases.append(FaultReplayCaseResult("extreme_logit_stability", finite_ok, f"mean_loss={extreme_red.mean_loss:.4f}"))

            v2 = ledger.publish_policy("hazmat-compat-v2")
            gate = CompatSafetyGate(ledger)
            accum = MatchGradAccumulator(v2)
            v2_bids = self.generate_sample_bids(count=12, seed=99, policy_version=v2.policy_version)
            v2_red = self._reducer.reduce_batch(self._normalizer.normalize_batch("batch-v2", v2_bids, v2), accum.weights, accum.bias, v2)
            accum.accumulate(v2_red)
            step = accum.finalize_step()
            dec = gate.commit_with_gate("batch-v2", 0, "dig-v2", v2_red, step)
            dedup = gate.commit_with_gate("batch-v2", 999, "dig-v2", v2_red, step)
            lock_rejected = False
            try:
                gate.commit_with_gate("batch-conflict", 0, "dig-other", v2_red, step)
            except VersionConflictError:
                lock_rejected = True
            receipt = ledger.rollback_policy(1, reason="fault_replay_rollback")
            cases.append(FaultReplayCaseResult("wal_rollback_and_idempotency", dec.committed and dedup.deduplicated and lock_rejected and "batch-v2" in receipt.frozen_batches, f"frozen={receipt.frozen_batches}"))
        finally:
            ledger.close()

        passed_n = sum(1 for c in cases if c.passed)
        return FaultReplaySummary(passed_n == len(cases), passed_n, len(cases), tuple(cases))

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50) -> BenchMetricsReport:
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be positive")
        ledger = TankerLedgerStore(":memory:")
        started_trace = not tracemalloc.is_tracing()
        if started_trace:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            policy = ledger.get_active_policy()
            accum = MatchGradAccumulator(policy)
            all_bids = self.generate_sample_bids(count=items, seed=1500, policy_version=policy.policy_version)
            batch_times_ms: list[float] = []
            total_active, total_masked = 0, 0
            t0 = time.perf_counter()
            for start in range(0, items, batch_size):
                chunk = all_bids[start : start + batch_size]
                bt0 = time.perf_counter()
                red = self._reducer.reduce_batch(self._normalizer.normalize_batch(f"bench-{start}", chunk, policy), accum.weights, accum.bias, policy)
                accum.accumulate(red)
                accum.finalize_step()
                batch_times_ms.append((time.perf_counter() - bt0) * 1000.0)
                total_active += red.active_count
                total_masked += red.masked_count
            t1 = time.perf_counter()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if started_trace:
                tracemalloc.stop()
            ledger.close()

        elapsed_ms = max(1e-6, (t1 - t0) * 1000.0)
        sorted_lat = sorted(batch_times_ms)
        return BenchMetricsReport(
            items, batch_size, len(batch_times_ms), elapsed_ms, (items / elapsed_ms) * 1000.0,
            sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))], peak_bytes / 1024.0, total_active, total_masked,
        )

    def run_segment_settlement_bench(
        self, items: int = 1500, segment_size: int = 50, max_allowed_ratio: float = 5.0,
    ) -> SegmentSettlementBenchReport:
        """Benchmark segmented continuation settlement against the linear baseline.

        The same generated bids are processed twice: once via the legacy linear
        micro-batch loop (baseline) and once via out-of-order segment submission
        plus a single final continuation settlement. Time and tracemalloc peak
        of the settlement path must stay within ``max_allowed_ratio`` of baseline.
        """
        if items <= 0 or segment_size <= 0:
            raise ValueError("items and segment_size must be positive")
        baseline = self.run_linear_bench(items=items, batch_size=segment_size)

        ledger = TankerLedgerStore(":memory:")
        started_trace = not tracemalloc.is_tracing()
        if started_trace:
            tracemalloc.start()
        try:
            svc = SegmentSettlementService(ledger)
            policy = ledger.get_active_policy()
            bids = self.generate_sample_bids(count=items, seed=1500, policy_version=policy.policy_version)
            window_start = min(b.event_epoch_ms for b in bids)
            window_end = max(b.event_epoch_ms for b in bids)
            segments = [bids[i : i + segment_size] for i in range(0, items, segment_size)]
            session_id = "bench-settlement"

            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            shuffled_order = list(range(len(segments)))
            random.Random(202612).shuffle(shuffled_order)
            for seg_idx in shuffled_order:
                svc.submit_segment({
                    "session_id": session_id,
                    "segment_id": f"seg-{seg_idx:05d}",
                    "expected_segments": len(segments),
                    "window_start_ms": window_start,
                    "window_end_ms": window_end,
                    "policy_version": policy.policy_version,
                    "slots": [s.to_dict() for s in segments[seg_idx]],
                })
            t1 = time.perf_counter()
            decision = svc.settle(session_id, now_ms=window_end + 1)
            t2 = time.perf_counter()
            _, peak_bytes = tracemalloc.get_traced_memory()
            session = ledger.get_settlement_session(session_id)
            accepted = session.accepted_slots if session else 0
        finally:
            if started_trace:
                tracemalloc.stop()
            ledger.close()

        submit_ms = (t1 - t0) * 1000.0
        settle_ms = (t2 - t1) * 1000.0
        total_ms = submit_ms + settle_ms
        peak_kib = peak_bytes / 1024.0
        time_ratio = total_ms / max(1e-6, baseline.elapsed_ms)
        memory_ratio = peak_kib / max(1e-6, baseline.peak_traced_kib)
        return SegmentSettlementBenchReport(
            items=items,
            segment_size=segment_size,
            segments=len(segments),
            submit_elapsed_ms=submit_ms,
            settle_elapsed_ms=settle_ms,
            total_elapsed_ms=total_ms,
            peak_traced_kib=peak_kib,
            baseline_elapsed_ms=baseline.elapsed_ms,
            baseline_peak_traced_kib=baseline.peak_traced_kib,
            time_ratio=time_ratio,
            memory_ratio=memory_ratio,
            max_allowed_ratio=max_allowed_ratio,
            within_limits=(time_ratio <= max_allowed_ratio and memory_ratio <= max_allowed_ratio),
            accepted_slots=accepted,
            decision=decision.decision,
        )

    def _run_sliced_mode(
        self, mode_name: str, slots: Sequence[TankerBidSlot], watermark: WindowWatermark,
        policy: CompatibilityPolicy, initial_weights: Sequence[float], initial_bias: float, micro_batch_size: int,
    ) -> ParityModeResult:
        intake = self._intake.ingest_batch(f"parity-{mode_name}", slots, watermark, micro_batch_size, policy.policy_version, False)
        global_moments = self._normalizer.merge_channel_moments([self._normalizer.compute_channel_moments(sl.slots, policy) for sl in intake.slices], policy.min_scale_floor)
        accum = MatchGradAccumulator(policy, weights=initial_weights, bias=initial_bias, step_count=0)
        for idx, sl in enumerate(intake.slices):
            norm = self._normalizer.normalize_batch(f"{mode_name}-{idx}", sl.slots, policy, moments=global_moments)
            accum.accumulate(self._reducer.reduce_batch(norm, accum.weights, accum.bias, policy))
        step = accum.finalize_step()
        return ParityModeResult(mode_name, step.new_weights, step.new_bias, step.mean_loss, step.active_slots, step.masked_slots)

    def _run_corridor_sharded_mode(
        self, mode_name: str, slots: Sequence[TankerBidSlot], policy: CompatibilityPolicy,
        initial_weights: Sequence[float], initial_bias: float,
    ) -> ParityModeResult:
        shards = self._intake.slice_by_corridor(f"parity-{mode_name}", slots, policy_version=policy.policy_version)
        global_moments = self._normalizer.merge_channel_moments([self._normalizer.compute_channel_moments(sl.slots, policy) for sl in shards], policy.min_scale_floor)
        accum = MatchGradAccumulator(policy, weights=initial_weights, bias=initial_bias, step_count=0)
        shard_reds = [
            self._reducer.reduce_batch(self._normalizer.normalize_batch(f"{mode_name}-{i}", sl.slots, policy, moments=global_moments), accum.weights, accum.bias, policy)
            for i, sl in enumerate(shards)
        ]
        accum.accumulate(self._reducer.merge_reductions(f"parity-{mode_name}", shard_reds))
        step = accum.finalize_step()
        return ParityModeResult(mode_name, step.new_weights, step.new_bias, step.mean_loss, step.active_slots, step.masked_slots)
