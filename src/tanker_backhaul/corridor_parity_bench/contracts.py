"""Contracts for 5-way parity checks, fault-replay diagnostics, and linear benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ParityModeResult:
    """Execution outcome for one batching/ordering topology mode."""

    mode_name: str
    weights: Tuple[float, float, float, float]
    bias: float
    mean_loss: float
    active_slots: int
    masked_slots: int


@dataclass(frozen=True)
class ParityComparisonReport:
    """Five-way parity verification across single, micro, full, shuffled, and sharded modes."""

    all_equal: bool
    max_weight_diff: float
    max_bias_diff: float
    max_loss_diff: float
    tolerance: float
    modes: Tuple[ParityModeResult, ...]


@dataclass(frozen=True)
class FaultReplayCaseResult:
    """Outcome of a single fault-replay scenario."""

    case_name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FaultReplaySummary:
    """Aggregate report across all fault-replay scenarios."""

    all_passed: bool
    passed_count: int
    total_count: int
    cases: Tuple[FaultReplayCaseResult, ...]


@dataclass(frozen=True)
class BenchMetricsReport:
    """Linear scaling benchmark telemetry using tracemalloc."""

    items_processed: int
    batch_size: int
    batches_run: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_traced_kib: float
    active_slots: int
    masked_slots: int


@dataclass(frozen=True)
class SegmentSettlementBenchReport:
    """Continuation settlement benchmark compared against the linear baseline."""

    items: int
    segment_size: int
    segments: int
    submit_elapsed_ms: float
    settle_elapsed_ms: float
    total_elapsed_ms: float
    peak_traced_kib: float
    baseline_elapsed_ms: float
    baseline_peak_traced_kib: float
    time_ratio: float
    memory_ratio: float
    max_allowed_ratio: float
    within_limits: bool
    accepted_slots: int
    decision: str
