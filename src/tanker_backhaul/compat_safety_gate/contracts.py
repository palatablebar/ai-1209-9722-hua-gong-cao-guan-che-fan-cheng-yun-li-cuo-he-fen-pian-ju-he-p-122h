"""Contracts for compatibility safety gate decisions and corridor anomaly isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from tanker_backhaul.tanker_ledger_wal.contracts import PolicyCheckpoint


@dataclass(frozen=True)
class CorridorAnomalyReport:
    """Per-corridor safety assessment distinguishing spikes from cryogenic long-tail routes."""

    corridor_id: str
    active_count: int
    masked_count: int
    max_abs_feature: float
    max_abs_grad: float
    cryogenic_active_count: int
    disposition: str
    reason: str


@dataclass(frozen=True)
class GateVerdict:
    """Pre-commit safety gate verdict over a reduced batch and candidate step."""

    passed: bool
    status: str
    reason: str
    policy_version: int
    quarantined_corridors: Tuple[str, ...]
    long_tail_preserved_corridors: Tuple[str, ...]
    corridor_reports: Tuple[CorridorAnomalyReport, ...]


@dataclass(frozen=True)
class CommitGateDecision:
    """Final gate + ledger commit outcome including restored or committed checkpoint."""

    batch_id: str
    status: str
    committed: bool
    deduplicated: bool
    policy_version: int
    revision: int
    verdict: GateVerdict
    checkpoint: PolicyCheckpoint
    active_slots: int
    masked_slots: int
