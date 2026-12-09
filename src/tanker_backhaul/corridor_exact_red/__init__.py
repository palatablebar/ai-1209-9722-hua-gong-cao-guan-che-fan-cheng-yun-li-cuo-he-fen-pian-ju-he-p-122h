"""Exact Decimal canonical-key reduction across chemical route corridors and micro-batches."""

from tanker_backhaul.corridor_exact_red.contracts import (
    CorridorReductionResult,
    CorridorShardSummary,
    SlotGradient,
)
from tanker_backhaul.corridor_exact_red.service import CorridorExactReducer

__all__ = [
    "CorridorExactReducer",
    "CorridorReductionResult",
    "CorridorShardSummary",
    "SlotGradient",
]
