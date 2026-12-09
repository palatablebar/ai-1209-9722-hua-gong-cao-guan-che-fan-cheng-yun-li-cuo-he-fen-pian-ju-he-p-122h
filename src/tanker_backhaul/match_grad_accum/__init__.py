"""Matching ranking gradient accumulation, L2 norm clipping, and versioned step scheduling."""

from tanker_backhaul.match_grad_accum.contracts import (
    AccumulatedBufferState,
    StepUpdateResult,
    VersionMismatchError,
)
from tanker_backhaul.match_grad_accum.service import MatchGradAccumulator

__all__ = [
    "AccumulatedBufferState",
    "MatchGradAccumulator",
    "StepUpdateResult",
    "VersionMismatchError",
]
