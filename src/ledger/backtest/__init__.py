"""Bias-controlled backtesting (spec §6). Public output: ScoredResult only."""

from ledger.backtest.engine import (
    BacktestEngine,
    SurvivorshipError,
    WalkForwardSplit,
    walk_forward_splits,
)
from ledger.backtest.manifest import BacktestManifest
from ledger.backtest.result import (
    BacktestResult,
    ScorecardMismatchError,
    ScoredResult,
    compute_result_hash,
)

__all__ = [
    "BacktestEngine",
    "BacktestManifest",
    "BacktestResult",
    "ScorecardMismatchError",
    "ScoredResult",
    "SurvivorshipError",
    "WalkForwardSplit",
    "compute_result_hash",
    "walk_forward_splits",
]
