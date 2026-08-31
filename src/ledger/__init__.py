"""Ledger — a quantitative research workbench with enforced
research-hygiene invariants.

Most backtests are meaningless; Ledger makes it structurally difficult to
fool yourself. Every result is a :class:`ScoredResult` — a backtest bound to
its mandatory validity scorecard (deflated Sharpe per Bailey & López de
Prado 2014, walk-forward consistency, turnover-adjusted returns, bias-guard
status). There is no API, flag, or config that yields a result without it.
"""

from ledger.backtest import (
    BacktestEngine,
    BacktestManifest,
    BacktestResult,
    PositionRecord,
    ScorecardMismatchError,
    ScoredResult,
    TradeRecord,
)
from ledger.schema import (
    AsOf,
    EventTime,
    IngestTime,
    KnowledgeTime,
    Observation,
    PointInTimeRecord,
)
from ledger.validity import (
    STRATUM_UPSTREAM_CONTROLS,
    TrialsLedger,
    ValidityGate,
    ValidityScorecard,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "STRATUM_UPSTREAM_CONTROLS",
    "AsOf",
    "BacktestEngine",
    "BacktestManifest",
    "BacktestResult",
    "EventTime",
    "IngestTime",
    "KnowledgeTime",
    "Observation",
    "PointInTimeRecord",
    "PositionRecord",
    "ScorecardMismatchError",
    "ScoredResult",
    "TradeRecord",
    "TrialsLedger",
    "ValidityGate",
    "ValidityScorecard",
    "__version__",
]
