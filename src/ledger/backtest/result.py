"""``BacktestResult`` / ``ScoredResult`` — the engine's only public result
type (spec §7.4).

Non-bypassability, made structural:

- ``scorecard`` is a **required, default-less keyword field**: it is a
  ``TypeError`` to construct a ``BacktestResult`` without an attached
  :class:`~ledger.validity.scorecard.ValidityScorecard`. There is no
  result-only constructor anywhere in the SDK.
- The scorecard must be **bound to this exact result**: construction
  recomputes the result's content hash and refuses a scorecard whose
  ``result_hash`` differs (stale, swapped, or hand-rolled cards fail here,
  and again at every renderer — spec §7.4).
- The dataclass is frozen: the scorecard cannot be detached after the fact.

``ScoredResult`` is the same type under the spec's name for it: a backtest
result that *contains* its scorecard.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import final

from ledger.backtest.manifest import BacktestManifest
from ledger.validity.scorecard import ValidityScorecard

__all__ = [
    "BacktestResult",
    "PositionRecord",
    "ScorecardMismatchError",
    "ScoredResult",
    "TradeRecord",
    "compute_result_hash",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class PositionRecord:
    rebalance_date: date
    security_id: str
    pretrade_weight: float
    target_weight: float


@dataclass(frozen=True, kw_only=True, slots=True)
class TradeRecord:
    rebalance_date: date
    trade_date: date
    security_id: str
    side: str
    weight_delta: float
    portfolio_nav: float
    notional: float
    quantity: float
    price: float
    adv: float
    participation_rate: float
    cost_bps: float
    cost_per_nav: float


class ScorecardMismatchError(TypeError):
    """The attached scorecard was not computed for this result (spec §7.4)."""


def compute_result_hash(
    manifest: BacktestManifest,
    returns: Sequence[float],
    positions: Sequence[PositionRecord] = (),
    trades: Sequence[TradeRecord] = (),
) -> str:
    """The binding hash between a result and its scorecard.

    Covers the run manifest and all simulation outputs: change returns,
    positions, or trades and the old scorecard no longer attaches.
    """
    h = hashlib.sha256()
    h.update(manifest.content_hash().encode())
    for r in returns:
        h.update(repr(float(r)).encode())
        h.update(b";")
    for position in positions:
        h.update(
            (
                f"P;{position.rebalance_date.isoformat()};{position.security_id};"
                f"{position.pretrade_weight!r};{position.target_weight!r};"
            ).encode()
        )
    for trade in trades:
        h.update(
            (
                f"T;{trade.rebalance_date.isoformat()};{trade.trade_date.isoformat()};"
                f"{trade.security_id};{trade.side};{trade.weight_delta!r};"
                f"{trade.portfolio_nav!r};{trade.notional!r};{trade.quantity!r};"
                f"{trade.price!r};{trade.adv!r};{trade.participation_rate!r};"
                f"{trade.cost_bps!r};{trade.cost_per_nav!r};"
            ).encode()
        )
    return h.hexdigest()


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class BacktestResult:
    """A bias-controlled backtest outcome, inseparable from its scorecard.

    Everything downstream — CLI rendering, notebook display, HTML reports,
    output adapters — accepts only this type (spec §7.4).
    """

    manifest: BacktestManifest
    #: Per-period net returns of the evaluated strategy (the scorecard's
    #: sample). Walk-forward runs concatenate the out-of-sample windows.
    returns: tuple[float, ...]
    #: MANDATORY. No default. A result without a scorecard cannot exist.
    scorecard: ValidityScorecard
    positions: tuple[PositionRecord, ...] = ()
    trades: tuple[TradeRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scorecard, ValidityScorecard):
            raise ScorecardMismatchError(
                f"BacktestResult.scorecard must be a ValidityScorecard, got "
                f"{type(self.scorecard).__name__} — there is no result without a "
                "scorecard (spec §7.4)"
            )
        expected = compute_result_hash(self.manifest, self.returns, self.positions, self.trades)
        if self.scorecard.result_hash != expected:
            raise ScorecardMismatchError(
                "scorecard is stale or was computed for a different result "
                f"(bound to {self.scorecard.result_hash[:12]}…, this result is "
                f"{expected[:12]}…) — recompute it through the ValidityGate (spec §7.4)"
            )

    def equity_curve(self) -> tuple[float, ...]:
        """Cumulative growth of 1.0 across ``returns`` (display only)."""
        curve = []
        level = 1.0
        for r in self.returns:
            level *= 1.0 + r
            curve.append(level)
        return tuple(curve)


#: The spec's name for the engine's public return type (spec §7, Appendix A):
#: a backtest result bound to its mandatory scorecard. Same type, by design —
#: there is no unscored variant to alias from.
ScoredResult = BacktestResult
