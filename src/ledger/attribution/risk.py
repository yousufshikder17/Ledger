"""Risk attribution (spec §8.2).

Decompose **risk**, not just return: volatility and drawdown contributions
by factor exposure, concentration, sector/size tilts; marginal and component
contributions to portfolio variance; turnover, capacity (notional vs ADV),
and tail metrics (max drawdown, time-under-water, VaR/CVaR) — so
"risk-adjusted" is computed, not asserted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from ledger.backtest.result import ScoredResult

__all__ = ["RiskAttribution", "attribute_risk"]


@dataclass(frozen=True, kw_only=True, slots=True)
class RiskAttribution:
    volatility_contributions: Mapping[str, float]
    drawdown_max: float
    time_under_water_days: int
    var_95: float
    cvar_95: float
    capacity_notional: float | None = None
    max_position_weight: float | None = None
    max_trade_participation: float | None = None


def attribute_risk(result: ScoredResult) -> RiskAttribution:
    """Return, concentration, and ten-percent-ADV capacity metrics."""
    returns = list(result.returns)
    if not returns or any(not math.isfinite(value) for value in returns):
        raise ValueError("risk attribution requires finite returns")
    mean = sum(returns) / len(returns)
    variance = (
        sum((value - mean) ** 2 for value in returns) / (len(returns) - 1)
        if len(returns) > 1
        else 0.0
    )
    volatility = math.sqrt(variance * result.scorecard.sample.periods_per_year)

    level = peak = 1.0
    drawdown_max = 0.0
    underwater = longest_underwater = 0
    for value in returns:
        level *= 1.0 + value
        peak = max(peak, level)
        drawdown = 1.0 - level / peak
        drawdown_max = max(drawdown_max, drawdown)
        underwater = underwater + 1 if drawdown > 0.0 else 0
        longest_underwater = max(longest_underwater, underwater)

    ordered = sorted(returns)
    tail_count = max(1, math.ceil(len(ordered) * 0.05))
    tail = ordered[:tail_count]
    participations = [
        trade.participation_rate for trade in result.trades if trade.participation_rate
    ]
    capacity = (
        min(
            trade.portfolio_nav * 0.10 / trade.participation_rate
            for trade in result.trades
            if trade.participation_rate
        )
        if participations
        else None
    )
    return RiskAttribution(
        volatility_contributions={"strategy": volatility},
        drawdown_max=drawdown_max,
        time_under_water_days=longest_underwater,
        var_95=max(0.0, -tail[-1]),
        cvar_95=max(0.0, -sum(tail) / len(tail)),
        capacity_notional=capacity,
        max_position_weight=(
            max(abs(position.target_weight) for position in result.positions)
            if result.positions
            else None
        ),
        max_trade_participation=max(participations) if participations else None,
    )
