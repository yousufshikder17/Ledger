"""Risk attribution (spec §8.2).

Decompose **risk**, not just return: volatility and drawdown contributions
by factor exposure, concentration, sector/size tilts; marginal and component
contributions to portfolio variance; turnover, capacity (notional vs ADV),
and tail metrics (max drawdown, time-under-water, VaR/CVaR) — so
"risk-adjusted" is computed, not asserted.
"""

from __future__ import annotations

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


def attribute_risk(result: ScoredResult) -> RiskAttribution:
    """MVP item 9. ``ScoredResult`` in, honest risk decomposition out."""
    raise NotImplementedError(
        "MVP item 9: component/marginal variance contributions, drawdown stats, "
        "VaR/CVaR, capacity vs ADV"
    )
