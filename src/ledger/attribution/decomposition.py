"""Factor decomposition (spec §8.1).

Regress strategy returns on a factor set to separate **factor-explained**
return from anything residual, with multiple-testing-corrected t-stats
(spec §7.3). The headline framing: "X% of your return is explained by known
factor exposure; the residual is Y, with DSR Z" — which routinely deflates
"novel strategies" into "leveraged value + momentum", honestly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ledger.backtest.result import ScoredResult

__all__ = ["FactorDecomposition", "decompose"]


@dataclass(frozen=True, kw_only=True, slots=True)
class FactorDecomposition:
    betas: Mapping[str, float]
    t_stats: Mapping[str, float]  # multiple-testing-corrected (spec §7.3)
    r_squared: float  # fraction of variance explained by known factors
    residual_annualized_return: float
    residual_dsr: float  # the residual's deflated Sharpe — the honest claim

    def headline(self) -> str:
        return (
            f"{self.r_squared:.0%} of return variance is explained by known factor "
            f"exposure; the residual earns {self.residual_annualized_return:.1%} "
            f"annualized with deflated Sharpe {self.residual_dsr:.2f}."
        )


def decompose(
    result: ScoredResult,
    factor_returns: Mapping[str, Sequence[float]],
) -> FactorDecomposition:
    """MVP item 9. Consumes ``ScoredResult`` only — attribution is an output
    surface and therefore sits behind the validity gate like every other
    (spec §7.4)."""
    raise NotImplementedError(
        "MVP item 9: OLS of result.returns on factor returns; corrected t-stats "
        "(ledger.validity.multiple_testing); residual DSR via the trials ledger"
    )
