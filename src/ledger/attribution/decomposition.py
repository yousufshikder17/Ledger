"""Factor decomposition (spec §8.1).

Regress strategy returns on a factor set to separate **factor-explained**
return from anything residual, with multiple-testing-corrected t-stats
(spec §7.3). The headline framing: "X% of your return is explained by known
factor exposure; the residual is Y, with DSR Z" — which routinely deflates
"novel strategies" into "leveraged value + momentum", honestly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ledger.backtest.result import ScoredResult
from ledger.factors.transforms import _solve
from ledger.validity._normal import norm_cdf, norm_ppf
from ledger.validity.multiple_testing import CorrectionMethod, correct
from ledger.validity.sharpe import deflate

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
    """OLS return attribution with conservative BHY-corrected statistics."""
    y = list(result.returns)
    names = list(factor_returns)
    if not names:
        raise ValueError("factor_returns must not be empty")
    columns = [list(map(float, factor_returns[name])) for name in names]
    if any(len(column) != len(y) for column in columns):
        raise ValueError("every factor return series must align with result.returns")
    if len(y) <= len(columns) + 1:
        raise ValueError("not enough observations for factor decomposition")

    rows = [[1.0, *(column[i] for column in columns)] for i in range(len(y))]
    p = len(names) + 1
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, value in zip(rows, y, strict=True):
        for a in range(p):
            xty[a] += row[a] * value
            for b in range(p):
                xtx[a][b] += row[a] * row[b]
    beta = _solve(xtx, xty)
    residuals = [
        value - sum(row[j] * beta[j] for j in range(p))
        for row, value in zip(rows, y, strict=True)
    ]
    sse = sum(value * value for value in residuals)
    mean = sum(y) / len(y)
    sst = sum((value - mean) ** 2 for value in y)
    if sst == 0.0:
        raise ValueError("result returns have zero variance")

    sigma2 = sse / (len(y) - p)
    inverse_diag = []
    for j in range(p):
        unit = [1.0 if i == j else 0.0 for i in range(p)]
        inverse_diag.append(_solve([row[:] for row in xtx], unit)[j])
    raw_stats = [
        beta[j] / math.sqrt(sigma2 * inverse_diag[j]) if sigma2 > 0.0 else math.inf
        for j in range(1, p)
    ]
    raw_p = [2.0 * (1.0 - norm_cdf(abs(stat))) for stat in raw_stats]
    adjusted = correct(
        raw_p,
        method=CorrectionMethod.BENJAMINI_YEKUTIELI,
        tracked_hypotheses=result.scorecard.deflation.n_trials,
    ).adjusted_p_values
    corrected_stats = {}
    for name, stat, p_value in zip(names, raw_stats, adjusted, strict=True):
        bounded = max(1e-15, min(p_value, 1.0 - 1e-15))
        corrected_stats[name] = math.copysign(norm_ppf(1.0 - bounded / 2.0), stat)
    residual_deflation = deflate(
        residuals,
        n_trials=result.scorecard.deflation.n_trials,
        trial_sharpe_variance=result.scorecard.deflation.trial_sharpe_variance,
    )
    return FactorDecomposition(
        betas=dict(zip(names, beta[1:], strict=True)),
        t_stats=corrected_stats,
        r_squared=max(0.0, min(1.0, 1.0 - sse / sst)),
        residual_annualized_return=(
            sum(residuals) / len(residuals) * result.scorecard.sample.periods_per_year
        ),
        residual_dsr=residual_deflation.dsr,
    )
