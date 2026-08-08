"""Sharpe deflation per Bailey & López de Prado (2014) — spec §7.2.

The single most important feature differentiating Ledger from other
backtesters, implemented first-party and golden-tested in CI
(spec §11).

Unit convention: everything in this module works in **per-period** units
(the frequency of the return series). ``n`` is the number of return
observations. Annualization (× √periods_per_year) is presentation only and
happens in the scorecard, never inside the PSR/DSR math — mixing annualized
Sharpes into these formulas is a classic way to overstate significance.

1. **Probabilistic Sharpe Ratio (PSR)** — the probability that the true
   Sharpe exceeds a benchmark ``SR*``, correcting the naive Sharpe for sample
   length *and* for non-normal (skewed, fat-tailed) returns::

       PSR(SR*) = Φ( (SR̂ − SR*)·√(n−1) / √(1 − γ₃·SR̂ + (γ₄−1)/4·SR̂²) )

   with γ₃ = skewness, γ₄ = kurtosis (non-excess; normal = 3).

2. **Expected maximum Sharpe under the null of no skill, given N trials**::

       SR* = √Var[{SR̂ᵢ}] · ( (1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) )

   with γ the Euler–Mascheroni constant and Var[{SR̂ᵢ}] the variance of the
   trial Sharpes (from the trials ledger, spec §5.4 — auto-counted, not
   self-reported).

3. **Deflated Sharpe Ratio (DSR)** = PSR(SR*): the probability the
   strategy's true Sharpe beats what the *best of N random tries* would
   produce by luck alone.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ledger.validity._normal import norm_cdf, norm_ppf

__all__ = [
    "EULER_MASCHERONI",
    "DeflationError",
    "DeflationResult",
    "ReturnMoments",
    "deflate",
    "expected_max_sharpe",
    "probabilistic_sharpe_ratio",
    "return_moments",
    "sharpe_ratio",
]

EULER_MASCHERONI = 0.577215664901532860606512090082


class DeflationError(ValueError):
    """The deflation inputs are degenerate (too few observations, zero
    variance, or a non-normality adjustment outside its domain)."""


@dataclass(frozen=True, kw_only=True, slots=True)
class ReturnMoments:
    """Sample moments of a per-period return series."""

    n: int
    mean: float
    std: float  # sample standard deviation (ddof=1)
    skewness: float  # γ₃ (moment ratio m₃/m₂^1.5)
    kurtosis: float  # γ₄, non-excess (normal = 3)

    @property
    def sharpe(self) -> float:
        return self.mean / self.std


def return_moments(returns: Sequence[float]) -> ReturnMoments:
    n = len(returns)
    if n < 4:
        raise DeflationError(
            f"need at least 4 return observations to estimate skew/kurtosis, got {n} "
            "— and a scorecard on so few points would be noise anyway (spec §7.1)"
        )
    mean = sum(returns) / n
    devs = [r - mean for r in returns]
    m2 = sum(d * d for d in devs) / n
    if m2 <= 0.0:
        raise DeflationError("returns have zero variance; Sharpe is undefined")
    m3 = sum(d**3 for d in devs) / n
    m4 = sum(d**4 for d in devs) / n
    std = math.sqrt(sum(d * d for d in devs) / (n - 1))
    return ReturnMoments(
        n=n,
        mean=mean,
        std=std,
        skewness=m3 / m2**1.5,
        kurtosis=m4 / (m2 * m2),
    )


def sharpe_ratio(returns: Sequence[float]) -> float:
    """Per-period Sharpe (mean/std, ddof=1). Annualize for display only."""
    return return_moments(returns).sharpe


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    *,
    benchmark_sharpe: float,
    n: int,
    skewness: float,
    kurtosis: float,
) -> float:
    """PSR(SR*) per Bailey & López de Prado (2014), eq. above.

    All Sharpes per-period; ``n`` = number of returns; ``kurtosis``
    non-excess (normal = 3).
    """
    if n < 2:
        raise DeflationError("PSR requires n >= 2 return observations")
    denom_sq = (
        1.0
        - skewness * observed_sharpe
        + (kurtosis - 1.0) / 4.0 * observed_sharpe * observed_sharpe
    )
    if denom_sq <= 0.0:
        raise DeflationError(
            "PSR variance adjustment is non-positive "
            f"(1 - γ₃·SR + (γ₄-1)/4·SR² = {denom_sq:.6g}); the skew/kurtosis/Sharpe "
            "combination is outside the estimator's domain — this usually means the "
            "Sharpe was passed annualized (pass per-period units)"
        )
    z = (observed_sharpe - benchmark_sharpe) * math.sqrt(n - 1.0) / math.sqrt(denom_sq)
    return norm_cdf(z)


def expected_max_sharpe(n_trials: int, trial_sharpe_variance: float) -> float:
    """E[max SR̂] under the no-skill null across ``n_trials`` independent
    configurations (spec §7.2 item 2).

    With one trial (or degenerate trial variance) there is no selection
    effect and the benchmark stays 0 — DSR then reduces to PSR(0).
    """
    if n_trials < 1:
        raise DeflationError(f"n_trials must be >= 1, got {n_trials}")
    if trial_sharpe_variance < 0.0:
        raise DeflationError("trial_sharpe_variance must be >= 0")
    if n_trials == 1 or trial_sharpe_variance == 0.0:
        return 0.0
    g = EULER_MASCHERONI
    return math.sqrt(trial_sharpe_variance) * (
        (1.0 - g) * norm_ppf(1.0 - 1.0 / n_trials) + g * norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    )


@dataclass(frozen=True, kw_only=True, slots=True)
class DeflationResult:
    """The scorecard's deflation block (spec §7.1–§7.2)."""

    observed_sharpe: float  # per-period
    n: int
    skewness: float
    kurtosis: float
    n_trials: int
    trial_sharpe_variance: float
    expected_max_sharpe: float  # SR* under the N-trial null
    psr: float  # PSR(0): significance vs zero skill
    dsr: float  # PSR(SR*): the headline (spec §7.2 item 3)

    def interpretation(self) -> str:
        """The plain-language sentence the card must state (spec §7.2 item 3)."""
        return (
            f"Across the {self.n_trials} strateg"
            f"{'y' if self.n_trials == 1 else 'ies'} tested, the probability this "
            f"result reflects genuine skill rather than the best of many lucky draws "
            f"is {self.dsr:.1%}."
        )


def deflate(
    returns: Sequence[float],
    *,
    n_trials: int,
    trial_sharpe_variance: float,
) -> DeflationResult:
    """Compute the full PSR/DSR block from a per-period return series.

    ``n_trials`` and ``trial_sharpe_variance`` come from the auto-counted
    trials ledger (spec §5.4, §7.2) — N is *counted* by the platform, never
    self-reported.
    """
    m = return_moments(returns)
    sr_star = expected_max_sharpe(n_trials, trial_sharpe_variance)
    psr = probabilistic_sharpe_ratio(
        m.sharpe, benchmark_sharpe=0.0, n=m.n, skewness=m.skewness, kurtosis=m.kurtosis
    )
    dsr = probabilistic_sharpe_ratio(
        m.sharpe, benchmark_sharpe=sr_star, n=m.n, skewness=m.skewness, kurtosis=m.kurtosis
    )
    return DeflationResult(
        observed_sharpe=m.sharpe,
        n=m.n,
        skewness=m.skewness,
        kurtosis=m.kurtosis,
        n_trials=n_trials,
        trial_sharpe_variance=trial_sharpe_variance,
        expected_max_sharpe=sr_star,
        psr=psr,
        dsr=dsr,
    )
