"""Walk-forward consistency (spec §6.5, §7.1).

The engine's default evaluation mode is walk-forward; this module scores the
*stability* of out-of-sample performance across folds. A strategy that only
works in one fold is fold-lucky, not robust — and the scorecard says so in
plain words ("works in 2 of 6 folds").
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

__all__ = ["ConsistencyGrade", "FoldResult", "WalkForwardConsistency", "consistency"]


@dataclass(frozen=True, kw_only=True, slots=True)
class FoldResult:
    """Out-of-sample performance of one walk-forward fold (spec §6.5):
    parameters fit on the train window, evaluated only on the immediately
    following test window."""

    index: int
    oos_sharpe: float  # per-period, over the fold's test window
    oos_return: float  # cumulative net return over the test window
    n_obs: int = 0
    label: str = ""


class ConsistencyGrade(StrEnum):
    ROBUST = "robust"
    MIXED = "mixed"
    WEAK = "weak"
    IN_SAMPLE_ONLY = "in_sample_only"


@dataclass(frozen=True, kw_only=True, slots=True)
class WalkForwardConsistency:
    """The scorecard's walk-forward block (spec §7.1)."""

    n_folds: int
    n_positive: int
    mean_oos_sharpe: float
    std_oos_sharpe: float
    worst_oos_sharpe: float
    #: Exact one-sided sign-test p-value: P(≥ n_positive positive folds | 50/50).
    sign_test_p: float
    grade: ConsistencyGrade

    def describe(self) -> str:
        if self.grade is ConsistencyGrade.IN_SAMPLE_ONLY:
            return (
                "IN-SAMPLE ONLY — no walk-forward folds were run; in-sample "
                "Sharpe is nearly meaningless (spec §6.5)"
            )
        return (
            f"{self.grade.value} (works in {self.n_positive} of {self.n_folds} folds; "
            f"mean OOS Sharpe {self.mean_oos_sharpe:.2f}, "
            f"worst {self.worst_oos_sharpe:.2f}, sign-test p={self.sign_test_p:.2f})"
        )


def _sign_test_p(n_positive: int, n_folds: int) -> float:
    """P(X >= n_positive) for X ~ Binomial(n_folds, 0.5), exact."""
    total = sum(math.comb(n_folds, k) for k in range(n_positive, n_folds + 1))
    return total / 2.0**n_folds


def consistency(folds: Sequence[FoldResult]) -> WalkForwardConsistency:
    """Grade the dispersion/stability of OOS performance across folds.

    Grading is deliberately coarse and conservative: ``robust`` needs at
    least 4 folds with ≥75% positive; fewer folds or a bare majority is
    ``mixed``; a minority of positive folds is ``weak``. No folds at all is
    ``in_sample_only`` — permitted but stamped prominently (spec §6.5).
    """
    if not folds:
        return WalkForwardConsistency(
            n_folds=0,
            n_positive=0,
            mean_oos_sharpe=float("nan"),
            std_oos_sharpe=float("nan"),
            worst_oos_sharpe=float("nan"),
            sign_test_p=1.0,
            grade=ConsistencyGrade.IN_SAMPLE_ONLY,
        )
    sharpes = [f.oos_sharpe for f in folds]
    n = len(sharpes)
    n_positive = sum(1 for s in sharpes if s > 0.0)
    mean = sum(sharpes) / n
    std = math.sqrt(sum((s - mean) ** 2 for s in sharpes) / (n - 1)) if n > 1 else 0.0
    fraction = n_positive / n
    if fraction >= 0.75 and n >= 4:
        grade = ConsistencyGrade.ROBUST
    elif fraction >= 0.5:
        grade = ConsistencyGrade.MIXED
    else:
        grade = ConsistencyGrade.WEAK
    return WalkForwardConsistency(
        n_folds=n,
        n_positive=n_positive,
        mean_oos_sharpe=mean,
        std_oos_sharpe=std,
        worst_oos_sharpe=min(sharpes),
        sign_test_p=_sign_test_p(n_positive, n),
        grade=grade,
    )
