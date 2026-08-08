"""Multiple-testing corrections with hypothesis-count tracking (spec §7.3).

For families of factor/cross-sectional tests, the scorecard corrects
reported p-values rather than letting them be cherry-picked: Bonferroni and
Holm–Bonferroni (family-wise error rate), Benjamini–Hochberg (FDR under
independence) and Benjamini–Hochberg–Yekutieli (FDR under arbitrary
dependence — the conservative default for correlated strategy returns).

**Hypothesis-count tracking:** the effective family size ``m`` is
``max(len(p_values), tracked_hypotheses)`` where ``tracked_hypotheses`` comes
from the trials ledger (spec §5.4). Testing 200 variants and reporting the
best 3 p-values corrects at m ≥ 200, not m = 3 — "forgetting" trials cannot
shrink the correction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "CorrectionMethod",
    "CorrectionReport",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "bonferroni",
    "correct",
    "holm_bonferroni",
]


class CorrectionMethod(StrEnum):
    BONFERRONI = "bonferroni"
    HOLM_BONFERRONI = "holm_bonferroni"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"
    #: BHY — Benjamini–Hochberg–Yekutieli, valid under arbitrary dependence.
    BENJAMINI_YEKUTIELI = "benjamini_yekutieli"


def _validate(p_values: Sequence[float], m: int) -> None:
    if not p_values:
        raise ValueError("no p-values to correct")
    if any(not 0.0 <= p <= 1.0 for p in p_values):
        raise ValueError("p-values must lie in [0, 1]")
    if m < len(p_values):
        raise ValueError(
            f"family size m={m} is smaller than the {len(p_values)} reported p-values "
            "— the tracked hypothesis count can only enlarge the family, never shrink it"
        )


def _effective_m(p_values: Sequence[float], tracked_hypotheses: int | None) -> int:
    return max(len(p_values), tracked_hypotheses or 0)


def bonferroni(
    p_values: Sequence[float], *, tracked_hypotheses: int | None = None
) -> tuple[float, ...]:
    """``p_adj = min(1, m·p)`` — the bluntest FWER control."""
    m = _effective_m(p_values, tracked_hypotheses)
    _validate(p_values, m)
    return tuple(min(1.0, p * m) for p in p_values)


def holm_bonferroni(
    p_values: Sequence[float], *, tracked_hypotheses: int | None = None
) -> tuple[float, ...]:
    """Step-down Holm: uniformly more powerful than Bonferroni, same FWER."""
    m = _effective_m(p_values, tracked_hypotheses)
    _validate(p_values, m)
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return tuple(adjusted)


def _step_up_fdr(p_values: Sequence[float], m: int, scale: float) -> tuple[float, ...]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running_min = 1.0
    for rank in range(len(order) - 1, -1, -1):
        idx = order[rank]
        value = min(1.0, p_values[idx] * m * scale / (rank + 1))
        running_min = min(running_min, value)
        adjusted[idx] = running_min
    return tuple(adjusted)


def benjamini_hochberg(
    p_values: Sequence[float], *, tracked_hypotheses: int | None = None
) -> tuple[float, ...]:
    """BH step-up FDR control (independent / positively dependent tests)."""
    m = _effective_m(p_values, tracked_hypotheses)
    _validate(p_values, m)
    return _step_up_fdr(p_values, m, scale=1.0)


def benjamini_yekutieli(
    p_values: Sequence[float], *, tracked_hypotheses: int | None = None
) -> tuple[float, ...]:
    """BHY step-up FDR control, valid under **arbitrary dependence** via the
    harmonic factor c(m) = Σ 1/i. Correlated strategy variants are the norm,
    so this is the scorecard's default (spec §7.3)."""
    m = _effective_m(p_values, tracked_hypotheses)
    _validate(p_values, m)
    c_m = sum(1.0 / i for i in range(1, m + 1))
    return _step_up_fdr(p_values, m, scale=c_m)


_METHODS = {
    CorrectionMethod.BONFERRONI: bonferroni,
    CorrectionMethod.HOLM_BONFERRONI: holm_bonferroni,
    CorrectionMethod.BENJAMINI_HOCHBERG: benjamini_hochberg,
    CorrectionMethod.BENJAMINI_YEKUTIELI: benjamini_yekutieli,
}


@dataclass(frozen=True, kw_only=True, slots=True)
class CorrectionReport:
    """One correction pass, as it appears on the scorecard (spec §7.3)."""

    method: CorrectionMethod
    #: p-values actually reported by the researcher.
    m_reported: int
    #: Effective family size after trials-ledger tracking (m_effective >= m_reported).
    m_effective: int
    raw_p_values: tuple[float, ...]
    adjusted_p_values: tuple[float, ...]
    alpha: float = 0.05

    @property
    def n_significant(self) -> int:
        return sum(1 for p in self.adjusted_p_values if p <= self.alpha)


def correct(
    p_values: Sequence[float],
    *,
    method: CorrectionMethod = CorrectionMethod.BENJAMINI_YEKUTIELI,
    tracked_hypotheses: int | None = None,
    alpha: float = 0.05,
) -> CorrectionReport:
    adjusted = _METHODS[method](p_values, tracked_hypotheses=tracked_hypotheses)
    return CorrectionReport(
        method=method,
        m_reported=len(p_values),
        m_effective=_effective_m(p_values, tracked_hypotheses),
        raw_p_values=tuple(p_values),
        adjusted_p_values=adjusted,
        alpha=alpha,
    )
