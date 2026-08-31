"""PIT-safe cross-sectional transform library (spec §4.6, §6.1 rule 3).

Every transform here operates on **one cross-section at a time** — the
values of one factor across securities at a single rebalance date. There is
deliberately no function in this module that accepts a time series and fits
statistics over it: whole-sample means, vols, ranks, scalers, and
neutralization fits are the most common silent lookahead in normalization,
and the way this library prevents them is by not having the API.

Any op needing history must consume only ``knowledge_time <= as_of`` data
via the store — never a full panel.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

__all__ = [
    "apply_op",
    "cross_sectional_zscore",
    "demean",
    "ols_residualize",
    "rank",
    "ratio",
    "sector_demean",
    "winsorize",
]


def winsorize(
    values: Sequence[float], *, limits: tuple[float, float] = (0.01, 0.99)
) -> list[float]:
    """Clamp to the [lower, upper] empirical quantiles of THIS cross-section."""
    lo_q, hi_q = limits
    if not 0.0 <= lo_q < hi_q <= 1.0:
        raise ValueError(f"invalid winsorize limits {limits}")
    ordered = sorted(values)
    lo = _quantile(ordered, lo_q)
    hi = _quantile(ordered, hi_q)
    return [min(max(v, lo), hi) for v in values]


def _quantile(ordered: Sequence[float], q: float) -> float:
    if not ordered:
        raise ValueError("empty cross-section")
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def demean(values: Sequence[float]) -> list[float]:
    mean = sum(values) / len(values)
    return [v - mean for v in values]


def cross_sectional_zscore(values: Sequence[float]) -> list[float]:
    """Z-score within THIS cross-section (spec §4.6: normalization stats are
    computed within ``t``, never from the full sample)."""
    n = len(values)
    if n < 2:
        raise ValueError("z-score needs at least 2 names in the cross-section")
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    if var == 0.0:
        return [0.0] * n
    std = math.sqrt(var)
    return [(v - mean) / std for v in values]


def rank(values: Sequence[float]) -> list[float]:
    """Fractional ranks in [0, 1] within this cross-section (average ties)."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg / (n - 1)
        i = j + 1
    return ranks


def sector_demean(values: Sequence[float], sectors: Sequence[str]) -> list[float]:
    """Subtract each name's sector mean (a one-cross-section neutralization)."""
    if len(values) != len(sectors):
        raise ValueError("values and sectors must align")
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for v, s in zip(values, sectors, strict=True):
        sums[s] = sums.get(s, 0.0) + v
        counts[s] = counts.get(s, 0) + 1
    means: Mapping[str, float] = {s: sums[s] / counts[s] for s in sums}
    return [v - means[s] for v, s in zip(values, sectors, strict=True)]


def ratio(numerator: Sequence[float], denominator: Sequence[float]) -> list[float]:
    """Elementwise quotient across two aligned input columns (e.g.
    book-to-price). Zero denominators are rejected rather than silently
    producing infinities — fix the data, not the symptom."""
    if len(numerator) != len(denominator):
        raise ValueError("ratio inputs must align")
    out = []
    for n, d in zip(numerator, denominator, strict=True):
        if d == 0.0:
            raise ValueError("ratio encountered a zero denominator")
        out.append(n / d)
    return out


def ols_residualize(
    values: Sequence[float], covariates: Sequence[Sequence[float]]
) -> list[float]:
    """OLS residuals of ``values`` on ``covariates`` **within this one
    cross-section** (plus an intercept). This is the regression-based
    neutralization: fitted inside ``t`` only, never over a full sample.

    Solved via normal equations with Gaussian elimination; singular systems
    (collinear covariates) are rejected rather than regularized silently."""
    n = len(values)
    if n == 0:
        raise ValueError("empty cross-section")
    k = len(covariates)
    if any(len(c) != n for c in covariates):
        raise ValueError("covariate columns must align with values")
    # Design matrix X = [1 | covariates], normal equations (X'X) b = X'y.
    p = k + 1
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    rows = [[1.0, *col] for col in zip(*covariates, strict=True)] if k else [[1.0]] * n
    for i in range(n):
        xi = rows[i]
        yi = values[i]
        for a in range(p):
            xty[a] += xi[a] * yi
            for b in range(p):
                xtx[a][b] += xi[a] * xi[b]
    beta = _solve(xtx, xty)
    return [values[i] - sum(rows[i][a] * beta[a] for a in range(p)) for i in range(n)]


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting; raises on singularity."""
    n = len(b)
    m = [[*row, b[i]] for i, row in enumerate(a)]
    scale = max(abs(m[i][j]) for i in range(n) for j in range(n))
    if scale == 0.0:
        raise ValueError("singular normal-equation system")
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) <= 1e-12 * scale:
            raise ValueError("singular normal-equation system (collinear covariates)")
        m[col], m[pivot] = m[pivot], m[col]
        inv = 1.0 / m[col][col]
        for r in range(col + 1, n):
            factor = m[r][col] * inv
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        acc = m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))
        x[i] = acc / m[i][i]
    return x


#: YAML transform ops -> callables. Each entry operates on ONE cross-section;
#: the dispatch exists so :mod:`ledger.factors.engine` applies declared steps
#: without ever growing a whole-sample entry point.
_OPS: dict[str, Callable[..., list[Any]]] = {
    "winsorize": winsorize,
    "cross_sectional_zscore": cross_sectional_zscore,
    "demean": demean,
    "rank": rank,
    "sector_demean": sector_demean,
    "ratio": ratio,
}


def apply_op(op: str, *args: Any, **params: Any) -> list[Any]:
    """Apply a named declarative op. Unknown names fail loudly here rather
    than being skipped silently by an engine."""
    fn = _OPS.get(op)
    if fn is None:
        raise ValueError(f"unknown transform op {op!r}")
    return fn(*args, **params)
