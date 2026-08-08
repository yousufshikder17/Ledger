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
from collections.abc import Mapping, Sequence

__all__ = ["cross_sectional_zscore", "demean", "rank", "sector_demean", "winsorize"]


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
    """Subtract each name's sector mean (a one-cross-section neutralization).

    Regression-based neutralization against continuous exposures lands with
    the factor engine (MVP item 6) under the same constraint: fit within
    ``t`` only.
    """
    if len(values) != len(sectors):
        raise ValueError("values and sectors must align")
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for v, s in zip(values, sectors, strict=True):
        sums[s] = sums.get(s, 0.0) + v
        counts[s] = counts.get(s, 0) + 1
    means: Mapping[str, float] = {s: sums[s] / counts[s] for s in sums}
    return [v - means[s] for v, s in zip(values, sectors, strict=True)]
