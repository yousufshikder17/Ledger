"""Factor engine (spec §4.6 mechanics) — signal → exposure, point-in-time.

For each rebalance date ``t``, the engine queries the store with
``as_of = t − embargo`` and computes exposures only from
``knowledge_time <= as_of`` rows. There is **no engine API that reads the
future** — ``as_of`` is threaded through every store call, and the transform
library (:mod:`ledger.factors.transforms`) has no whole-sample entry points.

Full evaluation loop (IC, rank-IC, turnover, decay, coverage) is MVP item 6.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from ledger.factors.definition import FactorDefinition
from ledger.schema.times import AsOf
from ledger.store.interface import DataStore

__all__ = ["Exposure", "FactorEngine"]


@dataclass(frozen=True, kw_only=True, slots=True)
class Exposure:
    """One factor value for one security at one rebalance date."""

    factor_id: str
    security_id: str
    as_of: AsOf
    value: float


def _embargo_delta(text: str) -> timedelta:
    if text.endswith("d"):
        return timedelta(days=int(text[:-1]))
    raise ValueError(f"unsupported embargo {text!r} (expected e.g. '1d')")


class FactorEngine:
    def __init__(self, *, store: DataStore) -> None:
        self._store = store

    def exposures_at(self, factor: FactorDefinition, t: AsOf) -> list[Exposure]:
        """Cross-sectional exposures at rebalance date ``t``.

        MVP item 6: read each declared input via
        ``store.read(..., as_of=t.less_embargo(embargo))``, align on
        ``event_time``, apply the transform pipeline cross-sectionally
        within ``t``. The embargoed ``as_of`` below is the only handle this
        method has to the store — the lookahead-free path is the only path.
        """
        as_of = t.less_embargo(_embargo_delta(factor.pit.embargo))
        raise NotImplementedError(
            f"MVP item 6: factor evaluation at as_of={as_of.ns} for {factor.id!r} "
            "(inputs -> PIT reads -> cross-sectional transform pipeline)"
        )
