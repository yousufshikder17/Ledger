"""Bias-controlled backtest engine (spec §6).

The bias controls are *in the engine*, not in the docs:

- ``as_of`` threading (§6.1): at rebalance date ``t`` positions are computed
  with ``as_of = t − embargo``; trades fill at next-bar prices. No code path
  lets a ``t``-dated decision read ``t``-dated or later closes — every store
  call requires an :class:`~ledger.schema.times.AsOf`.
- Survivorship (§6.3): the tradable universe at ``t`` is
  ``UniverseAdapter.members_as_of(t)`` including later-delisted names; a
  current-constituents list applied to history is a **hard error**; delisted
  holdings take their delisting return instead of vanishing.
- Costs (§6.4): every fill passes through the ``CostModelAdapter``; a
  costs-off run is labeled gross/illustrative on the scorecard.
- Walk-forward (§6.5) is the default mode; the splitter below is the shared,
  tested primitive.

The full simulation loop is MVP item 7. The engine's public output is
``ScoredResult`` only — raw results never leave this module (spec §7.4).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ledger.adapters.base import CostModelAdapter, UniverseAdapter
from ledger.backtest.manifest import BacktestManifest
from ledger.backtest.result import ScoredResult
from ledger.store.interface import DataStore
from ledger.strategy.definition import StrategyDefinition, WalkForwardSpec
from ledger.validity.gate import ValidityGate

__all__ = ["BacktestEngine", "SurvivorshipError", "WalkForwardSplit", "walk_forward_splits"]


class SurvivorshipError(RuntimeError):
    """Raised — not warned — when a backtest is pointed at a
    current-constituents universe applied to history (spec §6.3 rule 1)."""


@dataclass(frozen=True, kw_only=True, slots=True)
class WalkForwardSplit:
    """Half-open index ranges into the rebalance timeline: parameters fit on
    ``train``, evaluated only on the immediately following ``test`` (§6.5)."""

    fold: int
    train_start: int
    train_end: int  # == test_start
    test_end: int


def walk_forward_splits(
    n_periods: int, *, train: int, test: int, step: int
) -> list[WalkForwardSplit]:
    """Rolling train/test windows over ``n_periods`` rebalance points.

    Windows are anchored at the start, roll forward by ``step``, and only
    complete test windows count — a partial trailing fold would overweight
    recent noise.
    """
    if min(train, test, step) <= 0:
        raise ValueError("train, test, and step must all be positive")
    splits: list[WalkForwardSplit] = []
    fold = 0
    start = 0
    while start + train + test <= n_periods:
        splits.append(
            WalkForwardSplit(
                fold=fold,
                train_start=start,
                train_end=start + train,
                test_end=start + train + test,
            )
        )
        fold += 1
        start += step
    return splits


class BacktestEngine:
    """Turns a strategy into an honest ``ScoredResult`` (spec §6).

    Deterministic by construction (spec §6.6): the run binds a snapshot
    hash, strategy hash, universe, cost model, and seed; same inputs →
    identical result and scorecard on any machine.
    """

    def __init__(
        self,
        *,
        store: DataStore,
        universe: UniverseAdapter,
        cost_model: CostModelAdapter,
        gate: ValidityGate,
    ) -> None:
        self._store = store
        self._universe = universe
        self._cost_model = cost_model
        self._gate = gate

    def run(
        self,
        *,
        strategy: StrategyDefinition,
        manifest: BacktestManifest,
        rebalance_dates: Sequence[object] = (),
    ) -> ScoredResult:
        """Execute the walk-forward simulation and return the scored result.

        MVP item 7: signal→exposure→position per rebalance ``t`` at
        ``as_of = t − embargo``, next-bar fills, PIT universe with delisting
        returns, per-fill costs, folds per :func:`walk_forward_splits`, then
        ``self._gate.score(...)`` — the **only** exit path (spec §7.4).
        """
        raise NotImplementedError(
            "MVP item 7: simulation loop. Bias-control skeleton is in place: "
            "as_of-scoped store reads (no unscoped read exists), members_as_of "
            "universe (SurvivorshipError on current-constituents lists), "
            "CostModelAdapter per fill, walk_forward_splits() folds, and the "
            "ValidityGate as the sole result constructor."
        )

    @staticmethod
    def splits_for(spec: WalkForwardSpec, n_periods: int) -> list[WalkForwardSplit]:
        """Monthly-rebalance convenience mapping of a strategy's
        ``walk_forward`` block onto the rebalance timeline."""
        return walk_forward_splits(
            n_periods,
            train=spec.train_months,
            test=spec.test_months,
            step=spec.step_months,
        )
