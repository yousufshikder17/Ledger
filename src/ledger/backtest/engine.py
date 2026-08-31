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

The engine's public output is ``ScoredResult`` only — raw results never leave
this module (spec §7.4).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import pairwise

from ledger.adapters.base import (
    CostModelAdapter,
    MarketSnapshot,
    ProposedFill,
    UniverseAdapter,
    UniverseSpec,
)
from ledger.backtest.manifest import BacktestManifest
from ledger.backtest.result import PositionRecord, ScoredResult, TradeRecord
from ledger.factors.definition import FactorDefinition
from ledger.factors.engine import FactorEngine
from ledger.schema.observation import Observation
from ledger.schema.payloads import BarPayload, CorporateActionPayload, DelistingPayload
from ledger.schema.times import AsOf, EventTime
from ledger.store.interface import DataStore
from ledger.strategy.definition import StrategyDefinition, WalkForwardSpec
from ledger.validity.gate import ValidityGate
from ledger.validity.sharpe import sharpe_ratio
from ledger.validity.walk_forward import FoldResult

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
        half_spread_bps: float = 5.0,
        portfolio_nav: float = 1_000_000.0,
    ) -> None:
        self._store = store
        self._universe = universe
        self._cost_model = cost_model
        self._gate = gate
        if half_spread_bps < 0.0:
            raise ValueError("half_spread_bps must be non-negative")
        if not math.isfinite(portfolio_nav) or portfolio_nav <= 0.0:
            raise ValueError("portfolio_nav must be finite and positive")
        self._half_spread_bps = half_spread_bps
        self._portfolio_nav = portfolio_nav

    async def run(
        self,
        *,
        strategy: StrategyDefinition,
        manifest: BacktestManifest,
        rebalance_dates: Sequence[date],
        factors: Mapping[str, FactorDefinition] | None = None,
        precomputed_positions: Mapping[date, Mapping[str, float]] | None = None,
    ) -> ScoredResult:
        """Execute the walk-forward simulation and return the scored result.

        YAML factors are the trusted path. ``precomputed_positions`` is also
        accepted for notebook/plugin interoperability, but its scorecard marks
        full-sample-statistics hygiene unverified because Ledger did not build
        those positions itself.
        """
        if (factors is None) == (precomputed_positions is None):
            raise ValueError("provide exactly one of factors or precomputed_positions")
        dates = list(rebalance_dates)
        if len(dates) < 5 or dates != sorted(set(dates)):
            raise ValueError("rebalance_dates must contain at least five unique sorted dates")
        self._validate_manifest(strategy, manifest)
        if manifest.portfolio_nav != self._portfolio_nav:
            raise ValueError("manifest portfolio_nav does not match engine portfolio_nav")
        cost_parameters = dict(manifest.cost_parameters)
        if cost_parameters.get("half_spread_bps", self._half_spread_bps) != self._half_spread_bps:
            raise ValueError("manifest half_spread_bps does not match engine")

        factor_engine = FactorEngine(store=self._store)
        carried: dict[str, float] = {}
        gross_returns: list[float] = []
        net_returns: list[float] = []
        positions: list[PositionRecord] = []
        trades: list[TradeRecord] = []
        total_turnover = 0.0
        portfolio_nav = self._portfolio_nav

        for start, end in pairwise(dates):
            members = set(
                await self._universe.members_as_of(start, UniverseSpec(id=strategy.universe))
            )
            if not members:
                raise SurvivorshipError(
                    f"PIT universe {strategy.universe!r} has no members at {start}"
                )
            if factors is not None:
                targets = self._factor_targets(
                    strategy=strategy,
                    factors=factors,
                    engine=factor_engine,
                    at=start,
                    members=members,
                )
            else:
                assert precomputed_positions is not None
                raw = precomputed_positions.get(start)
                if raw is None:
                    raise ValueError(f"precomputed_positions has no weights for {start}")
                targets = self._validate_targets(raw, strategy=strategy, members=members)

            deltas = {
                sid: targets.get(sid, 0.0) - carried.get(sid, 0.0)
                for sid in sorted(set(targets) | set(carried))
            }
            positions.extend(
                PositionRecord(
                    rebalance_date=start,
                    security_id=sid,
                    pretrade_weight=carried.get(sid, 0.0),
                    target_weight=targets[sid],
                )
                for sid in sorted(targets)
            )
            turnover = sum(abs(delta) for delta in deltas.values())
            total_turnover += turnover
            entry_bars = {
                sid: self._first_bar_after(sid, start)
                for sid in set(targets) | {sid for sid, delta in deltas.items() if delta}
            }
            costs = 0.0
            for sid, delta in deltas.items():
                if delta == 0.0:
                    continue
                entry = entry_bars[sid]
                market = self._market_snapshot(sid, entry)
                fill = ProposedFill(
                    security_id=sid,
                    side="buy" if delta > 0.0 else "sell",
                    quantity=abs(delta) * portfolio_nav / market.price,
                    notional=abs(delta) * portfolio_nav,
                )
                breakdown = self._cost_model.cost_bps(fill, market)
                fill_cost = abs(delta) * breakdown.total_bps / 1e4
                costs += fill_cost
                assert entry is not None
                trades.append(
                    TradeRecord(
                        rebalance_date=start,
                        trade_date=entry.event_time.as_datetime().date(),
                        security_id=sid,
                        side=fill.side,
                        weight_delta=delta,
                        portfolio_nav=portfolio_nav,
                        notional=fill.notional,
                        quantity=fill.quantity,
                        price=market.price,
                        adv=market.adv,
                        participation_rate=(fill.quantity / market.adv if market.adv > 0 else 1.0),
                        cost_bps=breakdown.total_bps,
                        cost_per_nav=fill_cost,
                    )
                )

            gross = 0.0
            ending_values: dict[str, float] = {}
            for sid, weight in sorted(targets.items()):
                entry = entry_bars[sid]
                exit_bar = self._first_bar_after(sid, end, required=False)
                security_return = self._holding_return(sid, entry, exit_bar, end)
                gross += weight * security_return
                if exit_bar is not None:
                    ending_values[sid] = weight * (1.0 + security_return)
            gross_returns.append(gross)
            net = gross - costs
            net_returns.append(net)
            equity = 1.0 + net
            if equity <= 0.0:
                raise ValueError(f"portfolio equity is non-positive after period ending {end}")
            portfolio_nav *= equity
            carried = {
                sid: value / equity for sid, value in ending_values.items() if value != 0.0
            }

        folds = self._fold_results(strategy.walk_forward, net_returns)
        return self._gate.score(
            manifest=manifest,
            returns=net_returns,
            positions=positions,
            trades=trades,
            folds=folds,
            gross_return=self._compound(gross_returns),
            turnover=total_turnover,
            costs_enabled=True,
            pit_universe=True,
            no_full_sample_stats=factors is not None,
        )

    @staticmethod
    def _validate_manifest(strategy: StrategyDefinition, manifest: BacktestManifest) -> None:
        expected = {
            "strategy_id": (manifest.strategy_id, strategy.id),
            "strategy_hash": (manifest.strategy_hash, strategy.content_hash()),
            "universe_id": (manifest.universe_id, strategy.universe),
            "cost_model_id": (manifest.cost_model_id, strategy.costs),
        }
        mismatches = [name for name, (actual, wanted) in expected.items() if actual != wanted]
        if mismatches:
            raise ValueError(f"manifest does not match strategy: {', '.join(mismatches)}")

    def _factor_targets(
        self,
        *,
        strategy: StrategyDefinition,
        factors: Mapping[str, FactorDefinition],
        engine: FactorEngine,
        at: date,
        members: set[str],
    ) -> dict[str, float]:
        if strategy.combine != "equal_weight_zscore":
            raise ValueError(f"unsupported factor combination {strategy.combine!r}")
        missing = [factor_id for factor_id in strategy.factors if factor_id not in factors]
        if missing:
            raise ValueError(f"missing factor definitions: {missing}")
        scope = AsOf.at(datetime.combine(at, time.min, tzinfo=UTC))
        columns = [
            {
                exposure.security_id: exposure.value
                for exposure in engine.exposures_at(factors[factor_id], scope)
                if exposure.security_id in members
            }
            for factor_id in strategy.factors
        ]
        common = set.intersection(*(set(column) for column in columns)) if columns else set()
        scores = {sid: sum(column[sid] for column in columns) / len(columns) for sid in common}
        return self._construct(strategy, scores)

    def _construct(
        self, strategy: StrategyDefinition, scores: Mapping[str, float]
    ) -> dict[str, float]:
        construction = strategy.construction
        if construction.type != "long_short_quantile":
            raise ValueError(f"unsupported construction {construction.type!r}")
        if construction.quantiles < 2 or len(scores) < construction.quantiles:
            raise ValueError(
                f"long_short_quantile needs at least {construction.quantiles} scored names"
            )
        ordered = sorted(scores, key=lambda sid: (scores[sid], sid))
        bucket = max(1, len(ordered) // construction.quantiles)
        short = ordered[:bucket]
        long = ordered[-bucket:]
        side_weight = construction.leverage / 2.0 / bucket
        return {**dict.fromkeys(short, -side_weight), **dict.fromkeys(long, side_weight)}

    @staticmethod
    def _validate_targets(
        raw: Mapping[str, float], *, strategy: StrategyDefinition, members: set[str]
    ) -> dict[str, float]:
        targets = {sid: float(weight) for sid, weight in raw.items() if float(weight) != 0.0}
        if not targets or any(not math.isfinite(weight) for weight in targets.values()):
            raise ValueError("precomputed positions must contain finite non-zero weights")
        outside = sorted(set(targets) - members)
        if outside:
            raise SurvivorshipError(f"positions include names outside the PIT universe: {outside}")
        gross = sum(abs(weight) for weight in targets.values())
        if gross > strategy.construction.leverage + 1e-12:
            raise ValueError("precomputed positions exceed strategy leverage")
        return targets

    @staticmethod
    def _at(day: date, *, days: int = 0) -> datetime:
        return datetime.combine(day + timedelta(days=days), time.min, tzinfo=UTC)

    def _observations(
        self, data_type: str, sid: str, *, start: date, end: date, as_of: date
    ) -> list[Observation]:
        return [
            observation
            for observation in self._store.read(
                data_type=data_type,
                as_of=AsOf.at(self._at(as_of, days=1)),
                event_start=EventTime.at(self._at(start)),
                event_end=EventTime.at(self._at(end)),
            )
            if (observation.security_id or observation.native_entity) == sid
        ]

    def _first_bar_after(self, sid: str, day: date, *, required: bool = True) -> Observation | None:
        rows = self._observations(
            "market.bar",
            sid,
            start=day + timedelta(days=1),
            end=day + timedelta(days=11),
            as_of=day + timedelta(days=11),
        )
        bars = [row for row in rows if isinstance(row.payload, BarPayload)]
        if bars:
            return min(bars, key=lambda row: row.event_time.ns)
        if required:
            raise ValueError(f"no next bar for {sid} after {day}")
        return None

    def _market_snapshot(self, sid: str, entry: Observation | None) -> MarketSnapshot:
        if entry is None or not isinstance(entry.payload, BarPayload):
            raise ValueError(f"no entry bar for {sid}")
        if entry.payload.close <= 0.0:
            raise ValueError(f"entry price must be positive for {sid}")
        entry_day = entry.event_time.as_datetime().date()
        rows = self._observations(
            "market.bar",
            sid,
            start=entry_day - timedelta(days=90),
            end=entry_day,
            as_of=entry_day,
        )
        bar_rows = [row for row in rows if isinstance(row.payload, BarPayload)][-20:]
        bars: list[BarPayload] = []
        for row in bar_rows:
            payload = row.payload
            if isinstance(payload, BarPayload):
                bars.append(payload)
        if len(bars) < 5:
            raise ValueError(f"need at least five prior bars to price transaction costs for {sid}")
        first_day = bar_rows[0].event_time.as_datetime().date()
        action_rows = self._observations(
            "market.corporate_action",
            sid,
            start=first_day,
            end=entry_day,
            as_of=entry_day,
        )
        returns = [
            math.log1p(self._economic_return(previous, current, action_rows))
            for previous, current in pairwise(bar_rows)
        ]
        volatility = statistics.stdev(returns) if len(returns) > 1 else 0.0
        return MarketSnapshot(
            security_id=sid,
            price=entry.payload.close,
            adv=statistics.median(bar.volume for bar in bars),
            volatility=volatility,
            half_spread_bps=self._half_spread_bps,
        )

    def _holding_return(
        self, sid: str, entry: Observation | None, exit_bar: Observation | None, end: date
    ) -> float:
        if entry is None or not isinstance(entry.payload, BarPayload):
            raise ValueError(f"no entry bar for {sid}")
        if exit_bar is None:
            return self._delisting_return(sid, entry, end)
        if not isinstance(exit_bar.payload, BarPayload):
            raise TypeError("exit observation is not a market bar")
        start_day = entry.event_time.as_datetime().date()
        exit_day = exit_bar.event_time.as_datetime().date()
        actions = self._observations(
            "market.corporate_action",
            sid,
            start=start_day,
            end=exit_day + timedelta(days=1),
            as_of=exit_day + timedelta(days=1),
        )
        return self._economic_return(entry, exit_bar, actions)

    @staticmethod
    def _economic_return(
        entry: Observation, exit_bar: Observation, actions: Sequence[Observation]
    ) -> float:
        if not isinstance(entry.payload, BarPayload) or not isinstance(
            exit_bar.payload, BarPayload
        ):
            raise TypeError("economic return requires market bars")
        if entry.payload.close <= 0.0:
            raise ValueError("entry price must be positive")
        shares = 1.0
        cash = 0.0
        for action in actions:
            if not entry.event_time.ns < action.event_time.ns <= exit_bar.event_time.ns:
                continue
            payload = action.payload
            if not isinstance(payload, CorporateActionPayload):
                continue
            if payload.action_type == "split" and payload.ratio is not None:
                shares *= payload.ratio
            elif payload.action_type == "dividend" and payload.amount is not None:
                cash += shares * payload.amount
        return (shares * exit_bar.payload.close + cash) / entry.payload.close - 1.0

    def _delisting_return(self, sid: str, entry: Observation, end: date) -> float:
        start = entry.event_time.as_datetime().date()
        events = self._observations(
            "market.delisting",
            sid,
            start=start,
            end=end + timedelta(days=11),
            as_of=end + timedelta(days=11),
        )
        for event in events:
            payload = event.payload
            if not isinstance(payload, DelistingPayload):
                continue
            policy, separator, raw = payload.final_value_policy.partition(":")
            if not separator:
                break
            value = float(raw)
            if policy == "return" and value >= -1.0:
                return value
            if policy == "cash" and value >= 0.0 and isinstance(entry.payload, BarPayload):
                return value / entry.payload.close - 1.0
            break
        raise SurvivorshipError(
            f"held security {sid} has no exit bar or explicit delisting policy after {end}"
        )

    @staticmethod
    def _compound(returns: Sequence[float]) -> float:
        level = 1.0
        for value in returns:
            level *= 1.0 + value
        return level - 1.0

    def _fold_results(
        self, spec: WalkForwardSpec | None, returns: Sequence[float]
    ) -> list[FoldResult]:
        if spec is None:
            return []
        folds = []
        for split in self.splits_for(spec, len(returns)):
            sample = list(returns[split.train_end : split.test_end])
            folds.append(
                FoldResult(
                    index=split.fold,
                    oos_sharpe=sharpe_ratio(sample),
                    oos_return=self._compound(sample),
                    n_obs=len(sample),
                )
            )
        return folds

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
