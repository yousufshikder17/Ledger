import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from ledger.adapters.context import AdapterContext
from ledger.adapters.cost_default import DefaultCostModelAdapter
from ledger.adapters.manifest import parse_manifest
from ledger.adapters.universe_csv import CsvUniverseAdapter
from ledger.backtest.engine import BacktestEngine, SurvivorshipError
from ledger.backtest.manifest import BacktestManifest
from ledger.factors.definition import load_factor
from ledger.guard.lookahead import IngestMode, LookaheadGuard
from ledger.schema.observation import Observation
from ledger.schema.payloads import BarPayload
from ledger.schema.times import EventTime, KnowledgeTime
from ledger.store.duckdb_store import DuckDBDataStore
from ledger.strategy.definition import ConstructionSpec, StrategyDefinition
from ledger.validity.gate import ValidityGate
from ledger.validity.trials import TrialsLedger

MANIFEST = parse_manifest(
    {
        "adapter": {
            "id": "test",
            "family": "market_data",
            "version": "1",
            "schema_version": "1",
            "config_schema": "config.schema.json",
            "license_tag": "test",
        },
        "pit": {"knowledge_time_basis": "publication", "supports_restatement": False},
    }
)


def make_market(path):
    store = DuckDBDataStore(path)
    start = date(2024, 1, 1)
    rows = []
    for offset in range(45):
        day = start + timedelta(days=offset)
        for index, sid in enumerate("ABCDE"):
            close = 100.0 + index * 10.0 + (index - 2) * offset * 0.2 + offset**2 * index * 0.001
            stamp = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
            rows.append(
                Observation(
                    observation_id=f"bar-{sid}-{day}",
                    data_type="market.bar",
                    run_id="run-data",
                    source_id="test",
                    adapter_id="test",
                    native_entity=sid,
                    security_id=sid,
                    event_time=EventTime.at(stamp),
                    knowledge_time=KnowledgeTime.at(stamp),
                    license_tag="test",
                    payload=BarPayload(
                        open=close,
                        high=close * 1.01,
                        low=close * 0.99,
                        close=close,
                        volume=1_000_000 + index * 100_000,
                    ),
                )
            )
    guard = LookaheadGuard(now=lambda: datetime(2025, 1, 1, tzinfo=UTC))
    validated = [guard.validate(row, manifest=MANIFEST, mode=IngestMode.BACKFILL) for row in rows]
    store.write(validated, run_id="run-data")
    return store


async def make_engine(tmp_path):
    store = make_market(tmp_path / "ledger.duckdb")
    membership = tmp_path / "universe.csv"
    membership.write_text(
        "universe_id,security,added_date,removed_date,knowledge_date\n"
        + "".join(f"u,{sid},2020-01-01,,2019-12-01\n" for sid in "ABCDE"),
        encoding="utf-8",
    )
    context = AdapterContext(
        adapter_id="test",
        run_id="run-test",
        data_dir=Path("."),
        logger=logging.getLogger("test"),
    )
    universe = CsvUniverseAdapter()
    await universe.configure({"membership_csv": str(membership)}, context)
    costs = DefaultCostModelAdapter()
    await costs.configure({"commission_bps": 0.0, "impact_k": 0.0}, context)
    engine = BacktestEngine(
        store=store,
        universe=universe,
        cost_model=costs,
        gate=ValidityGate(trials=TrialsLedger()),
        half_spread_bps=0.0,
    )
    return engine, store


def definitions(tmp_path):
    factor_path = tmp_path / "factor.yaml"
    factor_path.write_text(
        """
factor:
  id: price
  version: 1
  family: custom
inputs:
  - market: market.bar
    field: close
pit:
  embargo: 0d
transform:
  - op: cross_sectional_zscore
""".strip(),
        encoding="utf-8",
    )
    factor = load_factor(factor_path)
    strategy = StrategyDefinition(
        id="strategy",
        version="1",
        factors=("price",),
        combine="equal_weight_zscore",
        construction=ConstructionSpec(type="long_short_quantile", quantiles=5, leverage=1.0),
        universe="u",
        rebalance="weekly",
        costs="costs",
    )
    manifest = BacktestManifest(
        run_id="run-test",
        snapshot_hash="snapshot",
        strategy_id=strategy.id,
        strategy_hash=strategy.content_hash(),
        universe_id=strategy.universe,
        cost_model_id=strategy.costs,
        seed=1,
        code_version="test",
    )
    return factor, strategy, manifest


DATES = [date(2024, 1, day) for day in (10, 17, 24, 31)] + [date(2024, 2, 7)]


@pytest.mark.asyncio
async def test_yaml_and_precomputed_positions_share_one_simulator(tmp_path):
    engine, store = await make_engine(tmp_path)
    factor, strategy, manifest = definitions(tmp_path)
    try:
        yaml_result = await engine.run(
            strategy=strategy,
            manifest=manifest,
            rebalance_dates=DATES,
            factors={"price": factor},
        )
        positions = {day: {"A": -0.5, "E": 0.5} for day in DATES[:-1]}
        external_result = await engine.run(
            strategy=strategy,
            manifest=manifest,
            rebalance_dates=DATES,
            precomputed_positions=positions,
        )
    finally:
        store.close()
    assert len(yaml_result.returns) == 4
    assert yaml_result.returns == pytest.approx(external_result.returns)
    assert yaml_result.positions == external_result.positions
    assert yaml_result.trades == external_result.trades
    assert len(yaml_result.positions) == 8
    assert len(yaml_result.trades) > 2
    assert yaml_result.positions[2].pretrade_weight != yaml_result.positions[2].target_weight
    assert yaml_result.scorecard.bias_guards.no_full_sample_stats is True
    assert external_result.scorecard.bias_guards.no_full_sample_stats is False


@pytest.mark.asyncio
async def test_external_positions_cannot_bypass_pit_universe(tmp_path):
    engine, store = await make_engine(tmp_path)
    _, strategy, manifest = definitions(tmp_path)
    positions = {day: {"MISSING": 0.5, "A": -0.5} for day in DATES[:-1]}
    try:
        with pytest.raises(SurvivorshipError, match="outside"):
            await engine.run(
                strategy=strategy,
                manifest=manifest,
                rebalance_dates=DATES,
                precomputed_positions=positions,
            )
    finally:
        store.close()


@pytest.mark.asyncio
async def test_default_cost_model_rejects_negative_parameters(tmp_path):
    context = AdapterContext(
        adapter_id="test",
        run_id="run-test",
        data_dir=tmp_path,
        logger=logging.getLogger("test"),
    )
    costs = DefaultCostModelAdapter()
    with pytest.raises(ValueError, match="non-negative"):
        await costs.configure({"impact_k": -0.1}, context)
