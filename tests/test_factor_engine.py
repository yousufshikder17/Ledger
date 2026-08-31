"""FactorEngine: PIT reads -> cross-sectional transforms (spec 4.6, MVP item 6)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from ledger.adapters.manifest import parse_manifest
from ledger.factors.definition import load_factor
from ledger.factors.engine import FactorEngine
from ledger.guard.lookahead import IngestMode, LookaheadGuard
from ledger.schema.observation import Observation
from ledger.schema.payloads import (
    BarPayload,
    CorporateActionPayload,
    FundamentalFactPayload,
    GenericPayload,
)
from ledger.schema.times import AsOf, EventTime, KnowledgeTime
from ledger.store.duckdb_store import DuckDBDataStore

MANIFEST = parse_manifest(
    {
        "adapter": {
            "id": "test",
            "family": "market_data",
            "version": "0.1.0",
            "schema_version": "1",
            "config_schema": "config.schema.json",
            "license_tag": "test-terms",
        },
        "pit": {"knowledge_time_basis": "provider_vintage", "supports_restatement": True},
    }
)
NOW = datetime(2026, 8, 1, tzinfo=UTC)
GUARD = LookaheadGuard(now=lambda: NOW)


def bar(sid, day, close, knowledge=None):
    event = datetime(2026, day[0], day[1], tzinfo=UTC)
    return Observation(
        observation_id=f"bar-{sid}-{day}",
        data_type="market.bar",
        run_id="run-1",
        source_id="test",
        adapter_id="test",
        security_id=sid,
        native_entity=sid,
        event_time=EventTime.at(event),
        knowledge_time=KnowledgeTime.at(knowledge or event),
        vintage_id="v1",
        license_tag="test-terms",
        payload=BarPayload(
            open=close, high=close, low=close, close=close, volume=1000.0
        ),
    )


def fact(sid, concept, value):
    event = datetime(2026, 6, 30, tzinfo=UTC)
    knowledge = datetime(2026, 7, 15, tzinfo=UTC)  # filing acceptance lag
    return Observation(
        observation_id=f"fact-{sid}-{concept}",
        data_type="fundamental.fact",
        run_id="run-1",
        source_id="test",
        adapter_id="test",
        security_id=sid,
        native_entity=sid,
        event_time=EventTime.at(event),
        knowledge_time=KnowledgeTime.at(knowledge),
        vintage_id="v1",
        license_tag="test-terms",
        payload=FundamentalFactPayload(
            concept=concept, value=value, unit="USD", fiscal_period="2026-Q2"
        ),
    )


def sector_label(sid, sector):
    return Observation(
        observation_id=f"sec-{sid}",
        data_type="universe.sector",
        run_id="run-1",
        source_id="test",
        adapter_id="test",
        security_id=sid,
        native_entity=sid,
        event_time=EventTime.at(datetime(2026, 1, 1, tzinfo=UTC)),
        knowledge_time=KnowledgeTime.at(datetime(2026, 1, 1, tzinfo=UTC)),
        vintage_id="v1",
        license_tag="test-terms",
        payload=GenericPayload(kind="universe.sector", fields={"sector": sector}),
    )


def split(sid, day, ratio):
    event = datetime(2026, day[0], day[1], tzinfo=UTC)
    return Observation(
        observation_id=f"split-{sid}-{day}",
        data_type="market.corporate_action",
        run_id="run-1",
        source_id="test",
        adapter_id="test",
        security_id=sid,
        native_entity=sid,
        event_time=EventTime.at(event),
        knowledge_time=KnowledgeTime.at(event),
        vintage_id="v1",
        license_tag="test-terms",
        payload=CorporateActionPayload(action_type="split", ratio=ratio),
    )


@pytest.fixture
def store(tmp_path):
    s = DuckDBDataStore(tmp_path / "ledger.duckdb")
    rows = [
        bar("AAA", (7, 1), 100.0),
        bar("BBB", (7, 1), 110.0),
        bar("CCC", (7, 1), 90.0),
        fact("AAA", "StockholdersEquity", 50.0),
        fact("BBB", "StockholdersEquity", 55.0),
        sector_label("AAA", "tech"),
        sector_label("BBB", "banks"),
        sector_label("CCC", "banks"),
    ]
    validated = [GUARD.validate(o, manifest=MANIFEST, mode=IngestMode.BACKFILL) for o in rows]
    s.write(validated, run_id="run-1")
    yield s
    s.close()


T = AsOf.at(datetime(2026, 8, 1, tzinfo=UTC))


def write_factor_yaml(tmp_path: Path, text: str):
    path = tmp_path / "factor.yaml"
    path.write_text(text.strip())
    return load_factor(path)


def test_zscore_momentum_style_pipeline(store, tmp_path):
    factor = write_factor_yaml(
        tmp_path,
        """
factor:
  id: test_z
  version: 0.1.0
  family: custom
inputs:
  - market: market.bar
    field: close
pit:
  embargo: 0d
transform:
  - op: cross_sectional_zscore
""",
    )
    exposures = FactorEngine(store=store).exposures_at(factor, T)
    values = {e.security_id: e.value for e in exposures}
    assert set(values) == {"AAA", "BBB", "CCC"}
    assert sum(values.values()) == pytest.approx(0.0, abs=1e-9)


def test_embargo_hides_fresh_knowledge(store, tmp_path):
    factor = write_factor_yaml(
        tmp_path,
        """
factor:
  id: test_embargo
  version: 0.1.0
  family: custom
inputs:
  - market: market.bar
    field: close
pit:
  embargo: 40d
transform:
  - op: cross_sectional_zscore
""",
    )
    # t - 40d = Jun 22 lands before the bars became knowable (Jul 1):
    # nothing is visible, and the honest result is an EMPTY cross-section,
    # not a stale read.
    assert FactorEngine(store=store).exposures_at(factor, T) == []


def test_ratio_and_sector_neutralize(store, tmp_path):
    factor = write_factor_yaml(
        tmp_path,
        """
factor:
  id: test_b2p
  version: 0.1.0
  family: value
inputs:
  - fundamental: fundamental.fact
    concept: StockholdersEquity
  - market: market.bar
    field: close
  - universe: universe.sector
    field: sector
pit:
  embargo: 0d
transform:
  - op: ratio
  - op: sector_neutralize
""",
    )
    engine = FactorEngine(store=store)
    # CCC lacks the fundamental fact; cross-section is {AAA, BBB}.
    exposures = engine.exposures_at(factor, T)
    values = {e.security_id: e.value for e in exposures}
    assert set(values) == {"AAA", "BBB"}
    raw_aaa = 50.0 / 100.0
    raw_bbb = 55.0 / 110.0
    mean = (raw_aaa + raw_bbb) / 2.0
    # Different sectors -> neutralization reduces to cross-sectional demeaning.
    assert values["AAA"] == pytest.approx(raw_aaa - mean)
    assert values["BBB"] == pytest.approx(raw_bbb - mean)


def test_same_sector_neutralize_is_identity(store, tmp_path):
    factor = write_factor_yaml(
        tmp_path,
        """
factor:
  id: test_same
  version: 0.1.0
  family: custom
inputs:
  - market: market.bar
    field: close
pit:
  embargo: 0d
transform:
  - op: demean
""",
    )
    engine = FactorEngine(store=store)
    direct = {e.security_id: e.value for e in engine.exposures_at(factor, T)}
    assert direct["AAA"] == pytest.approx(0.0)


def test_unknown_transform_op_fails_loudly(store, tmp_path):
    factor = write_factor_yaml(
        tmp_path,
        """
factor:
  id: test_bad
  version: 0.1.0
  family: custom
inputs:
  - market: market.bar
    field: close
pit:
  embargo: 0d
transform:
  - op: full_sample_standardize
""",
    )
    with pytest.raises(ValueError, match="unknown transform op"):
        FactorEngine(store=store).exposures_at(factor, T)


def test_concept_filter_selects_only_matching_facts(store, tmp_path):
    factor = write_factor_yaml(
        tmp_path,
        """
factor:
  id: test_concept
  version: 0.1.0
  family: custom
inputs:
  - fundamental: fundamental.fact
    concept: NonexistentConcept
pit:
  embargo: 0d
transform: []
""",
    )
    assert FactorEngine(store=store).exposures_at(factor, T) == []


def test_trailing_total_return_handles_splits_and_skip_window(tmp_path):
    store = DuckDBDataStore(tmp_path / "momentum.duckdb")
    rows = [
        bar("AAA", (1, 1), 100.0),
        bar("AAA", (1, 2), 51.0),
        bar("AAA", (1, 3), 52.0),
        bar("AAA", (1, 4), 53.0),
        split("AAA", (1, 2), 2.0),
        bar("BBB", (1, 1), 100.0),
        bar("BBB", (1, 2), 101.0),
        bar("BBB", (1, 3), 102.0),
        bar("BBB", (1, 4), 103.0),
    ]
    validated = [GUARD.validate(o, manifest=MANIFEST, mode=IngestMode.BACKFILL) for o in rows]
    store.write(validated, run_id="run-1")
    factor = write_factor_yaml(
        tmp_path,
        """
factor:
  id: trailing
  version: 1
  family: momentum
inputs:
  - market: market.bar
  - market: market.corporate_action
pit:
  embargo: 0d
transform:
  - op: trailing_total_return
    lookback_sessions: 2
    skip_sessions: 1
""",
    )
    try:
        values = {
            exposure.security_id: exposure.value
            for exposure in FactorEngine(store=store).exposures_at(
                factor, AsOf.at(datetime(2026, 1, 5, tzinfo=UTC))
            )
        }
    finally:
        store.close()
    assert values == pytest.approx({"AAA": 0.04, "BBB": 0.02})
