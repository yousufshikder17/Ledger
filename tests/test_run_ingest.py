"""Ingestion runner: adapter -> guard -> store assembly (spec 2.2)."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from ledger.adapters.base import Adapter
from ledger.adapters.context import AdapterContext
from ledger.adapters.manifest import parse_manifest
from ledger.guard.lookahead import LookaheadViolation
from ledger.run.ingest import (
    AdapterSpec,
    EnvSecrets,
    IngestConfig,
    IngestError,
    load_ingest_config,
    run_ingest,
)
from ledger.schema.observation import Observation
from ledger.schema.payloads import MacroSeriesPayload
from ledger.schema.times import EventTime, KnowledgeTime
from ledger.store.duckdb_store import DuckDBDataStore

NOW = datetime(2026, 8, 1, tzinfo=UTC)


def make_observation(obs_id, event, knowledge, value):
    return Observation(
        observation_id=obs_id,
        data_type="macro.series",
        run_id="run-test",
        source_id="test",
        adapter_id="test",
        security_id="MACRO-UNRATE",
        native_entity="UNRATE",
        event_time=EventTime.at(event),
        knowledge_time=KnowledgeTime.at(knowledge),
        vintage_id="v1",
        license_tag="test-terms",
        payload=MacroSeriesPayload(value=value, unit="percent", reference_period="2026-07"),
    )


class FakeAdapter(Adapter):
    """Yields honest historical rows; configurable via the config dict."""

    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self.configured_with: dict | None = None

    async def configure(self, config, ctx):
        self._ctx = ctx
        self.configured_with = dict(config)

    async def _rows(self):
        yield make_observation(
            "ing-1", datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 2, tzinfo=UTC), 4.2
        )
        yield make_observation(
            "ing-2", datetime(2026, 7, 8, tzinfo=UTC), datetime(2026, 7, 9, tzinfo=UTC), 4.1
        )

    async def backfill(self, window):
        async for row in self._rows():
            yield row

    async def poll(self):
        async for row in self._rows():
            yield row

    def capabilities(self):
        raise NotImplementedError


class LyingAdapter(FakeAdapter):
    """Stamps a historical row as knowable-now - the guard must reject it."""

    async def _rows(self):
        yield make_observation("lie-1", datetime(2020, 1, 1, tzinfo=UTC), NOW, 99.0)


REGISTRY = {"fake": FakeAdapter, "liar": LyingAdapter}

MANIFEST = parse_manifest(
    {
        "adapter": {
            "id": "fake",
            "family": "macro",
            "version": "0.1.0",
            "schema_version": "1",
            "config_schema": "config.schema.json",
            "license_tag": "test-terms",
        },
        "pit": {"knowledge_time_basis": "provider_vintage", "supports_restatement": True},
    }
)
MANIFESTS = {"fake": MANIFEST, "liar": MANIFEST}


def _run(tmp_path, cfg, **kwargs):
    kwargs.setdefault("registry", REGISTRY)
    kwargs.setdefault("manifests", MANIFESTS)
    store = DuckDBDataStore(tmp_path / "ledger.duckdb")
    try:
        return asyncio.run(run_ingest(cfg, store=store, now=NOW, **kwargs))
    finally:
        store.close()


def backfill_cfg(name="fake"):
    return IngestConfig(
        store_path=Path("unused"),
        adapters=[
            AdapterSpec(
                name=name,
                mode="backfill",
                window_start=datetime(2019, 1, 1, tzinfo=UTC),
                window_end=datetime(2026, 8, 1, tzinfo=UTC),
            )
        ],
    )


def test_run_ingest_writes_validated_rows(tmp_path):
    results = _run(tmp_path, backfill_cfg())
    assert len(results) == 1
    assert results[0].receipt.rows_written == 2
    assert results[0].mode == "backfill"


def test_rerun_is_idempotent(tmp_path):
    first = _run(tmp_path, backfill_cfg())
    second = _run(tmp_path, backfill_cfg())
    assert first[0].receipt.rows_written == 2
    assert second[0].receipt.rows_written == 0
    assert second[0].receipt.rows_skipped == 2


def test_backfill_now_stamp_is_rejected_not_stored(tmp_path):
    with pytest.raises(LookaheadViolation):
        _run(tmp_path, backfill_cfg("liar"))


def test_config_passes_through_to_adapter(tmp_path):
    holder: list[FakeAdapter] = []

    class SpyAdapter(FakeAdapter):
        async def configure(self, config, ctx):
            await super().configure(config, ctx)
            holder.append(self)

    cfg = IngestConfig(
        store_path=tmp_path / "x.duckdb",
        adapters=[AdapterSpec(name="fake", mode="poll", config={"series": ["UNRATE"]})],
    )
    _run(tmp_path, cfg, registry={"fake": SpyAdapter})
    assert holder[0].configured_with == {"series": ["UNRATE"]}


def test_unknown_adapter_is_a_config_error(tmp_path):
    with pytest.raises(IngestError, match="nope"):
        _run(tmp_path, IngestConfig(store_path=tmp_path / "x.duckdb",
                                    adapters=[AdapterSpec(name="nope")]))


def test_load_ingest_config_parses_research_toml(tmp_path: Path):
    research_toml = """
[ingest]
store_path = "data/ledger.duckdb"

[[ingest.adapters]]
name = "fred"
mode = "backfill"
window_start = 2020-01-01T00:00:00Z
window_end = 2026-01-01T00:00:00Z

[ingest.adapters.config]
series = ["UNRATE"]
"""
    path = tmp_path / "research.toml"
    path.write_text(research_toml.strip())
    cfg = load_ingest_config(path)
    assert cfg.store_path == Path("data/ledger.duckdb")
    (spec,) = cfg.adapters
    assert spec.name == "fred"
    assert spec.mode == "backfill"
    assert spec.window_start.tzinfo is not None
    assert spec.config == {"series": ["UNRATE"]}


def test_load_ingest_config_requires_ingest_section(tmp_path: Path):
    path = tmp_path / "research.toml"
    path.write_text("[other]\nkey = 1\n")
    with pytest.raises(IngestError, match="ingest"):
        load_ingest_config(path)


def test_env_secrets_prefix_lookup(monkeypatch):
    monkeypatch.setenv("LEDGER_SECRET_FRED_API_KEY", "abc123")
    assert EnvSecrets().get("fred_api_key") == "abc123"
