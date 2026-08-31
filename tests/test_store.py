"""DuckDB bitemporal store: PIT reads, append-only vintages (spec §4.8)."""

from datetime import UTC, datetime

import pytest

pytest.importorskip("duckdb")

from ledger.adapters.manifest import parse_manifest
from ledger.guard.lookahead import IngestMode, LookaheadGuard
from ledger.schema.observation import Observation
from ledger.schema.payloads import MacroSeriesPayload
from ledger.schema.times import AsOf, EventTime, KnowledgeTime
from ledger.store.duckdb_store import DuckDBDataStore
from ledger.store.interface import StoreError

MANIFEST = parse_manifest(
    {
        "adapter": {
            "id": "fred",
            "family": "macro",
            "version": "0.1.0",
            "schema_version": "1",
            "config_schema": "config.schema.json",
            "license_tag": "fred-terms",
        },
        "pit": {"knowledge_time_basis": "provider_vintage", "supports_restatement": True},
    }
)


def make_observation(obs_id, knowledge, vintage, value):
    return Observation(
        observation_id=obs_id,
        data_type="macro.series",
        run_id="run-1",
        source_id="fred",
        adapter_id="fred",
        security_id="MACRO-UNRATE",
        native_entity="UNRATE",
        event_time=EventTime.at(datetime(2026, 3, 31, tzinfo=UTC)),
        knowledge_time=KnowledgeTime.at(knowledge),
        vintage_id=vintage,
        license_tag="fred-terms",
        payload=MacroSeriesPayload(value=value, unit="percent", reference_period="2026-03"),
    )


@pytest.fixture
def store(tmp_path):
    s = DuckDBDataStore(tmp_path / "ledger.duckdb")
    yield s
    s.close()


def validated(*observations):
    guard = LookaheadGuard(now=lambda: datetime(2026, 7, 1, tzinfo=UTC))
    return [guard.validate(o, manifest=MANIFEST, mode=IngestMode.BACKFILL) for o in observations]


FIRST = make_observation("obs-v1", datetime(2026, 4, 3, tzinfo=UTC), "alfred-1", 4.2)
REVISED = make_observation("obs-v2", datetime(2026, 5, 8, tzinfo=UTC), "alfred-2", 4.0)


def test_store_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "ledger.duckdb"
    database = DuckDBDataStore(path)
    try:
        database.write([], run_id="run-empty")
    finally:
        database.close()
    assert path.is_file()


def test_vintage_correct_as_of_reads(store):
    store.write(validated(FIRST, REVISED), run_id="run-1")

    # Between first release and revision: the first-release value.
    seen = list(
        store.read(data_type="macro.series", as_of=AsOf.at(datetime(2026, 4, 15, tzinfo=UTC)))
    )
    assert len(seen) == 1
    assert seen[0].payload.value == 4.2

    # After the revision: the revised vintage wins.
    seen = list(
        store.read(data_type="macro.series", as_of=AsOf.at(datetime(2026, 6, 1, tzinfo=UTC)))
    )
    assert len(seen) == 1
    assert seen[0].payload.value == 4.0
    assert seen[0].vintage_id == "alfred-2"

    # Before anything was knowable: nothing is visible.
    seen = list(
        store.read(data_type="macro.series", as_of=AsOf.at(datetime(2026, 4, 1, tzinfo=UTC)))
    )
    assert seen == []


def test_write_is_idempotent(store):
    store.write(validated(FIRST), run_id="run-1")
    receipt = store.write(validated(FIRST), run_id="run-2")  # re-pull same window
    assert receipt.rows_written == 0
    assert receipt.rows_skipped == 1


def test_in_place_update_is_rejected(store):
    store.write(validated(FIRST), run_id="run-1")
    overwrite = make_observation("obs-v1b", datetime(2026, 4, 4, tzinfo=UTC), "alfred-1", 9.9)
    with pytest.raises(StoreError, match="in-place update"):
        store.write(validated(overwrite), run_id="run-1")


def test_snapshot_is_content_addressed_and_as_of_scoped(store, tmp_path):
    store.write(validated(FIRST, REVISED), run_id="run-1")
    early = store.snapshot(
        as_of=AsOf.at(datetime(2026, 4, 15, tzinfo=UTC)), target_dir=tmp_path / "snap-early"
    )
    late = store.snapshot(
        as_of=AsOf.at(datetime(2026, 6, 1, tzinfo=UTC)), target_dir=tmp_path / "snap-late"
    )
    assert early.content_hash != late.content_hash
    assert (tmp_path / "snap-early" / "manifest.json").exists()
    assert (tmp_path / "snap-early" / "observations.parquet").exists()
