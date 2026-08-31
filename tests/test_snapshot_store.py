"""Snapshot read-back: research reads only the immutable snapshot (spec §2.4)."""

from datetime import UTC, datetime

import pytest

pytest.importorskip("duckdb")

from tests.test_store import FIRST, MANIFEST, REVISED, make_observation

from ledger.guard.lookahead import IngestMode, LookaheadGuard
from ledger.schema.times import AsOf
from ledger.store.duckdb_store import DuckDBDataStore
from ledger.store.interface import StoreError
from ledger.store.snapshot_store import SnapshotStore


def validated(*observations):
    guard = LookaheadGuard(now=lambda: datetime(2026, 7, 1, tzinfo=UTC))
    return [guard.validate(o, manifest=MANIFEST, mode=IngestMode.BACKFILL) for o in observations]


@pytest.fixture
def snap(tmp_path):
    store = DuckDBDataStore(tmp_path / "ledger.duckdb")
    try:
        store.write(validated(FIRST, REVISED), run_id="run-1")
        ref = store.snapshot(
            as_of=AsOf.at(datetime(2026, 6, 1, tzinfo=UTC)), target_dir=tmp_path / "snap"
        )
        yield ref
    finally:
        store.close()


def test_snapshot_read_back_matches_live_store(snap):
    live = DuckDBDataStore(snap.path.parent / "ledger.duckdb")
    try:
        from_snap = list(
            SnapshotStore(snap.path).read(
                data_type="macro.series", as_of=AsOf.at(datetime(2026, 6, 1, tzinfo=UTC))
            )
        )
        from_live = list(
            live.read(
                data_type="macro.series", as_of=AsOf.at(datetime(2026, 6, 1, tzinfo=UTC))
            )
        )
    finally:
        live.close()
    assert [o.observation_id for o in from_snap] == [o.observation_id for o in from_live]
    assert from_snap[0].payload.value == 4.0  # revised vintage wins at late as_of


def test_snapshot_read_still_scopes_by_as_of(snap):
    # The snapshot holds rows up to its as_of; an earlier read must still hide
    # knowledge that arrived in between (the revision on 2026-05-08).
    seen = list(
        SnapshotStore(snap.path).read(
            data_type="macro.series", as_of=AsOf.at(datetime(2026, 4, 15, tzinfo=UTC))
        )
    )
    assert len(seen) == 1
    assert seen[0].payload.value == 4.2
    assert seen[0].vintage_id == "alfred-1"


def test_snapshot_content_hash_pin_mismatch_is_refused(snap):
    with pytest.raises(StoreError, match="expected_content_hash"):
        SnapshotStore(snap.path, expected_content_hash="pinned")


def test_snapshot_exposes_bound_data_sources(snap):
    assert SnapshotStore(snap.path).data_sources == ("fred",)


def test_snapshot_write_is_refused(snap):
    store = SnapshotStore(snap.path)
    observation = make_observation("obs-new", datetime(2026, 6, 2, tzinfo=UTC), "alfred-3", 4.1)
    guard = LookaheadGuard(now=lambda: datetime(2026, 7, 1, tzinfo=UTC))
    record = guard.validate(observation, manifest=MANIFEST, mode=IngestMode.BACKFILL)
    with pytest.raises(StoreError, match="immutable"):
        store.write([record], run_id="run-x")


def test_missing_manifest_is_refused(tmp_path):
    with pytest.raises(StoreError, match="manifest"):
        SnapshotStore(tmp_path / "no-snap")
