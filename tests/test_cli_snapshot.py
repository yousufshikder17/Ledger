from datetime import UTC, datetime

import pytest

pytest.importorskip("duckdb")

from ledger.cli import _parse_as_of, snapshot_command
from ledger.store.duckdb_store import DuckDBDataStore


def test_parse_date_means_end_of_day():
    scope = _parse_as_of("2024-01-02")
    assert scope.as_datetime() == datetime(2024, 1, 2, 23, 59, 59, 999999, tzinfo=UTC)


def test_parse_timestamp_requires_timezone():
    with pytest.raises(ValueError, match="timezone"):
        _parse_as_of("2024-01-02T12:00:00")


def test_snapshot_command_materializes_content_addressed_directory(tmp_path):
    store = tmp_path / "ledger.duckdb"
    DuckDBDataStore(store).close()
    target = tmp_path / "snapshots"
    snapshot_command("2024-01-02", store, target)
    snapshots = list(target.iterdir())
    assert len(snapshots) == 1
    assert (snapshots[0] / "manifest.json").is_file()
    assert (snapshots[0] / "observations.parquet").is_file()
