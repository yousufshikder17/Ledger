import asyncio
import logging
from datetime import UTC, datetime

import pyarrow.parquet as pq
import pytest

from ledger.adapters.context import AdapterContext
from ledger.adapters.manifest import parse_manifest
from ledger.adapters.parquet_panel import ParquetPanelExporter
from ledger.guard.lookahead import IngestMode, LookaheadGuard
from ledger.schema.observation import Observation
from ledger.schema.payloads import BarPayload
from ledger.schema.times import EventTime, KnowledgeTime
from ledger.store.duckdb_store import DuckDBDataStore


def seed_store(path):
    observation = Observation(
        observation_id="bar-A-2024-01-02",
        data_type="market.bar",
        run_id="run-test",
        source_id="test",
        adapter_id="test",
        native_entity="A",
        security_id="SEC-A",
        event_time=EventTime.at(datetime(2024, 1, 2, tzinfo=UTC)),
        knowledge_time=KnowledgeTime.at(datetime(2024, 1, 3, tzinfo=UTC)),
        license_tag="test-terms",
        payload=BarPayload(open=10, high=12, low=9, close=11, volume=1000),
    )
    manifest = parse_manifest(
        {
            "adapter": {
                "id": "test",
                "family": "market_data",
                "version": "1",
                "schema_version": "1",
                "config_schema": "config.schema.json",
                "license_tag": "test-terms",
            },
            "pit": {"knowledge_time_basis": "publication", "supports_restatement": False},
        }
    )
    validated = LookaheadGuard(now=lambda: datetime(2025, 1, 1, tzinfo=UTC)).validate(
        observation, manifest=manifest, mode=IngestMode.BACKFILL
    )
    store = DuckDBDataStore(path)
    store.write([validated], run_id="run-test")
    store.close()


def configured_exporter(store_path, output_dir, allowed=None):
    exporter = ParquetPanelExporter()
    context = AdapterContext(
        adapter_id="parquet_panel",
        run_id="run-export",
        data_dir=output_dir,
        logger=logging.getLogger("test"),
    )
    asyncio.run(
        exporter.configure(
            {
                "store_path": str(store_path),
                "output_dir": str(output_dir),
                "allowed_license_tags": allowed or ["test-terms"],
            },
            context,
        )
    )
    return exporter


def test_export_writes_as_of_stamped_long_panel(tmp_path):
    store_path = tmp_path / "ledger.duckdb"
    seed_store(store_path)
    exporter = configured_exporter(store_path, tmp_path / "exports")
    asyncio.run(
        exporter.export(
            {"as_of": "2024-01-03", "data_types": ["market.bar"], "filename": "bars.parquet"}
        )
    )
    asyncio.run(exporter.close())

    table = pq.read_table(tmp_path / "exports" / "bars.parquet")
    assert table.num_rows == 8
    assert set(table.column("security_id").to_pylist()) == {"SEC-A"}
    assert table.schema.metadata[b"ledger.as_of"].startswith(b"2024-01-03")


def test_export_refuses_unapproved_license(tmp_path):
    store_path = tmp_path / "ledger.duckdb"
    seed_store(store_path)
    exporter = configured_exporter(store_path, tmp_path / "exports", ["other-terms"])
    with pytest.raises(PermissionError, match="license"):
        asyncio.run(
            exporter.export({"as_of": "2024-01-03", "data_types": ["market.bar"]})
        )
    asyncio.run(exporter.close())
