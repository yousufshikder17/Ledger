"""Parquet panel exporter (spec §3.5, §4.8 analytics export).

Materializes a (security × date × field) panel at a **fixed as_of** for
notebooks, stamping the ``as_of`` + source vintages used. Like every output
adapter it consumes ``ScoredResult`` for result exports — there is no SDK
path that emits a backtest result without its scorecard (spec §7.4) — and it
honors ``license_tag`` export policy (spec §9.3).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ledger.adapters.base import CapabilityManifest, NotSupported, OutputAdapter, TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation
from ledger.schema.payloads import payload_to_fields
from ledger.schema.times import AsOf
from ledger.store.duckdb_store import DuckDBDataStore

__all__ = ["ParquetPanelExporter"]


class ParquetPanelExporter(OutputAdapter):
    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self._store: DuckDBDataStore | None = None
        self._output_dir: Path | None = None
        self._allowed_license_tags: frozenset[str] = frozenset()

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        try:
            store_path = Path(str(config["store_path"]))
            output_dir = Path(str(config["output_dir"]))
            allowed = config["allowed_license_tags"]
        except KeyError as exc:
            raise ValueError(f"parquet_panel requires {exc.args[0]!r}") from exc
        if not isinstance(allowed, list) or not allowed or not all(
            isinstance(tag, str) and tag for tag in allowed
        ):
            raise ValueError("allowed_license_tags must be a non-empty list")
        self._ctx = ctx
        self._store = DuckDBDataStore(store_path)
        self._output_dir = output_dir
        self._allowed_license_tags = frozenset(allowed)

    async def export(self, request: dict[str, Any]) -> None:
        if self._store is None or self._output_dir is None:
            raise RuntimeError("ParquetPanelExporter used before configure()")
        raw_types = request.get("data_types")
        if not isinstance(raw_types, list) or not raw_types or not all(
            isinstance(value, str) and value for value in raw_types
        ):
            raise ValueError("export requires a non-empty data_types list")
        as_of = self._as_of(request.get("as_of"))
        filename = str(request.get("filename", "panel.parquet"))
        if Path(filename).name != filename or not filename.endswith(".parquet"):
            raise ValueError("filename must be a local .parquet filename")

        observations = [
            observation
            for data_type in raw_types
            for observation in self._store.read(data_type=data_type, as_of=as_of)
        ]
        blocked = sorted(
            {row.license_tag for row in observations} - self._allowed_license_tags
        )
        if blocked:
            raise PermissionError(f"export blocked by license policy: {blocked}")

        records: list[dict[str, Any]] = []
        for observation in observations:
            for field, value in payload_to_fields(observation.payload).items():
                records.append(
                    {
                        "security_id": observation.security_id or observation.native_entity,
                        "event_time": observation.event_time.as_datetime(),
                        "data_type": observation.data_type,
                        "field": field,
                        "value": json.dumps(value, sort_keys=True),
                        "knowledge_time": observation.knowledge_time.as_datetime(),
                        "vintage_id": observation.vintage_id,
                        "source_id": observation.source_id,
                        "license_tag": observation.license_tag,
                    }
                )
        table = pa.Table.from_pylist(records)
        metadata = {
            **(table.schema.metadata or {}),
            b"ledger.schema": b"panel.v1",
            b"ledger.as_of": as_of.as_datetime().isoformat().encode(),
            b"ledger.data_types": json.dumps(raw_types).encode(),
            b"ledger.license_tags": json.dumps(sorted(self._allowed_license_tags)).encode(),
        }
        self._output_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.replace_schema_metadata(metadata), self._output_dir / filename)

    @staticmethod
    def _as_of(value: Any) -> AsOf:
        if not isinstance(value, str):
            raise ValueError("export requires as_of as an ISO date or timestamp")
        if "T" not in value and " " not in value:
            parsed = datetime.combine(date.fromisoformat(value), time.max, tzinfo=UTC)
        else:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("as_of timestamp must include a timezone")
        return AsOf.at(parsed)

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        raise NotSupported("output adapters ingest nothing")
        yield  # pragma: no cover

    async def poll(self) -> AsyncIterator[Observation]:
        raise NotSupported("output adapters ingest nothing")
        yield  # pragma: no cover

    async def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(data_types=[], native_frequency="n/a", supports_restatement=False)
