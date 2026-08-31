"""Embedded DuckDB + Parquet bitemporal store — researcher profile (spec §4.8).

Append-only with vintage columns, indexed by ``(security_id, data_type,
event_time, knowledge_time)``. Columnar, crash-safe, fast ``as_of`` slicing,
shippable as a content-addressed snapshot.

The layout mirrors the sibling Stratum signal store deliberately: identical
``event_time_ns`` / ``knowledge_time_ns`` / ``ingest_time_ns`` / ``vintage_id``
columns (Ledger says ``data_type`` where Stratum says ``signal_type``) — the
shared contract that lets ``ledger.adapters.stratum`` read Stratum stores
directly.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ledger.guard.lookahead import ValidatedObservation
from ledger.schema.observation import Observation
from ledger.schema.payloads import ModelRef, payload_from_fields, payload_to_fields
from ledger.schema.times import AsOf, EventTime, IngestTime, KnowledgeTime
from ledger.store.interface import DataStore, SnapshotRef, StoreError, WriteReceipt

__all__ = ["OBSERVATIONS_DDL", "DuckDBDataStore"]

#: Bitemporal layout. ``ingest_time`` is stored for audit but carries no index
#: and appears in no selection predicate (spec §4.2).
OBSERVATIONS_DDL = """
CREATE TABLE IF NOT EXISTS observations (
    observation_id    TEXT PRIMARY KEY,      -- ULID; idempotency key
    schema_version    TEXT NOT NULL,
    data_type         TEXT NOT NULL,
    run_id            TEXT NOT NULL,
    source_id         TEXT NOT NULL,
    adapter_id        TEXT NOT NULL,
    security_id       TEXT,                  -- resolver output; NULL = unresolved
    native_entity     TEXT NOT NULL,
    event_time_ns     BIGINT NOT NULL,       -- alignment axis
    knowledge_time_ns BIGINT NOT NULL,       -- selection axis (PIT)
    ingest_time_ns    BIGINT NOT NULL,       -- audit only
    vintage_id        TEXT NOT NULL,
    license_tag       TEXT NOT NULL,
    derived_by        TEXT,                  -- "model_id@version" or NULL
    payload           JSON NOT NULL,
    extensions        JSON,
    raw               BLOB
);
CREATE INDEX IF NOT EXISTS idx_obs_pit
    ON observations (security_id, data_type, event_time_ns, knowledge_time_ns);
"""

_COLUMNS = (
    "observation_id, schema_version, data_type, run_id, source_id, adapter_id, "
    "security_id, native_entity, event_time_ns, knowledge_time_ns, ingest_time_ns, "
    "vintage_id, license_tag, derived_by, payload, extensions, raw"
)


def _row_from_observation(o: Observation, ingest_ns: int) -> tuple[Any, ...]:
    return (
        o.observation_id,
        o.schema_version,
        o.data_type,
        o.run_id,
        o.source_id,
        o.adapter_id,
        o.security_id,
        o.native_entity,
        o.event_time.ns,
        o.knowledge_time.ns,
        o.ingest_time.ns if o.ingest_time is not None else ingest_ns,
        o.vintage_id,
        o.license_tag,
        str(o.derived_by) if o.derived_by is not None else None,
        json.dumps(payload_to_fields(o.payload), sort_keys=True),
        json.dumps({k: v.hex() for k, v in o.extensions.items()}, sort_keys=True),
        o.raw,
    )


def _observation_from_row(row: tuple[Any, ...]) -> Observation:
    extensions_json = row[15]
    extensions = (
        {k: bytes.fromhex(v) for k, v in json.loads(extensions_json).items()}
        if extensions_json
        else {}
    )
    return Observation(
        observation_id=row[0],
        schema_version=row[1],
        data_type=row[2],
        run_id=row[3],
        source_id=row[4],
        adapter_id=row[5],
        security_id=row[6],
        native_entity=row[7],
        event_time=EventTime(row[8]),
        knowledge_time=KnowledgeTime(row[9]),
        ingest_time=IngestTime(row[10]),
        vintage_id=row[11],
        license_tag=row[12],
        derived_by=ModelRef.parse(row[13]) if row[13] else None,
        payload=payload_from_fields(row[2], json.loads(row[14])),
        extensions=extensions,
        raw=row[16],
    )


class DuckDBDataStore(DataStore):
    """Researcher-profile store. Cloud profiles swap this class behind the
    same ``DataStore`` interface (spec §2.3)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._conn: Any = None  # duckdb.DuckDBPyConnection, created lazily

    def _connect(self) -> Any:
        if self._conn is None:
            import duckdb

            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = duckdb.connect(str(self._path))
            self._conn.execute(OBSERVATIONS_DDL)
        return self._conn

    # -- write --------------------------------------------------------------

    def write(self, records: Iterable[ValidatedObservation], *, run_id: str) -> WriteReceipt:
        conn = self._connect()
        ingest_ns = IngestTime.at(datetime.now(UTC)).ns
        written = skipped = 0
        for record in records:
            o = record.observation
            existing = conn.execute(
                "SELECT payload, event_time_ns, knowledge_time_ns FROM observations "
                "WHERE observation_id = ?",
                [o.observation_id],
            ).fetchone()
            if existing is not None:
                # Idempotent re-pull: identical content is silently skipped;
                # different content under the same id is corruption.
                same = (
                    existing[0] == json.dumps(payload_to_fields(o.payload), sort_keys=True)
                    and existing[1] == o.event_time.ns
                    and existing[2] == o.knowledge_time.ns
                )
                if not same:
                    raise StoreError(
                        f"observation_id {o.observation_id!r} exists with different "
                        "content — ids are immutable (spec §3.2 rule 4)"
                    )
                skipped += 1
                continue
            # Append-only vintages: a second row for the same logical key must
            # carry a new vintage_id, never rewrite the existing one (§2.2).
            clash = conn.execute(
                "SELECT observation_id FROM observations WHERE native_entity = ? "
                "AND data_type = ? AND event_time_ns = ? AND vintage_id = ?",
                [o.native_entity, o.data_type, o.event_time.ns, o.vintage_id],
            ).fetchone()
            if clash is not None:
                raise StoreError(
                    f"in-place update rejected: ({o.native_entity!r}, {o.data_type!r}, "
                    f"event_time={o.event_time.ns}, vintage={o.vintage_id!r}) already "
                    "exists — restatements must be new vintages (spec §3.2 rule 4)"
                )
            conn.execute(
                f"INSERT INTO observations ({_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                list(_row_from_observation(o, ingest_ns)),
            )
            written += 1
        return WriteReceipt(rows_written=written, rows_skipped=skipped, run_id=run_id)

    # -- read ---------------------------------------------------------------

    def read(
        self,
        *,
        data_type: str,
        as_of: AsOf,
        security_ids: Sequence[str] | None = None,
        event_start: EventTime | None = None,
        event_end: EventTime | None = None,
    ) -> Iterator[Observation]:
        conn = self._connect()
        predicates = ["data_type = ?", "knowledge_time_ns <= ?"]
        params: list[Any] = [data_type, as_of.ns]
        if security_ids is not None:
            placeholders = ",".join("?" for _ in security_ids)
            predicates.append(f"security_id IN ({placeholders})")
            params.extend(security_ids)
        if event_start is not None:
            predicates.append("event_time_ns >= ?")
            params.append(event_start.ns)
        if event_end is not None:
            predicates.append("event_time_ns < ?")
            params.append(event_end.ns)
        # The single PIT selection rule (spec §4.2): latest vintage per
        # (entity, event_time) among rows knowable at as_of. Ties on
        # knowledge_time break on vintage_id then observation_id — total,
        # deterministic order (spec §6.6).
        sql = (
            f"SELECT {_COLUMNS} FROM observations WHERE {' AND '.join(predicates)} "
            "QUALIFY row_number() OVER ("
            "  PARTITION BY coalesce(security_id, native_entity), event_time_ns"
            "  ORDER BY knowledge_time_ns DESC, vintage_id DESC, observation_id DESC"
            ") = 1 "
            "ORDER BY event_time_ns, coalesce(security_id, native_entity)"
        )
        for row in conn.execute(sql, params).fetchall():
            yield _observation_from_row(row)

    # -- snapshot -----------------------------------------------------------

    def snapshot(self, *, as_of: AsOf, target_dir: Path) -> SnapshotRef:
        """Materialize Parquet at ``as_of`` + a manifest; hash the contents
        for the content-addressed ref (spec §2.3, §4.8)."""
        conn = self._connect()
        target_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = target_dir / "observations.parquet"
        conn.execute(
            "COPY (SELECT * FROM observations WHERE knowledge_time_ns <= ? "
            "ORDER BY data_type, coalesce(security_id, native_entity), "
            "event_time_ns, knowledge_time_ns, observation_id) "
            f"TO '{parquet_path.as_posix()}' (FORMAT PARQUET)",
            [as_of.ns],
        )
        row_count = conn.execute(
            "SELECT count(*) FROM observations WHERE knowledge_time_ns <= ?", [as_of.ns]
        ).fetchone()[0]
        data_sources = [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT adapter_id FROM observations "
                "WHERE knowledge_time_ns <= ? ORDER BY adapter_id",
                [as_of.ns],
            ).fetchall()
        ]
        content_hash = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
        manifest = {
            "content_hash": content_hash,
            "as_of_ns": as_of.ns,
            "row_count": row_count,
            "schema": "ledger.observations.v1",
            "data_sources": data_sources,
        }
        (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return SnapshotRef(content_hash=content_hash, as_of=as_of, path=target_dir)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
