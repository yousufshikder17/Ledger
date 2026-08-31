"""Read-only store view over a materialized snapshot (spec §2.3, §2.4).

``DuckDBDataStore.snapshot()`` writes ``observations.parquet`` + a
``manifest.json`` with a content hash. :class:`SnapshotStore` opens such a
directory read-only and serves the same PIT ``read`` contract as the live
store — this is what makes "research reads only the immutable snapshot"
(spec §2.4) real instead of aspirational: backtests bind a
``BacktestManifest.snapshot_hash`` and consume exactly those bytes.

The layout mirrors how ``StratumAdapter`` reads a sibling Stratum snapshot
(``duckdb.connect()`` in-memory + ``read_parquet``), so both projects agree
on what "a snapshot" is at the boundary.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from ledger.guard.lookahead import ValidatedObservation
from ledger.schema.observation import Observation
from ledger.schema.times import AsOf, EventTime
from ledger.store.duckdb_store import _COLUMNS, _observation_from_row
from ledger.store.interface import DataStore, SnapshotRef, StoreError, WriteReceipt

__all__ = ["SnapshotStore"]


class SnapshotStore(DataStore):
    """Read-only ``DataStore`` over one immutable snapshot directory."""

    def __init__(self, path: Path, *, expected_content_hash: str | None = None) -> None:
        self._path = path
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            raise StoreError(f"snapshot manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        self._content_hash: str | None = manifest.get("content_hash")
        self._data_sources = tuple(str(value) for value in manifest.get("data_sources", ()))
        if not self._content_hash:
            raise StoreError(f"snapshot manifest at {manifest_path} has no content_hash")
        if expected_content_hash is not None and expected_content_hash != self._content_hash:
            raise StoreError(
                f"snapshot content_hash {self._content_hash!r} does not match "
                f"expected_content_hash {expected_content_hash!r} — refusing to read "
                "a different dataset than the pinned hash (spec §6.6)"
            )
        parquet_path = path / "observations.parquet"
        if not parquet_path.exists():
            raise StoreError(f"snapshot parquet not found: {parquet_path}")
        self._relation = f"read_parquet('{parquet_path.as_posix()}')"
        self._as_of_ns: int | None = manifest.get("as_of_ns")
        self._conn: Any = None

    @property
    def content_hash(self) -> str:
        """The snapshot's content hash — belongs in
        ``BacktestManifest.snapshot_hash``."""
        assert self._content_hash is not None
        return self._content_hash

    @property
    def data_sources(self) -> tuple[str, ...]:
        return self._data_sources

    def as_snapshot_ref(self) -> SnapshotRef:
        return SnapshotRef(
            content_hash=self.content_hash,
            as_of=AsOf(self._as_of_ns) if self._as_of_ns is not None else AsOf(0),
            path=self._path,
        )

    def _connect(self) -> Any:
        if self._conn is None:
            import duckdb

            self._conn = duckdb.connect()  # in-memory; reads the Parquet file
        return self._conn

    # -- rejected mutations ---------------------------------------------------

    def write(self, records: Iterable[ValidatedObservation], *, run_id: str) -> WriteReceipt:
        raise StoreError(
            "snapshots are immutable (spec §2.4): write via the live DuckDBDataStore, "
            "then re-materialize a new snapshot"
        )

    def snapshot(self, *, as_of: AsOf, target_dir: Path) -> SnapshotRef:
        raise StoreError("snapshots are immutable (spec §2.4): already a fixed as_of")

    # -- read -----------------------------------------------------------------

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
        # Identical PIT selection rule as the live store (spec §4.2, §6.6):
        # latest vintage per key among rows knowable at as_of, total tiebreak.
        sql = (
            f"SELECT {_COLUMNS} FROM {self._relation} WHERE {' AND '.join(predicates)} "
            "QUALIFY row_number() OVER ("
            "  PARTITION BY coalesce(security_id, native_entity), event_time_ns"
            "  ORDER BY knowledge_time_ns DESC, vintage_id DESC, observation_id DESC"
            ") = 1 "
            "ORDER BY event_time_ns, coalesce(security_id, native_entity)"
        )
        for row in conn.execute(sql, params).fetchall():
            yield _observation_from_row(row)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
