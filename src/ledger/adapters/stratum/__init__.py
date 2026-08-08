"""StratumAdapter — reads a local Stratum signal store (DuckDB + Parquet).

Ledger and Stratum are sibling projects sharing a common data contract: both
envelopes carry ``event_time`` / ``knowledge_time`` (stored as
``event_time_ns`` / ``knowledge_time_ns``) with identical semantics, and both
stores are append-only bitemporal tables. This adapter is the bridge: it
reads Stratum's ``observations`` table (or a materialized Stratum Parquet
snapshot) directly and re-emits each row as a Ledger
:class:`~ledger.schema.observation.Observation`.

Contract mapping (Stratum -> Ledger):

===================  =====================================================
Stratum column        Ledger field
===================  =====================================================
``observation_id``    ``observation_id`` (verbatim — idempotent re-ingest)
``signal_type``       ``data_type`` (verbatim; both use "family.kind")
``event_time_ns``     ``event_time`` (bit-for-bit)
``knowledge_time_ns`` ``knowledge_time`` (bit-for-bit — the shared axis)
``vintage_id``        ``vintage_id`` (``stratum:<observation_id>`` when
                      empty, so Ledger's vintage-keyed append stays total)
``source_id``         ``source_id`` (upstream provenance preserved)
``license_tag``       ``license_tag`` (data-terms firewall carries across)
``payload`` (JSON)    typed payload when shapes match, else GenericPayload
``run_id`` etc.       preserved under ``extensions["stratum.*"]``
===================  =====================================================

PIT posture: every row in a Stratum store already passed Stratum's **leakage
guard** at origin (future-knowledge, backfill now-stamp, vintage rules), and
Stratum's universe handling is survivorship-aware. Rows are validated *again*
by Ledger's lookahead guard on ingest — defense in depth — and the validity
scorecard's data-integrity section records Stratum's upstream controls
(spec §7.1; see ``ledger.validity.scorecard.STRATUM_UPSTREAM_CONTROLS``).

Reproducibility: when reading a Stratum snapshot directory, the snapshot's
content hash is exposed via :meth:`StratumAdapter.snapshot_id` and belongs in
``BacktestManifest.stratum_snapshot_id``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

from ledger.adapters.base import Adapter, CapabilityManifest, TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation
from ledger.schema.payloads import ModelRef, payload_from_fields
from ledger.schema.times import EventTime, KnowledgeTime

__all__ = ["StratumAdapter", "StratumStoreError"]

#: Columns selected from the Stratum store, in a fixed order this adapter
#: controls (never ``SELECT *`` — layouts may add columns independently).
_STRATUM_COLUMNS = (
    "observation_id, schema_version, signal_type, run_id, source_id, adapter_id, "
    "security_id, native_entity, event_time_ns, knowledge_time_ns, vintage_id, "
    "data_class, license_tag, derived_by, payload, raw"
)


class StratumStoreError(RuntimeError):
    """The configured Stratum store/snapshot is missing or malformed."""


class StratumAdapter(Adapter):
    """Signal-store adapter over a sibling Stratum store.

    Config (see ``config.schema.json``): exactly one of

    - ``store_path`` — a Stratum DuckDB database file, or
    - ``snapshot_dir`` — a materialized Stratum snapshot directory
      (Parquet partitions + ``manifest.json`` with a ``content_hash``),

    plus optional ``signal_types`` (filter) and ``expected_snapshot_id``
    (refuse to read a snapshot whose content hash differs — reproducibility
    check, spec §6.6).
    """

    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self._store_path: Path | None = None
        self._snapshot_dir: Path | None = None
        self._signal_types: tuple[str, ...] | None = None
        self._snapshot_id: str | None = None
        self._conn: Any = None
        #: poll() checkpoint on the knowledge axis.
        self._poll_watermark_ns = 0

    # -- lifecycle ----------------------------------------------------------

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        store_path = config.get("store_path")
        snapshot_dir = config.get("snapshot_dir")
        if bool(store_path) == bool(snapshot_dir):
            raise ValueError(
                "StratumAdapter requires exactly one of 'store_path' (DuckDB) "
                "or 'snapshot_dir' (Parquet snapshot)"
            )
        if store_path:
            self._store_path = Path(store_path)
            if not self._store_path.exists():
                raise StratumStoreError(f"Stratum store not found: {self._store_path}")
        if snapshot_dir:
            self._snapshot_dir = Path(snapshot_dir)
            manifest_path = self._snapshot_dir / "manifest.json"
            if not manifest_path.exists():
                raise StratumStoreError(f"Stratum snapshot manifest not found: {manifest_path}")
            manifest = json.loads(manifest_path.read_text())
            self._snapshot_id = manifest.get("content_hash")
            expected = config.get("expected_snapshot_id")
            if expected and expected != self._snapshot_id:
                raise StratumStoreError(
                    f"Stratum snapshot content_hash {self._snapshot_id!r} does not "
                    f"match expected_snapshot_id {expected!r} — refusing to read a "
                    "different dataset than the manifest pinned (spec §6.6)"
                )
        signal_types = config.get("signal_types")
        self._signal_types = tuple(signal_types) if signal_types else None
        self._ctx = ctx

    def snapshot_id(self) -> str | None:
        """Content hash of the consumed Stratum snapshot, for
        ``BacktestManifest.stratum_snapshot_id``. ``None`` when reading a
        live store file rather than a pinned snapshot."""
        return self._snapshot_id

    # -- store access -------------------------------------------------------

    def _connect(self) -> Any:
        if self._conn is None:
            import duckdb

            if self._store_path is not None:
                self._conn = duckdb.connect(str(self._store_path), read_only=True)
            else:
                self._conn = duckdb.connect()  # in-memory; reads Parquet files
        return self._conn

    def _relation(self) -> str:
        if self._store_path is not None:
            return "observations"
        assert self._snapshot_dir is not None
        pattern = (self._snapshot_dir / "*.parquet").as_posix()
        return f"read_parquet('{pattern}')"

    def _query(self, predicates: list[str], params: list[Any]) -> list[tuple[Any, ...]]:
        if self._signal_types is not None:
            placeholders = ",".join("?" for _ in self._signal_types)
            predicates = [*predicates, f"signal_type IN ({placeholders})"]
            params = [*params, *self._signal_types]
        where = f" WHERE {' AND '.join(predicates)}" if predicates else ""
        sql = (
            f"SELECT {_STRATUM_COLUMNS} FROM {self._relation()}{where} "
            "ORDER BY knowledge_time_ns, event_time_ns, observation_id"
        )
        try:
            rows = self._connect().execute(sql, params).fetchall()
            return cast(list[tuple[Any, ...]], rows)
        except Exception as exc:  # duckdb errors vary by backend
            raise StratumStoreError(f"failed to read Stratum store: {exc}") from exc

    def _to_observation(self, row: tuple[Any, ...]) -> Observation:
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("StratumAdapter used before configure()")
        (
            observation_id,
            _schema_version,
            signal_type,
            stratum_run_id,
            source_id,
            stratum_adapter_id,
            security_id,
            native_entity,
            event_time_ns,
            knowledge_time_ns,
            vintage_id,
            data_class,
            license_tag,
            derived_by,
            payload_json,
            raw,
        ) = row
        extensions = {
            "stratum.run_id": str(stratum_run_id).encode(),
            "stratum.adapter_id": str(stratum_adapter_id).encode(),
            "stratum.data_class": str(data_class).encode(),
        }
        return Observation(
            observation_id=observation_id,
            data_type=signal_type,
            run_id=ctx.run_id,
            source_id=source_id,
            adapter_id="stratum",
            security_id=security_id,
            native_entity=native_entity,
            # The shared contract: both clocks carry over bit-for-bit.
            event_time=EventTime(event_time_ns),
            knowledge_time=KnowledgeTime(knowledge_time_ns),
            # A total vintage key keeps Ledger's append-only writes well
            # defined even for Stratum rows that predate vintage stamping.
            vintage_id=vintage_id or f"stratum:{observation_id}",
            license_tag=license_tag,
            derived_by=ModelRef.parse(derived_by) if derived_by else None,
            payload=payload_from_fields(signal_type, json.loads(payload_json)),
            extensions=extensions,
            raw=raw if isinstance(raw, (bytes, type(None))) else bytes(raw),
        )

    # -- ingestion ----------------------------------------------------------

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        """Historical read: Stratum rows carry real historical knowledge
        stamps (validated by Stratum's leakage guard at origin), so backfill
        is honest by construction — nothing here stamps ``now``."""
        start = EventTime.at(window.start).ns
        end = EventTime.at(window.end).ns
        rows = self._query(["event_time_ns >= ?", "event_time_ns < ?"], [start, end])
        for row in rows:
            yield self._to_observation(row)

    async def poll(self) -> AsyncIterator[Observation]:
        """Forward pull: rows whose ``knowledge_time`` advanced past the last
        watermark — i.e. values (including restatement vintages) that became
        knowable since the previous poll."""
        rows = self._query(["knowledge_time_ns > ?"], [self._poll_watermark_ns])
        for row in rows:
            observation = self._to_observation(row)
            self._poll_watermark_ns = max(self._poll_watermark_ns, observation.knowledge_time.ns)
            yield observation

    def capabilities(self) -> CapabilityManifest:
        rows = (
            self._connect()
            .execute(f"SELECT DISTINCT signal_type FROM {self._relation()} ORDER BY 1")
            .fetchall()
        )
        return CapabilityManifest(
            data_types=[r[0] for r in rows],
            native_frequency="as-stored",
            supports_restatement=True,
        )

    async def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
