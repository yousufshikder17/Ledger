"""StratumAdapter: reads a Stratum DuckDB/Parquet signal store directly.

The fixture builds a store with **Stratum's exact DDL** (copied from
``stratum/src/stratum/store/duckdb_store.py``) — the shared contract:
identical ``event_time_ns`` / ``knowledge_time_ns`` columns, ``signal_type``
mapping to Ledger's ``data_type``.
"""

import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ledger.adapters.base import TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.adapters.stratum import StratumAdapter, StratumStoreError
from ledger.schema.payloads import GenericPayload

duckdb = pytest.importorskip("duckdb")

# Stratum's observations DDL, verbatim (sibling contract — do not "fix").
STRATUM_DDL = """
CREATE TABLE IF NOT EXISTS observations (
    observation_id    TEXT PRIMARY KEY,
    schema_version    TEXT NOT NULL,
    signal_type       TEXT NOT NULL,
    run_id            TEXT NOT NULL,
    source_id         TEXT NOT NULL,
    adapter_id        TEXT NOT NULL,
    security_id       TEXT,
    native_entity     TEXT NOT NULL,
    event_time_ns     BIGINT NOT NULL,
    knowledge_time_ns BIGINT NOT NULL,
    ingest_time_ns    BIGINT NOT NULL,
    vintage_id        TEXT NOT NULL,
    data_class        TINYINT NOT NULL,
    license_tag       TEXT NOT NULL,
    derived_by        TEXT,
    payload           JSON NOT NULL,
    extensions        JSON,
    raw               BLOB
);
"""


def ns(dt):
    return int(dt.timestamp() * 1_000_000_000)


ROWS = [
    # (id, signal_type, run, source, adapter, security, native, event, knowledge,
    #  ingest, vintage, data_class, license, derived_by, payload)
    (
        "01STRATUM0001",
        "1.0",
        "social.sentiment",
        "st-run-1",
        "reddit",
        "reddit_sentiment",
        "SEC-GME",
        "GME",
        ns(datetime(2025, 3, 10, tzinfo=UTC)),
        ns(datetime(2025, 3, 10, 1, tzinfo=UTC)),
        ns(datetime(2025, 3, 11, tzinfo=UTC)),
        "",
        1,
        "reddit-tos",
        "vader@1.2",
        {"score": 0.63, "mentions": 120},
    ),
    (
        "01STRATUM0002",
        "1.0",
        "social.sentiment",
        "st-run-1",
        "reddit",
        "reddit_sentiment",
        "SEC-GME",
        "GME",
        ns(datetime(2025, 3, 10, tzinfo=UTC)),
        ns(datetime(2025, 3, 12, tzinfo=UTC)),
        ns(datetime(2025, 3, 12, tzinfo=UTC)),
        "restated-1",
        1,
        "reddit-tos",
        "vader@1.3",
        {"score": 0.58, "mentions": 131},
    ),
    (
        "01STRATUM0003",
        "1.0",
        "fundamental.fact",
        "st-run-2",
        "edgar",
        "sec_edgar",
        None,
        "0000320193",
        ns(datetime(2025, 6, 28, tzinfo=UTC)),
        ns(datetime(2025, 8, 1, tzinfo=UTC)),
        ns(datetime(2025, 8, 2, tzinfo=UTC)),
        "10-Q-2025Q2",
        1,
        "edgar-public",
        None,
        {"concept": "Revenues", "val": 85_777_000_000, "form": "10-Q"},
    ),
]


def build_stratum_store(path: Path) -> None:
    conn = duckdb.connect(str(path))
    conn.execute(STRATUM_DDL)
    for row in ROWS:
        *head, payload = row
        conn.execute(
            "INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
            [
                head[0],
                head[1],
                head[2],
                head[3],
                head[4],
                head[5],
                head[6],
                head[7],
                head[8],
                head[9],
                head[10],
                head[11],
                head[12],
                head[13],
                head[14],
                json.dumps(payload),
            ],
        )
    conn.close()


def make_context():
    return AdapterContext(
        adapter_id="stratum",
        run_id="ledger-run-1",
        data_dir=Path("."),
        logger=logging.getLogger("test"),
    )


def configure(config):
    adapter = StratumAdapter()
    asyncio.run(adapter.configure(config, make_context()))
    return adapter


async def collect(aiter):
    return [item async for item in aiter]


@pytest.fixture
def store_path(tmp_path):
    path = tmp_path / "stratum.duckdb"
    build_stratum_store(path)
    return path


def test_backfill_maps_the_shared_contract_bit_for_bit(store_path):
    adapter = configure({"store_path": str(store_path)})
    window = TimeWindow(
        start=datetime(2025, 1, 1, tzinfo=UTC), end=datetime(2026, 1, 1, tzinfo=UTC)
    )
    observations = asyncio.run(collect(adapter.backfill(window)))
    assert len(observations) == 3

    by_id = {o.observation_id: o for o in observations}
    sentiment = by_id["01STRATUM0001"]
    # signal_type -> data_type, verbatim
    assert sentiment.data_type == "social.sentiment"
    # the two clocks carry over bit-for-bit (identical field names/semantics)
    assert sentiment.event_time.ns == ns(datetime(2025, 3, 10, tzinfo=UTC))
    assert sentiment.knowledge_time.ns == ns(datetime(2025, 3, 10, 1, tzinfo=UTC))
    # provenance preserved; adapter identity is the bridge
    assert sentiment.source_id == "reddit"
    assert sentiment.adapter_id == "stratum"
    assert sentiment.license_tag == "reddit-tos"
    assert sentiment.extensions["stratum.run_id"] == b"st-run-1"
    assert sentiment.extensions["stratum.adapter_id"] == b"reddit_sentiment"
    # empty Stratum vintage -> synthesized total vintage key
    assert sentiment.vintage_id == "stratum:01STRATUM0001"
    # unknown-to-Ledger payload preserved, not dropped
    assert isinstance(sentiment.payload, GenericPayload)
    assert sentiment.payload.fields["score"] == 0.63
    # derived_by round-trips
    assert str(sentiment.derived_by) == "vader@1.2"

    restated = by_id["01STRATUM0002"]
    assert restated.vintage_id == "restated-1"

    fundamental = by_id["01STRATUM0003"]
    # Stratum's fundamental.fact shape differs from Ledger's typed payload:
    # preserved generically rather than mangled
    assert isinstance(fundamental.payload, GenericPayload)
    assert fundamental.payload.fields["concept"] == "Revenues"
    assert fundamental.security_id is None  # unresolved stays unresolved


def test_backfill_respects_the_event_window(store_path):
    adapter = configure({"store_path": str(store_path)})
    window = TimeWindow(
        start=datetime(2025, 6, 1, tzinfo=UTC), end=datetime(2025, 12, 31, tzinfo=UTC)
    )
    observations = asyncio.run(collect(adapter.backfill(window)))
    assert [o.observation_id for o in observations] == ["01STRATUM0003"]


def test_signal_type_filter(store_path):
    adapter = configure({"store_path": str(store_path), "signal_types": ["fundamental.fact"]})
    window = TimeWindow(
        start=datetime(2025, 1, 1, tzinfo=UTC), end=datetime(2026, 1, 1, tzinfo=UTC)
    )
    observations = asyncio.run(collect(adapter.backfill(window)))
    assert {o.data_type for o in observations} == {"fundamental.fact"}


def test_poll_advances_the_knowledge_watermark(store_path):
    adapter = configure({"store_path": str(store_path)})
    first = asyncio.run(collect(adapter.poll()))
    assert len(first) == 3  # everything is newly knowable to a fresh consumer
    second = asyncio.run(collect(adapter.poll()))
    assert second == []  # nothing new since the watermark


def test_capabilities_reports_stored_signal_types(store_path):
    adapter = configure({"store_path": str(store_path)})
    caps = adapter.capabilities()
    assert list(caps.data_types) == ["fundamental.fact", "social.sentiment"]
    assert caps.supports_restatement


def test_snapshot_dir_mode_reads_parquet_and_pins_the_hash(store_path, tmp_path):
    snap = tmp_path / "stratum-snap"
    snap.mkdir()
    conn = duckdb.connect(str(store_path))
    conn.execute(
        f"COPY observations TO '{(snap / 'observations.parquet').as_posix()}' (FORMAT PARQUET)"
    )
    conn.close()
    (snap / "manifest.json").write_text(json.dumps({"content_hash": "st-hash-777"}))

    adapter = configure({"snapshot_dir": str(snap)})
    assert adapter.snapshot_id() == "st-hash-777"  # -> BacktestManifest.stratum_snapshot_id
    window = TimeWindow(
        start=datetime(2025, 1, 1, tzinfo=UTC), end=datetime(2026, 1, 1, tzinfo=UTC)
    )
    observations = asyncio.run(collect(adapter.backfill(window)))
    assert len(observations) == 3


def test_snapshot_pin_mismatch_is_refused(store_path, tmp_path):
    snap = tmp_path / "stratum-snap"
    snap.mkdir()
    (snap / "manifest.json").write_text(json.dumps({"content_hash": "actual"}))
    with pytest.raises(StratumStoreError, match="expected_snapshot_id"):
        configure({"snapshot_dir": str(snap), "expected_snapshot_id": "pinned"})


def test_exactly_one_source_is_required(store_path, tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        configure({})
    with pytest.raises(ValueError, match="exactly one"):
        configure({"store_path": str(store_path), "snapshot_dir": str(tmp_path)})


def test_missing_store_is_a_clear_error(tmp_path):
    with pytest.raises(StratumStoreError, match="not found"):
        configure({"store_path": str(tmp_path / "nope.duckdb")})
