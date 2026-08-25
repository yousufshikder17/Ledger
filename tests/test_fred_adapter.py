"""FredAdapter: ALFRED vintages -> observations (spec 3.3, 3.6, MVP item 3).

All HTTP is stubbed at ``_fetch_json`` (the single network seam); rows still
pass through the **real lookahead guard** and the **real DuckDB store**.
"""

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from ledger.adapters.base import TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.adapters.fred import FredAdapter
from ledger.guard.lookahead import IngestMode, LookaheadGuard
from ledger.store.duckdb_store import DuckDBDataStore

WINDOW = TimeWindow(
    start=datetime(2020, 1, 1, tzinfo=UTC), end=datetime(2026, 8, 1, tzinfo=UTC)
)


class FixedSecrets:
    def __init__(self, values):
        self._values = values

    def get(self, name):
        return self._values.get(name)


def alfred_row(date_, realtime_start, value):
    return {"date": date_, "realtime_start": realtime_start, "value": value}


def make_pages(rows):
    """A single FRED-shaped page containing all rows."""
    return {"observations": list(rows), "count": len(rows)}


def configure_adapter(adapter, series=("UNRATE",)):
    ctx = AdapterContext(
        adapter_id="fred",
        run_id="run-test",
        data_dir=Path("."),
        logger=__import__("logging").getLogger("test"),
        secrets=FixedSecrets({"fred_api_key": "test-key"}),
    )
    asyncio.run(adapter.configure({"series": list(series)}, ctx))
    return ctx


def collect(aiter):
    return asyncio.run(collect_impl(aiter))


async def collect_impl(aiter):
    return [o async for o in aiter]


def test_backfill_maps_vintages_to_pit_fields(monkeypatch):
    adapter = FredAdapter()
    configure_adapter(adapter)

    def fake_fetch(params):
        assert params["series_id"] == "UNRATE"
        return make_pages(
            [
                alfred_row("2026-03-01", "2026-04-03", "4.2"),  # first release
                alfred_row("2026-03-01", "2026-05-08", "4.0"),  # revision
                alfred_row("2026-04-01", "2026-05-01", "4.1"),
            ]
        )

    monkeypatch.setattr(adapter, "_fetch_json", fake_fetch)
    observations = collect(adapter.backfill(WINDOW))
    by_id = {o.observation_id: o for o in observations}
    # One observation per (reference date, vintage); ids are deterministic.
    assert len(by_id) == 3
    first = by_id["fred-UNRATE-2026-03-01-2026-04-03"]
    assert first.knowledge_time.as_datetime() == datetime(2026, 4, 3, tzinfo=UTC)
    assert first.event_time.as_datetime().date().isoformat() == "2026-03-01"
    assert first.vintage_id == "2026-04-03"
    assert first.payload.value == 4.2
    revised = by_id["fred-UNRATE-2026-03-01-2026-05-08"]
    assert revised.payload.value == 4.0


def test_backfill_skips_missing_prints(monkeypatch):
    adapter = FredAdapter()
    configure_adapter(adapter)
    monkeypatch.setattr(
        adapter,
        "_fetch_json",
        lambda params: make_pages([alfred_row("2026-03-01", "2026-04-03", ".")]),
    )
    assert collect(adapter.backfill(WINDOW)) == []


def test_backfilled_rows_pass_the_guard_and_store(tmp_path, monkeypatch):
    """End-to-end: adapter output validates under the provider_vintage basis
    and lands in the store with both vintages intact."""
    adapter = FredAdapter()
    configure_adapter(adapter)
    monkeypatch.setattr(
        adapter,
        "_fetch_json",
        lambda params: make_pages(
            [
                alfred_row("2026-03-01", "2026-04-03", "4.2"),
                alfred_row("2026-03-01", "2026-05-08", "4.0"),
            ]
        ),
    )
    manifest = __import__(
        "ledger.adapters.manifest", fromlist=["parse_manifest"]
    ).parse_manifest(
        {
            "adapter": {
                "id": "fred",
                "family": "macro",
                "version": "0.1.0",
                "schema_version": "1",
                "config_schema": "config.schema.json",
                "license_tag": "fred-terms",
            },
            "pit": {
                "knowledge_time_basis": "provider_vintage",
                "supports_restatement": True,
            },
        }
    )
    guard = LookaheadGuard(now=lambda: datetime(2026, 8, 1, tzinfo=UTC))
    validated = [
        guard.validate(o, manifest=manifest, mode=IngestMode.BACKFILL)
        for o in collect(adapter.backfill(WINDOW))
    ]
    store = DuckDBDataStore(tmp_path / "ledger.duckdb")
    try:
        receipt = store.write(validated, run_id="run-test")
        assert receipt.rows_written == 2
        # PIT read between release and revision sees the FIRST release.
        from ledger.schema.times import AsOf

        seen = list(
            store.read(data_type="macro.series", as_of=AsOf.at(datetime(2026, 4, 15, tzinfo=UTC)))
        )
        assert seen[0].payload.value == 4.2
    finally:
        store.close()


def test_poll_advances_watermark_and_repulls_revisions(monkeypatch):
    adapter = FredAdapter()
    configure_adapter(adapter)
    calls: list[str] = []

    def fake_fetch(params):
        calls.append(params["realtime_start"])
        if len(calls) == 1:
            return make_pages([alfred_row("2026-03-01", "2026-04-03", "4.2")])
        # A revision published after the first watermark.
        return make_pages([alfred_row("2026-03-01", "2026-05-08", "4.0")])

    monkeypatch.setattr(adapter, "_fetch_json", fake_fetch)
    first = collect(adapter.poll())
    assert len(first) == 1
    assert adapter._poll_watermark.isoformat() == "2026-04-03"
    second = collect(adapter.poll())
    assert calls[1] == "2026-04-03"  # resumed from the knowledge-axis checkpoint
    assert second[0].vintage_id == "2026-05-08"
    assert second[0].payload.value == 4.0
    assert adapter._poll_watermark.isoformat() == "2026-05-08"


def test_series_first_release_vs_latest(monkeypatch):
    adapter = FredAdapter()
    configure_adapter(adapter)
    monkeypatch.setattr(
        adapter,
        "_fetch_json",
        lambda params: make_pages(
            [
                alfred_row("2026-03-01", "2026-05-08", "4.0"),
                alfred_row("2026-03-01", "2026-04-03", "4.2"),
            ]
        ),
    )
    first_release = collect(adapter.series(["UNRATE"], WINDOW, "first_release"))
    latest = collect(adapter.series(["UNRATE"], WINDOW, "latest"))
    assert first_release[0].payload.value == 4.2
    assert latest[0].payload.value == 4.0


def test_configure_requires_series_and_secret():
    adapter = FredAdapter()

    class NoSecrets:
        def get(self, name):
            return None

    ctx = AdapterContext(
        adapter_id="fred",
        run_id="r",
        data_dir=Path("."),
        logger=__import__("logging").getLogger("test"),
        secrets=NoSecrets(),
    )
    with pytest.raises(ValueError, match="series"):
        asyncio.run(adapter.configure({}, ctx))
    with pytest.raises(ValueError, match="api_key"):
        asyncio.run(adapter.configure({"series": ["UNRATE"]}, ctx))


def test_capabilities_reflect_configured_series():
    adapter = FredAdapter()
    configure_adapter(adapter, series=("UNRATE", "CPIAUCSL"))
    caps = adapter.capabilities()
    assert caps.data_types == ["macro.series"]
    assert caps.supports_restatement is True
    assert list(caps.entities) == ["UNRATE", "CPIAUCSL"]
