import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ledger.adapters.base import TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.adapters.fundamentals_csv import CsvFundamentalsAdapter


def collect(source):
    async def run():
        return [row async for row in source]

    return asyncio.run(run())


def configure(adapter, path):
    context = AdapterContext(
        adapter_id="fundamentals_csv",
        run_id="run-test",
        data_dir=Path("."),
        logger=logging.getLogger("test"),
    )
    asyncio.run(adapter.configure({"fundamentals_csv": str(path)}, context))


def test_backfill_preserves_period_and_publication_clocks(tmp_path):
    path = tmp_path / "facts.csv"
    path.write_text(
        "security,concept,value,unit,fiscal_period,period_end,knowledge_time,period_type\n"
        "AAA,StockholdersEquity,50,USD,2025-FY,2025-12-31,2026-02-15T16:30:00Z,instant\n",
        encoding="utf-8",
    )
    adapter = CsvFundamentalsAdapter()
    configure(adapter, path)

    rows = collect(
        adapter.backfill(
            TimeWindow(
                start=datetime(2026, 1, 1, tzinfo=UTC),
                end=datetime(2026, 3, 1, tzinfo=UTC),
            )
        )
    )

    assert len(rows) == 1
    assert rows[0].event_time.as_datetime() == datetime(2025, 12, 31, tzinfo=UTC)
    assert rows[0].knowledge_time.as_datetime() == datetime(2026, 2, 15, 16, 30, tzinfo=UTC)
    assert rows[0].payload.concept == "StockholdersEquity"
    assert rows[0].payload.period_type == "instant"
    assert rows[0].vintage_id == "2026-02-15T16:30:00+00:00"


def test_rejects_facts_without_honest_publication_time(tmp_path):
    path = tmp_path / "facts.csv"
    path.write_text(
        "security,concept,value,unit,fiscal_period,period_end,knowledge_time,period_type\n"
        "AAA,Assets,100,USD,2025-FY,2025-12-31,2025-12-01T00:00:00Z,instant\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="knowledge_time precedes period_end"):
        configure(CsvFundamentalsAdapter(), path)
