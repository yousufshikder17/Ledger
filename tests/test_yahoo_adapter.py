import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from ledger.adapters.base import TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.adapters.yahoo_finance import YahooFinanceAdapter


def collect(source):
    async def run():
        return [row async for row in source]

    return asyncio.run(run())


def configure(adapter, *, tickers=None, now=None):
    now = now or datetime(2024, 1, 10, 12, tzinfo=UTC)
    context = AdapterContext(
        adapter_id="yahoo_finance",
        run_id="run-test",
        data_dir=Path("."),
        logger=logging.getLogger("test"),
        clock=lambda: now,
    )
    asyncio.run(adapter.configure({"tickers": tickers or ["aapl"]}, context))


def history():
    return pd.DataFrame(
        {
            "Open": [100.0, 102.0],
            "High": [103.0, 104.0],
            "Low": [99.0, 101.0],
            "Close": [102.0, 103.0],
            "Volume": [1_000_000, 1_100_000],
            "Dividends": [0.0, 0.25],
            "Stock Splits": [2.0, 0.0],
        },
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )


def test_backfill_emits_unadjusted_daily_bars(monkeypatch):
    adapter = YahooFinanceAdapter()
    configure(adapter)
    monkeypatch.setattr(adapter, "_history", lambda ticker, start, end: history())
    rows = collect(
        adapter.backfill(
            TimeWindow(
                start=datetime(2024, 1, 1, tzinfo=UTC),
                end=datetime(2024, 1, 5, tzinfo=UTC),
            )
        )
    )
    assert [row.observation_id for row in rows] == [
        "yahoo-AAPL-2024-01-02",
        "yahoo-AAPL-2024-01-03",
        "yahoo-AAPL-2024-01-02-split",
        "yahoo-AAPL-2024-01-03-dividend",
    ]
    assert rows[0].payload.close == 102.0
    assert rows[0].payload.adjustment_ref is None
    assert rows[0].knowledge_time.as_datetime() == datetime(2024, 1, 3, tzinfo=UTC)


def test_poll_does_not_repeat_the_same_daily_bar(monkeypatch):
    adapter = YahooFinanceAdapter()
    configure(adapter)
    monkeypatch.setattr(adapter, "_history", lambda ticker, start, end: history())
    assert len(collect(adapter.poll())) == 4
    assert collect(adapter.poll()) == []


def test_config_validation():
    context = AdapterContext(
        adapter_id="yahoo_finance",
        run_id="run-test",
        data_dir=Path("."),
        logger=logging.getLogger("test"),
    )
    with pytest.raises(ValueError, match="tickers"):
        asyncio.run(YahooFinanceAdapter().configure({"tickers": []}, context))
    with pytest.raises(ValueError, match="lookback"):
        asyncio.run(
            YahooFinanceAdapter().configure(
                {"tickers": ["AAPL"], "poll_lookback_days": 0}, context
            )
        )
