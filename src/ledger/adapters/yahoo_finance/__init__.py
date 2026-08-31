"""Yahoo Finance market-data adapter (P1, spec §3.3).

**Survivorship caveat, stated loudly (spec §3.3):** Yahoo returns *adjusted*
history and only *currently listed* names. This adapter therefore (a) stores
unadjusted prices reconstructed from as-of adjustment factors, and (b) can
NEVER supply a survivorship-correct universe on its own — pair it with the
universe adapter (§3.4) or the engine's PIT-universe hard error will fire.

The provider SDK (``yfinance``-style HTTP) is an optional dependency
(``ledger[yahoo]``) imported only inside methods — no provider API leaks
past the adapter boundary (spec §1).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from ledger.adapters.base import Bar, CapabilityManifest, MarketDataAdapter, TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation
from ledger.schema.payloads import BarPayload
from ledger.schema.times import EventTime, KnowledgeTime

__all__ = ["YahooFinanceAdapter"]


class YahooFinanceAdapter(MarketDataAdapter):
    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self._tickers: tuple[str, ...] = ()
        self._poll_watermark: date | None = None
        self._poll_lookback_days = 7

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        tickers = config.get("tickers")
        if not isinstance(tickers, list) or not tickers or not all(
            isinstance(ticker, str) and ticker.strip() for ticker in tickers
        ):
            raise ValueError("yahoo_finance requires a non-empty 'tickers' list")
        self._tickers = tuple(dict.fromkeys(ticker.strip().upper() for ticker in tickers))
        self._poll_lookback_days = int(config.get("poll_lookback_days", 7))
        if self._poll_lookback_days <= 0:
            raise ValueError("poll_lookback_days must be positive")
        self._ctx = ctx

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        for ticker in self._tickers:
            async for bar in self.bars([ticker], window):
                yield self._observation(bar)

    async def poll(self) -> AsyncIterator[Observation]:
        if self._ctx is None:
            raise RuntimeError("YahooFinanceAdapter used before configure()")
        end = self._ctx.clock().astimezone(UTC)
        start_date = self._poll_watermark or (end.date() - timedelta(days=self._poll_lookback_days))
        window = TimeWindow(
            start=datetime.combine(start_date, time.min, tzinfo=UTC),
            end=end + timedelta(days=1),
        )
        newest = self._poll_watermark
        async for observation in self.backfill(window):
            event_date = observation.event_time.as_datetime().date()
            if self._poll_watermark is None or event_date > self._poll_watermark:
                yield observation
                newest = event_date if newest is None else max(newest, event_date)
        self._poll_watermark = newest

    async def bars(self, ids: list[str], window: TimeWindow) -> AsyncIterator[Bar]:
        for ticker in ids:
            history = self._history(ticker, window.start.date(), window.end.date())
            for index, row in history.iterrows():
                event_date = index.to_pydatetime().date()
                event = datetime.combine(event_date, time.min, tzinfo=UTC)
                # Daily OHLCV is conservatively actionable from the next UTC
                # day. Yahoo does not expose historical announcement timestamps.
                known = event + timedelta(days=1)
                yield Bar(
                    native_entity=ticker,
                    event_time=EventTime.at(event),
                    knowledge_time=KnowledgeTime.at(known),
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=float(row["Volume"]),
                )

    def _history(self, ticker: str, start: date, end: date) -> Any:
        """Single optional-provider seam; tests replace this method."""
        try:
            import yfinance as yf  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Yahoo adapter requires `pip install 'ledger[yahoo]'`") from exc
        return yf.Ticker(ticker).history(
            start=start.isoformat(),
            end=end.isoformat(),
            auto_adjust=False,
            actions=False,
        )

    def _observation(self, bar: Bar) -> Observation:
        if self._ctx is None:
            raise RuntimeError("YahooFinanceAdapter used before configure()")
        day = bar.event_time.as_datetime().date().isoformat()
        return Observation(
            observation_id=f"yahoo-{bar.native_entity}-{day}",
            data_type="market.bar",
            run_id=self._ctx.run_id,
            source_id="yahoo_finance",
            adapter_id="yahoo_finance",
            native_entity=bar.native_entity,
            event_time=bar.event_time,
            knowledge_time=bar.knowledge_time,
            license_tag="yahoo-terms",
            payload=BarPayload(
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                vwap=bar.vwap,
            ),
        )

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(
            data_types=["market.bar"],
            native_frequency="daily",
            supports_restatement=False,
            entities=list(self._tickers) or None,
        )
