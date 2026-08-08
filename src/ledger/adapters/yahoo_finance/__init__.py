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
from typing import Any

from ledger.adapters.base import Bar, CapabilityManifest, MarketDataAdapter, TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation

__all__ = ["YahooFinanceAdapter"]


class YahooFinanceAdapter(MarketDataAdapter):
    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self._tickers: tuple[str, ...] = ()

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        tickers = config.get("tickers")
        if not tickers:
            raise ValueError("yahoo_finance requires a non-empty 'tickers' list")
        self._tickers = tuple(tickers)
        self._ctx = ctx

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        raise NotImplementedError(
            "MVP item 2: daily OHLCV + splits/dividends via yfinance-style HTTP; "
            "knowledge_time = bar close (publication basis); unadjusted prices + "
            "as-of adjustment factors (spec §6.2)"
        )
        yield  # pragma: no cover  (async-generator marker)

    async def poll(self) -> AsyncIterator[Observation]:
        raise NotImplementedError("MVP item 2: incremental daily pull")
        yield  # pragma: no cover

    async def bars(self, ids: list[str], window: TimeWindow) -> AsyncIterator[Bar]:
        raise NotImplementedError("MVP item 2: typed bar iterator")
        yield  # pragma: no cover

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(
            data_types=["market.bar", "market.corporate_action"],
            native_frequency="daily",
            supports_restatement=False,
            entities=list(self._tickers) or None,
        )
