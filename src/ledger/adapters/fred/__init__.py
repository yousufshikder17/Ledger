"""FRED macro adapter (P1, spec §3.3) — the reference PIT/restatement
implementation.

Economic series with **ALFRED vintages**: ``knowledge_time = release date of
that vintage``, ``event_time = reference period``, and every revision is a
new vintage (GDP and employment prints get revised for years). ``series()``
defaults to ``first_release`` — what a researcher actually knew at the time;
opting into ``latest`` is an explicit, logged choice the validity gate notes
on the scorecard (spec §3.4).

The provider SDK (``fredapi``-style) is optional (``ledger[fred]``) and
imported only inside methods.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal

from ledger.adapters.base import CapabilityManifest, MacroAdapter, TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation

__all__ = ["FredAdapter"]


class FredAdapter(MacroAdapter):
    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self._series_ids: tuple[str, ...] = ()

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        series_ids = config.get("series")
        if not series_ids:
            raise ValueError("fred requires a non-empty 'series' list")
        if ctx.secrets is None or ctx.secrets.get("fred_api_key") is None:
            raise ValueError("fred requires the 'fred_api_key' secret")
        self._series_ids = tuple(series_ids)
        self._ctx = ctx

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        raise NotImplementedError(
            "MVP item 3: ALFRED vintages — one observation per (series, "
            "reference_period, vintage); knowledge_time = vintage release date; "
            "vintage_id = ALFRED realtime start (provider_vintage basis, §3.6)"
        )
        yield  # pragma: no cover

    async def poll(self) -> AsyncIterator[Observation]:
        raise NotImplementedError("MVP item 3: new releases + revisions as new vintages")
        yield  # pragma: no cover

    async def series(
        self,
        ids: list[str],
        window: TimeWindow,
        vintage: Literal["first_release", "latest"] = "first_release",
    ) -> AsyncIterator[Observation]:
        raise NotImplementedError(
            "MVP item 3: vintage-scoped series read (default first_release — "
            "the honest choice for backtests, spec §3.4)"
        )
        yield  # pragma: no cover

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(
            data_types=["macro.series"],
            native_frequency="release-calendar",
            supports_restatement=True,
            entities=list(self._series_ids) or None,
        )
