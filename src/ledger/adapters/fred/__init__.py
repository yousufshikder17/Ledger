"""FRED macro adapter (P1, spec §3.3) — the reference PIT/restatement
implementation.

Economic series with **ALFRED vintages**: ``knowledge_time = release date of
that vintage``, ``event_time = reference period``, and every revision is a
new vintage (GDP and employment prints get revised for years). ``series()``
defaults to ``first_release`` — what a researcher actually knew at the time;
opting into ``latest`` is an explicit, logged choice the validity gate notes
on the scorecard (spec §3.4).

Data path: the FRED/ALFRED REST API
(``https://api.stlouisfed.org/fred/series/observations``) with a wide
``realtime_start`` window returns **one row per (reference date, vintage)**;
each row's ``realtime_start`` is the day that vintage became public — the
provider's own knowledge stamp, which is exactly what the guard demands for
a ``provider_vintage`` manifest (§3.6). Missing prints (ALFRED's ``"."``)
are skipped, never stored as zeros.

The HTTP client (``httpx``, a core dependency) is imported lazily and the
fetch seam (:meth:`FredAdapter._fetch_json`) is the single point tests stub,
so no test touches the network.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from typing import Any, Literal, cast

from ledger.adapters.base import CapabilityManifest, MacroAdapter, TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation
from ledger.schema.payloads import MacroSeriesPayload
from ledger.schema.times import EventTime, KnowledgeTime

__all__ = ["FredAdapter"]

_API_URL = "https://api.stlouisfed.org/fred/series/observations"
_PAGE_LIMIT = 10000  # FRED API maximum page size


class FredAdapter(MacroAdapter):
    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self._series_ids: tuple[str, ...] = ()
        self._unit: str = ""
        #: poll() checkpoint on the knowledge axis (a date: ALFRED realtime start).
        self._poll_watermark: date | None = None

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        series_ids = config.get("series")
        if not series_ids:
            raise ValueError("fred requires a non-empty 'series' list")
        if ctx.secrets is None or ctx.secrets.get("fred_api_key") is None:
            raise ValueError("fred requires the 'fred_api_key' secret")
        self._series_ids = tuple(series_ids)
        self._unit = str(config.get("unit", ""))
        self._ctx = ctx

    # -- provider access ------------------------------------------------------

    def _fetch_json(self, params: dict[str, Any]) -> dict[str, Any]:
        """Single network seam — tests monkeypatch this."""
        import httpx

        assert self._ctx is not None
        api_key = self._ctx.secrets.get("fred_api_key") if self._ctx.secrets else None
        response = httpx.get(_API_URL, params={"file_type": "json", "api_key": api_key, **params})
        response.raise_for_status()
        return cast(dict[str, Any], response.json())

    def _vintage_rows(
        self, series_id: str, realtime_start: str, realtime_end: str
    ) -> list[dict[str, Any]]:
        """All (reference_date, vintage) rows whose realtime period intersects
        ``[realtime_start, realtime_end]``, paginated."""
        rows: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = self._fetch_json(
                {
                    "series_id": series_id,
                    "realtime_start": realtime_start,
                    "realtime_end": realtime_end,
                    "limit": _PAGE_LIMIT,
                    "offset": offset,
                }
            )
            observations = page.get("observations", [])
            rows.extend(observations)
            count = int(page.get("count", 0))
            offset += len(observations)
            if not observations or offset >= count:
                break
        return rows

    # -- row construction ------------------------------------------------------

    def _observation(self, series_id: str, row: dict[str, Any]) -> Observation | None:
        """Map one ALFRED row to an observation. Returns ``None`` for missing
        prints (``"."``): gaps are absent data, never zeros (spec §6.3)."""
        value_text = str(row.get("value", "."))
        if value_text == ".":
            return None
        reference = date.fromisoformat(str(row["date"]))
        vintage = str(row["realtime_start"])
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("FredAdapter used before configure()")
        return Observation(
            observation_id=f"fred-{series_id}-{reference.isoformat()}-{vintage}",
            data_type="macro.series",
            run_id=ctx.run_id,
            source_id="fred",
            adapter_id="fred",
            security_id=f"MACRO-{series_id}",
            native_entity=series_id,
            event_time=EventTime.at(
                datetime(reference.year, reference.month, reference.day, tzinfo=UTC)
            ),
            # The provider's own stamp: the day this vintage became public.
            knowledge_time=KnowledgeTime.at(
                datetime.fromisoformat(f"{vintage}T00:00:00+00:00")
            ),
            vintage_id=vintage,
            license_tag="fred-terms",
            payload=MacroSeriesPayload(
                value=float(value_text),
                unit=self._unit or "index",
                reference_period=reference.isoformat(),
            ),
        )

    # -- ingestion -------------------------------------------------------------

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        """Historical pull: every ALFRED vintage knowable in ``window``.

        ``knowledge_time`` comes from the provider's realtime stamps — never
        from ingestion time — so the guard's now-stamp rule sees honest
        history (spec §3.6).
        """
        start = window.start.date().isoformat()
        end = window.end.date().isoformat()
        for series_id in self._series_ids:
            for row in self._vintage_rows(series_id, start, end):
                observation = self._observation(series_id, row)
                if observation is not None:
                    yield observation

    async def poll(self) -> AsyncIterator[Observation]:
        """Incremental pull: vintages published since the last checkpoint,
        including revisions (each arrives as a new vintage)."""
        since = (self._poll_watermark or date(1776, 7, 4)).isoformat()
        today = datetime.now(UTC).date().isoformat()
        newest: date | None = self._poll_watermark
        for series_id in self._series_ids:
            for row in self._vintage_rows(series_id, since, today):
                observation = self._observation(series_id, row)
                if observation is None:
                    continue
                stamp = date.fromisoformat(observation.vintage_id)
                newest = stamp if newest is None else max(newest, stamp)
                yield observation
        self._poll_watermark = newest
        if newest is not None:
            logging.getLogger("ledger.adapters.fred").debug(
                "fred poll watermark advanced to %s", newest.isoformat()
            )

    async def series(
        self,
        ids: list[str],
        window: TimeWindow,
        vintage: Literal["first_release", "latest"] = "first_release",
    ) -> AsyncIterator[Observation]:
        """Vintage-scoped read. ``first_release`` keeps only each reference
        period's earliest vintage — what was actually known at the time (the
        honest default for backtests, spec §3.4); ``latest`` keeps the newest."""
        chosen: dict[tuple[str, str], tuple[str, Observation]] = {}
        async for observation in self._backfill_filtered(ids, window):
            payload = observation.payload
            if not isinstance(payload, MacroSeriesPayload):
                continue
            key = (observation.native_entity, payload.reference_period)
            incumbent = chosen.get(key)
            if (
                incumbent is None
                or (vintage == "first_release" and observation.vintage_id < incumbent[0])
                or (vintage == "latest" and observation.vintage_id > incumbent[0])
            ):
                chosen[key] = (observation.vintage_id, observation)
        for _, (_, observation) in sorted(chosen.items()):
            yield observation

    async def _backfill_filtered(
        self, ids: list[str], window: TimeWindow
    ) -> AsyncIterator[Observation]:
        saved = self._series_ids
        try:
            self._series_ids = tuple(ids)
            async for observation in self.backfill(window):
                yield observation
        finally:
            self._series_ids = saved

    # -- metadata ---------------------------------------------------------------

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(
            data_types=["macro.series"],
            native_frequency="release-calendar",
            supports_restatement=True,
            entities=list(self._series_ids) or None,
        )

