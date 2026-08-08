"""Parquet panel exporter (spec §3.5, §4.8 analytics export).

Materializes a (security × date × field) panel at a **fixed as_of** for
notebooks, stamping the ``as_of`` + source vintages used. Like every output
adapter it consumes ``ScoredResult`` for result exports — there is no SDK
path that emits a backtest result without its scorecard (spec §7.4) — and it
honors ``license_tag`` export policy (spec §9.3).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from ledger.adapters.base import CapabilityManifest, OutputAdapter, TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation

__all__ = ["ParquetPanelExporter"]


class ParquetPanelExporter(OutputAdapter):
    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        self._ctx = ctx

    async def export(self, request: dict[str, Any]) -> None:
        raise NotImplementedError(
            "MVP item 1/9: pivot as_of-scoped store reads into a Parquet panel; "
            "stamp as_of + source vintages in the panel's metadata"
        )

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        raise NotImplementedError("output adapters ingest nothing")
        yield  # pragma: no cover

    async def poll(self) -> AsyncIterator[Observation]:
        raise NotImplementedError("output adapters ingest nothing")
        yield  # pragma: no cover

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(data_types=[], native_frequency="n/a", supports_restatement=False)
