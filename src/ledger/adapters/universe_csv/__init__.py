"""CSV-backed point-in-time universe adapter (P1, spec §3.4) — the keystone
of survivorship control (spec §6.3).

Consumes an index-constituent history file with columns
``(universe_id, security, added_date, removed_date, knowledge_date)`` and
answers "who was a member as known on date D" — INCLUDING names later
delisted, EXCLUDING names not yet added-as-known. The hardest data-sourcing
problem in the project (spec §11 risk 1): free sources give only current
constituents, which is the exact trap this adapter exists to prevent; its
docs must state coverage limits plainly.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import date
from typing import Any

from ledger.adapters.base import (
    CapabilityManifest,
    TimeWindow,
    UniverseAdapter,
    UniverseSpec,
)
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation

__all__ = ["CsvUniverseAdapter"]


class CsvUniverseAdapter(UniverseAdapter):
    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self._path: str | None = None

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        path = config.get("membership_csv")
        if not path:
            raise ValueError("universe_csv requires 'membership_csv'")
        self._path = path
        self._ctx = ctx

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        raise NotImplementedError(
            "MVP item 4: emit membership-change observations; knowledge_time = "
            "the date the change was announced/knowable, not the effective date"
        )
        yield  # pragma: no cover

    async def poll(self) -> AsyncIterator[Observation]:
        raise NotImplementedError("MVP item 4: incremental membership updates")
        yield  # pragma: no cover

    async def members_as_of(self, as_of: date, definition: UniverseSpec) -> list[str]:
        raise NotImplementedError(
            "MVP item 4: rows where added<=as_of<removed AND knowledge_date<=as_of "
            "— including since-delisted names (spec §6.3 rule 1)"
        )

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(
            data_types=["meta.coverage"],
            native_frequency="event-driven",
            supports_restatement=False,
        )
