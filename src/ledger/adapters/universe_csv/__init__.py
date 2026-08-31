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

import csv
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ledger.adapters.base import (
    CapabilityManifest,
    TimeWindow,
    UniverseAdapter,
    UniverseSpec,
)
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation
from ledger.schema.payloads import GenericPayload
from ledger.schema.times import EventTime, KnowledgeTime

__all__ = ["CsvUniverseAdapter"]


@dataclass(frozen=True, slots=True)
class _Membership:
    universe_id: str
    security: str
    added: date
    removed: date | None
    knowledge: date


class CsvUniverseAdapter(UniverseAdapter):
    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self._path: Path | None = None
        self._rows: tuple[_Membership, ...] = ()
        self._poll_watermark: date | None = None

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        path = config.get("membership_csv")
        if not path:
            raise ValueError("universe_csv requires 'membership_csv'")
        self._path = Path(str(path)).expanduser()
        if not self._path.is_file():
            raise ValueError(f"universe membership CSV does not exist: {self._path}")
        self._rows = self._load(self._path)
        self._ctx = ctx

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        for row in self._rows:
            stamp = datetime.combine(row.knowledge, datetime.min.time(), tzinfo=UTC)
            if window.start <= stamp < window.end:
                yield self._observation(row)

    async def poll(self) -> AsyncIterator[Observation]:
        newest = self._poll_watermark
        for row in self._rows:
            if self._poll_watermark is None or row.knowledge > self._poll_watermark:
                yield self._observation(row)
                newest = row.knowledge if newest is None else max(newest, row.knowledge)
        self._poll_watermark = newest

    async def members_as_of(self, as_of: date, definition: UniverseSpec) -> list[str]:
        return sorted(
            {
                row.security
                for row in self._rows
                if row.universe_id == definition.id
                and row.knowledge <= as_of
                and row.added <= as_of
                and (row.removed is None or as_of < row.removed)
            }
        )

    @staticmethod
    def _load(path: Path) -> tuple[_Membership, ...]:
        required = {
            "universe_id",
            "security",
            "added_date",
            "removed_date",
            "knowledge_date",
        }
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"universe membership CSV missing columns: {sorted(missing)}")
            rows: list[_Membership] = []
            for line, raw in enumerate(reader, start=2):
                try:
                    removed = raw["removed_date"].strip()
                    row = _Membership(
                        universe_id=raw["universe_id"].strip(),
                        security=raw["security"].strip(),
                        added=date.fromisoformat(raw["added_date"].strip()),
                        removed=date.fromisoformat(removed) if removed else None,
                        knowledge=date.fromisoformat(raw["knowledge_date"].strip()),
                    )
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"invalid universe membership row {line}: {exc}") from exc
                if not row.universe_id or not row.security:
                    raise ValueError(f"invalid universe membership row {line}: blank id")
                if row.removed is not None and row.removed <= row.added:
                    raise ValueError(
                        f"invalid universe membership row {line}: "
                        "removed_date must follow added_date"
                    )
                rows.append(row)
        return tuple(rows)

    def _observation(self, row: _Membership) -> Observation:
        if self._ctx is None:
            raise RuntimeError("CsvUniverseAdapter used before configure()")
        added = datetime.combine(row.added, datetime.min.time(), tzinfo=UTC)
        known = datetime.combine(row.knowledge, datetime.min.time(), tzinfo=UTC)
        return Observation(
            observation_id=(
                f"universe-{row.universe_id}-{row.security}-{row.added.isoformat()}-"
                f"{row.knowledge.isoformat()}"
            ),
            data_type="universe.membership",
            run_id=self._ctx.run_id,
            source_id="user-supplied",
            adapter_id="universe_csv",
            native_entity=row.security,
            security_id=row.security,
            event_time=EventTime.at(added),
            knowledge_time=KnowledgeTime.at(known),
            vintage_id=row.knowledge.isoformat(),
            license_tag="user-supplied",
            payload=GenericPayload(
                kind="universe.membership",
                fields={
                    "universe_id": row.universe_id,
                    "added_date": row.added.isoformat(),
                    "removed_date": row.removed.isoformat() if row.removed else None,
                },
            ),
        )

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(
            data_types=["universe.membership"],
            native_frequency="event-driven",
            supports_restatement=False,
            coverage_start=min((row.added for row in self._rows), default=None),
            entities=sorted({row.security for row in self._rows}) or None,
        )
