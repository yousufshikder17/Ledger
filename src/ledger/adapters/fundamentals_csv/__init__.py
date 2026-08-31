"""Point-in-time fundamental facts supplied as CSV."""

from __future__ import annotations

import csv
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

from ledger.adapters.base import Adapter, CapabilityManifest, TimeWindow
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation
from ledger.schema.payloads import FundamentalFactPayload
from ledger.schema.times import EventTime, KnowledgeTime

__all__ = ["CsvFundamentalsAdapter"]


@dataclass(frozen=True, slots=True)
class _Fact:
    security: str
    concept: str
    value: float
    unit: str
    fiscal_period: str
    period_end: date
    knowledge_time: datetime
    period_type: str


class CsvFundamentalsAdapter(Adapter):
    def __init__(self) -> None:
        self._ctx: AdapterContext | None = None
        self._rows: tuple[_Fact, ...] = ()
        self._poll_watermark: datetime | None = None

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        path = config.get("fundamentals_csv")
        if not path:
            raise ValueError("fundamentals_csv requires 'fundamentals_csv'")
        csv_path = Path(str(path)).expanduser()
        if not csv_path.is_file():
            raise ValueError(f"fundamentals CSV does not exist: {csv_path}")
        self._rows = self._load(csv_path)
        self._ctx = ctx

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        for row in self._rows:
            if window.start <= row.knowledge_time < window.end:
                yield self._observation(row)

    async def poll(self) -> AsyncIterator[Observation]:
        newest = self._poll_watermark
        for row in self._rows:
            if self._poll_watermark is None or row.knowledge_time > self._poll_watermark:
                yield self._observation(row)
                newest = row.knowledge_time if newest is None else max(newest, row.knowledge_time)
        self._poll_watermark = newest

    @staticmethod
    def _load(path: Path) -> tuple[_Fact, ...]:
        required = {
            "security",
            "concept",
            "value",
            "unit",
            "fiscal_period",
            "period_end",
            "knowledge_time",
            "period_type",
        }
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"fundamentals CSV missing columns: {sorted(missing)}")
            rows: list[_Fact] = []
            for line, raw in enumerate(reader, start=2):
                try:
                    period_end = date.fromisoformat(raw["period_end"].strip())
                    knowledge = datetime.fromisoformat(
                        raw["knowledge_time"].strip().replace("Z", "+00:00")
                    )
                    if knowledge.tzinfo is None:
                        raise ValueError("knowledge_time must include a UTC offset")
                    row = _Fact(
                        security=raw["security"].strip(),
                        concept=raw["concept"].strip(),
                        value=float(raw["value"]),
                        unit=raw["unit"].strip(),
                        fiscal_period=raw["fiscal_period"].strip(),
                        period_end=period_end,
                        knowledge_time=knowledge.astimezone(UTC),
                        period_type=raw["period_type"].strip(),
                    )
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"invalid fundamentals row {line}: {exc}") from exc
                if not all((row.security, row.concept, row.unit, row.fiscal_period)):
                    raise ValueError(f"invalid fundamentals row {line}: blank required value")
                if row.period_type not in {"duration", "instant"}:
                    raise ValueError(
                        f"invalid fundamentals row {line}: period_type must be duration or instant"
                    )
                period_stamp = datetime.combine(row.period_end, time.min, tzinfo=UTC)
                if row.knowledge_time < period_stamp:
                    raise ValueError(
                        f"invalid fundamentals row {line}: knowledge_time precedes period_end"
                    )
                rows.append(row)
        return tuple(rows)

    def _observation(self, row: _Fact) -> Observation:
        if self._ctx is None:
            raise RuntimeError("CsvFundamentalsAdapter used before configure()")
        event = datetime.combine(row.period_end, time.min, tzinfo=UTC)
        vintage = row.knowledge_time.isoformat()
        return Observation(
            observation_id=(
                f"fundamental-{row.security}-{row.concept}-{row.period_end.isoformat()}-{vintage}"
            ),
            data_type="fundamental.fact",
            run_id=self._ctx.run_id,
            source_id="user-supplied",
            adapter_id="fundamentals_csv",
            native_entity=row.security,
            security_id=row.security,
            event_time=EventTime.at(event),
            knowledge_time=KnowledgeTime.at(row.knowledge_time),
            vintage_id=vintage,
            license_tag="user-supplied",
            payload=FundamentalFactPayload(
                concept=row.concept,
                value=row.value,
                unit=row.unit,
                fiscal_period=row.fiscal_period,
                period_type=row.period_type,
            ),
        )

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(
            data_types=["fundamental.fact"],
            native_frequency="filing",
            supports_restatement=True,
            coverage_start=min((row.period_end for row in self._rows), default=None),
            entities=sorted({row.security for row in self._rows}) or None,
        )
