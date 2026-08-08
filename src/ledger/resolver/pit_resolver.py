"""PIT entity resolver v0 (spec §4.5, MVP item 5).

Maps native keys (ticker, FRED series id) to canonical ``security_id``,
**PIT-aware** because identity itself changes: ticker reuse, symbol changes,
mergers, CUSIP/FIGI changes. The mapping is bitemporal — "what did ``AAPL``
refer to *as of* that date?" — which prevents the subtle lookahead of
applying *today's* ticker→company mapping to historical prices. Ambiguity is
preserved with confidence, not forced. Resolver tables are versioned data,
never hardcoded.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from ledger.schema.times import AsOf, KnowledgeTime

__all__ = ["EntityResolver", "MappingEntry", "Resolution", "StaticTableResolver"]


@dataclass(frozen=True, kw_only=True, slots=True)
class Resolution:
    security_id: str
    confidence: float  # (0, 1]; ambiguity preserved, not forced
    detail: str = ""


@dataclass(frozen=True, kw_only=True, slots=True)
class MappingEntry:
    """One row of a versioned resolver table: ``native_key`` meant
    ``security_id`` for events in [valid_from, valid_to), and this mapping
    itself was knowable from ``knowledge_time`` (bitemporal, spec §4.5)."""

    native_key: str
    kind: str  # "ticker" | "fred_series" | "cik" | ...
    security_id: str
    valid_from_ns: int
    valid_to_ns: int | None  # None = still valid
    knowledge_time: KnowledgeTime
    confidence: float = 1.0


class EntityResolver(ABC):
    @abstractmethod
    def resolve(
        self, native_key: str, *, kind: str, event_time_ns: int, as_of: AsOf
    ) -> list[Resolution]:
        """Candidate canonical ids for ``native_key`` at ``event_time``,
        using only mappings knowable at ``as_of``. Empty list = unresolved
        (kept, flagged — never guessed)."""


class StaticTableResolver(EntityResolver):
    """v0: an in-memory bitemporal table loaded from versioned data files."""

    def __init__(self, entries: Sequence[MappingEntry]) -> None:
        self._entries = list(entries)

    def resolve(
        self, native_key: str, *, kind: str, event_time_ns: int, as_of: AsOf
    ) -> list[Resolution]:
        matches = [
            e
            for e in self._entries
            if e.native_key == native_key
            and e.kind == kind
            and e.knowledge_time.knowable(as_of)
            and e.valid_from_ns <= event_time_ns
            and (e.valid_to_ns is None or event_time_ns < e.valid_to_ns)
        ]
        return sorted(
            (
                Resolution(
                    security_id=e.security_id,
                    confidence=e.confidence,
                    detail=f"{kind}:{native_key}",
                )
                for e in matches
            ),
            key=lambda r: -r.confidence,
        )
