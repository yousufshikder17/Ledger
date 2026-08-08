"""The observation envelope (spec §4.3) — the architectural waist.

Every adapter produces :class:`Observation`; every consumer (normalizer,
store, factor engine, backtest engine, exporters) reads it. Nothing else
crosses the adapter boundary.

Type-level guarantees:

- ``knowledge_time`` is a required, default-less :class:`KnowledgeTime`
  keyword field — it is **impossible to construct a record without it**, and
  impossible to pass an :class:`EventTime` in its place. Point-in-time
  correctness is enforced at the schema level, not by convention (spec §4.1).
- The dataclass is frozen: once constructed, times cannot be swapped or
  edited. Restatements are new vintages, never mutations (spec §3.2 rule 4).
- ``ingest_time`` is core-owned: adapters leave it ``None``; the guarded
  write path stamps it (spec §4.2).

**Shared contract with Stratum:** the two clock fields carry the same names
and semantics as Stratum's envelope; observations read from a Stratum signal
store keep their ``event_time``/``knowledge_time`` bit-for-bit (see
``ledger.adapters.stratum``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import final

from ledger.schema.payloads import ModelRef, Payload
from ledger.schema.times import EventTime, IngestTime, KnowledgeTime, publication_lag

__all__ = ["SCHEMA_VERSION", "Observation", "PointInTimeRecord"]

#: Major.minor of the common schema this codebase speaks (spec §4.1).
SCHEMA_VERSION = "1.0"

_REQUIRED_NONEMPTY = (
    "observation_id",
    "data_type",
    "run_id",
    "source_id",
    "adapter_id",
    "native_entity",
    "license_tag",
)


@final
@dataclass(frozen=True, kw_only=True, slots=True)
class Observation:
    """One schema-valid envelope + typed payload (spec §4.3)."""

    observation_id: str  # ULID
    data_type: str  # e.g. "market.bar", "macro.series", "fundamental.fact"
    run_id: str  # ingestion run / dataset build
    source_id: str  # provider id ("fred", "yahoo")
    adapter_id: str

    #: Adapter's raw entity key (ticker, FRED series id). The adapter owns
    #: provenance; the core's resolver owns identity (spec §3.2 rule 2).
    native_entity: str
    #: Canonical entity id — resolver output; None until resolved (spec §4.5).
    security_id: str | None = None

    #: The two clocks (spec §4.2). Both required, both set by the adapter,
    #: mutually non-interchangeable at the type level.
    event_time: EventTime
    knowledge_time: KnowledgeTime
    #: Set by the core at write time. Audit only; never used for selection.
    ingest_time: IngestTime | None = None
    #: Restatement/revision vintage key. Required (non-empty) for adapters
    #: whose manifest declares restatement support or a provider-vintage
    #: knowledge basis — enforced by the lookahead guard (spec §3.6).
    vintage_id: str = ""

    license_tag: str  # provenance/terms tracked per observation (spec §9.3)
    #: Method + version when the value is computed (spec §4.3).
    derived_by: ModelRef | None = None

    payload: Payload
    extensions: Mapping[str, bytes] = field(default_factory=dict)
    #: Optional opaque native record for audit/replay. Core logic never reads
    #: it (spec §3.2 rule 1).
    raw: bytes | None = None

    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in _REQUIRED_NONEMPTY:
            if not getattr(self, name):
                raise ValueError(f"Observation.{name} must be a non-empty string")
        # The two clocks are enforced at runtime as well as in the type
        # system: an EventTime smuggled into knowledge_time (or vice versa)
        # would silently corrupt the selection axis — refuse it here.
        if not isinstance(self.knowledge_time, KnowledgeTime):
            raise TypeError(
                f"Observation.knowledge_time must be a KnowledgeTime, got "
                f"{type(self.knowledge_time).__name__} (spec §4.2: the clocks are "
                "non-interchangeable)"
            )
        if not isinstance(self.event_time, EventTime):
            raise TypeError(
                f"Observation.event_time must be an EventTime, got "
                f"{type(self.event_time).__name__} (spec §4.2)"
            )
        declared = self.payload.data_type()
        if declared != self.data_type:
            raise ValueError(
                f"payload declares data_type {declared!r} but the envelope says "
                f"{self.data_type!r} — typed payloads may not be relabeled"
            )

    def publication_lag(self) -> timedelta:
        """``knowledge_time - event_time`` — lag is data, not loss (spec §4.2)."""
        return publication_lag(self.event_time, self.knowledge_time)

    # -- Core-side helpers (adapters never call these) ----------------------

    def stamped(self, ingest_time: IngestTime) -> Observation:
        """Return a copy with the core-owned ``ingest_time`` set."""
        return replace(self, ingest_time=ingest_time)

    def resolved(self, security_id: str) -> Observation:
        """Return a copy with the resolver's canonical ``security_id`` attached."""
        return replace(self, security_id=security_id)


#: The same type under the name that says what it is. Every adapter produces
#: it; every consumer reads it (spec §4.1: the load-bearing invariant).
PointInTimeRecord = Observation
