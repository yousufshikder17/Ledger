"""Typed payloads for the observation envelope (spec §4.3, §4.4).

Every observation shares one envelope (:class:`~ledger.schema.observation.
Observation`); payloads are typed per ``data_type``. Unknown payload types
are preserved via :class:`GenericPayload`, never dropped (spec §4.1 forward
compatibility) — this is also how cross-project data (e.g. Stratum signal
types) flows through Ledger without a schema fork.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "BarPayload",
    "CorporateActionPayload",
    "CoveragePayload",
    "DelistingPayload",
    "FundamentalFactPayload",
    "GenericPayload",
    "MacroSeriesPayload",
    "ModelRef",
    "Payload",
    "payload_from_fields",
    "payload_to_fields",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class ModelRef:
    """Method + version when a value is derived (spec §4.3 ``derived_by``)."""

    model_id: str
    version: str

    def __str__(self) -> str:
        return f"{self.model_id}@{self.version}"

    @classmethod
    def parse(cls, text: str) -> ModelRef:
        model_id, _, version = text.partition("@")
        return cls(model_id=model_id, version=version or "0")


@runtime_checkable
class Payload(Protocol):
    """A typed payload declares which ``data_type`` it carries; the envelope
    refuses relabeled payloads (spec §4.3)."""

    def data_type(self) -> str: ...


@dataclass(frozen=True, kw_only=True, slots=True)
class BarPayload:
    """``market.bar`` (spec §4.4): OHLCV stored **unadjusted** with an as-of
    adjustment-factor reference — adjustments knowable only by ``t`` apply at
    ``t`` (spec §6.2)."""

    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None
    adjustment_ref: str | None = None
    currency: str = "USD"

    def data_type(self) -> str:
        return "market.bar"


@dataclass(frozen=True, kw_only=True, slots=True)
class CorporateActionPayload:
    """``market.corporate_action`` (spec §4.4, §6.2)."""

    action_type: str  # "split" | "dividend" | "spinoff"
    ratio: float | None = None
    amount: float | None = None
    ex_date: date | None = None
    record_date: date | None = None
    pay_date: date | None = None

    def data_type(self) -> str:
        return "market.corporate_action"


@dataclass(frozen=True, kw_only=True, slots=True)
class DelistingPayload:
    """``market.delisting`` (spec §4.4): the rows survivorship bias erases.
    The engine applies a delisting return instead of dropping the position
    (spec §6.3)."""

    reason: str  # "bankruptcy" | "acquisition" | "merger" | ...
    last_trade_date: date | None = None
    final_value_policy: str = ""

    def data_type(self) -> str:
        return "market.delisting"


@dataclass(frozen=True, kw_only=True, slots=True)
class MacroSeriesPayload:
    """``macro.series`` (spec §4.4): one economic print. ``vintage`` records
    whether this is the first release or a revision; backtests default to
    first-release values (spec §3.4)."""

    value: float
    unit: str
    reference_period: str  # e.g. "2026-Q1", "2026-05"
    vintage: Literal["first_release", "revised"] = "first_release"

    def data_type(self) -> str:
        return "macro.series"


@dataclass(frozen=True, kw_only=True, slots=True)
class FundamentalFactPayload:
    """``fundamental.fact`` (spec §4.4): as-reported accounting facts,
    knowledge_time-gated (filing acceptance, not period end)."""

    concept: str  # e.g. "StockholdersEquity"
    value: float
    unit: str
    fiscal_period: str  # e.g. "2025-FY", "2026-Q1"
    period_type: str = "duration"  # "duration" | "instant"

    def data_type(self) -> str:
        return "fundamental.fact"


@dataclass(frozen=True, kw_only=True, slots=True)
class CoveragePayload:
    """``meta.coverage`` (spec §4.4): source up/down, entities covered, gap
    markers. Gaps are modeled as missing data with an explicit fill policy,
    never as zeros (spec §6.3)."""

    status: str  # "up" | "down" | "gap"
    detail: str = ""
    entities: tuple[str, ...] = ()

    def data_type(self) -> str:
        return "meta.coverage"


@dataclass(frozen=True, kw_only=True, slots=True)
class GenericPayload:
    """A payload of a ``data_type`` this build has no dedicated class for.

    Preserved verbatim, never dropped (spec §4.1). This is the vehicle for
    cross-project observations — e.g. Stratum alt-data signal types read via
    :class:`~ledger.adapters.stratum.StratumAdapter` — whose fields ride
    through Ledger untouched.
    """

    kind: str
    fields: Mapping[str, Any] = field(default_factory=dict)

    def data_type(self) -> str:
        return self.kind


#: data_type -> dedicated payload class (GenericPayload handles the rest).
_TYPED: dict[str, type] = {
    "market.bar": BarPayload,
    "market.corporate_action": CorporateActionPayload,
    "market.delisting": DelistingPayload,
    "macro.series": MacroSeriesPayload,
    "fundamental.fact": FundamentalFactPayload,
    "meta.coverage": CoveragePayload,
}


def payload_to_fields(payload: Payload) -> dict[str, Any]:
    """Flatten a payload to a JSON-serializable dict (store round-trip)."""
    if isinstance(payload, GenericPayload):
        return dict(payload.fields)
    fields = asdict(payload)  # type: ignore[call-overload]
    return {k: (v.isoformat() if isinstance(v, date) else v) for k, v in fields.items()}


def payload_from_fields(data_type: str, fields: Mapping[str, Any]) -> Payload:
    """Rehydrate a payload; unknown ``data_type`` yields :class:`GenericPayload`.

    A known ``data_type`` whose fields do not fit this build's dedicated class
    (e.g. a cross-project row from a Stratum store, or a newer schema minor)
    also falls back to :class:`GenericPayload` — preserved, not dropped
    (spec §4.1).
    """
    cls = _TYPED.get(data_type)
    if cls is None:
        return GenericPayload(kind=data_type, fields=dict(fields))
    kwargs = dict(fields)
    for key in ("ex_date", "record_date", "pay_date", "last_trade_date"):
        if isinstance(kwargs.get(key), str):
            kwargs[key] = date.fromisoformat(kwargs[key])
    if "entities" in kwargs and isinstance(kwargs["entities"], list):
        kwargs["entities"] = tuple(kwargs["entities"])
    try:
        return cls(**kwargs)  # type: ignore[no-any-return]
    except TypeError:
        return GenericPayload(kind=data_type, fields=dict(fields))
