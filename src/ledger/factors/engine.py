"""Factor engine (spec §4.6 mechanics) — signal → exposure, point-in-time.

For each rebalance date ``t``, the engine queries the store with
``as_of = t − embargo`` and computes exposures only from
``knowledge_time <= as_of`` rows. There is **no engine API that reads the
future** — ``as_of`` is threaded through every store call, and the transform
library (:mod:`ledger.factors.transforms`) has no whole-sample entry points.

Per input, each security contributes its **latest event-time value** knowable
at the embargoed ``as_of`` (the store already resolves the latest vintage per
key; the engine collapses the event axis to "the value in force at t").
Non-numeric columns (e.g. sector labels from a ``universe.sector`` input)
are carried alongside as labels for the neutralization ops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from ledger.factors.definition import FactorDefinition
from ledger.factors.transforms import apply_op, ols_residualize
from ledger.schema.payloads import (
    BarPayload,
    FundamentalFactPayload,
    GenericPayload,
    MacroSeriesPayload,
)
from ledger.schema.times import AsOf
from ledger.store.interface import DataStore

__all__ = ["Exposure", "FactorEngine"]

#: Input-spec family keys -> the ``data_type`` they name in factor YAML
#: (e.g. ``- market: market.bar``). Values are taken verbatim.
_FAMILY_KEYS = ("market", "fundamental", "macro", "universe", "signal", "custom")


@dataclass(frozen=True, kw_only=True, slots=True)
class Exposure:
    """One factor value for one security at one rebalance date."""

    factor_id: str
    security_id: str
    as_of: AsOf
    value: float


def _embargo_delta(text: str) -> timedelta:
    if text.endswith("d"):
        return timedelta(days=int(text[:-1]))
    raise ValueError(f"unsupported embargo {text!r} (expected e.g. '1d')")


def _data_type(spec: dict[str, Any]) -> str:
    for key in _FAMILY_KEYS:
        if key in spec:
            return str(spec[key])
    raise ValueError(
        f"factor input {spec!r} declares no family key (expected one of {_FAMILY_KEYS})"
    )


def _numeric_value(observation: Any, field: str | None) -> float | None:
    """Extract a float from an observation's payload; ``None`` when this row
    does not carry the requested numeric datum."""
    payload = observation.payload
    if isinstance(payload, BarPayload):
        attr = field or "close"
        if not hasattr(payload, attr):
            raise ValueError(f"market.bar has no field {attr!r}")
        return float(getattr(payload, attr))
    if isinstance(payload, MacroSeriesPayload):
        return float(payload.value)
    if isinstance(payload, FundamentalFactPayload):
        return float(payload.value)
    if isinstance(payload, GenericPayload):
        raw = payload.fields.get(field) if field else None
        if isinstance(raw, bool):
            return None
        if isinstance(raw, (int, float)):
            return float(raw)
        return None
    return None


def _label_value(observation: Any, field: str | None) -> str | None:
    """Extract a categorical label (for neutralization), if any."""
    payload = observation.payload
    if isinstance(payload, GenericPayload):
        raw = payload.fields.get(field) if field else None
        return raw if isinstance(raw, str) else None
    return None


class FactorEngine:
    def __init__(self, *, store: DataStore) -> None:
        self._store = store

    # -- PIT reads -------------------------------------------------------------

    def _read_input(
        self, spec: dict[str, Any], as_of: AsOf
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Latest-in-force values per security for one declared input.

        Returns ``(numeric_by_security, label_by_security)``. Per security we
        keep the row with the greatest ``event_time`` among rows knowable at
        ``as_of`` — the store guarantees vintage correctness per key.
        """
        data_type = _data_type(spec)
        concept = spec.get("concept")
        field = spec.get("field")
        latest_ns: dict[str, int] = {}
        numeric: dict[str, float] = {}
        labels: dict[str, str] = {}
        for obs in self._store.read(data_type=data_type, as_of=as_of):
            sid = obs.security_id or obs.native_entity
            if concept is not None:
                payload = obs.payload
                if not isinstance(payload, FundamentalFactPayload):
                    continue
                if payload.concept != concept:
                    continue
            ns = obs.event_time.ns
            if sid in latest_ns and ns < latest_ns[sid]:
                continue  # an older event than the one already in force
            value = _numeric_value(obs, field)
            label = None if value is not None else _label_value(obs, field)
            if value is None and label is None:
                continue  # this input did not request/produce this datum
            latest_ns[sid] = ns
            if value is not None:
                numeric[sid] = value
            else:
                assert label is not None
                labels[sid] = label
        return numeric, labels

    # -- evaluation --------------------------------------------------------------

    def exposures_at(self, factor: FactorDefinition, t: AsOf) -> list[Exposure]:
        """Cross-sectional exposures at rebalance date ``t``.

        Reads each declared input via ``store.read(as_of=t - embargo)``,
        aligns securities across inputs, then applies the declarative
        transform pipeline within THIS cross-section only.
        """
        as_of = t.less_embargo(_embargo_delta(factor.pit.embargo))
        columns: list[tuple[dict[str, float], dict[str, str]]] = [
            self._read_input(spec, as_of) for spec in factor.inputs
        ]
        if not columns:
            return []

        # Intersect securities across the NUMERIC inputs; label-only inputs
        # (e.g. universe.sector) carry no values and must not shrink the
        # cross-section to zero.
        numeric_sets = [set(numeric) for numeric, _ in columns if numeric]
        if not numeric_sets:
            return []
        security_ids = set.intersection(*numeric_sets)
        ordered = sorted(security_ids)

        working = [columns[0][0][sid] for sid in ordered]
        pending = [
            [numeric[sid] for sid in ordered]
            for numeric, _ in columns[1:]
            if numeric  # skip label-only inputs (they carry no ratio operand)
        ]
        sector_labels: dict[str, str] = {}
        for _, labels in columns:
            sector_labels.update(labels)
        label_column = [sector_labels.get(sid, "") for sid in ordered]

        for step in factor.transform:
            op = step.op
            params = dict(step.params)
            if op == "ratio":
                if not pending:
                    raise ValueError(
                        f"factor {factor.id!r}: 'ratio' needs a second declared input"
                    )
                denominator = pending.pop(0)
                working = apply_op("ratio", working, denominator)
            elif op == "sector_neutralize":
                dummies = FactorEngine._group_dummies(label_column)
                working = ols_residualize(working, dummies) if dummies else list(working)
            else:
                if op == "winsorize":
                    params.setdefault("limits", (0.01, 0.99))
                    params["limits"] = tuple(params["limits"])
                working = apply_op(op, working, **params)
        for value in working:
            if not math.isfinite(value):
                raise ValueError(
                    f"factor {factor.id!r}: transform pipeline produced a non-finite value"
                )
        return [
            Exposure(factor_id=factor.id, security_id=sid, as_of=as_of, value=value)
            for sid, value in zip(ordered, working, strict=True)
        ]

    @staticmethod
    def _group_dummies(labels: list[str]) -> list[list[float]]:
        """One-hot design minus one reference group (the intercept added by
        :func:`ols_residualize` supplies it; full dummies would be collinear).
        Residuals on [intercept | k-1 dummies] are exactly group demeaning."""
        groups = sorted(set(labels))
        index = {g: i for i, g in enumerate(groups)}
        columns: list[list[float]] = [[] for _ in groups[1:]]
        for label in labels:
            for g_i, _g in enumerate(groups[1:], start=1):
                columns[g_i - 1].append(1.0 if index[label] == g_i else 0.0)
        return columns
