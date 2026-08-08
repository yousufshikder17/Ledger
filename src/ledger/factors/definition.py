"""Declarative factor definitions (spec §4.6).

A factor is a reproducible, point-in-time function from observations to a
cross-sectional exposure, declared in YAML so the community library is
comparable, auditable, and forkable (spec §5).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = ["FactorDefinition", "PitRules", "TransformStep", "load_factor"]

_FAMILIES = ("momentum", "value", "quality", "custom")


@dataclass(frozen=True, kw_only=True, slots=True)
class PitRules:
    """The factor's point-in-time discipline (spec §4.6 ``pit`` block)."""

    #: Selection axis — always knowledge_time; declared explicitly so the
    #: definition is self-documenting (and auditable in review).
    as_of_rule: str = "knowledge_time"
    #: Don't use a value until this long after it became knowable.
    embargo: str = "1d"
    #: Fundamentals: only as-reported, knowledge_time-gated facts.
    fundamentals_lag: str = "report"

    def __post_init__(self) -> None:
        if self.as_of_rule != "knowledge_time":
            raise ValueError(
                "pit.as_of_rule must be 'knowledge_time' — selection on any other "
                "axis is lookahead by construction (spec §4.6)"
            )


@dataclass(frozen=True, kw_only=True, slots=True)
class TransformStep:
    op: str
    params: dict[str, Any]


@dataclass(frozen=True, kw_only=True, slots=True)
class FactorDefinition:
    id: str
    version: str
    family: str  # momentum | value | quality | custom
    description: str
    author: str
    license: str | None
    inputs: tuple[dict[str, Any], ...]
    pit: PitRules
    transform: tuple[TransformStep, ...]
    evaluation: dict[str, Any]
    #: Baseline factor to compare against, so incremental information is
    #: framed honestly rather than presented as novel alpha (spec §4.6).
    baseline: str | None = None

    def content_hash(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()


def _parse(data: dict[str, Any], *, origin: str) -> FactorDefinition:
    try:
        f = data["factor"]
        family = f["family"]
        if family not in _FAMILIES:
            raise ValueError(f"unknown factor family {family!r}; expected one of {_FAMILIES}")
        pit = data.get("pit", {})
        return FactorDefinition(
            id=f["id"],
            version=str(f["version"]),
            family=family,
            description=str(f.get("description", "")).strip(),
            author=f.get("author", ""),
            license=f.get("license"),
            inputs=tuple(data.get("inputs", [])),
            pit=PitRules(
                as_of_rule=pit.get("as_of_rule", "knowledge_time"),
                embargo=pit.get("embargo", "1d"),
                fundamentals_lag=pit.get("fundamentals_lag", "report"),
            ),
            transform=tuple(
                TransformStep(op=step.pop("op"), params=step)
                for step in [dict(s) for s in data.get("transform", [])]
            ),
            evaluation=data.get("evaluation", {}),
            baseline=f.get("baseline"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid factor definition at {origin}: {exc}") from exc


def load_factor(path: Path) -> FactorDefinition:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _parse(data, origin=str(path))
