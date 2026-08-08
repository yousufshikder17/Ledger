"""Declarative strategy definitions (spec §4.7).

A strategy composes factors into positions; the definition is plain YAML so
the community library is comparable, auditable, and forkable (spec §5).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = ["ConstructionSpec", "StrategyDefinition", "WalkForwardSpec", "load_strategy"]


@dataclass(frozen=True, kw_only=True, slots=True)
class WalkForwardSpec:
    """Rolling train/test windows (spec §6.5). Walk-forward is the default
    evaluation mode; omitting it stamps IN_SAMPLE_ONLY on the scorecard."""

    train_months: int
    test_months: int
    step_months: int

    def __post_init__(self) -> None:
        for name in ("train_months", "test_months", "step_months"):
            if getattr(self, name) <= 0:
                raise ValueError(f"WalkForwardSpec.{name} must be positive")


@dataclass(frozen=True, kw_only=True, slots=True)
class ConstructionSpec:
    type: str  # e.g. "long_short_quantile"
    quantiles: int = 5
    leverage: float = 1.0


@dataclass(frozen=True, kw_only=True, slots=True)
class StrategyDefinition:
    id: str
    version: str
    factors: tuple[str, ...]
    combine: str  # e.g. "equal_weight_zscore"
    construction: ConstructionSpec
    universe: str  # POINT-IN-TIME universe id (survivorship-safe, §6.3)
    rebalance: str  # e.g. "monthly"
    costs: str  # CostModelAdapter ref (§6.4)
    walk_forward: WalkForwardSpec | None = None

    def content_hash(self) -> str:
        """Stable hash of the definition — one input of run reproducibility
        (spec §6.6) and the trials-ledger identity of this variant (§5.4)."""
        canonical = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()


def _parse(data: dict[str, Any], *, origin: str) -> StrategyDefinition:
    try:
        s = data["strategy"]
        wf = s.get("walk_forward")
        return StrategyDefinition(
            id=s["id"],
            version=str(s["version"]),
            factors=tuple(s["factors"]),
            combine=s["combine"],
            construction=ConstructionSpec(
                type=s["construction"]["type"],
                quantiles=int(s["construction"].get("quantiles", 5)),
                leverage=float(s["construction"].get("leverage", 1.0)),
            ),
            universe=s["universe"],
            rebalance=s["rebalance"],
            costs=s["costs"],
            walk_forward=(
                WalkForwardSpec(
                    train_months=_months(wf["train"]),
                    test_months=_months(wf["test"]),
                    step_months=_months(wf["step"]),
                )
                if wf
                else None
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid strategy definition at {origin}: {exc}") from exc


def _months(text: str | int) -> int:
    if isinstance(text, int):
        return text
    if text.endswith("m"):
        return int(text[:-1])
    raise ValueError(f"expected a month count like '36m', got {text!r}")


def load_strategy(path: Path) -> StrategyDefinition:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _parse(data, origin=str(path))
