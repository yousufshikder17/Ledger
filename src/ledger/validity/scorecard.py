"""The validity scorecard (spec §7) — mandatory and non-bypassable.

The scorecard is the product's soul (spec §9.2): it is never paywalled,
never optional, and every rendering/export surface consumes results only
*with* it. ``BacktestResult`` requires a scorecard at construction and
verifies ``result_hash`` binding — a detached or stale scorecard cannot be
attached to a result (spec §7.4).

Data integrity (spec §7.1 "bias guards status") also records **upstream**
controls when inputs crossed a project boundary: observations consumed from
a sibling Stratum store were already validated by Stratum's leakage guard
and carry its survivorship-awareness posture. Acknowledging the upstream
layer keeps the audit trail honest — Ledger's own guards re-validated the
rows, but the original knowledge stamps were established (and policed)
upstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ledger.validity.multiple_testing import CorrectionReport
from ledger.validity.sharpe import DeflationResult
from ledger.validity.walk_forward import WalkForwardConsistency

__all__ = [
    "STRATUM_UPSTREAM_CONTROLS",
    "BiasGuardStatus",
    "DataIntegrity",
    "ReproducibilityStamp",
    "SampleSummary",
    "TurnoverAdjusted",
    "UpstreamControl",
    "ValidityScorecard",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class SampleSummary:
    """Surfaced first: tiny samples make any Sharpe noise (spec §7.1)."""

    n_returns: int
    n_folds: int
    n_trades: int | None = None
    periods_per_year: int = 252


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnoverAdjusted:
    """Gross vs net vs turnover — how much "edge" is unpriced trading (§6.4)."""

    gross_return: float
    net_return: float
    turnover: float
    costs_enabled: bool

    @property
    def net_per_turnover(self) -> float:
        return self.net_return / self.turnover if self.turnover > 0 else float("nan")

    @property
    def label(self) -> str:
        """A costs-off backtest can never be mistaken for net (spec §6.4)."""
        return "net" if self.costs_enabled else "gross/illustrative"


@dataclass(frozen=True, kw_only=True, slots=True)
class BiasGuardStatus:
    """Pass/fail per guard, no fine print (spec §7.1)."""

    pit_universe: bool
    costs_enabled: bool
    no_full_sample_stats: bool
    vintage_correct: bool
    in_sample_only: bool

    def all_guards_pass(self) -> bool:
        return (
            self.pit_universe
            and self.costs_enabled
            and self.no_full_sample_stats
            and self.vintage_correct
            and not self.in_sample_only
        )


@dataclass(frozen=True, kw_only=True, slots=True)
class UpstreamControl:
    """A bias control enforced by an upstream data producer before the data
    reached Ledger."""

    provider: str
    control: str
    description: str


#: Stratum's upstream bias controls, acknowledged on the scorecard whenever
#: inputs came through ``ledger.adapters.stratum`` (sibling-project contract).
STRATUM_UPSTREAM_CONTROLS: tuple[UpstreamControl, ...] = (
    UpstreamControl(
        provider="stratum",
        control="leakage-guard",
        description=(
            "Every observation passed Stratum's ingest leakage guard at origin: "
            "future knowledge stamps rejected, backfill now-stamps rejected, "
            "restatements vintage-keyed (Stratum spec §3.6). Ledger's lookahead "
            "guard re-validated the rows on ingest."
        ),
    ),
    UpstreamControl(
        provider="stratum",
        control="survivorship-awareness",
        description=(
            "Stratum's universe handling is survivorship-aware: membership is "
            "recorded point-in-time including since-delisted names, so signals "
            "derived there do not condition on survival."
        ),
    ),
)


@dataclass(frozen=True, kw_only=True, slots=True)
class DataIntegrity:
    """Where the data came from and which layers policed it (spec §7.1)."""

    sources: tuple[str, ...]
    lookahead_guard_enforced: bool
    vintage_correct: bool
    #: Controls enforced upstream of Ledger (e.g. by Stratum) — acknowledged,
    #: not assumed: they appear only when the corresponding adapter was used.
    upstream_controls: tuple[UpstreamControl, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class ReproducibilityStamp:
    """Bit-for-bit re-runnable (spec §6.6, §7.1)."""

    manifest_hash: str
    snapshot_hash: str
    strategy_hash: str
    universe_id: str
    cost_model_id: str
    seed: int
    code_version: str
    #: Content hash of the Stratum snapshot consumed, when Stratum data was
    #: an input (mirrors ``BacktestManifest.stratum_snapshot_id``).
    stratum_snapshot_id: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ValidityScorecard:
    """Everything spec §7.1 requires, in one non-detachable block.

    Constructed by the :class:`~ledger.validity.gate.ValidityGate`;
    ``result_hash`` binds this card to exactly one result — a renderer
    refuses a result whose recomputed hash differs (spec §7.4).
    """

    sample: SampleSummary
    deflation: DeflationResult
    annualized_observed_sharpe: float
    walk_forward: WalkForwardConsistency
    turnover: TurnoverAdjusted
    bias_guards: BiasGuardStatus
    data_integrity: DataIntegrity
    reproducibility: ReproducibilityStamp
    corrections: tuple[CorrectionReport, ...] = field(default=())
    #: sha256 binding this scorecard to its result (spec §7.4).
    result_hash: str = ""
    verdict: str = ""
