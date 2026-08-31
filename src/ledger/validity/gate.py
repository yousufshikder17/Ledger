"""The validity gate (spec §2.2 step 4, §7).

The gate sits between the engine and *every* output path: it computes the
scorecard from the run's raw outputs and mints the :class:`ScoredResult`.
Output adapters cannot subscribe "around" it (spec §3.5, §7.4).

Honesty mechanics:

- **N is counted, not asked for.** The gate records the run's strategy hash
  in the trials ledger *before* deflating, and reads N and the trial-Sharpe
  variance back from the ledger (spec §5.4, §7.2). A caller cannot pass a
  flattering N.
- **The verdict is written in plain words** (spec §7.2 item 3): a high
  observed Sharpe with a low DSR is called what it is.
- **Stratum acknowledgment**: when the manifest names Stratum data (a
  ``stratum_snapshot_id`` or a ``stratum`` source), the data-integrity block
  records Stratum's upstream leakage guard and survivorship awareness.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ledger.validity.multiple_testing import CorrectionMethod, correct
from ledger.validity.scorecard import (
    STRATUM_UPSTREAM_CONTROLS,
    BiasGuardStatus,
    DataIntegrity,
    ReproducibilityStamp,
    SampleSummary,
    TurnoverAdjusted,
    ValidityScorecard,
)
from ledger.validity.sharpe import deflate, return_moments
from ledger.validity.trials import TrialsLedger
from ledger.validity.walk_forward import FoldResult, consistency

if TYPE_CHECKING:
    from ledger.backtest.manifest import BacktestManifest
    from ledger.backtest.result import PositionRecord, ScoredResult, TradeRecord

__all__ = ["ValidityGate"]


class ValidityGate:
    """Computes the mandatory scorecard and mints ``ScoredResult``.

    There is no API that yields a backtest result without passing through
    here — ``BacktestResult`` demands a scorecard whose binding hash only
    this computation produces from the actual result content (spec §7.4).
    """

    def __init__(self, *, trials: TrialsLedger, periods_per_year: int = 252) -> None:
        self._trials = trials
        self._periods_per_year = periods_per_year

    def score(
        self,
        *,
        manifest: BacktestManifest,
        returns: Sequence[float],
        positions: Sequence[PositionRecord] = (),
        trades: Sequence[TradeRecord] = (),
        folds: Sequence[FoldResult] = (),
        gross_return: float,
        turnover: float,
        costs_enabled: bool,
        pit_universe: bool,
        vintage_correct: bool = True,
        no_full_sample_stats: bool = True,
        p_values: Sequence[float] = (),
    ) -> ScoredResult:
        """Score a finished run and return the only public result type."""
        # Imported here, not at module top: backtest.result depends on the
        # scorecard type, so the gate resolves the other direction lazily.
        from ledger.backtest.result import BacktestResult, compute_result_hash

        returns_t = tuple(float(r) for r in returns)
        moments = return_moments(returns_t)

        # Trials ledger first: this run is itself a trial (spec §5.4). N and
        # the trial-Sharpe variance come back from the ledger, auto-counted.
        self._trials.record(strategy_hash=manifest.strategy_hash, observed_sharpe=moments.sharpe)
        deflation = deflate(
            returns_t,
            n_trials=self._trials.count,
            trial_sharpe_variance=self._trials.sharpe_variance(),
        )

        walk_forward = consistency(folds)
        in_sample_only = walk_forward.n_folds == 0

        bias_guards = BiasGuardStatus(
            pit_universe=pit_universe,
            costs_enabled=costs_enabled,
            no_full_sample_stats=no_full_sample_stats,
            vintage_correct=vintage_correct,
            in_sample_only=in_sample_only,
        )

        uses_stratum = (
            manifest.stratum_snapshot_id is not None or "stratum" in manifest.data_sources
        )
        data_integrity = DataIntegrity(
            sources=manifest.data_sources,
            lookahead_guard_enforced=True,
            vintage_correct=vintage_correct,
            upstream_controls=STRATUM_UPSTREAM_CONTROLS if uses_stratum else (),
        )

        corrections = (
            tuple(
                correct(p_values, method=method, tracked_hypotheses=self._trials.count)
                for method in (
                    CorrectionMethod.BONFERRONI,
                    CorrectionMethod.BENJAMINI_YEKUTIELI,
                )
            )
            if p_values
            else ()
        )

        net_return = 1.0
        for r in returns_t:
            net_return *= 1.0 + r
        net_return -= 1.0

        scorecard = ValidityScorecard(
            sample=SampleSummary(
                n_returns=moments.n,
                n_folds=walk_forward.n_folds,
                n_trades=len(trades),
                periods_per_year=self._periods_per_year,
            ),
            deflation=deflation,
            annualized_observed_sharpe=moments.sharpe * math.sqrt(self._periods_per_year),
            walk_forward=walk_forward,
            turnover=TurnoverAdjusted(
                gross_return=gross_return,
                net_return=net_return,
                turnover=turnover,
                costs_enabled=costs_enabled,
            ),
            bias_guards=bias_guards,
            data_integrity=data_integrity,
            reproducibility=ReproducibilityStamp(
                manifest_hash=manifest.content_hash(),
                snapshot_hash=manifest.snapshot_hash,
                strategy_hash=manifest.strategy_hash,
                universe_id=manifest.universe_id,
                cost_model_id=manifest.cost_model_id,
                seed=manifest.seed,
                code_version=manifest.code_version,
                stratum_snapshot_id=manifest.stratum_snapshot_id,
            ),
            corrections=corrections,
            result_hash=compute_result_hash(manifest, returns_t, positions, trades),
            verdict=self._verdict(deflation.dsr, walk_forward, in_sample_only),
        )
        return BacktestResult(
            manifest=manifest,
            returns=returns_t,
            scorecard=scorecard,
            positions=tuple(positions),
            trades=tuple(trades),
        )

    @staticmethod
    def _verdict(dsr: float, walk_forward, in_sample_only: bool) -> str:  # type: ignore[no-untyped-def]
        parts = []
        if in_sample_only:
            parts.append("IN-SAMPLE ONLY — treat every number below as an upper bound.")
        if dsr >= 0.95:
            parts.append(
                f"Deflated Sharpe {dsr:.2f}: residual edge remains statistically "
                "distinguishable from luck at the tested trial count."
            )
        elif dsr >= 0.50:
            parts.append(
                f"Deflated Sharpe {dsr:.2f}: inconclusive — the result is consistent "
                "with modest skill or with selection across trials."
            )
        else:
            parts.append(
                f"Likely overfit; residual edge not statistically distinguishable "
                f"from luck (deflated Sharpe {dsr:.2f})."
            )
        if walk_forward.n_folds:
            parts.append(f"Walk-forward: {walk_forward.describe()}.")
        return " ".join(parts)
