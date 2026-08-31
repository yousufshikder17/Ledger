"""ScoredResult non-bypassability (spec §7.4) + the ValidityGate end-to-end.

These are hygiene-gate tests (spec §10 MVP item 11): if any of them fails,
someone has made the scorecard detachable.
"""

import random
from dataclasses import FrozenInstanceError
from datetime import date

import pytest

from ledger.backtest.manifest import BacktestManifest
from ledger.backtest.result import (
    BacktestResult,
    PositionRecord,
    ScorecardMismatchError,
    ScoredResult,
)
from ledger.report.renderer import render_markdown
from ledger.validity.gate import ValidityGate
from ledger.validity.trials import TrialsLedger
from ledger.validity.walk_forward import FoldResult


def make_manifest(**overrides):
    base = {
        "run_id": "run-1",
        "snapshot_hash": "snap-abc",
        "strategy_id": "qmv_long_short",
        "strategy_hash": "strat-hash-1",
        "universe_id": "sp500_pit",
        "cost_model_id": "cost_default",
        "seed": 42,
        "code_version": "0.1.0.dev0",
        "data_sources": ("yahoo_finance", "fred"),
    }
    base.update(overrides)
    return BacktestManifest(**base)


def make_returns(n=252, seed=3):
    rng = random.Random(seed)
    return [rng.gauss(0.0006, 0.009) for _ in range(n)]


def score(manifest=None, ledger=None, **kwargs):
    gate = ValidityGate(trials=ledger or TrialsLedger())
    defaults = {
        "manifest": manifest or make_manifest(),
        "returns": make_returns(),
        "folds": [
            FoldResult(index=i, oos_sharpe=s, oos_return=s * 0.1)
            for i, s in enumerate([0.8, -0.1, 0.5, 0.6])
        ],
        "gross_return": 0.35,
        "turnover": 4.2,
        "costs_enabled": True,
        "pit_universe": True,
    }
    defaults.update(kwargs)
    return gate.score(**defaults)


# -- type-level enforcement -------------------------------------------------


def test_result_cannot_be_constructed_without_a_scorecard():
    with pytest.raises(TypeError):
        BacktestResult(manifest=make_manifest(), returns=(0.01, 0.02))


def test_scorecard_cannot_be_none():
    with pytest.raises((TypeError, ScorecardMismatchError)):
        BacktestResult(manifest=make_manifest(), returns=(0.01, 0.02), scorecard=None)


def test_a_scorecard_for_a_different_result_is_refused():
    scored = score()
    with pytest.raises(ScorecardMismatchError, match="stale"):
        BacktestResult(
            manifest=scored.manifest,
            returns=(*scored.returns, 0.05),  # doctored returns
            scorecard=scored.scorecard,
        )


def test_scorecard_is_bound_to_positions_too():
    position = PositionRecord(
        rebalance_date=date(2024, 1, 31),
        security_id="A",
        pretrade_weight=0.0,
        target_weight=0.5,
    )
    scored = score(positions=[position])
    doctored = PositionRecord(
        rebalance_date=position.rebalance_date,
        security_id=position.security_id,
        pretrade_weight=position.pretrade_weight,
        target_weight=0.75,
    )
    with pytest.raises(ScorecardMismatchError, match="stale"):
        BacktestResult(
            manifest=scored.manifest,
            returns=scored.returns,
            positions=(doctored,),
            scorecard=scored.scorecard,
        )


def test_scored_result_is_the_same_type_as_backtest_result():
    assert ScoredResult is BacktestResult


def test_result_is_frozen_scorecard_cannot_be_detached():
    scored = score()
    with pytest.raises(FrozenInstanceError):
        scored.scorecard = None


# -- gate end-to-end --------------------------------------------------------


def test_gate_auto_counts_trials():
    ledger = TrialsLedger()
    score(ledger=ledger, manifest=make_manifest(strategy_hash="variant-1"))
    score(ledger=ledger, manifest=make_manifest(strategy_hash="variant-2"))
    scored = score(ledger=ledger, manifest=make_manifest(strategy_hash="variant-3"))
    assert scored.scorecard.deflation.n_trials == 3


def test_gate_verdict_is_plain_language():
    scored = score()
    assert scored.scorecard.verdict
    assert "Sharpe" in scored.scorecard.verdict


def test_in_sample_only_is_stamped_when_no_folds():
    scored = score(folds=[])
    assert scored.scorecard.bias_guards.in_sample_only
    assert "IN-SAMPLE ONLY" in scored.scorecard.verdict


def test_costs_off_is_labeled_gross_illustrative():
    scored = score(costs_enabled=False)
    assert scored.scorecard.turnover.label == "gross/illustrative"


def test_corrections_use_the_tracked_trial_count():
    ledger = TrialsLedger()
    for i in range(20):
        ledger.record(strategy_hash=f"prior-{i}", observed_sharpe=0.05 * (i % 5))
    scored = score(ledger=ledger, p_values=[0.001, 0.04])
    assert scored.scorecard.corrections
    for report in scored.scorecard.corrections:
        assert report.m_effective == 21  # 20 priors + this run


# -- Stratum integration on the scorecard -----------------------------------


def test_stratum_upstream_controls_acknowledged_when_stratum_data_used():
    manifest = make_manifest(
        data_sources=("yahoo_finance", "stratum"),
        stratum_snapshot_id="deadbeef" * 8,
    )
    scored = score(manifest=manifest)
    controls = scored.scorecard.data_integrity.upstream_controls
    assert {c.control for c in controls} == {"leakage-guard", "survivorship-awareness"}
    assert all(c.provider == "stratum" for c in controls)
    assert scored.scorecard.reproducibility.stratum_snapshot_id == "deadbeef" * 8


def test_no_stratum_acknowledgment_without_stratum_data():
    scored = score()
    assert scored.scorecard.data_integrity.upstream_controls == ()
    assert scored.scorecard.reproducibility.stratum_snapshot_id is None


# -- renderer refusals (spec §7.4) ------------------------------------------


def test_renderer_renders_a_scored_result():
    manifest = make_manifest(data_sources=("stratum",), stratum_snapshot_id="cafe" * 16)
    text = render_markdown(score(manifest=manifest))
    assert "VALIDITY SCORECARD" in text
    assert "Deflated Sharpe" in text
    assert "leakage-guard" in text
    assert "cafe" * 16 in text  # stratum snapshot pin surfaced


def test_renderer_refuses_non_scored_objects():
    class FakeResult:
        pass

    with pytest.raises(TypeError, match="ScoredResult"):
        render_markdown(FakeResult())


def test_equity_curve_is_cumulative():
    scored = score(returns=[0.1, -0.5, 0.2, 0.05])
    assert scored.equity_curve() == pytest.approx((1.1, 0.55, 0.66, 0.693))
