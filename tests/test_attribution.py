import random
from datetime import date

import pytest

from ledger.attribution.decomposition import decompose
from ledger.attribution.risk import attribute_risk
from ledger.backtest.manifest import BacktestManifest
from ledger.backtest.result import PositionRecord, TradeRecord
from ledger.validity.gate import ValidityGate
from ledger.validity.trials import TrialsLedger


def scored(returns, *, positions=(), trades=()):
    manifest = BacktestManifest(
        run_id="run-attribution",
        snapshot_hash="snapshot",
        strategy_id="strategy",
        strategy_hash="strategy-hash",
        universe_id="universe",
        cost_model_id="costs",
        seed=1,
        code_version="test",
    )
    return ValidityGate(trials=TrialsLedger()).score(
        manifest=manifest,
        returns=returns,
        positions=positions,
        trades=trades,
        gross_return=0.1,
        turnover=1.0,
        costs_enabled=True,
        pit_universe=True,
    )


def test_factor_decomposition_recovers_known_exposures():
    rng = random.Random(7)
    value = [rng.gauss(0.0002, 0.01) for _ in range(252)]
    momentum = [rng.gauss(0.0001, 0.008) for _ in range(252)]
    noise = [rng.gauss(0.0, 0.001) for _ in range(252)]
    returns = [
        0.0003 + 0.7 * v - 0.2 * m + e
        for v, m, e in zip(value, momentum, noise, strict=True)
    ]

    attribution = decompose(scored(returns), {"value": value, "momentum": momentum})
    assert attribution.betas["value"] == pytest.approx(0.7, abs=0.03)
    assert attribution.betas["momentum"] == pytest.approx(-0.2, abs=0.03)
    assert attribution.r_squared > 0.95
    assert set(attribution.t_stats) == {"value", "momentum"}
    assert "explained" in attribution.headline()


def test_factor_decomposition_rejects_misaligned_inputs():
    result = scored([0.01, -0.02, 0.005, -0.003, 0.006])
    with pytest.raises(ValueError, match="align"):
        decompose(result, {"factor": [0.1, 0.2]})


def test_risk_attribution_reports_drawdown_and_tail_loss():
    result = scored([0.02, -0.10, -0.05, 0.03, 0.01, -0.02])
    risk = attribute_risk(result)
    assert risk.drawdown_max == pytest.approx(0.145)
    assert risk.time_under_water_days == 5
    assert risk.var_95 == pytest.approx(0.10)
    assert risk.cvar_95 == pytest.approx(0.10)
    assert risk.volatility_contributions["strategy"] > 0.0
    assert risk.capacity_notional is None


def test_risk_attribution_reports_concentration_and_capacity():
    position = PositionRecord(
        rebalance_date=date(2024, 1, 31),
        security_id="A",
        pretrade_weight=0.0,
        target_weight=0.5,
    )
    trade = TradeRecord(
        rebalance_date=date(2024, 1, 31),
        trade_date=date(2024, 2, 1),
        security_id="A",
        side="buy",
        weight_delta=0.5,
        portfolio_nav=1_000_000.0,
        notional=500_000.0,
        quantity=5_000.0,
        price=100.0,
        adv=1_000_000.0,
        participation_rate=0.005,
        cost_bps=5.5,
        cost_per_nav=0.000275,
    )
    risk = attribute_risk(
        scored([0.01, -0.01, 0.005, -0.005], positions=[position], trades=[trade])
    )
    assert risk.max_position_weight == 0.5
    assert risk.max_trade_participation == 0.005
    assert risk.capacity_notional == 20_000_000.0
