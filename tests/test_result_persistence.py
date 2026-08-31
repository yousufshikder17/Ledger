import random
from datetime import date

import pytest

from ledger.backtest.manifest import BacktestManifest
from ledger.backtest.result import PositionRecord, TradeRecord
from ledger.run.results import load_result, save_result
from ledger.validity.gate import ValidityGate
from ledger.validity.trials import TrialsLedger


def result():
    rng = random.Random(4)
    returns = [rng.gauss(0.001, 0.01) for _ in range(20)]
    manifest = BacktestManifest(
        run_id="run-persist",
        snapshot_hash="snapshot",
        strategy_id="strategy",
        strategy_hash="strategy-hash",
        universe_id="universe",
        cost_model_id="costs",
        seed=4,
        code_version="test",
    )
    return ValidityGate(trials=TrialsLedger()).score(
        manifest=manifest,
        returns=returns,
        positions=[
            PositionRecord(
                rebalance_date=date(2024, 1, 31),
                security_id="A",
                pretrade_weight=0.0,
                target_weight=0.5,
            )
        ],
        trades=[
            TradeRecord(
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
        ],
        gross_return=0.1,
        turnover=1.2,
        costs_enabled=True,
        pit_universe=True,
    )


def test_result_round_trip_preserves_scorecard_binding(tmp_path):
    original = result()
    run_dir = save_result(original, tmp_path, attribution={"drawdown_max": 0.1})
    loaded = load_result(run_dir)
    assert loaded.manifest == original.manifest
    assert loaded.returns == original.returns
    assert loaded.scorecard.result_hash == original.scorecard.result_hash
    assert loaded.scorecard.verdict == original.scorecard.verdict
    assert loaded.positions == original.positions
    assert loaded.trades == original.trades
    assert (run_dir / "positions.parquet").is_file()
    assert (run_dir / "trades.parquet").is_file()
    assert (run_dir / "attribution.json").is_file()
    assert "VALIDITY SCORECARD" in (run_dir / "report.md").read_text(encoding="utf-8")


def test_result_loader_rejects_corrupted_returns(tmp_path):
    run_dir = save_result(result(), tmp_path)
    with (run_dir / "returns.parquet").open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_result(run_dir)


def test_result_save_never_overwrites_a_run(tmp_path):
    original = result()
    save_result(original, tmp_path)
    with pytest.raises(FileExistsError):
        save_result(original, tmp_path)
