import random

import pytest

from ledger.backtest.manifest import BacktestManifest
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
        gross_return=0.1,
        turnover=1.2,
        costs_enabled=True,
        pit_universe=True,
    )


def test_result_round_trip_preserves_scorecard_binding(tmp_path):
    original = result()
    run_dir = save_result(
        original,
        tmp_path,
        positions=[{"period": 0, "security_id": "A", "weight": 0.5}],
        trades=[{"period": 0, "security_id": "A", "notional": 0.5}],
        attribution={"drawdown_max": 0.1},
    )
    loaded = load_result(run_dir)
    assert loaded.manifest == original.manifest
    assert loaded.returns == original.returns
    assert loaded.scorecard.result_hash == original.scorecard.result_hash
    assert loaded.scorecard.verdict == original.scorecard.verdict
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
