"""The auto-counted trials ledger (spec §5.4, §7.2)."""

import pytest

from ledger.validity.trials import TrialsLedger


def test_distinct_hashes_increment_n():
    ledger = TrialsLedger()
    for i in range(5):
        ledger.record(strategy_hash=f"hash-{i}", observed_sharpe=0.1 * i)
    assert ledger.count == 5


def test_rerunning_the_same_variant_does_not_inflate_n():
    ledger = TrialsLedger()
    for _ in range(10):
        ledger.record(strategy_hash="same", observed_sharpe=0.1)
    assert ledger.count == 1
    assert ledger.sharpe_variance() == 0.0


def test_sharpe_variance_matches_closed_form():
    ledger = TrialsLedger()
    ledger.record(strategy_hash="a", observed_sharpe=0.1)
    ledger.record(strategy_hash="b", observed_sharpe=0.3)
    # var([0.1, 0.3], ddof=1) = 0.02
    assert ledger.sharpe_variance() == pytest.approx(0.02)


def test_ledger_persists_across_restarts(tmp_path):
    path = tmp_path / ".trials.jsonl"
    first = TrialsLedger(path)
    first.record(strategy_hash="a", observed_sharpe=0.1)
    first.record(strategy_hash="b", observed_sharpe=0.2)

    reopened = TrialsLedger(path)
    assert reopened.count == 2
    reopened.record(strategy_hash="c", observed_sharpe=0.3)
    assert TrialsLedger(path).count == 3
