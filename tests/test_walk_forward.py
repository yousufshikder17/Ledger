"""Walk-forward consistency + the engine's fold splitter (spec §6.5)."""

import pytest

from ledger.backtest.engine import walk_forward_splits
from ledger.validity.walk_forward import ConsistencyGrade, FoldResult, consistency


def fold(i, sharpe):
    return FoldResult(index=i, oos_sharpe=sharpe, oos_return=sharpe * 0.1)


def test_all_positive_folds_grade_robust():
    result = consistency([fold(i, s) for i, s in enumerate([1.2, 0.8, 1.0, 0.9])])
    assert result.grade is ConsistencyGrade.ROBUST
    assert result.n_positive == 4
    assert "works in 4 of 4 folds" in result.describe()


def test_spec_example_two_of_six_is_weak():
    """The spec's acceptance scenario: 'weak (works in 2 of 6 folds)'."""
    sharpes = [1.5, -0.2, 0.1, -0.5, -0.3, -1.0]
    result = consistency([fold(i, s) for i, s in enumerate(sharpes)])
    assert result.grade is ConsistencyGrade.WEAK
    assert result.n_positive == 2
    assert "works in 2 of 6 folds" in result.describe()


def test_bare_majority_is_mixed_not_robust():
    result = consistency([fold(i, s) for i, s in enumerate([0.5, 0.4, -0.1, -0.2, 0.3, 0.6])])
    assert result.grade is ConsistencyGrade.MIXED


def test_few_folds_cannot_be_robust():
    result = consistency([fold(0, 1.0), fold(1, 1.0)])
    assert result.grade is ConsistencyGrade.MIXED  # 100% positive but only 2 folds


def test_no_folds_is_stamped_in_sample_only():
    result = consistency([])
    assert result.grade is ConsistencyGrade.IN_SAMPLE_ONLY
    assert "IN-SAMPLE ONLY" in result.describe()


def test_sign_test_exact_binomial():
    result = consistency([fold(i, s) for i, s in enumerate([1.0, 1.0, 1.0, -1.0])])
    # P(X >= 3 | n=4, p=0.5) = (4 + 1)/16
    assert result.sign_test_p == pytest.approx(5 / 16)


def test_splitter_rolls_forward_without_partial_folds():
    splits = walk_forward_splits(120, train=36, test=12, step=12)
    assert len(splits) == 7  # start 0..72 inclusive by 12
    first, last = splits[0], splits[-1]
    assert (first.train_start, first.train_end, first.test_end) == (0, 36, 48)
    assert (last.train_start, last.train_end, last.test_end) == (72, 108, 120)
    # test windows never overlap their own train windows
    assert all(s.train_end < s.test_end for s in splits)


def test_splitter_rejects_nonpositive_windows():
    with pytest.raises(ValueError):
        walk_forward_splits(100, train=0, test=12, step=12)
