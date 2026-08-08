"""Golden tests for the Bailey & López de Prado (2014) implementation.

These are the CI hygiene-gate goldens (spec §10 MVP item 11): a change that
shifts these values is a regression of the deflation math unless it lands
with a referenced correction to the paper's formulas.
"""

import math
import random

import pytest

from ledger.validity._normal import norm_cdf, norm_ppf
from ledger.validity.sharpe import (
    DeflationError,
    deflate,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    return_moments,
)

# -- normal helpers (goldens vs standard tables) ----------------------------


def test_norm_cdf_goldens():
    assert norm_cdf(0.0) == pytest.approx(0.5, abs=1e-12)
    assert norm_cdf(1.0) == pytest.approx(0.8413447460685429, abs=1e-12)
    assert norm_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-12)
    assert norm_cdf(-2.326347874040841) == pytest.approx(0.01, abs=1e-12)


def test_norm_ppf_goldens():
    assert norm_ppf(0.5) == pytest.approx(0.0, abs=1e-9)
    assert norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-9)
    assert norm_ppf(0.9) == pytest.approx(1.2815515655446004, abs=1e-9)
    assert norm_ppf(0.01) == pytest.approx(-2.326347874040841, abs=1e-9)


def test_norm_ppf_inverts_cdf_across_the_domain():
    for p in (1e-6, 0.02, 0.3, 0.5, 0.77, 0.98, 1 - 1e-6):
        assert norm_cdf(norm_ppf(p)) == pytest.approx(p, rel=1e-9, abs=1e-12)


# -- PSR (spec §7.2 item 1) -------------------------------------------------


def test_psr_golden_normal_returns():
    """skew=0, kurt=1 zeroes the adjustment: z = SR·√(n−1) = 0.1·10 = 1."""
    psr = probabilistic_sharpe_ratio(0.1, benchmark_sharpe=0.0, n=101, skewness=0.0, kurtosis=1.0)
    assert psr == pytest.approx(norm_cdf(1.0), abs=1e-12)


def test_psr_at_benchmark_is_half():
    psr = probabilistic_sharpe_ratio(0.1, benchmark_sharpe=0.1, n=252, skewness=0.0, kurtosis=3.0)
    assert psr == pytest.approx(0.5, abs=1e-12)


def test_psr_penalizes_negative_skew_and_fat_tails():
    base = probabilistic_sharpe_ratio(0.1, benchmark_sharpe=0.0, n=252, skewness=0.0, kurtosis=3.0)
    skewed = probabilistic_sharpe_ratio(
        0.1, benchmark_sharpe=0.0, n=252, skewness=-1.0, kurtosis=3.0
    )
    fat = probabilistic_sharpe_ratio(0.1, benchmark_sharpe=0.0, n=252, skewness=0.0, kurtosis=9.0)
    assert skewed < base
    assert fat < base


def test_psr_grows_with_sample_length():
    small = probabilistic_sharpe_ratio(0.1, benchmark_sharpe=0.0, n=24, skewness=0.0, kurtosis=3.0)
    large = probabilistic_sharpe_ratio(
        0.1, benchmark_sharpe=0.0, n=2400, skewness=0.0, kurtosis=3.0
    )
    assert small < large


def test_psr_rejects_out_of_domain_adjustment():
    with pytest.raises(DeflationError, match="per-period"):
        # An annualized Sharpe passed by mistake blows up the variance term.
        probabilistic_sharpe_ratio(2.5, benchmark_sharpe=0.0, n=252, skewness=3.0, kurtosis=3.0)


# -- expected max Sharpe under the null (spec §7.2 item 2) ------------------


def test_expected_max_sharpe_golden():
    """N=10, Var=1: SR* = (1−γ)Φ⁻¹(0.9) + γΦ⁻¹(1 − 1/(10e)) ≈ 1.5744."""
    assert expected_max_sharpe(10, 1.0) == pytest.approx(1.5744, abs=5e-3)


def test_expected_max_sharpe_degenerate_cases():
    assert expected_max_sharpe(1, 1.0) == 0.0  # one trial: no selection effect
    assert expected_max_sharpe(50, 0.0) == 0.0  # no dispersion: nothing to select


def test_expected_max_sharpe_is_monotone_in_trials():
    values = [expected_max_sharpe(n, 0.04) for n in (2, 5, 20, 100, 1000)]
    assert values == sorted(values)
    assert values[0] > 0.0


def test_expected_max_sharpe_scales_with_dispersion():
    assert expected_max_sharpe(10, 4.0) == pytest.approx(
        2.0 * expected_max_sharpe(10, 1.0), rel=1e-12
    )


# -- DSR end-to-end (spec §7.2 item 3) --------------------------------------


def _synthetic_returns(n=252, mean=0.0008, sigma=0.01, seed=7):
    rng = random.Random(seed)
    return [rng.gauss(mean, sigma) for _ in range(n)]


def test_dsr_is_deflated_below_psr_when_trials_exist():
    returns = _synthetic_returns()
    result = deflate(returns, n_trials=140, trial_sharpe_variance=0.01)
    assert result.expected_max_sharpe > 0.0
    assert result.dsr < result.psr  # deflation must deflate


def test_dsr_decreases_as_trials_accumulate():
    returns = _synthetic_returns()
    dsrs = [deflate(returns, n_trials=n, trial_sharpe_variance=0.01).dsr for n in (2, 10, 50, 200)]
    assert dsrs == sorted(dsrs, reverse=True)


def test_single_trial_dsr_reduces_to_psr():
    returns = _synthetic_returns()
    result = deflate(returns, n_trials=1, trial_sharpe_variance=0.0)
    assert result.dsr == pytest.approx(result.psr, abs=1e-15)


def test_moments_match_closed_forms():
    m = return_moments([0.01, -0.01, 0.02, -0.02])
    assert m.mean == pytest.approx(0.0)
    assert m.std == pytest.approx(math.sqrt(0.001 / 3))
    assert m.skewness == pytest.approx(0.0, abs=1e-12)


def test_moments_reject_tiny_samples():
    with pytest.raises(DeflationError, match="at least 4"):
        return_moments([0.01, 0.02, 0.03])


def test_interpretation_states_the_trial_count_in_plain_words():
    returns = _synthetic_returns()
    result = deflate(returns, n_trials=140, trial_sharpe_variance=0.01)
    text = result.interpretation()
    assert "140" in text
    assert "lucky" in text
