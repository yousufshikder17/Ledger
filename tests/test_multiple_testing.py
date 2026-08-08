"""Bonferroni / Holm / BH / BHY with hypothesis-count tracking (spec §7.3)."""

import pytest

from ledger.validity.multiple_testing import (
    CorrectionMethod,
    benjamini_hochberg,
    benjamini_yekutieli,
    bonferroni,
    correct,
    holm_bonferroni,
)


def test_bonferroni_golden():
    assert bonferroni([0.01, 0.02, 0.03]) == pytest.approx((0.03, 0.06, 0.09))


def test_bonferroni_caps_at_one():
    assert bonferroni([0.5, 0.9]) == pytest.approx((1.0, 1.0))


def test_holm_golden():
    # sorted: 0.01, 0.03, 0.04 -> 3*0.01=0.03; 2*0.03=0.06; max(1*0.04, 0.06)=0.06
    assert holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx((0.03, 0.06, 0.06))


def test_bh_golden():
    # m*p/i = 0.04 for every rank -> all adjusted to 0.04
    assert benjamini_hochberg([0.01, 0.02, 0.03, 0.04]) == pytest.approx((0.04, 0.04, 0.04, 0.04))


def test_bhy_golden():
    # BH values scaled by c(4) = 1 + 1/2 + 1/3 + 1/4 = 25/12
    expected = 0.04 * 25 / 12
    assert benjamini_yekutieli([0.01, 0.02, 0.03, 0.04]) == pytest.approx((expected,) * 4)


def test_bhy_is_more_conservative_than_bh():
    p = [0.001, 0.01, 0.02, 0.2]
    bh = benjamini_hochberg(p)
    bhy = benjamini_yekutieli(p)
    assert all(y >= h for y, h in zip(bhy, bh, strict=True))


def test_tracked_hypotheses_enlarge_the_family():
    """Testing 200 variants and reporting the best 2 p-values corrects at
    m=200, not m=2 — 'forgetting' trials cannot shrink the correction."""
    untracked = bonferroni([0.001, 0.004])
    tracked = bonferroni([0.001, 0.004], tracked_hypotheses=200)
    assert untracked == pytest.approx((0.002, 0.008))
    assert tracked == pytest.approx((0.2, 0.8))


def test_tracking_never_shrinks_the_family():
    # tracked count below the reported count is ignored, not honored
    assert bonferroni([0.01, 0.02], tracked_hypotheses=1) == pytest.approx((0.02, 0.04))


def test_correction_report_counts_significance():
    report = correct(
        [0.0001, 0.2, 0.5],
        method=CorrectionMethod.BONFERRONI,
        tracked_hypotheses=10,
        alpha=0.05,
    )
    assert report.m_reported == 3
    assert report.m_effective == 10
    assert report.n_significant == 1


def test_invalid_p_values_are_rejected():
    with pytest.raises(ValueError):
        bonferroni([0.5, 1.5])
    with pytest.raises(ValueError):
        bonferroni([])
