"""Cross-sectional transforms: PIT-safe by API construction (spec §6.1)."""

import pytest

from ledger.factors.transforms import (
    cross_sectional_zscore,
    demean,
    rank,
    sector_demean,
    winsorize,
)


def test_zscore_is_within_one_cross_section():
    z = cross_sectional_zscore([1.0, 2.0, 3.0])
    assert sum(z) == pytest.approx(0.0)
    assert z[1] == pytest.approx(0.0)


def test_winsorize_clamps_tails():
    values = [*range(100), 10_000.0]
    clamped = winsorize(values, limits=(0.01, 0.99))
    assert max(clamped) < 10_000.0
    assert min(clamped) >= 0.0


def test_rank_handles_ties():
    assert rank([1.0, 2.0, 2.0, 3.0]) == pytest.approx([0.0, 0.5, 0.5, 1.0])


def test_sector_demean_neutralizes_within_sector():
    out = sector_demean([1.0, 3.0, 10.0, 30.0], ["a", "a", "b", "b"])
    assert out == pytest.approx([-1.0, 1.0, -10.0, 10.0])


def test_demean_removes_the_cross_sectional_mean():
    assert sum(demean([5.0, 7.0, 9.0])) == pytest.approx(0.0)


def test_no_full_sample_api_exists():
    """The transform library must not grow whole-sample fits (spec §6.1
    rule 3). Everything public takes exactly one cross-section."""
    import ledger.factors.transforms as transforms

    for name in transforms.__all__:
        fn = getattr(transforms, name)
        assert callable(fn)
        # No public transform accepts a 'window' / 'history' / 'panel' argument.
        params = fn.__code__.co_varnames[: fn.__code__.co_argcount]
        assert not {"window", "history", "panel"} & set(params)
