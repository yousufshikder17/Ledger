"""The two clocks: distinct, non-interchangeable, UTC-canonical (spec §4.2)."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from ledger.schema.times import AsOf, EventTime, KnowledgeTime, publication_lag


def test_naive_datetimes_are_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        EventTime.at(datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="timezone-aware"):
        KnowledgeTime.at(datetime(2026, 1, 1))


def test_the_two_clocks_cannot_be_compared():
    et = EventTime.at(datetime(2026, 1, 1, tzinfo=UTC))
    kt = KnowledgeTime.at(datetime(2026, 1, 1, tzinfo=UTC))
    with pytest.raises(TypeError):
        _ = et < kt  # type: ignore[operator]
    assert et != kt  # distinct types are never equal


def test_knowable_is_the_selection_rule():
    kt = KnowledgeTime.at(datetime(2026, 3, 15, 12, tzinfo=UTC))
    assert kt.knowable(AsOf.at(datetime(2026, 3, 15, 12, tzinfo=UTC)))
    assert kt.knowable(AsOf.at(datetime(2026, 3, 16, tzinfo=UTC)))
    assert not kt.knowable(AsOf.at(datetime(2026, 3, 15, 11, 59, tzinfo=UTC)))


def test_embargo_shifts_the_knowledge_scope_backwards():
    t = AsOf.at(datetime(2026, 3, 15, tzinfo=UTC))
    shifted = t.less_embargo(timedelta(days=1))
    assert shifted.as_datetime() == datetime(2026, 3, 14, tzinfo=UTC)


def test_publication_lag_is_the_only_bridge_between_axes():
    et = EventTime.at(datetime(2026, 1, 31, tzinfo=UTC))  # fiscal period end
    kt = KnowledgeTime.at(datetime(2026, 3, 17, tzinfo=UTC))  # filing acceptance
    assert publication_lag(et, kt) == timedelta(days=45)


def test_utc_canonicalization_roundtrip():
    paris = timezone(timedelta(hours=2))
    et = EventTime.at(datetime(2026, 6, 1, 14, 30, tzinfo=paris))
    assert et.as_datetime() == datetime(2026, 6, 1, 12, 30, tzinfo=UTC)
