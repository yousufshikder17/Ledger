from datetime import UTC, datetime

import pytest

from ledger.resolver.pit_resolver import StaticTableResolver, load_mapping_csv
from ledger.schema.times import AsOf


def test_mapping_csv_handles_ticker_reuse_without_lookahead(tmp_path):
    path = tmp_path / "mapping.csv"
    path.write_text(
        "native_key,kind,security_id,valid_from,valid_to,knowledge_time,confidence\n"
        "ABC,ticker,SEC-OLD,2010-01-01,2020-01-01,2009-12-01,1.0\n"
        "ABC,ticker,SEC-NEW,2020-01-01,,2020-01-02,0.9\n",
        encoding="utf-8",
    )
    resolver = StaticTableResolver(load_mapping_csv(path))
    old_event = AsOf.at(datetime(2015, 1, 1, tzinfo=UTC)).ns
    new_event = AsOf.at(datetime(2021, 1, 1, tzinfo=UTC)).ns

    assert [r.security_id for r in resolver.resolve(
        "ABC", kind="ticker", event_time_ns=old_event,
        as_of=AsOf.at(datetime(2015, 1, 1, tzinfo=UTC)),
    )] == ["SEC-OLD"]
    assert resolver.resolve(
        "ABC", kind="ticker", event_time_ns=new_event,
        as_of=AsOf.at(datetime(2020, 1, 1, tzinfo=UTC)),
    ) == []
    assert [r.security_id for r in resolver.resolve(
        "ABC", kind="ticker", event_time_ns=new_event,
        as_of=AsOf.at(datetime(2020, 1, 2, tzinfo=UTC)),
    )] == ["SEC-NEW"]


def test_mapping_csv_rejects_naive_timestamp(tmp_path):
    path = tmp_path / "mapping.csv"
    path.write_text(
        "native_key,kind,security_id,valid_from,valid_to,knowledge_time\n"
        "ABC,ticker,SEC,2020-01-01T12:00:00,,2020-01-01\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="timezone"):
        load_mapping_csv(path)
