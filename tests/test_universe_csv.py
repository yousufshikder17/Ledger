import asyncio
import logging
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from ledger.adapters.base import TimeWindow, UniverseSpec
from ledger.adapters.context import AdapterContext
from ledger.adapters.universe_csv import CsvUniverseAdapter


def collect(source):
    async def run():
        return [row async for row in source]

    return asyncio.run(run())


def configure(adapter, path):
    context = AdapterContext(
        adapter_id="universe_csv",
        run_id="run-test",
        data_dir=Path("."),
        logger=logging.getLogger("test"),
    )
    asyncio.run(adapter.configure({"membership_csv": str(path)}, context))


def test_membership_queries_and_observations_are_point_in_time(tmp_path):
    path = tmp_path / "members.csv"
    path.write_text(
        "universe_id,security,added_date,removed_date,knowledge_date\n"
        "sp500_pit,OLD,2010-01-01,2020-06-01,2009-12-20\n"
        "sp500_pit,NEW,2020-06-01,,2020-05-15\n"
        "other,NOPE,2010-01-01,,2009-12-20\n",
        encoding="utf-8",
    )
    adapter = CsvUniverseAdapter()
    configure(adapter, path)

    before = asyncio.run(adapter.members_as_of(date(2020, 5, 31), UniverseSpec(id="sp500_pit")))
    after = asyncio.run(adapter.members_as_of(date(2020, 6, 1), UniverseSpec(id="sp500_pit")))
    assert before == ["OLD"]
    assert after == ["NEW"]

    rows = collect(
        adapter.backfill(
            TimeWindow(
                start=datetime(2020, 1, 1, tzinfo=UTC),
                end=datetime(2021, 1, 1, tzinfo=UTC),
            )
        )
    )
    assert [row.native_entity for row in rows] == ["NEW"]
    assert rows[0].data_type == "universe.membership"
    assert rows[0].knowledge_time.as_datetime().date() == date(2020, 5, 15)


def test_poll_only_emits_each_loaded_change_once(tmp_path):
    path = tmp_path / "members.csv"
    path.write_text(
        "universe_id,security,added_date,removed_date,knowledge_date\n"
        "u,A,2020-01-01,,2019-12-01\n",
        encoding="utf-8",
    )
    adapter = CsvUniverseAdapter()
    configure(adapter, path)
    assert len(collect(adapter.poll())) == 1
    assert collect(adapter.poll()) == []


def test_bad_membership_csv_is_rejected(tmp_path):
    path = tmp_path / "members.csv"
    path.write_text("universe_id,security\nu,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        configure(CsvUniverseAdapter(), path)
