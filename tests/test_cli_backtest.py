from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ledger.cli import _load_positions, _month_ends


def test_month_ends_are_bounded_and_calendar_correct():
    assert _month_ends(date(2024, 1, 15), date(2024, 5, 31)) == [
        date(2024, 1, 31),
        date(2024, 2, 29),
        date(2024, 3, 31),
        date(2024, 4, 30),
        date(2024, 5, 31),
    ]


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_load_positions_accepts_csv_and_parquet(tmp_path, suffix):
    path = tmp_path / f"positions{suffix}"
    rows = [
        {"date": "2024-01-31", "security_id": "A", "weight": 0.5},
        {"date": "2024-01-31", "security_id": "B", "weight": -0.5},
    ]
    if suffix == ".csv":
        path.write_text(
            "date,security_id,weight\n2024-01-31,A,0.5\n2024-01-31,B,-0.5\n",
            encoding="utf-8",
        )
    else:
        pq.write_table(pa.Table.from_pylist(rows), path)

    positions, normalized = _load_positions(path)

    assert positions == {date(2024, 1, 31): {"A": 0.5, "B": -0.5}}
    assert normalized == rows


def test_load_positions_rejects_duplicates(tmp_path):
    path = tmp_path / "positions.csv"
    path.write_text(
        "date,security_id,weight\n2024-01-31,A,0.5\n2024-01-31,A,-0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        _load_positions(path)
