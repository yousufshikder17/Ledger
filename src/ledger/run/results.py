"""Atomic, portable persistence for scored backtest runs."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ledger.backtest.manifest import BacktestManifest
from ledger.backtest.result import BacktestResult, PositionRecord, ScoredResult, TradeRecord
from ledger.report.renderer import render_markdown
from ledger.strategy.definition import WalkForwardSpec
from ledger.validity.multiple_testing import CorrectionMethod, CorrectionReport
from ledger.validity.scorecard import (
    BiasGuardStatus,
    DataIntegrity,
    ReproducibilityStamp,
    SampleSummary,
    TurnoverAdjusted,
    UpstreamControl,
    ValidityScorecard,
)
from ledger.validity.sharpe import DeflationResult
from ledger.validity.walk_forward import ConsistencyGrade, WalkForwardConsistency

__all__ = ["load_result", "save_result"]

_SCHEMA_VERSION = 2


def save_result(
    result: ScoredResult,
    root: Path,
    *,
    attribution: Mapping[str, Any] | None = None,
) -> Path:
    """Write one run atomically as JSON metadata plus Parquet series."""
    run_id = result.manifest.run_id
    if Path(run_id).name != run_id:
        raise ValueError("run_id must be a local path component")
    root.mkdir(parents=True, exist_ok=True)
    final = root / run_id
    if final.exists():
        raise FileExistsError(f"run already exists: {final}")
    work = Path(tempfile.mkdtemp(prefix=f".{run_id}-", dir=root))
    try:
        _write_json(work / "manifest.json", asdict(result.manifest))
        pq.write_table(
            pa.table(
                {
                    "period": list(range(len(result.returns))),
                    "return": list(result.returns),
                }
            ),
            work / "returns.parquet",
        )
        if result.positions:
            pq.write_table(
                pa.Table.from_pylist([asdict(position) for position in result.positions]),
                work / "positions.parquet",
            )
        if result.trades:
            pq.write_table(
                pa.Table.from_pylist([asdict(trade) for trade in result.trades]),
                work / "trades.parquet",
            )
        if attribution is not None:
            _write_json(work / "attribution.json", attribution)
        (work / "report.md").write_text(render_markdown(result), encoding="utf-8")
        artifacts = {
            path.name: _sha256(path)
            for path in sorted(work.iterdir())
            if path.is_file()
        }
        _write_json(
            work / "result.json",
            {
                "schema_version": _SCHEMA_VERSION,
                "run_id": run_id,
                "scorecard": asdict(result.scorecard),
                "artifacts": artifacts,
            },
        )
        work.replace(final)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return final


def load_result(run_dir: Path) -> ScoredResult:
    """Load and hash-verify a persisted run, restoring its scored type."""
    result_data = _read_json(run_dir / "result.json")
    schema_version = result_data.get("schema_version")
    if schema_version not in {1, _SCHEMA_VERSION}:
        raise ValueError(f"unsupported result schema: {schema_version!r}")
    for name, expected in result_data.get("artifacts", {}).items():
        path = run_dir / name
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"run artifact hash mismatch: {name}")
    manifest = _manifest(_read_json(run_dir / "manifest.json"))
    if result_data.get("run_id") != manifest.run_id:
        raise ValueError("result run_id does not match manifest")
    returns = tuple(
        float(value) for value in pq.read_table(run_dir / "returns.parquet")["return"].to_pylist()
    )
    positions = tuple(
        PositionRecord(
            rebalance_date=_date(row["rebalance_date"]),
            security_id=str(row["security_id"]),
            pretrade_weight=float(row["pretrade_weight"]),
            target_weight=float(row["target_weight"]),
        )
        for row in (
            _parquet_rows(run_dir / "positions.parquet")
            if schema_version == _SCHEMA_VERSION
            else []
        )
    )
    trades = tuple(
        TradeRecord(
            rebalance_date=_date(row["rebalance_date"]),
            trade_date=_date(row["trade_date"]),
            security_id=str(row["security_id"]),
            side=str(row["side"]),
            weight_delta=float(row["weight_delta"]),
            portfolio_nav=float(row["portfolio_nav"]),
            notional=float(row["notional"]),
            quantity=float(row["quantity"]),
            price=float(row["price"]),
            adv=float(row["adv"]),
            participation_rate=float(row["participation_rate"]),
            cost_bps=float(row["cost_bps"]),
            cost_per_nav=float(row["cost_per_nav"]),
        )
        for row in (
            _parquet_rows(run_dir / "trades.parquet") if schema_version == _SCHEMA_VERSION else []
        )
    )
    return BacktestResult(
        manifest=manifest,
        returns=returns,
        scorecard=_scorecard(result_data["scorecard"]),
        positions=positions,
        trades=trades,
    )


def _parquet_rows(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist() if path.is_file() else []


def _date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _manifest(data: dict[str, Any]) -> BacktestManifest:
    walk_forward = data.get("walk_forward")
    data["walk_forward"] = WalkForwardSpec(**walk_forward) if walk_forward else None
    data["data_sources"] = tuple(data.get("data_sources", ()))
    data["cost_parameters"] = tuple(
        (str(name), float(value)) for name, value in data.get("cost_parameters", ())
    )
    return BacktestManifest(**data)


def _scorecard(data: dict[str, Any]) -> ValidityScorecard:
    deflation = DeflationResult(**data["deflation"])
    walk_forward_data = data["walk_forward"]
    walk_forward_data["grade"] = ConsistencyGrade(walk_forward_data["grade"])
    corrections = []
    for correction in data.get("corrections", ()):
        correction["method"] = CorrectionMethod(correction["method"])
        correction["raw_p_values"] = tuple(correction["raw_p_values"])
        correction["adjusted_p_values"] = tuple(correction["adjusted_p_values"])
        corrections.append(CorrectionReport(**correction))
    integrity = data["data_integrity"]
    integrity["sources"] = tuple(integrity["sources"])
    integrity["upstream_controls"] = tuple(
        UpstreamControl(**control) for control in integrity.get("upstream_controls", ())
    )
    return ValidityScorecard(
        sample=SampleSummary(**data["sample"]),
        deflation=deflation,
        annualized_observed_sharpe=data["annualized_observed_sharpe"],
        walk_forward=WalkForwardConsistency(**walk_forward_data),
        turnover=TurnoverAdjusted(**data["turnover"]),
        bias_guards=BiasGuardStatus(**data["bias_guards"]),
        data_integrity=DataIntegrity(**integrity),
        reproducibility=ReproducibilityStamp(**data["reproducibility"]),
        corrections=tuple(corrections),
        result_hash=data["result_hash"],
        verdict=data["verdict"],
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = _json_restore(json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _json_restore(value: Any) -> Any:
    if value == "NaN":
        return float("nan")
    if value == "Infinity":
        return float("inf")
    if value == "-Infinity":
        return float("-inf")
    if isinstance(value, dict):
        return {key: _json_restore(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_restore(item) for item in value]
    return value
