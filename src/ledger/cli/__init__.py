"""Research CLI (spec §10 MVP item 1): subcommands map to pipeline stages.

``ledger ingest / backtest / score / attribute / report / snapshot`` — plus
``adapters`` for plugin listing. Every result-producing command emits a
``ScoredResult`` rendering; there is no flag to suppress the scorecard.
"""

from __future__ import annotations

import asyncio
import calendar
import csv
import json
import logging
import shutil
import tempfile
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, time
from pathlib import Path

import pyarrow.parquet as pq  # type: ignore[import-untyped]
import typer

from ledger.adapters.context import AdapterContext
from ledger.adapters.cost_default import DefaultCostModelAdapter
from ledger.adapters.discovery import discover_adapters
from ledger.adapters.universe_csv import CsvUniverseAdapter
from ledger.attribution.risk import attribute_risk
from ledger.backtest.engine import BacktestEngine
from ledger.backtest.result import ScoredResult
from ledger.factors.definition import FactorDefinition, load_factor
from ledger.factors.reference import FACTOR_DIR
from ledger.report.renderer import render_markdown
from ledger.run.ingest import load_ingest_config, run_ingest
from ledger.run.manager import RunManager
from ledger.run.results import load_result, save_result
from ledger.schema.times import AsOf
from ledger.store.duckdb_store import DuckDBDataStore
from ledger.store.snapshot_store import SnapshotStore
from ledger.strategy.definition import load_strategy
from ledger.strategy.reference import STRATEGY_DIR
from ledger.validity.gate import ValidityGate
from ledger.validity.trials import TrialsLedger

app = typer.Typer(
    name="ledger",
    help="Quantitative research workbench with enforced research hygiene.",
    no_args_is_help=True,
)

@app.command()
def ingest(config: Path = typer.Option(..., help="research.toml run config")) -> None:
    """Pull configured sources into the PIT store (network-touching stage)."""
    try:
        cfg = load_ingest_config(config)
        results = asyncio.run(run_ingest(cfg))
    except Exception as exc:  # CLI boundary: report, exit nonzero
        typer.echo(f"ingest failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    total_written = total_skipped = 0
    for result in results:
        typer.echo(
            f"{result.adapter} [{result.mode}] written={result.receipt.rows_written} "
            f"skipped={result.receipt.rows_skipped}"
        )
        total_written += result.receipt.rows_written
        total_skipped += result.receipt.rows_skipped
    typer.echo(f"run {results[0].receipt.run_id}: {total_written} written, {total_skipped} skipped")


@app.command()
def backtest(
    strategy: str = typer.Option(..., help="strategy id or YAML path"),
    snapshot: Path = typer.Option(..., help="Immutable Ledger snapshot directory"),
    universe_csv: Path = typer.Option(..., help="Point-in-time universe membership CSV"),
    start: str = typer.Option(..., help="First rebalance month (YYYY-MM-DD)"),
    end: str = typer.Option(..., help="Final valuation month (YYYY-MM-DD)"),
    factor_dir: Path | None = typer.Option(None, help="Optional factor YAML override directory"),
    positions: Path | None = typer.Option(
        None, help="Optional CSV/Parquet positions: date, security_id, weight"
    ),
    walk_forward: bool = typer.Option(
        True, help="walk-forward mode (default; disabling stamps IN-SAMPLE ONLY)"
    ),
    runs_dir: Path = typer.Option(Path("artifacts/runs"), help="Stored runs directory"),
    trials: Path = typer.Option(
        Path("artifacts/trials.jsonl"), help="Persistent research trials ledger"
    ),
    seed: int = typer.Option(42, help="Reproducibility seed"),
    half_spread_bps: float = typer.Option(5.0, help="Fallback half-spread in basis points"),
    commission_bps: float = typer.Option(0.5, help="Commission in basis points"),
    impact_k: float = typer.Option(0.1, help="Square-root market-impact coefficient"),
    portfolio_nav: float = typer.Option(1_000_000.0, help="Starting portfolio value"),
) -> None:
    """Run a bias-controlled backtest; output is a ScoredResult, always."""
    try:
        result = asyncio.run(
            _execute_backtest(
                strategy_ref=strategy,
                snapshot_path=snapshot,
                universe_csv=universe_csv,
                start=_parse_date(start, "--start"),
                end=_parse_date(end, "--end"),
                factor_dir=factor_dir,
                positions_path=positions,
                walk_forward=walk_forward,
                trials_path=trials,
                seed=seed,
                half_spread_bps=half_spread_bps,
                commission_bps=commission_bps,
                impact_k=impact_k,
                portfolio_nav=portfolio_nav,
            )
        )
        run_dir = save_result(result, runs_dir)
        typer.echo(f"run {result.manifest.run_id} -> {run_dir}")
    except Exception as exc:
        typer.echo(f"backtest failed: {exc}", err=True)
        raise typer.Exit(1) from exc


async def _execute_backtest(
    *,
    strategy_ref: str,
    snapshot_path: Path,
    universe_csv: Path,
    start: date,
    end: date,
    factor_dir: Path | None,
    positions_path: Path | None,
    walk_forward: bool,
    trials_path: Path,
    seed: int,
    half_spread_bps: float,
    commission_bps: float,
    impact_k: float,
    portfolio_nav: float,
) -> ScoredResult:
    definition = load_strategy(_resolve_strategy(strategy_ref))
    if definition.rebalance != "monthly":
        raise ValueError(f"CLI currently supports monthly strategies, got {definition.rebalance!r}")
    if definition.costs not in {"default_us_equity", "cost_default"}:
        raise ValueError(f"CLI has no configured cost adapter for {definition.costs!r}")
    if not walk_forward:
        definition = replace(definition, walk_forward=None)

    dates = _month_ends(start, end)
    store = SnapshotStore(snapshot_path)
    manager = RunManager()
    manifest = manager.manifest_for(
        snapshot=store.as_snapshot_ref(),
        strategy=definition,
        cost_model_id=definition.costs,
        seed=seed,
        portfolio_nav=portfolio_nav,
        cost_parameters=(
            ("commission_bps", commission_bps),
            ("half_spread_bps", half_spread_bps),
            ("impact_k", impact_k),
        ),
        data_sources=store.data_sources,
    )
    context = AdapterContext(
        adapter_id="ledger-backtest",
        run_id=manifest.run_id,
        data_dir=snapshot_path,
        logger=logging.getLogger("ledger.backtest"),
    )
    universe = CsvUniverseAdapter()
    costs = DefaultCostModelAdapter()
    await universe.configure({"membership_csv": str(universe_csv)}, context)
    await costs.configure(
        {"commission_bps": commission_bps, "impact_k": impact_k}, context
    )
    engine = BacktestEngine(
        store=store,
        universe=universe,
        cost_model=costs,
        gate=ValidityGate(trials=TrialsLedger(trials_path), periods_per_year=12),
        half_spread_bps=half_spread_bps,
        portfolio_nav=portfolio_nav,
    )
    try:
        if positions_path is None:
            result = await engine.run(
                strategy=definition,
                manifest=manifest,
                rebalance_dates=dates,
                factors=_load_factors(factor_dir),
            )
            return result
        position_map = _load_positions(positions_path)
        return await engine.run(
            strategy=definition,
            manifest=manifest,
            rebalance_dates=dates,
            precomputed_positions=position_map,
        )
    finally:
        store.close()


def _resolve_strategy(reference: str) -> Path:
    path = Path(reference)
    if path.is_file():
        return path
    built_in = STRATEGY_DIR / f"{reference}.yaml"
    if built_in.is_file():
        return built_in
    raise ValueError(f"strategy is neither a YAML path nor a built-in id: {reference!r}")


def _load_factors(override_dir: Path | None) -> dict[str, FactorDefinition]:
    definitions: dict[str, FactorDefinition] = {}
    for directory in (FACTOR_DIR, override_dir):
        if directory is None:
            continue
        if not directory.is_dir():
            raise ValueError(f"factor directory does not exist: {directory}")
        for path in sorted(directory.glob("*.yaml")):
            factor = load_factor(path)
            definitions[factor.id] = factor
    return definitions


def _load_positions(path: Path) -> dict[date, dict[str, float]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    elif path.suffix.lower() in {".parquet", ".pq"}:
        rows = pq.read_table(path).to_pylist()
    else:
        raise ValueError("positions must be CSV or Parquet")
    required = {"date", "security_id", "weight"}
    if not rows or not required <= set(rows[0]):
        raise ValueError("positions require date, security_id, and weight columns")

    positions: dict[date, dict[str, float]] = {}
    for number, row in enumerate(rows, start=2):
        day = row["date"]
        if isinstance(day, datetime):
            day = day.date()
        elif not isinstance(day, date):
            day = date.fromisoformat(str(day))
        security_id = str(row["security_id"]).strip()
        weight = float(row["weight"])
        if not security_id:
            raise ValueError(f"positions row {number} has a blank security_id")
        daily = positions.setdefault(day, {})
        if security_id in daily:
            raise ValueError(f"duplicate position for {security_id} on {day}")
        daily[security_id] = weight
    return positions


def _month_ends(start: date, end: date) -> list[date]:
    if start >= end:
        raise ValueError("--start must precede --end")
    current = date(start.year, start.month, calendar.monthrange(start.year, start.month)[1])
    dates: list[date] = []
    while current <= end:
        dates.append(current)
        year, month = current.year + (current.month == 12), current.month % 12 + 1
        current = date(year, month, calendar.monthrange(year, month)[1])
    return dates


def _parse_date(value: str, option: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid {option} {value!r}: expected YYYY-MM-DD") from exc


@app.command()
def score(
    run_id: str = typer.Argument(...),
    runs_dir: Path = typer.Option(Path("artifacts/runs"), help="Stored runs directory"),
) -> None:
    """Re-render the validity scorecard for a stored run."""
    try:
        typer.echo(render_markdown(load_result(runs_dir / run_id)))
    except Exception as exc:
        typer.echo(f"score failed: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def attribute(
    run_id: str = typer.Argument(...),
    runs_dir: Path = typer.Option(Path("artifacts/runs"), help="Stored runs directory"),
    output: Path | None = typer.Option(None, help="Optional JSON output path"),
) -> None:
    """Basic return-risk attribution for a stored run."""
    try:
        text = json.dumps(asdict(attribute_risk(load_result(runs_dir / run_id))), indent=2)
        if output is None:
            typer.echo(text)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text + "\n", encoding="utf-8")
            typer.echo(f"attribution -> {output}")
    except Exception as exc:
        typer.echo(f"attribute failed: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def report(
    run_id: str = typer.Argument(...),
    runs_dir: Path = typer.Option(Path("artifacts/runs"), help="Stored runs directory"),
    output: Path | None = typer.Option(None, help="Optional Markdown output path"),
) -> None:
    """Render the full report (scorecard section is not optional)."""
    try:
        text = render_markdown(load_result(runs_dir / run_id))
        if output is None:
            typer.echo(text)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text, encoding="utf-8")
            typer.echo(f"report -> {output}")
    except Exception as exc:
        typer.echo(f"report failed: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command("snapshot")
def snapshot_command(
    as_of: str = typer.Option(..., help="ISO date or timezone-aware timestamp"),
    store: Path = typer.Option(..., help="Ledger DuckDB store"),
    target_dir: Path = typer.Option(
        Path("artifacts/snapshots"), help="Content-addressed snapshot directory"
    ),
) -> None:
    """Materialize a content-addressed store snapshot at as_of."""
    try:
        scope = _parse_as_of(as_of)
        target_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target_dir) as temporary:
            work = Path(temporary) / "snapshot"
            database = DuckDBDataStore(store)
            try:
                ref = database.snapshot(as_of=scope, target_dir=work)
            finally:
                database.close()
            final = target_dir / ref.content_hash
            if not final.exists():
                shutil.move(str(work), final)
        typer.echo(f"snapshot {ref.content_hash} -> {final}")
    except Exception as exc:
        typer.echo(f"snapshot failed: {exc}", err=True)
        raise typer.Exit(1) from exc


def _parse_as_of(value: str) -> AsOf:
    try:
        if "T" not in value and " " not in value:
            parsed = datetime.combine(date.fromisoformat(value), time.max, tzinfo=UTC)
        else:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("timestamp must include a timezone")
        return AsOf.at(parsed)
    except ValueError as exc:
        raise ValueError(f"invalid --as-of {value!r}: {exc}") from exc


@app.command()
def adapters() -> None:
    """List installed adapter plugins (entry-point discovery, spec §3.1)."""
    found = discover_adapters()
    if not found:
        typer.echo("no adapters installed (pip install ledger registers the built-ins)")
        return
    for adapter in found:
        typer.echo(f"{adapter.name}\t{adapter.entry_point.value}")


def main() -> None:
    app()
