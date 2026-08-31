"""Research CLI (spec §10 MVP item 1): subcommands map to pipeline stages.

``ledger ingest / backtest / score / attribute / report / snapshot`` — plus
``adapters`` for plugin listing. Every result-producing command emits a
``ScoredResult`` rendering; there is no flag to suppress the scorecard.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from datetime import UTC, date, datetime, time
from pathlib import Path

import typer

from ledger.adapters.discovery import discover_adapters
from ledger.run.ingest import load_ingest_config, run_ingest
from ledger.schema.times import AsOf
from ledger.store.duckdb_store import DuckDBDataStore

app = typer.Typer(
    name="ledger",
    help="Quantitative research workbench with enforced research hygiene.",
    no_args_is_help=True,
)

_NOT_IMPLEMENTED = (
    "not implemented yet (MVP item {item}) — the scaffold wires the pipeline; "
    "see the public README for current implementation status"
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
    walk_forward: bool = typer.Option(
        True, help="walk-forward mode (default; disabling stamps IN-SAMPLE ONLY)"
    ),
) -> None:
    """Run a bias-controlled backtest; output is a ScoredResult, always."""
    typer.echo(_NOT_IMPLEMENTED.format(item="7-8"))
    raise typer.Exit(1)


@app.command()
def score(run_id: str = typer.Argument(...)) -> None:
    """Re-render the validity scorecard for a stored run."""
    typer.echo(_NOT_IMPLEMENTED.format(item="8"))
    raise typer.Exit(1)


@app.command()
def attribute(run_id: str = typer.Argument(...)) -> None:
    """Factor decomposition + risk attribution for a stored run."""
    typer.echo(_NOT_IMPLEMENTED.format(item="9"))
    raise typer.Exit(1)


@app.command()
def report(run_id: str = typer.Argument(...)) -> None:
    """Render the full report (scorecard section is not optional)."""
    typer.echo(_NOT_IMPLEMENTED.format(item="9"))
    raise typer.Exit(1)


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
