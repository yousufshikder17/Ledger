"""Research CLI (spec §10 MVP item 1): subcommands map to pipeline stages.

``ledger ingest / backtest / score / attribute / report / snapshot`` — plus
``adapters`` for plugin listing. Every result-producing command emits a
``ScoredResult`` rendering; there is no flag to suppress the scorecard.
"""

from __future__ import annotations

from pathlib import Path

import typer

from ledger.adapters.discovery import discover_adapters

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
    typer.echo(_NOT_IMPLEMENTED.format(item="1-5"))
    raise typer.Exit(1)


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


@app.command()
def snapshot(as_of: str = typer.Option(..., help="ISO date for the knowledge axis")) -> None:
    """Materialize a content-addressed store snapshot at as_of."""
    typer.echo(_NOT_IMPLEMENTED.format(item="1"))
    raise typer.Exit(1)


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
