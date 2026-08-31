# Ledger

Ledger is a pre-alpha quantitative research workbench focused on point-in-time
data handling and explicit validity reporting.

The repository currently implements the observation schema, point-in-time
store, lookahead guard, FRED and unadjusted Yahoo daily-bar ingestion with
corporate actions, point-in-time CSV universes and entity mappings,
declarative factors and strategies, a shared walk-forward simulator, portable
JSON/Parquet run artifacts, Parquet panel export, return/factor attribution,
and validity calculations including probabilistic and deflated Sharpe ratios,
multiple-testing corrections, and walk-forward consistency.

## Implemented safeguards

- **Two clocks on every observation** — `event_time` (what it pertains to)
  and `knowledge_time` (when it was knowable) are distinct types. Store reads
  are `as_of`-scoped; nothing with
  `knowledge_time > as_of` is ever visible.
- **The backfill lookahead guard** rejects historical rows stamped "knowable
  now" (the classic backfill bug), missing provider vintages, and future
  knowledge stamps. `DataStore.write` accepts only the guard's proof type.
- **`BacktestResult` cannot exist without a scorecard** — the scorecard is a
  required constructor field, hash-bound to the exact result, and the
  dataclass is frozen. `ScoredResult` is the same type; renderers refuse
  anything else.
- **The number of trials is counted** — the trials ledger registers every
  scored variant; DSR deflation and the Bonferroni/BHY family size read from
  it, so "forgetting" trials cannot shrink the correction.

## Install from a source checkout

```bash
python -m venv .venv
# Activate with `. .venv/bin/activate` on POSIX or `.venv\Scripts\activate` on Windows.
pip install -e . --group dev
pytest
```

This project is not currently published to PyPI. The distribution name is
provisional; install it from the checked-out repository as shown above.

The `ledger` CLI can list adapters, ingest configured sources, materialize
content-addressed snapshots, execute monthly backtests, and render stored
scorecards, attribution, and reports. Backtests read immutable snapshots only.
YAML factor definitions are the default; precomputed CSV or Parquet positions
with `date`, `security_id`, and `weight` columns are also accepted and are
marked as externally computed on the validity scorecard.

```bash
ledger backtest \
  --strategy qmv_long_short \
  --snapshot artifacts/snapshots/<content-hash> \
  --universe-csv data/sp500_membership.csv \
  --start 2015-01-01 \
  --end 2025-01-31
```

Use `--positions positions.parquet` to run the same simulator with externally
computed weights. Every successful run is stored under
`artifacts/runs/<run-id>` with its mandatory scorecard and hashed artifacts.

## Optional Stratum integration

Ledger can operate independently. When Stratum is available, the included
`StratumAdapter` can ingest observations from a Stratum DuckDB store or a
materialized Parquet snapshot while preserving event and knowledge timestamps.
Snapshot content hashes can be recorded in backtest manifests for
reproducibility across the two projects.

No Stratum installation is required for Ledger's other adapters, store,
backtesting types, or validity calculations.

## Layout

```
src/ledger/
  schema/       observation envelope and event/knowledge clocks
  guard/        backfill lookahead guard (proof-token validation)
  store/        bitemporal DuckDB+Parquet PIT store, content-addressed snapshots
  adapters/     pluggable data, cost-model, output, and Stratum adapters
  resolver/     point-in-time entity resolution
  factors/      declarative YAML factors + PIT-safe cross-sectional transforms
  strategy/     declarative strategies (walk-forward is the default)
  backtest/     simulation contract, walk-forward splitter, manifest, scored result
  validity/     PSR/DSR (Bailey–LdP 2014), Bonferroni/BHY, trials ledger,
                walk-forward consistency, scorecard, gate
  attribution/  factor decomposition + risk attribution
  report/       Markdown renderer (scorecard block is not removable)
  cli/          typer app
```
