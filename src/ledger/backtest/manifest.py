"""The backtest run manifest (spec §6.6, §7.1).

A backtest is a pure function of immutable inputs: same snapshot hash,
strategy hash, universe, cost model, and seed → identical result *and*
identical scorecard, on any machine. The manifest names those inputs and is
content-hashed; the scorecard's reproducibility stamp embeds it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from ledger.strategy.definition import WalkForwardSpec

__all__ = ["BacktestManifest"]


@dataclass(frozen=True, kw_only=True, slots=True)
class BacktestManifest:
    run_id: str
    #: Content-addressed PIT store snapshot the run read (spec §2.3, §4.8).
    #: Research reads only this immutable snapshot, never the live network
    #: (spec §2.4) — the structural guarantee against fetching future data.
    snapshot_hash: str
    strategy_id: str
    strategy_hash: str
    universe_id: str
    cost_model_id: str
    seed: int
    code_version: str
    portfolio_nav: float = 1_000_000.0
    cost_parameters: tuple[tuple[str, float], ...] = ()
    embargo_days: int = 1
    walk_forward: WalkForwardSpec | None = None
    #: Adapter ids that supplied observations to this run's snapshot.
    data_sources: tuple[str, ...] = ()
    #: Content hash of the sibling Stratum snapshot consumed via
    #: ``ledger.adapters.stratum``, when any input signals came from a local
    #: Stratum signal store. Optional: None means no Stratum data was used.
    #: With it, a run that mixes Ledger market data and Stratum alt-data
    #: signals is reproducible end-to-end — both stores are pinned by hash.
    stratum_snapshot_id: str | None = None

    def content_hash(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()
