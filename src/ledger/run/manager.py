"""The run manager (spec §2.4): ingestion vs research, structurally split.

**Ingestion** (network-touching) is strictly separated from **research**
(pure, reproducible): research reads only the immutable store snapshot named
in the run manifest, never the live network. This split is the structural
guarantee that a backtest cannot fetch future data.
"""

from __future__ import annotations

from ledger._ids import new_id
from ledger.backtest.manifest import BacktestManifest
from ledger.store.interface import SnapshotRef
from ledger.strategy.definition import StrategyDefinition

__all__ = ["RunManager"]

#: Stamped into manifests; CI regenerates from the git describe output.
CODE_VERSION = "0.1.0.dev0"


class RunManager:
    """Builds reproducible run manifests binding (snapshot, strategy,
    universe, costs, seed) — spec §6.6."""

    def new_run_id(self) -> str:
        return new_id("run-")

    def manifest_for(
        self,
        *,
        snapshot: SnapshotRef,
        strategy: StrategyDefinition,
        cost_model_id: str,
        seed: int,
        portfolio_nav: float = 1_000_000.0,
        cost_parameters: tuple[tuple[str, float], ...] = (),
        data_sources: tuple[str, ...] = (),
        stratum_snapshot_id: str | None = None,
    ) -> BacktestManifest:
        """Bind a run's immutable inputs. ``stratum_snapshot_id`` pins the
        sibling Stratum snapshot when the run consumes Stratum data via
        ``ledger.adapters.stratum`` (StratumAdapter.snapshot_id())."""
        return BacktestManifest(
            run_id=self.new_run_id(),
            snapshot_hash=snapshot.content_hash,
            strategy_id=strategy.id,
            strategy_hash=strategy.content_hash(),
            universe_id=strategy.universe,
            cost_model_id=cost_model_id,
            seed=seed,
            code_version=CODE_VERSION,
            portfolio_nav=portfolio_nav,
            cost_parameters=cost_parameters,
            walk_forward=strategy.walk_forward,
            data_sources=data_sources,
            stratum_snapshot_id=stratum_snapshot_id,
        )
