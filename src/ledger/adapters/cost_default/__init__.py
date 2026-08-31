"""Default US-equity transaction-cost model (spec §6.4).

Conservative by construction: commission + half-spread by liquidity tier +
√-impact slippage (k·σ·√(order/ADV)). A backtest run with this model off is
labeled ``gross/illustrative`` on the scorecard — it can never be mistaken
for net.
"""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from typing import Any

from ledger.adapters.base import (
    CapabilityManifest,
    CostBreakdown,
    CostModelAdapter,
    MarketSnapshot,
    ProposedFill,
    TimeWindow,
)
from ledger.adapters.context import AdapterContext
from ledger.schema.observation import Observation

__all__ = ["DefaultCostModelAdapter"]


class DefaultCostModelAdapter(CostModelAdapter):
    def __init__(self) -> None:
        self._commission_bps = 0.5
        self._impact_k = 0.1

    async def configure(self, config: dict[str, Any], ctx: AdapterContext) -> None:
        self._commission_bps = float(config.get("commission_bps", 0.5))
        self._impact_k = float(config.get("impact_k", 0.1))
        if self._commission_bps < 0.0 or self._impact_k < 0.0:
            raise ValueError("commission_bps and impact_k must be non-negative")

    def cost_bps(self, fill: ProposedFill, mkt: MarketSnapshot) -> CostBreakdown:
        """Commission + half-spread + √-impact slippage, in bps (§6.4)."""
        participation = fill.quantity / mkt.adv if mkt.adv > 0 else 1.0
        slippage_bps = self._impact_k * mkt.volatility * math.sqrt(participation) * 1e4
        return CostBreakdown(
            commission_bps=self._commission_bps,
            spread_bps=mkt.half_spread_bps,
            slippage_bps=slippage_bps,
        )

    async def backfill(self, window: TimeWindow) -> AsyncIterator[Observation]:
        raise NotImplementedError("cost models ingest nothing")
        yield  # pragma: no cover

    async def poll(self) -> AsyncIterator[Observation]:
        raise NotImplementedError("cost models ingest nothing")
        yield  # pragma: no cover

    def capabilities(self) -> CapabilityManifest:
        return CapabilityManifest(data_types=[], native_frequency="n/a", supports_restatement=False)
