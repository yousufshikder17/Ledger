"""Honest performance attribution (spec §8)."""

from ledger.attribution.decomposition import FactorDecomposition, decompose
from ledger.attribution.risk import RiskAttribution, attribute_risk

__all__ = ["FactorDecomposition", "RiskAttribution", "attribute_risk", "decompose"]
