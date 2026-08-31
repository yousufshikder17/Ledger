"""Adapter manifests + declarative factor/strategy definitions load cleanly."""

from pathlib import Path

import pytest

from ledger.adapters.manifest import (
    AdapterFamily,
    KnowledgeTimeBasis,
    ManifestError,
    load_manifest,
    parse_manifest,
)
from ledger.factors.definition import load_factor
from ledger.factors.reference import FACTOR_DIR
from ledger.strategy.definition import load_strategy
from ledger.strategy.reference import STRATEGY_DIR

ADAPTERS_DIR = Path(__file__).resolve().parent.parent / "src" / "ledger" / "adapters"


@pytest.mark.parametrize(
    "package",
    [
        "yahoo_finance",
        "fred",
        "universe_csv",
        "fundamentals_csv",
        "cost_default",
        "parquet_panel",
        "stratum",
    ],
)
def test_every_shipped_adapter_manifest_is_valid(package):
    manifest = load_manifest(ADAPTERS_DIR / package / "manifest.toml")
    assert manifest.id == package
    assert (ADAPTERS_DIR / package / manifest.config_schema).exists()


def test_stratum_manifest_declares_honest_pit_semantics():
    manifest = load_manifest(ADAPTERS_DIR / "stratum" / "manifest.toml")
    assert manifest.family is AdapterFamily.SIGNAL_STORE
    assert manifest.pit.knowledge_time_basis is KnowledgeTimeBasis.PUBLICATION
    assert manifest.pit.supports_restatement


def test_fred_is_the_reference_restatement_implementation():
    manifest = load_manifest(ADAPTERS_DIR / "fred" / "manifest.toml")
    assert manifest.pit.knowledge_time_basis is KnowledgeTimeBasis.PROVIDER_VINTAGE
    assert manifest.pit.supports_restatement


def test_malformed_manifest_raises():
    with pytest.raises(ManifestError):
        parse_manifest({"adapter": {"id": "x"}})


def test_reference_factors_load_and_declare_knowledge_time_selection():
    yaml_files = sorted(FACTOR_DIR.glob("*.yaml"))
    assert len(yaml_files) == 3  # momentum, value, quality (MVP item 6)
    for path in yaml_files:
        factor = load_factor(path)
        assert factor.pit.as_of_rule == "knowledge_time"
        assert factor.family in ("momentum", "value", "quality")


def test_reference_value_uses_market_capitalization_not_share_price():
    factor = load_factor(FACTOR_DIR / "value_book_to_price.yaml")
    assert [value.get("concept") for value in factor.inputs] == [
        "StockholdersEquity",
        "MarketCapitalization",
    ]


@pytest.mark.parametrize(
    ("name", "universe"),
    [
        ("qmv_long_short", "sp500_pit"),
        ("etf_momentum_long_short", "liquid_etf_demo"),
    ],
)
def test_reference_strategies_load_with_walk_forward_default(name, universe):
    strategy = load_strategy(STRATEGY_DIR / f"{name}.yaml")
    assert strategy.id == name
    assert strategy.universe == universe
    assert strategy.walk_forward is not None
    assert strategy.walk_forward.train_months == 36
    assert (
        strategy.content_hash()
        == load_strategy(STRATEGY_DIR / f"{name}.yaml").content_hash()
    )
