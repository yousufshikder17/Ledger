"""BacktestManifest reproducibility semantics, including the Stratum pin."""

from dataclasses import FrozenInstanceError

import pytest

from ledger.backtest.manifest import BacktestManifest
from ledger.strategy.definition import WalkForwardSpec


def make_manifest(**overrides):
    base = {
        "run_id": "run-1",
        "snapshot_hash": "snap-abc",
        "strategy_id": "qmv_long_short",
        "strategy_hash": "strat-1",
        "universe_id": "sp500_pit",
        "cost_model_id": "cost_default",
        "seed": 42,
        "code_version": "0.1.0.dev0",
    }
    base.update(overrides)
    return BacktestManifest(**base)


def test_stratum_snapshot_id_is_optional_and_defaults_to_none():
    assert make_manifest().stratum_snapshot_id is None


def test_stratum_snapshot_id_changes_the_content_hash():
    without = make_manifest()
    with_pin = make_manifest(stratum_snapshot_id="abc123")
    assert without.content_hash() != with_pin.content_hash()


def test_content_hash_is_deterministic():
    a = make_manifest(walk_forward=WalkForwardSpec(train_months=36, test_months=12, step_months=12))
    b = make_manifest(walk_forward=WalkForwardSpec(train_months=36, test_months=12, step_months=12))
    assert a.content_hash() == b.content_hash()


def test_any_input_change_changes_the_hash():
    base = make_manifest()
    assert base.content_hash() != make_manifest(seed=43).content_hash()
    assert base.content_hash() != make_manifest(snapshot_hash="snap-def").content_hash()


def test_manifest_is_frozen():
    manifest = make_manifest()
    with pytest.raises(FrozenInstanceError):
        manifest.seed = 1
