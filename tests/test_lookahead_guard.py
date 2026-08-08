"""The backfill lookahead guard rejects fabricated knowledge (spec §3.6)."""

from datetime import UTC, datetime

import pytest

from ledger.adapters.manifest import parse_manifest
from ledger.guard.lookahead import (
    IngestMode,
    LookaheadGuard,
    LookaheadViolation,
    ValidatedObservation,
)
from ledger.schema.observation import Observation
from ledger.schema.payloads import GenericPayload
from ledger.schema.times import EventTime, KnowledgeTime

NOW = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)


def make_manifest(basis="publication", restatement=False):
    return parse_manifest(
        {
            "adapter": {
                "id": "test",
                "family": "market_data",
                "version": "0.1.0",
                "schema_version": "1",
                "config_schema": "config.schema.json",
                "license_tag": "test",
            },
            "pit": {
                "knowledge_time_basis": basis,
                "supports_restatement": restatement,
            },
        }
    )


def make_observation(event, knowledge, vintage_id="v1"):
    return Observation(
        observation_id="obs-1",
        data_type="market.bar",
        run_id="run-1",
        source_id="test",
        adapter_id="test",
        native_entity="AAPL",
        event_time=EventTime.at(event),
        knowledge_time=KnowledgeTime.at(knowledge),
        vintage_id=vintage_id,
        license_tag="test",
        payload=GenericPayload(kind="market.bar", fields={"close": 1.0}),
    )


def guard():
    return LookaheadGuard(now=lambda: NOW)


def test_future_knowledge_is_rejected():
    observation = make_observation(
        datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 2, tzinfo=UTC)
    )
    with pytest.raises(LookaheadViolation, match="future"):
        guard().validate(observation, manifest=make_manifest(), mode=IngestMode.POLL)


def test_backfill_now_stamp_is_rejected():
    """The classic backfill bug: a 2015 bar 'knowable' the moment we pulled it."""
    observation = make_observation(
        datetime(2015, 6, 1, tzinfo=UTC), datetime(2026, 7, 1, 11, 0, tzinfo=UTC)
    )
    with pytest.raises(LookaheadViolation, match="backfill-now-stamp"):
        guard().validate(observation, manifest=make_manifest(), mode=IngestMode.BACKFILL)


def test_backfill_with_real_historical_stamp_passes():
    observation = make_observation(
        datetime(2015, 6, 1, tzinfo=UTC), datetime(2015, 6, 2, tzinfo=UTC)
    )
    validated = guard().validate(observation, manifest=make_manifest(), mode=IngestMode.BACKFILL)
    assert validated.observation is observation


def test_now_stamp_is_honest_for_poll():
    observation = make_observation(
        datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, 11, 59, tzinfo=UTC)
    )
    guard().validate(observation, manifest=make_manifest(), mode=IngestMode.POLL)


def test_provider_vintage_requires_vintage_id():
    observation = make_observation(
        datetime(2026, 6, 1, tzinfo=UTC), datetime(2026, 6, 8, tzinfo=UTC), vintage_id=""
    )
    with pytest.raises(LookaheadViolation, match="provider-vintage"):
        guard().validate(
            observation,
            manifest=make_manifest(basis="provider_vintage"),
            mode=IngestMode.BACKFILL,
        )


def test_restatement_sources_require_vintage_id():
    observation = make_observation(
        datetime(2026, 6, 1, tzinfo=UTC), datetime(2026, 6, 8, tzinfo=UTC), vintage_id=""
    )
    with pytest.raises(LookaheadViolation, match="missing-vintage"):
        guard().validate(
            observation,
            manifest=make_manifest(restatement=True),
            mode=IngestMode.POLL,
        )


def test_validated_observation_cannot_be_forged():
    observation = make_observation(
        datetime(2026, 6, 1, tzinfo=UTC), datetime(2026, 6, 2, tzinfo=UTC)
    )
    with pytest.raises(TypeError, match="cannot be constructed directly"):
        ValidatedObservation(observation)
