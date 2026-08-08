"""Envelope invariants: PIT correctness at the schema level (spec §4.3)."""

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from ledger.schema.observation import Observation
from ledger.schema.payloads import GenericPayload, MacroSeriesPayload
from ledger.schema.times import EventTime, IngestTime, KnowledgeTime


def make_observation(**overrides):
    base = {
        "observation_id": "obs-1",
        "data_type": "macro.series",
        "run_id": "run-1",
        "source_id": "fred",
        "adapter_id": "fred",
        "native_entity": "UNRATE",
        "event_time": EventTime.at(datetime(2026, 4, 30, tzinfo=UTC)),
        "knowledge_time": KnowledgeTime.at(datetime(2026, 5, 8, tzinfo=UTC)),
        "vintage_id": "alfred-2026-05-08",
        "license_tag": "fred-terms",
        "payload": MacroSeriesPayload(value=4.1, unit="percent", reference_period="2026-04"),
    }
    base.update(overrides)
    return Observation(**base)


def test_knowledge_time_is_required_at_the_type_level():
    with pytest.raises(TypeError):
        Observation(  # no knowledge_time — must not construct
            observation_id="obs-2",
            data_type="macro.series",
            run_id="run-1",
            source_id="fred",
            adapter_id="fred",
            native_entity="UNRATE",
            event_time=EventTime.at(datetime(2026, 4, 30, tzinfo=UTC)),
            license_tag="fred-terms",
            payload=MacroSeriesPayload(value=4.1, unit="percent", reference_period="2026-04"),
        )


def test_event_time_cannot_be_passed_as_knowledge_time():
    et = EventTime.at(datetime(2026, 4, 30, tzinfo=UTC))
    with pytest.raises(TypeError, match="non-interchangeable"):
        make_observation(knowledge_time=et)
    kt = KnowledgeTime.at(datetime(2026, 4, 30, tzinfo=UTC))
    with pytest.raises(TypeError, match="event_time"):
        make_observation(event_time=kt)


def test_payload_may_not_be_relabeled():
    with pytest.raises(ValueError, match="relabeled"):
        make_observation(data_type="market.bar")


def test_envelope_is_frozen():
    observation = make_observation()
    with pytest.raises(FrozenInstanceError):
        observation.knowledge_time = KnowledgeTime.at(datetime(2020, 1, 1, tzinfo=UTC))


def test_required_fields_must_be_nonempty():
    with pytest.raises(ValueError, match="license_tag"):
        make_observation(license_tag="")


def test_stamped_and_resolved_return_copies():
    observation = make_observation()
    stamped = observation.stamped(IngestTime.at(datetime(2026, 5, 9, tzinfo=UTC)))
    assert observation.ingest_time is None
    assert stamped.ingest_time is not None
    resolved = stamped.resolved("SEC-0001")
    assert resolved.security_id == "SEC-0001"


def test_publication_lag_diagnostic():
    assert make_observation().publication_lag().days == 8


def test_generic_payload_preserves_unknown_types():
    observation = make_observation(
        data_type="social.sentiment",
        payload=GenericPayload(kind="social.sentiment", fields={"score": 0.4}),
    )
    assert observation.payload.data_type() == "social.sentiment"
