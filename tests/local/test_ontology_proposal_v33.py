"""Exercise the ontology broker schema through the design and enrichment handoffs."""

import json

import pytest

from harness.broker import AutoMessageBroker, BrokerError, PromptRelease, ScriptedTransport
from harness.broker.context import _validation_feedback
from harness.broker.dto import OntologyProposal, provider_schema
from harness.broker.ontology_validation import OntologyValidationError, validate_ontology
from harness.model_lab.design_package import build_design_package, build_execution_contract
from harness.model_lab.orchestration import context
from harness.service_ontology.bridge import ontology_proposal_to_service_ontology
from harness.service_ontology.linkml_store import from_linkml_yaml, to_linkml_yaml
from test_design_package import config
from test_ontology_harness import ROOT, SCOPE, STATE, _approval, _artifact, _dispatch, _inputs, _property, _proposal


pytestmark = pytest.mark.local_contract


def _observations():
    return [{
        "observation_id": f"관찰 {index}", "topic": "계획 수량의 보정",
        "summary": "수량이 0인 경우와 음수 보정을 따로 확인합니다.",
        "evidence": "등록된 값 설명 두 건", "kind": kind,
        "related_properties": ["entries.planned_units", "entries.day"],
    } for index, kind in enumerate(("observed", "hypothesis", "quirk", "caveat"), start=1)]


def test_current_provider_and_static_schema_publish_observations_and_generic_connector():
    published = json.loads((ROOT / "schemas" / "llm" / "OntologyProposal.schema.json").read_text(encoding="utf-8"))
    current = json.loads(PromptRelease.load(ROOT / "prompts").for_role("ontology").schema_json)
    assert published == current == provider_schema("ontology")
    definitions = current["$defs"]
    observation = definitions["ObservationProposal"]
    assert set(observation["required"]) == set(_observations()[0])
    assert observation["properties"]["kind"]["enum"] == ["observed", "hypothesis", "quirk", "caveat"]
    assert "observations" in definitions["OntologyPayload"]["required"]
    assert "generic_public_table" in definitions["ExternalReferenceProposal"]["properties"]["connector"]["anyOf"][0]["enum"]
    options = definitions["PublicParametersProposal"]["properties"]
    assert options["timezone"]["anyOf"][0]["type"] == "string"
    assert options["holiday_provider"]["anyOf"][0]["enum"] == ["nager", "us_opm"]
    assert options["weather_provider"]["anyOf"][0]["enum"] == ["gfs_archive", "open_meteo"]


def test_observations_and_property_metadata_survive_broker_linkml_and_design(monkeypatch):
    proposal = _proposal()
    payload = proposal["payload"]
    payload["observations"] = _observations()
    property_values = ["0 = 출처에 수량 0으로 기록", "-1 = 사후 정정"]
    planned = payload["entities"][0]["properties"][0]
    planned["special_values"] = property_values
    payload["entities"][0]["properties"].append(
        _property("confirmed_units", role="outcome", availability="after_outcome")
    )
    receipt = _dispatch(proposal)
    catalog = ontology_proposal_to_service_ontology(receipt, _inputs())
    assert [item.model_dump() for item in catalog.observations] == payload["observations"]
    property_ = catalog.entities[0].properties[0]
    assert property_.meaning == planned["meaning"]
    assert property_.role == planned["role"]
    assert property_.special_values == property_values

    yaml = to_linkml_yaml(catalog)
    assert from_linkml_yaml(yaml).digest() == catalog.digest()
    package = build_design_package(ontology=yaml, design_agreement={
        "recommended_track": "predictive_modeling", "decision_grain": "asset and day",
        "decision_time": "Prior day", "approved_inputs": ["planned_units"],
        "outcome_columns": ["confirmed_units"],
    })
    assert package.feature_available_on == {"planned_units": "availability_at"}
    settings = {**config(), "target_col": "confirmed_units", "group_col": "asset"}
    with pytest.raises(ValueError, match="Dated tables require"):
        build_execution_contract(package, settings)
    settings.pop("confirmation_fraction")
    settings.update(
        split_mode="chronological", origin_col="day", target_maturity_days=1, holdout_start="2025-01-15",
        folds=[dict(fold_id="search", train_end="2025-01-02", validation_start="2025-01-04", validation_end="2025-01-06")],
        confirmation_folds=[dict(fold_id="confirm", train_end="2025-01-08", validation_start="2025-01-10", validation_end="2025-01-12")],
    )
    execution = build_execution_contract(package, settings)
    monkeypatch.setattr(context, "_runtime_context", lambda: ({}, [], "unavailable"))
    design = context.build_model_design_context(package, execution)["ontology"]
    assert design["observations"] == payload["observations"]
    property_summary = design["entities"][0]["properties"][0]
    assert property_summary["role"] == property_.role
    assert property_summary["special_values"] == property_values


@pytest.mark.parametrize("change", ["demote", "omit", "exclude", "document", "omit_entity", "external", "alias"])
def test_agreed_adr_must_remain_an_input(change):
    table_id = "hotel_bookings"
    signals = ["lead_time", "adr", "manual_adjustment", "settled_rate"]
    exclusions = [f"{table_id}.manual_adjustment", "partner.adr"]
    artifacts = (*_inputs(), _artifact("bookings", "data_profile", {"tables": [{
        "table_id": table_id, "status": "profiled", "columns": [
            "booking_id", "lead_time", "adr", "manual_adjustment",
            {"name": "settled_rate", "availability": "after_outcome"},
        ],
    }]}), _artifact("handoff", "consultation_handoff", {
        "recommended_track": "predictive_modeling", "ready_for_ontology": True,
        "excluded_inputs": exclusions,
        "decision_terms": {"signal_columns": [{"table_id": table_id, "column": column} for column in signals]},
    }))
    proposal = _proposal()
    payload = proposal["payload"]
    adr = _property("adr", availability="after_close", basis="The previous day closed before the decision.")
    entity = {
        "name": "bookings", "source_artifact_id": "bookings", "source_table_id": table_id,
        "source_status": "materialized", "key_columns": ["booking_id"], "available_at_column": None,
        "meaning": "Hotel bookings", "properties": [_property("lead_time", availability="static"), adr],
    }
    payload["entities"].append(entity)
    payload["excluded_inputs"] = list(exclusions)
    assert _dispatch(proposal, artifacts).envelope["action"] == "propose_ontology"

    if change == "demote":
        adr.update(role="metadata", availability="unknown", availability_basis=None)
    elif change == "omit":
        entity["properties"].remove(adr)
    elif change == "exclude":
        entity["properties"].remove(adr)
        payload["excluded_inputs"].append(f"{table_id}.adr")
    elif change == "document":
        entity.update(source_status="documented", properties=[])
    elif change == "omit_entity":
        payload["entities"].remove(entity)
    elif change == "external":
        entity["properties"] = []
        payload["external_references"] = [{
            "reference_id": table_id, "source_artifact_id": "bookings", "status": "reference_only",
            "effective_at_column": None, "published_at_column": None, "join_keys": [], "rationale": "For reference",
        }]
    else:
        entity["name"] = "partner"
        entity["properties"].remove(adr)

    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        _dispatch(proposal, artifacts)
    assert error.value.reason == "invalid_ontology_agreed_signal_role"
    feedback = _validation_feedback(error.value.code, error.value.reason)
    for field in ('decision_terms.signal_columns', 'role="input"', 'role="metadata"', 'availability_basis'):
        assert field in feedback["hint"]

    dto = OntologyProposal.model_validate(proposal)
    inputs = [{"artifact_id": artifact.artifact_id, "kind": artifact.kind, "content": json.loads(artifact.content_json)}
              for artifact in artifacts]
    with pytest.raises(OntologyValidationError, match=r"hotel_bookings\.adr.*role=input"):
        validate_ontology(dto.action, dto.payload, inputs)


def test_agreed_external_signal_requires_input_after_verified_join():
    artifacts = (*_inputs(), _approval(), _artifact("handoff", "consultation_handoff", {
        "recommended_track": "predictive_modeling", "ready_for_ontology": True,
        "decision_terms": {"accepted_external_tables": ["rates"], "signal_columns": [
            {"table_id": "entries", "column": "planned_units"}, {"table_id": "rates", "column": "multiplier"},
        ]},
    }))
    proposal = _proposal(with_external=True)
    payload = proposal["payload"]
    assert _dispatch(proposal, artifacts).envelope["action"] == "propose_ontology"

    payload["entities"][1]["properties"][0].update(role="metadata", availability="unknown")
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        _dispatch(proposal, artifacts)
    assert error.value.reason == "invalid_ontology_agreed_signal_role"

    payload["external_references"][0]["status"] = "candidate"
    payload["relationships"][0]["status"] = "candidate"
    assert _dispatch(proposal, artifacts).envelope["action"] == "propose_ontology"


@pytest.mark.parametrize(("field", "value", "error"), [
    ("observation_id", "관찰 2", "LLM_SEMANTIC_INVALID"),
    ("evidence", "  ", "LLM_SEMANTIC_INVALID"),
    ("kind", "guess", "LLM_SCHEMA_INVALID"),
    ("related_properties", ["  "], "LLM_SEMANTIC_INVALID"),
])
def test_broker_validates_observation_fields(field, value, error):
    proposal = _proposal()
    observations = _observations()
    observations[0][field] = value
    proposal["payload"]["observations"] = observations
    with pytest.raises(BrokerError, match=f"^{error}$"):
        _dispatch(proposal)


def _generic_reference(**changes):
    return {
        "reference_id": "weather-measurements", "status": "candidate", "connector": "generic_public_table",
        "name": "Daily weather measurements", "url": "https://weather.example.gov/observations.json",
        "source_identifiers": ["Daily weather observations"], "join_keys": [],
        "rationale": "Compare weather changes across visit days", "base_entity": "entries", "left_on": ["day"],
        "published_at_column": "published_at", "effective_at_column": "effective_on",
        "parameters": {"generic": {
            "dataset_id": "daily-weather", "data_format": "json", "access": "public",
            "catalog_url": "https://weather.example.gov/catalog.json",
            "join_key_columns": ["effective_on"], "feature_columns": ["rainfall"],
            "availability_basis": "after_close", "license": "CC BY 4.0",
        }}, **changes,
    }


def test_generic_candidate_carries_source_identity_clocks_and_join_to_catalog():
    proposal = _proposal()
    reference = _generic_reference()
    proposal["payload"]["external_references"] = [reference]
    catalog = ontology_proposal_to_service_ontology(_dispatch(proposal), _inputs())
    entry = next(item for item in catalog.external_references if item.reference_id == reference["reference_id"])
    assert entry.status == "candidate"
    assert entry.name == reference["name"]
    assert entry.url == reference["url"]
    assert entry.base_entity == "entries"
    assert entry.left_on == ["day"]
    assert entry.right_on == ["effective_on"]
    assert entry.published_at_column == "published_at"
    assert entry.parameters.generic.effective_at_column == "effective_on"
    assert entry.parameters.generic.feature_columns == ["rainfall"]
    assert set(reference["source_identifiers"]) <= set(entry.source_identifiers)
    assert from_linkml_yaml(to_linkml_yaml(catalog)).digest() == catalog.digest()


@pytest.mark.parametrize("explicit_binding", [True, False])
def test_broker_generic_table_can_reach_verified_public_enrichment(tmp_path, explicit_binding):
    proposal = _proposal()
    reference = _generic_reference()
    del reference["parameters"]["generic"]["catalog_url"]
    if not explicit_binding:
        del reference["left_on"]
    proposal["payload"]["external_references"] = [reference]
    seen = []

    def fetch(url):
        seen.append(url)
        return b'[{"effective_on":"2025-02-01","published_at":"2025-02-01T17:00:00+09:00","rainfall":3.2}]'

    catalog = ontology_proposal_to_service_ontology(
        _dispatch(proposal), _inputs(), enrichment_dir=tmp_path, enrichment_options={"fetcher": fetch},
    )
    entry = next(item for item in catalog.external_references if item.reference_id == reference["reference_id"])
    assert seen == [reference["url"]]
    assert entry.status == "joined"
    assert entry.published_at_column == "published_at"
    assert (entry.left_on, entry.right_on) == (["day"], ["effective_on"])
    assert entry.relationship_ids and entry.provenance_sha256


def test_broker_generic_stream_is_recorded_for_operator_without_fetch(tmp_path):
    proposal = _proposal()
    reference = _generic_reference(url="wss://weather.example.gov/live")
    reference["parameters"]["generic"]["access"] = "stream"
    proposal["payload"]["external_references"] = [reference]

    def fetch(url):
        pytest.fail(f"Real-time source reached the public fetcher: {url}")

    catalog = ontology_proposal_to_service_ontology(
        _dispatch(proposal), _inputs(), enrichment_dir=tmp_path, enrichment_options={"fetcher": fetch},
    )
    entry = next(item for item in catalog.external_references if item.reference_id == reference["reference_id"])
    gap = next(item for item in catalog.gaps if item.reference_id == entry.reference_id)
    assert entry.status == "blocked"
    assert gap.resolution == "service_operator"
    assert gap.data_category == "realtime_stream"


@pytest.mark.parametrize("rejected", ["Daily weather observations", "daily-weather", "weather.example.gov"])
def test_generic_candidate_cannot_restore_rejected_alias(rejected):
    proposal = _proposal()
    proposal["payload"]["external_references"] = [_generic_reference()]
    handoff = _artifact("handoff", "consultation_handoff", {"rejected_terms": [rejected]})
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$"):
        _dispatch(proposal, (*_inputs(), handoff))


@pytest.mark.parametrize("changes", [
    {"url": "next/weather.json"},
    {"right_on": ["observation_day"]},
    {"parameters": {"generic": {"join_key_columns": ["effective_on"], "effective_at_column": "observation_day"}}},
])
def test_generic_candidate_requires_consistent_source_metadata(changes):
    proposal = _proposal()
    proposal["payload"]["external_references"] = [_generic_reference(**changes)]
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$"):
        _dispatch(proposal)


def test_archived_extended_ontology_schema_does_not_accept_new_connector_enum():
    release = PromptRelease.load(ROOT / "prompts", version="2.4.0", revision="prompt-compression.1")
    proposal = _proposal()
    proposal["payload"]["external_references"] = [{
        "reference_id": "extra-source", "status": "candidate", "connector": "generic_public_table",
        "join_keys": [], "rationale": "Future data source",
    }]
    broker = AutoMessageBroker(release, ScriptedTransport([proposal]))
    with pytest.raises(BrokerError, match="^LLM_SCHEMA_INVALID$"):
        broker.dispatch(SCOPE, STATE, _inputs())
