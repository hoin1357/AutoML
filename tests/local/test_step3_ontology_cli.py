import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from shutil import copytree

import pytest

from harness._pipeline_intake import run_intake
from harness.broker import PromptRelease
from harness.broker.release import ontology_search_eda_instruction
from harness.cli import main
from harness.contracts.common import canonical_sha256
from harness.model_lab.design_package import build_design_package
from harness.service_ontology.bridge import OntologyConversionError, ontology_proposal_to_service_ontology
from harness.service_ontology.catalog import ServiceOntology
from harness.service_ontology.enrichment import enrich_ontology
from harness.service_ontology.linkml_store import from_linkml_yaml, to_linkml_yaml
from test_consultation_design_binding import evidence
from test_design_package import agreement as raw_agreement, ontology as raw_ontology
from test_ontology_harness import _inputs, _proposal, _property
from test_ontology_search_eda import RecordingTransport


PROMPTS = Path(__file__).resolve().parents[2] / "prompts"


def test_search_eda_prompt_is_registered_and_fingerprinted(tmp_path):
    current = tmp_path / "prompts"
    copytree(PROMPTS, current)
    active = PromptRelease.load(current)
    historical = [PromptRelease.load(current, version=version).release_id for version in ("2.3.0", "2.4.0")]
    prompt = current / "ontology_search_eda.md"
    source = prompt.read_text(encoding="utf-8")
    assert 15 <= len(source.splitlines()) <= 25
    assert 15 <= len((current / "ontology.md").read_text(encoding="utf-8").splitlines()) <= 30
    assert source in ontology_search_eda_instruction(current)
    prompt.write_text(source + "Search 탐색 결과를 비교한다.\n", encoding="utf-8")
    changed = PromptRelease.load(current)
    assert changed.release_id != active.release_id
    assert changed.roles == active.roles
    assert [PromptRelease.load(current, version=version).release_id for version in ("2.3.0", "2.4.0")] == historical


def test_cli_attaches_approved_local_csv_relative_to_manifest(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    table = incoming / "estimates.csv"
    table.write_text(
        "store,day,publication,reception,volume,private_notes\n"
        "001,2024-04-10,2024-04-08T02:00:00Z,2024-04-08T03:00:00Z,42,excluded\n"
        "001,2024-04-10,2024-04-09T01:00:00Z,2024-04-10T01:00:00Z,99,late\n",
        encoding="utf-8",
    )
    approval = incoming / "approved.json"
    approval.write_text(json.dumps([{
        "table_id": "estimates", "path": table.name, "expected_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
        "left_on": ["site"], "right_on": ["store"], "left_effective_day_col": "target_day",
        "right_effective_day_col": "day", "published_at_col": "publication", "received_at_col": "reception",
        "columns": ["volume"],
    }]), encoding="utf-8")
    base = tmp_path / "base.csv"
    base.write_text("site,target_day,origin\n001,2024-04-10,2024-04-09T03:00:00Z\n", encoding="utf-8")
    ontology = tmp_path / "ontology.json"
    ontology.write_text(json.dumps({
        "service_id": "example", "service_name": "Example", "scope": "Store forecasts",
        "inventory": [{"table_id": "ledger", "source_url": "urn:test:ledger", "asset": "ledger", "table": "ledger",
                       "status": "documented", "grain": "store-day"}],
        "entities": [{"entity_id": "store_day", "description": "Store days", "grain": "store-day", "status": "defined"}],
    }), encoding="utf-8")

    output = tmp_path / "run"
    assert main(["ontology", "enrich", "--ontology", str(ontology), "--output-dir", str(output), "--offline",
                 "--base-csv", str(base), "--approved-local-tables", str(approval), "--require-source", "estimates"]) == 0
    with (output / "enriched_features.csv").open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["site"] == "001"
    assert row["estimates__volume"] == "42"
    assert "estimates__private_notes" not in row
    receipt = json.loads((output / "asof_receipt.json").read_text(encoding="utf-8"))
    assert receipt["future_leakage_rows"] == 0


def test_verified_public_table_flows_through_linkml_into_design_package(tmp_path):
    url = "https://calendar.example.org/events.json"
    document = raw_ontology().model_dump(mode="json")
    document["inventory"][0]["columns"].append({"name": "day", "data_type": "date", "meaning": "Service day"})
    document["entities"][0]["properties"].append({
        "name": "day", "data_type": "date", "meaning": "Service day", "availability": "known_in_advance",
        "sources": [{"table_id": "source", "column": "day"}],
    })
    document["external_references"] = [{
        "reference_id": "events", "name": "Public event schedule", "url": url,
        "connector": "generic_public_table", "status": "candidate", "rationale": "Event days affect demand",
        "join_or_blocker": "Verify the public schedule", "base_entity": "rows",
        "left_on": ["day"], "right_on": ["calendar_date"],
        "parameters": {"generic": {"availability_basis": "known_in_advance"}},
    }]
    ontology = ServiceOntology.model_validate(document)
    body = b'{"license":"CC0-1.0","rows":[{"calendar_date":"2027-01-01","published_at":"2026-08-01T00:00:00Z","event_code":"001"}]}'

    def fetch(request_url):
        assert request_url == url
        return body

    original = build_design_package(ontology=ontology, design_agreement=raw_agreement())
    assert "event_code" not in original.approved_inputs
    joined = enrich_ontology(ontology, tmp_path, fetcher=fetch)
    linkml = to_linkml_yaml(joined)
    assert from_linkml_yaml(linkml) == joined
    package = build_design_package(ontology=linkml, design_agreement=raw_agreement())
    assert "event_code" in package.approved_inputs


@pytest.mark.parametrize(("path", "value", "code", "detail"), [
    (("entities", 0, "source_table_id"), "missing", "ontology_entity_invalid", "unambiguous source profile"),
    (("entities", 0, "key_columns"), [""], "ontology_entity_key_invalid", r"entities\.0\.key\.0"),
    (("entities", 0, "key_columns"), ["day", "day"], "ontology_entity_key_invalid", "Invalid key for entries"),
    (("relationships", 0, "left_entity"), "missing", "ontology_relationship_endpoint_invalid", "known endpoints"),
    (("relationships", 0, "left_columns"), [], "ontology_relationship_key_invalid", "zip"),
    (("external_references", 0, "rationale"), "", "ontology_external_reference_invalid",
     r"external_references\.0\.rationale"),
    (("entities", 0, "properties", 0, "availability_basis"), "", "ontology_property_clock_invalid",
     r"entities\.0\.properties\.0\.availability_basis"),
    (("entities", 0, "properties", 0, "data_type"), "", "ontology_property_type_invalid",
     r"entities\.0\.properties\.0\.data_type"),
    (("open_questions",), [17], "ontology_conversion_invalid", r"payload\.open_questions\.0"),
])
def test_bridge_reports_static_codes_and_keeps_local_detail(path, value, code, detail):
    proposal = _proposal(with_external=True)
    field_parent = proposal["payload"]
    for component in path[:-1]:
        field_parent = field_parent[component]
    field_parent[path[-1]] = value

    with pytest.raises(OntologyConversionError, match=detail) as failure:
        ontology_proposal_to_service_ontology(proposal, _inputs())

    assert failure.value.code == code


def test_bridge_reports_reference_ids_that_collide_after_conversion():
    proposal = _proposal()
    reference = {
        "reference_id": "Rate catalog",
        "status": "reference_only",
        "join_keys": [],
        "rationale": "Read the rates for context",
    }
    converted_id = f"reference-{canonical_sha256(reference['reference_id'])[:24]}"
    proposal["payload"]["external_references"] = [reference, dict(reference, reference_id=converted_id)]

    with pytest.raises(OntologyConversionError, match="Duplicate ontology identifier") as failure:
        ontology_proposal_to_service_ontology(proposal, _inputs())

    assert failure.value.code == "ontology_external_reference_invalid"


@pytest.mark.parametrize(("field", "reason"), [
    ("data_type", "ontology_property_type_invalid"),
    ("availability_basis", "ontology_property_clock_invalid"),
])
def test_intake_retries_catalog_conversion_with_static_feedback(tmp_path, field, reason):
    development = tmp_path / "events.csv"
    development.write_text(
        "item,day,known_on,done_on,count,resolved\n"
        "item-001,2025-01-01,2025-01-01,2025-01-03,12,25\n"
        "item-002,2025-01-02,2025-01-02,2025-01-04,16,33\n",
        encoding="utf-8",
    )
    valid = _proposal()
    payload = valid["payload"]
    payload["decision_grain"] = "item and day"
    payload["entities"][0].update(
        name="events", meaning="Queue events by item and date", grain="item and day",
        source_artifact_id="data-profile", key_columns=["item", "day"], available_at_column="known_on",
        properties=[_property("count"), _property("resolved", role="outcome", availability="after_outcome")],
    )
    invalid = deepcopy(valid)
    invalid["payload"]["entities"][0]["properties"][0][field] = ""
    invalid["payload"]["entities"][0]["meaning"] = "Provider retry marker"
    transport = RecordingTransport([invalid, valid])
    agreement = evidence()
    output = tmp_path / "intake"
    output.mkdir()

    intake = run_intake(
        source_paths={"events": development}, primary_table="events", output_dir=output,
        root=PROMPTS.parent, service_client=transport, offline=True, intake_max_attempts=2,
        agreement={key: agreement[key] for key in ("handoff", "consultation_receipt", "transcript")},
    )

    first, second = [json.loads(context.messages[1][1]) for context in transport.contexts]
    feedback = second.pop("previous_validation_error")
    assert set(feedback) == {"code", "reason", "hint"}
    assert (feedback["code"], feedback["reason"]) == ("LLM_SEMANTIC_INVALID", reason)
    assert feedback["hint"] and "Provider retry marker" not in json.dumps(feedback)
    assert second == first
    attempts = output / "03_ontology" / "service_attempts"
    results = [json.loads(path.read_text(encoding="utf-8")) for path in attempts.glob("*.result.json")]
    assert [result["validation_error"] for result in results if "validation_error" in result] == [feedback]
    assert intake.ontology.entities[0].description == "Queue events by item and date"
