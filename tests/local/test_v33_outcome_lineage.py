"""A modeling target must come from the exact source accepted in consultation."""

from copy import deepcopy

import pytest

from harness.contracts.common import canonical_sha256
from harness.model_lab.design_package import (
    build_design_package, build_execution_contract, execution_contract_to_referee_recipe,
    load_design_package, save_design_package,
)
from harness.pipeline import run_pipeline
from harness.service_ontology.catalog import ServiceOntology
from test_consultation_design_binding import evidence, package as design_artifacts
from test_design_package import agreement, config, ontology
from test_ontology_harness import _property
from test_ontology_search_eda import RecordingTransport
from test_step5_run_pipeline import _config, _ontology_response, _write_dataset


pytestmark = pytest.mark.local_contract


@pytest.mark.parametrize("approved_table,claimed_table,message", [
    ("audits", None, "exact physical lineage in the primary table"),
    ("events", "audits", "config.target_source differs"),
])
def test_pipeline_rejects_same_named_outcome_from_wrong_table(tmp_path, approved_table, claimed_table, message):
    events, audits = tmp_path / "events.csv", tmp_path / "audits.csv"
    _write_dataset(events, model=False, outcome_delay=2)
    audits.write_text("item,day,known_on,resolved\n001,2025-01-01,2025-01-01,checked\n", encoding="utf-8")
    recorded = evidence()
    agreement = {name: recorded[name] for name in ("handoff", "consultation_receipt", "transcript")}
    approved_ref = {"table_id": approved_table, "column": "resolved"}
    agreement["handoff"]["decision_terms"]["outcome_columns"] = [approved_ref]
    for call in agreement["consultation_receipt"]["calls"]:
        call["envelope"]["payload"]["decision_terms"]["outcome_columns"] = [approved_ref]
        call["envelope_sha256"] = canonical_sha256(call["envelope"])

    proposal = _ontology_response()
    [entity] = proposal["payload"]["entities"]
    audits_entity = deepcopy(entity)
    audits_entity.update(name="audits", properties=[_property(
        "resolved", role="outcome" if approved_table == "audits" else "metadata", availability="after_outcome",
    )])
    audits_entity["properties"][0]["data_type"] = "text"
    if approved_table == "audits":
        entity["properties"].pop()
    proposal["payload"]["entities"].append(audits_entity)
    transport = RecordingTransport([proposal])
    settings = _config(model=False)
    if claimed_table is not None:
        settings["target_source"] = {"table_id": claimed_table, "column": "resolved"}
    output = tmp_path / "run"

    with pytest.raises(ValueError, match=message):
        run_pipeline(sources={"events": events, "audits": audits}, primary_table="events", output_dir=output,
                     agreement=agreement, service_client=transport, config=settings, offline=True)

    package = load_design_package(output / "04_package" / "design_package.json")
    assert package.decision_terms["outcome_columns"] == [approved_ref]
    assert set(package.outcome_bindings["resolved"]) == {(approved_table, "resolved")}
    assert len(transport.contexts) == 1
    assert not (output / "05_splits" / "execution_contract.json").exists()


def test_contract_requires_exact_source_and_uses_its_target_type(tmp_path):
    accepted = evidence()
    ontology = design_artifacts(accepted)["ontology"]
    original_table = ontology["inventory"][0]
    original_property = next(prop for prop in ontology["entities"][0]["properties"] if prop["name"] == "resolved")
    audit_property = dict(original_property, data_type="text", sources=[{"table_id": "audit", "column": "resolved"}])
    audit_column = next(col for col in original_table["columns"] if col["name"] == "resolved")
    ontology["inventory"].append(dict(original_table, table_id="audit", table="audit", source_url="urn:dataset:audit",
                                     columns=[dict(audit_column, data_type="text")]))
    ontology["entities"].append(dict(entity_id="audit", description="Audit results", grain="item and day",
                                     status="materialized", key=["resolved"], properties=[audit_property]))
    package = build_design_package(ontology=ServiceOntology.model_validate(ontology), design_agreement=accepted)
    package = load_design_package(save_design_package(package, tmp_path / "package.json"))
    settings = {**config("binary"), "target_col": "resolved"}
    approved_ref = {"table_id": "events", "column": "resolved"}

    with pytest.raises(ValueError, match="exact physical lineage"):
        build_execution_contract(package, settings)
    with pytest.raises(ValueError, match="agreed physical outcome"):
        build_execution_contract(package, {**settings, "target_source": {**approved_ref, "table_id": "audit"}})

    contract = build_execution_contract(package, {**settings, "target_source": approved_ref})
    assert contract.model_dump(mode="json")["target_source"] == approved_ref
    assert contract.column_types["resolved"] == "number"
    assert build_execution_contract(package, contract.model_dump(mode="json")) == contract
    assert execution_contract_to_referee_recipe(contract)["target_col"] == "resolved"


def test_contract_rejects_an_outcome_with_multiple_physical_sources():
    catalog = ontology().model_dump(mode="json")
    outcome = next(prop for prop in catalog["entities"][0]["properties"] if prop["name"] == "outcome")
    outcome["sources"].append({"table_id": "source", "column": "late"})
    package = build_design_package(ontology=ServiceOntology.model_validate(catalog), design_agreement=agreement())

    with pytest.raises(ValueError, match="one agreed physical outcome source"):
        build_execution_contract(package, config())
