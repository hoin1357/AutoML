"""Real LinkML parsing, incremental tools, aggregate DuckDB probes and CLI contracts."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml
from linkml_runtime.linkml_model import SchemaDefinition
from linkml_runtime.utils.schemaview import SchemaView

from harness.cli import main
from harness.service_ontology.catalog import OntologyObservation, PropertyRef, ServiceOntology, require_model_catalog
from harness.service_ontology.linkml_store import (
    from_linkml_yaml, load_linkml_ontology, save_linkml_ontology,
    service_ontology_to_linkml_dict, to_linkml_yaml, validate_linkml_yaml,
)
from harness.service_ontology.llm_tools import OntologyToolkit
from test_service_ontology_catalog import _graph, _with_public_holidays

pytestmark = pytest.mark.local_contract


def _profile():
    return {"tables": [
        {"table_id": "sales", "rows": 3, "sha256": "a" * 64,
         "columns": [{"name": "day", "data_type": "date", "missing_rate": 0.0},
                     {"name": "quantity", "data_type": "integer", "missing_rate": 0.25}]},
        {"table_id": "calendar", "columns": ["day", "holiday"]},
    ]}


def _toolkit():
    toolkit = OntologyToolkit("test", "검증 서비스", _profile())
    for entity, table, columns in (("sales_entity", "sales", ("day", "quantity")),
                                   ("calendar_entity", "calendar", ("day", "holiday"))):
        toolkit.add_or_update_entity(entity, table, "One row per day", ["day"], table)
        for column in columns:
            toolkit.set_property(entity, column, data_type="date" if column == "day" else "integer",
                                 role="key" if column == "day" else "input",
                                 availability="static", meaning=f"Source {column}")
    return toolkit


def _csv(tmp_path, name, columns, rows):
    path = tmp_path / name
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    return str(path)


def test_legacy_catalog_roundtrip_uses_real_linkml_and_preserves_digest(tmp_path):
    ontology = ServiceOntology.model_validate(_with_public_holidays(_graph()))
    text = to_linkml_yaml(ontology)
    view = SchemaView(text)
    assert isinstance(view.schema, SchemaDefinition)
    assert set(view.all_classes()) == {"sales", "holidays"}
    assert view.induced_slot("prior_quantity", "sales").range == "integer"
    assert view.get_slot("relationship__sales_holiday_calendar").range == "holidays"
    assert "date" in view.all_types()
    restored = from_linkml_yaml(text)
    assert restored == ontology
    assert restored.observations == []
    assert "observations" not in yaml.safe_load(text)["annotations"]
    assert restored.model_dump(mode="json") == ontology.model_dump(mode="json")
    assert restored.digest() == ontology.digest()
    # Digest captured from the unchanged HEAD catalog, before the optional fields.
    assert ontology.digest() == "0cd6956fe2ac64cd22b25d790d840c21d09972c10eb8e9ba0e00ff036897ad15"
    assert "excluded_inputs" not in restored.model_dump()
    assert "role" not in restored.entities[0].properties[0].model_dump()
    assert "name" not in restored.entities[0].model_dump()
    assert "temporal_condition" not in restored.relationships[0].model_dump()
    assert "decision_time" not in restored.actions[0].model_dump()
    report = validate_linkml_yaml(text)
    assert report == {"valid": True, "service_id": "test", "classes": 2, "properties": 5,
                      "relationships": 1, "digest": ontology.digest()}
    path = tmp_path / "nested" / "ontology.yaml"
    assert save_linkml_ontology(ontology, path) == path
    assert load_linkml_ontology(path) == ontology


@pytest.mark.parametrize("topic", ["seasonality", "trend", "끝자리 7인 상품만 화요일에 반품", "tiny edge case: 🐾"])
def test_observation_topics_are_open_ended_and_ids_are_unique(topic):
    observation = OntologyObservation(observation_id="free text ID / 1", topic=topic,
                                      summary="A minor pattern", evidence="Aggregate exploration")
    assert observation.topic == topic
    assert observation.kind == "observed"
    assert observation.related_properties == []
    graph = {**_graph(), "observations": [observation.model_dump()]}
    assert ServiceOntology.model_validate(graph).observations == [observation]
    graph["observations"].append({**observation.model_dump(), "topic": "Another topic"})
    with pytest.raises(ValueError, match="Duplicate ontology identifier"):
        ServiceOntology.model_validate(graph)


def test_observations_roundtrip_losslessly_through_linkml_and_toolkit():
    observations = [OntologyObservation(
        observation_id=f"note {index}", topic=f"작은 발견 {index}: 'odd' / unusual 🐾",
        summary='Quoted "detail"\nSecond line', evidence="Aggregate: 3 of 17; null is literal text",
        kind=kind, related_properties=["sales.quantity", "sales.day"] if index else [],
    ) for index, kind in enumerate(("observed", "hypothesis", "quirk", "caveat"))]
    original = ServiceOntology.model_validate({**_graph(), "observations": observations})
    text = to_linkml_yaml(original)
    view = SchemaView(text)
    assert json.loads(view.schema.annotations["observations"].value) == [o.model_dump() for o in observations]
    assert set(view.all_classes()) == {e.entity_id for e in original.entities}
    assert validate_linkml_yaml(text)["valid"] is True
    restored = from_linkml_yaml(text)
    assert restored == original
    assert restored.digest() == original.digest()
    assert OntologyToolkit(restored).validate_and_build()[0] == original


@pytest.mark.parametrize("existing", [False, True])
def test_call_tool_add_observation_defaults_updates_and_rejections(existing):
    toolkit = OntologyToolkit(ServiceOntology.model_validate(_graph())) if existing else _toolkit()
    args = dict(observation_id="minor", topic="A quirky corner case",
                summary="Repeated values after gaps", evidence="Grouped exploratory counts")
    response = toolkit.call_tool("add_observation", args)
    assert response == {"ok": True, "result": {**args, "kind": "observed", "related_properties": []}}
    response = toolkit.call_tool("add_observation", {**args, "kind": "hypothesis",
                                                     "related_properties": ["sales.quantity"]})
    assert response["ok"] is True
    # Like add_gap/add_action, recording the same ID updates the draft in place.
    built, text = toolkit.validate_and_build()
    assert len(built.observations) == 1
    assert built.observations[0].kind == "hypothesis"
    assert from_linkml_yaml(text) == built
    response["result"]["related_properties"].clear()
    assert toolkit.validate_and_build()[0] == built
    for changes in ({"kind": "invented"}, {"topic": ""}, {"observation_id": ""},
                    {"summary": ""}, {"evidence": ""}, {"related_properties": "sales.quantity"}):
        assert toolkit.call_tool("add_observation", {**args, **changes})["ok"] is False
        assert toolkit.validate_and_build()[0] == built
    assert toolkit.call_tool("_put", {})["ok"] is False


def test_all_tool_operations_and_new_metadata_roundtrip():
    toolkit = _toolkit()
    summary = toolkit.inspect_sources()
    assert summary["tables"][0]["columns"][1]["missing_rate"] == 0.25
    summary["tables"].clear()
    assert len(toolkit.inspect_sources()["tables"]) == 2
    toolkit.add_or_update_entity("sales_entity", "판매", "One row per day", ["day"], description="판매 기록")
    toolkit.set_property("sales_entity", "quantity", data_type="integer", role="outcome",
                         availability="after_outcome", meaning="Recorded sales",
                         availability_basis="Sales close", special_values=["0 = 판매 없음", "-1 = 조정"])
    toolkit.set_property("sales_entity", "prior_quantity", data_type="integer", role="input",
                         availability="after_close", meaning="Previous sales",
                         derived_from=[{"entity_id": "sales_entity", "property": "quantity"}],
                         transformation="lag(quantity, 1)")
    toolkit.exclude_input("calendar.holiday", "Outside agreed scope")
    toolkit.add_relationship("calendar_link", "sales_entity", "calendar_entity",
                             [{"from_property": "day", "to_property": "day"}], "N:1",
                             temporal_condition="published_at <= origin")
    toolkit.attach_external_reference("public_calendar", "public_holidays", "sales_entity", ["day"], ["date"],
                                      parameters={"country": "US"}, published_at_column="published_at")
    toolkit.add_gap("stock", "Missing stock history", ["sales_entity"], "Stock snapshots", blocks_tasks=["forecast"])
    toolkit.add_action("review", "sales_entity", "09:00 daily", "prior_quantity", "Review prior sales")
    ontology, text = toolkit.validate_and_build()
    assert from_linkml_yaml(text).model_dump(mode="json") == ontology.model_dump(mode="json")
    assert ontology.entities[0].name == "판매"
    assert ontology.entities[0].properties[1].special_values == ["0 = 판매 없음", "-1 = 조정"]
    assert ontology.relationships[0].status == "candidate"
    assert ontology.relationships[0].temporal_condition == "published_at <= origin"
    assert ontology.excluded_inputs == ["calendar.holiday"]
    assert ontology.exclusion_reasons == {"calendar.holiday": "Outside agreed scope"}
    assert ontology.actions[0].decision_time == "09:00 daily"
    assert ontology.actions[0].blocked_by_gaps == ["stock"]
    for original in (OntologyToolkit(ontology), OntologyToolkit(ontology=ontology)):
        assert original.validate_and_build()[0].digest() == ontology.digest()
    assert "role" in yaml.safe_load(text)["classes"]["sales_entity"]["attributes"]["quantity"]["annotations"]


@pytest.mark.parametrize("change,match", [
    (lambda d: d["classes"]["sales"]["attributes"]["day"].update(range="missing_type"), "Unknown range"),
    (lambda d: d["classes"]["sales"]["attributes"]["day"].update(range="integer"), "Range conflicts"),
    (lambda d: d["classes"]["sales"].update(slots=["missing_slot"]), "Unknown slot"),
    (lambda d: d["classes"]["sales"].update(is_a="missing_class"), "Unknown class"),
    (lambda d: d["slots"]["relationship__sales_holiday_calendar"].update(range="missing_entity"), "Unknown range"),
    (lambda d: d.update(imports=["https://example.org/untrusted.yaml"]), "bundled"),
    (lambda d: d.update(unknown_field="ignored?"), "Invalid LinkML"),
    (lambda d: d["classes"]["sales"]["attributes"]["quantity"]["annotations"].update(availability='"tomorrow"'), "availability"),
    (lambda d: d["slots"]["relationship__sales_holiday_calendar"]["annotations"].update(keys='[{"from_property":"missing","to_property":"day"}]'), "Unknown key"),
    (lambda d: d["classes"]["sales"]["attributes"].pop("quantity"), "Unknown lineage|Unmapped"),
    (lambda d: d.update(id="https://example.org/conflicting"), "inconsistent"),
])
def test_linkml_rejects_bad_schema_and_catalog_references(change, match):
    data = service_ontology_to_linkml_dict(ServiceOntology.model_validate(_with_public_holidays(_graph())))
    change(data)
    with pytest.raises(ValueError, match=match):
        from_linkml_yaml(yaml.safe_dump(data))


@pytest.mark.parametrize("text", ["[]", "null", "classes: [", "!!python/object/apply:os.system ['echo bad']",
                                 "name: first\nname: second", "root: &root [*root]"])
def test_linkml_rejects_non_schema_yaml(text):
    with pytest.raises(ValueError, match="Invalid LinkML"):
        validate_linkml_yaml(text)


def test_tool_rejections_leave_draft_unchanged():
    toolkit = _toolkit()
    before = toolkit.validate_and_build()[0].digest()
    args = {"data_type": "integer", "role": "input", "availability": "static", "meaning": "Value"}
    with pytest.raises(ValueError, match="physical source"):
        toolkit.set_property("sales_entity", "invented", **args)
    with pytest.raises(ValueError, match="availability"):
        toolkit.set_property("sales_entity", "quantity", **{**args, "availability": "tomorrow"})
    with pytest.raises(ValueError, match="transformation"):
        toolkit.set_property("sales_entity", "invented", **args,
                             derived_from=[{"entity_id": "sales_entity", "property": "quantity"}])
    with pytest.raises(ValueError, match="Unknown property"):
        toolkit.set_property("sales_entity", "invented", **args, transformation="x",
                             derived_from=[{"entity_id": "sales_entity", "property": "missing"}])
    with pytest.raises(ValueError, match="Unknown entity"):
        toolkit.add_relationship("bad", "sales_entity", "missing", [], "1:1")
    with pytest.raises(ValueError, match="Unknown property"):
        toolkit.add_relationship("bad", "sales_entity", "calendar_entity",
                                 [{"from_property": "missing", "to_property": "day"}], "1:1")
    with pytest.raises(ValueError, match="recorded evidence"):
        toolkit.add_relationship("bad", "sales_entity", "calendar_entity", [], "1:1", status="validated")
    with pytest.raises(ValueError, match="rebind"):
        toolkit.add_or_update_entity("sales_entity", "Name", "day", ["day"], "calendar")
    assert toolkit.validate_and_build()[0].digest() == before
    toolkit.exclude_input("sales.quantity")
    with pytest.raises(ValueError, match="Excluded"):
        toolkit.set_property("sales_entity", "quantity", **args)


def test_build_retains_source_coverage_and_detects_lineage_cycle():
    toolkit = OntologyToolkit("test", "Test", _profile())
    toolkit.add_or_update_entity("sales_entity", "Sales", "day", [], "sales")
    with pytest.raises(ValueError, match="Unmapped"):
        toolkit.validate_and_build()
    toolkit = _toolkit()
    args = {"data_type": "integer", "role": "input", "availability": "static", "meaning": "Value"}
    toolkit.set_property("sales_entity", "derived", **args, transformation="lag",
                         derived_from=[{"entity_id": "sales_entity", "property": "quantity"}])
    toolkit.set_property("sales_entity", "quantity", **args, transformation="lag",
                         derived_from=[{"entity_id": "sales_entity", "property": "derived"}])
    with pytest.raises(ValueError, match="Unmapped|Cyclic"):
        toolkit.validate_and_build()


def test_exclusions_block_direct_and_derived_model_inputs_after_roundtrip():
    original = ServiceOntology.model_validate(_graph())
    feature = PropertyRef(entity_id="sales", property="prior_quantity")
    require_model_catalog(original, original.inventory, task_id="forecast", features=[feature], available=["after_close"])
    toolkit = OntologyToolkit(original)
    toolkit.exclude_input("retail.quantity", "Do not use this source")
    ontology = from_linkml_yaml(toolkit.validate_and_build()[1])
    with pytest.raises(ValueError, match="No verified model-time input"):
        require_model_catalog(ontology, ontology.inventory, task_id="forecast", features=[feature], available=["after_close"])
    toolkit.exclude_input("day")
    ontology = toolkit.validate_and_build()[0]
    with pytest.raises(ValueError, match="No verified model-time input"):
        require_model_catalog(ontology, ontology.inventory, task_id="forecast",
                              features=[PropertyRef(entity_id="sales", property="day")])


def test_tool_schemas_dispatch_every_tool_and_reject_private_calls(tmp_path):
    toolkit = OntologyToolkit("test", "Test", {"tables": [{"table_id": "source", "columns": ["id"]}]})
    left = _csv(tmp_path, "left.csv", ["id"], [[1]])
    right = _csv(tmp_path, "right.csv", ["id"], [[1]])
    calls = {
        "inspect_sources": {},
        "add_or_update_entity": {"entity_id": "entry", "name": "Entry", "grain": "row", "primary_key": ["id"], "source_table_id": "source"},
        "set_property": {"entity_id": "entry", "column": "id", "data_type": "integer", "role": "key", "availability": "static", "meaning": "Identifier"},
        "exclude_input": {"column_name": "id", "reason": "Identifier only"},
        "add_relationship": {"relationship_id": "self", "from_entity": "entry", "to_entity": "entry", "join_keys": [{"from_property": "id", "to_property": "id"}], "cardinality": "1:1"},
        "attach_external_reference": {"reference_id": "public", "connector": "public_holidays", "base_entity": "entry", "left_on": ["id"], "right_on": ["date"]},
        "add_gap": {"gap_id": "need", "description": "Need history", "affected_entities": ["entry"], "required_source": "History"},
        "add_action": {"action_id": "review", "entity_id": "entry", "decision_time": "Daily", "target_property": "id", "description": "Review entry"},
        "add_observation": {"observation_id": "quirk", "topic": "Tiny recurring exception", "summary": "Identifier repeats", "evidence": "Grouped counts", "kind": "quirk", "related_properties": ["entry.id"]},
        "test_join_asof": {"left_csv": left, "right_csv": right, "left_on": ["id"], "right_on": ["id"]},
        "validate_and_build": {},
    }
    schemas = toolkit.tool_schemas()
    assert {s["function"]["name"] for s in schemas} == set(calls)
    # jsonschema ships with LinkML runtime; verify declarations and real arguments.
    from jsonschema import Draft202012Validator
    for schema in schemas:
        assert schema["type"] == "function"
        function = schema["function"]
        Draft202012Validator.check_schema(function["parameters"])
        Draft202012Validator(function["parameters"]).validate(calls[function["name"]])
        response = toolkit.dispatch(function["name"], calls[function["name"]])
        assert response["ok"], response
        json.dumps(response, allow_nan=False)
    before = toolkit.validate_and_build()[0].digest()
    for name, args in [("_put", {}), ("__init__", {}), ("dispatch", {}),
                       ("inspect_sources", {"unexpected": True}),
                       ("add_action", {"entity_id": "entry"}),
                       ("set_property", {**calls["set_property"], "availability": "made_up"})]:
        assert toolkit.dispatch(name, args)["ok"] is False
    assert toolkit.validate_and_build()[0].digest() == before
    built = toolkit.dispatch("validate_and_build", {})["result"]
    assert from_linkml_yaml(built["linkml_yaml"]).model_dump(mode="json") == built["ontology"]


def test_duckdb_equality_join_counts_left_rows_and_duplicate_key_groups(tmp_path):
    toolkit = _toolkit()
    left = _csv(tmp_path, "left.csv", ["id", "private"], [[1, "SECRET"], [1, "SECRET"], [2, "SECRET"], [3, "SECRET"]])
    right = _csv(tmp_path, "right.csv", ["key"], [[1], [2]])
    result = toolkit.test_join_asof(left, right, ["id"], ["key"])
    assert result == {"left_rows": 4, "matched_rows": 3, "coverage_ratio": 0.75,
                      "duplicate_right_keys": 0, "future_leakage_rows": 0}
    right = _csv(tmp_path, "duplicates.csv", ["key"], [[1], [1], [1], [2], [2]])
    result = toolkit.test_join_asof(left, right, ["id"], ["key"])
    assert result["matched_rows"] == 3
    assert result["duplicate_right_keys"] == 2
    assert "SECRET" not in json.dumps(result)


def test_duckdb_real_asof_detects_future_candidates_and_uses_safe_versions(tmp_path):
    toolkit = _toolkit()
    left = _csv(tmp_path, "left.csv", ["id", "origin"], [[1, "2025-01-02T09:00:00+09:00"], [2, "2025-01-02T00:00:00Z"], [3, "2025-01-02"]])
    right = _csv(tmp_path, "right.csv", ["key", "published"], [[1, "2025-01-01"], [1, "2025-01-03"], [2, "2025-01-03"], [3, "2025-01-02"]])
    result = toolkit.test_join_asof(left, right, ["id"], ["key"], origin_column="origin", published_at_column="published")
    assert result == {"left_rows": 3, "matched_rows": 2, "coverage_ratio": 2 / 3,
                      "duplicate_right_keys": 1, "future_leakage_rows": 2}
    safe = _csv(tmp_path, "safe.csv", ["published"], [["2025-01-01"]])
    assert toolkit.test_join_asof(left, safe, [], [], origin_column="origin", published_at_column="published")["matched_rows"] == 3


def test_duckdb_composite_quoted_keys_empty_csv_and_bad_timestamps(tmp_path):
    toolkit = _toolkit()
    strange = 'id"; DROP TABLE left_data; --'
    left = _csv(tmp_path, "left's.csv", [strange, "part", "origin"], [[1, "a", "2025-01-02"], [1, "b", "2025-01-02"]])
    right = _csv(tmp_path, "right.csv", ["id", "part", "published"], [[1, "a", "2025-01-01"]])
    assert toolkit.test_join_asof(left, right, [strange, "part"], ["id", "part"])["matched_rows"] == 1
    empty = _csv(tmp_path, "empty.csv", [strange], [])
    assert toolkit.test_join_asof(empty, right, [strange], ["id"])["coverage_ratio"] == 0.0
    assert toolkit.test_join_asof(left, _csv(tmp_path, "empty_right.csv", ["id"], []), [strange], ["id"])["matched_rows"] == 0
    for timestamp in ("", "SECRET_INVALID_TIMESTAMP", "infinity", "-infinity"):
        bad = _csv(tmp_path, "bad.csv", ["id", "published"], [[1, timestamp]])
        result = toolkit.dispatch("test_join_asof", {"left_csv": left, "right_csv": bad, "left_on": [strange],
                                                    "right_on": ["id"], "origin_column": "origin", "published_at_column": "published"})
        assert result["ok"] is False
        assert "SECRET" not in json.dumps(result)
    with pytest.raises(ValueError, match="together"):
        toolkit.test_join_asof(left, right, [strange], ["id"], origin_column="origin")
    with pytest.raises(ValueError, match="equal lengths"):
        toolkit.test_join_asof(left, right, [strange], [])
    with pytest.raises(ValueError, match="missing"):
        toolkit.test_join_asof(left, right, ["missing"], ["id"])
    with pytest.raises(ValueError, match="local"):
        toolkit.test_join_asof("https://example.org/a.csv", right, ["id"], ["id"])


def test_cli_export_validate_and_invalid_schema(tmp_path, capsys):
    ontology = ServiceOntology.model_validate(_graph())
    source, output = tmp_path / "ontology.json", tmp_path / "ontology.yaml"
    source.write_text(ontology.model_dump_json(), encoding="utf-8")
    assert main(["ontology", "export-linkml", "--ontology", str(source), "--output", str(output)]) == 0
    exported = json.loads(capsys.readouterr().out)
    assert exported["digest"] == ontology.digest()
    assert load_linkml_ontology(output) == ontology
    assert main(["ontology", "validate-linkml", "--input", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
    output.write_text("not a schema", encoding="utf-8")
    assert main(["ontology", "validate-linkml", "--input", str(output)]) == 2
    assert "Invalid LinkML" in capsys.readouterr().err


def test_module_cli_help_lists_new_commands():
    result = subprocess.run([sys.executable, "-m", "harness", "ontology", "--help"],
                            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
    assert result.returncode == 0
    assert "export-linkml" in result.stdout and "validate-linkml" in result.stdout
