import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from harness.contracts.common import canonical_json
from harness.service_ontology import lifecycle
from harness.service_ontology.catalog import PropertyRef, ServiceOntology
from harness.service_ontology.lifecycle import OntologyRegistry, OntologyVersionRecord, classify_ontology_change


def _table(table_id, columns, hash_marker):
    return {
        "table_id": table_id,
        "source_url": f"https://example.org/{table_id}",
        "asset": f"{table_id}.csv",
        "table": "rows",
        "status": "profiled",
        "grain": "One row per day",
        "rows": 3,
        "sha256": hash_marker * 64,
        "columns": [
            {"name": column, "data_type": "integer", "meaning": column}
            for column in columns
        ],
    }


def _entity(entity_id, table_id, columns):
    return {
        "entity_id": entity_id,
        "description": entity_id,
        "status": "materialized",
        "grain": "One row per day",
        "key": [columns[0]],
        "properties": [
            {
                "name": column,
                "data_type": "integer",
                "meaning": column,
                "availability": "known_in_advance",
                "sources": [{"table_id": table_id, "column": column}],
            }
            for column in columns
        ],
    }


def _reference(reference_id, status="candidate"):
    return {
        "reference_id": reference_id,
        "name": reference_id,
        "url": f"https://example.org/{reference_id}",
        "status": status,
        "rationale": "Check publication coverage.",
        "join_or_blocker": "Match on publication date.",
    }


def _gap(gap_id):
    return {
        "gap_id": gap_id,
        "description": f"Missing {gap_id}",
        "affected_entities": ["series"],
        "resolution": "Acquire source file.",
    }


def _graph():
    columns = ("day", "schedule", "outcome")
    entity = _entity("series", "source", columns)
    entity["properties"][-1]["availability"] = "after_outcome"
    return {
        "service_id": "public-series",
        "service_name": "Public series",
        "scope": "Daily observations",
        "inventory": [_table("source", columns, "a")],
        "entities": [entity],
        "external_references": [_reference("supplier")],
        "gaps": [_gap("coverage")],
        "actions": [{
            "action_id": "review",
            "description": "Review scheduled activity",
            "entity_id": "series",
            "required_properties": ["day", "schedule"],
            "kind": "read_only_review",
            "required_permission": "service_operator",
            "provenance": ["operator-record"],
        }],
    }


def _ontology(graph=None):
    return ServiceOntology.model_validate(_graph() if graph is None else graph)


def _ref(name):
    return PropertyRef(entity_id="series", property=name)


def test_change_kinds_are_derived_without_altering_ledger_payloads(tmp_path):
    registry = OntologyRegistry(tmp_path)
    graph = _graph()
    registry.register(_ontology(graph))
    graph["inventory"][0].update(sha256="c" * 64, rows=4)
    registry.register(_ontology(graph))
    registry.register(_ontology(graph), annotations={"review": "No new observations."})
    # A type edit changes the snapshot but is outside the original diff fields.
    graph["entities"][0]["properties"][0]["data_type"] = "timestamp"
    registry.register(_ontology(graph))
    graph["inventory"][0]["sha256"] = "d" * 64
    graph["gaps"] = []
    registry.register(_ontology(graph), allow_breaking_migration=True, migration_justification="Review approved.")
    # Losing an active action prerequisite is breaking even with an empty structural diff.
    graph["actions"][0]["required_properties"] = ["day"]
    registry.register(_ontology(graph), allow_breaking_migration=True, migration_justification="Review approved.")

    original = registry.ledger_path.read_bytes()
    expected = ["initial", "data_refresh", "data_refresh", "schema_evolution", "schema_evolution", "breaking_migration"]
    assert [record.change_kind() for record in registry.verify()] == expected
    for line, kind in zip(original.splitlines(), expected, strict=True):
        record = OntologyVersionRecord.model_validate_json(line)
        assert classify_ontology_change(record) == record.change_kind() == kind
        payload = json.loads(line)
        assert classify_ontology_change(payload) == kind
        assert "change_kind" not in payload
        assert canonical_json(record.model_dump(mode="json")) == line
    assert registry.ledger_path.read_bytes() == original


def test_three_immutable_versions_chain_and_report_structural_changes(tmp_path):
    registry = OntologyRegistry(tmp_path)
    graph = _graph()
    initial = _ontology(graph)
    v1 = registry.register(initial, predictive_inputs=[_ref("schedule")], expected_parent_version=0)
    prefix_v1 = registry.ledger_path.read_bytes()
    snapshot_v1 = (tmp_path / v1.snapshot).read_bytes()
    assert v1.parent_version is v1.parent_ontology_sha256 is None
    assert v1.diff.added_entities == ["series"]
    assert v1.diff.new_gaps == ["coverage"]

    graph["inventory"][0]["sha256"] = "b" * 64
    graph["inventory"].append(_table("archive", ("date",), "c"))
    graph["entities"].append(_entity("archive", "archive", ("date",)))
    graph["entities"][0]["properties"][0]["availability"] = "static"
    graph["external_references"] = [
        _reference("supplier", status="reference_only"), _reference("future-calendar"),
    ]
    graph["gaps"] = [_gap("publication-time")]
    v2 = registry.register(_ontology(graph), expected_parent_version=1, annotations={"lineage": "Second release"})
    assert registry.ledger_path.read_bytes().startswith(prefix_v1)
    prefix_v2 = registry.ledger_path.read_bytes()
    assert v2.parent_version == 1 and v2.parent_ontology_sha256 == v1.ontology_sha256
    assert v2.predictive_inputs == [_ref("schedule")]
    diff = v2.diff.model_dump(mode="json")
    assert diff["changed_table_hashes"] == [{"table_id": "source", "before": "a" * 64, "after": "b" * 64}]
    assert diff["added_tables"] == diff["added_entities"] == ["archive"]
    assert diff["added_properties"] == [{"entity_id": "archive", "property": "date"}]
    assert diff["availability_changes"] == [
        {"entity_id": "series", "property": "day", "before": "known_in_advance", "after": "static"}
    ]
    assert diff["added_external_references"] == ["future-calendar"]
    assert diff["status_changes_external_references"] == [
        {"reference_id": "supplier", "before": "candidate", "after": "reference_only"}
    ]
    assert diff["resolved_gaps"] == ["coverage"]
    assert diff["new_gaps"] == ["publication-time"]

    graph["inventory"].pop()
    graph["entities"].pop()
    graph["external_references"].pop()
    v3 = registry.register(_ontology(graph), expected_parent_version=2)
    assert v3.parent_version == 2 and v3.parent_ontology_sha256 == v2.ontology_sha256
    assert v3.diff.removed_tables == v3.diff.removed_entities == ["archive"]
    assert v3.diff.removed_properties == [PropertyRef(entity_id="archive", property="date")]
    assert v3.diff.removed_external_references == ["future-calendar"]
    assert registry.verify() == (v1, v2, v3)
    assert registry.load(1) == initial
    assert registry.load() == _ontology(graph)
    assert registry.ledger_path.read_bytes().startswith(prefix_v2)
    assert (tmp_path / v1.snapshot).read_bytes() == snapshot_v1
    for record in registry.records():
        assert registry.load(record.version).digest() == record.ontology_sha256
        assert hashlib.sha256((tmp_path / record.snapshot).read_bytes()).hexdigest() == record.ontology_sha256


@pytest.mark.parametrize("change, reason", [
    ("grain", "grain changed"),
    ("prerequisite", "lost required_properties"),
    ("action", "lost required_properties"),
    ("availability", "regressed to after_outcome"),
])
def test_breaking_guard_requires_an_explicit_human_migration(tmp_path, change, reason):
    registry = OntologyRegistry(tmp_path)
    registry.register(_ontology(), predictive_inputs=[_ref("schedule")])
    prefix = registry.ledger_path.read_bytes()
    graph = _graph()
    if change == "grain":
        graph["entities"][0]["grain"] = "One row per week"
    elif change == "prerequisite":
        graph["actions"][0]["required_properties"] = ["day"]
    elif change == "action":
        graph["actions"] = []
    else:
        graph["entities"][0]["properties"][1]["availability"] = "after_outcome"
    new = _ontology(graph)
    with pytest.raises(ValueError, match=reason):
        registry.register(new)
    with pytest.raises(ValueError, match="human migration_justification"):
        registry.register(new, allow_breaking_migration=True, migration_justification=" ")
    assert registry.ledger_path.read_bytes() == prefix
    assert not (tmp_path / "ontology-v2.json").exists()

    record = registry.register(
        new, allow_breaking_migration=True, migration_justification="Approved in operator change record."
    )
    assert reason in record.breaking_changes[0]
    assert record.migration_justification == "Approved in operator change record."
    assert registry.verify()[-1] == record
    if change == "grain":
        assert record.diff.grain_changes[0].model_dump() == {
            "entity_id": "series", "before": "One row per day", "after": "One row per week",
        }


def test_reclassified_outcome_can_remain_when_retired_as_predictive_input(tmp_path):
    registry = OntologyRegistry(tmp_path)
    graph = _graph()
    registry.register(_ontology(graph), predictive_inputs=[_ref("schedule")])
    graph["entities"][0]["properties"][1]["availability"] = "after_outcome"
    record = registry.register(_ontology(graph), predictive_inputs=[])
    assert record.diff.availability_changes[0].after == "after_outcome"
    assert record.predictive_inputs == record.breaking_changes == []
    with pytest.raises(ValueError, match="New predictive input series.schedule is after_outcome"):
        registry.register(_ontology(graph), predictive_inputs=[_ref("schedule")])


def test_changed_snapshot_and_parent_hash_are_detected(tmp_path):
    registry = OntologyRegistry(tmp_path)
    v1 = registry.register(_ontology())
    v2 = registry.register(_ontology())
    path = tmp_path / v1.snapshot
    contents = path.read_bytes()
    path.write_bytes(contents + b" ")
    with pytest.raises(ValueError, match="snapshot SHA-256 mismatch"):
        registry.load(2)
    path.write_bytes(contents)

    ledger = registry.ledger_path
    old, new = ledger.read_bytes().splitlines()
    changed = json.loads(new)
    changed["parent_ontology_sha256"] = v2.ontology_sha256[::-1]
    ledger.write_bytes(old + b"\n" + canonical_json(changed) + b"\n")
    with pytest.raises(ValueError, match="Invalid ontology chain"):
        registry.verify()


def test_failed_append_can_resume_identical_snapshot(tmp_path, monkeypatch):
    registry = OntologyRegistry(tmp_path)
    original_append = lifecycle.append_jsonl

    def interrupted_append(*args):
        raise OSError("interrupted append")

    monkeypatch.setattr(lifecycle, "append_jsonl", interrupted_append)
    with pytest.raises(OSError, match="interrupted append"):
        registry.register(_ontology())
    with pytest.raises(ValueError, match="Unregistered ontology snapshots"):
        registry.verify()

    monkeypatch.setattr(lifecycle, "append_jsonl", original_append)
    graph = _graph()
    graph["inventory"][0]["sha256"] = "d" * 64
    with pytest.raises(ValueError, match="Unregistered snapshot already exists with different contents"):
        registry.register(_ontology(graph))
    assert registry.register(_ontology()).version == 1
    assert registry.verify()[0].ontology_sha256 == _ontology().digest()


def test_two_writers_cannot_register_against_the_same_parent(tmp_path):
    registry = OntologyRegistry(tmp_path)
    registry.register(_ontology())

    def register():
        try:
            return registry.register(_ontology(), expected_parent_version=1).version
        except ValueError as error:
            assert str(error) == "Expected parent v1, found v2"
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: register(), range(2)))
    assert results.count(2) == results.count(None) == 1
    assert [record.version for record in registry.verify()] == [1, 2]


def test_removing_previously_bound_predictive_input_requires_breaking_migration(tmp_path):
    registry = OntologyRegistry(tmp_path)
    graph = _graph()
    registry.register(_ontology(graph), predictive_inputs=[_ref("schedule")])
    graph["inventory"][0]["columns"] = [col for col in graph["inventory"][0]["columns"] if col["name"] != "schedule"]
    graph["entities"][0]["properties"] = [prop for prop in graph["entities"][0]["properties"] if prop["name"] != "schedule"]
    graph["actions"][0]["required_properties"] = ["day"]
    removed = _ontology(graph)
    with pytest.raises(ValueError, match="Previously bound predictive input series.schedule was removed"):
        registry.register(removed, predictive_inputs=[])
    record = registry.register(
        removed, predictive_inputs=[], allow_breaking_migration=True,
        migration_justification="Deprecated upstream schedule column after retiring incumbent.",
    )
    assert any("Previously bound predictive input series.schedule was removed" in item for item in record.breaking_changes)
    assert registry.verify()[-1] == record
