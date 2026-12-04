import pytest
from pydantic import ValidationError

from harness.service_ontology.catalog import (
    PropertyRef, ServiceOntology, SourceTable, require_model_catalog,
)


def _table(table_id, columns):
    return {
        "table_id": table_id,
        "source_url": f"https://example.org/{table_id}",
        "asset": f"{table_id}.csv",
        "table": "rows",
        "status": "profiled",
        "grain": "One row per date",
        "columns": [
            {"name": name, "data_type": "code", "meaning": f"Source {name}"}
            for name in columns
        ],
        "rows": 3,
        "sha256": "a" * 64,
    }


def _property(name, table_id, availability="static"):
    return {
        "name": name,
        "data_type": "code",
        "meaning": f"Normalized {name}",
        "availability": availability,
        "sources": [{"table_id": table_id, "column": name}],
    }


def _graph():
    return {
        "service_id": "test",
        "service_name": "Example",
        "scope": "Complete public release",
        "inventory": [_table("retail", ("day", "quantity"))],
        "entities": [
            {
                "entity_id": "sales",
                "description": "Historical sales",
                "grain": "One row per date",
                "status": "materialized",
                "key": ["day"],
                "properties": [
                    _property("day", "retail"),
                    _property("quantity", "retail", "after_outcome"),
                    {
                        "name": "prior_quantity",
                        "data_type": "integer",
                        "meaning": "Previous observed quantity",
                        "availability": "after_close",
                        "derived_from": [{"entity_id": "sales", "property": "quantity"}],
                        "transformation": "Shift to the preceding closed day by calendar date.",
                    },
                ],
            }
        ],
        "actions": [
            {
                "action_id": "review_latest",
                "description": "Review recorded sales",
                "entity_id": "sales",
                "required_properties": ["day", "quantity"],
                "kind": "read_only_review",
                "required_permission": "service_operator",
                "provenance": ["release.manifest"],
            }
        ],
    }


def _with_public_holidays(graph):
    external = _table("public_holidays", ("day", "public_holiday"))
    external["external_reference_id"] = "holidays"
    graph["inventory"].append(external)
    graph["entities"].append({
        "entity_id": "holidays",
        "description": "Official calendar",
        "grain": "One row per date",
        "status": "materialized",
        "key": ["day"],
        "properties": [
            _property("day", "public_holidays"),
            _property("public_holiday", "public_holidays", "known_in_advance"),
        ],
    })
    graph["external_references"] = [{
        "reference_id": "holidays",
        "name": "Official calendar",
        "url": "https://example.org/public_holidays",
        "status": "joined",
        "rationale": "Known-in-advance calendar",
        "join_or_blocker": "Join only by same calendar date",
        "license": "CC BY 4.0",
        "evidence": "The publisher archives each release and its publication date.",
        "relationship_ids": ["sales_holiday_calendar"],
    }]
    graph["relationships"] = [{
        "relationship_id": "sales_holiday_calendar",
        "from_entity": "sales",
        "to_entity": "holidays",
        "meaning": "Sales date to official holiday calendar",
        "cardinality": "1:1",
        "status": "validated",
        "keys": [{"from_property": "day", "to_property": "day"}],
        "evidence": "Three distinct keys on both sides, three matches, no row expansion.",
    }]
    return graph


def test_service_catalog_binds_all_columns_and_only_model_time_properties():
    graph = _graph()
    ontology = ServiceOntology.model_validate(graph)
    physical = [SourceTable.model_validate(item) for item in graph["inventory"]]
    assert ontology.coverage()["columns"] == ontology.coverage()["mapped_columns"] == 2
    assert ontology.coverage()["actions"] == 1
    assert ontology.digest() == ServiceOntology.model_validate_json(ontology.model_dump_json()).digest()
    prior_quantity = PropertyRef(entity_id="sales", property="prior_quantity")
    assert require_model_catalog(
        ontology, physical, task_id="forecast", features=[prior_quantity], available=("after_close",)
    ) == ontology.digest()
    for field in ("quantity", "prior_quantity", "missing"):
        with pytest.raises(ValueError, match="No verified model-time input"):
            require_model_catalog(
                ontology, physical, task_id="forecast", features=[PropertyRef(entity_id="sales", property=field)]
            )
    with pytest.raises(ValueError, match="No verified model-time input"):
        require_model_catalog(
            ontology, physical, task_id="forecast", available=("after_outcome",),
            features=[PropertyRef(entity_id="sales", property="quantity")],
        )


def test_service_catalog_fails_closed_for_incomplete_inventory_or_blocking_gap():
    graph = _graph()
    graph["inventory"][0]["columns"].append({"name": "undocumented", "data_type": "text", "meaning": "Flags"})
    with pytest.raises(ValidationError, match=r"Unmapped source columns: retail.undocumented"):
        ServiceOntology.model_validate(graph)

    graph = _graph()
    ontology = ServiceOntology.model_validate(graph)
    physical = [
        SourceTable.model_validate(graph["inventory"][0]),
        SourceTable.model_validate(_table("packaging", ("day",))),
    ]
    with pytest.raises(ValueError, match="differ from the captured source inventory"):
        require_model_catalog(ontology, physical, task_id="forecast")
    graph["gaps"] = [{
        "gap_id": "closing_time_unknown",
        "description": "Closing time is unknown",
        "affected_entities": ["sales"],
        "blocks_tasks": ["forecast"],
        "resolution": "Acquire a closure event log",
    }]
    ontology = ServiceOntology.model_validate(graph)
    with pytest.raises(ValueError, match="closing_time_unknown"):
        require_model_catalog(ontology, physical[:1], task_id="forecast")


def test_service_catalog_prevents_cycles_and_unsupported_action():
    graph = _graph()
    graph["entities"][0]["properties"][1].update(
        derived_from=[{"entity_id": "sales", "property": "prior_quantity"}], transformation="Broken"
    )
    with pytest.raises(ValidationError, match="Cyclic property lineage"):
        ServiceOntology.model_validate(graph)
    graph = _graph()
    graph["actions"][0]["blocked_by_gaps"] = ["need_stock"]
    with pytest.raises(ValidationError, match="Unknown prerequisite"):
        ServiceOntology.model_validate(graph)
    graph = _graph()
    graph["actions"][0]["requires_human_approval"] = False
    with pytest.raises(ValidationError, match="requires_human_approval"):
        ServiceOntology.model_validate(graph)


def test_service_catalog_requires_observed_and_licensed_external_key_linkage():
    graph = _with_public_holidays(_graph())
    ontology = ServiceOntology.model_validate(graph)
    physical = [SourceTable.model_validate(item) for item in graph["inventory"]]
    feature = PropertyRef(entity_id="holidays", property="public_holiday")
    assert require_model_catalog(ontology, physical, task_id="forecast", features=[feature]) == ontology.digest()

    graph["external_references"][0]["status"] = "reference_only"
    reference_only = ServiceOntology.model_validate(graph)
    with pytest.raises(ValueError, match="No verified model-time input"):
        require_model_catalog(reference_only, physical, task_id="forecast", features=[feature])

    graph["external_references"][0]["status"] = "joined"
    graph["relationships"][0]["to_entity"] = "sales"
    with pytest.raises(ValidationError, match="must connect first-party and external key lineage"):
        ServiceOntology.model_validate(graph)
    graph["relationships"][0]["to_entity"] = "holidays"
    graph["relationships"][0]["evidence"] = None
    with pytest.raises(ValidationError, match="needs resolvable endpoints, keys and evidence"):
        ServiceOntology.model_validate(graph)
