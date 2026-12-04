from copy import deepcopy
from datetime import date

import pytest
from pydantic import ValidationError

from harness.model_lab import contract, rows


def spec_data(task="regression"):
    return {
        "service_id": "shops",
        "task_id": "forecast",
        "task": task,
        "target": {"entity_id": "week", "property": "future_volume"},
        "features": [{"column": "recent_volume", "entity_id": "week", "property": "recent_volume"}],
        "folds": [
            {"fold_id": "first", "train_end": "2025-01-10", "validation_start": "2025-01-11", "validation_end": "2025-01-20"},
            {"fold_id": "second", "train_end": "2025-01-20", "validation_start": "2025-01-21", "validation_end": "2025-01-30"},
        ],
        "holdout_start": "2025-02-01",
        "baseline_feature": "recent_volume" if task == "ranking" else None,
        "gate": (
            {"mean": .6, "worst": .5, "min_gain": .01, "unit_capture": .8, "worst_unit_capture": .6}
            if task == "ranking" else {"mean": .1, "worst": .2, "min_gain": 0}
        ),
        "families": ["logistic" if task == "binary" else "ridge", "lightgbm"],
        "trials": 4,
    }


def ontology_data():
    columns = [
        {"name": "date", "meaning": "Order date", "data_type": "date"},
        {"name": "unit", "meaning": "Units observed", "data_type": "integer"},
    ]
    return {
        "service_id": "shops", "service_name": "Shops", "scope": "Synthetic contract fixture",
        "inventory": [{
            "table_id": "orders", "source_url": "https://example.org/orders", "asset": "orders.csv",
            "table": "orders", "status": "profiled", "grain": "One daily row", "columns": columns,
            "rows": 3, "sha256": "a" * 64,
        }],
        "entities": [{
            "entity_id": "week", "description": "Demand measure", "grain": "Day", "status": "materialized",
            "key": ["date"], "properties": [
                {"name": "date", "meaning": "Event date", "data_type": "date", "availability": "static",
                 "sources": [{"table_id": "orders", "column": "date"}]},
                {"name": "observed_units", "meaning": "Observed demand", "data_type": "integer", "availability": "at_event",
                 "sources": [{"table_id": "orders", "column": "unit"}]},
                {"name": "future_volume", "meaning": "Next period units", "data_type": "integer", "availability": "after_outcome",
                 "derived_from": [{"entity_id": "week", "property": "observed_units"}], "transformation": "Next period sum"},
                {"name": "recent_volume", "meaning": "Previous period units", "data_type": "integer", "availability": "after_close",
                 "availability_basis": "Read from earlier closed periods only",
                 "derived_from": [{"entity_id": "week", "property": "observed_units"}], "transformation": "Previous period sum"},
            ],
        }],
    }


_HEADER = "row_id,origin,available_on,target_on,target,recent_volume\n"


def test_spec_normalizes_and_checks_candidate_windows_and_gate():
    assert contract.LabSpec.model_validate(spec_data()).model_dump(mode="json")["capacity"] == 20
    wrong_window = spec_data()
    wrong_window["folds"][1]["validation_start"] = "2025-01-19"
    with pytest.raises(ValidationError, match="chronological order"):
        contract.LabSpec.model_validate(wrong_window)
    wrong_window["folds"][1]["train_end"] = "2025-01-18"
    with pytest.raises(ValidationError, match="chronological order"):
        contract.LabSpec.model_validate(wrong_window)
    wrong_family = spec_data("binary")
    wrong_family["families"][0] = "ridge"
    with pytest.raises(ValidationError, match="Candidate families"):
        contract.LabSpec.model_validate(wrong_family)
    unfunded = spec_data()
    unfunded["families"].append("random_forest")
    unfunded["trials"] = 2
    with pytest.raises(ValidationError, match="funded"):
        contract.LabSpec.model_validate(unfunded)
    no_baseline = spec_data("ranking")
    no_baseline["baseline_feature"] = None
    with pytest.raises(ValidationError, match="baseline feature"):
        contract.LabSpec.model_validate(no_baseline)
    no_capture = spec_data("ranking")
    no_capture["gate"].pop("unit_capture")
    with pytest.raises(ValidationError, match="capture thresholds"):
        contract.LabSpec.model_validate(no_capture)
    duplicated = spec_data()
    duplicated["features"].append({**duplicated["features"][0], "column": "alias"})
    with pytest.raises(ValidationError, match="distinct ontology properties"):
        contract.LabSpec.model_validate(duplicated)


def test_ontology_allows_observed_history_and_rejects_future_target_lineage():
    ontology = ontology_data()
    spec = spec_data()
    assert contract.validate_ontology(spec, ontology, ontology["inventory"]) == contract.ServiceOntology.model_validate(ontology).digest()
    altered_inventory = deepcopy(ontology["inventory"])
    altered_inventory[0]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="physical evidence"):
        contract.validate_ontology(spec, ontology, altered_inventory)

    properties = ontology["entities"][0]["properties"]
    properties.append({
        "name": "proxy", "meaning": "Future-derived proxy mislabeled as known", "data_type": "integer",
        "availability": "static", "derived_from": [{"entity_id": "week", "property": "future_volume"}],
        "transformation": "Encoded outcome",
    })
    properties[3]["derived_from"] = [{"entity_id": "week", "property": "proxy"}]
    with pytest.raises(ValueError, match="Future target lineage"):
        contract.validate_ontology(spec, ontology)


def test_ontology_rejects_unproven_closed_history_and_target_without_physical_lineage():
    ontology = ontology_data()
    properties = ontology["entities"][0]["properties"]
    properties[3].pop("availability_basis")
    with pytest.raises(ValueError, match="documented availability"):
        contract.validate_ontology(spec_data(), ontology)
    properties[3]["availability_basis"] = "Available after previously closed period"
    properties[2].pop("derived_from")
    with pytest.raises(ValueError, match="observed source lineage"):
        contract.validate_ontology(spec_data(), ontology)


def test_ontology_rejects_unknown_time_upstream_of_an_input():
    ontology = ontology_data()
    ontology["entities"][0]["properties"][1]["availability"] = "unknown"
    with pytest.raises(ValueError, match="Unknown availability in upstream lineage"):
        contract.validate_ontology(spec_data(), ontology)


def test_outcome_candidates_exclude_numeric_reference_only_data():
    graph = ontology_data()
    reference_table = deepcopy(graph["inventory"][0])
    reference_table.update(table_id="external", external_reference_id="external")
    graph["inventory"].append(reference_table)
    graph["external_references"] = [{
        "reference_id": "external", "name": "External metric", "url": "https://example.org/external",
        "status": "reference_only", "rationale": "Discovery context", "join_or_blocker": "No verified join",
    }]
    reference = deepcopy(graph["entities"][0])
    reference["entity_id"] = "external"
    reference["properties"] = [prop for prop in reference["properties"] if prop.get("sources")]
    for prop in reference["properties"]:
        prop["sources"][0]["table_id"] = "external"
    reference["properties"][1]["availability"] = "after_outcome"
    graph["entities"].append(reference)
    approved = contract.verified_outcome_refs(contract.ServiceOntology.model_validate(graph))
    assert [(item.entity_id, item.property) for item in approved] == [("week", "future_volume")]


def test_portable_reader_preserves_dates_and_raw_numeric_scope():
    spec = spec_data()
    source = (_HEADER + "a,2025-01-13,2025-01-12,2025-01-20,-2,4.5\n").encode()
    assert rows.read_rows(source, spec) == [{
        "row_id": "a", "origin": date(2025, 1, 13), "available_on": date(2025, 1, 12),
        "target_on": date(2025, 1, 20), "target": -2.0, "recent_volume": 4.5,
    }]
    prediction = (_HEADER.replace("target,", "") + "a,2025-02-03,2025-02-02,2025-02-10,4.5\n").encode()
    assert "target" not in rows.read_rows(prediction, spec, scope="prediction")[0]
    labeled_final = (_HEADER + "a,2025-02-03,2025-02-02,2025-02-10,6,4.5\n").encode()
    assert rows.read_rows(labeled_final, spec, scope="final")[0]["target"] == 6
    with pytest.raises(ValueError, match="resolve before"):
        rows.read_rows(labeled_final, spec)
    with pytest.raises(ValueError, match="locked final period"):
        rows.read_rows(source, spec, scope="final")


@pytest.mark.parametrize(("line", "match"), [
    ("a,2025-01-13,2025-01-14,2025-01-20,4,5\n", "available by origin"),
    ("a,2025-01-13,2025-01-12,2025-01-13,4,5\n", "dated after origin"),
    ("a,20250113,2025-01-12,2025-01-20,4,5\n", "YYYY-MM-DD"),
    ("a,2025-01-13,2025-01-12,2025-01-20,4,nan\n", "finite bounded numbers"),
    ("a,2025-01-13,2025-01-12,2025-01-20,4,5\na,2025-01-13,2025-01-12,2025-01-20,4,5\n", "duplicated"),
])
def test_portable_reader_rejects_bad_dates_values_and_ids(line, match):
    with pytest.raises(ValueError, match=match):
        rows.read_rows((_HEADER + line).encode(), spec_data())


def test_portable_reader_rejects_label_aliases_and_split_ranking_groups():
    leaked = _HEADER.rstrip() + ",bulk_units\na,2025-01-13,2025-01-12,2025-01-20,4,5,2\n"
    with pytest.raises(ValueError, match="exactly the registered columns"):
        rows.read_rows(leaked.encode(), spec_data())
    same_origin = _HEADER + "a,2025-01-13,2025-01-12,2025-01-20,4,5\nb,2025-01-13,2025-01-12,2025-01-21,3,5\n"
    with pytest.raises(ValueError, match="same ranking outcome date"):
        rows.read_rows(same_origin.encode(), spec_data("ranking"))
    with pytest.raises(ValueError, match="0 or 1"):
        rows.read_rows(same_origin.encode(), spec_data("binary"))
    baseline = spec_data("binary") | {"baseline_feature": "recent_volume"}
    labeled = (_HEADER + "a,2025-01-13,2025-01-12,2025-01-20,1,5\n").encode()
    with pytest.raises(ValueError, match="must be probabilities"):
        rows.read_rows(labeled, baseline)


def test_host_runs_original_pandera_validator(monkeypatch):
    pa = pytest.importorskip("pandera.pandas")
    validated = []
    original = pa.DataFrameSchema.validate

    def validate(self, frame, *args, **kwargs):
        validated.append(tuple(frame.columns))
        return original(self, frame, *args, **kwargs)

    monkeypatch.setattr(pa.DataFrameSchema, "validate", validate)
    src = (_HEADER + "a,2025-01-13,2025-01-12,2025-01-20,4,5\n").encode()
    assert contract.read_rows(src, spec_data())[0]["recent_volume"] == 5
    assert validated == [rows.columns_for(spec_data(), "development")]
