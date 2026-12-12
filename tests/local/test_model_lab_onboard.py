import csv
from datetime import date, timedelta
from hashlib import sha256
import json

import pytest

from harness.model_lab import contract, onboard


def _write_csv(path, columns, records):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(records)


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        return next(reader), list(reader)


def _source_hashes(sources):
    return {table["table_id"]: table["sha256"] for table in onboard.inspect_sources(sources)["tables"]}


@pytest.fixture
def onboarding_case(tmp_path):
    orders = tmp_path / "orders.csv"
    catalog = tmp_path / "catalog.csv"
    observations = []
    for day in range(1, 13):
        origin = date(2025, 1, day)
        for sku, multiplier in (("PRIVATE-SKU-1", 1), ("PRIVATE-SKU-2", 2)):
            observations.append((
                sku, origin, origin - timedelta(days=1), origin + timedelta(days=1),
                day * multiplier, 100 + day * multiplier, "PRIVATE NOTE",
            ))
    _write_csv(
        orders,
        ("sku", "order_date", "data_date", "label_date", "visits", "sales", "notes"),
        observations,
    )
    _write_csv(catalog, ("sku", "unit_price"), (("PRIVATE-SKU-1", 2), ("PRIVATE-SKU-2", 5)))
    return {"orders": orders, "catalog": catalog}, {
        "service_id": "shops",
        "service_name": "Shops",
        "scope": "Synthetic daily retail observations",
        "task_id": "forecast",
        "task": "regression",
        "observation_table": "orders",
        "identity": ["sku", "order_date"],
        "origin": "order_date",
        "available_on": "data_date",
        "target_on": "label_date",
        "target": "sales",
        "sources": {
            "orders": {
                "grain": "One row per product per day",
                "source_url": "https://example.org/orders",
                "license": "CC0-1.0",
                "columns": {
                    "sku": {"meaning": "Product key", "availability": "static"},
                    "order_date": {"meaning": "Decision date", "availability": "known_in_advance"},
                    "data_date": {"meaning": "Latest input date", "availability": "known_in_advance"},
                    "label_date": {"meaning": "Outcome date", "availability": "known_in_advance"},
                    "visits": {"meaning": "Earlier recorded visits", "availability": "known_in_advance"},
                    "sales": {"meaning": "Next-day sales", "availability": "after_outcome"},
                    "notes": {"meaning": "Private notes", "availability": "unknown"},
                },
            },
            "catalog": {
                "grain": "One row per product",
                "source_url": "https://example.org/catalog",
                "license": "CC0-1.0",
                "columns": {
                    "sku": {"meaning": "Product key", "availability": "static"},
                    "unit_price": {
                        "meaning": "Fixed test product price",
                        "availability": "static",
                        "availability_basis": "Fixed before the first order observation and unchanged throughout.",
                    },
                },
            },
        },
        "joins": [{"table_id": "catalog", "left_on": ["sku"], "right_on": ["sku"]}],
        "features": [
            {
                "column": "visits",
                "meaning": "Earlier recorded visits",
                "operation": "value",
                "inputs": [{"table_id": "orders", "column": "visits"}],
            },
            {
                "column": "visit_value",
                "meaning": "Visits times the static price",
                "operation": "product",
                "inputs": [
                    {"table_id": "orders", "column": "visits"},
                    {"table_id": "catalog", "column": "unit_price"},
                ],
            },
        ],
        "folds": [
            {
                "fold_id": "first", "train_end": "2025-01-03",
                "validation_start": "2025-01-04", "validation_end": "2025-01-05",
            },
            {
                "fold_id": "second", "train_end": "2025-01-05",
                "validation_start": "2025-01-06", "validation_end": "2025-01-08",
            },
        ],
        "holdout_start": "2025-01-10",
        "capacity": 5,
        "baseline_feature": "visits",
        "gate": {"mean": 5.0, "worst": 10.0, "min_gain": 1.0},
        "families": ["ridge", "random_forest"],
        "trials": 4,
    }


def test_target_date_boundary_replays_same_development_and_uses_only_prior_final_outcomes(onboarding_case):
    sources, config = onboarding_case
    config["holdout_boundary"] = "target_on"
    config["outcome_history"] = {
        "origin_close_basis": "The issue happens after the last daily release.",
        "final_mode": "rolling",
    }
    config["temporal_features"] = [{
        "column": "prior_date_sales",
        "operation": "date_lag",
        "source": "sales",
        "lag": 1,
        "calendar_from": "target_on",
        "fill_value": 0.0,
    }]
    columns = config["sources"]["orders"]["columns"]
    columns["label_date"]["availability_basis"] = "The scheduled forecast dates are set in advance."
    recipe = onboard.OnboardRecipe.model_validate(config)
    tables = onboard._load_sources(sources)
    with pytest.raises(ValueError, match="source's outcome release timing"):
        onboard._prepare_rows(recipe, tables)

    columns["sales"]["availability_basis"] = "Daily sales close before the nightly issue."
    recipe = onboard.OnboardRecipe.model_validate(config)
    development, frozen, _, excluded, _ = onboard._prepare_rows(recipe, tables)
    captured = {key: path.read_bytes() for key, path in sources.items()}
    snapshots = onboard._load_sources(sources, data_by_table=captured)
    replayed, final, _, _, _ = onboard._prepare_rows(recipe, snapshots, include_final_history=True)
    assert excluded == 0
    assert development == replayed
    assert {row[3] for row in development} == {f"2025-01-{day:02}" for day in range(2, 10)}
    assert {row[1] for row in final if row[3] == "2025-01-10"} == {"2025-01-09"}
    assert all(row[-1] == 0 for row in frozen if row[3] == "2025-01-11")
    assert {row[-1] for row in final if row[3] == "2025-01-11"} == {109, 118}
    lab_spec = onboard._lab_spec(recipe)
    assert lab_spec.holdout_boundary == "target_on"
    assert onboard._csv(lab_spec, "final", final)


def test_inspect_sources_reports_hashes_shape_and_column_names_without_values(onboarding_case):
    sources, _ = onboarding_case
    profile = onboard.inspect_sources(sources)
    assert profile["schema_version"] == "model-lab-source-profile.v1"
    by_id = {table["table_id"]: table for table in profile["tables"]}
    assert by_id["orders"]["rows"] == 24
    assert by_id["catalog"]["rows"] == 2
    assert by_id["orders"]["sha256"] == sha256(sources["orders"].read_bytes()).hexdigest()
    assert {column["name"] for column in by_id["orders"]["columns"]} == {
        "sku", "order_date", "data_date", "label_date", "visits", "sales", "notes",
    }
    assert "PRIVATE" not in json.dumps(profile)


def test_v3_preparation_preserves_code_identity_classes_and_release_vintages(tmp_path, onboarding_case, capsys):
    from harness.cli import main
    from harness.model_lab._referee_data import _read_frame, parse_recipe
    from harness.model_lab.design_package import (
        build_design_package, build_execution_contract, execution_contract_to_referee_recipe,
    )

    sources, legacy = onboarding_case
    recipe = {key: value for key, value in legacy.items() if key in onboard.PreparationRecipe.model_fields}
    recipe["task"] = "multiclass"
    recipe["holdout_boundary"] = "target_on"
    recipe["cohort_max_lead_days"] = 1
    recipe["joins"] = []
    recipe["asof_joins"] = [{
        "table_id": "catalog", "left_on": ["sku"], "right_on": ["sku"], "availability_column": "published",
    }]
    recipe["sources"]["catalog"]["columns"] = {
        "sku": {"meaning": "Product key", "availability": "static"},
        "band": {"meaning": "Published service band", "availability": "at_event", "data_type": "categorical"},
    }
    recipe["features"] = [{
        "column": "published_band", "meaning": "Band published by the decision date",
        "inputs": [{"table_id": "catalog", "column": "band"}],
    }]
    headings, records = _read_csv(sources["orders"])
    _write_csv(sources["orders"], headings, (
        ("001" if row[0].endswith("1") else "01", *row[1:5], ("001", "01", "1")[i % 3], row[6])
        for i, row in enumerate(records)
    ))
    _write_csv(sources["catalog"], ("sku", "published", "band"), [
        ("001", "2024-12-30", "005"), ("01", "2024-12-30", "002"),
        ("001", "2025-01-06", "009"),
    ])

    profile = onboard.inspect_sources(sources, include_missing_rates=True)
    columns = {item["name"]: item for item in profile["tables"][0]["columns"]}
    assert columns["sku"]["data_type"] == columns["sales"]["data_type"] == "text"
    assert columns["sku"]["column_profile"]["distinct_count"] == 2
    assert "005" not in json.dumps(profile)

    output = tmp_path / "v3-prepared"
    sources_path, recipe_path = tmp_path / "sources.json", tmp_path / "recipe.json"
    sources_path.write_text(json.dumps({key: path.name for key, path in sources.items()}), encoding="utf-8")
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    assert main(["model-lab", "prepare-data", "--sources", str(sources_path), "--recipe", str(recipe_path),
                 "--output", str(output)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["target_col"] == "sales"
    assert receipt["column_types"] == {"sales": "string", "published_band": "categorical"}
    assert (receipt["cohort_on_col"], receipt["cohort_max_lead_days"]) == ("cohort_on", 1)
    assert receipt["holdout_sha256"] and not (output / "spec.json").exists()
    header, development = _read_csv(output / "development.csv")
    assert header == ["row_id", "origin", "available_on", "target_on", "sales", "published_band", "cohort_on"]
    assert all(row[3] == row[-1] for row in development)
    _, final = _read_csv(output / "private" / "holdout.csv")
    assert min(row[1] for row in final) == "2025-01-09"
    assert min(row[-1] for row in final) == "2025-01-10"
    assert {row[4] for row in development} == {"001", "01", "1"}
    assert {row[5] for row in development if row[1] < "2025-01-06"} == {"005", "002"}
    assert {row[5] for row in development if row[1] >= "2025-01-06"} == {"009", "002"}

    package = build_design_package(ontology=output / "ontology.json", design_agreement={
        "recommended_track": "predictive_modeling", "decision_grain": "SKU × business date",
        "decision_time": "Daily before issue", "outcome_columns": ["sales"],
        "approved_inputs": ["model_input.published_band"], "accepted_external_tables": ["catalog"],
    })
    assert "published_band" in package.approved_inputs
    assert package.outcome_columns == ["sales"]
    config = {name: receipt[name] for name in (
        "task", "target_col", "feature_cols", "row_id_col", "origin_col", "available_on_col", "target_on_col",
        "holdout_start", "holdout_sha256", "cohort_on_col", "cohort_max_lead_days",
    )}
    execution = build_execution_contract(package, {
        **config, "split_mode": "chronological", "classes": ["001", "01", "1"],
        "folds": [{"fold_id": "search", "train_end": "2025-01-03", "validation_start": "2025-01-06",
                   "validation_end": "2025-01-07"}],
        "gate": {"mean_max": 1.0, "worst_max": 2.0, "min_gain": 0.0},
    })
    registered = parse_recipe(execution_contract_to_referee_recipe(execution))
    assert registered.cohort_on_col == "cohort_on"
    evaluated = _read_frame(output / "development.csv", registered)
    assert set(evaluated["sales"]) == {"001", "01", "1"}
    assert set(evaluated["published_band"]) == {"005", "002", "009"}


def test_onboard_materializes_join_lineage_and_label_separated_csvs(tmp_path, onboarding_case):
    pytest.importorskip("duckdb")
    sources, raw_recipe = onboarding_case
    recipe = onboard.OnboardRecipe.model_validate(raw_recipe)
    output = tmp_path / "prepared"
    onboard.onboard(sources, recipe, output, expected_source_hashes=_source_hashes(sources))

    def read_json(name):
        return json.loads((output / name).read_text(encoding="utf-8"))

    spec = read_json("spec.json")
    ontology = read_json("ontology.json")
    inventory = read_json("inventory.json")
    physical = [contract.SourceTable.model_validate(entry) for entry in inventory]
    assert contract.validate_ontology(spec, ontology, physical)
    assert {item["table_id"] for item in ontology["inventory"]} == {"orders", "catalog"}
    original_columns = {column.name for table in physical if table.table_id == "orders" for column in table.columns}
    assert original_columns == {"sku", "order_date", "data_date", "label_date", "visits", "sales", "notes"}
    assert any(link["cardinality"] == "N:1" and link["status"] == "validated" for link in ontology["relationships"])

    development_csv = (output / "development.csv").read_bytes()
    prediction_csv = (output / "prediction.csv").read_bytes()
    holdout_csv = (output / "private" / "holdout.csv").read_bytes()
    development = contract.read_rows(development_csv, spec)
    holdout = contract.read_rows(holdout_csv, spec, scope="final")
    prediction = contract.read_rows(prediction_csv, spec, scope="prediction")
    assert len(development) == 16
    assert len(holdout) == 6
    assert max(row["origin"] for row in development) == date(2025, 1, 8)
    assert min(row["origin"] for row in holdout) == date(2025, 1, 10)
    assert {key for row in prediction for key in row} == {
        "row_id", "origin", "available_on", "target_on", "visits", "visit_value",
    }
    assert {row["row_id"] for row in holdout} <= {row["row_id"] for row in prediction}
    assert {row["row_id"] for row in development}.isdisjoint(row["row_id"] for row in holdout)
    assert {row["visit_value"] for row in development if row["origin"] == date(2025, 1, 2)} == {4, 20}
    assert all(b"PRIVATE" not in data for data in (development_csv, prediction_csv, holdout_csv))
    assert read_json("onboarding.json")["holdout_sha256"] == sha256(holdout_csv).hexdigest()

    rerun = tmp_path / "rerun"
    onboard.onboard(sources, raw_recipe, rerun)
    assert (rerun / "development.csv").read_bytes() == development_csv
    assert (rerun / "private" / "holdout.csv").read_bytes() == holdout_csv


def test_onboard_rejects_input_bytes_changed_since_inspection(tmp_path, onboarding_case):
    pytest.importorskip("duckdb")
    sources, recipe = onboarding_case
    expected = _source_hashes(sources)
    _write_csv(sources["catalog"], ("sku", "unit_price"), (("PRIVATE-SKU-1", 3), ("PRIVATE-SKU-2", 5)))
    output = tmp_path / "changed_inputs"
    with pytest.raises(ValueError, match="(?i)source contents"):
        onboard.onboard(sources, recipe, output, expected_source_hashes=expected)
    assert not output.exists()


@pytest.mark.parametrize("catalog_rows", [
    (("PRIVATE-SKU-1", 2),),
    (("PRIVATE-SKU-1", 2), ("PRIVATE-SKU-2", 5), ("PRIVATE-SKU-2", 6)),
])
def test_onboard_rejects_missing_and_duplicate_join_keys(tmp_path, onboarding_case, catalog_rows):
    pytest.importorskip("duckdb")
    sources, recipe = onboarding_case
    _write_csv(sources["catalog"], ("sku", "unit_price"), catalog_rows)
    output = tmp_path / "bad_join"
    with pytest.raises(ValueError):
        onboard.onboard(sources, recipe, output)
    assert not (output / "development.csv").exists()


@pytest.mark.parametrize("availability", ["unknown", "after_close", "after_outcome"])
def test_onboard_rejects_unavailable_static_reference_feature(tmp_path, onboarding_case, availability):
    pytest.importorskip("duckdb")
    sources, recipe = onboarding_case
    recipe["sources"]["catalog"]["columns"]["unit_price"]["availability"] = availability
    output = tmp_path / "unavailable_feature"
    with pytest.raises(ValueError):
        onboard.onboard(sources, recipe, output)
    assert not (output / "development.csv").exists()


def test_onboard_rejects_the_outcome_as_a_feature(tmp_path, onboarding_case):
    pytest.importorskip("duckdb")
    sources, recipe = onboarding_case
    recipe["features"][1]["inputs"][1] = {"table_id": "orders", "column": "sales"}
    output = tmp_path / "target_leakage"
    with pytest.raises(ValueError):
        onboard.onboard(sources, recipe, output)
    assert not (output / "development.csv").exists()


@pytest.mark.parametrize("table", ["orders", "catalog"])
def test_onboard_rejects_a_join_using_a_post_outcome_identity(tmp_path, onboarding_case, table):
    pytest.importorskip("duckdb")
    sources, recipe = onboarding_case
    recipe["sources"][table]["columns"]["sku"]["availability"] = "after_outcome"
    output = tmp_path / "join_leakage"
    with pytest.raises(ValueError, match="Join|join"):
        onboard.onboard(sources, recipe, output)
    assert not (output / "development.csv").exists()


def test_onboard_prepares_unlabeled_future_rows_without_a_holdout_file(tmp_path, onboarding_case):
    pytest.importorskip("duckdb")
    sources, recipe = onboarding_case
    columns, observations = _read_csv(sources["orders"])
    cutoff = recipe["holdout_start"]
    origin_index, outcome_index = columns.index("order_date"), columns.index("sales")
    for observation in observations:
        if observation[origin_index] >= cutoff:
            observation[outcome_index] = ""
    _write_csv(sources["orders"], columns, observations)

    output = tmp_path / "prediction_only_future"
    receipt = onboard.onboard(sources, recipe, output)
    spec = json.loads((output / "spec.json").read_text(encoding="utf-8"))
    prediction = contract.read_rows((output / "prediction.csv").read_bytes(), spec, scope="prediction")
    assert len(prediction) == receipt["prediction_rows"] == 6
    assert receipt["holdout_sha256"] is None
    assert not (output / "private" / "holdout.csv").exists()


def test_onboard_rejects_a_fold_without_validation_observations(tmp_path, onboarding_case):
    pytest.importorskip("duckdb")
    sources, recipe = onboarding_case
    columns, observations = _read_csv(sources["orders"])
    origin_index = columns.index("order_date")
    first_fold = recipe["folds"][0]
    observed = [row for row in observations if not (
        first_fold["validation_start"] <= row[origin_index] <= first_fold["validation_end"]
    )]
    _write_csv(sources["orders"], columns, observed)
    output = tmp_path / "empty_fold"
    with pytest.raises(ValueError, match="Fold first.*observed validation labels"):
        onboard.onboard(sources, recipe, output)
    assert not (output / "development.csv").exists()


def test_onboard_inventories_an_unjoined_table_without_adding_model_inputs(tmp_path, onboarding_case):
    pytest.importorskip("duckdb")
    sources, recipe = onboarding_case
    sources["directory"] = tmp_path / "directory.csv"
    _write_csv(sources["directory"], ("account", "tickets"), (("PRIVATE-ACCOUNT", 5),))
    recipe["sources"]["directory"] = {
        "grain": "One row per support account",
        "source_url": "https://example.org/support",
        "inventory_only": True,
    }
    output = tmp_path / "with_directory"
    onboard.onboard(sources, recipe, output)

    ontology = json.loads((output / "ontology.json").read_text(encoding="utf-8"))
    directory = next(source for source in ontology["inventory"] if source["table_id"] == "directory")
    assert directory["rows"] == 1
    assert {column["name"] for column in directory["columns"]} == {"account", "tickets"}
    assert all(link["to_entity"] != "directory" for link in ontology["relationships"])
    spec = json.loads((output / "spec.json").read_text(encoding="utf-8"))
    data = contract.read_rows((output / "development.csv").read_bytes(), spec)
    assert len(data) == 16
    assert {feature["column"] for feature in spec["features"]} == {"visits", "visit_value"}
