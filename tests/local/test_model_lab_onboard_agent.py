import copy
import json

import pytest

from harness.model_lab import onboard_agent


def _profile():
    def table(table_id, cols):
        return {"table_id": table_id, "rows": 12, "sha256": "a" * 64,
                "columns": [{"name": col, "data_type": dtype, "nullable": False} for col, dtype in cols]}

    return {"schema_version": "model-lab-source-profile.v1", "tables": [
        table("orders", [("order_id", "text"), ("product", "text"), ("origin_day", "date"),
                         ("ready_day", "date"), ("outcome_day", "date"), ("units", "number"),
                         ("known_orders", "number")]),
        table("catalog", [("product_id", "text"), ("size_ml", "number")]),
    ]}


def _proposal():
    return {
        "service_id": "shop", "service_name": "Shop", "scope": "Weekly order volume",
        "task_id": "forecast", "task": "regression", "observation_table": "orders", "identity": ["order_id"],
        "origin": "origin_day", "available_on": "ready_day", "target_on": "outcome_day", "target": "units",
        "sources": {
            "orders": {"grain": "one order forecast", "source_url": "https://example.org/orders", "license": None,
                       "columns": {"known_orders": {"meaning": "orders visible on the forecast date",
                                                        "availability": "known_in_advance"},
                                   "product": {"meaning": "ordered product key",
                                               "availability": "known_in_advance"},
                                   "units": {"meaning": "settled order units",
                                             "availability": "after_outcome"}}},
            "catalog": {"grain": "one product", "source_url": "https://example.org/catalog", "license": None,
                        "columns": {"size_ml": {"meaning": "permanent container capacity",
                                                  "availability": "static",
                                                  "availability_basis": "fixed packaged product size"}}},
        },
        "joins": [{"table_id": "catalog", "left_on": ["product"], "right_on": ["product_id"]}],
        "features": [
            {"column": "known_orders", "meaning": "orders at prediction time", "operation": "value",
             "inputs": [{"table_id": "orders", "column": "known_orders"}], "fill_value": None},
            {"column": "size_ml", "meaning": "product capacity", "operation": "value",
             "inputs": [{"table_id": "catalog", "column": "size_ml"}], "fill_value": None},
        ],
        "folds": [
            {"fold_id": "f1", "train_end": "2024-01-05", "validation_start": "2024-01-06",
             "validation_end": "2024-01-10"},
            {"fold_id": "f2", "train_end": "2024-01-10", "validation_start": "2024-01-11",
             "validation_end": "2024-01-15"},
        ],
        "holdout_start": "2024-02-01", "capacity": 20, "baseline_feature": None,
        "gate": {"mean": 5.0, "worst": 8.0, "min_gain": 0.1},
        "families": ["ridge", "random_forest"], "trials": 4,
    }


def test_context_is_copyable_and_contains_the_executable_proposal_schema():
    from harness.model_lab.onboard import OnboardRecipe

    context = onboard_agent.build_onboard_context(_profile(), brief="  Estimate weekly order volumes.  ")
    assert context["brief"] == "Estimate weekly order volumes."
    assert context["source_profile"] == _profile()
    assert context["proposal_schema"] == OnboardRecipe.model_json_schema()
    assert context == json.loads(json.dumps(context))
    assert "raw rows" not in context and "paths" not in context


@pytest.mark.parametrize("field,value", [("path", "C:/Private/transactions.csv"), ("values", ["private-row"])])
def test_context_rejects_paths_or_raw_values_in_the_profile(field, value):
    profile = _profile()
    profile["tables"][0][field] = value
    with pytest.raises(ValueError, match="extra_forbidden") as caught:
        onboard_agent.build_onboard_context(profile, brief="Forecast operations.")
    assert str(value) not in str(caught.value)


def test_context_requires_the_canonical_schema_and_safe_business_brief():
    with pytest.raises(ValueError, match="local paths or secrets"):
        onboard_agent.build_onboard_context(_profile(), brief="Load from C:/Private/orders.csv")
    context = onboard_agent.build_onboard_context(_profile(), brief="Forecast operations.")
    context["proposal_schema"]["type"] = "array"
    with pytest.raises(ValueError, match="canonical proposal schema"):
        onboard_agent.validate_recipe(context, _proposal())


def test_valid_recipe_is_rechecked_against_known_source_columns():
    context = onboard_agent.build_onboard_context(_profile(), brief="Forecast operations.")
    recipe = onboard_agent.validate_recipe(context, _proposal())
    assert recipe["observation_table"] == "orders"
    assert [feature["column"] for feature in recipe["features"]] == ["known_orders", "size_ml"]
    proposal = _proposal()
    proposal["joins"][0]["right_on"] = ["unknown_column"]
    with pytest.raises(ValueError, match="Join keys are absent"):
        onboard_agent.validate_recipe(context, proposal)


def test_validating_proposal_preserves_approved_holdout_and_trial_budget():
    policy = {"holdout_start": "2024-02-01", "trials": 4, "gate": {"mean": 5, "worst": 8, "min_gain": 0.1}}
    context = onboard_agent.build_onboard_context(_profile(), brief="Forecast operations.", locked_policy=policy)
    policy["trials"] = 10
    assert onboard_agent.validate_recipe(context, _proposal())["trials"] == 4
    proposal = _proposal()
    proposal["trials"] = 5
    with pytest.raises(ValueError, match="preserve the approved"):
        onboard_agent.validate_recipe(context, proposal)
    copied = copy.deepcopy(context)
    copied["locked_policy"]["trials"] = 5
    with pytest.raises(ValueError, match="canonical proposal schema"):
        onboard_agent.validate_recipe(copied, proposal)


def test_feature_availability_and_outcome_columns_are_checked():
    context = onboard_agent.build_onboard_context(_profile(), brief="Forecast operations.")
    proposal = _proposal()
    proposal["sources"]["catalog"]["columns"]["size_ml"]["availability_basis"] = None
    with pytest.raises(ValueError, match="static value"):
        onboard_agent.validate_recipe(context, proposal)
    proposal = _proposal()
    proposal["features"][0]["inputs"][0]["column"] = "units"
    with pytest.raises(ValueError, match="outcome"):
        onboard_agent.validate_recipe(context, proposal)


def test_actual_csv_profiling_excludes_local_paths_and_raw_records(tmp_path):
    from harness.model_lab.onboard import inspect_sources

    orders = tmp_path / "private_local_orders.csv"
    orders.write_text("order_id,product,origin_day,ready_day,outcome_day,units,known_orders\n"
                      "sensitive-row-key,p1,2024-01-06,2024-01-05,2024-01-07,9,7\n", encoding="utf-8")
    catalog = tmp_path / "catalog.csv"
    catalog.write_text("product_id,size_ml\np1,250\n", encoding="utf-8")
    profile = inspect_sources({"orders": orders, "catalog": catalog})
    context = onboard_agent.build_onboard_context(profile, brief="Forecast operations.")
    assert "sensitive-row-key" not in json.dumps(context)
    assert orders.name not in json.dumps(context)
    assert onboard_agent.validate_recipe(context, _proposal())["target"] == "units"


def test_recipe_accounts_for_every_profiled_source_and_returns_expected_hashes():
    profile = _profile()
    profile["tables"].append({"table_id": "refunds", "rows": 3, "sha256": "b" * 64,
                              "columns": [{"name": "refund_id", "data_type": "text", "nullable": False}]})
    context = onboard_agent.build_onboard_context(profile, brief="Forecast operations.")
    proposal = _proposal()
    with pytest.raises(ValueError, match="every profiled source"):
        onboard_agent.validate_recipe_with_sources(context, proposal)
    proposal["sources"]["refunds"] = {"grain": "one refund", "source_url": "https://example.org/refunds",
                                      "inventory_only": True}
    checked, expected = onboard_agent.validate_recipe_with_sources(context, proposal)
    assert checked["sources"]["refunds"]["inventory_only"]
    assert expected == {"orders": "a" * 64, "catalog": "a" * 64, "refunds": "b" * 64}
