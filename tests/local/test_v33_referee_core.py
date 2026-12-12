import json

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import referee
from harness.model_lab.candidates.assembler import _boundary
from harness.model_lab.design_package import build_design_package, build_execution_contract

from test_design_package import agreement, config, ontology


def _chronological_recipe(**changes):
    return {
        "contract_id": "v33",
        "task": "regression",
        "target_col": "outcome",
        "split_mode": "chronological",
        "holdout_sha256": "f" * 64,
        "gate": {"mean_max": 100, "worst_max": 100, "min_gain": 0},
        "origin_col": "origin",
        "target_on_col": "target_on",
        "available_on_col": "released",
        "holdout_start": "2025-01-09",
        "feature_cols": ["code", "x"],
        "feature_available_on": {"x": "x_release"},
        "column_types": {"code": "categorical"},
        "folds": [{"train_end": "2025-01-02", "validation_start": "2025-01-03",
                   "validation_end": "2025-01-04"}],
        "confirmation_folds": [{"train_end": "2025-01-04", "validation_start": "2025-01-05",
                                "validation_end": "2025-01-06"}],
        **changes,
    }


def test_search_view_uses_official_masks_and_preserves_codes():
    recipe = referee.parse_recipe(_chronological_recipe())
    frame = referee.prepare_frame(
        b"origin,target_on,released,code,x,x_release,outcome\n"
        b"2025-01-01,2025-01-01,2025-01-01,001,10,2025-01-02,1\n"
        b"2025-01-02,2025-01-02,2025-01-03,002,20,2025-01-02,2\n"
        b"2025-01-03,2025-01-03,2025-01-03,NA,30,2025-01-03,3\n",
        recipe, search_only=True,
    )
    assert frame.code.tolist() == ["001", "002", "NA"]
    projected = referee.search_prediction_view(frame, recipe)
    assert projected.code.iloc[0] == "001"
    assert projected.code.isna().tolist() == [False, True, False]
    assert projected.x.isna().tolist() == [True, True, False]
    batches, _ = referee.candidate_batches(frame, frame, recipe, ("code", "x"))
    assert all(context["history_df"] is None for _, context in batches)
    pd.testing.assert_frame_equal(projected, pd.concat([part for part, _ in batches], ignore_index=True))


@pytest.mark.parametrize("maturity_days", [None, 1, 2])
def test_search_excludes_labels_not_settled_before_confirmation(maturity_days):
    document = _chronological_recipe(final_fit_scope="search_only")
    dates = pd.date_range("2025-01-01", periods=6)
    frame = pd.DataFrame({"origin": dates, "released": dates, "code": "001",
                          "x": range(6), "x_release": dates, "outcome": range(6)})
    if maturity_days is None:
        frame["target_on"] = dates
        frame.loc[3, "target_on"] = pd.Timestamp("2025-01-07")
    else:
        document.pop("target_on_col")
        document["target_maturity_days"] = maturity_days
    recipe = referee.parse_recipe(document)
    expected = [0, 1] if maturity_days == 2 else [0, 1, 2]
    full = referee.prepare_frame(frame, recipe)
    assert referee._search_development(full, recipe).outcome.tolist() == expected
    assert referee.final_training(full, recipe).outcome.tolist() == expected
    for source in (frame, frame.to_csv(index=False).encode()):
        search = referee.prepare_frame(source, recipe, search_only=True)
        assert search.outcome.tolist() == expected
    if maturity_days == 2:
        with pytest.raises(ValueError, match="eligible training and validation"):
            referee.make_folds(full, recipe)
    else:
        assert referee.make_folds(full, recipe)[0].evaluation.outcome.tolist() == [2]
    assert referee.make_confirmation_folds(full, recipe)[0].evaluation.outcome.tolist() == [4, 5]
    refit = referee.parse_recipe({**document, "final_fit_scope": "full_development_before_holdout"})
    assert referee.final_training(full, refit, deployment_refit=True).outcome.tolist() == list(range(6))


def test_late_label_and_predictor_cannot_change_search_csv_types():
    recipe = referee.parse_recipe(_chronological_recipe())
    data = (b"origin,target_on,released,code,x,x_release,outcome\n"
            b"2025-01-01,2025-01-01,2025-01-01,001,10,2025-01-01,1\n"
            b"2025-01-02,2025-01-05,2025-01-02,002,hidden,2025-01-02,hidden\n"
            b"2025-01-03,2025-01-04,2025-01-03,003,30,2025-01-03,3\n"
            b"2025-01-05,locked,2025-01-05,004,locked,2025-01-05,locked\n")
    search = referee.prepare_frame(data, recipe, search_only=True, preserve_source_rows=True)
    assert search.index.tolist() == [0, 2]
    assert search.x.tolist() == [10, 30]
    assert search.outcome.tolist() == [1, 3]


def test_contract_boolean_feature_keeps_dtype_across_fit_prediction_and_holdout():
    recipe = referee.parse_recipe(_chronological_recipe(
        feature_cols=["flag"], feature_available_on={"flag": "flag_release"}, column_types={"flag": "boolean"},
    ))
    train = referee.prepare_frame(
        b"origin,target_on,released,flag,flag_release,outcome\n"
        b"2025-01-01,2025-01-01,2025-01-01,TRUE,2025-01-01,1\n"
        b"2025-01-02,2025-01-02,2025-01-02,0,2025-01-03,2\n"
        b"2025-01-03,2025-01-03,2025-01-03,false,2025-01-03,3\n",
        recipe, search_only=True,
    )
    holdout = referee.prepare_frame(
        b"origin,target_on,released,flag,flag_release,outcome\n"
        b"2025-01-09,2025-01-09,2025-01-09,1,2025-01-09,3\n"
        b"2025-01-10,2025-01-10,2025-01-10,,2025-01-10,4\n"
        b"2025-01-11,2025-01-11,2025-01-11,0,2025-01-11,5\n",
        recipe, holdout=True,
    )
    fitted = referee.candidate_train(train, recipe, ("flag",))
    predicted = referee.search_prediction_view(train, recipe)
    holdout_batches, _ = referee.candidate_batches(holdout, train, recipe, ("flag",))
    scored = pd.concat([batch for batch, _ in holdout_batches], ignore_index=True)
    expected = pd.Series([True, pd.NA, False], name="flag", dtype="boolean")
    pd.testing.assert_series_equal(fitted.flag, expected)
    pd.testing.assert_series_equal(predicted.flag, expected)
    pd.testing.assert_series_equal(scored.flag, pd.Series([True, pd.NA, False], name="flag", dtype="boolean"))


def test_rolling_history_with_no_optional_whitelist_includes_target():
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    settings = config()
    settings.pop("confirmation_fraction")
    raw_recipe = _chronological_recipe()
    for name in ("split_mode", "origin_col", "target_on_col", "holdout_start", "folds", "confirmation_folds"):
        settings[name] = raw_recipe[name]
    settings["history_policy"] = "rolling_observed"
    contract = build_execution_contract(package, settings)
    assert contract.history_feature_cols is None
    namespace = {}
    exec(_boundary(contract), namespace)
    context = namespace["_checked_context"]({"history_df": pd.DataFrame({"outcome": [1], "unapproved": [9]})})
    assert context["history_df"].to_dict("list") == {"outcome": [1]}


def test_direct_confirmation_records_result_before_refit_and_claims_only_once(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    recipe = _chronological_recipe(final_fit_scope="full_development_before_holdout")
    dates = pd.date_range("2025-01-01", periods=8)
    data = pd.DataFrame({"origin": dates, "target_on": dates, "released": dates, "code": "001",
                         "x": np.arange(8), "x_release": dates, "outcome": np.arange(8)})
    csv = data.to_csv(index=False).encode()
    source = tmp_path / "candidate.py"
    source.write_text("def fit(train_df, target_col, context):\n    return None\n"
                      "def predict(eval_df, model_state, context):\n    return [0] * len(eval_df)\n")
    observed = []

    def search(candidate, frame, parsed, subsets):
        assert len(frame) == 4
        observed.append("search")
        return {
            "selected_feature_subset": "all_features", "strongest_baseline": "constant_median",
            "deployment_recommendation": "hold_needs_data_or_enrichment",
            "reproducibility": {"max_error": 0}, "status": "QUALIFIED", "primary_metric": "mae",
            "metrics": {"mae": 0, "baseline_gain": 1}, "search_max_train_rows": 2,
            "leakage_check": {"passed": True}, "leakage_checks": {"passed": True},
        }, True, None

    result_path = tmp_path / "ledger" / "confirmations" / f"{recipe['holdout_sha256']}.result.json"

    def confirm(candidate, frame, parsed, folds, features, rule_features):
        assert folds[0].evaluation.outcome.tolist() == [4, 5]
        assert not result_path.exists()
        observed.append("confirmation")
        return {"evaluated": True, "passed": True}

    def freeze(candidate, frame, parsed, subsets, selected, baseline, deployed, decision, *, deployment_refit,
               search_max_train_rows):
        assert json.loads(result_path.read_bytes())["passed"]
        assert search_max_train_rows == 2
        assert len(referee.final_training(frame, parsed)) == 6
        assert referee.final_training(frame, parsed, deployment_refit=deployment_refit).outcome.tolist() == list(range(8))
        observed.append("refit")
        return {"model.joblib": b"refitted"}, 0, {"final_fit_rows": 8}

    monkeypatch.setattr(referee, "_full_search", search)
    monkeypatch.setattr(referee, "_confirm_candidate", confirm)
    monkeypatch.setattr(referee, "_freeze_state", freeze)
    result = referee.run_development(source, recipe, csv, tmp_path / "run")
    assert observed == ["search", "confirmation", "refit"]
    assert result["final_fit_rows"] == 8
    assert (tmp_path / "run" / "model.joblib").read_bytes() == b"refitted"
    with pytest.raises(ValueError, match="already has a winner"):
        referee.run_development(source, recipe, csv, tmp_path / "second")
    with pytest.raises(ValueError, match="different preregistered referee recipe"):
        referee.run_development(source, {**recipe, "seed": 1}, csv, tmp_path / "changed-recipe")
    assert observed.count("confirmation") == 1


def test_explicit_ranking_worst_fold_uses_queries_with_positive_outcomes():
    recipe = referee.parse_recipe(_chronological_recipe(
        task="ranking", objective_spec={"metric_id": "hit_rate_at_k", "params": {"k": 2}},
        gate={"mean_min": 0, "worst_min": 0, "min_gain": 0},
    ))
    folds = [
        {"fold_id": "empty", "metrics": {"hit_rate_at_k": 0, "error_diagnostics": {"positive_outcome_origins": 0}}},
        {"fold_id": "relevant", "metrics": {"hit_rate_at_k": .5, "error_diagnostics": {"positive_outcome_origins": 1}}},
    ]
    assert recipe.capacity == 2
    assert referee._worst_fold(recipe, folds) == "relevant"
