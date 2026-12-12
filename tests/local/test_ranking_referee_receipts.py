import hashlib
import json
import math
from textwrap import dedent

import pytest


np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from harness.cli import main
from harness.model_lab._referee_data import batch_mutation_probes, parse_recipe
from harness.model_lab._referee_metrics import fit_baselines, predict_baselines, score_fold
from harness.model_lab.referee import TOLERANCE, run_referee


def _chronological_recipe():
    return {
        "task": "ranking",
        "target_col": "relevance",
        "split_mode": "chronological",
        "origin_col": "origin",
        "target_on_col": "observed_on",
        "available_on_col": "known_on",
        "row_id_col": "row_key",
        "holdout_start": "2025-01-14",
        "holdout_sha256": "a" * 64,
        "feature_cols": ["x", "priority"],
        "history_max_origins": 0,
        "capacity": 2,
        "rule_baselines": ["priority"],
        "folds": [
            {"fold_id": "search-first", "train_end": "2025-01-04",
             "validation_start": "2025-01-05", "validation_end": "2025-01-06"},
            {"fold_id": "search-second", "train_end": "2025-01-07",
             "validation_start": "2025-01-08", "validation_end": "2025-01-09"},
        ],
        "confirmation_folds": [
            {"fold_id": "hidden-window-marker", "train_end": "2025-01-10",
             "validation_start": "2025-01-11", "validation_end": "2025-01-12"},
        ],
        "gate": {"mean_min": 0.95, "worst_min": 0.95, "min_gain": 0.2},
    }


def _baseline_metrics(middle, low, *, false_alerts=0):
    discount = 1 / math.log2(3)
    capture = (middle + low) / (10 + middle)
    return {
        "ndcg": (middle + discount * low) / (10 + discount * middle),
        "unit_capture": capture,
        "worst_origin_capture": capture,
        "zero_outcome_false_alerts": false_alerts,
    }


def test_chronological_ranking_feedback_and_official_receipt(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    origins = pd.date_range("2025-01-01", periods=15).repeat(3)
    frame = pd.DataFrame({
        "origin": origins, "observed_on": origins, "known_on": origins,
        "row_key": [f"{day:%Y%m%d}-{suffix}" for day, suffix in zip(origins, "cba" * 15, strict=True)],
        "x": np.tile([10.0, 4.0, 1.0], 15),
        "priority": np.tile([0, 3, 2], 15),
        "relevance": np.tile([10, 4, 1], 15),
    })
    frame.loc[frame["origin"].dt.day.isin([5, 15]), "relevance"] = 0
    for day, relevance in [(8, [10, 5, 2]), (9, [10, 5, 2]), (14, [10, 8, 2])]:
        frame.loc[frame["origin"].dt.day.eq(day), "relevance"] = relevance
    # Keep the confirmation score different from the search score so exposure is observable.
    frame.loc[frame["origin"].dt.day.eq(11), "relevance"] = [9, 10, 2]
    development, held = frame.iloc[:39], frame.iloc[39:]
    holdout = tmp_path / "holdout.csv"
    held.to_csv(holdout, index=False)
    recipe = _chronological_recipe()
    recipe["holdout_sha256"] = hashlib.sha256(holdout.read_bytes()).hexdigest()
    candidate = tmp_path / "candidate.py"
    candidate.write_text(dedent("""
        def fit(train_df, target_col, context):
            return float(train_df[target_col].mean())

        def predict(eval_df, model_state, context):
            assert context['target_col'] not in eval_df.columns
            return eval_df['x'].to_numpy() + model_state
    """), encoding="utf-8")
    run_dir = tmp_path / "run"
    report = run_referee(candidate, recipe, development, run_dir)
    assert report["deployment_recommendation"] == "deploy_ml"
    assert report["confirmation"]["passed"]
    assert report["confirmation"]["metrics"]["ndcg"] < report["metrics"]["ndcg"]
    assert report["leakage_checks"]["passed"]
    assert report["reproducibility"]["max_error"] <= TOLERANCE
    required_checks = {
        "repeatability_baseline", "future_mutation", "batch_and_other_row_mutation", "training_boundary_mutation",
    }
    for fold_id in ("search-first", "search-second", "hidden-window-marker"):
        checks = {item["check"]: item for item in report["leakage_checks"]["checks"] if item["fold_id"] == fold_id}
        assert all(checks[check]["passed"] and checks[check]["max_error"] == 0.0 for check in required_checks)
        probes = checks["batch_and_other_row_mutation"]["probes"]
        assert probes["single_row_invariance"] == probes["within_origin_mutation"] == 0.0

    feedback_args = ["model-lab", "referee-feedback", "--run-dir", str(run_dir)]
    assert main(feedback_args) == 0
    feedback = json.loads(capsys.readouterr().out)
    assert set(feedback) == {
        "metrics", "error_diagnostics", "strongest_baseline", "strongest_baseline_metrics", "folds",
    }
    assert feedback["strongest_baseline"] == "feature:priority"
    assert feedback["strongest_baseline_metrics"] == report["baselines"]["feature:priority"]
    assert feedback["metrics"]["baseline_gain"] == pytest.approx(
        feedback["metrics"]["ndcg"] - feedback["strongest_baseline_metrics"]["ndcg"]
    )
    assert [fold["fold_id"] for fold in feedback["folds"]] == ["search-first", "search-second"]
    for fold, expected in zip(
        feedback["folds"], (_baseline_metrics(4, 1, false_alerts=2), _baseline_metrics(5, 2)), strict=True,
    ):
        actual = fold["metrics"]
        assert {key: actual[key] for key in expected} == pytest.approx({
            "ndcg": 1.0, "unit_capture": 1.0, "worst_origin_capture": 1.0,
            "zero_outcome_false_alerts": expected["zero_outcome_false_alerts"],
        })
        baseline = fold["strongest_baseline_metrics"]
        assert {key: baseline[key] for key in expected} == pytest.approx(expected)
        assert actual["baseline_gain"] == pytest.approx(1.0 - expected["ndcg"])
    assert feedback["error_diagnostics"]["by_fold"] == {
        "search-first": {"zero_outcome_origins": 1, "positive_outcome_origins": 1,
                         "zero_outcome_false_alerts": 2},
        "search-second": {"zero_outcome_origins": 0, "positive_outcome_origins": 2,
                          "zero_outcome_false_alerts": 0},
    }

    evaluate_args = ["model-lab", "referee-evaluate", "--run-dir", str(run_dir), "--holdout", str(holdout)]
    assert main(evaluate_args) == 0
    official = json.loads(capsys.readouterr().out)
    assert official["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert official["primary_metric"] == "ndcg"
    assert official["strongest_baseline"] == "feature:priority"
    assert official["metrics"] == pytest.approx({
        "ndcg": 1.0, "unit_capture": 1.0, "worst_origin_capture": 1.0, "zero_outcome_false_alerts": 2,
        "baseline_gain": 1.0 - _baseline_metrics(8, 2)["ndcg"],
    })
    diagnostic = {"zero_outcome_origins": 1, "positive_outcome_origins": 1, "zero_outcome_false_alerts": 2}
    assert official["error_diagnostics"] == diagnostic
    assert official["strongest_baseline_result"]["metrics"] == pytest.approx(
        _baseline_metrics(8, 2, false_alerts=2)
    )
    assert official["strongest_baseline_result"]["error_diagnostics"] == diagnostic
    assert json.loads((run_dir / "evaluation.json").read_bytes()) == official
    assert (run_dir / "holdout.json").read_bytes() == (run_dir / "evaluation.json").read_bytes()
    assert main(evaluate_args) != 0
    rejected = capsys.readouterr()
    assert "one-time official evaluation" in rejected.out + rejected.err
    assert main(feedback_args) == 0
    assert json.loads(capsys.readouterr().out) == feedback


@pytest.mark.parametrize("dtype", ["object", "category", "Int64"])
def test_ranking_category_mean_uses_training_labels_and_falls_back_for_unseen_categories(dtype):
    first, second, unseen = (1, 2, 3) if dtype == "Int64" else ("first", "second", "unseen")
    train = pd.DataFrame({
        "category": pd.Series([first, first, second, None, np.nan, pd.NA], dtype=dtype),
        "relevance": [10, 14, 4, 3, 1, 3],
    })
    evaluation = pd.DataFrame({"category": pd.Series([first, second, unseen, None], dtype=dtype)})
    recipe = parse_recipe({
        **_chronological_recipe(), "feature_cols": ["category"], "rule_baselines": [],
        "categorical_rule_baselines": ["category"],
    })
    rules = fit_baselines("ranking", train, "relevance", categorical_rule_baselines=recipe.categorical_rule_baselines)
    predictions = predict_baselines(rules, evaluation)
    assert predictions["constant_mean"] == pytest.approx([35 / 6] * 4)
    assert predictions["category_mean:category"] == pytest.approx([12, 4, 35 / 6, 7 / 3])


def test_ranking_numeric_and_group_rules_use_training_fallback_and_row_id_ties():
    train = pd.DataFrame({"group_key": ["p", "p", "q"], "priority": [1, 2, 3], "relevance": [1, 5, 9]})
    evaluation = pd.DataFrame({
        "group_key": ["p", "p", "q", "unseen"], "priority": [20, 20, -1, None],
        "relevance": [10, 4, 30, 2], "row_key": ["z", "a", "x", "b"],
    })
    rules = fit_baselines("ranking", train, "relevance", group_col="group_key", rule_baselines=["priority"])
    predictions = predict_baselines(rules, evaluation.drop(columns="relevance"))
    assert predictions["group_mean"] == pytest.approx([3, 3, 9, 5])
    assert predictions["feature:priority"] == pytest.approx([20, 20, -1, 5])
    for rows in (evaluation, evaluation.iloc[::-1]):
        scores = predict_baselines(rules, rows.drop(columns="relevance"))["feature:priority"]
        actual = score_fold("ranking", rows["relevance"], scores, origins=[1] * len(rows), row_ids=rows["row_key"])
        assert actual["ndcg"] == actual["unit_capture"] == actual["worst_origin_capture"] == pytest.approx(4 / 30)


def test_chronological_ranking_probes_detect_dependence_on_same_origin_rows():
    recipe = parse_recipe(_chronological_recipe())
    frame = pd.DataFrame({"origin": pd.to_datetime(["2025-01-05"] * 3), "x": [2.0, 5.0, 14.0]})
    probes = list(batch_mutation_probes(frame, recipe, np.random.default_rng(29)))
    observed = frame["x"] - frame["x"].mean()
    for probe_name in ("single_row_invariance", "within_origin_mutation"):
        comparisons = [(edited, actual, expected) for name, edited, actual, expected in probes if name == probe_name]
        assert comparisons
        deltas = []
        for edited, actual, expected in comparisons:
            pd.testing.assert_frame_equal(
                edited.iloc[actual].reset_index(drop=True), frame.iloc[expected].reset_index(drop=True),
            )
            assert edited["origin"].nunique() == 1
            if probe_name == "single_row_invariance":
                assert len(edited) == 1
            else:
                assert len(edited) == len(frame)
            centered = edited["x"] - edited["x"].mean()
            deltas.extend(abs(centered.iloc[actual].to_numpy() - observed.iloc[expected].to_numpy()))
        assert max(deltas) > 1e-12
