import pytest


np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from harness.model_lab._referee_data import all_feature_subsets, parse_recipe, prepare_frame
from harness.model_lab._referee_metrics import fit_baselines, predict_baselines, score_fold


@pytest.mark.parametrize("dtype", ["object", "string", "category", "Int64"])
def test_categorical_prior_handles_missing_and_unseen_keys(dtype):
    known, other, unseen = (10, 20, 30) if dtype == "Int64" else ("first", "second", "new")
    train = pd.DataFrame({
        "category": pd.Series([known, known, other, None, np.nan, pd.NA], dtype=dtype),
        "target": [1, 1, 0, 0, 0, 1],
    })
    evaluation = pd.DataFrame({"category": pd.Series([known, other, unseen, None], dtype=dtype)})
    rules = fit_baselines("binary", train, "target", categorical_rule_baselines=["category"])

    predictions = predict_baselines(rules, evaluation)

    assert predictions["class_prior"] == pytest.approx([0.5] * 4)
    assert predictions["category_prior:category"] == pytest.approx([2.5 / 3, 0.25, 0.5, 1.5 / 4])


def test_categorical_prior_uses_registered_class_order_and_global_fallback():
    train = pd.DataFrame({"key": ["retained", "retained", "single"], "label": ["B", "C", "A"]})
    rules = fit_baselines(
        "multiclass", train, "label", classes=("C", "A", "B"), categorical_rule_baselines=["key"],
    )
    predictions = predict_baselines(rules, pd.DataFrame({"key": ["retained", "unseen", None]}))

    np.testing.assert_allclose(predictions["category_prior:key"], [
        [4 / 9, 1 / 9, 4 / 9], [1 / 3] * 3, [1 / 3] * 3,
    ])


def test_multiclass_csv_direct_rule_preserves_string_labels():
    recipe = parse_recipe({
        "task": "multiclass", "target_col": "target", "classes": ["03", "01", "02"],
        "split_mode": "stratified_kfold", "holdout_sha256": "a" * 64,
        "rule_baselines": ["rule"], "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
    })
    frame = prepare_frame(b"target,rule\n01,02\n02,03\n03,01\n01,\n", recipe)
    states = fit_baselines(
        recipe.task, frame, recipe.target_col, classes=recipe.classes, rule_baselines=recipe.rule_baselines,
    )

    np.testing.assert_allclose(predict_baselines(states, frame)["feature:rule"], [
        [0, 0, 1], [1, 0, 0], [0, 1, 0], [0.25, 0.5, 0.25],
    ])


@pytest.mark.parametrize("dtype", ["object", "string", "category", "Int64"])
def test_regression_category_rules_fit_training_statistics_and_use_matching_fallback(dtype):
    known, other, unseen = (10, 20, 30) if dtype == "Int64" else ("first", "second", "new")
    train = pd.DataFrame({
        "category": pd.Series([known, known, known, other, None, np.nan, pd.NA], dtype=dtype),
        "target": [10, 14, 90, 4, 3, 1, 23],
    })
    evaluation = pd.DataFrame({"category": pd.Series([known, other, unseen, None], dtype=dtype)})
    rules = fit_baselines("regression", train, "target", categorical_rule_baselines=["category"])

    predictions = predict_baselines(rules, evaluation)

    assert predictions["constant_mean"] == pytest.approx([145 / 7] * 4)
    assert predictions["constant_median"] == pytest.approx([10] * 4)
    assert predictions["category_mean:category"] == pytest.approx([38, 4, 145 / 7, 9])
    assert predictions["category_median:category"] == pytest.approx([14, 4, 10, 3])


def test_joint_statistics_use_training_tuples_only_including_unseen_and_missing_fallbacks():
    train = pd.DataFrame({
        "a": ["x|y", "x|y", "x|y", "x", "x", None], "b": ["z", "z", "z", "y|z", "z", "z"],
        "target": [2, 4, 15, 10, 12, 17],
    }, index=[12, 11, 10, 7, 6, 3])
    evaluation = pd.DataFrame({"a": ["x|y", "x", "x", "q", None], "b": ["z", "y|z", "z", "z", "z"]})
    states = fit_baselines("regression", train, "target", categorical_rule_baselines=["a", "b"])
    result = predict_baselines(states, evaluation)
    assert result["joint_median"] == pytest.approx([4, 10, 12, 11, 11])
    assert result["joint_mean"] == pytest.approx([7, 10, 12, 10, 10])
    assert "category_median:a" in result and "category_median:b" in result


def test_regression_category_rules_use_global_fallback_for_unlearned_missing_bucket():
    train = pd.DataFrame({"category": ["a", "a", "b"], "target": [1, 2, 9]})
    rules = fit_baselines("regression", train, "target", categorical_rule_baselines=["category"])

    predictions = predict_baselines(rules, pd.DataFrame({"category": [None]}))

    assert predictions["category_mean:category"] == pytest.approx([4])
    assert predictions["category_median:category"] == pytest.approx([2])


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_recipe_rejects_categorical_rule_on_nonapproved_feature(task):
    document = {
        "task": task, "target_col": "target", "split_mode": "group_kfold", "group_col": "group_id",
        "feature_cols": ["known"], "categorical_rule_baselines": ["unapproved"],
        "holdout_sha256": "a" * 64, "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
    }
    recipe = parse_recipe(document)
    data = pd.DataFrame({"target": [1, 0], "known": ["a", "b"], "group_id": [1, 2]})

    with pytest.raises(ValueError, match="missing registered columns: unapproved"):
        prepare_frame(data, recipe)
    with pytest.raises(ValueError, match="Rule baseline columns must be approved features"):
        all_feature_subsets(prepare_frame(data.assign(unapproved=["x", "y"]), recipe), recipe)


def test_binary_calibration_has_weighted_fixed_bins_including_unit_probability():
    scores = score_fold("binary", [0, 1, 1, 0, 1], [0, 0.1, 0.19, 0.5, 1], threshold=0.5)
    diagnostic = scores["error_diagnostics"]["calibration"]

    assert scores["error_diagnostics"]["confusion_matrix"] == [[1, 1], [2, 1]]
    assert diagnostic["expected_calibration_error"] == pytest.approx((2 - 0.29 + 0.5) / 5)
    assert [item["count"] for item in diagnostic["bins"]] == [1, 2, 1, 1]
    assert diagnostic["bins"][1] == pytest.approx({
        "lower": 0.1, "upper": 0.2, "count": 2, "mean_probability": 0.145, "observed_rate": 1,
    })
    assert diagnostic["bins"][-1] == {
        "lower": 0.9, "upper": 1.0, "count": 1, "mean_probability": 1.0, "observed_rate": 1.0,
    }
