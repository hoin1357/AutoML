import pytest


pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from harness.model_lab._referee_data import (
    all_feature_subsets,
    candidate_batches,
    candidate_train,
    final_training,
    make_confirmation_folds,
    make_folds,
    parse_recipe,
    prepare_frame,
    training_boundary_replay,
)
from harness.model_lab.referee import _binary_period_stability, _search_development


@pytest.fixture
def document():
    return {
        "task": "binary",
        "classes": [0, 1],
        "target_col": "y",
        "row_id_col": "row_id",
        "split_mode": "chronological",
        "origin_col": "decision_on",
        "target_on_col": "outcome_on",
        "cohort_on_col": "cohort_on",
        "cohort_max_lead_days": 3,
        "holdout_start": "2025-01-20",
        "holdout_sha256": "a" * 64,
        "folds": [{"train_end": "2025-01-06", "validation_start": "2025-01-10",
                   "validation_end": "2025-01-11"}],
        "confirmation_folds": [{"train_end": "2025-01-11", "validation_start": "2025-01-15",
                                "validation_end": "2025-01-16"}],
        "feature_available_on": {"x": "published_on"},
        "history_max_origins": 0,
        "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
    }


def _source(rows):
    frame = pd.DataFrame(rows, columns=["row_id", "decision_on", "cohort_on", "outcome_on", "published_on", "y"])
    for column in ["decision_on", "cohort_on", "outcome_on", "published_on"]:
        frame[column] = "2025-01-" + frame[column].astype("string").str.zfill(2)
    frame["x"] = 1.0
    return frame


@pytest.fixture
def development():
    return _source([
        ("early", 1, 2, 4, 1, 0),
        ("late_outcome", 2, 3, 7, 2, 1),
        ("train_edge", 3, 4, 6, 3, 1),
        ("search_edge", 7, 10, 11, 8, 0),
        ("overlong", 6, 10, 11, 6, None),
        ("search_same_day", 11, 11, 11, 11, 1),
        ("confirm_edge", 12, 15, 16, 12, 1),
        ("confirm_same_day", 16, 16, 16, 16, 0),
        ("unmatured", 18, 19, 20, 18, None),
    ])


def test_cohort_clock_partitions_while_decision_clock_controls_feature_visibility(document, development):
    recipe = parse_recipe(document)
    prepared = prepare_frame(development, recipe)
    search = _search_development(prepared, recipe)
    assert set(search["row_id"]) == {"early", "late_outcome", "train_edge", "search_edge", "search_same_day"}

    fold, = make_folds(search, recipe)
    assert fold.train["row_id"].tolist() == ["early", "train_edge"]
    assert fold.evaluation["row_id"].tolist() == ["search_edge", "search_same_day"]
    replayed, _ = training_boundary_replay(search, fold, recipe)
    pd.testing.assert_frame_equal(replayed, fold.train)

    confirmation, = make_confirmation_folds(prepared, recipe)
    assert confirmation.evaluation["row_id"].tolist() == ["confirm_edge", "confirm_same_day"]
    assert confirmation.train["row_id"].tolist() == ["early", "late_outcome", "train_edge", "search_edge", "search_same_day"]

    features = all_feature_subsets(prepared, recipe)["all_features"]
    assert "cohort_on" not in features
    assert "cohort_on" not in candidate_train(fold.train, recipe, features)
    batches, positions = candidate_batches(fold.evaluation, search, recipe, features)
    assert [rows.tolist() for rows in positions] == [[0], [1]]
    visible, _ = batches[0]
    assert visible["decision_on"].tolist() == [pd.Timestamp("2025-01-07", tz="UTC")]
    assert pd.isna(visible["x"].iloc[0])
    assert "cohort_on" not in visible


def test_frozen_training_precedes_earliest_eligible_sealed_decision(document, development):
    recipe = parse_recipe(document)
    prepared = prepare_frame(development, recipe)
    raw_held = _source([
        ("held_edge", 17, 20, 21, 17, 0),
        ("held_overlong", 16, 20, 21, 16, None),
        ("held_same_day", 21, 21, 22, 21, 1),
    ])
    held = prepare_frame(raw_held, recipe, holdout=True)
    assert held["row_id"].tolist() == ["held_edge", "held_same_day"]
    assert held["decision_on"].min() == pd.Timestamp("2025-01-17", tz="UTC")
    frozen_train = final_training(prepared, recipe)
    assert frozen_train["row_id"].tolist() == [
        "early", "late_outcome", "train_edge", "search_edge", "search_same_day",
    ]
    confirmation, = make_confirmation_folds(prepared, recipe)
    assert set(frozen_train["row_id"]).isdisjoint(confirmation.evaluation["row_id"])
    assert frozen_train["outcome_on"].max() < held["decision_on"].min()


def test_binary_period_stability_scores_retained_offsets_by_cohort_month(document):
    recipe = parse_recipe({**document, "miss_cost": 3, "false_alarm_cost": 1})
    raw_held = pd.DataFrame([
        ("feb_first", "2025-01-30", "2025-02-01", "2025-02-02", 1),
        ("overlong", "2025-01-24", "2025-01-29", "2025-01-30", None),
        ("jan_last", "2025-01-29", "2025-01-31", "2025-02-01", 0),
        ("feb_second", "2025-02-01", "2025-02-02", "2025-02-03", 0),
        ("jan_first", "2025-01-28", "2025-01-30", "2025-01-31", 1),
    ], columns=["row_id", "decision_on", "cohort_on", "outcome_on", "y"])
    raw_held["published_on"] = raw_held["decision_on"]
    raw_held["x"] = 1.0
    held = prepare_frame(raw_held, recipe, holdout=True)
    assert held.index.tolist() == [0, 2, 3, 4]

    periods = _binary_period_stability(
        recipe, held, np.array([0.60, 0.75, 0.65, 0.70]), np.array([0.60, 0.40, 0.70, 0.40]),
        {"ml_threshold": 0.70, "rule_thresholds": {"prior": 0.50}}, "prior",
    )
    assert [(period["month"], period["rows"]) for period in periods] == [("2025-01", 2), ("2025-02", 2)]
    assert [period["model_avg_decision_cost"] for period in periods] == [0.5, 1.5]
    assert [period["rule_avg_decision_cost"] for period in periods] == [1.5, 0.5]
    assert [period["model_brier"] for period in periods] == pytest.approx([0.32625, 0.29125])
    assert [period["rule_brier"] for period in periods] == pytest.approx([0.26, 0.325])


@pytest.mark.parametrize("missing_key", ["cohort_on_col", "cohort_max_lead_days"])
def test_dual_clock_settings_are_paired(document, missing_key):
    document.pop(missing_key)
    with pytest.raises(ValueError, match="cohort"):
        parse_recipe(document)


@pytest.mark.parametrize("window_key", ["folds", "confirmation_folds"])
def test_refuses_training_through_earliest_decision(document, window_key):
    window = document[window_key][0]
    window["train_end"] = "2025-01-07" if window_key == "folds" else "2025-01-12"
    with pytest.raises(ValueError, match="before the earliest eligible decision"):
        parse_recipe(document)


def test_refuses_holdout_crossing_and_negative_cohort_lead(document, development):
    recipe = parse_recipe(document)
    with pytest.raises(ValueError, match="holdout"):
        prepare_frame(_source([("wrong_cohort", 18, 19, 21, 18, 1)]), recipe, holdout=True)
    with pytest.raises(ValueError, match="holdout"):
        prepare_frame(_source([("wrong_cohort", 18, 20, 21, 18, 1)]), recipe)
    with pytest.raises(ValueError, match="cohort|Cohort"):
        prepare_frame(_source([("negative", 19, 18, 20, 19, 1)]), recipe)

    with pytest.raises(ValueError, match="distinct"):
        parse_recipe({**document, "cohort_on_col": "decision_on"})

    legacy = parse_recipe({key: value for key, value in document.items() if not key.startswith("cohort_")})
    prepared = prepare_frame(development.drop(columns="cohort_on").dropna(subset=["y"]), legacy)
    assert "confirm_same_day" not in final_training(prepared, legacy)["row_id"].tolist()
    # Without a registered Confirmation window, the original deployment boundary remains unchanged.
    unpartitioned = parse_recipe({key: value for key, value in document.items()
                                 if not key.startswith("cohort_") and key != "confirmation_folds"})
    assert "confirm_same_day" in final_training(prepared, unpartitioned)["row_id"].tolist()


@pytest.mark.parametrize("with_confirmation", [True, False])
def test_scoring_uses_labels_strictly_before_the_next_decision(tmp_path, document, development, with_confirmation):
    if not with_confirmation:
        document.pop("confirmation_folds")
    recipe = parse_recipe(document)
    extra = _source([
        ("search_on_boundary", 10, 11, 12 if with_confirmation else 17, 10, 1),
        ("confirm_on_boundary", 15, 16, 17, 15, 1),
    ])
    rows = pd.concat([development, extra], ignore_index=True)
    path = tmp_path / "clock.csv"
    rows.to_csv(path, index=False)
    prepared = prepare_frame(rows, recipe)
    for subset in (_search_development(prepared, recipe), prepare_frame(path, recipe, search_only=True),
                   prepare_frame(rows, recipe, search_only=True)):
        assert "search_on_boundary" not in set(subset.row_id)
        assert "search_same_day" in set(subset.row_id)
        assert subset.outcome_on.max() < recipe.search_label_end
    search, = make_folds(prepared, recipe)
    assert set(search.evaluation.row_id) == {"search_edge", "search_same_day"}
    if with_confirmation:
        confirmation, = make_confirmation_folds(prepared, recipe)
        assert set(confirmation.evaluation.row_id) == {"confirm_edge", "confirm_same_day"}
