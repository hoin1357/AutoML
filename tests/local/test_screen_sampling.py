from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import kitchen, referee
from harness.model_lab.orchestration.context import _compact_experiments, project_quick_screen_feedback


def test_sampling_stays_within_search_training_and_never_limits_official_fit(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    rows = np.arange(750)
    frame = pd.DataFrame({"key": rows, "hint": np.where(rows % 5 == 0, .8, .2), "y": (rows % 5 == 0).astype(int)})
    document = {
        "task": "binary", "target_col": "y", "classes": [0, 1], "n_splits": 3,
        "split_mode": "stratified_kfold", "confirmation_fraction": .2,
        "miss_cost": 2, "false_alarm_cost": 1, "gate_metric": "avg_decision_cost", "holdout_sha256": "a" * 64,
    }
    source = """def fit(train_df, target_col, context):
    return None

def predict(eval_df, model_state, context):
    return eval_df['hint'].to_numpy()
"""
    candidate = tmp_path / "candidate.py"
    candidate.write_text(source, encoding="utf-8")
    fits = []

    def predict(source, model_bytes, batches, target_col, *, timeout):
        return [batch["hint"].to_numpy() for batch, _ in batches]

    def fit(source, train, batches, target_col, context, **kwargs):
        assert all(target_col not in batch for batch, _ in batches)
        fits.append((set(train["key"]), set(batches[0][0]["key"])))
        return kitchen.KitchenBatchResult(predict(source, b"", batches, target_col, timeout=None), b"", 0)

    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", predict)
    recipe, search = referee.prepare_search_development(document, frame)
    fold, = referee.make_folds(search, recipe, fold_id="fold-1")
    with referee.screen_training_limit(100):
        report = referee.quick_screen_candidate(candidate, document, frame, fold_ids=["fold-1", "fold-2"])
        sample, evaluation = fits[0]
        assert sample < set(fold.train["key"])
        assert evaluation == set(fold.evaluation["key"])
        assert len(sample) == 100 and sum(key % 5 == 0 for key in sample) == 20
        for training, held in fits[1:4]:  # Inner threshold calibration.
            assert training.isdisjoint(held) and training | held == sample
        assert report["promotion_eligible"] is False
        assert (report["train_rows"], report["available_train_rows"]) == (200, 800)
        feedback = project_quick_screen_feedback(report, recipe)
        assert feedback["folds"][0]["train_rows"] == 100
        assert feedback["folds"][0]["available_train_rows"] == 400
        assert project_quick_screen_feedback(feedback, recipe, detailed=False)["train_rows"] == 200
        compact, = _compact_experiments([{"quick_screen": feedback}], "quick_screen", None, set())
        assert compact["quick_screen"]["available_train_rows"] == 800
        assert compact["quick_screen"]["folds"][0]["train_rows"] == 100
        fits.clear()
        referee._candidate_fold(source, search, fold, recipe, ("key", "hint"), {"avg_decision_cost": 1.0})
        assert fits[0] == (set(fold.train["key"]), evaluation)
    fits.clear()
    original = referee.quick_screen_candidate(candidate, document, frame, fold_ids=["fold-1", "fold-2"])
    assert "train_rows" not in original and fits[0] == (set(fold.train["key"]), evaluation)
    assert original["baseline_score"] == report["baseline_score"]
    assert "train_rows" not in project_quick_screen_feedback({**report, "train_rows": [1, 2]}, recipe)


@pytest.mark.parametrize("task", ["multiclass", "regression"])
def test_screen_sample_repeats_in_source_order_and_skips_unsafe_cases(task):
    data = pd.DataFrame({"y": np.arange(600) % 3}, index=np.arange(600) * 2)
    recipe = referee.parse_recipe({
        "task": task, "target_col": "y", "split_mode": "kfold", "holdout_sha256": "a" * 64,
        **({"classes": [0, 1, 2]} if task == "multiclass" else {}),
    })
    with referee.screen_training_limit(120):
        sample = referee._screen_training(data, recipe, "")
        assert len(sample) == 120 and sample.index.is_unique and sample.index.is_monotonic_increasing
        assert sample.equals(referee._screen_training(data, recipe, "different candidate"))
        if task == "multiclass":
            assert sample["y"].value_counts().tolist() == [40, 40, 40]
            rare = data.assign(y=np.repeat([0, 1, 2], [300, 296, 4]))
            assert referee._screen_training(rare, recipe, "") is rare
            with referee.screen_training_limit(100_000):
                large = pd.DataFrame({"y": np.arange(300_000) % 3})
                sampled = referee._screen_training(large, recipe, "")
                assert sampled["y"].value_counts().tolist() == [33_334, 33_333, 33_333]
        with referee.screen_training_limit(1):
            assert referee._screen_training(data, recipe, "") is data
        assert referee._screen_training(sample, recipe, "") is sample
        assert referee._screen_training(data, recipe, "model.fit(X, y, sample_weight=w)") is data
        for changes in ({"split_mode": "chronological"}, {"group_col": "customer"}, {"task": "ranking"},
                        {"task": "binary", "capacity": 5}, {"slice_specs": ("limited",)},
                        {"auxiliary_target_cols": ("other",)}):
            assert referee._screen_training(data, replace(recipe, **changes), "") is data
