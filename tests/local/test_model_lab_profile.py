import json

import pytest

from harness.model_lab.contract import LabSpec
from harness.model_lab.profile import SCHEMA_VERSION, describe_development


def _spec(task="regression"):
    ranking = task == "ranking"
    return {
        "service_id": "shops",
        "task_id": "demand",
        "task": task,
        "target": {"entity_id": "product", "property": "future_units"},
        "features": [
            {"column": "recent_units", "entity_id": "product", "property": "recent_units"},
            {"column": "order_limit", "entity_id": "product", "property": "order_limit"},
        ],
        "folds": [
            {"fold_id": "first", "train_end": "2025-01-10", "validation_start": "2025-01-11", "validation_end": "2025-01-20"},
            {"fold_id": "second", "train_end": "2025-01-20", "validation_start": "2025-01-21", "validation_end": "2025-01-30"},
        ],
        "holdout_start": "2025-02-01",
        "families": ["logistic" if task == "binary" else "ridge", "lightgbm"],
        "baseline_feature": "recent_units" if ranking else None,
        "gate": (
            {"mean": 0.7, "worst": 0.6, "min_gain": 0.01, "unit_capture": 0.7, "worst_unit_capture": 0.6}
            if ranking else {"mean": 0.1, "worst": 0.2, "min_gain": 0.01}
        ),
    }


def _csv(*rows):
    header = "row_id,origin,available_on,target_on,target,recent_units,order_limit"
    records = [header]
    for index, (origin, target_on, target) in enumerate(rows):
        records.append(f"private-row-{index},2025-01-{origin:02},2025-01-{origin:02},2025-01-{target_on:02},{target},{1500 + index},2048")
    return ("\n".join(records) + "\n").encode()


def test_development_profile_counts_mature_labels_and_inclusive_validation_origins():
    data = _csv((3, 5, -3516), (5, 10, 0), (9, 12, 3), (11, 25, 4), (20, 21, 0), (20, 28, -9), (21, 22, 7), (30, 31, 6))
    profile = describe_development(data, LabSpec.model_validate(_spec()))

    assert profile["schema_version"] == SCHEMA_VERSION
    assert profile["development_profile"] == {
        "development_rows": 8,
        "development_origins": 7,
        "development_positive_targets": 4,
    }
    assert (profile["first_origin"], profile["last_origin"]) == ("2025-01-03", "2025-01-30")
    assert profile["feature_count"] == 2
    assert profile["constant_features"] == ["order_limit"]
    assert profile["target_sign_counts"] == {"negative": 2, "zero": 2, "positive": 4}
    assert profile["class_counts"] is None
    assert profile["folds"] == [
        {
            "fold_id": "first", "train_rows": 2, "train_origins": 2, "unmatured_train_labels": 1,
            "validation_rows": 3, "validation_origins": 2, "issues": [],
        },
        {
            "fold_id": "second", "train_rows": 3, "train_origins": 3, "unmatured_train_labels": 3,
            "validation_rows": 2, "validation_origins": 2, "issues": [],
        },
    ]
    assert all(value not in json.dumps(profile) for value in ("private-row", "-3516", "1500", "2048"))


def test_binary_profile_reports_class_counts_and_fold_coverage_issues():
    profile = describe_development(_csv((5, 10, 0), (9, 12, 0), (21, 22, 1)), _spec("binary"))

    assert profile["class_counts"] == {"0": 2, "1": 1}
    assert profile["folds"][0]["issues"] == [
        "fewer_than_two_mature_training_rows", "no_validation_rows", "only_one_training_class",
    ]
    assert profile["folds"][1]["issues"] == ["only_one_training_class"]


def test_ranking_profile_flags_validation_origins_without_positive_targets():
    profile = describe_development(_csv((3, 5, 3), (5, 10, 7), (11, 12, 0), (21, 22, 4)), _spec("ranking"))

    assert profile["folds"][0]["issues"] == ["no_positive_validation_targets"]
    assert profile["folds"][1]["issues"] == []


def test_profile_rejects_unlocked_labels_and_unapproved_columns():
    data = _csv((30, 31, 3))
    with pytest.raises(ValueError, match="locked final period"):
        describe_development(data.replace(b"2025-01-31", b"2025-02-01"), _spec())
    with pytest.raises(ValueError, match="registered columns"):
        describe_development(data.replace(b"order_limit\n", b"order_limit,extra\n"), _spec())
