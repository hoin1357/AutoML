"""Inspect approved development inputs without fitting a model."""

from datetime import date

from .contract import LabFold, LabSpec, read_rows


SCHEMA_VERSION = "model-lab-development-profile.v1"


def _fold_profile(records: list[dict], fold: LabFold, task: str) -> dict:
    train_end = date.fromisoformat(fold.train_end)
    validation_start = date.fromisoformat(fold.validation_start)
    validation_end = date.fromisoformat(fold.validation_end)

    # Match the worker's label cutoff and inclusive validation origin bounds.
    training = [row for row in records if row["target_on"] <= train_end]
    validation = [row for row in records if validation_start <= row["origin"] <= validation_end]
    pending = sum(row["origin"] <= train_end < row["target_on"] for row in records)
    issues = []
    if len(training) < 2:
        issues.append("fewer_than_two_mature_training_rows")
    if not validation:
        issues.append("no_validation_rows")
    if task == "binary" and training and len({row["target"] for row in training}) == 1:
        issues.append("only_one_training_class")
    if task == "ranking" and validation and not any(row["target"] > 0 for row in validation):
        issues.append("no_positive_validation_targets")

    return {
        "fold_id": fold.fold_id,
        "train_rows": len(training),
        "train_origins": len({row["origin"] for row in training}),
        "unmatured_train_labels": pending,
        "validation_rows": len(validation),
        "validation_origins": len({row["origin"] for row in validation}),
        "issues": issues,
    }


def describe_development(data: bytes, spec: LabSpec | dict) -> dict:
    """Return input coverage and an allowlisted count packet for LLM context."""
    checked = spec if isinstance(spec, LabSpec) else LabSpec.model_validate(spec)
    records = read_rows(data, checked, scope="development")
    origins = {row["origin"] for row in records}

    positive = sum(row["target"] > 0 for row in records)
    zero = sum(row["target"] == 0 for row in records)
    constant_features = [
        feature.column for feature in checked.features
        if all(row[feature.column] == records[0][feature.column] for row in records)
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "development_profile": {
            "development_rows": len(records),
            "development_origins": len(origins),
            "development_positive_targets": positive,
        },
        "first_origin": min(origins).isoformat(),
        "last_origin": max(origins).isoformat(),
        "feature_count": len(checked.features),
        "constant_features": constant_features,
        "target_sign_counts": {"negative": len(records) - zero - positive, "zero": zero, "positive": positive},
        "class_counts": {"0": zero, "1": positive} if checked.task == "binary" else None,
        "folds": [_fold_profile(records, fold, checked.task) for fold in checked.folds],
    }
