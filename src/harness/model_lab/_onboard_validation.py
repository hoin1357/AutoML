"""Preregistered source boundaries and development fold checks for onboarding."""

from datetime import date
import re

from harness._artifact_io import read_artifact_bytes as _file, sha256
from .contract import LabGate
from .rows import MAX_BYTES, MAX_ROWS


def validate_registration(document, spec, holdout_sha256):
    """Match the dataset-independent evaluation criteria before any candidate can fit."""
    if not isinstance(document, dict) or not {
        "task", "folds", "holdout_start", "gate", "baseline_feature", "rule_baselines", "holdout_sha256",
    } <= document.keys():
        raise ValueError("Preregistration lacks required task, period, gate, comparison or holdout evidence.")
    if (not isinstance(holdout_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", holdout_sha256)
            or holdout_sha256 != document["holdout_sha256"]):
        raise ValueError("Preregistration must commit the same sealed holdout digest.")
    locked = ("task", "folds", "holdout_start", "holdout_boundary", "baseline_feature", "rule_baselines")
    if (any(document.get(field) != spec.get(field) for field in locked)
            or LabGate.model_validate(document["gate"]).model_dump(mode="json") != spec["gate"]):
        raise ValueError("The candidate changes preregistered dates, criteria or comparison rules.")
    if "holdout_end" in document:
        end = date.fromisoformat(document["holdout_end"])
        if end.isoformat() != document["holdout_end"] or end < date.fromisoformat(spec["holdout_start"]):
            raise ValueError("Invalid preregistered end of the holdout period.")
    if "holdout_first_origin" in document or spec.get("holdout_boundary") == "target_on":
        start = date.fromisoformat(spec["holdout_start"])
        value = document.get("holdout_first_origin")
        if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
            raise ValueError("Preregister the earliest final forecast origin as an ISO date.")
        origin = date.fromisoformat(value)
        if (spec.get("holdout_boundary") == "target_on" and origin >= start
                or spec.get("holdout_boundary") is None and origin != start):
            raise ValueError("The first forecast origin does not align with the holdout boundary.")
    if "holdout_rows" in document and (type(document["holdout_rows"]) is not int
                                      or not 1 <= document["holdout_rows"] <= MAX_ROWS):
        raise ValueError("Invalid preregistered holdout row count.")
    if "holdout_scoring" in document and (document["holdout_scoring"] != "calendar_month"
                                          or spec["gate"].get("worst_scope") != "fold"):
        raise ValueError("Monthly holdout scoring requires a fold-scoped regression gate.")
    if "trial_budget_per_iteration" in document and (type(document["trial_budget_per_iteration"]) is not int
                                                     or document["trial_budget_per_iteration"] != spec["trials"]):
        raise ValueError("The candidate changes the preregistered trial budget.")
    if "protocol" in document and not isinstance(document["protocol"], dict):
        raise ValueError("Preregister the evaluation protocol as a JSON object.")


def validate_recipe_protocol(document, recipe):
    """Compare operational rule definitions and publication semantics with the preregistration."""
    from .onboard import OnboardFeature
    from .transforms import OutcomeHistory, TemporalFeature

    protocol = document.get("protocol", {})
    if "rule_features" in protocol:
        expected = protocol["rule_features"]
        names = set(recipe.rule_baselines or ()) | ({recipe.baseline_feature} if recipe.baseline_feature else set())
        if not isinstance(expected, dict) or set(expected) != names:
            raise ValueError("Preregister a feature formula for every named comparison rule.")
        actual = {item.column: item for item in (*recipe.features, *(recipe.temporal_features or ())) if item.column in names}
        for name, formula in expected.items():
            if not isinstance(formula, dict) or "column" in formula:
                raise ValueError("Each preregistered comparison rule needs a formula keyed by feature name.")
            fields = {"column": name, **formula}
            if "inputs" in formula:
                fields.setdefault("meaning", "Preregistered comparison rule.")
                model = OnboardFeature
            else:
                model = TemporalFeature
            registered = model.model_validate(fields).model_dump(mode="json", exclude={"meaning"})
            computed = actual[name].model_dump(mode="json", exclude={"meaning"})
            if model is not type(actual[name]) or registered != computed:
                raise ValueError(f"The candidate changes preregistered comparison rule {name}.")
    if "outcome_history" in protocol and OutcomeHistory.model_validate(protocol["outcome_history"]) != recipe.outcome_history:
        raise ValueError("The candidate changes the preregistered outcome publication rules.")


def validate_development_preregistration(document, recipe):
    from .onboard import _lab_spec

    commitment = document.get("holdout_sha256") if isinstance(document, dict) else None
    validate_registration(document, _lab_spec(recipe).model_dump(mode="json"), commitment)
    validate_recipe_protocol(document, recipe)


def source_data(paths, expected=None):
    data = {key: _file(path, limit=MAX_BYTES) for key, path in paths.items()}
    hashes = {key: sha256(value) for key, value in data.items()}
    if expected is not None and hashes != expected:
        raise ValueError("The development raw sources differ from the freeze receipt.")
    return data, hashes


def require_closed_development(rows, registration, recipe):
    first_origin = date.fromisoformat(registration.get("holdout_first_origin", registration["holdout_start"]))
    last_label = max(row["target_on"] for row in rows)
    history = recipe.outcome_history if recipe is not None else None
    if last_label > first_origin or (last_label == first_origin and not (history and history.origin_close_basis)):
        raise ValueError("The last fitted outcome must be published by the first sealed forecast origin.")


def _partitions(rows, spec):
    folds = spec["folds"]
    if not 1 <= len(folds) <= 12:
        raise ValueError("The lab requires a bounded sequence of development folds.")
    holdout = date.fromisoformat(spec["holdout_start"])
    partitions = []
    seen = set()
    last_end = None
    for fold in folds:
        key = fold["fold_id"]
        train_end, start, end = (date.fromisoformat(fold[name]) for name in (
            "train_end", "validation_start", "validation_end",
        ))
        if key in seen or not train_end < start <= end < holdout or (last_end and start <= last_end):
            raise ValueError("Development folds must advance, with disjoint validation windows before holdout.")
        train = [row for row in rows if row["target_on"] <= train_end]
        valid = [row for row in rows if start <= row["origin"] <= end]
        if len(train) < 2 or not valid:
            raise ValueError(f"Fold {key} needs at least two historical rows and observed validation labels.")
        partitions.append((key, train, valid))
        seen.add(key)
        last_end = end
    return partitions
