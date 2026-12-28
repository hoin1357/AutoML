"""Frozen target-only baseline, selected by a role and admitted by the app host.

This inert artifact is trained exclusively on the exact admitted Search bytes
used for the frozen candidate. No candidate code, file locator, held labels,
comparison scores, or automatic strongest-rule selection is accepted. The host
must independently authenticate the explicit selection receipt and partition.
"""
from dataclasses import asdict
import math
import re

import numpy as np
import pandas as pd

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from ._referee_data import parse_recipe, prepare_frame, resolve_classes, _classes
from ._referee_metrics import fit_baselines, predict_baselines, objective_for
from .declarative_dev import MAX_DATA_BYTES, MAX_ROWS, MAX_CLASSES, MAX_FOLDS, _SUPPORTED_METRICS
from .declarative_frozen import MAX_RECIPE_BYTES, FrozenTrainingBinding, _current_engine, _read_csv

_SCHEMA = "trusted-target-baseline.v1"
_MAX_BASELINE_BYTES = 64 * 1024
_RULES = {"regression": {"constant_mean", "constant_median"}, "binary": {"majority_class", "class_prior"},
          "multiclass": {"majority_class", "class_prior"}}
TARGET_ONLY_RULES = frozenset().union(*_RULES.values())
_FIELDS = {"schema_version", "binding", "task", "rule_id", "decision_sha256", "training_rows", "classes", "prediction"}


def _choice(rule_id, decision_sha256):
    if (type(rule_id) is not str or rule_id not in TARGET_ONLY_RULES or type(decision_sha256) is not str
            or not re.fullmatch(r"[a-f0-9]{64}", decision_sha256)):
        raise ValueError("An exact supported baseline selection and its admitted decision digest are required.")


def _valid(payload, binding, rule_id, decision_sha256):
    _choice(rule_id, decision_sha256)
    if (type(payload) is not dict or set(payload) != _FIELDS or payload["schema_version"] != _SCHEMA
            or payload["binding"] != asdict(binding) or type(payload["task"]) is not str or payload["task"] not in _RULES
            or payload["rule_id"] != rule_id or rule_id not in _RULES[payload["task"]]
            or payload["decision_sha256"] != decision_sha256
            or type(payload["training_rows"]) is not int or not 1 <= payload["training_rows"] <= MAX_ROWS
            or type(payload["classes"]) is not list):
        raise ValueError("Invalid frozen target-only baseline manifest.")
    task, raw_classes, pred = payload["task"], payload["classes"], payload["prediction"]
    classes = _classes(raw_classes, task)
    if (canonical_sha256(raw_classes) != binding.class_order_sha256
            or not (not classes if task == "regression" else len(classes) == 2 if task == "binary"
                    else 3 <= len(classes) <= MAX_CLASSES)):
        raise ValueError("Baseline class order differs from frozen Search binding.")
    if task == "regression":
        if type(pred) not in (int, float) or abs(pred) > 1e15 or not math.isfinite(pred):
            raise ValueError("Invalid frozen numeric baseline state.")
    elif (type(pred) is not list or len(pred) != len(classes)
            or any(type(x) not in (int, float) or not 0 <= x <= 1 or not math.isfinite(x) for x in pred)
            or not math.isclose(sum(pred), 1.0, rel_tol=0.0, abs_tol=1e-12)
            or (rule_id == "majority_class" and (any(x not in (0, 1) for x in pred) or sum(pred) != 1))
            or (rule_id == "class_prior" and any(x <= 0 for x in pred))):
        raise ValueError("Invalid frozen categorical baseline state.")
    return payload


def _load(artifact, expected_sha256, binding, rule_id, decision_sha256):
    _current_engine(binding)
    if type(artifact) is not bytes or not 0 < len(artifact) <= _MAX_BASELINE_BYTES or sha256(artifact) != expected_sha256:
        raise ValueError("Frozen baseline bytes differ from the admitted artifact digest.")
    return _valid(_llm_json.loads(artifact), binding, rule_id, decision_sha256)


def freeze_target_baseline(rule_id: str, decision_sha256: str, training_csv: bytes, recipe_json: bytes,
                           binding: FrozenTrainingBinding) -> bytes:
    """Fit only the exact requested target-only rule on admitted Search bytes."""
    _choice(rule_id, decision_sha256)
    _current_engine(binding)
    if (type(training_csv) is not bytes or not 0 < len(training_csv) <= MAX_DATA_BYTES
            or type(recipe_json) is not bytes or not 0 < len(recipe_json) <= MAX_RECIPE_BYTES
            or sha256(training_csv) != binding.training_sha256
            or binding.training_sha256 == binding.source_sha256):
        raise ValueError("Baseline must use the exact admitted Search training snapshot.")
    doc = _llm_json.loads(recipe_json)
    recipe = parse_recipe(doc)
    objective = objective_for(recipe)
    if (canonical_sha256(doc) != binding.recipe_sha256 or recipe.task not in _RULES
            or rule_id not in _RULES[recipe.task] or objective.metric_id not in _SUPPORTED_METRICS[recipe.task]
            or objective.params or recipe.chronological or recipe.feature_available_on or recipe.history_policy
            or recipe.slice_specs or recipe.confirmation_fraction is None or not 2 <= recipe.n_splits <= MAX_FOLDS
            or recipe.final_fit_scope not in {"development_excluding_confirmation", "search_only"}
            or {binding.source_sha256, binding.training_sha256}.intersection(recipe.holdout_digests)):
        raise ValueError("Baseline selection or registered static Search recipe differs from its binding.")
    try:
        _, records = _read_csv(training_csv)
        frame = prepare_frame(training_csv, recipe)
        if len(frame) != len(records):
            raise ValueError("Search training rows unexpectedly changed.")
        resolved = resolve_classes(recipe, frame)
        classes = list(resolved.classes)
        if (canonical_sha256(classes) != binding.class_order_sha256
                or (recipe.task != "regression" and set(frame[recipe.target_col]) != set(classes))):
            raise ValueError("Baseline must use the exact frozen Search class vocabulary.")
        # Host chooses by ID, not result. The stock helper builds target-only
        # rule state without scoring/selection; no grouped or feature rules.
        state = fit_baselines(recipe.task, frame[[recipe.target_col]], recipe.target_col,
                              classes=resolved.classes)[rule_id]
        value = state["prediction"]
        prediction = float(value) if recipe.task == "regression" else np.asarray(value, dtype=float).tolist()
        payload = {"schema_version": _SCHEMA, "binding": asdict(binding), "task": recipe.task, "rule_id": rule_id,
                   "decision_sha256": decision_sha256, "training_rows": len(frame), "classes": classes,
                   "prediction": prediction}
        _valid(payload, binding, rule_id, decision_sha256)
        encoded = json_bytes(payload)
        if len(encoded) > _MAX_BASELINE_BYTES:
            raise ValueError("Baseline artifact exceeds its bound.")
        return encoded
    except Exception:
        raise ValueError("Trusted target-only Search baseline freeze failed.") from None


def read_baseline_manifest(artifact: bytes, expected_sha256: str, binding: FrozenTrainingBinding,
                           rule_id: str, decision_sha256: str) -> dict:
    """Verify metadata without returning fitted state or evaluation predictions."""
    payload = _load(artifact, expected_sha256, binding, rule_id, decision_sha256)
    return {key: payload[key] for key in _FIELDS - {"prediction"}}


def predict_target_baseline(artifact: bytes, expected_sha256: str, binding: FrozenTrainingBinding,
                            rule_id: str, decision_sha256: str, row_count: int) -> np.ndarray:
    """Predict only from row count and inert state; no labels/features accepted."""
    if type(row_count) is not int or not 1 <= row_count <= MAX_ROWS:
        raise ValueError("Baseline prediction requires a bounded row count only.")
    payload = _load(artifact, expected_sha256, binding, rule_id, decision_sha256)
    state = {"task": payload["task"], "classes": tuple(payload["classes"]),
             "prediction": (payload["prediction"] if payload["task"] == "regression" else np.asarray(payload["prediction"], dtype=float))}
    return predict_baselines({rule_id: state}, pd.DataFrame(index=range(row_count)))[rule_id]
