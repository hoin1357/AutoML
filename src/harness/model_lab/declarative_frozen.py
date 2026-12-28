"""Bounded, inert artifacts for explicitly selected trusted numeric estimators.

The operator-owned app admits one immutable Search training snapshot and an
explicit model-role decision. This module cannot establish that admission or
source custody from hashes alone. It never opens paths, prepares Holdout or
Confirmation inputs, invokes candidate source, deserializes pickle, or grades
an official study. The app judge is a separate caller of the frozen predictor.
"""
from dataclasses import asdict, dataclass
import csv
import hashlib
import io
import math
import re

import numpy as np
from scipy.special import expit, softmax

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from ._referee_data import _classes, parse_recipe, prepare_frame, resolve_classes
from .components.estimators import make_standard_estimator
from ._referee_metrics import objective_for
from .declarative_dev import (
    MAX_ACTION_BYTES, MAX_CLASSES, MAX_FOLDS,
    _SUPPORTED_METRICS, _numeric, _raw_feature_rows, _spec, parameter_limits, training_objectives,
)
from .declarative_limits import MAX_DATA_BYTES, MAX_FEATURES, MAX_ROWS, validate_csv_bounds

MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
MAX_RECIPE_BYTES = 256 * 1024
MAX_TREES = 100
MAX_NODES = 63
MAX_DEPTH = 31
_MAX_MAGNITUDE = 1e15
_PARITY_TOLERANCE = 1e-9
_SCHEMA = "trusted-numeric-model.v1"
TRANSFORMED_MODEL_SCHEMA = "trusted-transformed-numeric-model.v2"
_TRANSFORM_FIELDS = {"transform_state", "transform_sha256", "transform_version", "encoded_width"}
_FIELDS = {"schema_version", "binding", "task", "estimator_id", "objective", "feature_cols",
           "classes", "experiment", "training_rows", "model", "parity_max_error"}


@dataclass(frozen=True)
class FrozenTrainingBinding:
    """The app's private, independently checked source/train/decision authority.

    recipe and experiment use canonical JSON SHA256, class order is the exact
    ordered label list (empty for regression). Engine is referee._engine_digest
    of this build. The caller must independently authenticate decision_sha256
    and prove training_sha256 is the admitted Search-only slice of source.
    """
    source_sha256: str
    training_sha256: str
    recipe_sha256: str
    engine_sha256: str
    experiment_sha256: str
    decision_sha256: str
    class_order_sha256: str

    def __post_init__(self):
        for value in asdict(self).values():
            if type(value) is not str or re.fullmatch(r"[a-f0-9]{64}", value) is None:
                raise ValueError("Frozen training binding requires lowercase SHA-256 digests.")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _current_engine(binding):
    from . import referee
    if type(binding) is not FrozenTrainingBinding or referee._engine_digest() != binding.engine_sha256:
        raise ValueError("Frozen numeric model requires the exact current pinned evaluation engine.")


def _bounded_bytes(raw, limit):
    if type(raw) is not bytes or not 0 < len(raw) <= limit:
        raise ValueError("Expected nonempty bounded immutable bytes.")
    return raw


def _read_csv(raw):
    # Preflight the entire immutable input before constructing the row list.
    # Honor this reader's existing header rules (nonempty, at most 1024
    # characters; a whitespace-only name was not excluded) and strict rows.
    validate_csv_bounds(raw, allow_whitespace_header=True, max_header_chars=1024)
    try:
        with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = next(rows, [])
            records = list(rows)
    except (UnicodeError, csv.Error):
        raise ValueError("Invalid numeric model CSV encoding.") from None
    return header, records


def _finite(value):
    return (type(value) in (int, float) and -_MAX_MAGNITUDE <= value <= _MAX_MAGNITUDE
            and math.isfinite(value))


def _finite_vector(value, count):
    if type(value) is not list or len(value) != count or any(not _finite(v) for v in value):
        raise ValueError("Frozen numeric model contains an invalid vector.")


def _tree(tree, features, *, leaves=31, depth_limit=MAX_DEPTH):
    """Strict compact numeric tree: leaf [value], branch [feature,threshold,left,right]."""
    if type(tree) is not list or not 1 <= len(tree) <= min(MAX_NODES, 2 * leaves - 1):
        raise ValueError("Frozen numeric model has an invalid tree size.")
    for node in tree:
        if type(node) is not list or len(node) not in (1, 4):
            raise ValueError("Frozen numeric model contains an invalid node.")
        if len(node) == 1:
            if not _finite(node[0]):
                raise ValueError("Frozen numeric model contains an invalid leaf.")
        else:
            feature, threshold, left, right = node
            if (type(feature) is not int or not 0 <= feature < features or not _finite(threshold)
                    or type(left) is not int or type(right) is not int or left == right
                    or not 0 <= left < len(tree) or not 0 <= right < len(tree)):
                raise ValueError("Frozen numeric model contains an invalid branch.")
    visited, pending = set(), [(0, 0)]
    while pending:
        index, depth = pending.pop()
        if index in visited or depth > depth_limit:
            raise ValueError("Frozen numeric model contains cyclic, shared or overdeep tree nodes.")
        visited.add(index)
        node = tree[index]
        if len(node) == 4:
            pending.extend(((node[2], depth + 1), (node[3], depth + 1)))
    if len(visited) != len(tree):
        raise ValueError("Frozen numeric model contains unreachable tree nodes.")


def _validate_model(payload, outputs, features):
    model = payload["model"]
    if type(model) is not dict:
        raise ValueError("Frozen numeric model payload is not an object.")
    if payload["estimator_id"] == "linear_regularized":
        if set(model) != {"coef", "intercept"} or type(model["coef"]) is not list or len(model["coef"]) != outputs:
            raise ValueError("Frozen numeric model has invalid linear dimensions.")
        _finite_vector(model["intercept"], outputs)
        for row in model["coef"]:
            _finite_vector(row, features)
    elif payload["estimator_id"] == "hist_gbdt":
        if (set(model) != {"base", "iterations"} or type(model["iterations"]) is not list
                or len(model["iterations"]) != payload["experiment"].get("params", {}).get("max_iter", MAX_TREES)):
            raise ValueError("Frozen numeric model has invalid ensemble dimensions.")
        _finite_vector(model["base"], outputs)
        for iteration in model["iterations"]:
            if type(iteration) is not list or len(iteration) != outputs:
                raise ValueError("Frozen numeric model has an invalid tree count.")
            for tree in iteration:
                params = payload["experiment"].get("params", {})
                _tree(tree, features, leaves=params.get("max_leaf_nodes", 31),
                      depth_limit=params.get("max_depth", MAX_DEPTH))
    else:
        raise ValueError("Unsupported frozen numeric estimator.")


def _validate_payload(payload, binding):
    if type(payload) is not dict:
        raise ValueError("Invalid frozen numeric model manifest.")
    transformed = payload.get("schema_version") == TRANSFORMED_MODEL_SCHEMA
    if (set(payload) != (_FIELDS | _TRANSFORM_FIELDS if transformed else _FIELDS)
            or payload["schema_version"] not in (_SCHEMA, TRANSFORMED_MODEL_SCHEMA)
            or payload["binding"] != asdict(binding) or type(payload["task"]) is not str
            or payload["task"] not in _SUPPORTED_METRICS
            or type(payload["feature_cols"]) is not list or not 1 <= len(payload["feature_cols"]) <= MAX_FEATURES
            or any(type(c) is not str or not c or len(c) > 1024 for c in payload["feature_cols"])
            or len(set(payload["feature_cols"])) != len(payload["feature_cols"])
            or type(payload["training_rows"]) is not int or not 1 <= payload["training_rows"] <= MAX_ROWS
            or not _finite(payload["parity_max_error"]) or not 0 <= payload["parity_max_error"] <= _PARITY_TOLERANCE):
        raise ValueError("Invalid frozen numeric model manifest.")
    task = payload["task"]
    raw_classes = payload["classes"]
    if type(raw_classes) is not list:
        raise ValueError("Frozen class order must be an exact ordered list.")
    classes = _classes(raw_classes, task)
    if (not (len(classes) == 2 if task == "binary" else
             3 <= len(classes) <= MAX_CLASSES if task == "multiclass" else not classes)
            or any(isinstance(v, str) and (not v or len(v) > 1024) for v in classes)
            or canonical_sha256(raw_classes) != binding.class_order_sha256):
        raise ValueError("Frozen numeric model class order differs from its binding.")
    experiment = payload["experiment"]
    if (type(experiment) is not dict or canonical_sha256(experiment) != binding.experiment_sha256
            or payload["estimator_id"] != experiment.get("estimator_id")
            or payload["objective"] != experiment.get("objective")
            or payload["objective"] not in training_objectives(task, payload["estimator_id"])
            or payload["feature_cols"] != experiment.get("feature_cols")):
        raise ValueError("Frozen numeric model differs from the exact chosen experiment.")
    params = experiment.get("params", {})
    limits = parameter_limits(task, payload["estimator_id"], payload["objective"])
    experiment_fields = {"estimator_id", "objective", "feature_cols", "task", "target_col", "params"}
    width = len(payload["feature_cols"])
    if transformed:
        from .declarative_feature_transform import MAX_DENSE_CELLS, TRANSFORM_VERSION, validate_transform_state
        experiment_fields.add("preprocessing")
        if (type(experiment.get("preprocessing")) is not dict
                or experiment["preprocessing"].get("version") != TRANSFORM_VERSION
                or payload["transform_version"] != TRANSFORM_VERSION):
            raise ValueError("Frozen transform lacks the exact chosen feature policy.")
        width = validate_transform_state(payload["transform_state"], expected_spec=experiment["preprocessing"],
                                         expected_feature_cols=payload["feature_cols"])
        if (type(payload["encoded_width"]) is not int or width != payload["encoded_width"]
                or width * payload["training_rows"] > MAX_DENSE_CELLS
                or payload["transform_sha256"] != canonical_sha256(payload["transform_state"])):
            raise ValueError("Frozen transform differs from its committed state or encoded width.")
    if (set(experiment) - experiment_fields
            or experiment.get("task") not in (None, task)
            or type(params) is not dict or set(params) - limits.keys()
            or any(type(value) not in limits[key][0] or not limits[key][1] <= value <= limits[key][2]
                   for key, value in params.items())):
        raise ValueError("Frozen numeric model has invalid experiment parameters.")
    outputs = len(classes) if task == "multiclass" else 1
    _validate_model(payload, outputs, width)


def _load(artifact, expected_sha256, binding):
    _current_engine(binding)
    _bounded_bytes(artifact, MAX_ARTIFACT_BYTES)
    if _sha(artifact) != expected_sha256:
        raise ValueError("Frozen numeric artifact digest differs from its manifest.")
    payload = _llm_json.loads(artifact)
    _validate_payload(payload, binding)
    return payload


def _predict(payload, X):
    model = payload["model"]
    if payload["estimator_id"] == "linear_regularized":
        raw = X @ np.asarray(model["coef"], dtype=float).T + np.asarray(model["intercept"], dtype=float)
    else:
        raw = np.tile(np.asarray(model["base"], dtype=float), (len(X), 1))
        for iteration in model["iterations"]:
            for output, tree in enumerate(iteration):
                # All trees are validated before any prediction. A bounded
                # path walk processes every row exactly once at each branch.
                pending = [(0, np.arange(len(X)))]
                while pending:
                    index, positions = pending.pop()
                    if not len(positions):
                        continue
                    node = tree[index]
                    if len(node) == 1:
                        raw[positions, output] += node[0]
                    else:
                        feature, threshold, left, right = node
                        low = X[positions, feature] <= threshold
                        pending.extend(((left, positions[low]), (right, positions[~low])))
    if not np.isfinite(raw).all():
        raise ValueError("Frozen numeric model produced non-finite estimates.")
    if payload["task"] == "regression":
        return raw[:, 0]
    if payload["task"] == "binary":
        return expit(raw[:, 0])
    return softmax(raw, axis=1)


def _export(model, spec, task):
    if spec.estimator_id == "linear_regularized":
        return {"coef": np.atleast_2d(model.coef_).tolist(),
                "intercept": np.atleast_1d(model.intercept_).tolist()}
    iterations = []
    for iteration in model._predictors:
        trees = []
        for tree in iteration:
            rows = tree.nodes
            if rows["is_categorical"].any():
                raise ValueError("Categorical trees are not supported by the frozen numeric artifact.")
            trees.append([[float(n["value"])] if n["is_leaf"] else
                          [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"])]
                          for n in rows])
        iterations.append(trees)
    return {"base": model._baseline_prediction.reshape(-1).tolist(), "iterations": iterations}


def fit_frozen(action_json: bytes, training_csv: bytes, recipe_json: bytes, binding: FrozenTrainingBinding, *,
               feature_transform_version=None) -> bytes:
    """Fit and freeze a selected trusted estimator on admitted Search rows only.

    Caller supplies the exact pre-separated training CSV, never full
    development or evaluation inputs. No second partition/confirmation/open
    is performed. This prototype retains a single Search-trained model (no
    post-Confirmation refit) and cannot decide deployment or official scoring.
    """
    _current_engine(binding)
    _bounded_bytes(action_json, MAX_ACTION_BYTES)
    _bounded_bytes(recipe_json, MAX_RECIPE_BYTES)
    _bounded_bytes(training_csv, MAX_DATA_BYTES)
    document = _llm_json.loads(recipe_json)
    recipe = parse_recipe(document)
    action = _llm_json.loads(action_json)
    if type(action) is not dict:
        raise ValueError("Expected an exact selected experiment object.")
    experiment = action.get("experiment")
    if (canonical_sha256(document) != binding.recipe_sha256
            or canonical_sha256(experiment) != binding.experiment_sha256
            or _sha(training_csv) != binding.training_sha256
            or binding.training_sha256 == binding.source_sha256
            or {binding.training_sha256, binding.source_sha256}.intersection(recipe.holdout_digests)):
        raise ValueError("Frozen training inputs differ from their admitted binding.")
    objective = objective_for(recipe)
    if (recipe.task not in _SUPPORTED_METRICS or objective.metric_id not in _SUPPORTED_METRICS[recipe.task]
            or objective.params or not 2 <= recipe.n_splits <= MAX_FOLDS
            or recipe.chronological or recipe.feature_available_on
            or recipe.history_policy is not None or recipe.slice_specs or recipe.confirmation_fraction is None
            or recipe.final_fit_scope not in {"development_excluding_confirmation", "search_only"}):
        raise ValueError("This frozen numeric tool requires a static Search-only final fit contract.")
    spec = _spec(action_json, recipe, feature_transform_version=feature_transform_version)
    if spec.preprocessing is not None:
        validate_csv_bounds(training_csv)
    else:
        _read_csv(training_csv)
    # The registered partition was prepared before the final fit. Do not
    # call search_only=True here: that would partition its Search rows again.
    try:
        frame = prepare_frame(training_csv, recipe)
        resolved = resolve_classes(recipe, frame)
        if canonical_sha256(list(resolved.classes)) != binding.class_order_sha256:
            raise ValueError("Class order differs from approved Search resolution.")
        transform_fields = {}
        if spec.preprocessing is None:
            X = _numeric(frame, spec.features)
        else:
            from .declarative_feature_transform import apply_transform_state, fit_transform_state
            lexical = _raw_feature_rows(training_csv, spec.features, frame.index)
            rows = [lexical[int(i)] for i in frame.index]
            state = fit_transform_state(spec.preprocessing, list(spec.features), recipe.column_types, rows)
            X = apply_transform_state(state, rows)
            transform_fields = {"transform_state": state, "transform_sha256": canonical_sha256(state),
                                "transform_version": feature_transform_version, "encoded_width": X.shape[1]}
        if recipe.task == "regression":
            y = _numeric(frame, (recipe.target_col,))[:, 0]
        else:
            order = {label: i for i, label in enumerate(resolved.classes)}
            y = np.asarray([order[label] for label in frame[recipe.target_col]], dtype=int)
            if len(order) > MAX_CLASSES or set(y) != set(range(len(order))):
                raise ValueError("Training must contain every resolved class.")
        model = make_standard_estimator(spec.estimator_id, task=recipe.task, objective=spec.objective,
                                        seed=recipe.seed, params=spec.params)
        model.fit(X, y)
        if recipe.task != "regression" and list(model.classes_) != list(range(len(resolved.classes))):
            raise ValueError("Unexpected fitted class order.")
        payload = {"schema_version": TRANSFORMED_MODEL_SCHEMA if transform_fields else _SCHEMA,
                   **transform_fields, "binding": asdict(binding), "task": recipe.task,
                   "estimator_id": spec.estimator_id, "objective": spec.objective, "feature_cols": list(spec.features),
                   "classes": list(resolved.classes), "experiment": experiment,
                   "training_rows": len(frame), "model": _export(model, spec, recipe.task), "parity_max_error": 0.0}
        _validate_payload(payload, binding)
        # Check the exact pure-numeric replay against the native model using
        # only training rows and deterministic range probes, no held inputs.
        probe = np.vstack((X[:128], X[-128:], X.min(axis=0), X.max(axis=0),
                           (X.min(axis=0) + X.max(axis=0)) / 2))
        expected = model.predict(probe) if recipe.task == "regression" else model.predict_proba(probe)
        if recipe.task == "binary":
            expected = expected[:, 1]
        replay = _predict(payload, probe)
        if not np.allclose(expected, replay, atol=_PARITY_TOLERANCE, rtol=_PARITY_TOLERANCE):
            raise ValueError("Frozen numeric replay parity failed.")
        # Report and cap normalized maximum error, avoiding scale-dependent
        # false failures on otherwise accurate large-valued regressions.
        error = float((np.abs(expected - replay) / np.maximum(1, np.abs(expected))).max())
        payload["parity_max_error"] = error
        _validate_payload(payload, binding)
        return _bounded_bytes(json_bytes(payload), MAX_ARTIFACT_BYTES)
    except Exception:
        raise ValueError("Trusted numeric final fit or artifact export failed.") from None


def read_frozen_manifest(artifact: bytes, expected_sha256: str, binding: FrozenTrainingBinding) -> dict:
    """Private verified metadata and class order; no coefficients, raw rows, or scoring authority."""
    payload = _load(artifact, expected_sha256, binding)
    fields = ("schema_version", "task", "estimator_id", "objective", "feature_cols", "classes",
              "training_rows", "parity_max_error", "binding")
    if payload["schema_version"] == TRANSFORMED_MODEL_SCHEMA:
        fields += ("transform_version", "transform_sha256", "encoded_width")
    return {key: payload[key] for key in fields}


def predict_frozen(artifact: bytes, expected_sha256: str, binding: FrozenTrainingBinding, feature_csv: bytes) -> np.ndarray:
    """Strictly label-free prediction from an exact frozen numeric artifact."""
    payload = _load(artifact, expected_sha256, binding)
    header, rows = _read_csv(feature_csv)
    if header != payload["feature_cols"]:
        raise ValueError("Prediction CSV must contain exactly the ordered frozen feature columns, without outcomes.")
    if payload["schema_version"] == TRANSFORMED_MODEL_SCHEMA:
        from .declarative_feature_transform import apply_transform_state
        return _predict(payload, apply_transform_state(payload["transform_state"], rows))
    try:
        X = np.asarray(rows, dtype=float)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Prediction CSV requires finite numeric features.") from None
    if not np.isfinite(X).all() or np.abs(X).max() > 1e12:
        raise ValueError("Prediction CSV values exceed finite numeric limits.")
    return _predict(payload, X)
