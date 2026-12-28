"""Prototype trusted app tool for bounded, static DEV experiments.

No candidate Python, imports, serialized model, process, callback, file path
or Holdout input is accepted. This is NOT a kitchen backend, a replacement
for its security controls, a final-fit or a qualification/official evaluator.
Offer the supported operations to the model-design role explicitly, rather
than silently using this tool when the ordinary isolated worker fails.
"""
from dataclasses import dataclass
import csv
import hashlib
import io
import math

import numpy as np

from harness.contracts.common import canonical_sha256
from harness import _llm_json

from ._referee_data import Recipe, make_folds, prepare_frame, resolve_classes
from ._referee_metrics import fit_baselines, lower_is_better, objective_for, predict_baselines, score_objective
from .candidates.contracts import DesignAction, PipelineSpec
from .components.estimators import make_standard_estimator
from .declarative_limits import (
    LEGACY_MAX_DATA_BYTES, LEGACY_MAX_ROWS, MAX_COLUMNS, MAX_DATA_BYTES,
    MAX_EXPANDED_CELLS, MAX_FEATURES, MAX_ROWS, validate_csv_bounds,
)

MAX_CLASSES = 16
MAX_FOLDS = 5
MAX_ACTION_BYTES = 8192
_SUPPORTED_METRICS = {
    "regression": {"mae", "rmse"},
    "binary": {"brier", "log_loss"},
    "multiclass": {"accuracy", "balanced_accuracy", "macro_f1", "log_loss"},
}
_BASELINE_RULES = {
    "regression": ("constant_mean", "constant_median"),
    "binary": ("majority_class", "class_prior"),
    "multiclass": ("majority_class", "class_prior"),
}


def baseline_rule_ids(task):
    """Literal reference IDs the app can measure, never a ranked suggestion."""
    return _BASELINE_RULES.get(task, ())

# App-authored capability metadata. It does not change any confirmed research scope.
PRE_DESIGN_CAPABILITY_NOTE = (
    "\napp_tool_capabilities는 이번 프로젝트에서 명시적으로 선택된 개발용 도구의 실제 지원 범위입니다. "
    "고객의 목표·대상·평가 기준·시간 조건·필수 검증 구간을 임의로 바꾸거나 생략하지 마세요. "
    "조건이 이 도구와 맞지 않으면 그 한계를 밝히고, 합의가 필요한 부분만 확인하세요. "
    "비교 기준은 공개된 정확한 규칙 ID를 사용해야 개발 폴드별 실측이 가능하며, 전체 클래스 비율은 그 실측값이 아닙니다. "
    "지원되지 않는 조건을 지원한다고 주장하거나 다른 도구로 자동 전환하지 마세요."
)


def pre_design_capabilities():
    """Facts available before a task/metric or execution recipe has been chosen."""
    return {
        "execution_kind": "trusted_declarative_dev",
        "supported_metrics_by_task": {task: sorted(metrics) for task, metrics in _SUPPORTED_METRICS.items()},
        "baseline_rule_ids_by_task": {task: list(ids) for task, ids in _BASELINE_RULES.items()},
        "registered_search_folds": {"min": 2, "max": MAX_FOLDS},
        "data_limits": {"max_rows": MAX_ROWS, "max_columns": MAX_COLUMNS, "max_features": MAX_FEATURES,
                        "max_classes": MAX_CLASSES, "max_data_bytes": MAX_DATA_BYTES,
                        "legacy_max_rows": LEGACY_MAX_ROWS, "legacy_max_data_bytes": LEGACY_MAX_DATA_BYTES,
                        "max_expanded_cells": MAX_EXPANDED_CELLS},
        "feature_input": "finite numeric or boolean columns; no automatic encoding or imputation",
        "unsupported": ["chronological", "history_policy", "feature_available_on", "slice_specs",
                        "custom_metric_parameters", "multiple_table_materialization"],
        "official_evaluation": False,
    }


@dataclass(frozen=True)
class _Spec:
    estimator_id: str
    objective: str
    features: tuple[str, ...]
    params: dict
    preprocessing: dict | None = None


def _bounded(value, limits):
    kind, low, high = limits
    if type(value) not in kind or not low <= value <= high:
        raise ValueError("Estimator parameter is outside the supported DEV range.")
    return value


def training_objectives(task, estimator_id):
    """Unranked, explicit choices for the static estimator; never infer from the scoring metric."""
    if estimator_id not in ("linear_regularized", "hist_gbdt"):
        return ()
    if task == "regression":
        return ("mse", "mae")
    return ("logloss",) if task in ("binary", "multiclass") else ()


def parameter_limits(task, estimator_id, objective=None):
    """Return exact estimator/loss bounds. Two-argument callers use the legacy bounds."""
    number, integer = (int, float), (int,)
    if objective is not None and objective not in training_objectives(task, estimator_id):
        raise ValueError("Unsupported training objective for this DEV estimator.")
    if estimator_id == "linear_regularized" and task in _SUPPORTED_METRICS:
        if objective == "mae":
            # Median quantile regression uses the trusted factory's fixed solver.
            # Ridge's max_iter/tol are not QuantileRegressor constructor parameters.
            return {"alpha": (number, 0, 10_000)}
        return ({"alpha": (number, 0, 10_000), "tol": (number, 1e-8, .1),
                 "max_iter": (integer, 1, 1000)} if task == "regression"
                else {"C": (number, 1e-4, 10_000), "tol": (number, 1e-8, .1),
                      "max_iter": (integer, 1, 1000)})
    if estimator_id == "hist_gbdt" and task in _SUPPORTED_METRICS:
        return {"max_iter": (integer, 1, 100), "max_depth": (integer, 1, 8),
                "max_leaf_nodes": (integer, 2, 31), "min_samples_leaf": (integer, 1, 256),
                "learning_rate": (number, 1e-4, 1), "l2_regularization": (number, 0, 10_000)}
    raise ValueError("Estimator not supported by this DEV tool.")


def _spec(action_json, recipe, *, feature_transform_version=None):
    if type(action_json) is not bytes or not 0 < len(action_json) <= MAX_ACTION_BYTES:
        raise ValueError("Provide a bounded JSON DesignAction.")
    allowed_fields = {"estimator_id", "objective", "feature_cols", "task", "target_col", "params"}
    if feature_transform_version is not None:
        from .declarative_feature_transform import TRANSFORM_VERSION
        if feature_transform_version != TRANSFORM_VERSION:
            raise ValueError("Unknown static feature execution profile.")
        allowed_fields.add("preprocessing")
    # Reject ambiguous duplicate keys for either profile, including conflicting
    # objective values, before Pydantic can normalize the selected experiment.
    action = DesignAction.model_validate(_llm_json.loads(action_json))
    # Deliberately accept the existing single-experiment syntax, NOT its other
    # code-bearing submission branches or automatic fallback.
    experiment = action.experiment
    if (action.action not in {"screen_candidate", "submit_candidate"} or experiment is None
            or set(experiment) - allowed_fields
            or action.implementation_kind is not None):
        raise ValueError("This DEV tool accepts a single fixed estimator experiment, never candidate source.")
    spec = PipelineSpec.model_validate(experiment)
    task = recipe.task
    if spec.task not in (None, task) or spec.target_col not in (None, recipe.target_col):
        raise ValueError("Experiment cannot override the approved task or target.")
    # The role chooses features, estimator and objective. Missing decisions or
    # unsupported specifications are returned as failures, never replaced.
    if (spec.feature_cols is None or recipe.feature_cols is None
            or len(spec.feature_cols) > MAX_FEATURES or len(set(spec.feature_cols)) != len(spec.feature_cols)
            or not set(spec.feature_cols) <= set(recipe.feature_cols)
            or recipe.target_col in spec.feature_cols
            or any(c in spec.feature_cols for c in (recipe.row_id_col, recipe.group_col, recipe.duplicate_unit_col,
                                                    *recipe.auxiliary_target_cols))):
        raise ValueError("Specify approved numeric features, not labels or identity columns.")
    if spec.objective not in training_objectives(task, spec.estimator_id):
        raise ValueError("Choose the supported training objective explicitly.")
    limits = parameter_limits(task, spec.estimator_id, spec.objective)
    if set(spec.params) - limits.keys():
        raise ValueError("Unsupported estimator parameter; no arbitrary parameter maps accepted.")
    params = {k: _bounded(v, limits[k]) for k, v in spec.params.items()}
    # Bound the trusted factory's ordinary defaults too. Its own defaults for
    # omitted trial parameters are unchanged (100 hist iterations / 31 leaves).
    preprocessing = None
    if feature_transform_version is not None:
        from .declarative_feature_transform import validate_preprocessing
        if recipe.time_columns.intersection(spec.feature_cols):
            raise ValueError("Clock columns cannot enter the static feature transform.")
        # Host selects this profile; only the actual role chooses whether and
        # how the selected raw fields can be used. No default preprocessing.
        preprocessing = validate_preprocessing(experiment.get("preprocessing"), spec.feature_cols,
                                               recipe.column_types)
    return _Spec(spec.estimator_id, spec.objective, tuple(spec.feature_cols), params, preprocessing)


def _development_search(data, recipe):
    # Only accept immutable app-supplied development bytes, not a path or an
    # object with executable behavior. This is not source-custody evidence:
    # the caller must supply the admitted development input exclusively.
    if type(data) is not bytes or not 0 < len(data) <= MAX_DATA_BYTES:
        raise ValueError("Provide bounded CSV development bytes, not file locators or models.")
    if hashlib.sha256(data).hexdigest() in recipe.holdout_digests:
        raise ValueError("An identified Holdout cannot be a DEV experiment input.")
    validate_csv_bounds(data)
    try:
        return prepare_frame(data, recipe, search_only=True, preserve_source_rows=True)
    except Exception:
        # Never forward raw parser exceptions, which could contain observation
        # values, to a model-role tool result.
        raise ValueError("App DEV input validation failed.") from None


def _resolved_dev_search(development_csv, recipe):
    """Derive only the mechanical probability-column order from stock Search.

    Prepare the original recipe's Search *before* resolving labels. Never
    reparse or resplit development with inferred classes: registered classes
    influence CSV typing and a changed split could expose Confirmation.
    """
    try:
        search = _development_search(development_csv, recipe)
    except (UnicodeError, csv.Error):
        raise ValueError("App DEV CSV decoding failed.") from None
    if recipe.task not in {"binary", "multiclass"}:
        return recipe, search, None
    try:
        resolved = resolve_classes(recipe, search)
        count = len(resolved.classes)
        if (not (count == 2 if recipe.task == "binary" else 3 <= count <= MAX_CLASSES)
                or set(search[recipe.target_col].tolist()) != set(resolved.classes)):
            raise ValueError("Unsupported Search class population.")
    except Exception:
        raise ValueError("App DEV Search class order could not be resolved.") from None
    receipt = {"source": "registered" if recipe.classes else "search_only",
               "classes": list(resolved.classes), "search_rows": len(search),
               "development_sha256": hashlib.sha256(development_csv).hexdigest()}
    return resolved, search, receipt


def resolve_declarative_class_order(development_csv, recipe):
    """Private host metadata receipt; raw inferred labels are not a role payload."""
    if (recipe.task not in {"binary", "multiclass"} or recipe.chronological
            or recipe.split_mode not in {"kfold", "stratified_kfold", "group_kfold"}):
        raise ValueError("Class order is available for static classification Search only.")
    return _resolved_dev_search(development_csv, recipe)[2]


def _dev_objective(recipe):
    if (not isinstance(recipe, Recipe) or recipe.task not in _SUPPORTED_METRICS
            or recipe.chronological or recipe.split_mode not in {"kfold", "stratified_kfold", "group_kfold"}
            or not 2 <= recipe.n_splits <= MAX_FOLDS or recipe.history_policy is not None
            or recipe.feature_available_on or recipe.slice_specs):
        raise ValueError("This DEV tool supports only plain static registered Search folds.")
    objective = objective_for(recipe)
    if objective.metric_id not in _SUPPORTED_METRICS[recipe.task] or objective.params:
        raise ValueError("The registered objective is not supported by this DEV tool.")
    return objective


def _search_layout(development_csv, recipe):
    _dev_objective(recipe)
    recipe, search, class_resolution = _resolved_dev_search(development_csv, recipe)
    try:
        folds = make_folds(search, recipe)
    except Exception:
        raise ValueError("App DEV fold construction failed.") from None
    if not 2 <= len(folds) <= MAX_FOLDS:
        raise ValueError("DEV fold budget exceeded.")
    # Private commitment to the exact ordered source-row memberships. Never
    # release these positions or label values to a role.
    fold_digest = canonical_sha256([
        {"fold_id": fold.fold_id, "train": [int(i) for i in fold.train.index],
         "evaluation": [int(i) for i in fold.evaluation.index]} for fold in folds
    ])
    return recipe, search, class_resolution, folds, fold_digest


def resolve_declarative_search_layout(development_csv, recipe):
    """Trusted binding metadata for the exact Search population and folds."""
    _, _, classes, _, folds_sha256 = _search_layout(development_csv, recipe)
    return {"class_resolution": classes, "search_folds_sha256": folds_sha256}


def _numeric(frame, features):
    # The trusted CSV parser may use object/categorical dtypes. Do not impute,
    # encode, invoke object methods supplied by a caller or alter features.
    selected = frame.loc[:, list(features)]
    if any(dtype.kind not in "iufb" for dtype in selected.dtypes):
        raise ValueError("This DEV tool requires finite numerical feature columns.")
    values = selected.to_numpy(dtype=float, copy=True)
    if not np.isfinite(values).all() or np.abs(values).max() > 1e12:
        raise ValueError("Feature values must be finite and within DEV numerical limits.")
    return values


def _raw_feature_rows(csv_bytes, features, source_ids):
    """Project exact requested CSV cells from *admitted* logical row ordinals.

    The caller already preflighted the bounded byte snapshot. Use the same
    logical record convention as the stock Search parser, not physical lines,
    pandas inferred types or a reconstructed dataframe CSV. Never retain
    Confirmation rows or unselected columns (including labels) in the result.
    """
    selected = set(map(int, source_ids))
    result = {}
    with io.TextIOWrapper(io.BytesIO(csv_bytes), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        positions = [header.index(name) for name in features]
        for ordinal, row in enumerate(row for row in reader if row):
            if ordinal in selected:
                result[ordinal] = tuple(row[index] for index in positions)
    if len(result) != len(selected):
        raise ValueError("Static feature rows differ from the admitted source ordinals.")
    return result


def _fit_predict(spec, recipe, train, validation, *, lexical_rows=None):
    if spec.preprocessing is None:
        x_train = _numeric(train, spec.features)
        x_valid = _numeric(validation, spec.features)  # no outcomes supplied to predict
    else:
        from .declarative_feature_transform import (
            MAX_DENSE_CELLS, apply_transform_state, fit_transform_state,
        )
        train_rows = [lexical_rows[int(i)] for i in train.index]
        state = fit_transform_state(spec.preprocessing, list(spec.features), recipe.column_types, train_rows)
        if (len(train) + len(validation)) * state["encoded_width"] > MAX_DENSE_CELLS:
            raise ValueError("Static feature fold exceeds the dense cell bound.")
        x_train = apply_transform_state(state, train_rows)
        x_valid = apply_transform_state(state, [lexical_rows[int(i)] for i in validation.index])
    labels = train[recipe.target_col]
    if recipe.task == "regression":
        y = _numeric(train, (recipe.target_col,))[:, 0]
    else:
        order = {label: index for index, label in enumerate(recipe.classes)}
        y = np.array([order[label] for label in labels], dtype=int)
        if set(y) != set(range(len(recipe.classes))):
            raise ValueError("Every DEV training fold requires every registered class.")
    model = make_standard_estimator(spec.estimator_id, task=recipe.task, objective=spec.objective,
                                    seed=recipe.seed, params=spec.params)
    model.fit(x_train, y)
    if recipe.task == "regression":
        result = model.predict(x_valid)
    else:
        # The factory learns integer class IDs; restore the registered order
        # independent of native estimator ordering or textual class labels.
        positions = [list(model.classes_).index(i) for i in range(len(recipe.classes))]
        result = model.predict_proba(x_valid)[:, positions]
    return result


def _baseline_spec(action_json, recipe):
    if type(action_json) is not bytes or not 0 < len(action_json) <= MAX_ACTION_BYTES:
        raise ValueError("Provide a bounded JSON baseline action.")
    try:
        action = _llm_json.loads(action_json)
    except (ValueError, UnicodeError):
        raise ValueError("Invalid baseline action.") from None
    if (type(action) is not dict or set(action) != {"action", "experiment"}
            or action.get("action") != "measure_baseline" or type(action["experiment"]) is not dict
            or set(action["experiment"]) != {"rule_id"} or type(action["experiment"]["rule_id"]) is not str
            or action["experiment"]["rule_id"] not in baseline_rule_ids(recipe.task)):
        raise ValueError("Select one exact supported DEV comparison rule ID.")
    return action["experiment"]["rule_id"]


def _predict_baseline(rule_id, recipe, fold):
    # Use the established referee rule definitions; only the explicitly
    # selected rule is applied/scored. No feature/group/temporal rule is
    # registered by this action, no strongest-rule ranking is performed.
    if recipe.task != "regression" and set(fold.train[recipe.target_col]) != set(recipe.classes):
        raise ValueError("Every DEV training fold requires every registered class.")
    states = fit_baselines(recipe.task, fold.train[[recipe.target_col]], recipe.target_col,
                           classes=recipe.classes)
    # Constant rules need only an evaluation row count; omit all outcomes
    # and feature values from the prediction call.
    return predict_baselines({rule_id: states[rule_id]}, fold.evaluation.iloc[:, :0])[rule_id]


def _aggregate_measurement(recipe, search, class_resolution, fold_digest, scores, identity):
    objective = objective_for(recipe)
    minimize = lower_is_better(objective)
    return {
        "status": "DEV_SEARCH_MEASURED", "official_evaluation": False,
        "execution_kind": "trusted_declarative_dev", **identity,
        "metric_id": objective.metric_id, "minimize": minimize,
        "fold_count": len(scores), "search_rows": len(search), "search_folds_sha256": fold_digest,
        "mean_score": sum(scores) / len(scores),
        "worst_score": (max if minimize else min)(scores), "fold_scores": scores,
        **({"class_resolution_sha256": canonical_sha256(class_resolution),
            "class_count": len(recipe.classes)} if class_resolution is not None else {}),
    }


def measure_declarative_baseline(action_json: bytes, development_csv: bytes, recipe: Recipe) -> dict:
    """Measure only an explicit constant reference on the same locked Search folds."""
    objective = _dev_objective(recipe)
    rule_id = _baseline_spec(action_json, recipe)
    recipe, search, classes, folds, fold_digest = _search_layout(development_csv, recipe)
    measured = []
    for fold in folds:
        try:
            predictions = _predict_baseline(rule_id, recipe, fold)
            score = score_objective(recipe.task, objective, fold.evaluation[recipe.target_col],
                                    predictions, classes=recipe.classes)
        except Exception:
            raise ValueError("App DEV comparison rule or metric operation failed.") from None
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("The DEV metric could not be calculated.")
        measured.append(float(score))
    return _aggregate_measurement(recipe, search, classes, fold_digest, measured,
                                  {"measurement_kind": "baseline", "rule_id": rule_id})


def measure_declarative_dev(action_json: bytes, development_csv: bytes, recipe: Recipe, *,
                            feature_transform_version=None) -> dict:
    """Run app-owned Search folds with one exact model-role specification.

    Only aggregate validation metrics leave this function. No model bytes,
    row data, predictions, candidate modules, confirmation receipt or final
    evaluation capability is produced. A bounded, host-trusted operation
    does not provide general isolation or hard wall-clock enforcement.
    """
    objective = _dev_objective(recipe)
    spec = _spec(action_json, recipe, feature_transform_version=feature_transform_version)
    # Identical frozen layout and metric used for constant rule comparisons.
    recipe, search, class_resolution, folds, fold_digest = _search_layout(development_csv, recipe)
    lexical = (_raw_feature_rows(development_csv, spec.features, search.index)
               if spec.preprocessing is not None else None)
    measured = []
    for fold in folds:
        try:
            predictions = (_fit_predict(spec, recipe, fold.train, fold.evaluation, lexical_rows=lexical)
                           if lexical is not None else _fit_predict(spec, recipe, fold.train, fold.evaluation))
            score = score_objective(recipe.task, objective, fold.evaluation[recipe.target_col],
                                    predictions, classes=recipe.classes)
        except Exception:
            # A failed operation is not measured and no partial metric is
            # returned. Leave no raw row-level error string in the tool reply.
            raise ValueError("App DEV estimator fit, prediction or metric operation failed.") from None
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("The DEV metric could not be calculated.")
        measured.append(float(score))
    identity = {"estimator_id": spec.estimator_id, "training_objective": spec.objective}
    if spec.preprocessing is not None:
        identity.update(feature_transform_version=feature_transform_version,
                        preprocessing_sha256=canonical_sha256(spec.preprocessing))
    return _aggregate_measurement(recipe, search, class_resolution, fold_digest, measured, identity)
