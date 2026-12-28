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

from ._referee_data import Recipe, make_folds, prepare_frame, resolve_classes
from ._referee_metrics import lower_is_better, objective_for, score_objective
from .candidates.contracts import DesignAction, PipelineSpec
from .components.estimators import make_standard_estimator

MAX_ROWS = 20_000
MAX_COLUMNS = 256
MAX_FEATURES = 64
MAX_CLASSES = 16
MAX_FOLDS = 5
MAX_DATA_BYTES = 16 * 1024 * 1024
MAX_ACTION_BYTES = 8192
_SUPPORTED_METRICS = {
    "regression": {"mae", "rmse"},
    "binary": {"brier", "log_loss"},
    "multiclass": {"accuracy", "balanced_accuracy", "macro_f1", "log_loss"},
}

# App-authored capability metadata. It does not change any confirmed research scope.
PRE_DESIGN_CAPABILITY_NOTE = (
    "\napp_tool_capabilities는 이번 프로젝트에서 명시적으로 선택된 개발용 도구의 실제 지원 범위입니다. "
    "고객의 목표·대상·평가 기준·시간 조건·필수 검증 구간을 임의로 바꾸거나 생략하지 마세요. "
    "조건이 이 도구와 맞지 않으면 그 한계를 밝히고, 합의가 필요한 부분만 확인하세요. "
    "지원되지 않는 조건을 지원한다고 주장하거나 다른 도구로 자동 전환하지 마세요."
)


def pre_design_capabilities():
    """Facts available before a task/metric or execution recipe has been chosen."""
    return {
        "execution_kind": "trusted_declarative_dev",
        "supported_metrics_by_task": {task: sorted(metrics) for task, metrics in _SUPPORTED_METRICS.items()},
        "registered_search_folds": {"min": 2, "max": MAX_FOLDS},
        "data_limits": {"max_rows": MAX_ROWS, "max_columns": MAX_COLUMNS, "max_features": MAX_FEATURES,
                        "max_classes": MAX_CLASSES},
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


def _bounded(value, limits):
    kind, low, high = limits
    if type(value) not in kind or not low <= value <= high:
        raise ValueError("Estimator parameter is outside the supported DEV range.")
    return value


def parameter_limits(task, estimator_id):
    """The same admissible parameter vocabulary used by the evaluator and the role context."""
    number, integer = (int, float), (int,)
    if estimator_id == "linear_regularized" and task in _SUPPORTED_METRICS:
        return ({"alpha": (number, 0, 10_000), "tol": (number, 1e-8, .1),
                 "max_iter": (integer, 1, 1000)} if task == "regression"
                else {"C": (number, 1e-4, 10_000), "tol": (number, 1e-8, .1),
                      "max_iter": (integer, 1, 1000)})
    if estimator_id == "hist_gbdt" and task in _SUPPORTED_METRICS:
        return {"max_iter": (integer, 1, 100), "max_depth": (integer, 1, 8),
                "max_leaf_nodes": (integer, 2, 31), "min_samples_leaf": (integer, 1, 256),
                "learning_rate": (number, 1e-4, 1), "l2_regularization": (number, 0, 10_000)}
    raise ValueError("Estimator not supported by this DEV tool.")


def _spec(action_json, recipe):
    if type(action_json) is not bytes or not 0 < len(action_json) <= MAX_ACTION_BYTES:
        raise ValueError("Provide a bounded JSON DesignAction.")
    action = DesignAction.model_validate_json(action_json)
    # Deliberately accept the existing single-experiment syntax, NOT its other
    # code-bearing submission branches or automatic fallback.
    experiment = action.experiment
    if (action.action not in {"screen_candidate", "submit_candidate"} or experiment is None
            or set(experiment) - {"estimator_id", "objective", "feature_cols", "task", "target_col", "params"}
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
    if spec.objective != ("mse" if task == "regression" else "logloss"):
        raise ValueError("Choose the supported training objective explicitly.")
    limits = parameter_limits(task, spec.estimator_id)
    if set(spec.params) - limits.keys():
        raise ValueError("Unsupported estimator parameter; no arbitrary parameter maps accepted.")
    params = {k: _bounded(v, limits[k]) for k, v in spec.params.items()}
    # Bound the trusted factory's ordinary defaults too. Its own defaults for
    # omitted trial parameters are unchanged (100 hist iterations / 31 leaves).
    return _Spec(spec.estimator_id, spec.objective, tuple(spec.feature_cols), params)


def _development_search(data, recipe):
    # Only accept immutable app-supplied development bytes, not a path or an
    # object with executable behavior. This is not source-custody evidence:
    # the caller must supply the admitted development input exclusively.
    if type(data) is not bytes or not 0 < len(data) <= MAX_DATA_BYTES:
        raise ValueError("Provide bounded CSV development bytes, not file locators or models.")
    if hashlib.sha256(data).hexdigest() in recipe.holdout_digests:
        raise ValueError("An identified Holdout cannot be a DEV experiment input.")
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        if not 0 < len(header) <= MAX_COLUMNS:
            raise ValueError("CSV width exceeds the DEV tool limit.")
        for index, row in enumerate(rows, 1):
            if index > MAX_ROWS or len(row) != len(header) or any(len(v) > 1024 for v in row):
                raise ValueError("CSV dimensions/value width exceed the DEV tool limits.")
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


def _fit_predict(spec, recipe, train, validation):
    x_train = _numeric(train, spec.features)
    x_valid = _numeric(validation, spec.features)  # no outcomes supplied to predict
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


def measure_declarative_dev(action_json: bytes, development_csv: bytes, recipe: Recipe) -> dict:
    """Run app-owned Search folds with one exact model-role specification.

    Only aggregate validation metrics leave this function. No model bytes,
    row data, predictions, candidate modules, confirmation receipt or final
    evaluation capability is produced. A bounded, host-trusted operation
    does not provide general isolation or hard wall-clock enforcement.
    """
    if (not isinstance(recipe, Recipe) or recipe.task not in _SUPPORTED_METRICS
            or recipe.chronological or not 2 <= recipe.n_splits <= MAX_FOLDS
            or recipe.history_policy is not None or recipe.feature_available_on
            or recipe.slice_specs):
        raise ValueError("This DEV tool supports only plain static registered Search folds.")
    objective = objective_for(recipe)
    if objective.metric_id not in _SUPPORTED_METRICS[recipe.task] or objective.params:
        raise ValueError("The registered objective is not supported by this DEV tool.")
    spec = _spec(action_json, recipe)
    recipe, search, class_resolution = _resolved_dev_search(development_csv, recipe)
    try:
        folds = make_folds(search, recipe)
    except Exception:
        raise ValueError("App DEV fold construction failed.") from None
    if not 2 <= len(folds) <= MAX_FOLDS:
        raise ValueError("DEV fold budget exceeded.")
    measured = []
    for fold in folds:
        try:
            predictions = _fit_predict(spec, recipe, fold.train, fold.evaluation)
            score = score_objective(recipe.task, objective, fold.evaluation[recipe.target_col],
                                    predictions, classes=recipe.classes)
        except Exception:
            # A failed operation is not measured and no partial metric is
            # returned. Leave no raw row-level error string in the tool reply.
            raise ValueError("App DEV estimator fit, prediction or metric operation failed.") from None
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("The DEV metric could not be calculated.")
        measured.append(float(score))
    minimize = lower_is_better(objective)
    return {
        "status": "DEV_SEARCH_MEASURED", "official_evaluation": False,
        "execution_kind": "trusted_declarative_dev", "estimator_id": spec.estimator_id,
        "training_objective": spec.objective, "metric_id": objective.metric_id,
        "minimize": minimize, "fold_count": len(measured), "search_rows": len(search),
        "mean_score": sum(measured) / len(measured),
        "worst_score": (max if minimize else min)(measured),
        "fold_scores": measured,
        **({"class_resolution_sha256": canonical_sha256(class_resolution),
            "class_count": len(recipe.classes)} if class_resolution is not None else {}),
    }
