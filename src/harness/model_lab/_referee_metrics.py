"""Task metrics and training-only comparison rules for the fixed referee."""

import math

import numpy as np
import pandas as pd

from harness.contracts.modeling import ObjectiveSpec

from .components.objectives import (
    METRIC_REGISTRY, PRIMARY_METRIC, _aggregate_folds, _bayes_cost_threshold as bayes_cost_threshold,
    _class_order, _fit_cost_threshold as fit_cost_threshold, _label_indices, _mean, _median,
    _metric_definition, _normalize_predictions as normalize_predictions, _numeric_targets, _prediction_bins, _ratio,
    _score_fold, _score_objective, _validate_metric,
)


WORST_METRIC = {
    task: METRIC_REGISTRY[metric].worst_key(metric, legacy=True)
    for task, metric in PRIMARY_METRIC.items()
}
REGRESSION_SHORTFALL_METRICS = (
    "upper_quartile_mean_shortfall", "upper_quartile_large_shortfall_rate",
    "upper_quartile_large_shortfall_mean",
)
REGRESSION_SHORTFALL_GATES = {
    f"{metric}_gain_min": (f"{metric}_gain", "min") for metric in REGRESSION_SHORTFALL_METRICS
}
SECONDARY_GATES = {
    "regression": {
        "rmse_max": ("rmse", "max"), "max_quantile_abs_bias": ("max_quantile_abs_bias", "max"),
        "max_prediction_bin_abs_bias": ("max_prediction_bin_abs_bias", "max"),
        **REGRESSION_SHORTFALL_GATES,
    },
    "binary": {
        "brier_max": ("brier", "max"), "ece_max": ("ece", "max"), "pr_auc_min": ("pr_auc", "min"),
        "adaptive_ece_max": ("adaptive_ece", "max"), "average_precision_min": ("average_precision", "min"),
    },
    "multiclass": {"macro_f1_min": ("macro_f1", "min"), "min_class_recall": ("min_class_recall", "min")},
    "ranking": {"unit_capture_min": ("unit_capture", "min")},
}


def metric_definition(task_or_objective, metric=None):
    """Resolve metadata by task default, metric ID, or validated objective."""
    if isinstance(task_or_objective, ObjectiveSpec):
        return _metric_definition(task_or_objective.metric_id)
    return _metric_definition(task_or_objective, metric)


def validate_objective(task, objective=None):
    """Validate metric compatibility and normalize its parameters."""
    if objective is not None and not isinstance(objective, ObjectiveSpec):
        objective = ObjectiveSpec.model_validate(objective)
    metric_id, params = _validate_metric(
        task, objective.metric_id if objective else None, objective.params if objective else None,
    )
    return ObjectiveSpec(metric_id=metric_id, params=params)


def objective_for(recipe):
    """Resolve an explicit objective, a legacy gate override, or the task default."""
    def field(name):
        return recipe.get(name) if isinstance(recipe, dict) else getattr(recipe, name, None)

    objective = field("objective_spec")
    if objective is None:
        objective = field("objective")
    gate_metric = field("gate_metric")
    if objective is None and gate_metric is not None:
        objective = ObjectiveSpec(metric_id=gate_metric)
    return validate_objective(field("task"), objective)


def lower_is_better(task_or_objective, metric=None):
    return metric_definition(task_or_objective, metric).lower_is_better


def directed_score(task_or_objective, score, metric=None):
    """Map a valid score to an ascending sort key. Undefined scores sort last."""
    if score is None or not math.isfinite(score):
        return math.inf
    return score if lower_is_better(task_or_objective, metric) else -score


def worst_metric(task_or_objective, metric=None):
    """Use the legacy task key or the selected objective's worst-fold key."""
    if metric is None and isinstance(task_or_objective, str) and task_or_objective in WORST_METRIC:
        return WORST_METRIC[task_or_objective]
    metric_id = metric or getattr(task_or_objective, "metric_id", task_or_objective)
    return metric_definition(task_or_objective, metric).worst_key(metric_id)


def display_metric(task_or_objective, metric=None):
    return metric_definition(task_or_objective, metric).display_name


def prediction_errors(task, y_true, estimates, *, classes=(), origins=None):
    """Return aligned residuals for in-process comparisons across Search candidates."""
    if task == "binary":
        return estimates - _label_indices(y_true, _class_order(task, classes))
    if task == "multiclass":
        labels = _label_indices(y_true, _class_order(task, classes))
        residuals = estimates.copy()
        residuals[np.arange(len(labels)), labels] -= 1.0
        return residuals.ravel()
    observed = _numeric_targets(y_true)
    if task == "ranking":
        # Ranking scores need not be calibrated to relevance or comparable across origins.
        def ranks(values):
            return pd.Series(values).groupby(np.asarray(origins), sort=False).rank(pct=True).to_numpy()

        return ranks(estimates) - ranks(observed)
    return observed - estimates


def score_fold(
    task, y_true, predictions, *, classes=(), threshold=None, miss_cost=1.0,
    false_alarm_cost=1.0, capacity=None, origins=None, row_ids=None, baseline_cost=None, capacity_mask=None,
    regression_large_shortfall_threshold=None, secondary_gates=(), objective=None,
):
    """Score one validation population with the policy selected from its training partition."""
    if objective is not None:
        objective = validate_objective(task, objective)
    return _score_fold(
        task, y_true, predictions, classes=classes, threshold=threshold, miss_cost=miss_cost,
        false_alarm_cost=false_alarm_cost, capacity=capacity, origins=origins, row_ids=row_ids,
        baseline_cost=baseline_cost, regression_large_shortfall_threshold=regression_large_shortfall_threshold,
        secondary_gates=secondary_gates, metric_id=objective.metric_id if objective else None,
        params=objective.params if objective else None, capacity_mask=capacity_mask,
    )


def score_objective(task, objective, y_true, predictions, *, threshold=None, **kwargs):
    """Return the registered selection metric without requiring report handling."""
    objective = validate_objective(task, objective)
    return _score_objective(
        task, objective.model_dump(mode="json"), y_true, predictions, threshold=threshold, **kwargs,
    )


def binary_fold_diagnostics(scores, bayes_threshold):
    """Summarize threshold and probability behavior from a scored binary fold."""
    diagnostics = scores["error_diagnostics"]
    (tn, fp), (fn, tp) = diagnostics["confusion_matrix"]
    count = tn + fp + fn + tp
    return {
        "threshold": scores["threshold"],
        "bayes_threshold": bayes_threshold,
        "alert_rate": _ratio(fp + tp, count),
        "positive_rate": _ratio(fn + tp, count),
        "pr_auc": scores["pr_auc"],
        "roc_auc": scores["roc_auc"],
        "brier": scores["brier"],
        "expected_calibration_error": diagnostics["calibration"]["expected_calibration_error"],
    }


def aggregate_folds(task, fold_scores, *, objective=None):
    """Average development fold scores and retain the worst observed validation result."""
    if objective is not None:
        objective = validate_objective(task, objective)
    return _aggregate_folds(task, fold_scores, metric_id=objective.metric_id if objective else None)


def secondary_gate_metrics(task, folds, configured):
    """Use fold means except for worst tail bias and weakest supported class recall."""
    result = {}
    if "max_prediction_bin_abs_bias" in configured:
        result["max_prediction_bin_abs_bias"] = max(fold["max_prediction_bin_abs_bias"] for fold in folds)
    if "max_quantile_abs_bias" in configured:
        by_fold = [
            [abs(bucket["mean_residual"]) for bucket in fold["error_diagnostics"]["target_quantile_bias"]
             if bucket["interval"] in {"lower_quartile", "upper_quartile"}]
            for fold in folds
        ]
        # If tied or too few targets leave either quartile empty, its error is undefined.
        result["max_quantile_abs_bias"] = max(map(max, by_fold)) if all(len(tails) == 2 for tails in by_fold) else None
    for gate in REGRESSION_SHORTFALL_GATES.keys() & configured.keys():
        metric, _ = REGRESSION_SHORTFALL_GATES[gate]
        gains = [fold.get(metric) for fold in folds]
        result[metric] = _mean(gains) if all(gain is not None for gain in gains) else None
    if "ece_max" in configured:
        result["ece"] = _mean([fold["error_diagnostics"]["calibration"]["expected_calibration_error"] for fold in folds])
    if "pr_auc_min" in configured:
        values = [fold["pr_auc"] for fold in folds]
        result["pr_auc"] = _mean(values) if all(value is not None for value in values) else None
    if "min_class_recall" in configured:
        recalls = [
            item["recall"] for fold in folds
            for item in fold["error_diagnostics"]["classes"] if item["support"]
        ]
        result["min_class_recall"] = min(recalls, default=None)
    return result


def _fit_numeric_rules(task, train, target, group_col, categorical_rule_baselines):
    labels = _numeric_targets(train[target])
    statistics = {"mean": _mean}
    if task == "regression":
        statistics["median"] = _median
    rules = {}
    for name, statistic in statistics.items():
        value = float(statistic(labels))
        rules[f"constant_{name}"] = {"prediction": value}
        if group_col is not None:
            by_group = pd.Series(labels).groupby(train[group_col].reset_index(drop=True)).agg(statistic)
            rules[f"group_{name}"] = {
                "prediction": value, "group_col": group_col, "group_values": [by_group.to_dict()],
            }
    for column in categorical_rule_baselines:
        values = train[column].reset_index(drop=True)
        grouped = pd.Series(labels).groupby(values, observed=True)
        missing = labels[values.isna().to_numpy()]
        for name, statistic in statistics.items():
            fallback = rules[f"constant_{name}"]["prediction"]
            rules[f"category_{name}:{column}"] = {
                "prediction": fallback, "group_col": column, "group_values": [grouped.agg(statistic).to_dict()],
                "missing_prediction": statistic(missing) if len(missing) else fallback,
            }
    if task == "regression" and len(categorical_rule_baselines) > 1:
        # Tuple keys keep distinct category combinations separate, even with embedded delimiters.
        columns = list(categorical_rule_baselines)
        grouped = pd.Series(labels).groupby(
            [train[c].reset_index(drop=True) for c in columns], observed=True, sort=False, dropna=True,
        )
        for name in statistics:
            rules[f"joint_{name}"] = {
                "prediction": rules[f"constant_{name}"]["prediction"],
                "group_columns": columns, "lookup": grouped.agg(name),
            }
    return rules


def _fit_classifier_rules(train, target, classes, group_col, categorical_rule_baselines):
    labels = _label_indices(train[target], classes)
    prior = np.bincount(labels, minlength=len(classes)).astype(float) / len(labels)
    majority = np.eye(len(classes))[prior.argmax()]
    rules = {
        "class_prior": {"prediction": prior},
        "majority_class": {"prediction": majority},
    }
    if group_col is not None:
        group_counts = pd.crosstab(train[group_col].reset_index(drop=True), labels).reindex(columns=range(len(classes)), fill_value=0)
        # One prior observation shrinks small groups and gives unseen groups the global prior.
        rates = (group_counts + prior).div(group_counts.sum(axis=1) + 1, axis=0)
        rules["group_prior"] = {
            "prediction": prior, "group_col": group_col, "group_values": [rates[i].to_dict() for i in rates],
        }
    for column in categorical_rule_baselines:
        codes, values = pd.factorize(train[column], sort=False)
        # The final row represents missing values independently of every observed key.
        codes[codes == -1] = len(values)
        counts = np.zeros((len(values) + 1, len(classes)))
        np.add.at(counts, (codes, labels), 1)
        rates = (counts + prior) / (counts.sum(axis=1, keepdims=True) + 1)
        rules[f"category_prior:{column}"] = {
            "prediction": prior,
            "group_col": column,
            "group_values": [dict(zip(values, rate[:-1], strict=True)) for rate in rates.T],
            "missing_prediction": rates[-1],
        }
    return rules


def fit_baselines(
    task, train_df, target_col, *, classes=(), group_col=None, origin_col=None,
    rule_baselines=(), categorical_rule_baselines=(),
):
    """Fit referee-owned rule states using only the registered training partition."""
    if task not in PRIMARY_METRIC or len(train_df) < 1 or target_col not in train_df:
        raise ValueError("Rule fitting requires a supported task and training targets.")
    if group_col is not None and (group_col == target_col or group_col not in train_df):
        raise ValueError("The rule group column must be a registered non-target column.")
    if any(column in {target_col, origin_col} or column not in train_df for column in categorical_rule_baselines):
        raise ValueError("Categorical rules require registered non-target feature columns.")
    if task in {"regression", "ranking"}:
        rules = _fit_numeric_rules(task, train_df, target_col, group_col, categorical_rule_baselines)
        fallback = rules["constant_mean"]["prediction"]
    else:
        classes = _class_order(task, classes)
        rules = _fit_classifier_rules(train_df, target_col, classes, group_col, categorical_rule_baselines)
        fallback = rules["class_prior"]["prediction"]
        if task == "binary":
            fallback = fallback[1]
    for column in rule_baselines:
        if column in {target_col, origin_col} or column not in train_df:
            raise ValueError("Rule columns must be registered non-target feature columns.")
        rules[f"feature:{column}"] = {"feature_col": column, "prediction": fallback}
    return {name: {"task": task, "classes": classes, **state} for name, state in rules.items()}


def _predict_rule(state, frame):
    value = state["prediction"]
    task = state["task"]
    if "feature_col" in state:
        feature = frame[state["feature_col"]]
        if task != "multiclass":
            return pd.to_numeric(feature, errors="raise").fillna(value).to_numpy(dtype=float)
        classes = state["classes"]
        estimates = np.tile(value, (len(frame), 1))
        present = feature.notna().to_numpy()
        estimates[present] = np.eye(len(classes))[_label_indices(feature[present], classes)]
        return estimates
    if "group_columns" in state:
        keys = pd.MultiIndex.from_frame(frame[state["group_columns"]])
        return state["lookup"].reindex(keys).fillna(value).to_numpy(dtype=float)
    if "group_col" in state:
        group = frame[state["group_col"]]
        estimates = np.column_stack([
            group.map(values).astype(float).fillna(default).to_numpy()
            for values, default in zip(state["group_values"], np.atleast_1d(value), strict=True)
        ])
        if "missing_prediction" in state:
            estimates[group.isna().to_numpy()] = state["missing_prediction"]
        return estimates[:, 0] if estimates.shape[1] == 1 else estimates
    return np.tile(value, (len(frame), 1)) if np.ndim(value) else np.repeat(value, len(frame))


def predict_baselines(states, eval_df):
    """Apply held rule states without fitting or reading evaluation labels."""
    return {
        name: normalize_predictions(state["task"], _predict_rule(state, eval_df), len(eval_df), state["classes"])
        for name, state in states.items()
    }


def build_baselines(
    task, train_df, eval_df, target_col, *, classes=(), group_col=None, origin_col=None,
    rule_baselines=(), categorical_rule_baselines=(),
):
    """Return train and evaluation predictions for pre-registered and simple fitted rules."""
    states = fit_baselines(
        task, train_df, target_col, classes=classes, group_col=group_col,
        origin_col=origin_col, rule_baselines=rule_baselines, categorical_rule_baselines=categorical_rule_baselines,
    )
    training = predict_baselines(states, train_df)
    evaluation = predict_baselines(states, eval_df)
    return {name: (training[name], evaluation[name]) for name in states}
