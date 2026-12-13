"""Training loss validation and shared evaluation metrics."""

from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from sklearn import metrics


ESTIMATOR_IDS = ('linear_regularized', 'hist_gbdt', 'lightgbm', 'catboost', 'xgboost')
OBJECTIVES = {
    'regression': {
        'linear_regularized': ('mse', 'mae', 'huber', 'quantile'),
        'hist_gbdt': ('mse', 'mae', 'quantile'),
        'lightgbm': ('mse', 'mae', 'huber', 'quantile'),
        'catboost': ('mse', 'mae', 'huber', 'quantile'),
        'xgboost': ('mse', 'mae', 'huber', 'quantile'),
    },
    'binary': {name: ('logloss',) for name in ESTIMATOR_IDS},
    'multiclass': {name: ('logloss',) for name in ESTIMATOR_IDS},
    'ranking': {'lightgbm': ('ranking',), 'catboost': ('ranking',), 'xgboost': ('ranking',)},
}
# Brier is a validation score, not a native training loss in these factories.
DEFAULT_OBJECTIVES = {'regression': 'mse', 'binary': 'logloss', 'multiclass': 'logloss', 'ranking': 'ranking'}
POSTPROCESSORS = ('none', 'residual_mean', 'residual_median', 'cost_quantile', 'clip_bounds',
                  'binary_threshold', 'linear_affine', 'sigmoid', 'isotonic', 'temperature')


def validate_objective(task, estimator_id, objective_id, **params):
    objective_id = objective_id or DEFAULT_OBJECTIVES.get(task)
    if objective_id not in OBJECTIVES.get(task, {}).get(estimator_id, ()):
        raise ValueError(f'Unsupported objective combination: task={task}, estimator={estimator_id}, objective={objective_id}.')
    if objective_id == 'quantile':
        quantile = params.get('quantile', 0.5)
        if not isinstance(quantile, (int, float)) or not 0 < quantile < 1:
            raise ValueError('quantile must be between 0 and 1.')
    if objective_id == 'huber':
        if estimator_id == 'lightgbm':
            if 'delta' in params:
                raise ValueError('LightGBM Huber uses huber_alpha (a residual quantile), not delta.')
            alpha = params.get('huber_alpha', 0.9)
            if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
                raise ValueError('huber_alpha must be between 0 and 1.')
        delta = params.get('delta', 1.35)
        if not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta <= 0:
            raise ValueError('Huber delta must be positive and finite.')
        if estimator_id == 'linear_regularized' and delta < 1:
            raise ValueError('Linear Huber delta must be >= 1.')
    return objective_id


def validate_combination(task, estimator_id, objective_id=None, postprocessor_id=None, *, custom_estimator=False):
    if task not in DEFAULT_OBJECTIVES:
        raise ValueError('Unsupported task.')
    if not custom_estimator:
        validate_objective(task, estimator_id, objective_id)
    mode = postprocessor_id or 'none'
    if mode not in POSTPROCESSORS:
        raise ValueError(f'Unsupported postprocessor: {mode}.')
    allowed = {'regression': set(POSTPROCESSORS) - {'binary_threshold', 'sigmoid', 'isotonic', 'temperature'},
               'binary': {'none', 'binary_threshold', 'clip_bounds', 'sigmoid', 'isotonic', 'temperature'},
               'multiclass': {'none'}, 'ranking': {'none', 'clip_bounds'}}
    if mode not in allowed[task]:
        raise ValueError(f'Unsupported postprocessor {mode} for {task}.')


PRIMARY_METRIC = {
    "regression": "mae",
    "binary": "brier",
    "multiclass": "log_loss",
    "ranking": "ndcg",
}


@dataclass(frozen=True)
class _MetricDefinition:
    tasks: tuple[str, ...]
    lower_is_better: bool
    display_name: str
    scorer: Callable
    params: tuple[str, ...] = ()
    alias: tuple[str, str] | None = None
    unit: str = "ratio"
    score_range: tuple[float, float | None] = (0.0, 1.0)
    legacy_worst_key: str | None = None

    def worst_key(self, metric_id, *, legacy=False):
        if legacy and self.legacy_worst_key:
            return self.legacy_worst_key
        return f"worst_fold_{metric_id}"

    def worst(self, values):
        reduce = max if self.lower_is_better else min
        return reduce(values, default=0.0)


def _metric_definition(task, metric_id=None):
    """Find a metric and verify its task when one is supplied."""
    if metric_id is None:
        metric_id = PRIMARY_METRIC.get(task, task)
        task = None
    try:
        definition = METRIC_REGISTRY[metric_id]
    except (KeyError, TypeError):
        raise ValueError(f"Unsupported metric: {metric_id}.") from None
    if task is not None and task not in definition.tasks:
        raise ValueError(f"Metric {metric_id} is unsupported for task {task}.")
    return definition


def _validate_metric(task, metric_id=None, params=None):
    if metric_id is None:
        if task not in PRIMARY_METRIC:
            raise ValueError(f"Unsupported task: {task}.")
        metric_id = PRIMARY_METRIC[task]
    definition = _metric_definition(task, metric_id)
    if params is not None and not isinstance(params, dict):
        raise ValueError("Objective params must be an object.")
    params = dict(params or {})
    if definition.alias is not None:
        alias, canonical = definition.alias
        if alias in params:
            if canonical in params and params[alias] != params[canonical]:
                raise ValueError(f"{alias} and {canonical} must agree.")
            params[canonical] = params.pop(alias)
    unexpected = params.keys() - set(definition.params)
    if unexpected:
        raise ValueError(f"Unsupported {metric_id} parameters: {', '.join(sorted(unexpected))}.")
    try:
        valid = all(type(value) in (int, float) and math.isfinite(value) for value in params.values())
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Objective parameters must be finite numbers.")
    if metric_id == "asymmetric_cost":
        if params.keys() != {"under_cost", "over_cost"}:
            raise ValueError("asymmetric_cost needs under_cost and over_cost.")
        _check_costs(params["under_cost"], params["over_cost"], "Asymmetric")
    elif metric_id == "pinball":
        if not 0 < params.get("alpha", 0) < 1:
            raise ValueError("pinball needs an alpha between 0 and 1.")
    elif metric_id == "avg_decision_cost" and params:
        if params.keys() != {"miss_cost", "false_alarm_cost"}:
            raise ValueError("avg_decision_cost needs both miss_cost and false_alarm_cost when supplied.")
        _check_costs(params["miss_cost"], params["false_alarm_cost"])
    elif "k" in params and (type(params["k"]) is not int or params["k"] < 1):
        raise ValueError("Ranking k must be a positive integer.")
    return metric_id, params


def _measure(metric_id, *args):
    return METRIC_REGISTRY[metric_id].scorer(*args)


def _class_order(task, classes):
    labels = tuple(label.item() if isinstance(label, np.generic) else label for label in classes)
    if task == "binary" and not labels:
        labels = (0, 1)
    if len(set(labels)) != len(labels) or (task == "binary" and len(labels) != 2):
        raise ValueError("Class labels must be distinct, with exactly two labels for binary scoring.")
    if task == "multiclass" and len(labels) < 3:
        raise ValueError("Multiclass scoring needs at least three registered labels.")
    return labels


def _label_indices(values, classes):
    indices = {label: index for index, label in enumerate(classes)}
    try:
        return np.array([indices[label] for label in values], dtype=int)
    except (KeyError, TypeError):
        raise ValueError("A target is outside the registered class labels.") from None


def _normalize_predictions(task, predictions, row_count, classes=()):
    """Validate candidate outputs in the referee's registered class order."""
    if task not in PRIMARY_METRIC or row_count < 1:
        raise ValueError("Scoring requires a supported task and at least one row.")
    values = np.asarray(predictions, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Predictions must contain only finite numbers.")
    if task in {"binary", "multiclass"}:
        labels = _class_order(task, classes)
        if (values < 0).any() or (values > 1).any():
            raise ValueError("Classification probability scores must be in [0, 1].")
        if values.shape == (row_count, len(labels)):
            if not np.allclose(values.sum(axis=1), 1.0, atol=1e-7, rtol=0.0):
                raise ValueError("Class probabilities must sum to one in every row.")
            return values[:, 1] if task == "binary" else values
        if task == "multiclass":
            raise ValueError("Return one probability column per registered class, in classes order.")
    if values.shape != (row_count,):
        raise ValueError("Return one numeric prediction per evaluation row.")
    return values


def _check_costs(miss_cost, false_alarm_cost, label="Binary"):
    if (
        not math.isfinite(miss_cost + false_alarm_cost)
        or min(miss_cost, false_alarm_cost) < 0
        or miss_cost + false_alarm_cost == 0
    ):
        raise ValueError(f"{label} costs must be finite, nonnegative and not both zero.")


# Keep even a probability of 1 below the cutoff when misses are free.
_NO_ALERT_THRESHOLD = math.nextafter(1.0, math.inf)


def _bayes_cost_threshold(miss_cost, false_alarm_cost):
    """Choose the cost-optimal action cutoff for a calibrated positive probability."""
    _check_costs(miss_cost, false_alarm_cost)
    if miss_cost == 0:
        return _NO_ALERT_THRESHOLD
    return false_alarm_cost / (miss_cost + false_alarm_cost)


def _binary_capacity_mask(scores, capacity, origins=None, row_ids=None):
    """Reserve at most K slots per decision instant, or per batch without a clock."""
    if capacity is None:
        return None
    if type(capacity) is not int or capacity < 1:
        raise ValueError("Binary action capacity must be a positive integer.")
    count = len(scores)
    keys = np.arange(count) if row_ids is None else np.asarray(row_ids, dtype=str)
    if keys.shape != (count,):
        raise ValueError("Row identifiers must match the scored rows.")
    order = np.lexsort((keys, -np.asarray(scores)))
    if origins is None:
        selected = order[:capacity]
    else:
        if len(origins) != count or pd.isna(origins).any():
            raise ValueError("Binary capacity needs an origin on every row.")
        batches = pd.Series(np.asarray(origins)[order])
        selected = order[batches.groupby(batches, sort=False).cumcount().to_numpy() < capacity]
    mask = np.zeros(count, dtype=bool)
    mask[selected] = True
    return mask


def _fit_cost_threshold(y_train, train_scores, miss_cost=1.0, false_alarm_cost=1.0, positive_class=1,
                        *, capacity=None, origins=None, row_ids=None):
    """Find the minimum-cost threshold on training scores, preferring fewer alerts on ties."""
    _check_costs(miss_cost, false_alarm_cost)
    scores = _normalize_predictions("binary", train_scores, len(y_train))
    if miss_cost == 0:
        return _NO_ALERT_THRESHOLD
    labels = np.array([label == positive_class for label in y_train], dtype=bool)
    allowed = _binary_capacity_mask(scores, capacity, origins, row_ids)
    if allowed is not None:
        # Misses outside the capacity limit add the same cost at every threshold.
        scores, labels = scores[allowed], labels[allowed]
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    block_ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    true_positives = np.cumsum(labels)[block_ends]
    false_positives = block_ends + 1 - true_positives
    miss_scale = miss_cost
    false_scale = false_alarm_cost
    if max(miss_cost, false_alarm_cost) > np.finfo(float).max / len(labels):
        miss_scale /= len(labels)
        false_scale /= len(labels)
    costs = (labels.sum() - true_positives) * miss_scale + false_positives * false_scale
    best = int(np.argmin(costs))
    if labels.sum() * miss_scale <= costs[best]:
        return float(np.nextafter(scores[0], np.inf))
    return float(scores[block_ends[best]])


def _binary_threshold(miss_cost, false_alarm_cost, *, classes=(), labels=None, predictions=None,
                      capacity=None, origins=None, row_ids=None):
    """Use independent calibration predictions when available, otherwise the registered costs."""
    if predictions is None:
        return _bayes_cost_threshold(miss_cost, false_alarm_cost)
    positive_class = _class_order("binary", classes)[1]
    return _fit_cost_threshold(labels, predictions, miss_cost, false_alarm_cost, positive_class=positive_class,
                               capacity=capacity, origins=origins, row_ids=row_ids)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def _mean(values):
    count = len(values)
    if not count:
        return 0.0
    try:
        return math.fsum(values) / count
    except OverflowError:
        return math.fsum(value / count for value in values)


def _median(values):
    size = len(values)
    lower, upper = (size - 1) // 2, size // 2
    ordered = np.partition(values, (lower, upper))
    return _mean(ordered[[lower, upper]])


def _numeric_targets(y_true):
    observed = np.asarray(y_true, dtype=float)
    if observed.shape != (len(y_true),) or not np.isfinite(observed).all():
        raise ValueError("Regression and ranking targets must be finite numbers.")
    return observed


def _prediction_bins(estimates, max_bins):
    """Cut near equal row counts, keeping each distinct prediction in one bin."""
    order = np.argsort(estimates, kind="stable")
    ordered = estimates[order]
    boundaries = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    count = min(max_bins, len(boundaries) + 1)
    cuts = []
    start = 0
    for index in range(1, count):
        # Reserve one distinct boundary for each subsequent cut.
        stop = len(boundaries) - (count - index - 1)
        available = boundaries[start:stop]
        desired = index * len(order) / count
        nearest = int(np.argmin(np.abs(available - desired)))
        cuts.append(available[nearest])
        start += nearest + 1
    return np.split(order, cuts)


def _mae(scaled, scale):
    return float(np.abs(scaled).mean() * scale)


def _rmse(scaled, scale):
    return float(np.sqrt(np.mean(np.square(scaled))) * scale)


def _asymmetric_cost(scaled, scale, under_cost, over_cost):
    under = float(np.maximum(scaled, 0.0).mean()) * under_cost
    over = float(np.maximum(-scaled, 0.0).mean()) * over_cost
    cost = (under + over) * float(scale)
    if not math.isfinite(cost):
        raise ValueError("Asymmetric regression cost must be representable as a finite number.")
    return cost


def _pinball(scaled, scale, alpha):
    return _asymmetric_cost(scaled, scale, alpha, 1 - alpha)


def _regression(y_true, estimates, large_shortfall_threshold=None, secondary_gates=(), metric_id=None, params=None):
    observed = _numeric_targets(y_true)
    with np.errstate(over="ignore"):
        residuals = observed - estimates
    scale = np.max(np.abs(residuals))
    if not np.isfinite(scale):
        raise ValueError("Regression residuals must be representable as finite numbers.")
    scaled = residuals / (scale or 1.0)
    bias = []
    ranks = pd.Series(observed).rank(method="average").to_numpy()
    percentiles = (ranks - 0.5) / len(observed)
    lower = percentiles <= 0.25
    upper = percentiles >= 0.75
    for name, mask in (("lower_quartile", lower), ("middle_half", ~(lower | upper)), ("upper_quartile", upper)):
        errors = scaled[mask]
        if errors.size:
            bias.append({
                "interval": name,
                "count": int(errors.size),
                "mae": float(np.abs(errors).mean() * scale),
                "mean_residual": float(errors.mean() * scale),
                "underprediction_rate": float(np.mean(residuals[mask] > 0)),
            })
    scores = {
        "mae": _measure("mae", scaled, scale),
        "rmse": _measure("rmse", scaled, scale),
        "error_diagnostics": {"mean_residual": float(scaled.mean() * scale), "target_quantile_bias": bias},
    }
    if metric_id is not None and metric_id not in scores:
        metric_values = [params[name] for name in METRIC_REGISTRY[metric_id].params]
        scores[metric_id] = _measure(metric_id, scaled, scale, *metric_values)
    if "max_prediction_bin_abs_bias" in secondary_gates:
        bins = _prediction_bins(estimates, 4)
        scores["max_prediction_bin_abs_bias"] = float(max(abs(_mean(scaled[rows])) for rows in bins) * scale)
    if large_shortfall_threshold is not None:
        present = upper.any()
        large = upper & (residuals > large_shortfall_threshold)
        large_count = int(large.sum())
        scores["upper_quartile_mean_shortfall"] = (
            float(np.maximum(scaled[upper], 0).mean() * scale) if present else None
        )
        scores["upper_quartile_large_shortfall_rate"] = (
            float(large_count / upper.sum()) if present else None
        )
        scores["upper_quartile_large_shortfall_mean"] = (
            float(scaled[large].mean() * scale) if large_count else (0.0 if present else None)
        )
        scores["error_diagnostics"]["upper_quartile_large_shortfall_count"] = large_count
    return scores


def _brier(labels, estimates):
    return float(np.mean(np.square(estimates - labels)))


def _log_loss(actual_probability):
    return float(-np.log(np.clip(actual_probability, np.finfo(float).eps, 1.0)).mean())


def _avg_decision_cost(fn, fp, rows, miss_cost, false_alarm_cost):
    return float(fn / rows * miss_cost + fp / rows * false_alarm_cost)


def _pr_auc(labels, estimates):
    """Use average precision so constant predictions score at the positive rate."""
    if not np.any(labels):
        return 0.0
    return float(metrics.average_precision_score(labels, estimates))


def _roc_auc(labels, estimates):
    return float(metrics.roc_auc_score(labels, estimates))


def _f1(tp, fp, fn):
    return _ratio(2 * tp, 2 * tp + fp + fn)


def _binary(y_true, estimates, classes, threshold, miss_cost, false_alarm_cost, baseline_cost, secondary_gates=(),
            metric_id=None, capacity_mask=None):
    _check_costs(miss_cost, false_alarm_cost)
    if threshold is None or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Binary evaluation needs a pre-fitted decision threshold.")
    labels = _label_indices(y_true, _class_order("binary", classes)).astype(bool)
    alerts = estimates >= threshold
    if capacity_mask is not None:
        alerts &= capacity_mask
    tp = int(np.sum(alerts & labels))
    fp = int(np.sum(alerts & ~labels))
    fn = int(np.sum(~alerts & labels))
    tn = int(np.sum(~alerts & ~labels))
    avg_cost = _measure("avg_decision_cost", fn, fp, len(labels), miss_cost, false_alarm_cost)
    pr_auc = _measure("pr_auc", labels, estimates)
    roc_auc = _measure("roc_auc", labels, estimates) if tp + fn and tn + fp else None
    scores = {
        "brier": _measure("brier", labels, estimates),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "threshold": float(threshold),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _measure("f1", tp, fp, fn),
        "avg_decision_cost": avg_cost,
        "cost_reduction_rate": (
            _ratio(baseline_cost - avg_cost, baseline_cost) if baseline_cost else None
        ),
        "error_diagnostics": {
            "miss_rate": _ratio(fn, fn + tp),
            "false_alarm_rate": _ratio(fp, fp + tn),
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "calibration": _calibration(labels, estimates),
        },
    }
    if metric_id == "accuracy":
        scores["accuracy"] = _measure("accuracy", labels, alerts)
    if metric_id == "log_loss":
        scores["log_loss"] = _measure("log_loss", np.where(labels, estimates, 1 - estimates))
    if "adaptive_ece_max" in secondary_gates:
        bins = _prediction_bins(estimates, min(10, math.isqrt(len(labels))))
        residuals = estimates - labels
        scores["adaptive_ece"] = sum(abs(math.fsum(residuals[rows])) for rows in bins) / len(labels)
    if "average_precision_min" in secondary_gates:
        scores["average_precision"] = pr_auc
    return scores


def _calibration(labels, estimates):
    bin_count = 10
    indices = np.minimum((estimates * bin_count).astype(int), bin_count - 1)
    counts = np.bincount(indices, minlength=bin_count)
    predicted = np.bincount(indices, weights=estimates, minlength=bin_count)
    observed = np.bincount(indices, weights=labels, minlength=bin_count)
    return {
        "expected_calibration_error": float(np.abs(predicted - observed).sum() / len(labels)),
        "bins": [
            {
                "lower": index / bin_count,
                "upper": (index + 1) / bin_count,
                "count": int(count),
                "mean_probability": float(predicted[index] / count),
                "observed_rate": float(observed[index] / count),
            }
            for index, count in enumerate(counts) if count
        ],
    }


def _accuracy(labels, predicted):
    return float(np.mean(labels == predicted))


def _macro_f1(labels, predicted, class_count):
    return float(metrics.f1_score(labels, predicted, labels=range(class_count), average="macro", zero_division=0))


def _balanced_accuracy(per_class):
    return _mean([item["recall"] for item in per_class if item["support"]])


def _multiclass(y_true, probabilities, classes, metric_id=None):
    order = _class_order("multiclass", classes)
    labels = _label_indices(y_true, order)
    predicted = probabilities.argmax(axis=1)
    counts = metrics.confusion_matrix(labels, predicted, labels=range(len(order)))
    per_class = []
    confusions = []
    for index, label in enumerate(order):
        supported = counts[index, :].sum()
        predicted_total = counts[:, index].sum()
        correct = counts[index, index]
        per_class.append({
            "class": label,
            "precision": _ratio(correct, predicted_total),
            "recall": _ratio(correct, supported),
            "support": int(supported),
        })
        confusions.extend(
            {"actual": label, "predicted": guess, "count": int(counts[index, column])}
            for column, guess in enumerate(order) if index != column and counts[index, column]
        )
    confusions.sort(key=lambda item: -item["count"])
    actual_probability = probabilities[np.arange(len(labels)), labels]
    scores = {
        "log_loss": _measure("log_loss", actual_probability),
        "macro_f1": _measure("macro_f1", labels, predicted, len(order)),
        "accuracy": _measure("accuracy", labels, predicted),
        "error_diagnostics": {
            "classes": per_class,
            "confusion_matrix": counts.tolist(),
            "top_confusions": confusions[:5],
        },
    }
    if metric_id == "balanced_accuracy":
        scores["balanced_accuracy"] = _measure("balanced_accuracy", per_class)
    return scores


def _ranking(y_true, scores, capacity, origins, row_ids, metric_id=None):
    observed = _numeric_targets(y_true)
    if type(capacity) is not int or capacity < 1 or (observed < 0).any():
        raise ValueError("Ranking needs positive integer capacity and nonnegative targets.")
    if origins is None or len(origins) != len(observed) or pd.isna(origins).any():
        raise ValueError("Ranking needs a decision origin or query group on every row.")
    keys = list(range(len(observed))) if row_ids is None else list(map(str, row_ids))
    if len(keys) != len(observed) or len(set(keys)) != len(keys):
        raise ValueError("Ranking row identifiers must be distinct within a scored fold.")
    positions = pd.Series(np.arange(len(observed)))
    groups = positions.groupby(list(origins), sort=False).indices
    ndcgs, hits, captures, selected_units, ideal_units = [], [], [], [], []
    zero_origins = false_alerts = 0
    greatest_relevance = observed.max()
    for indices in groups.values():
        selected = sorted(indices, key=lambda index: (-scores[index], keys[index]))[:capacity]
        ideal = sorted(indices, key=lambda index: (-observed[index], keys[index]))[:capacity]
        group_scale = observed[ideal[0]]
        if group_scale == 0:
            zero_origins += 1
            false_alerts += len(selected)
            continue
        discount = np.log2(np.arange(2, len(selected) + 2))
        selected_values = observed[selected] / group_scale
        ideal_values = observed[ideal] / group_scale
        ndcgs.append(float(np.sum(selected_values / discount) / np.sum(ideal_values / discount)))
        actual, best = float(selected_values.sum()), float(ideal_values.sum())
        hits.append(bool((observed[selected] > 0).any()))
        captures.append(actual / best)
        relative_scale = group_scale / greatest_relevance
        selected_units.append(actual * relative_scale)
        ideal_units.append(best * relative_scale)
    result = {
        "ndcg": _measure("ndcg", ndcgs),
        "unit_capture": _ratio(math.fsum(selected_units), math.fsum(ideal_units)),
        "worst_origin_capture": min(captures, default=0.0),
        "zero_outcome_false_alerts": false_alerts,
        "error_diagnostics": {
            "zero_outcome_origins": zero_origins,
            "positive_outcome_origins": len(ndcgs),
            "zero_outcome_false_alerts": false_alerts,
        },
    }
    if metric_id == "hit_rate_at_k":
        result["hit_rate_at_k"] = _measure("hit_rate_at_k", hits)
    return result


METRIC_REGISTRY = {
    "mae": _MetricDefinition(("regression",), True, "MAE", _mae, unit="target", score_range=(0.0, None)),
    "rmse": _MetricDefinition(("regression",), True, "RMSE", _rmse, unit="target", score_range=(0.0, None)),
    "asymmetric_cost": _MetricDefinition(
        ("regression",), True, "Asymmetric cost", _asymmetric_cost, ("under_cost", "over_cost"),
        unit="cost_per_row", score_range=(0.0, None),
    ),
    "pinball": _MetricDefinition(
        ("regression",), True, "Pinball loss", _pinball, ("alpha",), ("quantile", "alpha"),
        unit="target", score_range=(0.0, None),
    ),
    "brier": _MetricDefinition(("binary",), True, "Brier score", _brier, unit="squared_probability"),
    "log_loss": _MetricDefinition(
        ("binary", "multiclass"), True, "Log loss", _log_loss, unit="nats", score_range=(0.0, None),
    ),
    "avg_decision_cost": _MetricDefinition(
        ("binary",), True, "Average decision cost", _avg_decision_cost, ("miss_cost", "false_alarm_cost"),
        unit="cost_per_row", score_range=(0.0, None),
    ),
    "pr_auc": _MetricDefinition(("binary",), False, "PR AUC", _pr_auc),
    "roc_auc": _MetricDefinition(("binary",), False, "ROC AUC", _roc_auc),
    "f1": _MetricDefinition(("binary",), False, "F1", _f1),
    "accuracy": _MetricDefinition(("binary", "multiclass"), False, "Overall accuracy", _accuracy),
    "macro_f1": _MetricDefinition(("multiclass",), False, "Macro F1", _macro_f1),
    "balanced_accuracy": _MetricDefinition(("multiclass",), False, "Balanced accuracy", _balanced_accuracy),
    "ndcg": _MetricDefinition(
        ("ranking",), False, "NDCG", _mean, ("k",), ("capacity", "k"), legacy_worst_key="worst_origin_capture",
    ),
    "hit_rate_at_k": _MetricDefinition(("ranking",), False, "Hit rate at K", _mean, ("k",), ("capacity", "k")),
}


def _score_fold(
    task, y_true, predictions, *, classes=(), threshold=None, miss_cost=1.0,
    false_alarm_cost=1.0, capacity=None, origins=None, row_ids=None, baseline_cost=None, capacity_mask=None,
    regression_large_shortfall_threshold=None, secondary_gates=(), metric_id=None, params=None,
):
    """Score one validation population with the policy selected from its training partition."""
    params = params or {}
    miss_cost = params.get("miss_cost", miss_cost)
    false_alarm_cost = params.get("false_alarm_cost", false_alarm_cost)
    capacity = params.get("k", capacity)
    estimates = _normalize_predictions(task, predictions, len(y_true), classes)
    if task == "regression":
        return _regression(y_true, estimates, regression_large_shortfall_threshold, secondary_gates, metric_id, params)
    if task == "binary":
        if capacity_mask is None:
            capacity_mask = _binary_capacity_mask(estimates, capacity, origins, row_ids)
        return _binary(y_true, estimates, classes, threshold, miss_cost, false_alarm_cost, baseline_cost,
                       secondary_gates, metric_id, capacity_mask)
    if task == "multiclass":
        return _multiclass(y_true, estimates, classes, metric_id)
    return _ranking(y_true, estimates, 1 if capacity is None else capacity, origins, row_ids, metric_id)


def _score_objective(task, objective, y_true, predictions, *, threshold=None, **kwargs):
    """Score a worker's inner validation rows with the shared metric implementation."""
    if objective is None:
        objective = {"metric_id": PRIMARY_METRIC.get(task)}
    if (not isinstance(objective, dict) or not isinstance(objective.get("metric_id"), str)
            or objective.keys() - {"metric_id", "params"}):
        raise ValueError("Provide an objective object with metric_id and optional params.")
    metric_id, params = _validate_metric(task, objective.get("metric_id"), objective.get("params"))
    if task == "binary" and threshold is None:
        threshold = _binary_threshold(
            params.get("miss_cost", kwargs.get("miss_cost", 1.0)),
            params.get("false_alarm_cost", kwargs.get("false_alarm_cost", 1.0)),
        )
    return _score_fold(
        task, y_true, predictions, metric_id=metric_id, params=params, threshold=threshold, **kwargs,
    )[metric_id]


def _aggregate_folds(task, fold_scores, *, metric_id=None):
    """Average validation folds equally and retain the worst observed score."""
    folds = list(fold_scores)
    if not folds:
        raise ValueError("At least one validation fold is required.")
    average = {}
    if task == "ranking":
        relevant = [fold for fold in folds if fold["error_diagnostics"]["positive_outcome_origins"]]
        for key in ("ndcg", "unit_capture", "hit_rate_at_k"):
            if key in folds[0]:
                average[key] = _mean([fold[key] for fold in relevant])
        average["worst_origin_capture"] = min((fold["worst_origin_capture"] for fold in relevant), default=0.0)
        average["zero_outcome_false_alerts"] = sum(fold["zero_outcome_false_alerts"] for fold in folds)
        primary_folds = relevant
    else:
        for key in folds[0].keys() - {"error_diagnostics", "threshold"}:
            values = [fold[key] for fold in folds if fold.get(key) is not None]
            average[key] = _mean(values) if values else None
        primary = PRIMARY_METRIC[task]
        definition = _metric_definition(primary)
        average[definition.worst_key(primary, legacy=True)] = definition.worst(fold[primary] for fold in folds)
        primary_folds = folds
    if metric_id is not None:
        definition = _metric_definition(task, metric_id)
        values = [fold.get(metric_id) for fold in primary_folds]
        complete = all(value is not None and math.isfinite(value) for value in values)
        average[metric_id] = _mean(values) if complete else None
        average[definition.worst_key(metric_id)] = definition.worst(values) if complete else None
    return average
