"""Task metrics and training-only comparison rules for the fixed referee."""

import math

import numpy as np
import pandas as pd
from sklearn import metrics


PRIMARY_METRIC = {
    "regression": "mae",
    "binary": "brier",
    "multiclass": "log_loss",
    "ranking": "ndcg",
}
WORST_METRIC = {
    "regression": "worst_fold_mae",
    "binary": "worst_fold_brier",
    "multiclass": "worst_fold_log_loss",
    "ranking": "worst_origin_capture",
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


def lower_is_better(task):
    return task != "ranking"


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
    return estimates - observed


def normalize_predictions(task, predictions, row_count, classes=()):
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


def _check_costs(miss_cost, false_alarm_cost):
    if (
        not math.isfinite(miss_cost + false_alarm_cost)
        or min(miss_cost, false_alarm_cost) < 0
        or miss_cost + false_alarm_cost == 0
    ):
        raise ValueError("Binary costs must be finite, nonnegative and not both zero.")


def bayes_cost_threshold(miss_cost, false_alarm_cost):
    """Choose the cost-optimal action cutoff for a calibrated positive probability."""
    _check_costs(miss_cost, false_alarm_cost)
    return false_alarm_cost / (miss_cost + false_alarm_cost)


def fit_cost_threshold(y_train, train_scores, miss_cost=1.0, false_alarm_cost=1.0, positive_class=1):
    """Find the minimum-cost threshold on training scores, preferring fewer alerts on ties."""
    _check_costs(miss_cost, false_alarm_cost)
    scores = normalize_predictions("binary", train_scores, len(y_train))
    labels = np.array([label == positive_class for label in y_train], dtype=bool)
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


def _regression(y_true, estimates, large_shortfall_threshold=None, secondary_gates=()):
    observed = _numeric_targets(y_true)
    with np.errstate(over="ignore"):
        residuals = estimates - observed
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
                "underprediction_rate": float(np.mean(residuals[mask] < 0)),
            })
    scores = {
        "mae": float(np.abs(scaled).mean() * scale),
        "rmse": float(np.sqrt(np.mean(np.square(scaled))) * scale),
        "error_diagnostics": {"mean_residual": float(scaled.mean() * scale), "target_quantile_bias": bias},
    }
    if "max_prediction_bin_abs_bias" in secondary_gates:
        bins = _prediction_bins(estimates, 4)
        scores["max_prediction_bin_abs_bias"] = float(max(abs(_mean(scaled[rows])) for rows in bins) * scale)
    if large_shortfall_threshold is not None:
        present = upper.any()
        large = upper & (residuals < -large_shortfall_threshold)
        large_count = int(large.sum())
        scores["upper_quartile_mean_shortfall"] = (
            float(np.maximum(-scaled[upper], 0).mean() * scale) if present else None
        )
        scores["upper_quartile_large_shortfall_rate"] = (
            float(large_count / upper.sum()) if present else None
        )
        scores["upper_quartile_large_shortfall_mean"] = (
            float((-scaled[large]).mean() * scale) if large_count else (0.0 if present else None)
        )
        scores["error_diagnostics"]["upper_quartile_large_shortfall_count"] = large_count
    return scores


def _binary(y_true, estimates, classes, threshold, miss_cost, false_alarm_cost, baseline_cost, secondary_gates=()):
    _check_costs(miss_cost, false_alarm_cost)
    if threshold is None or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Binary evaluation needs a pre-fitted decision threshold.")
    labels = _label_indices(y_true, _class_order("binary", classes)).astype(bool)
    alerts = estimates >= threshold
    tp = int(np.sum(alerts & labels))
    fp = int(np.sum(alerts & ~labels))
    fn = int(np.sum(~alerts & labels))
    tn = int(np.sum(~alerts & ~labels))
    avg_cost = fn / len(labels) * miss_cost + fp / len(labels) * false_alarm_cost
    roc_auc = pr_auc = None
    if tp + fn and tn + fp:
        roc_auc = float(metrics.roc_auc_score(labels, estimates))
        precision, recall, _ = metrics.precision_recall_curve(labels, estimates)
        pr_auc = float(metrics.auc(recall, precision))
    scores = {
        "brier": float(np.mean(np.square(estimates - labels))),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "threshold": float(threshold),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "avg_decision_cost": float(avg_cost),
        "cost_reduction_rate": (
            None if baseline_cost is None else _ratio(baseline_cost - avg_cost, baseline_cost)
        ),
        "error_diagnostics": {
            "miss_rate": _ratio(fn, fn + tp),
            "false_alarm_rate": _ratio(fp, fp + tn),
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "calibration": _calibration(labels, estimates),
        },
    }
    if "adaptive_ece_max" in secondary_gates:
        bins = _prediction_bins(estimates, min(10, math.isqrt(len(labels))))
        residuals = estimates - labels
        scores["adaptive_ece"] = sum(abs(math.fsum(residuals[rows])) for rows in bins) / len(labels)
    if "average_precision_min" in secondary_gates:
        # With no positive observations, sklearn defines AP as zero and emits a warning.
        scores["average_precision"] = float(metrics.average_precision_score(labels, estimates)) if labels.any() else 0.0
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


def _multiclass(y_true, probabilities, classes):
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
    return {
        "log_loss": float(-np.log(np.clip(actual_probability, np.finfo(float).eps, 1.0)).mean()),
        "macro_f1": float(metrics.f1_score(labels, predicted, labels=range(len(order)), average="macro", zero_division=0)),
        "accuracy": float(np.mean(labels == predicted)),
        "error_diagnostics": {
            "classes": per_class,
            "confusion_matrix": counts.tolist(),
            "top_confusions": confusions[:5],
        },
    }


def _ranking(y_true, scores, capacity, origins, row_ids):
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
    ndcgs, captures, selected_units, ideal_units = [], [], [], []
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
        captures.append(actual / best)
        relative_scale = group_scale / greatest_relevance
        selected_units.append(actual * relative_scale)
        ideal_units.append(best * relative_scale)
    return {
        "ndcg": _mean(ndcgs),
        "unit_capture": _ratio(math.fsum(selected_units), math.fsum(ideal_units)),
        "worst_origin_capture": min(captures, default=0.0),
        "zero_outcome_false_alerts": false_alerts,
        "error_diagnostics": {
            "zero_outcome_origins": zero_origins,
            "positive_outcome_origins": len(ndcgs),
            "zero_outcome_false_alerts": false_alerts,
        },
    }


def score_fold(
    task, y_true, predictions, *, classes=(), threshold=None, miss_cost=1.0,
    false_alarm_cost=1.0, capacity=1, origins=None, row_ids=None, baseline_cost=None,
    regression_large_shortfall_threshold=None, secondary_gates=(),
):
    """Score one validation population with the policy selected from its training partition."""
    estimates = normalize_predictions(task, predictions, len(y_true), classes)
    if task == "regression":
        return _regression(y_true, estimates, regression_large_shortfall_threshold, secondary_gates)
    if task == "binary":
        return _binary(y_true, estimates, classes, threshold, miss_cost, false_alarm_cost, baseline_cost, secondary_gates)
    if task == "multiclass":
        return _multiclass(y_true, estimates, classes)
    return _ranking(y_true, estimates, capacity, origins, row_ids)


def aggregate_folds(task, fold_scores):
    """Average development fold scores and retain the worst observed validation result."""
    folds = list(fold_scores)
    if not folds:
        raise ValueError("At least one validation fold is required.")
    average = {}
    if task == "ranking":
        relevant = [fold for fold in folds if fold["error_diagnostics"]["positive_outcome_origins"]]
        for key in ("ndcg", "unit_capture"):
            average[key] = _mean([fold[key] for fold in relevant])
        average["worst_origin_capture"] = min((fold["worst_origin_capture"] for fold in relevant), default=0.0)
        average["zero_outcome_false_alerts"] = sum(fold["zero_outcome_false_alerts"] for fold in folds)
        return average
    for key in folds[0].keys() - {"error_diagnostics", "threshold"}:
        values = [fold[key] for fold in folds if fold.get(key) is not None]
        average[key] = _mean(values) if values else None
    average[WORST_METRIC[task]] = max(fold[PRIMARY_METRIC[task]] for fold in folds)
    return average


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
