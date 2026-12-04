"""Portable decision scoring. Inputs are probabilities and labels for the named population only."""

import math
from collections import defaultdict


def policy_for(spec):
    policy = spec.get("decision_policy")
    return (
        {"threshold": None, **policy}
        if policy is not None
        else {"threshold": 0.5, "miss_cost": 1.0, "false_alarm_cost": 1.0}
    )


def alert(probability, cutoff):
    """Use the portable score precision for reproducible ties on different CPU implementations."""
    return round(probability, 12) >= round(cutoff, 12)


def threshold(training, scores, policy):
    fixed = policy["threshold"]
    if fixed is not None:
        return fixed
    # With >=, predictions change only at a distinct observed score or an endpoint.
    # Scan tied probabilities as a block. Equal costs retain the highest cutoff.
    counts = defaultdict(lambda: [0, 0])
    for row, score in zip(training, scores, strict=True):
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("Calibration requires finite training probabilities.")
        counts[round(score, 12)][int(row["target"])] += 1
    missed = sum(positives for _, positives in counts.values())
    false = 0
    best = math.inf
    chosen = 1.0
    for cutoff in sorted({0.0, 1.0, *counts}, reverse=True):
        neg, pos = counts[cutoff]
        false += neg
        missed -= pos
        cost = false * policy["false_alarm_cost"] + missed * policy["miss_cost"]
        if cost < best:
            best, chosen = cost, cutoff
    return chosen


def binary_metrics(population, alerts, baseline_alerts, policy):
    tp = fp = fn = tn = 0
    baseline_error = 0.0
    for row, alert, rule in zip(population, alerts, baseline_alerts, strict=True):
        positive = row["target"] == 1
        tp += int(alert and positive)
        fp += int(alert and not positive)
        fn += int(not alert and positive)
        tn += int(not alert and not positive)
        if rule != positive:
            baseline_error += policy["miss_cost"] if positive else policy["false_alarm_cost"]

    def ratio(a, b):
        return a / b if b else 0.0

    cost = fn * policy["miss_cost"] + fp * policy["false_alarm_cost"]
    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_alarm_rate": ratio(fp, fp + tn),
        "avg_decision_cost": cost / len(population),
        "baseline_decision_cost": baseline_error / len(population),
        "cost_reduction_rate": ratio(baseline_error - cost, baseline_error),
    }


def ranking_metrics(groups, population, capacity):
    empty = [indices for indices in groups if all(population[i]["target"] == 0 for i in indices)]
    return {
        "zero_outcome_origins": len(empty),
        "false_alerts_on_zero_origins": sum(min(capacity, len(g)) for g in empty),
    }
