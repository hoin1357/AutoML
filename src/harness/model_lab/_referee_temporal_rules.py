"""Judge-owned chronological baselines over strictly prior outcomes."""

import numpy as np
import pandas as pd


_OPERATIONS = {"lag", "trailing_mean", "same_weekday_mean"}


def parse_temporal_rules(value, *, chronological, task):
    if not isinstance(value, dict):
        raise ValueError("temporal_rule_baselines must map names to rule definitions.")
    if value and (not chronological or task != "regression"):
        raise ValueError("temporal_rule_baselines require chronological regression.")
    rules = {}
    for name, rule in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Temporal rule names must be nonempty strings.")
        if not isinstance(rule, dict) or set(rule) != {"operation", "periods"}:
            raise ValueError("Each temporal rule requires operation and periods.")
        operation, periods = rule["operation"], rule["periods"]
        if not isinstance(operation, str) or operation not in _OPERATIONS:
            raise ValueError("Unsupported temporal rule operation.")
        if type(periods) is not int or not 1 <= periods <= 36500:
            raise ValueError("Temporal rule periods must be an integer from 1 to 36500.")
        rules[name] = {"operation": operation, "periods": periods}
    return rules


def _prediction(eligible, target_col, clock_col, origin_col, origin, rule, fallback):
    if eligible.empty:
        return fallback
    periods = rule["periods"]
    operation = rule["operation"]
    if operation == "lag":
        requested = origin.normalize() - pd.Timedelta(days=periods)
        values = eligible.loc[eligible[clock_col].dt.normalize().eq(requested), target_col]
    elif operation == "same_weekday_mean":
        same_weekday = eligible[origin_col].dt.day_of_week.eq(origin.weekday())
        values = eligible.loc[same_weekday, target_col].tail(periods)
    else:
        values = eligible[target_col].tail(periods)
    return float(values.mean()) if not values.empty else fallback


def predict_temporal_rules(recipe, source, evaluation, *, fallback, strict_history=False):
    """Compare each decision to eligible outcomes within its own series."""
    rules = recipe.temporal_rule_baselines
    if not rules:
        return {}
    output = {f"temporal:{name}": np.full(len(evaluation), fallback, dtype=float) for name in rules}
    origin_col, clock, target = recipe.origin_col, recipe.target_on_col, recipe.target_col
    available = recipe.available_on_col or origin_col
    history = source.loc[source[target].notna()].sort_values(clock, kind="stable")
    decision_groups = {None: np.arange(len(evaluation))}
    history_groups = {None: history}
    if recipe.group_col is not None:
        decision_groups = evaluation.groupby(recipe.group_col, sort=False, observed=True).indices
        history_groups = dict(iter(history.groupby(recipe.group_col, sort=False, observed=True)))

    for group, positions in decision_groups.items():
        series = history_groups.get(group)
        if series is None:
            continue
        for position in positions:
            origin = evaluation[origin_col].iat[position]
            published = (
                series[available].lt(origin) if strict_history or recipe.history_policy == "rolling_observed"
                else series[available].le(origin)
            )
            eligible = series.loc[published & series[origin_col].lt(origin) & series[clock].lt(origin)]
            for name, rule in rules.items():
                output[f"temporal:{name}"][position] = _prediction(
                    eligible, target, clock, origin_col, origin, rule, fallback,
                )
    return output
