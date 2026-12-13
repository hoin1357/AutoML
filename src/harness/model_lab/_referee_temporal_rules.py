"""Judge-owned chronological baselines over strictly prior outcomes."""

import numpy as np
import pandas as pd


_LAG_UNITS = {"lag": "D", "month_lag": "M"}
_OPERATIONS = {*_LAG_UNITS, "trailing_mean", "same_weekday_mean"}


def _buckets(clock, operation):
    """Calendar periods prevent month ends and leap days from drifting."""
    return clock.tz_localize(None).to_period(_LAG_UNITS[operation])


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
    if operation in _LAG_UNITS:
        requested = _buckets(origin, operation) - periods
        keys = _buckets(pd.DatetimeIndex(eligible[clock_col]), operation)
        values = eligible.loc[keys == requested, target_col]
    elif operation == "same_weekday_mean":
        same_weekday = eligible[origin_col].dt.day_of_week.eq(origin.weekday())
        values = eligible.loc[same_weekday, target_col].tail(periods)
    else:
        values = eligible[target_col].tail(periods)
    return float(values.mean()) if not values.empty else fallback


def _ordered_predictions(recipe, series, decisions, positions, output, strict):
    """In a time-ordered series each decision can see one prefix of history."""
    origins = pd.DatetimeIndex(series[recipe.origin_col])
    settled = pd.DatetimeIndex(series[recipe.target_on_col])
    stop = np.minimum(origins.searchsorted(decisions), settled.searchsorted(decisions))
    if recipe.available_on_col:
        published = pd.DatetimeIndex(series[recipe.available_on_col])
        stop = np.minimum(stop, published.searchsorted(decisions, side="left" if strict else "right"))
    values = series[recipe.target_col].to_numpy(dtype=float)
    calendar = {}
    for operation in {rule["operation"] for rule in recipe.temporal_rule_baselines.values()} & _LAG_UNITS.keys():
        keys = _buckets(settled, operation)
        means = values
        if keys.has_duplicates:
            # Average only the published prefix of each calendar period.
            grouped = pd.Series(values).groupby(keys, sort=False)
            means = (grouped.cumsum() / (grouped.cumcount() + 1)).to_numpy()
        calendar[operation] = (keys, means, _buckets(decisions, operation))
    for name, rule in recipe.temporal_rule_baselines.items():
        prediction = output[f"temporal:{name}"]
        operation, periods = rule["operation"], rule["periods"]
        if operation in calendar:
            keys, means, origins_in_periods = calendar[operation]
            requested = origins_in_periods - periods
            last = np.minimum(stop, keys.searchsorted(requested, side="right")) - 1
            found = (last >= 0) & (keys[last] == requested)
            prediction[positions[found]] = means[last[found]]
        elif operation == "trailing_mean":
            means = pd.Series(values).rolling(periods, min_periods=1).mean().to_numpy()
            found = stop > 0
            prediction[positions[found]] = means[stop[found] - 1]
        else:
            weekdays = origins.day_of_week
            for day in decisions.day_of_week.unique():
                rows = np.flatnonzero(weekdays == day)
                selected = decisions.day_of_week == day
                end = rows.searchsorted(stop[selected])
                means = pd.Series(values[rows]).rolling(periods, min_periods=1).mean().to_numpy()
                prediction[positions[selected][end > 0]] = means[end[end > 0] - 1]


def predict_temporal_rules(recipe, source, evaluation, *, fallback, strict_history=False):
    """Compare each decision to eligible outcomes within its own series."""
    rules = recipe.temporal_rule_baselines
    if not rules:
        return {}
    output = {f"temporal:{name}": np.full(len(evaluation), fallback, dtype=float) for name in rules}
    origin_col, clock, target = recipe.origin_col, recipe.target_on_col, recipe.target_col
    available = recipe.available_on_col or origin_col
    strict = strict_history or recipe.history_policy == "rolling_observed"
    columns = list(dict.fromkeys(c for c in (origin_col, clock, target, available, recipe.group_col) if c))
    history = source.loc[source[target].notna(), columns].sort_values(clock, kind="stable")
    if history.empty or evaluation.empty:
        return output
    decision_groups = {None: np.arange(len(evaluation))}
    history_groups = {None: slice(None)}
    if recipe.group_col is not None:
        decision_groups = evaluation.groupby(recipe.group_col, sort=False, observed=True).indices
        history_groups = history.groupby(recipe.group_col, sort=False, observed=True).indices

    for group, positions in decision_groups.items():
        if group not in history_groups:
            continue
        series = history.iloc[history_groups[group]]
        if series[origin_col].is_monotonic_increasing and series[available].is_monotonic_increasing:
            decisions = pd.DatetimeIndex(evaluation[origin_col].iloc[positions])
            _ordered_predictions(recipe, series, decisions, positions, output, strict)
            continue
        # Delayed, out-of-order releases can leave holes inside a visible prefix.
        for position in positions:
            origin = evaluation[origin_col].iat[position]
            published = series[available].lt(origin) if strict else series[available].le(origin)
            eligible = series.loc[published & series[origin_col].lt(origin) & series[clock].lt(origin)]
            for name, rule in rules.items():
                output[f"temporal:{name}"][position] = _prediction(
                    eligible, target, clock, origin_col, origin, rule, fallback,
                )
    return output
