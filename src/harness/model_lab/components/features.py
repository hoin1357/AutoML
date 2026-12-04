"""Deterministic calendar features and per-origin, publication-aware history."""

import numpy as np
import pandas as pd


def extract_calendar_features(frame, date_col):
    """Return numeric calendar columns, preserving row order and index (UTC)."""
    dates = pd.to_datetime(frame[date_col], utc=True, errors='raise')
    if dates.isna().any():
        raise ValueError('Calendar dates must not be missing.')
    phase = 2 * np.pi * (dates.dt.day_of_year - 1) / np.where(dates.dt.is_leap_year, 366, 365)
    return pd.DataFrame({
        'day_of_week': dates.dt.day_of_week.to_numpy(),
        'month': dates.dt.month.to_numpy(),
        'is_weekend': (dates.dt.day_of_week >= 5).astype(int).to_numpy(),
        'day_of_year_sin': np.sin(phase).to_numpy(),
        'day_of_year_cos': np.cos(phase).to_numpy(),
    }, index=frame.index)


def build_rolling_history_features(
    frame, history_df, *, target_col, origin_col, target_on_col,
    available_on_col=None, group_col=None, feature_available_on=None,
    history_feature_cols=(), lags=(1, 7), windows=(7, 28),
    same_weekday_windows=(4,), rolling_observed=True,
):
    """Summarize only matured, published history independently for every row.

    Event times must be strictly before origin. Publication at origin is allowed
    only with rolling_observed=True; False uses strictly earlier publications.
    Lags/windows count distinct observed event times, not calendar days. Duplicate
    event times are averaged after availability filtering. Same-weekday windows
    select the latest N observations matching the prediction's target weekday.
    Missing history yields NaN for train-fitted imputation. Extra predictors use
    their own publication column (feature_available_on maps feature to column).
    The caller supplies the permitted history; evaluation targets are never read.
    """
    for sizes in (lags, windows, same_weekday_windows):
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError('History lags and windows must be positive integers.')
    history = history_df.reset_index(drop=True)
    events = pd.to_datetime(history[target_on_col], utc=True, errors='raise')
    releases = pd.to_datetime(history[available_on_col], utc=True, errors='raise') if available_on_col else events
    origins = pd.to_datetime(frame[origin_col], utc=True, errors='raise')
    targets = pd.to_datetime(frame[target_on_col], utc=True, errors='raise')
    if origins.isna().any() or targets.isna().any():
        raise ValueError('Prediction clocks must not be missing.')
    publication = dict(feature_available_on or {})
    columns = list(dict.fromkeys([target_col, *history_feature_cols]))
    names = [name for col in columns for name in (
        *[f'{col}_lag_{n}' for n in lags],
        *[f'{col}_rolling_mean_{n}' for n in windows],
        *[f'{col}_same_weekday_mean_{n}' for n in same_weekday_windows],
    )]
    result = []
    for position, origin in enumerate(origins):
        base = events.lt(origin) & (releases.le(origin) if rolling_observed else releases.lt(origin))
        if group_col:
            group = frame.iloc[position][group_col]
            base &= history[group_col].isna() if pd.isna(group) else history[group_col].eq(group)
        row = []
        for col in columns:
            mask = base.copy()
            if col in publication:
                released = pd.to_datetime(history[publication[col]], utc=True, errors='raise')
                mask &= released.le(origin) if rolling_observed else released.lt(origin)
            # Sort by value too: floating-point aggregation is independent of input order.
            eligible = pd.DataFrame({'event': events[mask], 'value': pd.to_numeric(history.loc[mask, col], errors='coerce')})
            eligible = eligible.replace([np.inf, -np.inf], np.nan).dropna().sort_values(['event', 'value'])
            series = eligible.groupby('event', sort=True)['value'].mean()
            row.extend(float(series.iloc[-n]) if len(series) >= n else np.nan for n in lags)
            row.extend(float(series.iloc[-n:].mean()) if len(series) else np.nan for n in windows)
            weekday = series[series.index.day_of_week == targets.iloc[position].day_of_week]
            row.extend(float(weekday.iloc[-n:].mean()) if len(weekday) else np.nan for n in same_weekday_windows)
        result.append(row)
    return pd.DataFrame(result, columns=names, index=frame.index, dtype=float)
