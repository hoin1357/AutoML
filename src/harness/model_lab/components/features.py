"""Deterministic calendar features and per-origin, publication-aware history."""

import numpy as np
import pandas as pd


_WINDOW_STATS = {'mean', 'median', 'std', 'min', 'max', 'ewma', 'trend'}
_WEEKDAY_STATS = {'mean', 'median', 'std'}


def _stat(values, stat, span):
    if not len(values):
        return np.nan
    if stat == 'ewma':
        weights = (1 - 2 / (span + 1)) ** np.arange(len(values) - 1, -1, -1)
        return float(np.sum(values * weights) / weights.sum())
    if stat == 'trend':
        if len(values) < 2:
            return 0.0
        x = np.arange(len(values), dtype=float)
        x -= x.mean()
        return float(np.sum(x * (values - values.mean())) / np.sum(x * x))
    return float(getattr(np, stat)(values))  # std uses population ddof=0, including singleton windows.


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
    same_weekday_windows=(4,), rolling_observed=True, stats=('mean',), same_weekday_stats=('mean',),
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
    std uses ddof=0. ewma uses normalized exponential weights with span=N over
    the last N observations. trend is slope per observation (zero for a singleton).
    """
    for selected, allowed in ((stats, _WINDOW_STATS), (same_weekday_stats, _WEEKDAY_STATS)):
        if not isinstance(selected, (list, tuple)) or not set(selected) <= allowed or len(set(selected)) != len(selected):
            raise ValueError('Unsupported or duplicate history statistics.')
    if type(rolling_observed) is not bool:
        raise ValueError('rolling_observed must be boolean.')
    for sizes in (lags, windows, same_weekday_windows):
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError('History lags and windows must be positive integers.')
    history = history_df.reset_index(drop=True)
    events = pd.to_datetime(history[target_on_col], utc=True, errors='raise')
    history_origins = pd.to_datetime(history[origin_col], utc=True, errors='raise') if origin_col in history.columns else None
    releases = pd.to_datetime(history[available_on_col], utc=True, errors='raise') if available_on_col else events
    origins = pd.to_datetime(frame[origin_col], utc=True, errors='raise')
    targets = pd.to_datetime(frame[target_on_col], utc=True, errors='raise') if target_on_col in frame.columns else None
    if origins.isna().any() or (targets is not None and targets.isna().any()):
        raise ValueError('Prediction clocks must not be missing.')
    publication = dict(feature_available_on or {})
    columns = list(dict.fromkeys([target_col, *history_feature_cols]))
    names = [name for col in columns for name in (
        *[f'{col}_lag_{n}' for n in lags],
        *[f'{col}_rolling_{stat}_{n}' for n in windows for stat in stats],
        *[f'{col}_same_weekday_{stat}_{n}' for n in same_weekday_windows for stat in same_weekday_stats],
    )]
    pub_times = {
        col: pd.to_datetime(history[publication[col]], utc=True, errors='raise').to_numpy()
        for col in columns if col in publication
    }
    numeric_vals = {
        col: pd.to_numeric(history[col], errors='coerce').replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
        for col in columns
    }
    event_arr = events.to_numpy()
    release_arr = releases.to_numpy()
    event_weekdays = events.dt.day_of_week.to_numpy()
    history_origin_arr = history_origins.to_numpy() if history_origins is not None else None
    group_series = history[group_col] if group_col else None
    origin_arr = origins.to_numpy()
    target_weekdays = targets.dt.day_of_week.to_numpy() if targets is not None else None
    result = []
    for position, origin in enumerate(origin_arr):
        base = (event_arr < origin) & (release_arr <= origin if rolling_observed else release_arr < origin)
        if group_col:
            group = frame.iloc[position][group_col]
            gmask = group_series.isna().to_numpy() if pd.isna(group) else group_series.eq(group).to_numpy()
            base = base & gmask
        if target_weekdays is not None:
            target_weekday = int(target_weekdays[position])
        elif history_origin_arr is not None and base.any():
            past_leads = pd.Series(events[base] - history_origins[base]).dropna()
            target_weekday = int((origins.iloc[position] + past_leads.median()).day_of_week) if len(past_leads) else int(origins.iloc[position].day_of_week)
        else:
            target_weekday = int(origins.iloc[position].day_of_week)
        row = []
        for col in columns:
            mask = base
            if col in pub_times:
                released = pub_times[col]
                mask = mask & (released <= origin if rolling_observed else released < origin)
            vals = numeric_vals[col][mask]
            evts = event_arr[mask]
            valid = ~np.isnan(vals)
            if not valid.any():
                row.extend([np.nan] * (len(lags) + len(windows) * len(stats) + len(same_weekday_windows) * len(same_weekday_stats)))
                continue
            vals = vals[valid]
            evts = evts[valid]
            wds = event_weekdays[mask][valid]
            # Sort by (event, value) so floating-point aggregation is independent of input order.
            order = np.lexsort((vals, evts))
            evts_s = evts[order]
            vals_s = vals[order]
            wds_s = wds[order]
            uniq_evts, idx, counts = np.unique(evts_s, return_index=True, return_counts=True)
            if len(uniq_evts) == len(evts_s):
                series_vals = vals_s
                series_wds = wds_s
            else:
                series_vals = np.add.reduceat(vals_s, idx) / counts
                series_wds = wds_s[idx]
            n_series = len(series_vals)
            row.extend(float(series_vals[-n]) if n_series >= n else np.nan for n in lags)
            row.extend(_stat(series_vals[-n:], stat, n) for n in windows for stat in stats)
            wd_vals = series_vals[series_wds == target_weekday]
            row.extend(_stat(wd_vals[-n:], stat, n) for n in same_weekday_windows for stat in same_weekday_stats)
        result.append(row)
    return pd.DataFrame(result, columns=names, index=frame.index, dtype=float)
