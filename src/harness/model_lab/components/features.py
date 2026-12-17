"""Deterministic calendar features and per-origin, publication-aware history."""

from decimal import Decimal
from numbers import Real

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


def _clock(values):
    return pd.to_datetime(values, utc=True, errors='raise', format='mixed')


def _published(releases, origin, *, strict):
    return releases.lt(origin) if strict else releases.le(origin)


def _mask_unavailable_features(
    frame, *, origin_col=None, origin=None, available_on_col=None,
    feature_available_on=None, feature_cols=None, strict=False, structural_cols=(),
):
    """Mask unreleased inputs at the row's origin or an explicit replay origin."""
    publication = feature_available_on or {}
    excluded = {origin_col, available_on_col, *structural_cols, *publication.values()}
    columns = [col for col in (frame.columns if feature_cols is None else feature_cols)
               if col in frame and col not in excluded]
    # Candidate views may already be masked and omit the publication clocks.
    clocks = {col: publication[col] for col in columns if col in publication and publication[col] in frame}
    has_row_clock = available_on_col is not None and available_on_col in frame
    if not columns or (not has_row_clock and not clocks):
        return frame.copy()
    if origin is None:
        if origin_col is None or origin_col not in frame:
            raise ValueError('Feature publication clocks require an origin.')
        cutoff = _clock(frame[origin_col])
    else:
        cutoff = _clock(origin)
    if np.any(pd.isna(cutoff)):
        raise ValueError('Prediction clocks must not be missing.')
    ready = _published(_clock(frame[available_on_col]), cutoff, strict=strict) if has_row_clock else None
    by_clock = {col: _published(_clock(frame[col]), cutoff, strict=strict) for col in dict.fromkeys(clocks.values())}
    result = frame.copy()
    for col in columns:
        known = by_clock[clocks[col]] if col in clocks else None
        if ready is not None:
            known = ready if known is None else ready & known
        if known is not None and not known.all():
            result[col] = result[col].where(known)
    return result


def _history_clocks(history, origin_col, target_on_col, available_on_col):
    events = _clock(history[target_on_col])
    origins = _clock(history[origin_col]) if origin_col is not None and origin_col in history else None
    releases = _clock(history[available_on_col]) if available_on_col else events
    return events, origins, releases


def _check_history_limit(limit):
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError('history_max_origins must be a nonnegative integer or None.')


def _history_mask(events, origins, releases, origin, *, strict, limit, known_target=None):
    eligible = events.lt(origin) & _published(releases, origin, strict=strict)
    if origins is not None:
        eligible &= origins.lt(origin)
    if known_target is not None:
        eligible &= known_target
    if limit is not None:
        history_origins = origins if origins is not None else events
        recent = history_origins.loc[eligible].drop_duplicates().nlargest(limit)
        eligible &= history_origins.isin(recent)
    return eligible


def _history_at_origin(
    history_df, *, origin, target_on_col, origin_col=None, available_on_col=None, target_col=None,
    group_col=None, group=None, feature_available_on=None, history_max_origins=None, strict=True,
):
    """Replay the caller's permitted history at one cutoff for a custom feature hook."""
    _check_history_limit(history_max_origins)
    cutoff = _clock(origin)
    if pd.isna(cutoff):
        raise ValueError('Prediction clocks must not be missing.')
    events, origins, releases = _history_clocks(history_df, origin_col, target_on_col, available_on_col)
    known_target = history_df[target_col].notna() if strict and target_col is not None and target_col in history_df else None
    eligible = _history_mask(events, origins, releases, cutoff, strict=strict, limit=history_max_origins,
                             known_target=known_target)
    if group_col:
        eligible &= _same_group(history_df[group_col], group)
    history = _mask_unavailable_features(
        history_df.loc[eligible], origin_col=origin_col, origin=cutoff, available_on_col=available_on_col,
        feature_available_on=feature_available_on, strict=strict,
        structural_cols=(target_col, target_on_col, group_col),
    )
    if strict:
        for col in dict.fromkeys((feature_available_on or {}).values()):
            if col not in history:
                continue
            clock = _clock(history[col])
            known = clock.lt(cutoff)
            if not known.all():
                history[col] = history[col].where(known)
    return history


def _same_group(series, group):
    return series.isna() if pd.isna(group) else series.eq(group).fillna(False)


def _history_numbers(values):
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_complex_dtype(values):
        observed = values.dropna()
        if any(not isinstance(value, (Real, Decimal, np.bool_)) or isinstance(value, np.timedelta64)
               for value in observed):
            raise ValueError('Rolling history columns must contain real numeric values.')
        values = values.astype(object).where(values.notna(), np.nan)
    numbers = values.to_numpy(dtype=float, na_value=np.nan, copy=True)
    numbers[~np.isfinite(numbers)] = np.nan
    return numbers


def _ordered_prefixes(values, dates, events, releases, origins, *, strict, groups, query_groups):
    """Index monotone, unrevised observations once. Other clocks use the full replay."""
    # searchsorted would coerce a higher-resolution query to the clock's unit.
    if any(clock.dtype != origins.dtype for clock in (dates, events, releases)):
        return None
    if groups is None:
        history_rows = {0: np.arange(len(dates))}
        query_rows = {0: np.arange(len(origins))}
    else:
        # Keep missing keys together; do not turn a string ID into a number.
        keys = pd.concat([groups.astype(object), query_groups.astype(object)], ignore_index=True)
        codes, _ = pd.factorize(keys, sort=False)
        history_rows = keys.iloc[:len(dates)].groupby(codes[:len(dates)], sort=False).indices
        query_rows = keys.iloc[len(dates):].groupby(codes[len(dates):], sort=False).indices
    result = [None] * len(origins)
    weekdays = origins.dt.day_of_week.to_numpy()
    for group, positions in query_rows.items():
        rows = history_rows.get(group, np.empty(0, dtype=int))
        rows = rows[np.isfinite(values[rows])]
        rows = rows[np.argsort(dates.array.asi8[rows], kind='stable')]
        ordered = dates.iloc[rows]
        clocks = ordered, events.iloc[rows], releases.iloc[rows]
        if not ordered.is_unique or not all(clock.is_monotonic_increasing for clock in clocks):
            return None
        # Each clock independently bounds a prefix. The event and observation
        # must strictly precede the decision, even when same-time release is allowed.
        decisions = origins.iloc[positions]
        ends = np.minimum.reduce([
            clock.searchsorted(decisions, side=side)
            for clock, side in zip(clocks, ('left', 'left', 'left' if strict else 'right'))
        ])
        series = values[rows]
        day = ordered.dt.day_of_week.to_numpy()
        by_day = {}
        for position, end in zip(positions, ends):
            weekday = weekdays[position]
            if weekday not in by_day:
                items = np.flatnonzero(day == weekday)
                by_day[weekday] = items, series[items]
            indices, same_day = by_day[weekday]
            result[position] = series[:end], same_day[:indices.searchsorted(end)]
    return result


def build_rolling_history_features(
    frame, history_df, *, target_col, origin_col, target_on_col,
    available_on_col=None, group_col=None, feature_available_on=None,
    history_feature_cols=(), lags=(1, 7), windows=(7, 28),
    same_weekday_windows=(4,), rolling_observed=True, stats=('mean',), same_weekday_stats=('mean',),
    window_unit='observations', history_max_origins=None, strict_history=None, lag_unit=None,
):
    """Summarize only matured, published history independently for every row.

    Events and historical origins must precede origin. strict_history overrides
    the rolling_observed setting, which allows equal publication times when True.
    By default, lags and windows count distinct historical origins. Set
    `lag_unit="calendar_days"` (or `window_unit`) for calendar-day mode. Calendar-day
    mode takes exact UTC date lags and prior-day windows ending before the origin
    date. Duplicate origins (or UTC dates) are averaged after availability filtering.
    Same-weekday windows match the current decision origin's weekday. Historical
    target times govern maturity. Legacy history tables without an origin column
    use event times as their observation index.
    History inputs must be real numeric values. Missing and nonfinite values
    yield NaN for train-fitted imputation. Extra predictors use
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
    if strict_history is not None and type(strict_history) is not bool:
        raise ValueError('strict_history must be boolean or None.')
    if lag_unit is not None:
        if window_unit != 'observations' and window_unit != lag_unit:
            raise ValueError('lag_unit and window_unit must agree.')
        window_unit = lag_unit
    if window_unit not in ('observations', 'calendar_days'):
        raise ValueError('window_unit must be observations or calendar_days.')
    _check_history_limit(history_max_origins)
    for sizes in (lags, windows, same_weekday_windows):
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError('History lags and windows must be positive integers.')
    history = history_df.reset_index(drop=True)
    events, history_origins, releases = _history_clocks(history, origin_col, target_on_col, available_on_col)
    origins = _clock(frame[origin_col])
    if origins.isna().any():
        raise ValueError('Prediction clocks must not be missing.')
    publication = dict(feature_available_on or {})
    columns = list(dict.fromkeys([target_col, *history_feature_cols]))
    names = [name for col in columns for name in (
        *[f'{col}_lag_{n}' for n in lags],
        *[f'{col}_rolling_{stat}_{n}' for n in windows for stat in stats],
        *[f'{col}_same_weekday_{stat}_{n}' for n in same_weekday_windows for stat in same_weekday_stats],
    )]
    pub_times = {
        col: _clock(history[publication[col]])
        for col in columns if col in publication and publication[col] in history
    }
    numeric_vals = {col: _history_numbers(history[col]) for col in columns}
    calendar_days = window_unit == 'calendar_days'
    strict = not rolling_observed if strict_history is None else strict_history
    observation_dates = events if history_origins is None else history_origins
    observation_times = (observation_dates.to_numpy(dtype='datetime64[D]').astype(np.int64)
                         if calendar_days else observation_dates.to_numpy())
    observation_weekdays = observation_dates.dt.day_of_week.to_numpy()
    group_series = history[group_col] if group_col else None
    result = []
    if (len(origins) > 1 and not calendar_days and history_max_origins is None
            and len(columns) == 1 and not pub_times):
        prefixes = _ordered_prefixes(
            numeric_vals[target_col], observation_dates, events, releases, origins, strict=strict,
            groups=group_series, query_groups=frame[group_col] if group_col else None,
        )
        if prefixes is not None:
            for series_vals, wd_vals in prefixes:
                row = [float(series_vals[-n]) if len(series_vals) >= n else np.nan for n in lags]
                row.extend(_stat(series_vals[-n:], stat, n) for n in windows for stat in stats)
                row.extend(_stat(wd_vals[-n:], stat, n) for n in same_weekday_windows for stat in same_weekday_stats)
                result.append(row)
            return pd.DataFrame(result, columns=names, index=frame.index, dtype=float)
    for position, origin in enumerate(origins):
        base = _history_mask(events, history_origins, releases, origin, strict=strict, limit=history_max_origins)
        if group_col:
            base &= _same_group(group_series, frame[group_col].iloc[position])
        row = []
        for col in columns:
            mask = base
            if col in pub_times:
                mask = mask & _published(pub_times[col], origin, strict=strict)
            mask = mask.to_numpy(dtype=bool, na_value=False)
            vals = numeric_vals[col][mask]
            times = observation_times[mask]
            valid = ~np.isnan(vals)
            if not valid.any():
                row.extend([np.nan] * (len(lags) + len(windows) * len(stats) + len(same_weekday_windows) * len(same_weekday_stats)))
                continue
            vals = vals[valid]
            times = times[valid]
            wds = observation_weekdays[mask][valid]
            # Sort by (time, value) so floating-point aggregation is independent of input order.
            order = np.lexsort((vals, times))
            times_s = times[order]
            vals_s = vals[order]
            wds_s = wds[order]
            uniq_times, idx, counts = np.unique(times_s, return_index=True, return_counts=True)
            if len(uniq_times) == len(times_s):
                series_vals = vals_s
                series_wds = wds_s
            else:
                series_vals = np.add.reduceat(vals_s, idx) / counts
                series_wds = wds_s[idx]
            if calendar_days:
                day = int(origin.to_datetime64().astype('datetime64[D]').astype(np.int64))
                by_day = dict(zip(uniq_times, series_vals))
                row.extend(by_day.get(day - n, np.nan) for n in lags)
                for n in windows:
                    values = series_vals[(uniq_times >= day - n) & (uniq_times < day)]
                    row.extend(_stat(values, stat, n) for stat in stats)
            else:
                row.extend(float(series_vals[-n]) if len(series_vals) >= n else np.nan for n in lags)
                row.extend(_stat(series_vals[-n:], stat, n) for n in windows for stat in stats)
            wd_vals = series_vals[series_wds == origin.day_of_week]
            row.extend(_stat(wd_vals[-n:], stat, n) for n in same_weekday_windows for stat in same_weekday_stats)
        result.append(row)
    return pd.DataFrame(result, columns=names, index=frame.index, dtype=float)
