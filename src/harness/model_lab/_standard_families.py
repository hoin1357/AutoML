"""Build self-contained candidate sources under the fixed referee contract."""

import ast
from textwrap import dedent, indent

from ._referee_data import EMPIRICAL_CALIBRATION, ROLLING_OBSERVED, Recipe
from ._referee_metrics import PRIMARY_METRIC
from .kitchen import KitchenSecurityError, validate_candidate


STANDARD_FAMILIES = ("linear_regularized", "hist_gbdt", "lightgbm", "catboost", "xgboost")

_WILDCARD_LIBRARIES = frozenset({
    "sklearn", "lightgbm", "catboost", "xgboost", "statsmodels", "scipy", "numpy", "pandas",
})
_TREE_MODULES = ("sklearn.ensemble", "sklearn.tree", "lightgbm", "catboost", "xgboost")
_RANKERS = {"LGBMRanker": "lightgbm", "CatBoostRanker": "catboost", "XGBRanker": "xgboost"}
_MODEL_SELECTION_WRAPPERS = {
    "GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV",
}
_FACTORY = "make_estimator"
_REPAIR_HOOK = "repair_features"
_HISTORY_SUMMARIES = {
    "daily": (
        "latest", "lag_1d", "lag_7d", "same_weekday_mean_4",
        "trailing_mean_7", "trailing_mean_28", "lag_365d", "delta_latest_mean_28",
        "lag_364d", "same_nth_weekday_prev_year",
    ),
    "sub_daily": (
        "latest", "lag_3h", "lag_24h", "lag_168h",
        "same_weekday_hour_mean_4", "same_weekday_hour_mean_8", "trailing_24h_mean",
    ),
    "weekly_plus": ("latest", "lag_1_period", "lag_4_periods", "trailing_mean_4", "trailing_mean_12"),
}

_CHRONOLOGICAL_BLOCKS = dedent("""\
    def chronological_blocks(frame, origin_col, outcome_col, available_col, *, quarter_horizon=False):
        origins = frame[origin_col]
        dates = pd.DatetimeIndex(origins.drop_duplicates().sort_values())
        count = len(dates)
        if quarter_horizon:
            # Preserve the final-quarter forecast horizon and its exact original start.
            blocks = np.split(np.arange(count), [count // 4, count // 2, 3 * count // 4])[1:]
        else:
            blocks = np.array_split(np.arange(max(1, count // 2), count), 3)
        for block in blocks:
            if not len(block):
                continue
            validation_dates = dates[block]
            cutoff = validation_dates[0]
            prior = origins.lt(cutoff) & frame[outcome_col].lt(cutoff)
            if available_col:
                prior &= frame[available_col].lt(cutoff)
            training = np.flatnonzero(prior.to_numpy())
            validation = np.flatnonzero(origins.isin(validation_dates).to_numpy())
            if len(training) and len(validation):
                yield training, validation, cutoff
    """)


_INNER_VALIDATION = dedent("""\
    from sklearn.model_selection import GroupKFold


    def inner_split(frame, target_col, seed, parts=4):
        # Return positions so fitting and scoring remain aligned even for non-unique indices.
        if len(frame) < 3:
            return None
        classification = TASK in ("binary", "multiclass")
        labels = frame[target_col]
        if ORIGIN:
            origins = frame[ORIGIN]
            dates = origins.drop_duplicates().sort_values().to_numpy()
            if len(dates) < 2:
                return None
            # Try the final origin if the usual cutoff precedes the first mature labels.
            for offset in dict.fromkeys((len(dates) * (parts - 1) // parts, len(dates) - 1)):
                cutoff = dates[offset]
                prior = origins.lt(cutoff) & frame[OUTCOME].lt(cutoff)
                if AVAILABLE:
                    prior &= frame[AVAILABLE].lt(cutoff)
                training = np.flatnonzero(prior.to_numpy())
                if len(training) >= 2 and (not classification or labels.iloc[training].nunique() >= 2):
                    return training, np.flatnonzero(origins.ge(cutoff).to_numpy())
            return None
        if GROUP:
            groups = frame[GROUP]
            count = min(parts, groups.nunique())
            if count < 2:
                return None
            folds = GroupKFold(count).split(frame, groups=groups)
            if not classification:
                return next(((train, valid) for train, valid in folds if len(train) >= 2), None)
            # Prefer class coverage on both sides, keeping groups intact.
            train, valid = max(folds, key=lambda fold: (labels.iloc[fold[0]].nunique(), labels.iloc[fold[1]].nunique()))
            return (train, valid) if labels.iloc[train].nunique() >= 2 else None
        # Registered ungrouped static splits are stratified. Keep singleton labels in training.
        rng = np.random.default_rng(seed)
        held = np.zeros(len(frame), dtype=bool)
        for positions in frame.groupby(target_col, sort=False, observed=True).indices.values():
            if len(positions) > 1:
                held[rng.permutation(positions)[:max(1, len(positions) // parts)]] = True
        if held.any() and labels[~held].nunique() >= 2:
            return np.flatnonzero(~held), np.flatnonzero(held)
        return None


    def bounded_inner_rows(frame, rows, limit, seed, *, complete_queries=True):
        if len(rows) <= limit:
            return rows
        rng = np.random.default_rng(seed)
        if TASK == "ranking" and complete_queries:
            # NDCG depends on every competitor in a query. One large query is indivisible.
            queries = list(frame.iloc[rows].groupby(ORIGIN or GROUP, sort=False, observed=True).indices.values())
            kept = []
            remaining = limit
            for index in rng.permutation(len(queries)):
                query_rows = queries[index]
                if len(query_rows) <= remaining:
                    kept.append(query_rows)
                    remaining -= len(query_rows)
                    if remaining == 0:
                        break
            local = np.concatenate(kept) if kept else min(queries, key=len)
            return np.sort(rows[local])
        if TASK in ("binary", "multiclass"):
            groups = frame.iloc[rows].groupby(TARGET, sort=False, observed=True).indices
            # Reserve an observation per observed class before drawing the remaining rows.
            if len(groups) <= limit:
                required = np.array([rng.choice(positions) for positions in groups.values()])
                available = np.ones(len(rows), dtype=bool)
                available[required] = False
                extra = rng.choice(np.flatnonzero(available), limit - len(required), replace=False)
                return np.sort(rows[np.concatenate((required, extra))])
        return np.sort(rng.choice(rows, limit, replace=False))


    def inner_scoring_rows(frame, target_col, seed):
        # One fit per candidate: calibrate on one part of its held-out predictions
        # and measure cost on the disjoint remainder. The referee owns the final threshold.
        if PRIMARY_METRIC == "avg_decision_cost" and THRESHOLD_POLICY == "empirical_calibration":
            partition = inner_split(frame, target_col, seed, parts=2)
            if partition is not None:
                return partition
        return np.empty(0, dtype=int), np.arange(len(frame))


    def inner_threshold(labels, probabilities):
        if not len(labels):
            return FALSE_ALARM_COST / (MISS_COST + FALSE_ALARM_COST)
        order = np.argsort(-probabilities, kind="stable")
        scores = probabilities[order]
        ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
        true_positive = np.cumsum(labels[order])[ends]
        miss, false_alarm = MISS_COST, FALSE_ALARM_COST
        if max(miss, false_alarm) > np.finfo(float).max / len(labels):
            miss, false_alarm = miss / len(labels), false_alarm / len(labels)
        costs = (labels.sum() - true_positive) * miss + (ends + 1 - true_positive) * false_alarm
        best = np.argmin(costs)
        return np.nextafter(scores[0], np.inf) if labels.sum() * miss <= costs[best] else scores[ends[best]]


    def inner_loss(frame, prediction, classes, calibration, scoring):
        if not np.isfinite(prediction).all():
            return np.inf
        estimates = prediction[scoring]
        targets = frame[TARGET]
        if TASK == "binary":
            labels = targets.eq(classes[1]).to_numpy(dtype=int)
            if PRIMARY_METRIC == "avg_decision_cost":
                threshold = inner_threshold(labels[calibration], prediction[calibration])
                alerts = estimates >= threshold
                observed = labels[scoring].astype(bool)
                return float((observed & ~alerts).mean() * MISS_COST + (~observed & alerts).mean() * FALSE_ALARM_COST)
            return float(np.mean((estimates - labels[scoring]) ** 2))
        if TASK == "multiclass":
            codes = targets.iloc[scoring].map({label: i for i, label in enumerate(classes)}).to_numpy(dtype=int)
            return float(-np.log(np.clip(estimates[np.arange(len(codes)), codes], np.finfo(float).eps, 1.0)).mean())
        values = targets.iloc[scoring].to_numpy(dtype=float)
        if TASK == "ranking":
            # Candidate views hide row identity. Stable ties follow their original row order.
            scores = []
            queries = frame.iloc[scoring].groupby(ORIGIN or GROUP, sort=False, observed=True).indices
            for rows in queries.values():
                actual = values[rows]
                scale = actual.max()
                if scale > 0:
                    ideal = np.sort(actual)[::-1][:CAPACITY] / scale
                    selected = np.argsort(-estimates[rows], kind="stable")[:CAPACITY]
                    discount = np.log2(np.arange(2, len(ideal) + 2))
                    scores.append(np.sum((actual[selected] / scale) / discount) / np.sum(ideal / discount))
            return -float(np.mean(scores)) if scores else 0.0
        errors = np.abs(estimates - values)
        scale = errors.max() or 1.0
        if not np.isfinite(scale):
            return np.inf
        scaled = errors / scale
        return float(scale * (np.sqrt(np.mean(scaled ** 2)) if PRIMARY_METRIC == "rmse" else np.mean(scaled)))
    """)


_PREPROCESSING_IMPORTS = dedent("""\
    from datetime import date, timedelta

    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import OneHotEncoder
    """)


_HISTORY_PRIMITIVES = dedent("""\
    def numeric_matrix(frame, columns):
        values = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        return np.where(np.isfinite(values), values, np.nan)


    def history_before(history, origin, *, limited=True):
        if history is None:
            return None
        origins = history[ORIGIN]
        usable = origins.lt(origin) & history[OUTCOME].lt(origin)
        if AVAILABLE:
            usable &= history[AVAILABLE].lt(origin)
        visible = history.loc[usable]
        if limited and HISTORY_LIMIT is not None:
            keep = visible[ORIGIN].drop_duplicates().nlargest(HISTORY_LIMIT)
            visible = visible.loc[visible[ORIGIN].isin(keep)]
        visible = visible.copy()
        for feature, clock in PUBLICATION.items():
            if feature not in visible:
                continue
            if clock in visible:
                published = visible[clock].lt(origin)
                visible[feature] = visible[feature].where(published)
                visible[clock] = visible[clock].where(published)
            else:
                visible[feature] = np.nan
        return visible


    HOUR_NS = 3_600_000_000_000
    DAY_NS = 24 * HOUR_NS
    EPOCH_DATE = date(1970, 1, 1)
    NEVER_PUBLISHED = np.iinfo(np.int64).max
    MISSING_TIME = np.iinfo(np.int64).min


    def clock_values(series):
        return series.to_numpy(dtype="datetime64[ns]").astype(np.int64)


    def detect_resolution(train_df):
        if not HISTORY_COLUMNS:
            return None
        dates = clock_values(train_df[ORIGIN])
        steps = []
        if GROUP:
            # Staggered groups can produce a faster combined clock than any group observes.
            for positions in group_indices(train_df).values():
                group_dates = dates[positions]
                group_steps = np.diff(np.unique(group_dates[group_dates != MISSING_TIME]))
                if len(group_steps):
                    steps.append(group_steps)
        intervals = np.concatenate(steps) if steps else np.diff(np.unique(dates[dates != MISSING_TIME]))
        step = int(np.median(intervals)) if len(intervals) else DAY_NS
        if step < DAY_NS:
            return "sub_daily", HOUR_NS, 168, min(step, 3 * HOUR_NS)
        if step < 7 * DAY_NS:
            return "daily", DAY_NS, 7
        # Month- and quarter-length steps can vary. Keep the learned period for lag lookup.
        return "weekly_plus", DAY_NS, round(step / DAY_NS)


    def group_indices(frame):
        return frame.groupby(GROUP, sort=False).indices if GROUP else {None: np.arange(len(frame))}


    def mature_clock(history, dates):
        outcomes = clock_values(history[OUTCOME])
        available = clock_values(history[AVAILABLE]) if AVAILABLE else dates
        mature = np.maximum.reduce([dates, outcomes, available])
        valid = (dates != MISSING_TIME) & (outcomes != MISSING_TIME) & (available != MISSING_TIME)
        return np.where(valid, mature, NEVER_PUBLISHED)


    def history_data(history, resolution, seasons, requested_groups):
        if history is None or history.empty or HISTORY_LIMIT == 0:
            return None
        _, unit, period = resolution[:3]
        dates = clock_values(history[ORIGIN])
        slots = dates // unit
        maturity = mature_clock(history, dates)
        values = numeric_matrix(history.reindex(columns=list(HISTORY_COLUMNS)), list(HISTORY_COLUMNS))
        publication = {
            name: clock_values(history[clock]) for name, clock in PUBLICATION.items() if clock in history
        }
        releases = {name: np.maximum(maturity, published) for name, published in publication.items()}
        streams = {}
        for group, indices in group_indices(history).items():
            if requested_groups is not None and group not in requested_groups:
                continue
            signals = []
            for column, name in enumerate(HISTORY_COLUMNS):
                signal = values[:, column]
                known = indices[np.isfinite(signal[indices]) & (maturity[indices] != NEVER_PUBLISHED)]
                released = maturity
                if name in PUBLICATION:
                    if name in publication:
                        known = known[publication[name][known] != MISSING_TIME]
                        released = releases[name]
                    else:
                        known = known[:0]
                # Stable summation for peers in a period, independent of input row order.
                observed_times = dates[known]
                rows = known
                if (observed_times[1:] <= observed_times[:-1]).any():
                    rows = known[np.lexsort((signal[known], observed_times))]
                stream = (slots[rows], dates[rows], released[rows], signal[rows])
                seasonal = {}
                if seasons and len(rows):
                    keys = stream[0] % period
                    if len(seasons) == 1:
                        key = next(iter(seasons))
                        available = keys == key
                        seasonal[key] = tuple(part[available] for part in stream)
                    else:
                        order = np.argsort(keys, kind="stable")
                        splits = np.flatnonzero(np.diff(keys[order])) + 1
                        for indices_for_slot in np.split(order, splits):
                            key = keys[indices_for_slot[0]]
                            if key in seasons:
                                seasonal[key] = tuple(part[indices_for_slot] for part in stream)
                signals.append((stream, seasonal))
            streams[group] = signals
        origins = None
        if HISTORY_LIMIT is not None:
            if (dates[1:] > dates[:-1]).all():
                origins = (dates, maturity)
            else:
                order = np.argsort(dates, kind="stable")
                dates, starts = np.unique(dates[order], return_index=True)
                origins = (dates, np.minimum.reduceat(maturity[order], starts))
        return streams, origins


    def oldest_retained(origins, time):
        if origins is None:
            return MISSING_TIME
        dates, maturity = origins
        end = dates.searchsorted(time, side="left")
        width = HISTORY_LIMIT
        while end > HISTORY_LIMIT:
            start = max(0, end - width)
            eligible = np.flatnonzero(maturity[start:end] < time)
            if len(eligible) >= HISTORY_LIMIT:
                return dates[start + eligible[-HISTORY_LIMIT]]
            if start == 0:
                break
            width *= 2
        return MISSING_TIME


    def visible_slots(stream, time, oldest, first=None, last=None, *, tail=None):
        slots, dates, released, values = stream
        start = dates.searchsorted(oldest)
        if first is not None:
            start = max(start, slots.searchsorted(first))
        end = dates.searchsorted(time, side="left")
        if last is not None:
            end = min(end, slots.searchsorted(last, side="right"))
        if start >= end:
            return slots[:0], values[:0]
        width = end - start if tail is None else tail
        while True:
            lower = max(start, end - width)
            # Include all peers in the first slot of this slice.
            lower = max(start, slots.searchsorted(slots[lower], side="left"))
            eligible = released[lower:end] < time
            known_slots = slots[lower:end][eligible]
            known_values = values[lower:end][eligible]
            distinct, index = np.unique(known_slots, return_inverse=True)
            if tail is None or len(distinct) >= tail or lower == start:
                if len(distinct) != len(known_slots):
                    known_values = np.bincount(index, weights=known_values) / np.bincount(index)
                if tail is not None:
                    return distinct[-tail:], known_values[-tail:]
                return distinct, known_values
            width *= 2


    def mean_or_missing(values):
        return values.mean() if len(values) else np.nan


    def exact_lag(slots, values, slot):
        matching = values[slots == slot]
        return matching[0] if len(matching) else np.nan


    def nearby_lag(slots, values, slot):
        return values[np.abs(slots - slot).argmin()] if len(values) else np.nan


    def near_3h_lag(stream, time, oldest, tolerance):
        _, dates, released, values = stream
        expected = time - 3 * HOUR_NS
        start = dates.searchsorted(max(oldest, expected - tolerance))
        end = dates.searchsorted(expected + tolerance, side="right")
        eligible = released[start:end] < time
        timestamps = dates[start:end][eligible]
        if not len(timestamps):
            return np.nan
        nearest = timestamps[np.abs(timestamps - expected).argmin()]
        return values[start:end][eligible][timestamps == nearest].mean()


    def previous_nth_weekday_slot(slot):
        # Daily slots count UTC dates since the epoch, independently of local time or DST.
        current = EPOCH_DATE + timedelta(days=slot)
        first = current.replace(year=current.year - 1, day=1)
        weeks = (current.day - 1) // 7
        offset = (current.weekday() - first.weekday()) % 7
        previous = first + timedelta(weeks=weeks, days=offset)
        return (previous - EPOCH_DATE).days if previous.month == current.month else None


    def signal_summaries(stream, seasonal, time, oldest, resolution, nth_slot):
        kind, unit, period = resolution[:3]
        slot = time // unit
        if kind == "weekly_plus":
            _, tail = visible_slots(stream, time, oldest, tail=12)
            if not len(tail):
                return [np.nan] * len(HISTORY_SUMMARIES[kind])
            lags = []
            for count in (1, 4):
                expected = slot - count * period
                tolerance = period // 2
                lag_slots, lag_values = visible_slots(
                    stream, time, oldest, expected - tolerance, expected + tolerance,
                )
                lags.append(nearby_lag(lag_slots, lag_values, expected))
            return [tail[-1], *lags, tail[-4:].mean(), tail.mean()]

        window = 28 if kind == "daily" else 24
        slots, recent = visible_slots(stream, time, oldest, slot - window)
        latest = recent
        if not len(latest):
            _, latest = visible_slots(stream, time, oldest, tail=1)
        if not len(latest):
            return [np.nan] * len(HISTORY_SUMMARIES[kind])
        season = seasonal.get(slot % period)
        if kind == "daily":
            _, seasonal_tail = (
                visible_slots(season, time, oldest, last=slot - 1, tail=4) if season is not None else ([], [])
            )
            # The same ordinal weekday one year earlier is either 52 or 53 weeks back.
            annual_slots, annual_values = visible_slots(stream, time, oldest, slot - 371, slot - 364)
            mean_28 = mean_or_missing(recent)
            return [
                latest[-1], exact_lag(slots, recent, slot - 1), exact_lag(slots, recent, slot - 7),
                mean_or_missing(seasonal_tail), mean_or_missing(recent[slots >= slot - 7]),
                mean_28, exact_lag(annual_slots, annual_values, slot - 365), latest[-1] - mean_28,
                exact_lag(annual_slots, annual_values, slot - 364),
                exact_lag(annual_slots, annual_values, nth_slot) if nth_slot is not None else np.nan,
            ]
        _, seasonal_tail = (
            visible_slots(season, time, oldest, last=slot - 1, tail=8) if season is not None else ([], [])
        )
        _, last_week = visible_slots(stream, time, oldest, slot - 168, slot - 168)
        lag_3h = near_3h_lag(stream, time, oldest, resolution[3])
        trailing = recent
        if time % unit:
            # Hour buckets locate lags, but a trailing window uses elapsed time.
            _, trailing = visible_slots(stream, time, max(oldest, time - 24 * unit))
        return [
            latest[-1], lag_3h, exact_lag(slots, recent, slot - 24), mean_or_missing(last_week),
            mean_or_missing(seasonal_tail[-4:]), mean_or_missing(seasonal_tail), mean_or_missing(trailing),
        ]


    def history_features(groups, size, history, origin, resolution):
        summaries = HISTORY_SUMMARIES[resolution[0]]
        result = np.full((size, len(HISTORY_COLUMNS) * len(summaries)), np.nan)
        if history is None:
            return result
        streams, origins = history
        time = origin.value
        oldest = oldest_retained(origins, time)
        nth_slot = previous_nth_weekday_slot(time // DAY_NS) if resolution[0] == "daily" else None
        for group, positions in groups.items():
            if group in streams:
                result[positions] = [
                    value
                    for stream, seasonal in streams[group]
                    for value in signal_summaries(stream, seasonal, time, oldest, resolution, nth_slot)
                ]
        return result
    """)


_PREPROCESSING = _PREPROCESSING_IMPORTS + "\n\n" + _HISTORY_PRIMITIVES + "\n\n" + dedent("""\
    def repair_features(features, frame, context):
        return features


    def feature_frame(frame, context, resolution):
        frame = frame.loc[:, list(VIEW_COLUMNS)].reset_index(drop=True)
        if HISTORY_ONLY_COLUMNS:
            frame = frame.assign(**dict.fromkeys(HISTORY_ONLY_COLUMNS, np.nan))
        base = frame.loc[:, list(FEATURE_COLUMNS)]
        if not HISTORY_COLUMNS and not HAS_REPAIR:
            return base
        if ORIGIN:
            batches = list(frame.groupby(ORIGIN, sort=False).indices.items())
        else:
            batches = [(None, [i]) for i in range(len(frame))]
        if HISTORY_COLUMNS:
            names = [f"history__{column}__{summary}" for column in HISTORY_COLUMNS
                     for summary in HISTORY_SUMMARIES[resolution[0]]]
            kind, unit, period = resolution[:3]
            seasons = {origin.value // unit % period for origin, _ in batches} if kind != "weekly_plus" else set()
            requested_groups = set(frame[GROUP]) if GROUP else None
            history = history_data(context.get("history_df"), resolution, seasons, requested_groups)
            derived = np.full((len(frame), len(names)), np.nan)
            for origin, positions in batches:
                groups = group_indices(frame.iloc[positions]) if GROUP else {None: slice(None)}
                derived[positions] = history_features(groups, len(positions), history, origin, resolution)
            base = pd.concat([base, pd.DataFrame(derived, columns=names)], axis=1)
        if not HAS_REPAIR:
            return base
        output = []
        for origin, positions in batches:
            current = frame.iloc[positions].copy()
            features = base.iloc[positions].copy()
            history = history_before(context.get("history_df"), origin) if ROLLING else None
            safe_context = dict(context, history_df=history)
            safe_context.pop("history_cutoff", None)
            repaired = repair_features(features, current, safe_context)
            if not isinstance(repaired, pd.DataFrame) or not repaired.index.equals(current.index):
                raise ValueError("A feature repair must return a DataFrame in the original row order.")
            if not repaired.columns.is_unique or TARGET in repaired.columns:
                raise ValueError("A feature repair must return unique predictor columns.")
            output.append(repaired)
        return pd.concat(output).sort_index()


    def canonical_category(value):
        if pd.isna(value):
            return "missing"
        if isinstance(value, (float, np.floating)) and value.is_integer():
            value = int(value)
        return "value:" + str(value)


    def categorical_matrix(frame, columns):
        categories = frame.loc[:, columns]
        if SPARSE_LINEAR:
            categories = categories.astype(object)
        keys = categories.apply(lambda col: col.map(canonical_category))
        return keys.to_numpy(dtype=object if SPARSE_LINEAR else str)


    def fit_preprocessing(frame):
        numeric = [column for column in frame if column not in CATEGORICAL_COLUMNS
                   and pd.api.types.is_numeric_dtype(frame[column])]
        categorical = [column for column in frame if column not in numeric]
        values = numeric_matrix(frame, numeric)
        medians = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0
                            for col in values.T])
        filled = np.where(np.isnan(values), medians, values)
        scale = np.std(filled, axis=0)
        scale = np.where((scale > 0) & np.isfinite(scale), scale, 1.0)
        encoder = None
        if categorical:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=SPARSE_LINEAR,
                                    max_categories=None if SPARSE_LINEAR else 64)
            encoder.fit(categorical_matrix(frame, categorical))
        return numeric, categorical, medians, scale, encoder


    def training_features(frame, resolution, select_inputs):
        if SPECIALIST:
            return frame, ()
        names = {f"history__{signal}__{summary}" for signal in HISTORY_COLUMNS
                 for summary in HISTORY_SUMMARIES[resolution[0]]} if resolution else set()
        active = []
        dropped = []
        minimum = max(3, int(np.ceil(0.05 * len(frame))))
        for name in frame:
            if name in names:
                values = frame[name].to_numpy(dtype=float)
                known = values[np.isfinite(values)]
                if len(known) >= minimum and known.min() < known.max():
                    active.append(name)
                else:
                    dropped.append(name)
            elif select_inputs and frame[name].nunique(dropna=False) <= 1:
                # Missingness itself can carry a signal in an approved input.
                dropped.append(name)
        return (frame.drop(columns=dropped) if dropped else frame), tuple(active)


    def transform_preprocessing(frame, preprocessing):
        numeric, categorical, medians, scale, encoder = preprocessing
        frame = frame.reindex(columns=[*numeric, *categorical])
        values = numeric_matrix(frame, numeric)
        missing = np.isnan(values)
        filled = np.where(missing, medians, values)
        features = [(filled - medians) / scale, missing]
        if encoder is not None:
            features.extend([
                encoder.transform(categorical_matrix(frame, categorical)),
                frame.loc[:, categorical].isna().to_numpy(),
            ])
            if SPARSE_LINEAR:
                return sparse_hstack(features, format="csr")
        matrix = np.column_stack(features)
        return matrix if matrix.shape[1] else np.zeros((len(frame), 1))


    def terminal_estimator(estimator):
        prefix = ""
        while hasattr(estimator, "steps") and estimator.steps:
            name, estimator = estimator.steps[-1]
            prefix += name + "__"
        return estimator, prefix


    def fit_grouped_ranker(estimator, matrix, targets, train_df):
        groups = train_df.loc[:, ORIGIN or GROUP]
        order = groups.array.argsort(kind="stable")
        ordered_groups = groups.iloc[order].reset_index(drop=True)
        values = pd.Series(targets[order])
        grouped = values.groupby(ordered_groups, sort=False)
        relevance = np.floor((grouped.rank(method="dense", pct=True) * 30).to_numpy()).astype(int)
        relevance[values.to_numpy() == 0] = 0
        _, prefix = terminal_estimator(estimator)
        if GROUPED_RANKER == "catboost":
            group_params = {prefix + "group_id": pd.factorize(ordered_groups, sort=False)[0]}
        else:
            group_params = {prefix + "group": grouped.size().to_numpy()}
        return estimator.fit(matrix[order], relevance, **group_params)


    def canonicalize_catboost(estimator):
        model, _ = terminal_estimator(estimator)
        metadata = model.get_metadata()
        metadata["train_finish_time"] = "1970-01-01T00:00:00Z"
        metadata["model_guid"] = "00000000-00000000-00000000-00000000"


    def configured_estimator(settings):
        estimator = make_estimator(settings)
        if not SPECIALIST or not hasattr(estimator, "get_params") or not hasattr(estimator, "set_params"):
            return estimator
        updates = {}
        parameters = estimator.get_params(deep=True)
        for parameter in parameters:
            name = parameter.split("__")[-1]
            if name in {"n_jobs", "thread_count", "nthread"}:
                updates[parameter] = 1
            elif name in {"random_state", "random_seed"}:
                updates[parameter] = settings["seed"]
        _, prefix = terminal_estimator(estimator) if GROUPED_RANKER else (estimator, "")
        if GROUPED_RANKER == "lightgbm":
            updates.update({prefix + name: value for name, value in {
                "deterministic": True, "force_col_wise": True, "force_row_wise": False, "verbosity": -1,
            }.items()})
        elif GROUPED_RANKER == "catboost":
            updates.update({prefix + "thread_count": 1, prefix + "allow_writing_files": False})
            if prefix + "random_state" not in parameters:
                updates[prefix + "random_seed"] = settings["seed"]
        return estimator.set_params(**updates)


    def residual_anchors(frame, resolution):
        kind = resolution[0]
        names = {
            "daily": ("same_weekday_mean_4", "trailing_mean_7", "latest"),
            "sub_daily": ("same_weekday_hour_mean_4", "trailing_24h_mean", "latest"),
            "weekly_plus": ("trailing_mean_4", "latest"),
        }
        anchors = np.full(len(frame), np.nan)
        for summary in names[kind]:
            column = f"history__{TARGET}__{summary}"
            if column in frame:
                anchors = np.where(np.isfinite(anchors), anchors, frame[column].to_numpy(dtype=float))
        return anchors


    def fit_model(model, matrix, targets):
        # CatBoost rejects a matrix with no possible split. The intercept is then the entire model.
        if CANONICAL_CATBOOST and not SPECIALIST and not (matrix.max(axis=0) > matrix.min(axis=0)).any():
            from sklearn.dummy import DummyClassifier, DummyRegressor
            if TASK in ("binary", "multiclass"):
                model = DummyClassifier(strategy="prior")
            else:
                strategy = "median" if model.get_params().get("loss_function") == "MAE" else "mean"
                model = DummyRegressor(strategy=strategy)
        return model.fit(matrix, targets)


    def encoded_labels(targets, declared):
        present = set(pd.unique(targets))
        observed = [label for label in declared if label in present]
        codes = targets.map({label: j for j, label in enumerate(observed)}).to_numpy(dtype=int)
        return observed, codes


    def class_predictions(model, matrix, observed, declared, *, serving=False):
        probabilities = np.zeros((matrix.shape[0], len(declared)))
        if model is None:
            probabilities[:, declared.index(observed[0])] = 1.0
        else:
            values = estimator_predict(model.predict_proba, matrix) if serving else model.predict_proba(matrix)
            for j, code in enumerate(model.classes_):
                probabilities[:, declared.index(observed[int(code)])] = values[:, j]
        return probabilities[:, 1] if TASK == "binary" else probabilities


    def target_offsets(mode, frame, resolution, fallback):
        if mode != "residual":
            return 0.0
        anchors = residual_anchors(frame, resolution)
        return np.where(np.isfinite(anchors), anchors, fallback)


    def fit_targets(mode, values, offsets):
        return np.log1p(values) if mode == "log1p" else values - offsets


    def restore_target(mode, predictions, offsets):
        if mode == "log1p":
            # A linear extrapolation can exceed the largest representable inverse.
            limit = np.log(np.finfo(float).max)
            return np.expm1(np.minimum(np.asarray(predictions, dtype=float), limit))
        return predictions + offsets


    def fit(train_df, target_col, context):
        resolution = detect_resolution(train_df)
        if resolution is not None and context.get("history_df") is None:
            allowed = {ORIGIN, GROUP, OUTCOME, AVAILABLE, *HISTORY_COLUMNS}
            allowed.update(PUBLICATION[name] for name in HISTORY_COLUMNS if name in PUBLICATION)
            history = train_df.loc[:, [column for column in train_df if column in allowed]]
            context = dict(context, history_df=history)
        frame = feature_frame(train_df, context, resolution)
        targets = train_df[target_col]
        classification = TASK in ("binary", "multiclass")
        declared = list(context.get("classes") or RECIPE_CLASSES or pd.unique(targets)) if classification else []
        observed, values = encoded_labels(targets, declared) if classification else ([], targets.to_numpy(dtype=float))
        settings = {name: context[name] for name in ("seed", "task", "capacity") if name in context}
        settings.update(seed=context.get("seed", RECIPE_SEED), classes=tuple(declared), rows=len(train_df))
        target_mode = "log1p" if LOG_TARGET else "raw"
        parameters = {}
        anchor_fallback = None
        split = None
        if not SPECIALIST:
            settings["compare_anchors"] = resolution is not None and TASK == "regression" and HISTORY_LIMIT != 0
            if settings["compare_anchors"] and use_residual(train_df, frame, context, resolution, values, settings):
                target_mode = "residual"
            split = inner_split(train_df, target_col, settings["seed"])
            parameters, target_mode = select_parameters(train_df, frame, context, resolution, settings, target_mode, split)
            settings["hyperparameters"] = parameters
        # Without independent validation retain the registered input layout as the fallback.
        predictors, active = training_features(frame, resolution, split is not None)
        preprocessing = fit_preprocessing(predictors)
        matrix = transform_preprocessing(predictors, preprocessing)
        model = None
        if not classification or len(observed) > 1:
            model = configured_estimator(settings)
            if GROUPED_RANKER:
                model = fit_grouped_ranker(model, matrix, values, train_df)
            else:
                if not classification:
                    anchor_fallback = float(np.median(values)) if target_mode == "residual" else None
                    offsets = target_offsets(target_mode, frame, resolution, anchor_fallback)
                    values = fit_targets(target_mode, values, offsets)
                model = fit_model(model, matrix, values)
            if CANONICAL_CATBOOST and hasattr(terminal_estimator(model)[0], "get_metadata"):
                canonicalize_catboost(model)
        return {
            "model": model, "preprocessing": preprocessing, "observed": observed, "classes": declared,
            "resolution": resolution, "target_mode": target_mode, "anchor_fallback": anchor_fallback,
            "selected_hyperparameters": parameters, "active_history_features": active,
            "active_features": tuple(predictors.columns),
        }


    def predict(eval_df, model_state, context):
        model = model_state["model"]
        resolution = model_state["resolution"]
        frame = feature_frame(eval_df, context, resolution)
        # Fitted preprocessing projects to the exact ordered columns selected in training.
        matrix = transform_preprocessing(frame, model_state["preprocessing"])
        if TASK in ("binary", "multiclass"):
            return class_predictions(model, matrix, model_state["observed"], model_state["classes"], serving=True)
        estimates = estimator_predict(model.predict, matrix)
        mode = "log1p" if LOG_TARGET else model_state["target_mode"]
        offsets = target_offsets(mode, frame, resolution, model_state["anchor_fallback"])
        return restore_target(mode, estimates, offsets)


    def estimator_predict(method, matrix):
        # Fixed per-row evaluation for dense models avoids BLAS batch-shape rounding changes.
        if ROWWISE and isinstance(matrix, np.ndarray) and len(matrix) > 1:
            return np.concatenate([method(row.reshape(1, -1)) for row in matrix], axis=0)
        return method(matrix)
    """)


_STANDARD_SELECTION = dedent("""\
    INNER_TRAIN_ROWS = 4096
    INNER_VALIDATION_ROWS = 1536


    def use_residual(train_df, frame, context, resolution, values, settings):
        if np.all(values == values[0]):
            return False
        raw_losses, residual_losses = [], []
        for train, valid, _ in chronological_blocks(train_df, ORIGIN, OUTCOME, AVAILABLE, quarter_horizon=True):
            internal_resolution = detect_resolution(train_df.iloc[train])
            local = frame if internal_resolution == resolution else feature_frame(train_df, context, internal_resolution)
            anchors = residual_anchors(local, internal_resolution)
            train = bounded_inner_rows(train_df, train, INNER_TRAIN_ROWS, settings["seed"])
            valid = bounded_inner_rows(train_df, valid, INNER_VALIDATION_ROWS, settings["seed"])
            if np.isfinite(anchors[train]).sum() < 4:
                continue
            training, _ = training_features(local.iloc[train], internal_resolution, True)
            preprocessing = fit_preprocessing(training)
            matrix = transform_preprocessing(training, preprocessing)
            evaluation = transform_preprocessing(local.iloc[valid], preprocessing)
            block_settings = dict(settings, rows=len(train))
            raw = fit_model(configured_estimator(block_settings), matrix, values[train])
            fallback = np.median(values[train])
            train_anchor = np.where(np.isfinite(anchors[train]), anchors[train], fallback)
            residual = fit_model(configured_estimator(block_settings), matrix, values[train] - train_anchor)
            validation_anchor = np.where(np.isfinite(anchors[valid]), anchors[valid], fallback)
            validation = train_df.iloc[valid]
            scoring = np.arange(len(valid))
            raw_losses.append(inner_loss(validation, raw.predict(evaluation), (), (), scoring))
            predictions = residual.predict(evaluation) + validation_anchor
            residual_losses.append(inner_loss(validation, predictions, (), (), scoring))
        return bool(raw_losses and np.mean(residual_losses) < 0.99 * np.mean(raw_losses))


    def select_parameters(train_df, frame, context, resolution, settings, target_mode, split):
        candidates = hyperparameter_candidates(settings)
        best = (candidates[0], target_mode)
        if split is None:
            return best
        train, valid = split
        inner_resolution = detect_resolution(train_df.iloc[train])
        if inner_resolution != resolution:
            frame = feature_frame(train_df, context, inner_resolution)
        # Standard rankers fit pointwise. Only held-out NDCG needs every row in a query.
        train = bounded_inner_rows(train_df, train, INNER_TRAIN_ROWS, settings["seed"], complete_queries=False)
        valid = bounded_inner_rows(train_df, valid, INNER_VALIDATION_ROWS, settings["seed"])
        training = frame.iloc[train]
        validation = train_df.iloc[valid]
        predictors, _ = training_features(training, inner_resolution, True)
        preprocessing = fit_preprocessing(predictors)
        matrix = transform_preprocessing(training, preprocessing)
        evaluation = transform_preprocessing(frame.iloc[valid], preprocessing)
        calibration, scoring = inner_scoring_rows(validation, TARGET, settings["seed"])
        classes = list(settings["classes"])

        def loss(predictions):
            return inner_loss(validation, predictions, classes, calibration, scoring)

        best_loss = np.inf
        targets = train_df[TARGET].iloc[train]
        if TASK in ("binary", "multiclass"):
            observed, values = encoded_labels(targets, classes)
            for parameters in candidates:
                model = fit_model(candidate_estimator(settings, parameters), matrix, values)
                score = loss(class_predictions(model, evaluation, observed, classes))
                if score < best_loss:
                    best_loss, best = score, (parameters, target_mode)
            return best

        values = targets.to_numpy(dtype=float)
        modes = [target_mode]
        if TASK == "regression" and values.min() >= 0:
            low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
            if low == middle == high:
                tail = values[values > middle]
                if len(tail) >= 3:
                    high = np.median(tail)
            # Compare in original target units only when the upper tail is long.
            if high - middle > 2 * (middle - low):
                modes = list(dict.fromkeys([target_mode, "raw", "log1p"]))
        ranked = []
        for mode in modes:
            fallback = float(np.median(values)) if mode == "residual" else None
            offsets = target_offsets(mode, training, inner_resolution, fallback)
            response = fit_targets(mode, values, offsets)
            valid_offsets = target_offsets(mode, frame.iloc[valid], inner_resolution, fallback)

            def score_predictions(predictions):
                return loss(restore_target(mode, predictions, valid_offsets))

            if SPARSE_LINEAR:
                score, parameters = ridge_trial(matrix, response, evaluation, candidates, score_predictions)
                ranked.append((score, parameters, mode))
            else:
                for parameters in candidates:
                    model = fit_model(candidate_estimator(settings, parameters), matrix, response)
                    score = score_predictions(model.predict(evaluation))
                    ranked.append((score, parameters, mode))
        # Only after scoring, check the transform's domain for the full training refit.
        if TASK == "regression" and "log1p" in modes and train_df[TARGET].min() < 0:
            ranked = [result for result in ranked if result[2] != "log1p"]
        _, parameters, mode = min(ranked, key=lambda result: result[0])
        return parameters, mode
    """)


def _shared_source(
    recipe, feature_cols, *, history_feature_cols=None, categorical_feature_cols=(),
    history_only_feature_cols=(), grouped_ranker=False, log_target=False, rowwise=False, specialist=False,
    canonical_catboost=False, sparse_linear=False,
):
    features = tuple(recipe.feature_cols or ()) if feature_cols is None else tuple(feature_cols)
    if recipe.feature_cols is not None and set(features) != set(recipe.feature_cols):
        raise ValueError("Shared preprocessing requires exactly the registered feature set.")
    if not set(categorical_feature_cols) <= set(features):
        raise ValueError("Categorical columns must be registered features.")
    rolling = recipe.chronological and recipe.history_policy == ROLLING_OBSERVED
    if history_feature_cols is None:
        history_feature_cols = recipe.history_feature_cols
        if history_feature_cols is None:
            history_feature_cols = tuple(feature for feature in features if feature in recipe.feature_available_on)
    if not set(history_feature_cols) <= set(features):
        raise ValueError("History predictors must be registered features.")
    if recipe.history_feature_cols is not None and not set(history_feature_cols) <= set(recipe.history_feature_cols):
        raise ValueError("History predictors must match the registered history whitelist.")
    if history_only_feature_cols and (
        not rolling
        or not set(history_only_feature_cols) <= set(history_feature_cols) & recipe.feature_available_on.keys()
    ):
        raise ValueError("History-only predictors need rolling history and registered publication clocks.")
    history_features = tuple(dict.fromkeys([
        *([recipe.target_col] if recipe.task in {"regression", "ranking"} else []),
        *history_feature_cols,
    ])) if rolling else ()
    history_names = tuple(
        f"history__{column}__{summary}" for column in history_features
        for summaries in _HISTORY_SUMMARIES.values() for summary in summaries
    )
    if set(features) & set(history_names):
        raise ValueError("Derived history names must differ from registered feature names.")
    constants = {
        "TASK": recipe.task,
        "TARGET": recipe.target_col,
        "RECIPE_CLASSES": recipe.classes,
        "RECIPE_SEED": recipe.seed,
        "ORIGIN": recipe.origin_col,
        "GROUP": recipe.group_col,
        "OUTCOME": recipe.target_on_col,
        "AVAILABLE": recipe.available_on_col,
        "ROLLING": rolling,
        "PUBLICATION": {column: recipe.feature_available_on[column] for column in features
                        if column in recipe.feature_available_on},
        "HISTORY_LIMIT": recipe.history_max_origins,
        "HISTORY_COLUMNS": history_features,
        "HISTORY_SUMMARIES": _HISTORY_SUMMARIES,
        "HISTORY_ONLY_COLUMNS": tuple(history_only_feature_cols),
        "FEATURE_COLUMNS": features,
        "CATEGORICAL_COLUMNS": tuple(categorical_feature_cols),
        "VIEW_COLUMNS": tuple(dict.fromkeys([*features, *filter(None, (recipe.origin_col, recipe.group_col))])),
        "GROUPED_RANKER": grouped_ranker,
        "LOG_TARGET": log_target,
        "ROWWISE": rowwise,
        "SPECIALIST": specialist,
        "SPARSE_LINEAR": sparse_linear,
        "CANONICAL_CATBOOST": canonical_catboost,
        "HAS_REPAIR": False,
    }
    header = "\n".join(f"{name} = {value!r}" for name, value in constants.items())
    if specialist:
        return "\n\n".join((header, _PREPROCESSING))
    scoring = {"PRIMARY_METRIC": recipe.gate_metric or PRIMARY_METRIC[recipe.task],
               "THRESHOLD_POLICY": recipe.threshold_policy, "MISS_COST": recipe.miss_cost,
               "FALSE_ALARM_COST": recipe.false_alarm_cost, "CAPACITY": recipe.capacity}
    options = "\n".join(f"{name} = {value!r}" for name, value in scoring.items())
    return "\n\n".join((header, options, _PREPROCESSING, _CHRONOLOGICAL_BLOCKS, _INNER_VALIDATION, _STANDARD_SELECTION))


_TREE_GRID = dedent("""\
    def hyperparameter_candidates(context):
        rows = context["rows"]
        if rows < 1_500:
            rounds, depth = 96, 4
        elif context.get("compare_anchors"):
            # Three historical raw/residual trials share the per-fit budget with the grid.
            rounds, depth = 64, 4
        elif rows <= 20_000:
            rounds, depth = 224, 5
        elif rows < 25_000:
            rounds, depth = 336, 7
        else:
            # This budget also applies to the winner's full-data refit.
            rounds, depth = 64, 4
        leaf_size = max(6, min(64, int(np.sqrt(rows) / 4)))
        regimes = (
            (rounds, depth, leaf_size, 2.0, 0.08),
            (rounds // 2, max(2, depth - 2), 2 * leaf_size, 8.0, 0.04),
            (min(256, rounds + rounds // 2), min(8, depth + 2), max(2, leaf_size // 2), 0.25, 0.12),
        )
        candidates = [tree_parameters(*regime) for regime in regimes]
        if MAE_OBJECTIVE:
            candidates.append(dict(candidates[0], **MAE_OBJECTIVE))
        return tuple(candidates)
    """)


def _standard_estimator(family_id, task):
    classification = task in {"binary", "multiclass"}
    role = "Classifier" if classification else "Regressor"
    if family_id == "linear_regularized":
        # Keep the first option for unsplittable folds and deterministic exact ties.
        key = "C" if classification else "alpha"
        grid = (1.0, 0.05, 0.25, 4.0, 16.0) if classification else (0.5, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
        candidates = tuple({key: value} for value in grid)
        source = dedent(f"""\
            from scipy.sparse import hstack as sparse_hstack

            def hyperparameter_candidates(context):
                return {candidates!r}
            """)
        if classification:
            return source + dedent("""
                from sklearn.linear_model import LogisticRegression

                def candidate_estimator(context, parameters):
                    return LogisticRegression(max_iter=500, random_state=context['seed'], **parameters)
                """)
        return source + dedent("""
            from scipy.sparse import issparse, vstack
            from sklearn.linear_model import Ridge, RidgeCV

            def candidate_estimator(context, parameters):
                model = Ridge(**parameters)
                model.alpha_ = parameters["alpha"]
                return model

            def ridge_trial(matrix, targets, evaluation, candidates, score):
                if issparse(matrix):
                    combined = vstack((matrix, evaluation), format="csr")
                else:
                    combined = np.concatenate((matrix, evaluation))
                split = [(np.arange(len(targets)), np.arange(len(targets), combined.shape[0]))]

                def scorer(estimator, heldout, unused_targets):
                    return -score(estimator.predict(heldout))

                # The scorer holds the actual validation outcomes and knows the target transform.
                # RidgeCV's unused combined-data refit only needs finite placeholders for these rows.
                response = np.concatenate((targets, np.zeros(evaluation.shape[0])))
                search = RidgeCV(alphas=[row["alpha"] for row in candidates], cv=split, scoring=scorer)
                search.fit(combined, response)
                return -float(search.best_score_), {"alpha": float(search.alpha_)}
            """)
    if family_id == "hist_gbdt":
        module, estimator = "sklearn.ensemble", f"HistGradientBoosting{role}"
        parameters = ("max_iter=rounds, max_depth=depth, max_leaf_nodes=min(64, 2**depth), "
                      "min_samples_leaf=leaf_size, l2_regularization=penalty")
        options = "early_stopping=False, random_state=context['seed']"
        objectives = ("loss", "squared_error", "absolute_error")
    elif family_id == "lightgbm":
        module, estimator = "lightgbm", f"LGBM{role}"
        parameters = ("n_estimators=rounds, max_depth=depth, num_leaves=min(64, 2**depth), "
                      "min_child_samples=leaf_size, reg_lambda=penalty")
        options = "random_state=context['seed'], n_jobs=1, deterministic=True, force_col_wise=True, verbosity=-1"
        objectives = ("objective", "regression_l2", "regression_l1")
    elif family_id == "catboost":
        module, estimator = "catboost", f"CatBoost{role}"
        parameters = "iterations=rounds, depth=depth, l2_leaf_reg=penalty"
        options = ("random_seed=context['seed'], thread_count=1, allow_writing_files=False, "
                   "verbose=False, allow_const_label=True")
        objectives = ("loss_function", "RMSE", "MAE")
    elif family_id == "xgboost":
        module, estimator = "xgboost", f"XGB{role}"
        parameters = "n_estimators=rounds, max_depth=depth, min_child_weight=leaf_size / 4, reg_lambda=penalty"
        options = "random_state=context['seed'], n_jobs=1, tree_method='hist', verbosity=0"
        objectives = ("objective", "reg:squarederror", "reg:absoluteerror")
    else:
        raise ValueError(f"Unknown standard family {family_id!r}.")
    objective_key, squared_error, absolute_error = objectives
    mae = {}
    if task == "regression":
        parameters += f", {objective_key}={squared_error!r}"
        mae = {objective_key: absolute_error}
    return (
        f"from {module} import {estimator}\n\nMAE_OBJECTIVE = {mae!r}\n\n"
        f"def tree_parameters(rounds, depth, leaf_size, penalty, rate):\n"
        f"    return dict(learning_rate=rate, {parameters})\n\n"
        f"{_TREE_GRID}\n"
        f"def candidate_estimator(context, parameters):\n"
        f"    return {estimator}({options}, **parameters)\n"
    )


def build_standard_family_source(
    family_id, recipe: Recipe, feature_cols=None, *, history_feature_cols=None, categorical_feature_cols=(),
    history_only_feature_cols=(),
):
    """Render an estimator family with a bounded fit-time search and shared preprocessing."""
    source = _shared_source(
        recipe, feature_cols, history_feature_cols=history_feature_cols,
        categorical_feature_cols=categorical_feature_cols, history_only_feature_cols=history_only_feature_cols,
        log_target=recipe.task == "ranking", sparse_linear=family_id == "linear_regularized",
        rowwise=family_id == "linear_regularized", canonical_catboost=family_id == "catboost",
    )
    source += "\n\n" + _standard_estimator(family_id, recipe.task)
    source += dedent("""
        def make_estimator(context):
            parameters = context.get("hyperparameters")
            if parameters is None:
                parameters = hyperparameter_candidates(context)[0]
            return candidate_estimator(context, parameters)
        """)
    validate_candidate(source)
    return source


def _entrypoint(code, name, parameters, *, wildcard=False):
    try:
        tree = ast.parse(code)
    except (SyntaxError, TypeError, ValueError) as exc:
        raise KitchenSecurityError(f"{name} code could not be parsed.") from exc
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != name:
        raise KitchenSecurityError(f"Candidate code must define only {name}().")
    function = functions[0]
    args = function.args
    if (function.decorator_list or tuple(arg.arg for arg in args.args) != parameters
            or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults):
        raise KitchenSecurityError(f"{name} requires parameters {', '.join(parameters)}.")
    imported = {}
    for node in tree.body:
        if node is function:
            continue
        if not wildcard or not isinstance(node, (ast.Import, ast.ImportFrom)) or getattr(node, "level", 0):
            raise KitchenSecurityError(f"{name} only accepts explicit imports from its supported libraries.")
        for alias in node.names:
            if isinstance(node, ast.ImportFrom):
                path = f"{node.module}.{alias.name}"
                local = alias.asname or alias.name
            else:
                path = alias.name if alias.asname else alias.name.split(".", 1)[0]
                local = alias.asname or path
            if path.split(".", 1)[0] not in _WILDCARD_LIBRARIES or alias.name == "*":
                raise KitchenSecurityError(f"Unsupported {name} import: {alias.name}.")
            if local in (*parameters, "statsmodels_estimator") or local in imported and imported[local] != path:
                raise KitchenSecurityError(f"Conflicting {name} import: {local}.")
            imported[local] = path
    if any(isinstance(node, (ast.Global, ast.Nonlocal)) for node in ast.walk(function)):
        raise KitchenSecurityError(f"{name} cannot update module globals.")
    return tree, function, imported


def _resolve(expression, assignments):
    seen = set()
    while isinstance(expression, ast.Name) and expression.id in assignments:
        if expression.id in seen:
            raise KitchenSecurityError("An estimator assignment cannot be circular.")
        seen.add(expression.id)
        expression = assignments[expression.id]
    return expression


def _import_path(expression, imported, assignments):
    expression = _resolve(expression, assignments)
    if isinstance(expression, ast.Name):
        return imported.get(expression.id)
    if isinstance(expression, ast.Attribute):
        parent = _import_path(expression.value, imported, assignments)
        return f"{parent}.{expression.attr}" if parent else None
    return None


def _argument(call, name, index=0):
    return next((item.value for item in call.keywords if item.arg == name),
                call.args[index] if len(call.args) > index else None)


def _standard_constructor(path):
    module, _, name = path.rpartition(".")
    return (
        module.startswith("sklearn.") and name in {
            "Ridge", "RidgeCV", "LogisticRegression", "LogisticRegressionCV",
            "HistGradientBoostingRegressor", "HistGradientBoostingClassifier",
        }
        or module.split(".", 1)[0] in {"lightgbm", "catboost", "xgboost"} and name in {
            "LGBMModel", "LGBMRegressor", "LGBMClassifier", "CatBoost", "CatBoostRegressor",
            "CatBoostClassifier", "XGBModel", "XGBRegressor", "XGBClassifier",
        }
    )


def _meaningful_transform(expression, imported, assignments):
    expression = _resolve(expression, assignments)
    if not isinstance(expression, ast.Call):
        return False
    transformer = _import_path(expression.func, imported, assignments)
    if transformer == "sklearn.preprocessing.FunctionTransformer":
        function = _resolve(_argument(expression, "func"), assignments)
        return function is not None and not (isinstance(function, ast.Constant) and function.value is None)
    if transformer == "sklearn.preprocessing.StandardScaler":
        options = {item.arg: _resolve(item.value, assignments) for item in expression.keywords}
        return not all(
            isinstance(options.get(key), ast.Constant) and options[key].value is False
            for key in ("with_mean", "with_std")
        )
    return transformer is not None


def _factory_returns(body, assignments, imported, depth=0):
    """Trace local bindings through each branch that can produce the estimator."""
    if depth > 10:
        raise KitchenSecurityError("Estimator factory branches are nested too deeply.")
    assignments = dict(assignments)
    for index, statement in enumerate(body):
        if isinstance(statement, ast.Return):
            yield statement.value, assignments
            return
        if isinstance(statement, ast.If):
            tail = body[index + 1:]
            for branch in (statement.body, statement.orelse):
                yield from _factory_returns(branch + tail, assignments, imported, depth + 1)
            return
        if isinstance(statement, ast.Pass) or (
            isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            continue
        if isinstance(statement, ast.FunctionDef) and not statement.decorator_list:
            name, value = statement.name, statement
        elif isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            name, value = statement.targets[0].id, _resolve(statement.value, assignments)
        else:
            raise KitchenSecurityError("Estimator factories must use explicit local bindings and returns.")
        if name in imported or name in {"context", "statsmodels_estimator"}:
            raise KitchenSecurityError(f"Conflicting estimator assignment: {name}.")
        assignments[name] = value
    raise KitchenSecurityError("Each estimator factory branch must return an estimator.")


def _helper_bindings(helper, call, assignments):
    args = helper.args
    positional = [arg.arg for arg in (*args.posonlyargs, *args.args)]
    values = dict(zip(positional[len(positional) - len(args.defaults):], args.defaults, strict=True))
    values.update((arg.arg, value) for arg, value in zip(args.kwonlyargs, args.kw_defaults, strict=True) if value is not None)
    if len(call.args) > len(positional) or any(item.arg is None for item in call.keywords):
        raise KitchenSecurityError("Use explicit arguments to local estimator helpers.")
    values.update(zip(positional, call.args))
    values.update((item.arg, item.value) for item in call.keywords)
    return assignments | {name: _resolve(value, assignments) for name, value in values.items()}


def _estimator_architecture(expression, imported, assignments, nested=0):
    """Find the final learner through pipeline and model-selection wrappers."""
    if nested > 16:
        raise KitchenSecurityError("Estimator wrappers are nested too deeply.")
    expression = _resolve(expression, assignments)
    if isinstance(expression, ast.IfExp):
        return tuple(
            item for choice in (expression.body, expression.orelse)
            for item in _estimator_architecture(choice, imported, assignments, nested + 1)
        )
    if isinstance(expression, ast.Call):
        helper = _resolve(expression.func, assignments)
        if isinstance(helper, ast.FunctionDef):
            bindings = _helper_bindings(helper, expression, assignments)
            return tuple(
                item for value, scope in _factory_returns(helper.body, bindings, imported)
                for item in _estimator_architecture(value, imported, scope, nested + 1)
            )
    path = _import_path(expression.func, imported, assignments) if isinstance(expression, ast.Call) else None
    if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name):
        if expression.func.id == "statsmodels_estimator" and expression.func.id not in imported:
            path = _import_path(_argument(expression, "model_class"), imported, assignments)
            if not path or not path.startswith("statsmodels."):
                raise KitchenSecurityError("statsmodels_estimator requires a statsmodels model class.")
            return ((path, True),)
    if path is None:
        raise KitchenSecurityError("Return an explicit estimator or pipeline built from supported imports.")
    if path.startswith("statsmodels."):
        if expression.args or any(item.arg is None for item in expression.keywords):
            raise KitchenSecurityError("Use keyword model options or call statsmodels_estimator explicitly.")
        # Native statistical models take the design matrix and targets in their constructor.
        model_options = ast.Dict(
            keys=[ast.Constant(item.arg) for item in expression.keywords],
            values=[item.value for item in expression.keywords],
        )
        expression.args = [expression.func]
        expression.func = ast.Name(id="statsmodels_estimator", ctx=ast.Load())
        expression.keywords = [ast.keyword(arg="model_options", value=model_options)]
        return ((path, True),)

    module, _, name = path.rpartition(".")
    if module == "sklearn.pipeline" and name in {"Pipeline", "make_pipeline"}:
        if name == "Pipeline":
            steps = _resolve(_argument(expression, "steps"), assignments)
            if not isinstance(steps, (ast.List, ast.Tuple)) or any(
                not isinstance(step, (ast.List, ast.Tuple)) or len(step.elts) != 2 for step in steps.elts
            ):
                raise KitchenSecurityError("Pipeline requires explicit (name, estimator) steps.")
            steps = [step.elts[1] for step in steps.elts]
        else:
            steps = expression.args
        if not steps:
            raise KitchenSecurityError("Pipeline requires a final estimator.")
        choices = _estimator_architecture(steps[-1], imported, assignments, nested + 1)
        transformed = any(_meaningful_transform(step, imported, assignments) for step in steps[:-1])
        return tuple((path, distinct or transformed) for path, distinct in choices)
    if module.endswith("model_selection") and name in _MODEL_SELECTION_WRAPPERS:
        choices = _estimator_architecture(_argument(expression, "estimator"), imported, assignments, nested + 1)
        if any(path.rsplit(".", 1)[-1] in _RANKERS for path, _ in choices):
            raise KitchenSecurityError("Use a grouped ranker directly or as the last pipeline step.")
        return choices
    if module == "sklearn.base" and name == "clone":
        return _estimator_architecture(_argument(expression, "estimator"), imported, assignments, nested + 1)
    if module == "sklearn.ensemble" and name == "VotingRegressor":
        members = _resolve(_argument(expression, "estimators"), assignments)
        if isinstance(members, (ast.List, ast.Tuple)) and len(members.elts) == 1:
            member = members.elts[0]
            if isinstance(member, (ast.List, ast.Tuple)) and len(member.elts) == 2:
                return _estimator_architecture(member.elts[1], imported, assignments, nested + 1)
    if module in {"sklearn.multioutput", "sklearn.compose"} and name in {
        "MultiOutputRegressor", "MultiOutputClassifier", "TransformedTargetRegressor",
    }:
        base = _argument(expression, "regressor" if name == "TransformedTargetRegressor" else "estimator")
        choices = _estimator_architecture(base, imported, assignments, nested + 1)
        transformed = name == "TransformedTargetRegressor" and any(
            item.arg in {"func", "transformer"} and not (isinstance(item.value, ast.Constant) and item.value.value is None)
            for item in expression.keywords
        )
        return tuple((path, distinct or transformed) for path, distinct in choices)
    return ((path, not _standard_constructor(path)),)


def _estimator_identity(code):
    tree, factory, imported = _entrypoint(code, _FACTORY, ("context",), wildcard=True)
    choices = set()
    paths = set()
    for value, scope in _factory_returns(factory.body, {}, imported):
        for path, distinct in _estimator_architecture(value, imported, scope):
            if not distinct:
                raise KitchenSecurityError("Return a specialist distinct from the five standard families.")
            choices.add(path)
        paths.update(
            _import_path(node.func, imported, scope) for node in ast.walk(factory) if isinstance(node, ast.Call)
        )
    paths.discard(None)
    paths.update(choices)
    if not choices:
        raise KitchenSecurityError("make_estimator must return one explicit estimator or pipeline.")
    protocols = {_RANKERS.get(path.rsplit(".", 1)[-1]) for path in choices}
    if len(protocols) != 1:
        raise KitchenSecurityError("Estimator variants must use the same group inputs.")
    is_tree = any(candidate.startswith(tuple(module + "." for module in _TREE_MODULES)) for candidate in paths)
    return tree, factory, min(choices), is_tree, paths, frozenset(path.split(".", 1)[0] for path in imported.values())


_STATSMODELS_ADAPTER = dedent("""\
    from sklearn.base import BaseEstimator


    class statsmodels_estimator(BaseEstimator):
        def __init__(self, model_class, add_intercept=True, model_options=None, fit_options=None):
            self.model_class = model_class
            self.add_intercept = add_intercept
            self.model_options = model_options
            self.fit_options = fit_options

        def design_matrix(self, matrix):
            if self.add_intercept:
                return np.column_stack((np.ones(len(matrix)), matrix))
            return matrix

        def fit(self, matrix, targets):
            self.classes_ = np.unique(targets)
            model = self.model_class(targets, self.design_matrix(matrix), **(self.model_options or {}))
            self.result = model.fit(**(self.fit_options or {}))
            return self

        def predict(self, matrix):
            return self.result.predict(self.design_matrix(matrix))

        def predict_proba(self, matrix):
            values = np.asarray(self.predict(matrix))
            return np.column_stack((1 - values, values)) if values.ndim == 1 else values
    """)


def wildcard_kind(estimator_design_code):
    """Classify the statically bound specialist architecture."""
    _, _, _, is_tree, _, _ = _estimator_identity(estimator_design_code)
    return "tree" if is_tree else "non_tree"


def build_wildcard_source(
    estimator_design_code, recipe: Recipe, feature_cols=None, *, history_feature_cols=None, categorical_feature_cols=(),
    history_only_feature_cols=(), installed_libraries=None,
):
    """Install one independently proposed specialist behind the shared preprocessing."""
    tree, factory, path, is_tree, paths, libraries = _estimator_identity(estimator_design_code)
    if installed_libraries is not None and (missing := libraries - set(installed_libraries)):
        raise KitchenSecurityError(f"Wildcard libraries are not installed in the Kitchen: {', '.join(sorted(missing))}.")
    _, _, name = path.rpartition(".")
    ranker = _RANKERS.get(name)
    if ranker and recipe.task != "ranking":
        raise KitchenSecurityError(f"{name} requires a ranking task.")
    if ranker and not (recipe.origin_col or recipe.group_col):
        raise KitchenSecurityError(f"{name} requires an origin or a group column.")
    if "sklearn.calibration.CalibratedClassifierCV" in paths and recipe.chronological:
        raise KitchenSecurityError("Use a specialist without internal shuffled calibration on chronological data.")
    source = _shared_source(
        recipe, feature_cols, history_feature_cols=history_feature_cols, grouped_ranker=ranker,
        categorical_feature_cols=categorical_feature_cols, history_only_feature_cols=history_only_feature_cols,
        log_target=recipe.task == "ranking" and ranker is None,
        rowwise=not is_tree, specialist=True, canonical_catboost=ranker == "catboost",
    )
    # Scope library aliases to the factory so they cannot shadow the harness functions or constants.
    factory.body[:0] = [node for node in tree.body if node is not factory]
    if "statsmodels" in libraries:
        source += "\n\n" + _STATSMODELS_ADAPTER
    source += "\n\n" + ast.unparse(factory) + "\n"
    validate_candidate(source)
    return source


def build_feature_repair_source(parent_source, repair_code):
    """Replace only the pre-imputation feature hook in a shared pipeline."""
    validate_candidate(parent_source)
    tree, repair, _ = _entrypoint(repair_code, _REPAIR_HOOK, ("features", "frame", "context"))
    if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not repair
           for node in ast.walk(repair)):
        raise KitchenSecurityError("A feature repair must use one feature hook.")
    if any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(repair)):
        raise KitchenSecurityError("Use the preloaded np and pd modules in the feature hook.")
    parent = ast.parse(parent_source)
    replaced = False
    for index, node in enumerate(parent.body):
        if isinstance(node, ast.FunctionDef) and node.name == _REPAIR_HOOK:
            parent.body[index] = tree.body[0]
            replaced = True
        elif isinstance(node, ast.Assign) and any(
            isinstance(item, ast.Name) and item.id == "HAS_REPAIR" for item in node.targets
        ):
            node.value = ast.Constant(value=True)
    if not replaced:
        raise KitchenSecurityError("The selected parent does not use the shared feature hook.")
    source = ast.unparse(parent) + "\n"
    validate_candidate(source)
    return source


_CONVEX_BLEND = dedent("""\
    import numpy as np
    import pandas as pd
    from scipy.optimize import linprog, minimize
    from scipy.sparse import csr_matrix, eye, hstack, vstack
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold


    class BlendValidationSplitUnavailable(ValueError):
        pass


    def weight_holdout(frame, target_col, seed):
        labels = frame[target_col]
        counts = labels.groupby(labels, observed=True, sort=False).size()
        if len(counts) != 2 or counts.min() < 2:
            raise BlendValidationSplitUnavailable()
        if not BLEND_GROUP:
            count = min(3, int(counts.min()))
            return next(StratifiedKFold(count, shuffle=True, random_state=seed).split(frame, labels))

        groups = frame[BLEND_GROUP]
        support = frame[[target_col, BLEND_GROUP]].drop_duplicates()
        if support.groupby(target_col, observed=True).size().min() < 2:
            raise BlendValidationSplitUnavailable()
        count = min(3, groups.nunique())
        for train, valid in GroupKFold(count).split(frame, groups=groups):
            if labels.iloc[train].nunique() == 2 and labels.iloc[valid].nunique() == 2:
                return train, valid
        # Size-balanced folds can miss a rare class. Hold out one mixed group,
        # or one pure group per class. The support check keeps both classes in training.
        mixed = support.loc[support[BLEND_GROUP].duplicated(), BLEND_GROUP]
        held = mixed.iloc[:1] if len(mixed) else support.drop_duplicates(target_col)[BLEND_GROUP]
        valid = groups.isin(held).to_numpy()
        return np.flatnonzero(~valid), np.flatnonzero(valid)


    def internal_splits(frame, target_col, seed):
        if BLEND_WEIGHT_HOLDOUT:
            train, evaluation = weight_holdout(frame, target_col, seed)
            yield train, evaluation, None
            return
        if BLEND_ORIGIN:
            for train, valid, cutoff in chronological_blocks(frame, BLEND_ORIGIN, BLEND_OUTCOME, BLEND_AVAILABLE):
                # Rolling serving rebuilds history per origin for each component.
                # Bound only weight estimation, retaining full queries and eligible training rows.
                origins = frame[BLEND_ORIGIN].iloc[valid]
                dates = origins.drop_duplicates().sort_values()
                if len(dates) > 64:
                    selected = dates.iloc[np.linspace(0, len(dates) - 1, 64, dtype=int)]
                    valid = valid[origins.isin(selected).to_numpy()]
                yield train, valid, cutoff
            return
        if BLEND_MODE == "group_kfold":
            groups = frame[BLEND_GROUP]
            count = min(3, groups.nunique())
            indices = GroupKFold(n_splits=count).split(frame, groups=groups) if count >= 2 else ()
        elif BLEND_TASK in ("binary", "multiclass"):
            labels = frame[target_col]
            count = min(3, int(labels.value_counts().min()))
            indices = StratifiedKFold(count, shuffle=True, random_state=seed).split(frame, labels) if count >= 2 else ()
        else:
            count = min(3, len(frame))
            indices = KFold(count, shuffle=True, random_state=seed).split(frame) if count >= 2 else ()
        for train, evaluation in indices:
            yield train, evaluation, None


    def blend_history_before(history, cutoff, *, limited):
        origins = history[BLEND_ORIGIN]
        previous = origins.lt(cutoff) & history[BLEND_OUTCOME].lt(cutoff)
        if BLEND_AVAILABLE:
            clock = history[BLEND_AVAILABLE]
            previous &= clock.lt(cutoff) if BLEND_ROLLING else clock.le(cutoff)
        visible = history.loc[previous]
        if limited and BLEND_LIMIT is not None:
            allowed = visible[BLEND_ORIGIN].drop_duplicates().nlargest(BLEND_LIMIT)
            visible = visible.loc[visible[BLEND_ORIGIN].isin(allowed)]
        visible = visible.copy()
        for feature, clock in BLEND_PUBLICATION.items():
            if feature in visible and clock in visible:
                published = visible[clock].lt(cutoff)
                visible[feature] = visible[feature].where(published)
                visible[clock] = visible[clock].where(published)
        return visible.reset_index(drop=True)


    def component_context(context):
        settings = dict(context)
        history = settings.get("history_df")
        if history is not None:
            settings["history_df"] = history.copy(deep=True)
        if "classes" in settings:
            settings["classes"] = list(settings["classes"])
        if "feature_available_on" in settings:
            settings["feature_available_on"] = dict(settings["feature_available_on"])
        return settings


    def fit_components(train_df, target_col, context):
        return [fit_component(train_df.copy(deep=True), target_col, component_context(context))
                for fit_component, _ in COMPONENTS]


    def component_predictions(frame, states, context):
        outputs = []
        for (_, predict_component), state in zip(COMPONENTS, states, strict=True):
            values = np.asarray(predict_component(frame.copy(deep=True), state, component_context(context)),
                                dtype=float)
            if BLEND_TASK == "binary" and values.ndim == 2 and values.shape[1] == 2:
                values = values[:, 1]
            outputs.append(values)
        matrix = np.stack(outputs, axis=-1)
        if not np.isfinite(matrix).all():
            raise ValueError("Blend components must produce finite predictions.")
        return matrix


    def chronological_predictions(evaluation, states, context, history):
        batches = evaluation.groupby(BLEND_ORIGIN, sort=True).indices
        results = []
        positions = []
        for origin, indices in batches.items():
            earlier = blend_history_before(history, origin, limited=True) if history is not None else None
            batch_context = dict(context, history_df=earlier)
            batch_context.pop("history_cutoff", None)
            results.append(component_predictions(evaluation.iloc[indices].reset_index(drop=True), states, batch_context))
            positions.extend(indices)
        return np.concatenate(results, axis=0)[np.argsort(positions)]


    def oof_predictions(train_df, target_col, context):
        all_predictions, all_targets, all_groups = [], [], []
        # Rolling history preserves publication clocks. Otherwise the training frame
        # has the already-masked feature values and all clocks for label eligibility.
        history = context.get("history_df") if BLEND_ROLLING else train_df
        available_fields = BLEND_FEATURES
        if available_fields is None:
            unavailable = {target_col, BLEND_OUTCOME, BLEND_AVAILABLE, *BLEND_PUBLICATION.values()}
            available_fields = [column for column in train_df if column not in unavailable]
        for train, evaluation, cutoff in internal_splits(train_df, target_col, context.get("seed", BLEND_SEED)):
            training = train_df.iloc[train].reset_index(drop=True)
            later = train_df.iloc[evaluation]
            if cutoff is not None and BLEND_ROLLING:
                earlier = blend_history_before(history, cutoff, limited=False) if history is not None else None
                train_context = dict(context, history_df=earlier, history_cutoff=cutoff)
            else:
                train_context = context
            states = fit_components(training, target_col, train_context)
            inputs = later.loc[:, list(available_fields)].reset_index(drop=True)
            if cutoff is not None:
                predicted = chronological_predictions(inputs, states, context, history)
            else:
                predicted = component_predictions(inputs, states, context)
            all_predictions.append(predicted)
            all_targets.append(later[target_col].to_numpy())
            if BLEND_TASK == "ranking":
                all_groups.append(later[BLEND_ORIGIN or BLEND_GROUP].to_numpy())
        if not all_predictions:
            raise ValueError("Blend fitting requires at least one independent internal validation block.")
        groups = np.concatenate(all_groups) if all_groups else None
        return np.concatenate(all_predictions), np.concatenate(all_targets), groups


    def regression_weights(predictions, target):
        size, count = predictions.shape
        scale = max(1.0, np.max(np.abs(target)), np.max(np.abs(predictions)))
        design = csr_matrix(predictions / scale)
        errors = -eye(size, format="csr")
        upper = vstack([hstack([design, errors]), hstack([-design, errors])], format="csr")
        result = linprog(
            np.r_[np.zeros(count), np.ones(size)],
            A_ub=upper, b_ub=np.r_[target, -target] / scale,
            A_eq=csr_matrix(np.r_[np.ones(count), np.zeros(size)].reshape(1, -1)), b_eq=[1.0],
            bounds=(0.0, None), method="highs", options={"threads": 1},
        )
        return result, result.x[:count] if result.success else None


    def ranking_differences(predictions, targets, groups, capacity):
        parts, weights = [], []
        # Keep the original 64-pair budget per query. Include both sides of K
        # and internal top-K swaps, using all such pairs when they fit.
        pair_budget = 64
        for positions in pd.Series(groups).groupby(groups, sort=False).indices.values():
            ordered = positions[np.argsort(-targets[positions], kind="stable")]
            size = len(ordered)
            k = min(capacity, size)
            if size < 2 or targets[ordered[0]] == targets[ordered[-1]]:
                continue
            if k * (k - 1) // 2 + k * (size - k) <= pair_budget:
                top = np.arange(k)
                outside = np.arange(k, size)
            else:
                # Include ranks 1, 2 and K inside, and the closest and farthest challenger.
                top = np.r_[0, np.linspace(1, k - 1, min(k - 1, 7), dtype=int)]
                remaining = pair_budget - len(top) * (len(top) - 1) // 2
                outside = np.linspace(k, size - 1, min(size - k, remaining // len(top)), dtype=int)
            left, right = np.triu_indices(len(top), k=1)
            high = np.r_[top[left], np.repeat(top, len(outside))]
            low = np.r_[top[right], np.tile(outside, len(top))]
            discount = 1.0 / np.log2(high + 2) - np.where(low < k, 1.0 / np.log2(low + 2), 0.0)
            # Linear relevance and zero discount below K match the referee's DCG.
            high, low = ordered[high], ordered[low]
            gains = (targets[high] - targets[low]) / targets[ordered[0]] * discount
            distinct = gains > 0
            if distinct.any():
                parts.append(predictions[high[distinct]] - predictions[low[distinct]])
                # Equal query influence, as in the referee's average NDCG.
                gains = gains[distinct]
                weights.append(gains / gains.sum())
        if not parts:
            return np.empty((0, predictions.shape[-1])), np.empty(0)
        differences = np.concatenate(parts)
        scale = np.median(np.abs(differences))
        return differences / max(1e-6, scale), np.concatenate(weights)


    def optimal_weights(predicted, targets, groups, context):
        count = predicted.shape[-1]
        initial = np.full(count, 1.0/count)
        if BLEND_TASK == "regression":
            result, weights = regression_weights(predicted, targets.astype(float))
        else:
            data = predicted
            if BLEND_TASK == "ranking":
                data, swap_weights = ranking_differences(predicted, targets.astype(float), groups, context["capacity"])
                if not len(swap_weights):
                    return initial
            elif BLEND_TASK == "multiclass":
                classes = list(context["classes"])
                labels = [classes.index(label) for label in targets]
                data = predicted[np.arange(len(labels)), labels]
            else:
                positive = context.get("classes", (0, 1))[1]
                targets = (targets == positive).astype(float)

            def loss(weights):
                values = data @ weights
                if BLEND_TASK == "ranking":
                    return float(np.average(np.logaddexp(0.0, -values), weights=swap_weights))
                if BLEND_TASK == "multiclass":
                    return -float(np.mean(np.log(np.maximum(values, 1e-15))))
                return float(np.mean((values - targets)**2))

            result = minimize(loss, initial, method="SLSQP", bounds=[(0.0, 1.0)] * count,
                              constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                              options={"maxiter": 150, "ftol": 1e-12})
            weights = result.x
        if not result.success or not np.isfinite(weights).all() or (weights < -1e-10).any():
            raise ValueError("Convex weight fitting did not converge.")
        weights = np.maximum(weights, 0.0)
        weights /= weights.sum()
        # Put residual floating-point rounding on the largest coefficient.
        largest = np.argmax(weights)
        weights[largest] = 1.0 - np.delete(weights, largest).sum()
        return weights


    def fit(train_df, target_col, context):
        predictions, targets, groups = oof_predictions(train_df, target_col, context)
        weights = optimal_weights(predictions, targets, groups, context)
        states = fit_components(train_df, target_col, context)
        return {"blend_weights": weights, "states": states}


    def predict(eval_df, model_state, context):
        predictions = component_predictions(eval_df, model_state["states"], context)
        weights = model_state["blend_weights"]
        # Sum in fixed component order, independently of the batch dimensions.
        answer = predictions[..., 0] * weights[0]
        for index in range(1, len(weights)):
            answer += predictions[..., index] * weights[index]
        return np.clip(answer, 0.0, 1.0) if BLEND_TASK in ("binary", "multiclass") else answer
    """)


def _share_blend_history(components):
    """Bind identical generated history helpers once, with each pipeline's own recipe."""
    template = ast.parse(_HISTORY_PRIMITIVES)
    signature = [ast.dump(statement) for statement in template.body]
    matches = []
    for component in components:
        for start, node in enumerate(component.body):
            if isinstance(node, ast.FunctionDef) and node.name == "numeric_matrix":
                block = component.body[start:start + len(signature)]
                if [ast.dump(statement) for statement in block] == signature:
                    matches.append((component, start))
                    break
    if len(matches) < 2:
        return ""

    # Every external binding is explicit. A repaired feature hook or specialist
    # still sees precisely its own clocks, limits, columns and library aliases.
    arguments = ("np, pd, date, timedelta, ORIGIN, OUTCOME, AVAILABLE, GROUP, "
                 "PUBLICATION, HISTORY_COLUMNS, HISTORY_SUMMARIES, HISTORY_LIMIT")
    names = ", ".join(node.name if isinstance(node, ast.FunctionDef) else node.targets[0].id
                      for node in template.body)
    factory = "blend_history_primitives"
    source = (f"def {factory}({arguments}):\n{indent(ast.unparse(template), '    ')}\n"
              f"    return {names}")
    for component, start in matches:
        component.body[start:start + len(signature)] = ast.parse(f"{names} = {factory}({arguments})").body
    return source


def build_convex_blend_source(component_sources, recipe: Recipe, component_ids=None, *, feature_cols=None):
    """Embed two or three pipelines and optimize weights on held-out predictions within training.

    Static binary empirical calibration uses one group-disjoint or stratified split.
    Chronological recipes validate on up to three contiguous blocks in the latter
    half of training, scoring up to 64 complete origins per block and refitting
    on all earlier outcomes available before each block.
    The weight objective is MAE, Brier, log loss or pairwise logistic loss, respectively.
    The pairwise loss is a convex surrogate for discrete ranking metrics.
    """
    sources = tuple(component_sources)
    if not 2 <= len(sources) <= 3 or len(set(sources)) != len(sources):
        raise ValueError("A blend requires two or three distinct component sources.")
    if component_ids is not None and (len(component_ids) != len(sources) or len(set(component_ids)) != len(sources)):
        raise ValueError("Blend component IDs must distinguish all component sources.")
    features = recipe.feature_cols if feature_cols is None else tuple(feature_cols)
    view = None if features is None else tuple(dict.fromkeys([
        *features, *filter(None, (recipe.origin_col, recipe.group_col)),
    ]))
    constants = {
        "BLEND_TASK": recipe.task,
        "BLEND_MODE": recipe.split_mode,
        "BLEND_WEIGHT_HOLDOUT": (
            recipe.task == "binary" and not recipe.chronological
            and recipe.threshold_policy == EMPIRICAL_CALIBRATION
        ),
        "BLEND_ORIGIN": recipe.origin_col if recipe.chronological else None,
        "BLEND_GROUP": recipe.group_col,
        "BLEND_AVAILABLE": recipe.available_on_col,
        "BLEND_OUTCOME": recipe.target_on_col,
        "BLEND_LIMIT": recipe.history_max_origins,
        "BLEND_PUBLICATION": recipe.feature_available_on,
        "BLEND_ROLLING": recipe.history_policy == ROLLING_OBSERVED,
        "BLEND_FEATURES": view,
        "BLEND_SEED": recipe.seed,
    }
    parts = ["from __future__ import annotations"]
    parts.append("\n".join(f"{name} = {value!r}" for name, value in constants.items()))
    components = []
    for source in sources:
        validate_candidate(source)
        component = ast.parse(source)
        component.body = [node for node in component.body if not (
            isinstance(node, ast.ImportFrom) and node.module == "__future__"
        )]
        if any(isinstance(node, ast.Global) for node in ast.walk(component)):
            raise KitchenSecurityError("A blend component must keep its runtime state inside fit().")
        components.append(component)
    if len(components) == 3:
        parts.append(_share_blend_history(components))
    component_names = []
    for index, component in enumerate(components):
        name = f"component_{index}"
        component_names.append(name)
        parts.append(f"def {name}():\n{indent(ast.unparse(component), '    ')}\n    return fit, predict")
    parts.append("COMPONENTS = (" + ", ".join(f"{name}()" for name in component_names) + ")")
    parts.extend((_CHRONOLOGICAL_BLOCKS, _CONVEX_BLEND))
    source = "\n\n".join(parts) + "\n"
    validate_candidate(source)
    return source
