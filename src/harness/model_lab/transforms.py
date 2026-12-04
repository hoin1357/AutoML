"""Declarative, day-resolution operations on reviewed observations before the development split."""

from bisect import bisect_left, bisect_right
from calendar import isleap
from collections import defaultdict
import math
from datetime import datetime, timedelta, timezone
from statistics import fmean, pstdev
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from harness.contracts.common import Contract, ID, ISODate, Text
from . import rows

Number = Annotated[float, Field(ge=-rows.NUMERIC_BOUND, le=rows.NUMERIC_BOUND)]
Column = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Reduction = Literal["sum", "mean", "count", "max"]


class GrainAggregation(Contract):
    group_by: list[Text] = Field(max_length=8)
    date_column: Text
    aggregations: dict[Text, Reduction] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def distinct_roles(self) -> Self:
        keys = [*self.group_by, self.date_column]
        if len(set(keys)) != len(keys) or set(keys) & self.aggregations.keys():
            raise ValueError("Grain keys must be distinct from the aggregated measures.")
        return self


class JoinKeys(Contract):
    table_id: ID
    left_on: list[Text] = Field(min_length=1, max_length=8)
    right_on: list[Text] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def check_keys(self) -> Self:
        if len(self.left_on) != len(self.right_on) or any(
            len(set(keys)) != len(keys) for keys in (self.left_on, self.right_on)
        ):
            raise ValueError("Each join needs corresponding, distinct key columns.")
        return self


class AsOfJoin(JoinKeys):
    availability_column: Text | None = None
    known_in_advance: bool = False
    origin_time_column: Text | None = None

    @model_validator(mode="after")
    def require_clock(self) -> Self:
        if not self.availability_column and not self.known_in_advance:
            raise ValueError("As-of joins require a publication clock or documented advance knowledge.")
        if self.origin_time_column and not self.availability_column:
            raise ValueError("An intraday decision needs a corresponding publication timestamp.")
        return self


class TemporalFeature(Contract):
    column: Column
    operation: Literal[
        "lag",
        "date_lag",
        "rolling_mean",
        "rolling_sum",
        "rolling_max",
        "rolling_std",
        "rolling_zero_rate",
        "rolling_diff",
        "rolling_ratio",
        "rolling_ewma",
        "same_weekday_mean",
        "calendar_dow",
        "calendar_is_weekend",
        "calendar_month",
        "calendar_day_of_month",
        "calendar_week_sin",
        "calendar_week_cos",
        "calendar_year_sin",
        "calendar_year_cos",
        "calendar_elapsed_days",
    ]
    source: Text | None = None
    lag: Annotated[int, Field(ge=1, le=3660)] | None = None
    window: Annotated[int, Field(ge=1, le=3660)] | None = None
    clock: Literal["target_on", "available_on"] | None = None
    calendar_from: Literal["origin", "target_on"] = "origin"
    fill_value: Number | None = None
    anchor: ISODate | None = None

    @model_validator(mode="after")
    def correct_parameters(self) -> Self:
        if (self.anchor is not None) != (self.operation == "calendar_elapsed_days"):
            raise ValueError("An explicit anchor date is required only for elapsed calendar days.")
        if self.operation.startswith("calendar_"):
            if any(v is not None for v in (self.source, self.lag, self.window, self.clock, self.fill_value)):
                raise ValueError("Calendar fields use only the registered decision or scheduled target date.")
        elif self.operation == "date_lag":
            if not self.source or self.lag is None or self.window is not None:
                raise ValueError("A date lag needs a source and a positive number of calendar days.")
        elif (
            not self.source
            or (self.operation == "lag" and self.window is not None)
            or (self.operation != "lag" and (self.window is None or self.lag is not None))
        ):
            raise ValueError("A historical input needs a source and a positive lag or rolling window.")
        return self


class OutcomeHistory(Contract):
    origin_close_basis: Text | None = None
    final_mode: Literal["frozen", "rolling"] = "frozen"

    @model_validator(mode="after")
    def check_basis(self) -> Self:
        if self.origin_close_basis is not None and not self.origin_close_basis.strip():
            raise ValueError("An end-of-origin-day close needs a documented availability basis.")
        return self


class TargetTransform(Contract):
    mode: Literal["identity", "threshold_exceeded"] = "identity"
    threshold: Number | None = None
    train_quantile: Annotated[float, Field(ge=0, le=1)] | None = None

    @model_validator(mode="after")
    def choice(self) -> Self:
        count = sum(value is not None for value in (self.threshold, self.train_quantile))
        if count != int(self.mode == "threshold_exceeded"):
            raise ValueError(
                "Choose exactly one fixed threshold or training quantile for threshold_exceeded."
            )
        return self


def key(record, columns):
    result = tuple(record[name] for name in columns)
    if any(value is None for value in result):
        raise ValueError("A declared join or grain key is missing.")
    return result


def reduce_values(operation, values):
    if operation == "count":
        return sum(value is not None for value in values)
    if any(v is None for v in values):
        return None  # An incomplete group cannot silently become a smaller measured total.
    numbers = list(map(rows._number, values))
    return {"sum": math.fsum, "mean": fmean, "max": max}[operation](numbers)


def instant(value):
    """Keep the supplied offset for business dates and compare publication instants in UTC."""
    if not isinstance(value, str) or len(value) < 17 or value[10] != "T":
        raise ValueError("Use an ISO timestamp with its UTC offset for intraday decisions.")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("An intraday decision or publication needs an explicit UTC offset.")
    return parsed


def materialize(recipe, tables, projection):
    obs = recipe.observation_table
    raw = {
        name: [dict(zip((c.name for c in tab.columns), values, strict=True)) for values in tab.records]
        for name, tab in tables.items()
        if not recipe.sources[name].inventory_only
    }
    observations = raw[obs]
    group = recipe.grain_aggregation
    links = [*recipe.joins, *(recipe.asof_joins or [])]
    decision_column = next((link.origin_time_column for link in recipe.asof_joins or [] if link.origin_time_column), None)
    uses_closed_inputs = any(
        item.table_id == obs and recipe.sources[obs].columns[item.column].availability == "after_close"
        for feature in recipe.features for item in feature.inputs
    )
    if group:
        buckets = defaultdict(list)
        seen = set()
        for record in observations:
            origin, available, target = (
                rows._date(record[k]) for k in (recipe.origin, recipe.available_on, recipe.target_on)
            )
            if not available <= origin < target:
                raise ValueError("Raw observation is unavailable at origin or its outcome is already known.")
            raw_key = key(record, [*recipe.identity, recipe.origin])
            if raw_key in seen:
                raise ValueError("Duplicate raw observation at its declared grain before aggregation.")
            seen.add(raw_key)
            buckets[key(record, [*group.group_by, group.date_column])].append(record)
        needed = {col for table, col in projection if table == obs} | {
            col for link in links for col in link.left_on
        }
        needed.update(link.origin_time_column for link in recipe.asof_joins or [] if link.origin_time_column)
        observations = []
        for batch in buckets.values():
            rolled = {}
            for name in needed:
                values = [record[name] for record in batch]
                if name == recipe.available_on:
                    rolled[name] = max(values)
                elif name in group.aggregations:
                    # A missing source outcome makes the final label unknown, even for a count target.
                    rolled[name] = (
                        None
                        if name == recipe.target and None in values
                        else reduce_values(group.aggregations[name], values)
                    )
                elif len(set(values)) != 1:
                    raise ValueError(f"Ambiguous grain for {name}; declare a reduction or use a finer grain.")
                else:
                    rolled[name] = values[0]
            observations.append(rolled)

    indices = {}
    for link in links:
        index = defaultdict(dict)
        clock = getattr(link, "availability_column", None)
        for row in raw[link.table_id]:
            versions = index[key(row, link.right_on)]
            if getattr(link, "origin_time_column", None):
                published = instant(row[clock]).astimezone(timezone.utc).isoformat(timespec="microseconds")
            else:
                published = rows._date(row[clock]).isoformat() if clock else ""
            if published in versions:
                raise ValueError("Duplicate lookup key and publication vintage.")
            versions[published] = row
        indices[link.table_id] = {k: (sorted(v), v) for k, v in index.items()}

    for row in observations:
        origin = rows._date(row[recipe.origin]).isoformat()
        available = rows._date(row[recipe.available_on]).isoformat()
        decision = instant(row[decision_column]) if decision_column else None
        if decision and decision.date().isoformat() != origin:
            raise ValueError("The declared decision instant must fall on the observation's business date.")
        if decision and uses_closed_inputs and available >= origin:
            raise ValueError("A same-day close date cannot establish availability before an intraday decision.")
        joined = {obs: row}
        for link in links:
            entry = indices[link.table_id].get(key(row, link.left_on))
            if entry is None:
                raise ValueError(f"No matching external or static key for {link.table_id}.")
            vintages, versions = entry
            cutoff = origin
            exact_column = getattr(link, "origin_time_column", None)
            if exact_column:
                cutoff = decision.astimezone(timezone.utc).isoformat(timespec="microseconds")
            # A daily edition of unknown release hour can support an intraday origin only on a later day.
            date_only_at_intraday_origin = decision and not exact_column and getattr(link, "availability_column", None)
            search = bisect_left if date_only_at_intraday_origin else bisect_right
            position = search(vintages, cutoff) - 1
            if position < 0:
                raise ValueError(f"External value for {link.table_id} is available only after origin.")
            vintage = vintages[position]
            release_day = (
                instant(vintage).astimezone(decision.tzinfo).date().isoformat() if exact_column else vintage
            )
            available = max(available, release_day)
            joined[link.table_id] = versions[vintage]
        out = {(name, col): joined[name][col] for name, col in projection}
        out[obs, recipe.available_on] = available
        yield out


def threshold_for(recipe, observations):
    transform = recipe.target_transform
    if not transform or transform.mode == "identity":
        return None, None
    if transform.threshold is not None:
        return transform.threshold, {"mode": "fixed", "threshold": transform.threshold}
    cutoff = min(f.train_end for f in recipe.folds)
    first_validation = recipe.folds[0].validation_start
    obs = recipe.observation_table
    values = sorted(
        rows._number(r[obs, recipe.target])
        for r in observations
        if r[obs, recipe.target_on] <= cutoff
        and r[obs, recipe.origin] < first_validation
        and r[obs, recipe.target] is not None
    )
    if not values:
        raise ValueError("No resolved training targets before the first validation for the quantile.")
    position = transform.train_quantile * (len(values) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    threshold = values[lower] + (position - lower) * (values[upper] - values[lower])
    return threshold, {
        "mode": "train_quantile",
        "threshold": threshold,
        "quantile": transform.train_quantile,
        "train_end": cutoff,
        "resolved_training_rows": len(values),
    }


def _calendar_value(feature, event):
    operation = feature.operation
    if operation == "calendar_elapsed_days":
        return (event - rows._date(feature.anchor)).days
    if operation in {"calendar_week_sin", "calendar_week_cos"}:
        phase = math.tau * event.weekday() / 7
    elif operation in {"calendar_year_sin", "calendar_year_cos"}:
        elapsed = event.timetuple().tm_yday - 1
        phase = math.tau * elapsed / (366 if isleap(event.year) else 365)
    else:
        return {
            "calendar_dow": event.weekday(),
            "calendar_is_weekend": int(event.weekday() >= 5),
            "calendar_month": event.month,
            "calendar_day_of_month": event.day,
        }[operation]
    return math.sin(phase) if operation.endswith("_sin") else math.cos(phase)


def _history_batch(feature, event, dates, history, stop):
    operation = feature.operation
    if operation == "date_lag":
        # Ordinals can represent an out-of-range requested date without attempting to construct it.
        ordinal = event.toordinal() - feature.lag
        if ordinal < 1:
            return []
        requested = (event - timedelta(days=feature.lag)).isoformat()
        index = bisect_left(dates, requested, hi=stop)
        return history[index : index + 1] if index < stop and dates[index] == requested else []
    if operation == "lag":
        lag = feature.lag or 1
        return history[stop - lag : stop - lag + 1] if stop >= lag else []
    window = feature.window
    if operation in {"rolling_diff", "rolling_ratio"}:
        size = 2 * window
        return history[stop - size : stop] if stop >= size else []
    return history[max(0, stop - window) : stop]


def _history_value(feature, values):
    operation = feature.operation
    if operation in {"rolling_diff", "rolling_ratio"}:
        earlier = fmean(values[: feature.window])
        recent = fmean(values[feature.window :])
        if operation == "rolling_diff":
            return recent - earlier
        if earlier:
            return recent / earlier
        if feature.fill_value is not None:
            return feature.fill_value
        raise ValueError(f"Temporal feature {feature.column} has a zero comparison mean.")
    if operation == "rolling_ewma":
        alpha = 2 / (feature.window + 1)
        result = values[0]
        for value in values[1:]:
            result += alpha * (value - result)
        return result
    return {
        "lag": lambda vs: vs[0],
        "date_lag": lambda vs: vs[0],
        "rolling_mean": fmean,
        "same_weekday_mean": fmean,
        "rolling_sum": math.fsum,
        "rolling_max": max,
        "rolling_std": pstdev,
        "rolling_zero_rate": lambda vs: sum(v == 0 for v in vs) / len(vs),
    }[operation](values)


def add_temporal(recipe, observations, identity, *, include_final_history=False):
    obs = recipe.observation_table
    outcome_history = recipe.outcome_history
    rolling_final = include_final_history and outcome_history and outcome_history.final_mode == "rolling"
    groups = defaultdict(list)
    for row in observations:
        groups[tuple(row[obs, k] for k in identity if k != recipe.origin)].append(row)
    for group in groups.values():
        group.sort(key=lambda r: r[obs, recipe.origin])
        if len({r[obs, recipe.origin] for r in group}) != len(group):
            raise ValueError("Temporal history requires one row per object and origin.")
        for feature in recipe.temporal_features:
            calendar = feature.operation.startswith("calendar_")
            outcome = feature.source == recipe.target
            includes_close = outcome and outcome_history and outcome_history.origin_close_basis is not None
            by_weekday = feature.operation == "same_weekday_mean"
            histories = defaultdict(list)
            if not calendar:
                for past in group:
                    if outcome:
                        clock, value = past[obs, recipe.target_on], past[obs, recipe.target]
                        if value is None or (not rolling_final and clock >= recipe.holdout_start):
                            continue
                    else:
                        clock, value = past[obs, recipe.origin], past["model_input", feature.source]
                    bucket = rows._date(clock).weekday() if by_weekday else 0
                    histories[bucket].append(
                        (
                            clock,
                            past[obs, recipe.origin],
                            value,
                            clock if outcome else past[obs, recipe.available_on],
                        )
                    )
            indexed = {}
            for bucket, history in histories.items():
                history.sort(key=lambda v: (v[0], v[1]))
                dates = [value[0] for value in history]
                if feature.operation == "date_lag" and len(set(dates)) != len(dates):
                    raise ValueError("An exact calendar lag needs one historical value per object and date.")
                indexed[bucket] = (dates, history)
            for row in group:
                origin = row[obs, recipe.origin]
                event = rows._date(
                    row[obs, recipe.target_on if feature.calendar_from == "target_on" else recipe.origin]
                )
                if calendar:
                    value = _calendar_value(feature, event)
                else:
                    dates, history = indexed.get(event.weekday() if by_weekday else 0, ([], []))
                    search = bisect_right if includes_close else bisect_left
                    stop = search(dates, origin)
                    batch = _history_batch(feature, event, dates, history, stop)
                    if not batch:
                        if feature.fill_value is None:
                            raise ValueError(
                                f"No resolved history for {feature.column} at origin; specify a cold-start fill."
                            )
                        value = feature.fill_value
                    else:
                        values = [rows._number(v[2]) for v in batch]
                        use_clock = max(v[3] for v in batch)
                        if use_clock > origin or (outcome and not includes_close and use_clock >= origin):
                            raise ValueError(
                                "Temporal feature attempted to read a future or unresolved value."
                            )
                        row[obs, recipe.available_on] = max(row[obs, recipe.available_on], use_clock)
                        value = _history_value(feature, values)
                row["model_input", feature.column] = rows._number(value)
