"""Project reviewed local CSV sources into a time-safe Model Lab dataset and ontology."""

import csv
from dataclasses import dataclass
from datetime import date
import io
from itertools import chain, pairwise
import math
from pathlib import Path
from statistics import median
import tempfile
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_serializer, model_validator

from harness.contracts.common import Contract, ID, ISODate, Text
from harness._artifact_io import json_bytes, publish_staged_directory, read_artifact_bytes, sha256
from harness.service_ontology.catalog import Availability, ServiceOntology, SourceTable

from . import rows
from .contract import DecisionPolicy, Family, FeatureGroups, LabFold, LabGate, LabSpec, Task, read_rows, validate_ontology
from . import transforms


_MODEL_ENTITY = "model_input"
_FEATURE_NAME = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
_NUMBER = Annotated[float, Field(ge=-rows.NUMERIC_BOUND, le=rows.NUMERIC_BOUND)]
_MODEL_TIME = {"static", "known_in_advance", "after_close"}


class ColumnMeaning(Contract):
    meaning: Text
    availability: Availability
    availability_basis: Text | None = None
    data_type: rows.ColumnType | None = None

    @model_serializer(mode="wrap")
    def serialize_meaning(self, handler):
        value = handler(self)
        if self.data_type is None:
            value.pop("data_type", None)
        return value


class SourceMeaning(Contract):
    grain: Text
    source_url: Text
    license: Text | None = None
    inventory_only: bool = False
    columns: dict[str, ColumnMeaning] = Field(default_factory=dict, max_length=256)


class StaticJoin(transforms.JoinKeys):
    """Exact time-invariant lookup."""


class FeatureInput(Contract):
    table_id: ID
    column: Text


class OnboardFeature(Contract):
    column: _FEATURE_NAME
    meaning: Text
    operation: Literal["value", "sum", "difference", "product", "ratio"] = "value"
    inputs: list[FeatureInput] = Field(min_length=1, max_length=8)
    fill_value: _NUMBER | str | None = None

    @model_validator(mode="after")
    def check_inputs(self) -> Self:
        n = len(self.inputs)
        if ((self.operation == "value" and n != 1)
                or (self.operation in {"difference", "ratio"} and n != 2)
                or (self.operation in {"sum", "product"} and n < 2)):
            raise ValueError("The number of input columns does not match the feature operation.")
        return self


class _SourceMapping(Contract):
    service_id: ID
    service_name: Text
    scope: Text
    task_id: ID
    task: Task
    observation_table: ID
    identity: list[Text] = Field(min_length=1, max_length=8)
    origin: Text
    available_on: Text
    target_on: Text
    target: Text
    sources: dict[ID, SourceMeaning] = Field(min_length=1, max_length=12)
    joins: list[StaticJoin] = Field(default_factory=list, max_length=11)
    features: list[OnboardFeature] = Field(default_factory=list, max_length=rows.MAX_FEATURES)
    grain_aggregation: transforms.GrainAggregation | None = None
    asof_joins: list[transforms.AsOfJoin] | None = Field(default=None, max_length=11)
    temporal_features: list[transforms.TemporalFeature] | None = Field(default=None, max_length=rows.MAX_FEATURES)
    outcome_history: transforms.OutcomeHistory | None = None
    target_transform: transforms.TargetTransform | None = None
    holdout_start: ISODate
    holdout_boundary: Literal["target_on"] | None = None

    @model_validator(mode="after")
    def check_references(self) -> Self:
        rows.columns_for(_csv_layout(self), "development")
        active = {name for name, source in self.sources.items() if not source.inventory_only}
        if self.observation_table not in active or _MODEL_ENTITY in self.sources:
            raise ValueError("Select a declared observation table and avoid reserved table ID model_input.")
        links = [*self.joins, *(self.asof_joins or [])]
        intraday_origins = {link.origin_time_column for link in self.asof_joins or [] if link.origin_time_column}
        if len(intraday_origins) > 1:
            raise ValueError("An observation has one decision instant across all external sources.")
        joined = {item.table_id for item in links}
        if len(joined) != len(links) or joined != active - {self.observation_table}:
            raise ValueError("Every lookup table needs exactly one join from the observation table.")
        clocks = {self.origin, self.available_on, self.target_on, self.target}
        if len(clocks) != 4 or len(set(self.identity)) != len(self.identity) or (
            {self.available_on, self.target_on, self.target} & set(self.identity)
        ):
            raise ValueError("Origin, availability, target date and outcome must have separate roles.")
        for feature in self.features:
            for item in feature.inputs:
                if item.table_id not in active or (
                    item.table_id == self.observation_table and item.column in clocks | set(self.identity)
                ):
                    raise ValueError(f"Feature {feature.column} cannot use an identity, a clock, the outcome or an inactive source.")
        group = self.grain_aggregation
        if group and (self.target not in group.aggregations or group.date_column in {self.available_on, self.target}
                      or set(group.group_by) & clocks or set(group.aggregations) & (clocks-{self.target})):
            raise ValueError("Register the target reduction, business date and separate grain dimensions.")
        if self.target_transform and self.target_transform.mode=="threshold_exceeded" and self.task!="binary":
            raise ValueError("Threshold events require a binary lab task.")
        base_names = {f.column for f in self.features}
        for f in self.temporal_features or []:
            if f.source and (f.source not in base_names | {self.target} or self.target in base_names):
                raise ValueError("Temporal sources must be the measured outcome or an approved base feature.")
            if f.source and f.clock not in (None, "target_on" if f.source==self.target else "available_on"):
                raise ValueError("Future target history cannot use the feature availability clock.")
        if self.outcome_history:
            if not any(f.source == self.target for f in self.temporal_features or []):
                raise ValueError("Outcome history options require a declared outcome-derived temporal feature.")
            if self.outcome_history.origin_close_basis and intraday_origins:
                raise ValueError("An intraday issue needs exact outcome release timestamps to use origin-day outcomes.")
        return self


class PreparationRecipe(_SourceMapping):
    """Reviewed source mapping and holdout seal for v3 contract design."""

    cohort_max_lead_days: Annotated[int, Field(ge=1, le=36500)] | None = None


class OnboardRecipe(_SourceMapping):
    """Compatibility contract for recorded pre-v3 onboarding requests."""

    feature_groups: FeatureGroups | None = None
    decision_policy: DecisionPolicy | None = None
    rule_baselines: list[_FEATURE_NAME] | None = None
    folds: list[LabFold] = Field(min_length=2, max_length=8)
    capacity: Annotated[int, Field(ge=1, le=100)] = 20
    baseline_feature: _FEATURE_NAME | None = None
    gate: LabGate
    families: list[Family] = Field(min_length=2, max_length=5)
    trials: Annotated[int, Field(ge=2, le=32)] = 12

    @model_validator(mode="after")
    def check_legacy_experiment(self) -> Self:
        _lab_spec(self)
        return self


@dataclass(frozen=True)
class _Column:
    name: str
    data_type: str
    nullable: bool


@dataclass(frozen=True)
class _Table:
    path: Path
    digest: str
    columns: tuple[_Column, ...]
    records: list[tuple[str | None, ...]]


def _classify(values):
    observed = [value for value in values if value is not None]
    if not observed:
        return "text"
    if any(rows.LEADING_ZERO_CODE.fullmatch(value) for value in observed):
        return "text"
    try:
        for value in observed:
            rows._number(value)
        return "number"
    except ValueError:
        pass
    try:
        for value in observed:
            rows._date(value)
        return "date"
    except ValueError:
        pass
    try:
        for value in observed:
            transforms.instant(value)
        return "timestamp"
    except ValueError:
        return "text"


def _check_sources(sources):
    if not isinstance(sources, dict) or not 1 <= len(sources) <= 12 or _MODEL_ENTITY in sources:
        raise ValueError("Provide one to twelve named local CSV sources.")
    if any(not isinstance(name, str) or not rows.ROW_ID.fullmatch(name) for name in sources):
        raise ValueError("Invalid source table identifier.")


def _check_header(header, table_id):
    if (not 1 <= len(header) <= 256 or len({name.casefold() for name in header}) != len(header)
            or any(not name.strip() or len(name) > 200 or not name.isprintable() for name in header)):
        raise ValueError(f"Source {table_id} has invalid or duplicate headers.")


def _load_sources(sources, *, data_by_table=None):
    _check_sources(sources)
    snapshots = data_by_table or {}
    if not snapshots.keys() <= sources.keys():
        raise ValueError("Supplied source snapshots must match declared local sources.")
    tables = {}
    for table_id, path in sources.items():
        path = Path(path)
        data = snapshots[table_id] if table_id in snapshots else read_artifact_bytes(path, limit=rows.MAX_BYTES)
        if not isinstance(data, bytes) or not 0 < len(data) <= rows.MAX_BYTES:
            raise ValueError(f"Invalid source snapshot size for {table_id}.")
        try:
            reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
            header = next(reader, [])
            _check_header(header, table_id)
            records = []
            for line in reader:
                if len(line) != len(header) or len(records) >= rows.MAX_ROWS:
                    raise ValueError(f"Source {table_id} has invalid row width or exceeds the row limit.")
                records.append(tuple(value if value.strip() else None for value in line))
        except (UnicodeError, csv.Error) as exc:
            raise ValueError(f"Source {table_id} must be a valid UTF-8 CSV.") from exc
        if not records:
            raise ValueError(f"Source {table_id} has no data rows.")
        columns = tuple(_Column(name, _classify(values), None in values)
                        for name, values in zip(header, zip(*records), strict=True))
        tables[table_id] = _Table(path, sha256(data), columns, records)
    return tables


def _structural_statistics(values, data_type):
    """Profile approved values locally, retaining only shape and value classes."""
    if len(values) < 2:
        return {}
    parse = {"date": rows._date, "timestamp": transforms.instant, "number": rows._number}.get(data_type)
    if parse:
        values = [parse(value) for value in values]
    distinct = set(values)
    result = {"distinct_count": len(distinct), "cardinality_ratio": len(distinct) / len(values)}
    if data_type in {"date", "timestamp"}:
        result["monotonic"] = all(left <= right for left, right in pairwise(values)) or all(
            left >= right for left, right in pairwise(values)
        )
        timeline = sorted(distinct)
        if len(timeline) > 1:
            result["median_step_seconds"] = median(
                (right - left).total_seconds() for left, right in pairwise(timeline)
            )
    if data_type == "number":
        result["integer_like"] = all(value.is_integer() for value in distinct)
        result["nonnegative"] = all(value >= 0 for value in distinct)
        result["binary"] = distinct == {0, 1}
        if result["integer_like"] and len(distinct) == len(values):
            result["monotonic"] = all(left < right for left, right in pairwise(values)) or all(
                left > right for left, right in pairwise(values)
            )
    return result


def inspect_sources(sources: dict[str, Path], *, include_missing_rates: bool = False, stream: bool = False) -> dict:
    """Return no source values. Streaming is opt-in for the pipeline's development snapshots."""
    if include_missing_rates or stream:
        from harness.broker.capabilities import reserved_identifier

        _check_sources(sources)
        for table_id, path in sources.items():
            source = Path(path)
            reserved_parent = any(part.lower() in {"holdout", "hold-out", "hold_out", "sealed", "eval",
                                                    "evaluation", "reserved", "test"}
                                  for part in source.parts[:-1])
            if reserved_parent or reserved_identifier(source.name) or reserved_identifier(table_id):
                raise ValueError("Only development sources may supply consultation missing rates.")
    if stream:
        from ._source_profile import profile_csv

        return {"schema_version": "model-lab-source-profile.v1", "tables": [
            profile_csv(table_id, Path(path), include_missing_rates) for table_id, path in sources.items()
        ]}
    tables = []
    for table_id, table in _load_sources(sources).items():
        columns = []
        for i, col in enumerate(table.columns):
            item = {"name": col.name, "data_type": col.data_type, "nullable": col.nullable}
            if include_missing_rates:
                observed = [row[i] for row in table.records if row[i] is not None]
                item["missing_rate"] = (len(table.records) - len(observed)) / len(table.records)
                if not reserved_identifier(col.name):
                    statistics = _structural_statistics(observed, col.data_type)
                    if statistics:
                        item["column_profile"] = statistics
            columns.append(item)
        tables.append({"table_id": table_id, "rows": len(table.records), "sha256": table.digest, "columns": columns})
    return {"schema_version": "model-lab-source-profile.v1", "tables": tables}


def _source_type(recipe, columns, table, name):
    declared = recipe.sources[table].columns.get(name)
    if declared and declared.data_type:
        return declared.data_type
    return {"number": "numeric", "text": "string"}.get(columns[table][name].data_type)


def _feature_type(recipe, columns, feature):
    item = feature.inputs[0]
    group = recipe.grain_aggregation
    if feature.operation != "value" or (
        group and item.table_id == recipe.observation_table and item.column in group.aggregations
    ):
        return "numeric"
    return _source_type(recipe, columns, item.table_id, item.column)


def _target_type(recipe, columns):
    if _derived_outcome(recipe):
        return "numeric"
    return _source_type(recipe, columns, recipe.observation_table, recipe.target)


def _check_inputs(recipe, tables):
    columns = {table_id: {col.name: col for col in table.columns} for table_id, table in tables.items()}
    obs = recipe.observation_table
    if (
        not {recipe.origin, recipe.available_on, recipe.target_on, recipe.target, *recipe.identity}
        <= columns[obs].keys()
    ):
        raise ValueError("Observation keys, dates and outcome must exist in the observation CSV.")
    for table_id, source in recipe.sources.items():
        if not source.columns.keys() <= columns[table_id].keys():
            raise ValueError(f"Source {table_id} maps columns absent from its CSV.")
    target = recipe.sources[obs].columns.get(recipe.target)
    target_source_type = _source_type(recipe, columns, obs, recipe.target)
    transform = recipe.target_transform
    threshold = transform and transform.mode == "threshold_exceeded"
    counted_target = recipe.grain_aggregation and recipe.grain_aggregation.aggregations[recipe.target] == "count"
    needs_number = threshold or recipe.task in {"regression", "ranking"} or any(
        feature.source == recipe.target for feature in recipe.temporal_features or ()
    )
    if (target is None or target.availability != "after_outcome" or target_source_type is None
            or needs_number and not (counted_target or target_source_type == "numeric")):
        raise ValueError("Declare an observed outcome compatible with the task and marked after_outcome.")
    if (
        recipe.outcome_history
        and recipe.outcome_history.origin_close_basis
        and not (target.availability_basis or "").strip()
    ):
        raise ValueError("Document the source's outcome release timing before using origin-day outcomes.")

    def known_key(name, *, scheduled=False):
        prop = recipe.sources[obs].columns.get(name)
        if prop is None:
            return not scheduled and name in {*recipe.identity, recipe.origin}
        if prop.availability in {"known_in_advance", "static"}:
            return not scheduled or bool(prop.availability_basis)
        return not scheduled and prop.availability == "after_close" and bool(prop.availability_basis)

    group = recipe.grain_aggregation
    if group:
        if not ({group.date_column, *group.group_by} | set(group.aggregations)) <= columns[obs].keys():
            raise ValueError("Unknown aggregation measure or grain key.")
        if (
            columns[obs][group.date_column].data_type != "date"
            or not known_key(group.date_column, scheduled=group.date_column == recipe.target_on)
            or any(not known_key(k) for k in group.group_by)
        ):
            raise ValueError("Grain keys must be known at origin.")
        for name, op in group.aggregations.items():
            if op != "count" and _source_type(recipe, columns, obs, name) != "numeric":
                raise ValueError("A numeric aggregation requires a numeric source.")
    if any(f.calendar_from == "target_on" for f in recipe.temporal_features or []) and not known_key(
        recipe.target_on, scheduled=True
    ):
        raise ValueError("A calendar feature for the target date needs a pre-known scheduled date.")
    asof = {link.table_id: link for link in recipe.asof_joins or []}
    for link in [*recipe.joins, *asof.values()]:
        if (
            not set(link.left_on) <= columns[obs].keys()
            or not set(link.right_on) <= columns[link.table_id].keys()
        ):
            raise ValueError(f"Join keys are absent for source {link.table_id}.")
        forbidden = {recipe.target, recipe.available_on}
        if link.table_id not in asof or not known_key(recipe.target_on, scheduled=True):
            forbidden.add(recipe.target_on)
        if set(link.left_on) & forbidden:
            raise ValueError("Join keys cannot depend on the future outcome or availability clock.")
        for name in link.left_on:
            meaning = recipe.sources[obs].columns.get(name)
            if meaning is None and name in {*recipe.identity, recipe.origin}:
                continue
            if (
                meaning is None
                or meaning.availability not in _MODEL_TIME
                or (meaning.availability == "after_close" and not meaning.availability_basis)
            ):
                raise ValueError("Observation join keys must be known at the decision origin.")
        for name in link.right_on:
            meaning = recipe.sources[link.table_id].columns.get(name)
            if link.table_id in asof and meaning is None:
                raise ValueError("External lookup keys require a declared meaning and time role.")
            if meaning is not None and meaning.availability not in {"static", "known_in_advance"}:
                raise ValueError("Lookup join keys must be static or known at the decision origin.")
        if link.table_id in asof and link.availability_column:
            clock = columns[link.table_id].get(link.availability_column)
            if link.origin_time_column:
                decision = columns[obs].get(link.origin_time_column)
                declared = recipe.sources[obs].columns.get(link.origin_time_column)
                if (
                    decision is None
                    or decision.data_type != "timestamp"
                    or not known_key(link.origin_time_column)
                    or declared is None
                    or not declared.availability_basis
                ):
                    raise ValueError("Declare the intraday decision clock and its availability basis.")
            expected_type = "timestamp" if link.origin_time_column else "date"
            if clock is None or clock.data_type != expected_type:
                raise ValueError("Publication and decision clocks need matching date or timestamp precision.")
    feature_types = {}
    for feature in recipe.features:
        for item in feature.inputs:
            col = columns[item.table_id].get(item.column)
            prop = recipe.sources[item.table_id].columns.get(item.column)
            counted = group and item.table_id == obs and group.aggregations.get(item.column) == "count"
            clocked = item.table_id in asof and asof[item.table_id].availability_column
            if (
                col is None
                or prop is None
                or not (prop.availability in _MODEL_TIME or (clocked and prop.availability == "at_event"))
            ):
                raise ValueError(f"Feature {feature.column} lacks a source available at model time.")
            source_type = _source_type(recipe, columns, item.table_id, item.column)
            if not counted and (source_type is None or feature.operation != "value" and source_type != "numeric"):
                raise ValueError(f"Feature {feature.column} needs a compatible source type for its operation.")
            if prop.availability == "after_close" and not (prop.availability_basis or clocked):
                raise ValueError(
                    f"Feature {feature.column} requires evidence for closed-period availability."
                )
            if item.table_id in asof:
                if not asof[item.table_id].availability_column and (
                    prop.availability not in {"known_in_advance", "static"} or not prop.availability_basis
                ):
                    raise ValueError(
                        "Advance-published external features need documented prior availability."
                    )
            elif item.table_id != obs and (prop.availability != "static" or not prop.availability_basis):
                raise ValueError(f"Lookup feature {feature.column} requires a documented static value.")
        data_type = _feature_type(recipe, columns, feature)
        if feature.fill_value is not None:
            rows._value(feature.fill_value, data_type)
        feature_types[feature.column] = data_type
    for feature in recipe.temporal_features or ():
        if feature.source in feature_types and feature_types[feature.source] != "numeric":
            raise ValueError(f"Temporal feature {feature.column} requires numeric history.")
    return feature_types | {rows.LABEL: _target_type(recipe, columns)}


def _projection(recipe):
    obs = recipe.observation_table
    primary = [(obs, name) for name in dict.fromkeys((*_identity(recipe), recipe.origin, recipe.available_on,
                                                       recipe.target_on, recipe.target))]
    return list(dict.fromkeys(primary + [(item.table_id, item.column) for feature in recipe.features
                                         for item in feature.inputs]))


def _identity(recipe):
    group = recipe.grain_aggregation
    if group is None:
        return recipe.identity
    return group.group_by if group.date_column == recipe.origin else [*group.group_by, group.date_column]


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _ensure_key(frame, keys, table_id):
    if frame[keys].isna().any().any() or frame.duplicated(subset=keys).any():
        raise ValueError(f"Source {table_id} has a missing or duplicate declared key.")


def _materialize(recipe, tables):
    if recipe.grain_aggregation or recipe.asof_joins:
        return transforms.materialize(recipe, tables, _projection(recipe))
    try:
        import pandas as pd
        import duckdb
    except ImportError as exc:
        raise ValueError("Install the model-lab dependencies to prepare source CSVs.") from exc
    frames = {
        name: pd.DataFrame.from_records(table.records, columns=[col.name for col in table.columns], coerce_float=False)
        for name, table in tables.items() if not recipe.sources[name].inventory_only
    }
    obs = recipe.observation_table
    identity = list(dict.fromkeys((*recipe.identity, recipe.origin)))
    _ensure_key(frames[obs], identity, obs)
    projection = _projection(recipe)
    for link in recipe.joins:
        _ensure_key(frames[link.table_id], link.right_on, link.table_id)
    aliases = {name: f"t{index}" for index, name in enumerate(frames)}
    selected = [f"{aliases[table]}.{_quote(col)}" for table, col in projection]
    selected.extend(f"{aliases[link.table_id]}.{_quote(link.right_on[0])} IS NOT NULL" for link in recipe.joins)
    query = "SELECT " + ", ".join(selected) + f" FROM {aliases[obs]}"
    for link in recipe.joins:
        rhs = aliases[link.table_id]
        on = " AND ".join(f"{aliases[obs]}.{_quote(left)} = {rhs}.{_quote(right)}"
                          for left, right in zip(link.left_on, link.right_on, strict=True))
        query += f" LEFT JOIN {rhs} ON {on}"
    with duckdb.connect(database=":memory:", config={"enable_external_access": "false"}) as conn:
        for name, frame in frames.items():
            conn.register(aliases[name], frame)
        results = conn.execute(query).fetchall()
    if len(results) != len(frames[obs]) or any(not all(values[len(projection):]) for values in results):
        raise ValueError("Static lookup must match each observation exactly once without dropping or duplicating rows.")
    return (dict(zip(projection, values[:len(projection)], strict=True)) for values in results)


def _feature_value(feature, observation, data_type="numeric"):
    samples = [observation[item.table_id, item.column] for item in feature.inputs]
    values = [feature.fill_value if value is None else value for value in samples]
    if any(value is None for value in values):
        raise ValueError(f"Feature {feature.column} has missing data and no approved fill value.")
    values = [rows._value(value, data_type) for value in values]
    if feature.operation == "value":
        return values[0]
    if feature.operation == "sum":
        result = math.fsum(values)
    elif feature.operation == "difference":
        result = values[0] - values[1]
    elif feature.operation == "product":
        result = math.prod(values)
    elif values[1] == 0:
        raise ValueError(f"Feature {feature.column} has a zero denominator.")
    else:
        result = values[0] / values[1]
    return rows._number(result)


def _split(recipe, observations, threshold=None, column_types=None):
    column_types = column_types or {}
    cutoff = date.fromisoformat(recipe.holdout_start)
    development, final, prediction = [], [], []
    blocked = 0
    holdout_availability = {}
    ranking_outcomes = {}
    ids = set()
    for row in observations:
        obs = recipe.observation_table
        origin, available, target_on = map(rows._date, (row[obs, name] for name in (
            recipe.origin, recipe.available_on, recipe.target_on,
        )))
        if not available <= origin < target_on:
            raise ValueError("Each row must have model inputs available at origin and its outcome later.")
        if recipe.task == "ranking" and ranking_outcomes.setdefault(origin, target_on) != target_on:
            raise ValueError("All candidates in an origin need the same ranking outcome date.")
        target_boundary = recipe.holdout_boundary == "target_on"
        if not target_boundary and origin < cutoff <= target_on:
            blocked += 1
            continue
        identity = [row[obs, column] for column in _identity(recipe)]
        row_id = sha256(json_bytes([recipe.service_id, recipe.task_id, identity, origin.isoformat()]))[:32]
        if row_id in ids:
            raise ValueError("The generated observation identity is duplicated.")
        ids.add(row_id)
        features = tuple(
            row[_MODEL_ENTITY, feature.column] if recipe.temporal_features else
            _feature_value(feature, row, column_types.get(feature.column, "numeric"))
            for feature in recipe.features
        ) + tuple(row[_MODEL_ENTITY, feature.column] for feature in recipe.temporal_features or ())
        label = row[obs, recipe.target]
        if label is not None:
            label = rows._value(label, column_types.get(rows.LABEL, "numeric"))
            if threshold is not None:
                label = int(label > threshold)
        metadata = (row_id, origin.isoformat(), available.isoformat(), target_on.isoformat())
        split_day = target_on if target_boundary else origin
        if split_day < cutoff:
            if label is None:
                raise ValueError("Development origins require a resolved outcome.")
            development.append((*metadata, label, *features))
        else:
            labeled = label is not None
            if holdout_availability.setdefault(origin, labeled) != labeled:
                raise ValueError("A held-out origin mixes available and unresolved outcomes.")
            prediction.append((*metadata, *features))
            if labeled:
                final.append((*metadata, label, *features))
    for values in (development, final, prediction):
        values.sort(key=lambda row: (row[1], row[3], row[0]))
    return development, final, prediction, blocked


def _lab_spec(recipe, column_types=None):
    return LabSpec.model_validate(
        {
            **recipe.model_dump(
                mode="json",
                include={
                    "service_id",
                    "task_id",
                    "task",
                    "folds",
                    "holdout_start",
                    "capacity",
                    "baseline_feature",
                    "gate",
                    "families",
                    "trials",
                    "decision_policy",
                    "feature_groups",
                    "rule_baselines",
                },
            ),
            "target": (
                {"entity_id": _MODEL_ENTITY, "property": "decision_outcome"}
                if _derived_outcome(recipe)
                else {"entity_id": recipe.observation_table, "property": recipe.target}
            ),
            "features": [
                {"column": item.column, "entity_id": _MODEL_ENTITY, "property": item.column}
                for item in [*recipe.features, *(recipe.temporal_features or [])]
            ],
            **({"holdout_boundary": recipe.holdout_boundary} if recipe.holdout_boundary else {}),
            **({"column_types": column_types} if column_types else {}),
        }
    )


def _derived_outcome(recipe):
    return recipe.grain_aggregation or (recipe.target_transform and recipe.target_transform.mode != "identity")


def _csv_layout(recipe, column_types=None):
    return {
        "features": [{"column": field.column} for field in [*recipe.features, *(recipe.temporal_features or [])]],
        "task": recipe.task, "holdout_start": recipe.holdout_start, "holdout_boundary": recipe.holdout_boundary,
        "column_types": column_types,
    }


def _ontology(recipe, tables, target_receipt=None, *, column_types=None, prepared=False):
    column_types = column_types or {}
    obs = recipe.observation_table
    links = [*recipe.joins, *(recipe.asof_joins or [])]
    external = {item.table_id: item for item in recipe.asof_joins or []}
    keys = {
        item.table_id: list(
            dict.fromkeys(
                [
                    *item.right_on,
                    *([item.availability_column] if getattr(item, "availability_column", None) else []),
                ]
            )
        )
        for item in links
    }
    keys[obs] = list(dict.fromkeys((*recipe.identity, recipe.origin)))
    inventory, entities = [], []
    for table_id, table in tables.items():
        source = recipe.sources[table_id]
        properties = []
        columns = []
        for col in table.columns:
            annotated = source.columns.get(col.name)
            meaning = annotated.meaning if annotated is not None else f"Unclassified source column {col.name}"
            data_type = annotated.data_type if annotated and annotated.data_type else col.data_type
            columns.append(
                {"name": col.name, "data_type": col.data_type, "meaning": meaning, "nullable": col.nullable}
            )
            properties.append(
                {
                    "name": col.name,
                    "data_type": data_type,
                    "meaning": meaning,
                    "availability": annotated.availability if annotated else "unknown",
                    "availability_basis": annotated.availability_basis if annotated else None,
                    "sources": [{"table_id": table_id, "column": col.name}],
                    **({"role": "key"} if prepared and col.name in keys.get(table_id, ()) else {}),
                }
            )
        inventory.append(
            SourceTable.model_validate(
                {
                    "table_id": table_id,
                    "source_url": source.source_url,
                    "asset": table.path.name,
                    "table": table_id,
                    "status": "profiled",
                    "grain": source.grain,
                    "columns": columns,
                    "rows": len(table.records),
                    "sha256": table.digest,
                    "license": source.license,
                    "external_reference_id": table_id if table_id in external else None,
                }
            ).model_dump(mode="json")
        )
        entities.append(
            {
                "entity_id": table_id,
                "description": source.grain,
                "grain": source.grain,
                "status": "defined" if source.inventory_only else "materialized",
                "key": keys.get(table_id, []),
                "properties": properties,
            }
        )
    projected = [
        {
            "name": "row_id",
            "meaning": "Stable opaque observation identifier",
            "data_type": "text",
            "availability": "static",
            **({"role": "key"} if prepared else {}),
            "transformation": "Digest of service, task, observation key and origin",
            "derived_from": [
                {"entity_id": obs, "property": k} for k in dict.fromkeys([*_identity(recipe), recipe.origin])
            ],
        }
    ]
    for feature in recipe.features:
        availability = [
            recipe.sources[item.table_id].columns[item.column].availability for item in feature.inputs
        ]
        has_release = any(
            i.table_id in external and external[i.table_id].availability_column for i in feature.inputs
        )
        use_time = (
            "after_close"
            if has_release or "after_close" in availability
            else ("known_in_advance" if "known_in_advance" in availability else "static")
        )
        projected.append(
            {
                "name": feature.column,
                "meaning": feature.meaning,
                "data_type": column_types.get(feature.column, "number"),
                "availability": use_time,
                **({"role": "feature"} if prepared else {}),
                "availability_basis": f"Validated by the row-level {recipe.available_on} cutoff and approved source roles",
                "transformation": feature.operation
                + (" with explicit missing-value fill" if feature.fill_value is not None else "")
                + (
                    f"; group reductions {recipe.grain_aggregation.aggregations}"
                    if recipe.grain_aggregation
                    else ""
                ),
                "derived_from": [
                    {"entity_id": item.table_id, "property": item.column} for item in feature.inputs
                ],
            }
        )
    for f in recipe.temporal_features or []:
        base = next((b for b in recipe.features if b.column == f.source), None)
        refs = (
            [i.model_dump() for i in base.inputs]
            if base
            else [
                {
                    "table_id": obs,
                    "column": (
                        recipe.target
                        if f.source
                        else (recipe.target_on if f.calendar_from == "target_on" else recipe.origin)
                    ),
                }
            ]
        )
        availability_basis = "Only earlier released observations or a pre-known calendar date"
        if f.source == recipe.target and recipe.outcome_history:
            history = recipe.outcome_history
            if history.origin_close_basis:
                availability_basis = f"Outcomes may include the origin-day close. {history.origin_close_basis}"
            if history.final_mode == "rolling":
                availability_basis += " In sealed evaluation, each forecast uses only outcomes released by its issue."
        projected.append(
            {
                "name": f.column,
                "meaning": f.operation,
                "data_type": "number",
                "availability": "after_close" if f.source else "known_in_advance",
                **({"role": "feature"} if prepared else {}),
                "availability_basis": availability_basis,
                "sources": refs,
                "transformation": f.model_dump_json(exclude_none=True),
            }
        )
    if _derived_outcome(recipe):
        projected.append(
            {
                "name": "decision_outcome",
                "meaning": "Observed outcome at the decision grain",
                "data_type": "number",
                "availability": "after_outcome",
                "derived_from": [{"entity_id": obs, "property": recipe.target}],
                "transformation": str(
                    {
                        "reduction": (
                            recipe.grain_aggregation.aggregations[recipe.target]
                            if recipe.grain_aggregation
                            else None
                        ),
                        "threshold": target_receipt,
                    }
                ),
            }
        )
    grain = (
        " × ".join([*recipe.grain_aggregation.group_by, recipe.grain_aggregation.date_column])
        if recipe.grain_aggregation
        else recipe.sources[obs].grain
    )
    entities.append(
        {
            "entity_id": _MODEL_ENTITY,
            "description": "Selected, time-safe model inputs",
            "grain": grain,
            "status": "materialized",
            "key": ["row_id"],
            "properties": projected,
        }
    )
    ontology = ServiceOntology.model_validate(
        {
            "service_id": recipe.service_id,
            "service_name": recipe.service_name,
            "scope": recipe.scope,
            "inventory": inventory,
            "entities": entities,
            "relationships": [
                {
                    "relationship_id": f"lookup-{index}",
                    "from_entity": obs,
                    "to_entity": link.table_id,
                    "meaning": (
                        "Latest eligible publication at origin"
                        if link.table_id in external
                        else "Approved static lookup at the observation grain"
                    ),
                    "cardinality": "N:1",
                    "status": "validated",
                    "keys": [
                        {"from_property": left, "to_property": right}
                        for left, right in zip(link.left_on, link.right_on, strict=True)
                    ],
                    "evidence": (
                        "Every resulting observation matched one edition released by its origin; duplicate key and release pairs rejected."
                        if link.table_id in external
                        else f"Non-missing unique lookup keys and exact coverage of {len(tables[obs].records)} observations"
                    ),
                }
                for index, link in enumerate(links, start=1)
            ],
            "external_references": [
                {
                    "reference_id": link.table_id,
                    "name": link.table_id,
                    "url": recipe.sources[link.table_id].source_url,
                    "status": "joined",
                    "rationale": "Reviewed decision-time enrichment",
                    "join_or_blocker": str(list(zip(link.left_on, link.right_on))),
                    "evidence": (
                        (f"{link.availability_column} <= {link.origin_time_column or recipe.origin}")
                        if link.availability_column
                        else "documented advance publication"
                    ),
                    "license": recipe.sources[link.table_id].license,
                    "relationship_ids": [f"lookup-{index}"],
                }
                for index, link in enumerate(links, 1)
                if link.table_id in external
            ],
            "actions": (
                [
                    {
                        "action_id": "review-decision",
                        "entity_id": _MODEL_ENTITY,
                        "description": recipe.scope,
                        "required_properties": ["row_id"],
                        "kind": "read_only_review",
                        "required_permission": "service_operator",
                        "provenance": [recipe.task_id, grain],
                    }
                ]
                if recipe.grain_aggregation or getattr(recipe, "decision_policy", None) or external
                else []
            ),
        }
    )
    return ontology, inventory


def _csv(spec, scope, data, *, target_column=rows.LABEL, cohort_column=None):
    if not data:
        return None
    plan = spec.model_dump(mode="json") if isinstance(spec, LabSpec) else spec
    headers = rows.columns_for(plan, scope)
    headings = tuple(target_column if name == rows.LABEL else name for name in headers)
    if cohort_column:
        headings = (*headings, cohort_column)
        data = ((*row, row[3]) for row in data)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(headings)
    writer.writerows(data)
    content = stream.getvalue().encode("utf-8")
    if not isinstance(spec, LabSpec):
        rows.read_rows(content, plan, scope=scope, target_column=target_column, cohort_column=cohort_column)
        return content
    parsed = read_rows(content, spec, scope=scope)
    if scope == "development":
        from ._onboard_validation import _partitions

        _partitions(parsed, plan)
    return content


def _prepare_rows(recipe, tables, *, include_final_history=False, development_only=False, column_types=None):
    """Apply the same registered clock and feature operations in onboarding and final replay."""
    if column_types is None:
        column_types = _check_inputs(recipe, tables)
    observations = list(_materialize(recipe, tables))
    obs = recipe.observation_table
    cutoff = date.fromisoformat(recipe.holdout_start)
    for row in observations:
        origin, available, target = (
            rows._date(row[obs, name]) for name in (recipe.origin, recipe.available_on, recipe.target_on)
        )
        if not available <= origin < target:
            raise ValueError("Each row must have model inputs available at origin and its outcome later.")
        if development_only and target >= cutoff:
            raise ValueError("A development-only source includes a held-out or crossing observation.")
        if recipe.temporal_features:
            for feature in recipe.features:
                row[_MODEL_ENTITY, feature.column] = _feature_value(feature, row, column_types[feature.column])
    threshold, target_receipt = transforms.threshold_for(recipe, observations)
    if recipe.temporal_features:
        history_keys = recipe.grain_aggregation.group_by if recipe.grain_aggregation else recipe.identity
        transforms.add_temporal(
            recipe, observations, history_keys, include_final_history=include_final_history
        )
    return (*_split(recipe, observations, threshold, column_types), target_receipt)


def _write_prepared(output, files):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".onboard-", dir=output.parent, ignore_cleanup_errors=True) as temp:
        staged = Path(temp) / "result"
        staged.mkdir()
        for name, content in files.items():
            if content is not None:
                path = staged / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        publish_staged_directory(staged, output)


def prepare_data(sources: dict[str, Path], recipe: PreparationRecipe | dict, output_dir: Path) -> dict:
    """Materialize approved data and lineage for v3 split and contract design."""
    recipe = recipe if isinstance(recipe, PreparationRecipe) else PreparationRecipe.model_validate(recipe)
    output = Path(output_dir)
    if output.exists():
        raise ValueError("Use a new directory for each source materialization.")
    if set(sources) != recipe.sources.keys():
        raise ValueError("Supplied files must match the approved source names exactly.")
    if recipe.target_transform and recipe.target_transform.train_quantile is not None:
        raise ValueError("A training-quantile threshold requires registered folds before materialization.")
    target = "decision_outcome" if _derived_outcome(recipe) else recipe.target
    feature_cols = [item.column for item in [*recipe.features, *(recipe.temporal_features or [])]]
    cohort = "cohort_on" if recipe.holdout_boundary == "target_on" else None
    if (cohort is None) != (recipe.cohort_max_lead_days is None):
        raise ValueError("A target-date holdout boundary requires cohort_max_lead_days.")
    if target in rows.METADATA or target in feature_cols:
        raise ValueError("The prepared outcome must have a distinct column name.")
    if cohort in {target, *feature_cols}:
        raise ValueError("The prepared cohort clock must have a distinct column name.")
    tables = _load_sources(sources)
    types = _check_inputs(recipe, tables)
    development, final, prediction, blocked, target_receipt = _prepare_rows(recipe, tables, column_types=types)
    if not development:
        raise ValueError("Source materialization produced no development rows.")
    if cohort and any((rows._date(row[3]) - rows._date(row[1])).days > recipe.cohort_max_lead_days
                      for row in chain(development, prediction)):
        raise ValueError("A prepared observation exceeds the registered cohort lead time.")
    lexical = {name: kind for name, kind in types.items() if kind != "numeric"}
    layout = _csv_layout(recipe, lexical)
    ontology, inventory = _ontology(recipe, tables, target_receipt, column_types=lexical, prepared=True)
    files = {
        "ontology.json": json_bytes(ontology.model_dump(mode="json")), "inventory.json": json_bytes(inventory),
        "development.csv": _csv(layout, "development", development, target_column=target, cohort_column=cohort),
        "prediction.csv": _csv(layout, "prediction", prediction, cohort_column=cohort),
        "private/holdout.csv": _csv(layout, "final", final, target_column=target, cohort_column=cohort),
    }
    digests = {name: sha256(content) for name, content in files.items() if content is not None}
    receipt = {
        "schema_version": "model-lab-prepared-data.v1", "status": "DATA_PREPARED", "task": recipe.task,
        "service_id": recipe.service_id, "task_id": recipe.task_id, "ontology_sha256": ontology.digest(),
        "target_col": target, "feature_cols": feature_cols,
        "column_types": {(target if key == rows.LABEL else key): value for key, value in lexical.items()},
        "row_id_col": "row_id", "origin_col": "origin", "available_on_col": "available_on", "target_on_col": "target_on",
        "holdout_start": recipe.holdout_start, "holdout_sha256": digests.get("private/holdout.csv"),
        "development_rows": len(development), "holdout_rows": len(final), "prediction_rows": len(prediction),
        "crossing_rows_excluded": blocked, "files": digests,
    }
    if target_receipt:
        receipt["target_transform"] = target_receipt
    if cohort:
        receipt.update(cohort_on_col=cohort, cohort_max_lead_days=recipe.cohort_max_lead_days)
    _write_prepared(output, {**files, "materialization.json": json_bytes(receipt)})
    return receipt


def onboard(
    sources: dict[str, Path],
    recipe: OnboardRecipe | dict,
    output_dir: Path,
    *,
    expected_source_hashes: dict[str, str] | None = None,
    development_preregistration: bytes | None = None,
    review_conditions: dict[str, list[str]] | None = None,
) -> dict:
    """Validate the recipe, build ontology and prepare selected inputs without fitting."""
    recipe = recipe if isinstance(recipe, OnboardRecipe) else OnboardRecipe.model_validate(recipe)
    output = Path(output_dir)
    if output.exists():
        raise ValueError("Use a new directory for each source onboarding receipt.")
    if set(sources) != recipe.sources.keys():
        raise ValueError("Supplied files must match the approved source names exactly.")
    if development_preregistration is None:
        tables = _load_sources(sources)
    else:
        import json

        from ._onboard_validation import require_closed_development, source_data, validate_development_preregistration

        if expected_source_hashes is None:
            raise ValueError("A preregistered development replay needs checked source digests.")
        registration = json.loads(development_preregistration)
        validate_development_preregistration(registration, recipe)
        raw, _ = source_data(sources, expected_source_hashes)
        tables = _load_sources(sources, data_by_table=raw)
    if expected_source_hashes is not None and expected_source_hashes != {
        table_id: table.digest for table_id, table in tables.items()
    }:
        raise ValueError("The source contents differ from the approved profile.")
    development_only = development_preregistration is not None
    types = _check_inputs(recipe, tables)
    development, final, prediction, blocked, target_receipt = _prepare_rows(
        recipe, tables, development_only=development_only, column_types=types,
    )
    lexical = {name: kind for name, kind in types.items() if kind != "numeric"}
    spec = _lab_spec(recipe, lexical)
    ontology, inventory = _ontology(recipe, tables, target_receipt, column_types=lexical)
    digest = validate_ontology(spec, ontology, observed_inventory=inventory)
    if not development:
        raise ValueError("Source onboarding produced no development rows.")
    files = {
        "ontology.json": json_bytes(ontology.model_dump(mode="json")), "inventory.json": json_bytes(inventory),
        "spec.json": json_bytes(spec.model_dump(mode="json")),
        "development.csv": _csv(spec, "development", development),
        "prediction.csv": _csv(spec, "prediction", prediction),
        "private/holdout.csv": _csv(spec, "final", final),
    }
    digests = {name: sha256(content) for name, content in files.items() if content is not None}
    receipt = {
        "schema_version": "model-lab-onboarding.v1", "status": "DATA_PREPARED", "service_id": recipe.service_id,
        "task_id": recipe.task_id, "ontology_sha256": digest, "holdout_sha256": digests.get("private/holdout.csv"),
        "development_rows": len(development), "holdout_rows": len(final), "prediction_rows": len(prediction),
        "crossing_rows_excluded": blocked, "files": digests,
    }
    if target_receipt:
        receipt["target_transform"] = target_receipt
    if development_only:
        require_closed_development(read_rows(files["development.csv"], spec, scope="development"), registration, recipe)
        receipt.update(execution_scope="development_only", operational_execution_ready=False,
                       preregistration_sha256=sha256(development_preregistration), review_conditions=review_conditions or {})
    _write_prepared(output, {**files, "onboarding.json": json_bytes(receipt)})
    return receipt
