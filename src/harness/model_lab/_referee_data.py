"""Validate referee recipes and construct candidate views at prediction time."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import date, datetime
import io
import math
from pathlib import Path
import re
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, ShuffleSplit, StratifiedKFold, StratifiedShuffleSplit

from harness.contracts.modeling import FinalFitScope, TaskType

from ._referee_metrics import REGRESSION_SHORTFALL_GATES, SECONDARY_GATES
from ._referee_temporal_rules import parse_temporal_rules


_TASKS = {"regression", "binary", "multiclass", "ranking"}
_STATIC_MODES = {"stratified_kfold", "group_kfold", "kfold"}
_DATE_VALUE = re.compile(
    r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{4})(?:[ T].*)?"
)
_ISO_BOUNDARY = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ].+)?")
_TIME_NAME = re.compile(r"(?:^|_)(?:date|time|timestamp|origin|available_on|target_on)(?:_|$)")
_SHADOW_ROWS = 64
_OBSERVED_TIER = "tier_1_observed_available_at"
_CSV_TIER = "tier_2_csv_conservative_lag"
ROLLING_OBSERVED = "rolling_observed"
BINARY_COST_GATE = "avg_decision_cost"
EMPIRICAL_CALIBRATION = "empirical_calibration"
BAYES_COST = "bayes_cost"
_LEGACY_TEMPORAL_ASSUMPTION = (
    "기존 CSV는 행의 특성을 origin부터 사용할 수 있다고 가정하고, "
    "라벨은 target_on이 검증 시점 기준을 충족할 때만 사용했습니다."
)
_LEGACY_STATIC_ASSUMPTION = (
    "기존 CSV는 공개 시각 없이 고정 분할로 검증했으며 행별 공개 지연을 확인할 수 없습니다."
)


@dataclass(frozen=True)
class TimeFold:
    fold_id: str
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp


@dataclass(frozen=True)
class Recipe:
    task: TaskType
    target_col: str
    split_mode: str
    holdout_sha256: str
    gate: dict[str, float]
    n_splits: int
    seed: int
    classes: tuple
    group_col: str | None
    row_id_col: str | None
    origin_col: str | None
    target_on_col: str | None
    available_on_col: str | None
    holdout_start: pd.Timestamp | None
    folds: tuple[TimeFold, ...]
    feature_available_on: dict[str, str]
    feature_cols: tuple[str, ...] | None
    feature_subsets: dict[str, tuple[str, ...]]
    rule_baselines: tuple[str, ...]
    capacity: int
    miss_cost: float
    false_alarm_cost: float
    timeout: float
    history_max_origins: int | None
    availability_tier: Literal["tier_1_observed_available_at", "tier_2_csv_conservative_lag"] | None = None
    conservative_lag_assumption: str | None = None
    confirmation_folds: tuple[TimeFold, ...] = ()
    history_policy: Literal["rolling_observed"] | None = None
    gate_metric: Literal["avg_decision_cost"] | None = None
    categorical_rule_baselines: tuple[str, ...] = ()
    cohort_on_col: str | None = None
    cohort_max_lead_days: int | None = None
    threshold_policy: Literal["empirical_calibration", "bayes_cost"] | None = None
    confirmation_fraction: float | None = None
    secondary_gates: dict[str, float] = field(default_factory=dict)
    temporal_rule_baselines: dict = field(default_factory=dict)
    regression_large_shortfall_threshold: float | None = None
    history_feature_cols: tuple[str, ...] | None = None
    release_regression_holdout_rows: bool = False
    # Judge-only runtime projection for an ablation of a fixed-schema candidate.
    masked_feature_cols: tuple[str, ...] = ()
    calibration_fraction: float = 0.3
    min_promotion_gain: float | None = None
    final_fit_scope: FinalFitScope = "development_excluding_confirmation"

    @property
    def chronological(self) -> bool:
        return self.split_mode == "chronological"

    @property
    def cohort_column(self) -> str | None:
        return self.cohort_on_col or self.origin_col

    @property
    def deployment_start(self) -> pd.Timestamp | None:
        if self.cohort_max_lead_days is None:
            return self.holdout_start
        return self.holdout_start - pd.Timedelta(days=self.cohort_max_lead_days)

    @property
    def time_columns(self) -> set[str]:
        return {
            column
            for column in (self.origin_col, self.target_on_col, self.available_on_col, self.cohort_on_col,
                           *self.feature_available_on.values())
            if column is not None
        }

    @property
    def internal_times(self) -> set[str]:
        return self.time_columns - {self.origin_col}


@dataclass(frozen=True)
class Fold:
    fold_id: str
    train: pd.DataFrame
    evaluation: pd.DataFrame
    train_end: pd.Timestamp | None = None


@dataclass(frozen=True)
class FutureProbe:
    origin: str
    positions: np.ndarray
    reference: tuple[pd.DataFrame, dict]
    perturbed: tuple[pd.DataFrame, dict]
    mutated_development: pd.DataFrame


def _name(value, field: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string.")
    return value


def _names(value, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must list column names.")
    names = tuple(_name(item, field) for item in value)
    if len(set(names)) != len(names):
        raise ValueError(f"{field} needs unique column names.")
    return names


def _integer(value, field: str, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid integer for {field}.")
    return value


def _number(value, field: str, *, positive: bool = False, nonnegative: bool = True) -> float:
    if (
        type(value) not in {int, float}
        or not math.isfinite(value)
        or (nonnegative and value < 0)
        or (positive and value == 0)
    ):
        raise ValueError(f"Invalid finite number for {field}.")
    return float(value)


def _timestamp(value, field: str) -> pd.Timestamp:
    if isinstance(value, (date, datetime, pd.Timestamp)):
        value = value.isoformat()
    if not isinstance(value, str) or not _ISO_BOUNDARY.fullmatch(value):
        raise ValueError(f"{field} requires an ISO calendar date or timestamp.")
    try:
        return pd.to_datetime(value, utc=True)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{field} requires a valid ISO timestamp.") from exc


def _time_folds(value, holdout_start: pd.Timestamp, *, prefix: str = "fold") -> tuple[TimeFold, ...]:
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError("Chronological evaluation requires registered folds.")
    folds = []
    required = {"train_end", "validation_start", "validation_end"}
    for index, item in enumerate(value, 1):
        if not isinstance(item, dict) or not required <= item.keys() <= required | {"fold_id"}:
            raise ValueError("Each fold needs train_end, validation_start and validation_end.")
        fold = TimeFold(
            _name(item.get("fold_id", f"{prefix}-{index}"), "fold_id"),
            _timestamp(item["train_end"], "train_end"),
            _timestamp(item["validation_start"], "validation_start"),
            _timestamp(item["validation_end"], "validation_end"),
        )
        if not fold.train_end < fold.validation_start <= fold.validation_end < holdout_start:
            raise ValueError("Fold boundaries must satisfy train_end < validation_start <= validation_end < holdout_start.")
        if folds and folds[-1].validation_end >= fold.validation_start:
            raise ValueError("Chronological validation windows must be ordered and disjoint.")
        folds.append(fold)
    if len({fold.fold_id for fold in folds}) != len(folds):
        raise ValueError("Fold identifiers must be unique.")
    return tuple(folds)


def _availability(document, available_on, *, chronological):
    tier = _name(document.get("availability_tier"), "availability_tier", optional=True)
    timestamp_trust = _name(document.get("timestamp_trust"), "timestamp_trust", optional=True)
    if tier is not None and timestamp_trust is not None and tier != timestamp_trust:
        raise ValueError("availability_tier and timestamp_trust must agree.")
    tier = tier or timestamp_trust
    assumption = _name(document.get("conservative_lag_assumption"), "conservative_lag_assumption", optional=True)
    if tier is None:
        tier = _OBSERVED_TIER if available_on else _CSV_TIER
        if tier == _CSV_TIER and assumption is None:
            assumption = _LEGACY_TEMPORAL_ASSUMPTION if chronological else _LEGACY_STATIC_ASSUMPTION
    if tier not in {_OBSERVED_TIER, _CSV_TIER}:
        raise ValueError("Unsupported availability_tier.")
    if tier == _OBSERVED_TIER and available_on is None:
        raise ValueError(f"{_OBSERVED_TIER} requires available_on_col.")
    if tier == _CSV_TIER and (available_on is not None or assumption is None):
        raise ValueError(f"{_CSV_TIER} requires conservative_lag_assumption and no available_on_col.")
    return tier, assumption


def delivery_disclosure(recipe: Recipe) -> dict[str, str | None]:
    disclosure = {"availability_tier": recipe.availability_tier}
    if recipe.availability_tier == _CSV_TIER:
        disclosure.update({
            "notice": "사후 정정 이력 미보유 — 보수적 시점 가정 기반 검증",
            "conservative_lag_assumption": recipe.conservative_lag_assumption,
        })
    return disclosure


def _label(value) -> bool:
    return (
        type(value) in {str, bool, int}
        or (type(value) is float and math.isfinite(value))
    )


def _classes(value, task: str) -> tuple:
    if not isinstance(value, (list, tuple)) or any(not _label(label) for label in value):
        raise ValueError("classes must list finite scalar labels in probability-column order.")
    if len(set(value)) != len(value):
        raise ValueError("classes must be unique.")
    if value and ((task == "binary" and len(value) != 2)
                  or (task == "multiclass" and len(value) < 3)
                  or task not in {"binary", "multiclass"}):
        raise ValueError("classes must contain two binary or at least three multiclass labels.")
    if len({type(label) is str for label in value}) > 1:
        raise ValueError("Classification labels must be consistently textual or numeric.")
    return tuple(value)


def parse_recipe(document: dict) -> Recipe:
    """Freeze all split semantics and every customer gate before loading development rows."""
    if not isinstance(document, dict):
        raise ValueError("A referee recipe must be a JSON object.")
    required = {"task", "target_col", "split_mode", "holdout_sha256", "gate"}
    optional = {
        "n_splits", "seed", "classes", "group_col", "row_id_col", "origin_col", "target_on_col",
        "available_on_col", "holdout_start", "folds", "feature_available_on", "feature_cols",
        "feature_subsets", "rule_baselines", "capacity", "miss_cost", "false_alarm_cost", "timeout", "history_max_origins",
        "availability_tier", "timestamp_trust", "conservative_lag_assumption", "confirmation_folds", "history_policy",
        "gate_metric", "categorical_rule_baselines", "cohort_on_col", "cohort_max_lead_days", "threshold_policy",
        "confirmation_fraction", "calibration_fraction", "secondary_gates", "temporal_rule_baselines",
        "history_feature_cols", "release_regression_holdout_rows",
        "regression_large_shortfall_threshold",
        "min_promotion_gain",
        "final_fit_scope",
    }
    if not required <= document.keys() <= required | optional:
        raise ValueError("Invalid referee recipe keys.")
    task = _name(document["task"], "task")
    final_fit_scope = _name(document.get("final_fit_scope", "development_excluding_confirmation"), "final_fit_scope")
    if final_fit_scope not in {"search_only", "development_excluding_confirmation"}:
        raise ValueError("Unsupported final_fit_scope.")
    mode = _name(document["split_mode"], "split_mode")
    target = _name(document["target_col"], "target_col")
    if task not in _TASKS or mode not in _STATIC_MODES | {"chronological"}:
        raise ValueError("Unsupported referee task or split_mode.")
    release_rows = document.get("release_regression_holdout_rows", False)
    if type(release_rows) is not bool or (release_rows and task != "regression"):
        raise ValueError("release_regression_holdout_rows must be a boolean and requires a regression task.")
    threshold_policy = None
    if task == "binary":
        threshold_policy = _name(document.get("threshold_policy", EMPIRICAL_CALIBRATION), "threshold_policy")
        if threshold_policy not in {EMPIRICAL_CALIBRATION, BAYES_COST}:
            raise ValueError("threshold_policy must be 'empirical_calibration' or 'bayes_cost'.")
    elif "threshold_policy" in document:
        raise ValueError("threshold_policy requires task='binary'.")
    gate_metric = _name(document.get("gate_metric"), "gate_metric", optional=True)
    if gate_metric is not None and (gate_metric != BINARY_COST_GATE or task != "binary"):
        raise ValueError("gate_metric='avg_decision_cost' requires task='binary'.")
    categorical_rules = _names(document.get("categorical_rule_baselines", ()), "categorical_rule_baselines")
    sha = document["holdout_sha256"]
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("Register holdout_sha256 as a lowercase SHA-256 digest.")
    direction = "min" if task == "ranking" else "max"
    gate = document["gate"]
    if not isinstance(gate, dict) or set(gate) != {f"mean_{direction}", f"worst_{direction}", "min_gain"}:
        raise ValueError(f"gate requires mean_{direction}, worst_{direction} and min_gain.")
    gates = {key: _number(value, key) for key, value in gate.items()}
    if task == "ranking" and any(value > 1 for value in gates.values()):
        raise ValueError("Ranking gates must be between zero and one.")
    secondary = document.get("secondary_gates", {})
    if not isinstance(secondary, dict) or not secondary.keys() <= SECONDARY_GATES[task].keys():
        raise ValueError(f"Invalid secondary_gates for task={task!r}.")
    secondary_gates = {key: _number(value, f"secondary_gates.{key}") for key, value in secondary.items()}
    if task != "regression" and any(value > 1 for value in secondary_gates.values()):
        raise ValueError("Classification and ranking secondary_gates must be between zero and one.")
    shortfall_threshold = None
    if "regression_large_shortfall_threshold" in document:
        if task != "regression":
            raise ValueError("regression_large_shortfall_threshold requires a regression task.")
        shortfall_threshold = _number(
            document["regression_large_shortfall_threshold"], "regression_large_shortfall_threshold", positive=True,
        )
    if secondary_gates.keys() & REGRESSION_SHORTFALL_GATES.keys() and shortfall_threshold is None:
        raise ValueError("Upper-quartile shortfall gates require regression_large_shortfall_threshold.")
    if secondary_gates.get("upper_quartile_large_shortfall_rate_gain_min", 0) > 1:
        raise ValueError("upper_quartile_large_shortfall_rate_gain_min must be between zero and one.")
    group = _name(document.get("group_col"), "group_col", optional=True)
    row_id = _name(document.get("row_id_col"), "row_id_col", optional=True)
    origin = _name(document.get("origin_col"), "origin_col", optional=True)
    target_on = _name(document.get("target_on_col"), "target_on_col", optional=True)
    available_on = _name(document.get("available_on_col"), "available_on_col", optional=True)
    cohort_on = _name(document.get("cohort_on_col"), "cohort_on_col", optional=True)
    max_lead = document.get("cohort_max_lead_days")
    if (cohort_on is None) != (max_lead is None) or (cohort_on and mode != "chronological"):
        raise ValueError("cohort_on_col and cohort_max_lead_days must be used together in chronological mode.")
    if max_lead is not None:
        max_lead = _integer(max_lead, "cohort_max_lead_days", 0, 36500)
    tier, assumption = _availability(document, available_on, chronological=mode == "chronological")
    metadata = [column for column in (target, origin, target_on, available_on, cohort_on, group, row_id)
                if column is not None]
    if len(set(metadata)) != len(metadata):
        raise ValueError("Target, time, group and row identity columns must have distinct names.")
    publications = document.get("feature_available_on", {})
    if not isinstance(publications, dict):
        raise ValueError("feature_available_on must map features to publication columns.")
    publications = {
        _name(feature, "feature_available_on"): _name(column, "feature publication column")
        for feature, column in publications.items()
    }
    if set(publications) & set(metadata) or set(publications.values()) & {target, origin, group, row_id, cohort_on}:
        raise ValueError("Feature publication columns cannot overwrite predictors or structural columns.")
    if set(publications) & set(publications.values()):
        raise ValueError("Feature publication columns cannot also be mapped features.")
    confirmation_windows = document.get("confirmation_folds", ())
    if not isinstance(confirmation_windows, (tuple, list)):
        raise ValueError("confirmation_folds must list chronological folds.")
    confirmation_fraction = None
    if "confirmation_fraction" in document:
        if mode not in _STATIC_MODES:
            raise ValueError("confirmation_fraction requires split_mode='stratified_kfold', 'group_kfold' or 'kfold'.")
        confirmation_fraction = _number(document["confirmation_fraction"], "confirmation_fraction")
        if not 0 < confirmation_fraction < 1:
            raise ValueError("confirmation_fraction must be strictly between zero and one.")
    history_policy = _name(document.get("history_policy"), "history_policy", optional=True)
    if history_policy is not None and (history_policy != ROLLING_OBSERVED or mode != "chronological"):
        raise ValueError("history_policy='rolling_observed' requires split_mode='chronological'.")
    confirmation = ()
    if mode == "chronological":
        if origin is None or target_on is None:
            raise ValueError("Chronological evaluation requires origin_col and target_on_col.")
        holdout_start = _timestamp(document.get("holdout_start"), "holdout_start")
        folds = _time_folds(document.get("folds"), holdout_start)
        if confirmation_windows:
            confirmation = _time_folds(confirmation_windows, holdout_start, prefix="confirmation")
            if (confirmation[0].validation_start <= folds[-1].validation_end
                    or confirmation[0].train_end < folds[-1].train_end):
                raise ValueError("confirmation_folds must follow the search folds in chronological order.")
            if {fold.fold_id for fold in folds} & {fold.fold_id for fold in confirmation}:
                raise ValueError("Search and confirmation fold identifiers must be distinct.")
        if max_lead is not None:
            lead = pd.Timedelta(days=max_lead)
            if any(fold.train_end >= fold.validation_start - lead for fold in (*folds, *confirmation)):
                raise ValueError("Cohort fold training must end before the earliest eligible decision.")
    else:
        if confirmation_windows:
            raise ValueError("confirmation_folds require split_mode='chronological'.")
        if origin or target_on or available_on or publications or {"holdout_start", "folds"} & document.keys():
            raise ValueError("Dated tables require split_mode='chronological'.")
        if mode == "stratified_kfold" and task not in {"binary", "multiclass"}:
            raise ValueError("stratified_kfold requires a classification task.")
        if mode == "group_kfold" and group is None:
            raise ValueError("group_kfold requires group_col.")
        holdout_start = None
        folds = ()
    subsets = document.get("feature_subsets", {})
    if not isinstance(subsets, dict):
        raise ValueError("feature_subsets must map names to lists of columns.")
    subsets = {_name(name, "feature subset name"): _names(cols, name) for name, cols in subsets.items()}
    feature_cols = _names(document["feature_cols"], "feature_cols") if "feature_cols" in document else None
    history_cols = _names(document["history_feature_cols"], "history_feature_cols") if "history_feature_cols" in document else None
    if history_cols is not None and history_policy != ROLLING_OBSERVED:
        raise ValueError("history_feature_cols requires history_policy='rolling_observed'.")
    if history_cols is not None and feature_cols is not None and not set(history_cols) <= set(feature_cols):
        raise ValueError("history_feature_cols must be registered features.")
    miss = _number(document.get("miss_cost", 1.0), "miss_cost")
    false_alarm = _number(document.get("false_alarm_cost", 1.0), "false_alarm_cost")
    if miss + false_alarm == 0:
        raise ValueError("At least one binary error cost must be positive.")
    calibration_fraction = _number(document.get("calibration_fraction", 0.3), "calibration_fraction")
    if not 0.1 <= calibration_fraction <= 0.5:
        raise ValueError("calibration_fraction must be between 0.1 and 0.5 inclusive.")
    history_limit = document.get("history_max_origins")
    return Recipe(
        task=task,
        final_fit_scope=final_fit_scope,
        target_col=target,
        split_mode=mode,
        holdout_sha256=sha,
        gate=gates,
        n_splits=_integer(document.get("n_splits", 3), "n_splits", 2),
        seed=_integer(document.get("seed", 0), "seed", 0, 2**32 - 1),
        classes=_classes(document.get("classes", ()), task),
        group_col=group,
        row_id_col=row_id,
        origin_col=origin,
        target_on_col=target_on,
        available_on_col=available_on,
        holdout_start=holdout_start,
        folds=folds,
        feature_available_on=publications,
        feature_cols=feature_cols,
        feature_subsets=subsets,
        rule_baselines=_names(document.get("rule_baselines", ()), "rule_baselines"),
        capacity=_integer(document.get("capacity", 1), "capacity", 1),
        miss_cost=miss,
        false_alarm_cost=false_alarm,
        timeout=_number(document.get("timeout", 120.0), "timeout", positive=True),
        history_max_origins=None if history_limit is None else _integer(history_limit, "history_max_origins", 0),
        availability_tier=tier,
        conservative_lag_assumption=assumption,
        confirmation_folds=confirmation,
        history_policy=history_policy,
        gate_metric=gate_metric,
        categorical_rule_baselines=categorical_rules,
        cohort_on_col=cohort_on,
        cohort_max_lead_days=max_lead,
        threshold_policy=threshold_policy,
        confirmation_fraction=confirmation_fraction,
        calibration_fraction=calibration_fraction,
        min_promotion_gain=(
            _number(document["min_promotion_gain"], "min_promotion_gain") if "min_promotion_gain" in document else None
        ),
        secondary_gates=secondary_gates,
        temporal_rule_baselines=parse_temporal_rules(
            document.get("temporal_rule_baselines", {}), chronological=mode == "chronological", task=task,
        ),
        regression_large_shortfall_threshold=shortfall_threshold,
        history_feature_cols=history_cols,
        release_regression_holdout_rows=release_rows,
    )


def _read_frame(data, recipe: Recipe, *, search_only: bool = False) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy(deep=True)
    raw = data if isinstance(data, bytes) else Path(data).read_bytes()
    try:
        stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
        rows = csv.reader(stream, strict=True)
        headings = next(rows, [])
        if not headings or len(set(headings)) != len(headings) or any(not name.strip() for name in headings):
            raise ValueError("CSV requires a nonempty header with unique column names.")
        chrono_search = search_only and recipe.confirmation_folds and recipe.cohort_column in headings
        grouped_confirmation = recipe.confirmation_fraction is not None and recipe.split_mode == "group_kfold"
        split_column = recipe.group_col if grouped_confirmation else recipe.target_col
        static_search = search_only and recipe.confirmation_fraction is not None and split_column in headings
        records = []
        for row in rows:
            if row and len(row) != len(headings):
                raise ValueError("CSV rows must match the registered header width.")
            if row and (chrono_search or static_search):
                records.append(row)
        dtypes = {}
        if recipe.classes and isinstance(recipe.classes[0], str):
            dtypes[recipe.target_col] = str
        if grouped_confirmation:
            dtypes[recipe.group_col] = str
        if recipe.row_id_col:
            dtypes[recipe.row_id_col] = str
        if chrono_search:
            position = headings.index(recipe.cohort_column)
            cohort = pd.Series([row[position] for row in records], name=recipe.cohort_column)
            selected = np.flatnonzero(_chronological_search_mask(cohort, recipe).to_numpy())
        elif static_search:
            stream.seek(0)
            split_keys = pd.read_csv(stream, usecols=[split_column], dtype=dtypes)
            selected, _ = static_confirmation_indices(split_keys, recipe)
        if chrono_search or static_search:
            # Infer predictor and target dtypes from Search records alone.
            stream = io.StringIO(newline="")
            writer = csv.writer(stream)
            writer.writerow(headings)
            writer.writerows(records[position] for position in selected)
        stream.seek(0)
        return pd.read_csv(stream, index_col=False, on_bad_lines="error", dtype=dtypes)
    except (UnicodeError, csv.Error, pd.errors.ParserError) as exc:
        raise ValueError("Referee input must be a valid UTF-8 CSV.") from exc


def _contains_dates(frame: pd.DataFrame, target_col: str) -> bool:
    for column in frame.columns.difference([target_col], sort=False):
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        if pd.api.types.is_integer_dtype(series) and _TIME_NAME.search(column.casefold()):
            values = series.dropna()
            packed_dates = values[values.between(19000101, 21991231)].astype(str)
            if pd.to_datetime(packed_dates, format="%Y%m%d", errors="coerce").notna().any():
                return True
            if values.between(946684800, 4102444800).any() or values.between(946684800000, 4102444800000).any():
                return True
        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            continue
        for value in series.dropna().unique():
            if isinstance(value, (date, datetime, pd.Timestamp, np.datetime64)):
                return True
            if isinstance(value, str) and _DATE_VALUE.fullmatch(value):
                if pd.notna(pd.to_datetime(value, errors="coerce", utc=True)):
                    return True
    return False


def _timestamp_series(series: pd.Series, *, nullable: bool) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError(f"Column {series.name} requires ISO calendar dates or timestamps.")
    if not pd.api.types.is_datetime64_any_dtype(series):
        for value in series.dropna():
            if not isinstance(value, (date, datetime, np.datetime64)) and (
                not isinstance(value, str) or not _ISO_BOUNDARY.fullmatch(value)
            ):
                raise ValueError(f"Column {series.name} requires ISO calendar dates or timestamps.")
    parsed = pd.to_datetime(series, utc=True, format="mixed", errors="coerce")
    if (parsed.isna() & series.notna()).any() or (not nullable and parsed.isna().any()):
        raise ValueError(f"Invalid calendar date or timestamp in {series.name}.")
    return parsed


def _chronological_search_mask(cohort_column, recipe):
    cohort = _timestamp_series(cohort_column, nullable=False)
    if cohort.ge(recipe.holdout_start).any():
        boundary = "cohort" if recipe.cohort_on_col else "origin"
        raise ValueError(f"Table rows cross the registered holdout {boundary} boundary.")
    return cohort.lt(recipe.confirmation_folds[0].validation_start)


def prepare_frame(data, recipe: Recipe, *, holdout: bool = False, search_only: bool = False) -> pd.DataFrame:
    """Load the judge's raw frame while normalizing and checking trusted time metadata."""
    if holdout and search_only:
        raise ValueError("The holdout cannot be prepared as Search data.")
    frame = _read_frame(data, recipe, search_only=search_only).reset_index(drop=True)
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Referee data must have rows and unique column names.")
    for column in frame.columns:
        _name(column, "input column name")
    required = {
        recipe.target_col, *recipe.time_columns, *recipe.rule_baselines,
        *recipe.categorical_rule_baselines, *recipe.feature_available_on,
    }
    required.update(recipe.feature_cols or ())
    required.update(column for columns in recipe.feature_subsets.values() for column in columns)
    if recipe.group_col:
        required.add(recipe.group_col)
    if recipe.row_id_col:
        required.add(recipe.row_id_col)
    if not required <= set(frame.columns):
        raise ValueError("Referee data is missing registered columns: " + ", ".join(sorted(required - set(frame.columns))))
    if search_only and isinstance(data, pd.DataFrame):
        if recipe.confirmation_fraction is not None:
            train, _ = static_confirmation_indices(frame, recipe)
            frame = frame.iloc[train].copy()
        elif recipe.confirmation_folds:
            frame = frame.loc[_chronological_search_mask(frame[recipe.cohort_column], recipe)].copy()
        if frame.empty:
            raise ValueError("The registered Search partition is empty.")
    if recipe.group_col and frame[recipe.group_col].isna().any():
        raise ValueError("Group identifiers must not be missing.")
    if recipe.row_id_col:
        identifiers = frame[recipe.row_id_col].astype("string")
        if identifiers.isna().any() or identifiers.str.strip().eq("").any() or not identifiers.is_unique:
            raise ValueError("Registered row IDs must be present and unique.")
        frame[recipe.row_id_col] = identifiers
    if recipe.chronological:
        nullable_columns = set(recipe.feature_available_on.values()) - {
            recipe.origin_col, recipe.target_on_col, recipe.available_on_col, recipe.cohort_on_col,
        }
        for column in recipe.time_columns:
            frame[column] = _timestamp_series(frame[column], nullable=column in nullable_columns)
        if (frame[recipe.target_on_col] < frame[recipe.origin_col]).any():
            raise ValueError("Outcome times must occur on or after their origin.")
        cohort_clock = frame[recipe.cohort_column]
        is_holdout = cohort_clock.ge(recipe.holdout_start)
        if (holdout and not is_holdout.all()) or (not holdout and is_holdout.any()):
            boundary = "cohort" if recipe.cohort_on_col else "origin"
            raise ValueError(f"Table rows cross the registered holdout {boundary} boundary.")
        if recipe.cohort_on_col is not None:
            lead = cohort_clock - frame[recipe.origin_col]
            if lead.lt(pd.Timedelta(0)).any():
                raise ValueError("Cohort times must occur on or after their decision origin.")
            frame = frame.loc[lead.le(pd.Timedelta(days=recipe.cohort_max_lead_days))]
            if frame.empty:
                raise ValueError("No rows meet the registered maximum cohort lead.")
        if not holdout:
            matured = frame[recipe.target_on_col].lt(recipe.holdout_start)
            frame[recipe.target_col] = frame[recipe.target_col].where(matured)
    elif _contains_dates(frame, recipe.target_col):
        raise ValueError("Dated tables require split_mode='chronological'.")
    target = frame[recipe.target_col]
    scored_target = target[matured] if recipe.chronological and not holdout else target
    if scored_target.isna().any():
        raise ValueError("Every scorable referee row requires a target.")
    if recipe.task in {"regression", "ranking"}:
        try:
            numeric = pd.to_numeric(target, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("Regression and ranking targets must be numerical.") from exc
        values = numeric.loc[scored_target.index].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (recipe.task == "ranking" and (values < 0).any()):
            raise ValueError("Targets must be finite, with nonnegative ranking relevance.")
        frame[recipe.target_col] = numeric
    elif any(not _label(value) for value in scored_target.tolist()):
        raise ValueError("Classification targets must be finite scalar labels.")
    elif recipe.classes and not set(scored_target.tolist()) <= set(recipe.classes):
        raise ValueError("Table includes labels outside the registered classes.")
    return frame


def resolve_classes(recipe: Recipe, frame: pd.DataFrame) -> Recipe:
    if recipe.task not in {"binary", "multiclass"}:
        return recipe
    eligible = final_training(frame, replace(recipe, classes=())) if recipe.chronological else frame
    observed = set(eligible[recipe.target_col].tolist())
    if len({type(label) is str for label in observed}) > 1:
        raise ValueError("Classification labels must be consistently textual or numeric.")
    if recipe.classes:
        if not observed <= set(recipe.classes):
            raise ValueError("Development labels must be among the registered classes.")
        return recipe
    if recipe.chronological:
        earliest_train = _train_before(frame, recipe, recipe.folds[0].train_end, strict=False)
        earliest_labels = set(earliest_train[recipe.target_col].tolist())
        if observed != earliest_labels:
            raise ValueError("Chronological class order must be registered when new classes appear after the first fold.")
    return replace(recipe, classes=_classes(sorted(observed), recipe.task))


def _train_before(frame: pd.DataFrame, recipe: Recipe, boundary: pd.Timestamp, *, strict: bool) -> pd.DataFrame:
    outcomes = frame[recipe.target_on_col]
    available = frame[recipe.available_on_col] if recipe.available_on_col else frame[recipe.origin_col]
    # Observed data for training must also have been published by the training boundary.
    eligible = (
        (outcomes < boundary) & (available < boundary)
        if strict else (outcomes <= boundary) & (available <= boundary)
    )
    if recipe.cohort_on_col is not None:
        cohort = frame[recipe.cohort_on_col]
        eligible &= cohort.lt(boundary) if strict else cohort.le(boundary)
    return frame.loc[eligible]


def _check_fold(fold: Fold) -> Fold:
    if fold.train.empty or fold.evaluation.empty:
        raise ValueError(f"{fold.fold_id} needs both eligible training and validation rows.")
    return fold


def make_folds(frame: pd.DataFrame, recipe: Recipe, *, fold_id: str | None = None) -> list[Fold]:
    if recipe.chronological:
        windows = recipe.folds
        if fold_id is not None:
            windows = tuple(window for window in windows if window.fold_id == fold_id)
            if not windows:
                raise ValueError("The requested fold is not a registered Search fold.")
        return _make_time_folds(frame, recipe, windows)
    if recipe.split_mode == "stratified_kfold":
        labels = frame[recipe.target_col]
        counts = labels.value_counts().reindex(recipe.classes or labels.unique(), fill_value=0)
        if counts.empty or counts.min() < recipe.n_splits:
            raise ValueError("Every class needs at least n_splits search rows for stratified_kfold.")
        splitter = StratifiedKFold(n_splits=recipe.n_splits, shuffle=True, random_state=recipe.seed)
        indices = splitter.split(frame, labels)
    elif recipe.split_mode == "kfold":
        splitter = KFold(n_splits=recipe.n_splits, shuffle=True, random_state=recipe.seed)
        indices = splitter.split(frame)
    else:
        groups = frame[recipe.group_col]
        if groups.nunique() < recipe.n_splits:
            raise ValueError("group_kfold needs at least n_splits distinct groups.")
        splitter = GroupKFold(n_splits=recipe.n_splits)
        indices = splitter.split(frame, groups=groups)
    folds = [
        _check_fold(Fold(f"fold-{index}", frame.iloc[train], frame.iloc[evaluation]))
        for index, (train, evaluation) in enumerate(indices, 1)
        if fold_id is None or fold_id == f"fold-{index}"
    ]
    if not folds:
        raise ValueError("The requested fold is not a registered Search fold.")
    return folds


def static_confirmation_indices(frame: pd.DataFrame, recipe: Recipe) -> tuple[np.ndarray, np.ndarray]:
    if recipe.split_mode == "kfold":
        splitter = ShuffleSplit(n_splits=1, test_size=recipe.confirmation_fraction, random_state=recipe.seed)
        train, evaluation = next(splitter.split(frame))
        return np.sort(train), np.sort(evaluation)
    if recipe.split_mode == "group_kfold":
        groups = frame[recipe.group_col].astype("string")
        if groups.isna().any():
            raise ValueError("Group identifiers must not be missing.")
        splitter = GroupShuffleSplit(n_splits=1, test_size=recipe.confirmation_fraction, random_state=recipe.seed)
        try:
            train, evaluation = next(splitter.split(frame, groups=groups))
        except ValueError as exc:
            raise ValueError("confirmation_fraction cannot produce a group-disjoint confirmation split.") from exc
        return np.sort(train), np.sort(evaluation)
    labels = frame[recipe.target_col]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=recipe.confirmation_fraction, random_state=recipe.seed)
    try:
        train, evaluation = next(splitter.split(frame, labels))
    except ValueError as exc:
        raise ValueError("confirmation_fraction cannot produce a stratified confirmation split.") from exc
    return np.sort(train), np.sort(evaluation)


def make_confirmation_folds(frame: pd.DataFrame, recipe: Recipe) -> list[Fold]:
    if recipe.confirmation_fraction is not None:
        train, evaluation = static_confirmation_indices(frame, recipe)
        fold = Fold("confirmation-1", frame.iloc[train], frame.iloc[evaluation])
        if recipe.split_mode == "stratified_kfold":
            labels = frame[recipe.target_col]
            if set(fold.evaluation[recipe.target_col]) != set(recipe.classes or labels.unique()):
                raise ValueError("Every class needs at least one row in stratified confirmation.")
        return [_check_fold(fold)]
    return _make_time_folds(frame, recipe, recipe.confirmation_folds) if recipe.confirmation_folds else []


def _make_time_folds(frame, recipe, windows):
    cohorts = frame[recipe.cohort_column]
    outcomes = frame[recipe.target_on_col]
    return [
        _check_fold(Fold(
            window.fold_id,
            _train_before(frame, recipe, window.train_end, strict=False),
            frame.loc[cohorts.between(window.validation_start, window.validation_end)
                      & (outcomes < recipe.holdout_start)],
            window.train_end,
        ))
        for window in windows
    ]


def final_training(frame: pd.DataFrame, recipe: Recipe) -> pd.DataFrame:
    """Select final-fit rows from the full development frame, never Confirmation."""
    if recipe.final_fit_scope not in {"search_only", "development_excluding_confirmation"}:
        raise ValueError("Unsupported final_fit_scope.")
    if not recipe.chronological:
        if recipe.confirmation_fraction is not None:
            train, _ = static_confirmation_indices(frame, recipe)
            return frame.iloc[train]
        return frame
    train = _train_before(frame, recipe, recipe.deployment_start, strict=True)
    if recipe.final_fit_scope == "search_only":
        if recipe.confirmation_folds:
            train = train.loc[train[recipe.cohort_column].lt(recipe.confirmation_folds[0].validation_start)]
        else:
            boundary = recipe.folds[-1].validation_end
            train = _train_before(train, recipe, boundary, strict=False)
            train = train.loc[train[recipe.cohort_column].le(boundary)]
    else:
        for window in recipe.confirmation_folds:
            train = train.loc[~train[recipe.cohort_column].between(window.validation_start, window.validation_end)]
    if train.empty:
        raise ValueError("No training labels were available strictly before the deployment boundary.")
    return train


def calibration_fold(train: pd.DataFrame, recipe: Recipe) -> Fold:
    """Reserve the later part of a training window for binary cost calibration."""
    origins = train[recipe.origin_col]
    dates = origins.sort_values().unique()
    classes = set(recipe.classes)
    split = int(len(dates) * (1 - recipe.calibration_fraction))
    fallback = None
    choices = sorted(range(1, len(dates)), key=lambda position: abs(position - split))
    for position in choices:
        origin = dates[position]
        earlier = _train_before(train, recipe, origin, strict=True)
        if set(earlier[recipe.target_col].tolist()) != classes:
            continue
        later = train.loc[origins.ge(origin)]
        fold = Fold("calibration", earlier, later)
        if set(later[recipe.target_col].tolist()) == classes:
            return fold
        if fallback is None:
            fallback = fold
    if fallback is None:
        raise ValueError("Chronological binary calibration needs a later training origin with both classes in its strictly prior training history.")
    return fallback


def all_feature_subsets(frame: pd.DataFrame, recipe: Recipe) -> dict[str, tuple[str, ...]]:
    reserved = recipe.internal_times | {recipe.target_col, recipe.row_id_col}
    allowed = recipe.feature_cols
    if allowed is None:
        allowed = tuple(column for column in frame if column not in reserved)
    if set(allowed) & reserved:
        raise ValueError("Target, hidden timestamp and row identity columns cannot be candidate features.")
    if recipe.history_feature_cols is not None and not set(recipe.history_feature_cols) <= set(allowed):
        raise ValueError("history_feature_cols must be registered features.")
    if not set((*recipe.rule_baselines, *recipe.categorical_rule_baselines)) <= set(allowed):
        raise ValueError("Rule baseline columns must be approved features.")
    subsets = {"all_features": allowed}
    for name, columns in recipe.feature_subsets.items():
        if not set(columns) <= set(allowed):
            raise ValueError(f"Feature subset {name!r} includes an unapproved column.")
        if name == "all_features" and set(columns) != set(allowed):
            raise ValueError("all_features must include every approved feature.")
        subsets[name] = columns
    return subsets


def _history_clock_columns(recipe: Recipe, features: tuple[str, ...]) -> tuple[str, ...]:
    if recipe.history_policy != ROLLING_OBSERVED:
        return ()
    return tuple(dict.fromkeys(
        recipe.feature_available_on[column] for column in features if column in recipe.feature_available_on
    ))


def history_features(recipe: Recipe, features: tuple[str, ...]) -> tuple[str, ...]:
    if recipe.history_feature_cols is None:
        return features
    return tuple(feature for feature in features if feature in recipe.history_feature_cols)


def _view_columns(
    recipe: Recipe, features: tuple[str, ...], *, include_target: bool, history_clocks: tuple[str, ...] = (),
) -> list[str]:
    visible = tuple(dict.fromkeys(
        [*features, *[col for col in (recipe.origin_col, recipe.group_col) if col]]
    ))
    known_times = tuple(column for column in (recipe.target_on_col, recipe.available_on_col) if column)
    if not include_target:
        return list(visible)
    return list(dict.fromkeys((*visible, recipe.target_col, *known_times, *history_clocks)))


def _mask_history_clocks(history, columns, cutoff):
    for column in columns:
        clock = history[column]
        known = clock.lt(cutoff)
        if not known.all():
            history[column] = clock.where(known)


def _view(
    frame: pd.DataFrame, recipe: Recipe, features: tuple[str, ...], *,
    include_target: bool, as_of: pd.Timestamp | None = None, strict_history: bool = False,
) -> pd.DataFrame:
    history_clocks = ()
    if as_of is not None and include_target:
        features = history_features(recipe, features)
        history_clocks = _history_clock_columns(recipe, features)
    columns = _view_columns(recipe, features, include_target=include_target, history_clocks=history_clocks)
    result = frame.loc[:, columns].copy(deep=True)
    if recipe.chronological:
        cutoff = as_of if as_of is not None else frame[recipe.origin_col]
        strictly_prior = as_of is not None and (strict_history or recipe.history_policy == ROLLING_OBSERVED)
        for col in features:
            if col in {recipe.origin_col, recipe.group_col}:
                continue
            publication = recipe.feature_available_on.get(col)
            if recipe.available_on_col:
                available = frame[recipe.available_on_col]
                result[col] = result[col].where(available.lt(cutoff) if strictly_prior else available.le(cutoff))
            if publication:
                available = frame[publication]
                result[col] = result[col].where(available.lt(cutoff) if strictly_prior else available.le(cutoff))
    _mask_history_clocks(result, history_clocks, as_of)
    return result.reset_index(drop=True)


def candidate_train(train: pd.DataFrame, recipe: Recipe, features: tuple[str, ...]) -> pd.DataFrame:
    return _view(train, recipe, features, include_target=True)


def candidate_context(recipe: Recipe, *, history: pd.DataFrame | None = None) -> dict:
    context = {
        "history_df": history,
        "task": recipe.task,
        "target_col": recipe.target_col,
        "origin_col": recipe.origin_col,
        "group_col": recipe.group_col,
        "classes": list(recipe.classes),
        "capacity": recipe.capacity,
        "seed": recipe.seed,
    }
    if recipe.history_policy == ROLLING_OBSERVED:
        publications = recipe.feature_available_on
        if recipe.history_feature_cols is not None:
            publications = {feature: clock for feature, clock in publications.items() if feature in recipe.history_feature_cols}
        context.update({
            "target_on_col": recipe.target_on_col,
            "available_on_col": recipe.available_on_col,
            "feature_available_on": dict(publications),
            "history_max_origins": recipe.history_max_origins,
        })
    return context


def _history(
    source: pd.DataFrame, recipe: Recipe, features: tuple[str, ...], origin: pd.Timestamp,
    *, strict_history: bool = False,
) -> pd.DataFrame:
    if recipe.history_max_origins == 0:
        return _view(source.iloc[:0], recipe, features, include_target=True, as_of=origin)
    available = source[recipe.available_on_col or recipe.origin_col]
    strictly_prior = strict_history or recipe.history_policy == ROLLING_OBSERVED
    published = available.lt(origin) & source[recipe.target_col].notna() if strictly_prior else available.le(origin)
    eligible = published & source[recipe.origin_col].lt(origin) & source[recipe.target_on_col].lt(origin)
    history = source.loc[eligible]
    if recipe.history_max_origins is not None:
        dates = history[recipe.origin_col].drop_duplicates().nlargest(recipe.history_max_origins)
        history = history.loc[history[recipe.origin_col].isin(dates)]
    return _view(history, recipe, features, include_target=True, as_of=origin, strict_history=strict_history)


def _batch_histories(source, recipe, features, cutoffs, *, strict_history=False):
    """Use slice boundaries when all eligibility clocks are ordered by origin."""
    features = history_features(recipe, features)
    if recipe.history_max_origins == 0:
        clocks = _history_clock_columns(recipe, features)
        columns = _view_columns(recipe, features, include_target=True, history_clocks=clocks)
        empty = source.iloc[:0].loc[:, columns].reset_index(drop=True)
        yield from (empty.copy(deep=True) for _ in cutoffs)
        return
    rolling = recipe.history_policy == ROLLING_OBSERVED
    strictly_prior = strict_history or rolling
    if strictly_prior:
        source = source.loc[source[recipe.target_col].notna()]
    origins = source[recipe.origin_col]
    order = None if origins.is_monotonic_increasing else origins.array.argsort(kind="stable")
    ordered = source if order is None else source.iloc[order]
    origin_clock = pd.DatetimeIndex(ordered[recipe.origin_col])
    target_clock = pd.DatetimeIndex(ordered[recipe.target_on_col])
    publish_clock = pd.DatetimeIndex(ordered[recipe.available_on_col]) if recipe.available_on_col else origin_clock
    if not all(clock.is_monotonic_increasing for clock in (origin_clock, target_clock, publish_clock)):
        yield from (_history(source, recipe, features, cutoff, strict_history=strict_history) for cutoff in cutoffs)
        return

    ends = np.minimum.reduce([
        origin_clock.searchsorted(cutoffs, side="left"),
        target_clock.searchsorted(cutoffs, side="left"),
        publish_clock.searchsorted(cutoffs, side="left" if strictly_prior else "right"),
    ])
    limit = recipe.history_max_origins
    if limit is None:
        starts = np.zeros_like(ends)
    else:
        groups = np.r_[0, np.flatnonzero(origin_clock[1:] != origin_clock[:-1]) + 1]
        included = np.searchsorted(groups, ends, side="left")
        starts = groups[np.maximum(included - limit, 0)]

    history_clocks = _history_clock_columns(recipe, features)
    projected = source.loc[:, _view_columns(recipe, features, include_target=True, history_clocks=history_clocks)]
    publications = {
        column: source[recipe.feature_available_on[column]]
        for column in features if column in recipe.feature_available_on
    }
    for start, end, cutoff in zip(starts, ends, cutoffs, strict=True):
        # Keep input row order, including the order of peers at a shared origin.
        selected = slice(start, end) if order is None else np.sort(order[start:end])
        history = projected.iloc[selected].reset_index(drop=True)
        for column, clock in publications.items():
            local = clock.iloc[selected]
            known = (local.lt(cutoff) if strictly_prior else local.le(cutoff)).to_numpy()
            if not known.all():
                history[column] = history[column].where(known)
        _mask_history_clocks(history, history_clocks, cutoff)
        yield history


def _batch_predictions(evaluation, recipe, features, positions):
    """Project columns once while retaining each batch's original masked dtypes."""
    projected = evaluation.loc[:, _view_columns(recipe, features, include_target=False)]
    origins = evaluation[recipe.origin_col]
    row_ready = evaluation[recipe.available_on_col].le(origins) if recipe.available_on_col else None
    masks = {}
    for column in features:
        if column in {recipe.origin_col, recipe.group_col}:
            continue
        ready = row_ready
        if publication := recipe.feature_available_on.get(column):
            feature_ready = evaluation[publication].le(origins)
            ready = feature_ready if ready is None else ready & feature_ready
        if ready is not None and not ready.all():
            masks[column] = ready.to_numpy()
    for selected in positions:
        batch = projected.iloc[selected].reset_index(drop=True)
        for column, mask in masks.items():
            known = mask[selected]
            if not known.all():
                batch[column] = batch[column].where(known)
        yield batch


def candidate_batches(
    evaluation: pd.DataFrame, history_source: pd.DataFrame, recipe: Recipe, features: tuple[str, ...],
    *, strict_history: bool = False,
) -> tuple[list[tuple[pd.DataFrame, dict]], list[np.ndarray]]:
    """Project real candidate inputs and retain position mapping exclusively in the judge."""
    if not recipe.chronological:
        return [(_view(evaluation, recipe, features, include_target=False), candidate_context(recipe))], [
            np.arange(len(evaluation))
        ]
    origins = evaluation[recipe.origin_col]
    grouped = origins.groupby(origins, sort=True).indices
    positions = list(grouped.values())
    if not positions:
        return [], []
    histories = _batch_histories(history_source, recipe, features, pd.DatetimeIndex(grouped), strict_history=strict_history)
    predictions = _batch_predictions(evaluation, recipe, features, positions)
    batches = [(frame, candidate_context(recipe, history=history))
               for frame, history in zip(predictions, histories, strict=True)]
    return batches, positions


def final_parity_probe(
    train: pd.DataFrame, history_source: pd.DataFrame, recipe: Recipe, features: tuple[str, ...],
) -> tuple[list[tuple[pd.DataFrame, dict]], list[np.ndarray]]:
    """Check final state replay without using the sealed holdout file."""
    if not recipe.chronological:
        return candidate_batches(train.tail(128), history_source, recipe, features)
    origin = train[recipe.origin_col]
    template = train.loc[origin.eq(origin.max())].copy(deep=True)
    template[recipe.origin_col] = recipe.deployment_start
    return candidate_batches(template, history_source, recipe, features)


def _mutate_column(series: pd.Series, seed: int) -> pd.Series:
    """Change future values deterministically without depending on their earlier-row means."""
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        count = len(series.cat.categories)
        if count == 0:
            return series.copy()
        codes = series.cat.codes.to_numpy()
        mutated = (codes + 1) % count if count > 1 else np.where(codes == -1, 0, -1)
        return pd.Series(pd.Categorical.from_codes(mutated, dtype=dtype), index=series.index)
    rng = np.random.default_rng(seed)
    if pd.api.types.is_bool_dtype(dtype):
        return ~series.fillna(False)
    if pd.api.types.is_integer_dtype(dtype):
        bounds = np.iinfo(getattr(dtype, "numpy_dtype", dtype))
        extreme = pd.Series(bounds.max, index=series.index, dtype=dtype)
        return extreme.where(series.fillna(0).ne(bounds.max), bounds.min)
    if pd.api.types.is_float_dtype(dtype):
        bounds = np.finfo(getattr(dtype, "numpy_dtype", dtype))
        signs = np.where(series.fillna(0).to_numpy() >= 0, 1.0, -1.0)
        magnitude = min(1e12, bounds.max ** 0.5)
        extreme = pd.Series(magnitude * signs, index=series.index, dtype=dtype)
        return extreme.where(extreme.ne(series), extreme / 2)
    if pd.api.types.is_datetime64_any_dtype(dtype):
        fixed = pd.Timestamp("2098-01-01", tz=getattr(dtype, "tz", None))
        return pd.Series(fixed, index=series.index, dtype=dtype).where(series.ne(fixed), fixed - pd.Timedelta(days=1))
    replacement = pd.Series(
        [f"future-perturbation-{seed}-{number}" for number in rng.permutation(len(series))],
        index=series.index,
    )
    return replacement.astype(dtype) if pd.api.types.is_string_dtype(dtype) else replacement


def _mutate_target(series: pd.Series, recipe: Recipe) -> pd.Series:
    if recipe.task in {"binary", "multiclass"}:
        changed = series.copy()
        for label, replacement in zip(recipe.classes, (*recipe.classes[1:], recipe.classes[0]), strict=True):
            changed = changed.mask(series.eq(label), replacement)
        return changed.mask(series.isna(), recipe.classes[0])
    changed = _mutate_column(series, recipe.seed)
    return changed.clip(lower=0) if recipe.task == "ranking" else changed


def training_boundary_replay(full: pd.DataFrame, fold: Fold, recipe: Recipe) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Change labels outside the registered training window and rebuild its inputs."""
    protected = full.index.isin(fold.train.index)
    if recipe.chronological:
        # Validation rows are always part of the mutation, even when labels have since matured.
        protected &= ~full.index.isin(fold.evaluation.index)
    changed = full.copy(deep=True)
    changed.loc[~protected, recipe.target_col] = _mutate_target(full.loc[~protected, recipe.target_col], recipe)
    train = (
        _train_before(changed, recipe, fold.train_end, strict=False)
        if recipe.chronological else changed.loc[fold.train.index]
    )
    return train, changed


def _ranking_peer_replacement(frame, group_col, kept_groups, changed_groups):
    kept = [frame.iloc[positions] for positions in kept_groups]
    peers = []
    for index, positions in enumerate(changed_groups):
        peer_id = frame[group_col].iloc[positions[0]]
        peers.append(kept[index % len(kept)].assign(**{group_col: peer_id}))
    return pd.concat([*kept, *peers], ignore_index=True)


def batch_mutation_probes(
    frame: pd.DataFrame, recipe: Recipe, rng: np.random.Generator,
) -> Iterator[tuple[str, pd.DataFrame, np.ndarray, np.ndarray]]:
    """Yield probe frames and position maps while keeping complete ranking groups."""
    size = len(frame)
    if size < 2:
        return
    rows = np.arange(size)
    if recipe.task == "ranking":
        group_col = recipe.origin_col or recipe.group_col
        groups = list(frame.groupby(group_col, sort=False).indices.values())
        group_order = rng.permutation(len(groups))
        order = np.concatenate([rng.permutation(groups[index]) for index in group_order])
    else:
        order = rng.permutation(size)
    if np.array_equal(order, rows):
        order = order[::-1]
    yield "row_order_invariance", frame.iloc[order].reset_index(drop=True), np.argsort(order), rows
    if recipe.task == "ranking":
        if recipe.origin_col:
            # A candidate score must not depend on other contenders at the same decision time.
            for group in groups:
                if len(group) < 2:
                    continue
                kept = rng.choice(group, size=min(2, len(group)), replace=False)
                for position in kept:
                    yield "single_row_invariance", frame.iloc[[position]].reset_index(drop=True), rows[:1], np.array([position])
                replacement = rows.copy()
                replacement[group] = kept[0]
                edited = frame.iloc[replacement].reset_index(drop=True)
                if recipe.group_col:
                    edited[recipe.group_col] = frame[recipe.group_col].to_numpy()
                preserved = np.array([kept[0]])
                yield "within_origin_mutation", edited, preserved, preserved
        if len(groups) > 1:
            middle = len(groups) // 2
            halves = [groups[:middle], groups[middle:]]
            for kept, changed in zip(halves, reversed(halves), strict=True):
                positions = np.concatenate(kept)
                actual = np.arange(len(positions))
                yield "batch_split", frame.iloc[positions].reset_index(drop=True), actual, positions
                replacement = _ranking_peer_replacement(frame, group_col, kept, changed)
                yield "other_row_mutation", replacement, actual, positions
        return
    halves = np.array_split(rows, 2)
    metadata = [column for column in (recipe.origin_col, recipe.group_col) if column]
    for keep, change in zip(halves, reversed(halves), strict=True):
        yield "batch_split", frame.iloc[keep].reset_index(drop=True), np.arange(len(keep)), keep
        replacement = rows.copy()
        replacement[change] = np.resize(keep, len(change))
        changed = frame.iloc[replacement].reset_index(drop=True)
        for column in metadata:
            changed[column] = frame[column]
        yield "other_row_mutation", changed, keep, keep


def future_probes(
    evaluation: pd.DataFrame, full: pd.DataFrame, recipe: Recipe, features: tuple[str, ...],
) -> FutureProbe | None:
    """Build paired shadow evaluations whose current prefix has identical inputs and history."""
    if not recipe.chronological:
        return None
    origins = evaluation[recipe.origin_col]
    origin = origins.min()
    positions = np.flatnonzero(origins.eq(origin).to_numpy())
    current = evaluation.iloc[positions]
    future = full[recipe.origin_col].gt(origin)
    later = full.loc[future]
    mutable = [
        column for column in all_feature_subsets(full, recipe)["all_features"]
        if column not in recipe.time_columns and column != recipe.group_col and column not in recipe.masked_feature_cols
    ]
    if later.empty:
        later = (current if recipe.task == "ranking" else current.head(_SHADOW_ROWS)).copy(deep=True)
        later[recipe.origin_col] = origin + pd.Timedelta(days=1)
        changed = later.copy(deep=True)
        changed_full = full
        for offset, column in enumerate(mutable):
            changed[column] = _mutate_column(changed[column], recipe.seed + offset)
        changed[recipe.target_col] = _mutate_target(changed[recipe.target_col], recipe)
    else:
        changed_full = full.copy(deep=True)
        for offset, column in enumerate(mutable):
            changed_full.loc[future, column] = _mutate_column(later[column], recipe.seed + offset)
        changed_full.loc[future, recipe.target_col] = _mutate_target(later[recipe.target_col], recipe)
        later = (
            later.loc[later[recipe.origin_col].eq(later[recipe.origin_col].min())]
            if recipe.task == "ranking" else later.nsmallest(_SHADOW_ROWS, recipe.origin_col)
        )
        changed = changed_full.loc[later.index]
    history = candidate_context(recipe, history=_history(full, recipe, features, origin))
    prefix = _view(current, recipe, features, include_target=False)
    return FutureProbe(
        origin.isoformat(), positions,
        (pd.concat([prefix, _view(later, recipe, features, include_target=False)], ignore_index=True), history),
        (pd.concat([prefix, _view(changed, recipe, features, include_target=False)], ignore_index=True), history),
        changed_full,
    )
