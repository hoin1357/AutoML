"""Validate referee recipes and construct candidate views at prediction time."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
import io
from itertools import islice
import math
from pathlib import Path
import re
import tempfile
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, KFold, ShuffleSplit, StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit,
)

from harness.contracts.modeling import FinalFitScope, ObjectiveSpec, TaskType

from ._kitchen_worker import _eligible_history_rows, _HistoryContext
from ._referee_metrics import REGRESSION_SHORTFALL_GATES, SECONDARY_GATES, lower_is_better, validate_objective
from ._referee_temporal_rules import parse_temporal_rules
from .components._calibration import BAYES_COST, EMPIRICAL_CALIBRATION, chronological_calibration_fold, training_before
from .components._prediction_view import prediction_columns, prediction_views
from .runtime.common import DEFAULT_WORKER_TIMEOUT_SECONDS


_TASKS = {"regression", "binary", "multiclass", "ranking"}
_STATIC_MODES = {"stratified_kfold", "group_kfold", "kfold"}
_TEXT_TYPES = {"string", "str", "text", "categorical", "category", "code", "enum", "identifier", "id"}
_BOOLEAN_VALUES = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}
_DATE_VALUE = re.compile(
    r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{4})(?:[ T].*)?"
)
_ISO_BOUNDARY = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ].+)?")
_TIME_NAME = re.compile(r"(?:^|_)(?:date|time|timestamp|origin|available_on|target_on)(?:_|$)")
_SHADOW_ROWS = 64
_OBSERVED_TIER = "tier_1_observed_available_at"
_CSV_TIER = "tier_2_csv_conservative_lag"
ROLLING_OBSERVED = "rolling_observed"
MaturityLag = int | Literal["month_end"]
_DERIVED_TARGET_ON = "_harness_target_on"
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
    capacity: int | None
    miss_cost: float
    false_alarm_cost: float
    timeout: float
    history_max_origins: int | None
    availability_tier: Literal["tier_1_observed_available_at", "tier_2_csv_conservative_lag"] | None = None
    conservative_lag_assumption: str | None = None
    confirmation_folds: tuple[TimeFold, ...] = ()
    history_policy: Literal["rolling_observed"] | None = None
    gate_metric: str | None = None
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
    release_error_examples: bool = False
    calibration_fraction: float = 0.3
    min_promotion_gain: float | None = None
    final_fit_scope: FinalFitScope = "development_excluding_confirmation"
    objective_spec: ObjectiveSpec | None = None
    column_types: dict[str, str] = field(default_factory=dict)
    slice_specs: tuple = ()
    primary_slice_id: str | None = None
    contract_id: str | None = None
    holdout_identity_sha256: str | None = None
    duplicate_unit_col: str | None = None
    target_maturity_days: MaturityLag | None = None
    auxiliary_target_cols: tuple[str, ...] = ()

    @property
    def primary_slice(self):
        if self.primary_slice_id is not None:
            return next(spec for spec in self.slice_specs if spec.slice_id == self.primary_slice_id)
        return None

    @property
    def holdout_digests(self) -> tuple[str, ...]:
        if self.holdout_identity_sha256 in (None, self.holdout_sha256):
            return (self.holdout_sha256,)
        return (self.holdout_sha256, self.holdout_identity_sha256)

    @property
    def history_enabled(self) -> bool:
        # Recipes from before ExecutionContract support fixed training history.
        return self.chronological and (self.history_policy is not None or self.contract_id is None)

    @property
    def query_col(self) -> str | None:
        return self.origin_col or self.group_col

    @property
    def chronological(self) -> bool:
        return self.split_mode == "chronological"

    @property
    def search_fold_ids(self) -> tuple[str, ...]:
        if self.chronological:
            return tuple(fold.fold_id for fold in self.folds)
        return tuple(f"fold-{index}" for index in range(1, self.n_splits + 1))

    @property
    def static_ranking(self) -> bool:
        return self.task == "ranking" and not self.chronological

    @property
    def cohort_column(self) -> str | None:
        return self.cohort_on_col or self.origin_col

    @property
    def search_end(self) -> pd.Timestamp | None:
        """Exclusive cohort boundary; a decision may precede its cohort."""
        return self.confirmation_folds[0].validation_start if self.confirmation_folds else self.holdout_start

    @property
    def search_label_end(self) -> pd.Timestamp | None:
        """First possible unseen decision, not the later confirmation cohort date."""
        if self.cohort_max_lead_days is None:
            return self.search_end
        return self.search_end - pd.Timedelta(days=self.cohort_max_lead_days)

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


def validate_static_ranking_split(task, split_mode, group_col) -> None:
    if task == "ranking" and split_mode != "chronological" and (split_mode != "group_kfold" or not group_col):
        raise ValueError("Static ranking requires split_mode='group_kfold' and group_col as the query identifier.")


def _ranking_query_keys(values: pd.Series) -> pd.Series:
    keys = values.astype("string")
    if keys.isna().any() or keys.str.strip().eq("").any():
        raise ValueError("Static ranking requires present query identifiers in group_col.")
    return keys


def check_ranking_query_partition(train_keys, evaluation_keys, *, boundary: str, source_keys=None) -> None:
    train_counts = Counter(train_keys)
    evaluation_counts = Counter(evaluation_keys)
    if train_counts.keys() & evaluation_counts.keys():
        raise ValueError(f"{boundary} must have disjoint ranking queries.")
    if source_keys is not None and train_counts + evaluation_counts != Counter(source_keys):
        raise ValueError(f"{boundary} must preserve every complete ranking query list.")


def parse_recipe(document: dict) -> Recipe:
    """Freeze all split semantics and every customer gate before loading development rows."""
    if not isinstance(document, dict):
        raise ValueError("A referee recipe must be a JSON object.")
    required = {"task", "target_col", "split_mode", "holdout_sha256"}
    optional = {
        "n_splits", "seed", "classes", "group_col", "row_id_col", "origin_col", "target_on_col",
        "target_maturity_days", "auxiliary_target_cols",
        "available_on_col", "holdout_start", "folds", "feature_available_on", "feature_cols",
        "feature_subsets", "rule_baselines", "capacity", "miss_cost", "false_alarm_cost", "timeout", "history_max_origins",
        "availability_tier", "timestamp_trust", "conservative_lag_assumption", "confirmation_folds", "history_policy",
        "gate_metric", "categorical_rule_baselines", "cohort_on_col", "cohort_max_lead_days", "threshold_policy",
        "confirmation_fraction", "calibration_fraction", "gate", "secondary_gates", "temporal_rule_baselines",
        "history_feature_cols", "release_regression_holdout_rows", "release_error_examples",
        "regression_large_shortfall_threshold",
        "min_promotion_gain",
        "final_fit_scope", "objective_spec", "column_types", "slice_specs", "primary_slice_id",
        "contract_id", "holdout_identity_sha256", "duplicate_unit_col",
    }
    if not required <= document.keys() <= required | optional:
        raise ValueError("Invalid referee recipe keys.")
    task = _name(document["task"], "task")
    final_fit_scope = _name(document.get("final_fit_scope", "development_excluding_confirmation"), "final_fit_scope")
    if final_fit_scope not in {"search_only", "development_excluding_confirmation", "full_development_before_holdout"}:
        raise ValueError("Unsupported final_fit_scope.")
    mode = _name(document["split_mode"], "split_mode")
    target = _name(document["target_col"], "target_col")
    if task not in _TASKS or mode not in _STATIC_MODES | {"chronological"}:
        raise ValueError("Unsupported referee task or split_mode.")
    release_rows = document.get("release_regression_holdout_rows", False)
    if type(release_rows) is not bool or (release_rows and task != "regression"):
        raise ValueError("release_regression_holdout_rows must be a boolean and requires a regression task.")
    release_error_examples = document.get("release_error_examples", False)
    if type(release_error_examples) is not bool:
        raise ValueError("release_error_examples must be a boolean.")
    threshold_policy = None
    if task == "binary":
        threshold_policy = _name(document.get("threshold_policy", EMPIRICAL_CALIBRATION), "threshold_policy")
        if threshold_policy not in {EMPIRICAL_CALIBRATION, BAYES_COST}:
            raise ValueError("threshold_policy must be 'empirical_calibration' or 'bayes_cost'.")
    elif "threshold_policy" in document:
        raise ValueError("threshold_policy requires task='binary'.")
    gate_metric = _name(document.get("gate_metric"), "gate_metric", optional=True)
    objective = document.get("objective_spec")
    if objective is not None:
        objective = validate_objective(task, ObjectiveSpec.model_validate(objective))
        if gate_metric is not None and gate_metric != objective.metric_id:
            raise ValueError("gate_metric and objective_spec must name the same metric.")
    elif gate_metric is not None:
        validate_objective(task, ObjectiveSpec(metric_id=gate_metric))
    categorical_rules = _names(document.get("categorical_rule_baselines", ()), "categorical_rule_baselines")
    sha = document["holdout_sha256"]
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("Register holdout_sha256 as a lowercase SHA-256 digest.")
    identity = document.get("holdout_identity_sha256")
    if identity is not None and (not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity)):
        raise ValueError("Register holdout_identity_sha256 as a lowercase SHA-256 digest.")
    direction = "max" if lower_is_better(objective or task, metric=None if objective else gate_metric) else "min"
    gate = document.get("gate", {})
    if not isinstance(gate, dict) or not gate.keys() <= {f"mean_{direction}", f"worst_{direction}", "min_gain"}:
        raise ValueError(f"gate may contain only mean_{direction}, worst_{direction} and min_gain.")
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
    validate_static_ranking_split(task, mode, group)
    row_id = _name(document.get("row_id_col"), "row_id_col", optional=True)
    origin = _name(document.get("origin_col"), "origin_col", optional=True)
    target_on = _name(document.get("target_on_col"), "target_on_col", optional=True)
    maturity_days = _target_maturity_days(document.get("target_maturity_days"))
    if target_on == _DERIVED_TARGET_ON:
        raise ValueError("Register a real target_on_col or explicit target_maturity_days.")
    if maturity_days is not None:
        if mode != "chronological" or target_on is not None:
            raise ValueError("target_maturity_days requires chronological evaluation without target_on_col.")
        target_on = _settlement_column(target_on, maturity_days)
    available_on = _name(document.get("available_on_col"), "available_on_col", optional=True)
    cohort_on = _name(document.get("cohort_on_col"), "cohort_on_col", optional=True)
    max_lead = document.get("cohort_max_lead_days")
    if (cohort_on is None) != (max_lead is None) or (cohort_on and mode != "chronological"):
        raise ValueError("cohort_on_col and cohort_max_lead_days must be used together in chronological mode.")
    if max_lead is not None:
        max_lead = _integer(max_lead, "cohort_max_lead_days", 0, 36500)
    tier, assumption = _availability(document, available_on, chronological=mode == "chronological")
    unit = _name(document.get("duplicate_unit_col"), "duplicate_unit_col", optional=True)
    if unit and (mode not in {"kfold", "stratified_kfold"} or not document.get("feature_cols")):
        raise ValueError("Duplicate units require an independent static split with explicit features.")
    metadata = [column for column in (target, origin, target_on, available_on, cohort_on, group, row_id, unit)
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
    if set(publications) & set(metadata) or set(publications.values()) & {target, origin, group, row_id, cohort_on, unit}:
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
            raise ValueError("Chronological evaluation requires origin_col and either target_on_col or explicit target_maturity_days.")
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
    if final_fit_scope == "full_development_before_holdout" and not (confirmation or confirmation_fraction is not None):
        raise ValueError("Full development refit requires a locked Confirmation partition.")
    subsets = document.get("feature_subsets", {})
    if not isinstance(subsets, dict):
        raise ValueError("feature_subsets must map names to lists of columns.")
    subsets = {_name(name, "feature subset name"): _names(cols, name) for name, cols in subsets.items()}
    feature_cols = _names(document["feature_cols"], "feature_cols") if "feature_cols" in document else None
    rules = _names(document.get("rule_baselines", ()), "rule_baselines")
    if unit and unit in {*feature_cols, *rules, *categorical_rules, *(c for cols in subsets.values() for c in cols)}:
        raise ValueError("Duplicate units cannot be model inputs or rules.")
    auxiliary = _names(document.get("auxiliary_target_cols", ()), "auxiliary_target_cols")
    if auxiliary:
        # A separate settlement clock is required before a chronological task
        # can safely train against anything other than the primary outcome.
        if mode == "chronological" or not feature_cols:
            raise ValueError("auxiliary_target_cols require a static split with explicit feature_cols.")
        if set(auxiliary) & {*metadata, *feature_cols, *rules, *categorical_rules}:
            raise ValueError("auxiliary_target_cols cannot be predictors, rule inputs, primary labels or metadata.")
    history_cols = document.get("history_feature_cols")
    history_cols = _names(history_cols, "history_feature_cols") if history_cols is not None else None
    if history_cols is not None and history_policy != ROLLING_OBSERVED:
        raise ValueError("history_feature_cols requires history_policy='rolling_observed'.")
    if history_cols is not None and feature_cols is not None and not set(history_cols) <= set(feature_cols):
        raise ValueError("history_feature_cols must be registered features.")
    params = objective.params if objective is not None else {}
    for key in ("miss_cost", "false_alarm_cost", "capacity"):
        parameter = params.get(key, params.get("k") if key == "capacity" else None)
        if parameter is not None and key in document and document[key] != parameter:
            raise ValueError(f"{key} must agree with objective_spec.")
    miss = _number(document.get("miss_cost", params.get("miss_cost", 1.0)), "miss_cost")
    false_alarm = _number(document.get("false_alarm_cost", params.get("false_alarm_cost", 1.0)), "false_alarm_cost")
    if miss + false_alarm == 0:
        raise ValueError("At least one binary error cost must be positive.")
    calibration_fraction = _number(document.get("calibration_fraction", 0.3), "calibration_fraction")
    if not 0.1 <= calibration_fraction <= 0.5:
        raise ValueError("calibration_fraction must be between 0.1 and 0.5 inclusive.")
    history_limit = document.get("history_max_origins")
    column_types = document.get("column_types") or {}
    if not isinstance(column_types, dict):
        raise ValueError("column_types must map column names to data types.")
    column_types = {_name(name, "typed column"): _name(kind, "column type").strip().lower()
                    for name, kind in column_types.items()}
    from ._referee_evidence import parse_search_slice_specs
    slices = parse_search_slice_specs(document.get("slice_specs"))
    slice_columns = set(feature_cols or ()) | {group, origin}
    if feature_cols is not None and any(item.column not in slice_columns for item in slices):
        raise ValueError("Search slices require approved predictor columns.")
    primary_slice_id = _name(document.get("primary_slice_id"), "primary_slice_id", optional=True)
    if primary_slice_id is not None:
        primary = next((item for item in slices if item.slice_id == primary_slice_id), None)
        if primary is None:
            raise ValueError("primary_slice_id requires a matching registered slice.")
        if (primary.column not in (feature_cols or ()) or primary.column in metadata
                or primary.column in publications.values()):
            raise ValueError("primary_slice_id requires an explicitly approved predictor.")
        capacity = document.get("capacity", params.get("capacity", params.get("k")))
        if task not in {"binary", "regression"} or (task == "binary" and capacity is not None):
            raise ValueError("primary_slice_id supports regression or binary prediction without capacity.")
    return Recipe(
        task=task,
        final_fit_scope=final_fit_scope,
        target_col=target,
        auxiliary_target_cols=auxiliary,
        split_mode=mode,
        holdout_sha256=sha,
        holdout_identity_sha256=identity,
        gate=gates,
        n_splits=_integer(document.get("n_splits", 3), "n_splits", 2),
        seed=_integer(document.get("seed", 0), "seed", 0, 2**32 - 1),
        classes=_classes(document.get("classes", ()), task),
        group_col=group,
        duplicate_unit_col=unit,
        row_id_col=row_id,
        origin_col=origin,
        target_on_col=target_on,
        target_maturity_days=maturity_days,
        available_on_col=available_on,
        holdout_start=holdout_start,
        folds=folds,
        feature_available_on=publications,
        feature_cols=feature_cols,
        feature_subsets=subsets,
        rule_baselines=rules,
        capacity=(None if task == "binary" and document.get("capacity") is None else
                  _integer(document.get("capacity", params.get("capacity", params.get("k", 1))), "capacity", 1)),
        miss_cost=miss,
        false_alarm_cost=false_alarm,
        timeout=_number(document.get("timeout", DEFAULT_WORKER_TIMEOUT_SECONDS), "timeout", positive=True),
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
        release_error_examples=release_error_examples,
        objective_spec=objective,
        column_types=column_types,
        slice_specs=slices,
        primary_slice_id=primary_slice_id,
        contract_id=_name(document.get("contract_id"), "contract_id", optional=True),
    )


def _read_frame(
    data, recipe: Recipe, *, search_only: bool = False, preserve_source_rows: bool = False,
    allow_chronological_holdout_rows: bool = False,
) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy(deep=True)
    # Rewind the same immutable snapshot for selection and projection. Decoding the
    # entire CSV into StringIO would keep another full copy alive during parsing.
    raw = data if isinstance(data, bytes) else Path(data).read_bytes()
    try:
        with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
            return _read_csv_frame(stream, recipe, search_only, preserve_source_rows, allow_chronological_holdout_rows)
    except (UnicodeError, csv.Error, pd.errors.ParserError) as exc:
        raise ValueError("Referee input must be a valid UTF-8 CSV.") from exc


def _read_csv_frame(stream, recipe, search_only, preserve_source_rows, allow_chronological_holdout_rows):
    headings = next(csv.reader(stream, strict=True), [])
    if not headings or len(set(headings)) != len(headings) or any(not name.strip() for name in headings):
        raise ValueError("CSV requires a nonempty header with unique column names.")

    def records():
        stream.seek(0)
        rows = csv.reader(stream, strict=True)
        next(rows)
        for row in rows:
            if row and len(row) != len(headings):
                raise ValueError("CSV rows must match the registered header width.")
            if row:
                yield row

    chrono_search = search_only and (recipe.confirmation_folds or recipe.cohort_on_col) and recipe.cohort_column in headings
    grouped_confirmation = recipe.confirmation_fraction is not None and recipe.split_mode == "group_kfold"
    split_column = recipe.group_col if grouped_confirmation else recipe.target_col
    static_search = search_only and recipe.confirmation_fraction is not None and split_column in headings
    text_columns = {name for name, kind in recipe.column_types.items() if kind in _TEXT_TYPES}
    if recipe.classes and isinstance(recipe.classes[0], str):
        text_columns.add(recipe.target_col)
    if recipe.task == "multiclass" and recipe.target_col in text_columns:
        text_columns.update(recipe.rule_baselines)
    if grouped_confirmation or recipe.static_ranking:
        text_columns.add(recipe.group_col)
    if recipe.row_id_col:
        text_columns.add(recipe.row_id_col)
    if recipe.duplicate_unit_col:
        text_columns.add(recipe.duplicate_unit_col)
    # Preserve lexical identifiers (including 'NA') while leaving pandas'
    # customary missing-value handling intact for untyped columns.
    converters = dict.fromkeys(text_columns, _lexical_value)
    if chrono_search:
        settlement = recipe.target_on_col if recipe.target_maturity_days is None else recipe.origin_col
        if settlement not in headings:
            raise ValueError(f"Referee data is missing registered columns: {settlement}")
        names = list(dict.fromkeys((recipe.cohort_column, settlement)))
        positions = [headings.index(name) for name in names]
        keys = (tuple(row[i] for i in positions) for row in records())
        masks = []
        while block := list(islice(keys, 32768)):
            clocks = pd.DataFrame(block, columns=names)
            masks.append(_chronological_search_mask(
                clocks, recipe, allow_holdout_rows=allow_chronological_holdout_rows,
            ).to_numpy())
        keep = np.concatenate(masks) if masks else np.empty(0, dtype=bool)
    else:
        count = sum(1 for _ in records())
        stream.seek(0)
        if not static_search:
            return pd.read_csv(stream, index_col=False, on_bad_lines="error", converters=converters)
        if recipe.duplicate_unit_col:
            keys = [recipe.duplicate_unit_col]
            if recipe.split_mode == "stratified_kfold":
                keys.append(recipe.target_col)
            split_keys = pd.read_csv(stream, usecols=keys, converters=converters)
        elif recipe.split_mode == "kfold":
            split_keys = pd.DataFrame(index=pd.RangeIndex(count))
        else:
            split_keys = pd.read_csv(stream, usecols=[split_column], converters=converters)
        selected, _ = static_confirmation_indices(split_keys, recipe)
        keep = np.zeros(count, dtype=bool)
        keep[selected] = True
        del split_keys, selected

    # Only Search records may affect predictor and target dtypes. Match logical
    # CSV records, not physical line numbers, so quoted newlines stay intact.
    with tempfile.SpooledTemporaryFile(max_size=8 * 1024**2, mode="w+", encoding="utf-8", newline="") as search:
        writer = csv.writer(search)
        writer.writerow(headings)
        writer.writerows(row for row, include in zip(records(), keep, strict=True) if include)
        search.seek(0)
        frame = pd.read_csv(search, index_col=False, on_bad_lines="error", converters=converters)
    if preserve_source_rows:
        frame.index = np.flatnonzero(keep)
    return frame


def _lexical_value(value):
    return value if value else np.nan


def static_ranking_query_keys(data: pd.DataFrame | bytes, recipe: Recipe) -> pd.Series:
    column = recipe.group_col
    if isinstance(data, bytes):
        data = pd.read_csv(io.BytesIO(data), usecols=[column], converters={column: _lexical_value})
    return _ranking_query_keys(data[column])


def _contains_dates(frame: pd.DataFrame, target_col: str, *, active_columns: set[str] | None = None) -> bool:
    for column in frame.columns.difference([target_col], sort=False):
        if active_columns is not None and column not in active_columns:
            continue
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


def _period_end(value):
    # A month label describes a whole period. Do not expose its outcome
    # at the start of the month or relax the syntax of fold boundaries.
    if isinstance(value, str) and len(value) == 7 and re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", value):
        return (pd.Timestamp(value + "-01") + pd.offsets.MonthEnd(0)).date().isoformat()
    return value


def _timestamp_series(series: pd.Series, *, nullable: bool) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError(f"Column {series.name} requires ISO calendar dates or timestamps.")
    if not pd.api.types.is_datetime64_any_dtype(series):
        series = series.map(_period_end, na_action="ignore")
        for value in series.dropna():
            if not isinstance(value, (date, datetime, np.datetime64)) and (
                not isinstance(value, str) or not _ISO_BOUNDARY.fullmatch(value)
            ):
                raise ValueError(f"Column {series.name} requires ISO calendar dates or timestamps.")
    parsed = pd.to_datetime(series, utc=True, format="mixed", errors="coerce")
    if (parsed.isna() & series.notna()).any() or (not nullable and parsed.isna().any()):
        raise ValueError(f"Invalid calendar date or timestamp in {series.name}.")
    return parsed


def _settlement_column(target_on_col: str | None, maturity_days: MaturityLag | None) -> str | None:
    return _DERIVED_TARGET_ON if maturity_days is not None else target_on_col


def _target_maturity_days(value) -> MaturityLag | None:
    if value == "month_end":
        return value
    return None if value is None else _integer(value, "target_maturity_days", 0, 36500)


def _target_maturity_times(origins: pd.Series, days: MaturityLag) -> pd.Series:
    try:
        delay = pd.offsets.MonthEnd(0) if days == "month_end" else pd.Timedelta(days=days)
        return origins + delay
    except (OverflowError, pd.errors.OutOfBoundsDatetime):
        raise ValueError("target_maturity_days places settlement outside the supported calendar range.") from None


def _chronological_search_mask(frame, recipe, *, allow_holdout_rows=False):
    cohort = _timestamp_series(frame[recipe.cohort_column], nullable=False)
    if not allow_holdout_rows and cohort.ge(recipe.holdout_start).any():
        boundary = "cohort" if recipe.cohort_on_col else "origin"
        raise ValueError(f"Table rows cross the registered holdout {boundary} boundary.")
    selected = cohort.lt(recipe.search_end)
    # Never consult the outcome clock of a locked row when preparing Search.
    if recipe.target_maturity_days is None:
        settled = _timestamp_series(frame.loc[selected, recipe.target_on_col], nullable=False)
    else:
        origins = _timestamp_series(frame.loc[selected, recipe.origin_col], nullable=False)
        settled = _target_maturity_times(origins, recipe.target_maturity_days)
    return selected & settled.lt(recipe.search_label_end).reindex(frame.index, fill_value=False)


def _normalize_input_types(frame: pd.DataFrame, recipe: Recipe) -> None:
    """Apply the same feature, identity and clock types to labelled and unlabelled rows."""
    for name, kind in recipe.column_types.items():
        if name not in frame or name in recipe.time_columns or (recipe.static_ranking and name == recipe.group_col):
            continue
        if kind in _TEXT_TYPES:
            frame[name] = frame[name].astype("string")
        elif kind in {"bool", "boolean"} and name not in {recipe.target_col, recipe.row_id_col}:
            values = frame[name].astype("string").str.strip().str.lower()
            parsed = values.map(_BOOLEAN_VALUES)
            if (values.notna() & parsed.isna()).any():
                raise ValueError(f"Column {name} requires boolean values.")
            # A nullable dtype survives masking even if the input has no missing values.
            frame[name] = parsed.astype("boolean")
    if recipe.static_ranking:
        frame[recipe.group_col] = static_ranking_query_keys(frame, recipe)
    elif recipe.group_col and frame[recipe.group_col].isna().any():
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
        for column in recipe.time_columns & set(frame.columns):
            frame[column] = _timestamp_series(frame[column], nullable=column in nullable_columns)


def prepare_frame(
    data, recipe: Recipe, *, holdout: bool = False, search_only: bool = False, preserve_source_rows: bool = False,
    allow_chronological_holdout_rows: bool = False,
) -> pd.DataFrame:
    """Load the judge's raw frame while normalizing and checking trusted time metadata."""
    if holdout and search_only:
        raise ValueError("The holdout cannot be prepared as Search data.")
    frame = _read_frame(
        data, recipe, search_only=search_only, preserve_source_rows=preserve_source_rows,
        allow_chronological_holdout_rows=allow_chronological_holdout_rows,
    )
    if isinstance(data, pd.DataFrame):
        frame = frame.reset_index(drop=True)
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Referee data must have rows and unique column names.")
    for column in frame.columns:
        _name(column, "input column name")
    required = {
        recipe.target_col, *recipe.time_columns, *recipe.rule_baselines,
        *recipe.categorical_rule_baselines, *recipe.feature_available_on,
    }
    if recipe.chronological and _DERIVED_TARGET_ON in frame:
        raise ValueError(f"Input data cannot contain the reserved outcome clock {_DERIVED_TARGET_ON!r}.")
    if recipe.target_maturity_days is not None:
        required.remove(_DERIVED_TARGET_ON)
    required.update(recipe.feature_cols or ())
    if holdout and recipe.auxiliary_target_cols:
        frame = frame.drop(columns=list(recipe.auxiliary_target_cols), errors="ignore")
    else:
        required.update(recipe.auxiliary_target_cols)
    required.update(column for columns in recipe.feature_subsets.values() for column in columns)
    if recipe.group_col:
        required.add(recipe.group_col)
    if recipe.duplicate_unit_col and not holdout:
        required.add(recipe.duplicate_unit_col)
    if recipe.row_id_col:
        required.add(recipe.row_id_col)
    if not required <= set(frame.columns):
        raise ValueError("Referee data is missing registered columns: " + ", ".join(sorted(required - set(frame.columns))))
    if search_only and isinstance(data, pd.DataFrame):
        if recipe.confirmation_fraction is not None:
            train, _ = static_confirmation_indices(frame, recipe)
            frame = frame.iloc[train].copy()
        elif recipe.confirmation_folds or recipe.cohort_on_col:
            selected = _chronological_search_mask(
                frame, recipe, allow_holdout_rows=allow_chronological_holdout_rows,
            )
            frame = frame.loc[selected].copy()
        if frame.empty:
            raise ValueError("The registered Search partition is empty.")
    _normalize_input_types(frame, recipe)
    if not holdout:
        for column in recipe.auxiliary_target_cols:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            if not np.isfinite(numeric.to_numpy(dtype=float)).all():
                raise ValueError("Training-only outcomes must have finite numeric values.")
            frame[column] = numeric
    if recipe.chronological:
        if recipe.target_maturity_days is not None:
            frame[recipe.target_on_col] = _target_maturity_times(frame[recipe.origin_col], recipe.target_maturity_days)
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
    else:
        # An unscoped recipe still requires checking every non-target column.
        active_columns = required | {spec.column for spec in recipe.slice_specs} if recipe.feature_cols else None
        if _contains_dates(frame, recipe.target_col, active_columns=active_columns):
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
    return training_before(
        frame, boundary, target_on_col=recipe.target_on_col, available_on_col=recipe.available_on_col or recipe.origin_col,
        cohort_on_col=recipe.cohort_on_col, strict=strict,
    )


def _check_fold(fold: Fold) -> Fold:
    if fold.train.empty or fold.evaluation.empty:
        raise ValueError(f"{fold.fold_id} needs both eligible training and validation rows.")
    return fold


def _split_units(frame, recipe):
    """Build one selection per original record, then restore all copies and their order."""
    column = recipe.duplicate_unit_col
    if not column:
        return frame, lambda indices: indices
    if column not in frame or frame[column].isna().any():
        raise ValueError("Duplicate units require a complete development key.")
    codes, _ = pd.factorize(frame[column], sort=False)
    units = frame.loc[~frame[column].duplicated()]

    def expand(indices):
        return np.flatnonzero(np.isin(codes, indices))

    return units, expand


def _mixed_units(frame, recipe):
    """A registered input vector may legitimately have different outcomes."""
    key = recipe.duplicate_unit_col
    if not key or recipe.split_mode != "stratified_kfold":
        return False
    return frame.groupby(key, sort=False)[recipe.target_col].nunique().gt(1).any()


def _stratified_group_confirmation(frame, recipe):
    # As with StratifiedShuffleSplit, use class support only, never a score.
    # Keep the registered fraction of *groups*, including mixed-label groups.
    groups = frame[recipe.duplicate_unit_col]
    labels, _ = pd.factorize(frame[recipe.target_col], sort=False)
    if (labels < 0).any():
        raise ValueError("Stratified confirmation requires complete labels.")
    counts = np.bincount(labels)
    splitter = GroupShuffleSplit(n_splits=16, test_size=recipe.confirmation_fraction, random_state=recipe.seed)
    best, discrepancy = None, math.inf
    for train, held in splitter.split(frame, groups=groups):
        support = np.bincount(labels[held], minlength=len(counts))
        if (support == 0).any() or (support == counts).any():
            continue
        delta = np.max(np.abs(support / counts - recipe.confirmation_fraction))
        if delta < discrepancy:
            best, discrepancy = (np.sort(train), np.sort(held)), delta
        if delta == 0:
            break
    if best is None:
        raise ValueError("confirmation_fraction cannot produce a group-disjoint stratified confirmation split.")
    return best


def make_folds(frame: pd.DataFrame, recipe: Recipe, *, fold_id: str | None = None) -> list[Fold]:
    if recipe.chronological:
        windows = recipe.folds
        if fold_id is not None:
            windows = tuple(window for window in windows if window.fold_id == fold_id)
            if not windows:
                raise ValueError("The requested fold is not a registered Search fold.")
        return _make_time_folds(frame, recipe, windows)
    units, expand = _split_units(frame, recipe)
    if _mixed_units(frame, recipe):
        groups, labels = frame[recipe.duplicate_unit_col], frame[recipe.target_col]
        support = groups.groupby(labels).nunique().reindex(recipe.classes or labels.unique(), fill_value=0)
        if support.empty or support.min() < recipe.n_splits:
            raise ValueError("Every class needs at least n_splits independent units for stratified_kfold.")
        splitter = StratifiedGroupKFold(n_splits=recipe.n_splits, shuffle=True, random_state=recipe.seed)
        indices = splitter.split(frame, labels, groups)
        expand = np.asarray  # The grouped splitter already returns row indices.
    elif recipe.split_mode == "stratified_kfold":
        labels = units[recipe.target_col]
        counts = labels.value_counts().reindex(recipe.classes or labels.unique(), fill_value=0)
        if counts.empty or counts.min() < recipe.n_splits:
            raise ValueError("Every class needs at least n_splits search rows for stratified_kfold.")
        splitter = StratifiedKFold(n_splits=recipe.n_splits, shuffle=True, random_state=recipe.seed)
        indices = splitter.split(units, labels)
    elif recipe.split_mode == "kfold":
        splitter = KFold(n_splits=recipe.n_splits, shuffle=True, random_state=recipe.seed)
        indices = splitter.split(units)
    else:
        groups = static_ranking_query_keys(frame, recipe) if recipe.static_ranking else frame[recipe.group_col]
        if groups.nunique() < recipe.n_splits:
            raise ValueError("group_kfold needs at least n_splits distinct groups.")
        splitter = GroupKFold(n_splits=recipe.n_splits)
        indices = splitter.split(frame, groups=groups)
    folds = [
        _check_fold(Fold(f"fold-{index}", frame.iloc[expand(train)], frame.iloc[expand(evaluation)]))
        for index, (train, evaluation) in enumerate(indices, 1)
        if fold_id is None or fold_id == f"fold-{index}"
    ]
    if not folds:
        raise ValueError("The requested fold is not a registered Search fold.")
    if recipe.static_ranking:
        validation_counts = Counter()
        for fold in folds:
            training_keys = static_ranking_query_keys(fold.train, recipe)
            evaluation_keys = static_ranking_query_keys(fold.evaluation, recipe)
            check_ranking_query_partition(training_keys, evaluation_keys,
                                          boundary=f"Search fold {fold.fold_id}", source_keys=groups)
            validation_counts.update(evaluation_keys)
        if fold_id is None and validation_counts != Counter(groups):
            raise ValueError("Search validation folds must score every complete ranking query list once.")
    return folds


def static_confirmation_indices(frame: pd.DataFrame, recipe: Recipe) -> tuple[np.ndarray, np.ndarray]:
    units, expand = _split_units(frame, recipe)
    if _mixed_units(frame, recipe):
        return _stratified_group_confirmation(frame, recipe)
    if recipe.split_mode == "kfold":
        splitter = ShuffleSplit(n_splits=1, test_size=recipe.confirmation_fraction, random_state=recipe.seed)
        train, evaluation = next(splitter.split(units))
        return expand(np.sort(train)), expand(np.sort(evaluation))
    if recipe.split_mode == "group_kfold":
        groups = (static_ranking_query_keys(frame, recipe) if recipe.static_ranking
                  else frame[recipe.group_col].astype("string"))
        if groups.isna().any():
            raise ValueError("Group identifiers must not be missing.")
        splitter = GroupShuffleSplit(n_splits=1, test_size=recipe.confirmation_fraction, random_state=recipe.seed)
        try:
            train, evaluation = next(splitter.split(frame, groups=groups))
        except ValueError as exc:
            raise ValueError("confirmation_fraction cannot produce a group-disjoint confirmation split.") from exc
        if recipe.static_ranking:
            check_ranking_query_partition(groups.iloc[train], groups.iloc[evaluation],
                                          boundary="Search and Confirmation", source_keys=groups)
        return np.sort(train), np.sort(evaluation)
    labels = units[recipe.target_col]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=recipe.confirmation_fraction, random_state=recipe.seed)
    try:
        train, evaluation = next(splitter.split(units, labels))
    except ValueError as exc:
        raise ValueError("confirmation_fraction cannot produce a stratified confirmation split.") from exc
    return expand(np.sort(train)), expand(np.sort(evaluation))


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


def _make_time_folds(frame, recipe, windows, *, allow_empty=False):
    cohorts = frame[recipe.cohort_column]
    outcomes = frame[recipe.target_on_col]
    folds = [
        Fold(
            window.fold_id,
            _train_before(frame, recipe, window.train_end, strict=False),
            frame.loc[cohorts.between(window.validation_start, window.validation_end)
                      & (outcomes < (recipe.search_label_end if window in recipe.folds else recipe.deployment_start))],
            window.train_end,
        )
        for window in windows
    ]
    return folds if allow_empty else [_check_fold(fold) for fold in folds]


def final_training(frame: pd.DataFrame, recipe: Recipe, *, deployment_refit: bool = False) -> pd.DataFrame:
    """Keep Confirmation out of fit inputs until an approved deployment refit."""
    if recipe.final_fit_scope not in {"search_only", "development_excluding_confirmation", "full_development_before_holdout"}:
        raise ValueError("Unsupported final_fit_scope.")
    include_confirmation = deployment_refit and recipe.final_fit_scope == "full_development_before_holdout"
    if not recipe.chronological:
        if recipe.confirmation_fraction is not None and not include_confirmation:
            train, _ = static_confirmation_indices(frame, recipe)
            return frame.iloc[train]
        return frame
    train = _train_before(frame, recipe, recipe.deployment_start, strict=True)
    if recipe.final_fit_scope == "search_only":
        if recipe.confirmation_folds:
            train = train.loc[_chronological_search_mask(train, recipe)]
        else:
            boundary = recipe.folds[-1].validation_end
            train = _train_before(train, recipe, boundary, strict=False)
            train = train.loc[train[recipe.cohort_column].le(boundary)]
    elif not include_confirmation:
        for window in recipe.confirmation_folds:
            train = train.loc[~train[recipe.cohort_column].between(window.validation_start, window.validation_end)]
    if train.empty:
        raise ValueError("No training labels were available strictly before the deployment boundary.")
    return train


def calibration_fold(train: pd.DataFrame, recipe: Recipe) -> Fold | None:
    """Reserve later origins when strictly prior training contains both classes."""
    fold = chronological_calibration_fold(
        train, target_col=recipe.target_col, classes=recipe.classes, origin_col=recipe.origin_col,
        target_on_col=recipe.target_on_col, available_on_col=recipe.available_on_col,
        cohort_on_col=recipe.cohort_on_col, calibration_fraction=recipe.calibration_fraction,
    )
    return None if fold is None else Fold(fold.fold_id, fold.train, fold.evaluation)


def all_feature_subsets(frame: pd.DataFrame, recipe: Recipe) -> dict[str, tuple[str, ...]]:
    reserved = recipe.internal_times | {recipe.target_col, recipe.row_id_col, *recipe.auxiliary_target_cols}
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
    recipe: Recipe, features: tuple[str, ...], *, history_clocks: tuple[str, ...] = (),
) -> list[str]:
    visible = tuple(dict.fromkeys(
        [*features, *[col for col in (recipe.origin_col, recipe.group_col) if col]]
    ))
    known_times = tuple(column for column in (recipe.target_on_col, recipe.available_on_col) if column)
    return list(dict.fromkeys((*visible, recipe.target_col, *known_times, *history_clocks)))


def _prediction_view_options(recipe: Recipe) -> dict:
    return dict(
        target_col=recipe.target_col, origin_col=recipe.origin_col, group_col=recipe.group_col,
        target_on_col=recipe.target_on_col, available_on_col=recipe.available_on_col,
        feature_available_on=recipe.feature_available_on,
        hidden_cols=(recipe.cohort_on_col, recipe.row_id_col, *recipe.auxiliary_target_cols),
    )


def candidate_prediction_columns(recipe: Recipe, features: tuple[str, ...]) -> list[str]:
    return prediction_columns(feature_cols=features, **_prediction_view_options(recipe))


def _mask_history_clocks(history, columns, cutoff):
    for column in columns:
        clock = history[column]
        known = clock.lt(cutoff)
        if not known.all():
            history[column] = clock.where(known)


def _view(
    frame: pd.DataFrame, recipe: Recipe, features: tuple[str, ...], *,
    include_target: bool, as_of: pd.Timestamp | None = None, strict_history: bool = False, for_fit: bool = False,
) -> pd.DataFrame:
    if not include_target:
        return next(_batch_predictions(frame, recipe, features, (None,)))
    history_clocks = ()
    if as_of is not None:
        features = history_features(recipe, features)
        history_clocks = _history_clock_columns(recipe, features)
    columns = _view_columns(recipe, features, history_clocks=history_clocks)
    if for_fit:
        columns.extend(recipe.auxiliary_target_cols)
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


def candidate_train(train: pd.DataFrame, recipe: Recipe, features: tuple[str, ...], *, for_fit=False) -> pd.DataFrame:
    return _view(train, recipe, features, include_target=True, for_fit=for_fit)


def search_prediction_view(frame: pd.DataFrame, recipe: Recipe, features=None) -> pd.DataFrame:
    """Search diagnostics use the same predictor masking as candidate inputs."""
    features = recipe.feature_cols if features is None else features
    if features is None:
        features = all_feature_subsets(frame, recipe)["all_features"]
    positions = [np.arange(len(frame))]
    if recipe.chronological:
        return next(_batch_predictions(frame, recipe, features, positions))
    return _view(frame, recipe, features, include_target=False)


def candidate_context(recipe: Recipe, *, history: pd.DataFrame | None = None) -> dict:
    from ._referee_metrics import objective_for

    objective = objective_for(recipe)
    context = {
        "history_df": history if recipe.history_enabled else None,
        "task": recipe.task,
        "target_col": recipe.target_col,
        "origin_col": recipe.origin_col,
        "group_col": recipe.group_col,
        "query_col": recipe.query_col,
        "classes": list(recipe.classes),
        "capacity": recipe.capacity,
        "miss_cost": recipe.miss_cost,
        "false_alarm_cost": recipe.false_alarm_cost,
        "threshold_policy": recipe.threshold_policy,
        "calibration_fraction": recipe.calibration_fraction,
        "n_splits": recipe.n_splits,
        "seed": recipe.seed,
        "objective_spec": objective.model_dump(mode="json"),
        "primary_metric": objective.metric_id,
        "history_policy": recipe.history_policy,
        "history_enabled": recipe.history_enabled,
        "target_on_col": recipe.target_on_col,
        "available_on_col": recipe.available_on_col,
        "cohort_on_col": recipe.cohort_on_col,
        "feature_available_on": dict(recipe.feature_available_on),
        "history_max_origins": recipe.history_max_origins,
    }
    if recipe.primary_slice_id is not None:
        context["primary_slice"] = asdict(recipe.primary_slice)
    return context


def _history(
    source: pd.DataFrame, recipe: Recipe, features: tuple[str, ...], origin: pd.Timestamp,
    *, strict_history: bool = False,
) -> pd.DataFrame:
    if recipe.history_max_origins == 0:
        return _view(source.iloc[:0], recipe, features, include_target=True, as_of=origin)
    strictly_prior = strict_history or recipe.history_policy == ROLLING_OBSERVED
    eligible = _eligible_history_rows(
        source, origin, recipe.origin_col, recipe.target_on_col, recipe.available_on_col, recipe.target_col, strictly_prior,
    )
    history = source.loc[eligible]
    if recipe.history_max_origins is not None:
        dates = history[recipe.origin_col].drop_duplicates().nlargest(recipe.history_max_origins)
        history = history.loc[history[recipe.origin_col].isin(dates)]
    return _view(history, recipe, features, include_target=True, as_of=origin, strict_history=strict_history)


def _batch_history_specs(source, recipe, features, cutoffs, *, strict_history=False):
    """Build one projected table and a cutoff or slice descriptor for each batch."""
    features = history_features(recipe, features)
    history_clocks = _history_clock_columns(recipe, features)
    columns = _view_columns(recipe, features, history_clocks=history_clocks)
    limit = recipe.history_max_origins
    strictly_prior = strict_history or recipe.history_policy == ROLLING_OBSERVED
    eligibility = {
        "origin_col": recipe.origin_col, "target_on_col": recipe.target_on_col,
        "available_on_col": recipe.available_on_col, "target_col": recipe.target_col,
        "strictly_prior": strictly_prior,
    }
    publications = {
        column: recipe.feature_available_on[column]
        for column in features if limit != 0 and column in recipe.feature_available_on
    }
    projected = list(dict.fromkeys((*columns, *publications.values())))
    if limit == 0:
        table = source.iloc[:0].loc[:, projected]
    else:
        # A row unavailable at the latest cutoff cannot enter any batch.
        table = source.loc[_eligible_history_rows(source, cutoffs[-1], **eligibility), projected]
    table = table.reset_index(drop=True)
    shared = {
        "table": table, "columns": columns, "publications": publications, "history_clocks": history_clocks,
        "eligibility": eligibility, "limit": limit, "order": None,
    }
    if table.empty:
        yield from ((shared, cutoff, (0, 0)) for cutoff in cutoffs)
        return

    origins = table[recipe.origin_col]
    order = None if origins.is_monotonic_increasing else origins.array.argsort(kind="stable")
    clocks = [pd.DatetimeIndex(table[column]) for column in
              (recipe.origin_col, recipe.target_on_col, recipe.available_on_col or recipe.origin_col)]
    origin_clock, target_clock, publish_clock = clocks if order is None else [clock.take(order) for clock in clocks]
    if not all(clock.is_monotonic_increasing for clock in (origin_clock, target_clock, publish_clock)):
        yield from ((shared, cutoff, None) for cutoff in cutoffs)
        return

    shared["order"] = order
    ends = np.minimum.reduce([
        origin_clock.searchsorted(cutoffs, side="left"),
        target_clock.searchsorted(cutoffs, side="left"),
        publish_clock.searchsorted(cutoffs, side="left" if strictly_prior else "right"),
    ])
    if limit is None:
        starts = np.zeros_like(ends)
    else:
        groups = np.r_[0, np.flatnonzero(origin_clock[1:] != origin_clock[:-1]) + 1]
        included = np.searchsorted(groups, ends, side="left")
        starts = groups[np.maximum(included - limit, 0)]

    for start, end, cutoff in zip(starts, ends, cutoffs, strict=True):
        yield shared, cutoff, (int(start), int(end))


def _batch_predictions(evaluation, recipe, features, positions):
    """Project columns once while retaining each batch's original masked dtypes."""
    batches = prediction_views(
        evaluation, batches=positions, feature_cols=features, **_prediction_view_options(recipe),
    )
    for batch in batches:
        yield batch.reset_index(drop=True)


def candidate_batches(
    evaluation: pd.DataFrame, history_source: pd.DataFrame, recipe: Recipe, features: tuple[str, ...],
    *, strict_history: bool = False,
) -> tuple[list[tuple[pd.DataFrame, Mapping]], list[np.ndarray]]:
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
    predictions = _batch_predictions(evaluation, recipe, features, positions)
    if not recipe.history_enabled:
        return [(frame, candidate_context(recipe)) for frame in predictions], positions
    histories = _batch_history_specs(
        history_source, recipe, features, pd.DatetimeIndex(grouped), strict_history=strict_history,
    )
    batches = [(frame, _HistoryContext(candidate_context(recipe), history))
               for frame, history in zip(predictions, histories, strict=True)]
    return batches, positions


def final_parity_probe(
    train: pd.DataFrame, history_source: pd.DataFrame, recipe: Recipe, features: tuple[str, ...],
) -> tuple[list[tuple[pd.DataFrame, Mapping]], list[np.ndarray]]:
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
    for column in recipe.auxiliary_target_cols:
        changed.loc[~protected, column] = _mutate_column(full.loc[~protected, column], recipe.seed)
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
        if column not in recipe.time_columns and column != recipe.group_col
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
    history = candidate_context(recipe, history=_history(full, recipe, features, origin) if recipe.history_enabled else None)
    prefix = _view(current, recipe, features, include_target=False)
    return FutureProbe(
        origin.isoformat(), positions,
        (pd.concat([prefix, _view(later, recipe, features, include_target=False)], ignore_index=True), history),
        (pd.concat([prefix, _view(changed, recipe, features, include_target=False)], ignore_index=True), history),
        changed_full,
    )
