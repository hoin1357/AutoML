"""Independent, outcome-blind split proposals; host-owned contract compilation."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import logging
from pathlib import Path
import re
from time import sleep
from typing import Literal

import pandas as pd
from pydantic import Field, ValidationError

from harness import _llm_json
from harness.broker.context import RoleContext
from harness.broker.injection_guard import InjectionBlocked, validate_output
from harness.broker.release import canonical_json, split_design_instruction
from harness.broker.transport import APITransport, TransportFailure, send_attempt, transport_retry_delay
from harness.contracts.common import Contract, Text
from harness.contracts.consultation import _scope_keys
from harness.contracts.modeling import ObjectiveSpec

from . import _referee_data, referee
from ._referee_evidence import _COMPARISONS, _slice_mask, parse_search_slice_specs, scoring_population
from ._referee_metrics import METRIC_REGISTRY, validate_objective
from .design_package import (
    ExecutionContract, RegressionCostConflict, ValidatedDesignPackage, build_execution_contract,
    execution_contract_to_referee_recipe, regression_cost_objective,
)

_BASELINE_FIELDS = ("temporal_rule_baselines", "rule_baselines", "categorical_rule_baselines")
_LOG = logging.getLogger(__name__)
_CONTRACT_FAILURE = "contract_validation_failed"
_SPLIT_METADATA_BATCH_ROWS = 4_096
# Only complete, static host messages can cross into a retry. Other exceptions
# can contain arbitrary provider text, CSV values, column names, or local paths.
_SAFE_CONTRACT_DETAILS = frozenset({
    "feature_cols request excluded or unapproved inputs.",
    "feature_available_on cannot override agreed publication clocks.",
    "config cannot override agreed objective_spec.",
    "capacity must agree with objective_spec.",
    "miss_cost must agree with objective_spec.",
    "false_alarm_cost must agree with objective_spec.",
    "Rule baselines must use approved features.",
    "Search slices require approved predictor columns.",
    "slice_specs must list declarative Search slice definitions.",
    "A Search slice needs slice_id, column and op, plus any operand.",
    "Search slice identifiers, columns and operators must be nonempty strings.",
    "Search slice identifiers must be unique.",
    "Search slice is_missing takes no operand.",
    "Search slice in requires a nonempty list of finite scalar operands.",
    "Search slice needs a supported operator and a finite scalar operand.",
    "stratified_kfold requires a classification task.",
    "Dated tables require split_mode='chronological'.",
    "Chronological evaluation requires origin_col and either target_on_col or explicit target_maturity_days.",
    "Full development refit requires a locked Confirmation partition.",
    "Referee data must have rows and unique column names.",
    "Group identifiers must not be missing.",
    "Registered row IDs must be present and unique.",
    "Every scorable referee row requires a target.",
    "Regression and ranking targets must be numerical.",
    "Targets must be finite, with nonnegative ranking relevance.",
    "Classification targets must be finite scalar labels.",
    "Table includes labels outside the registered classes.",
})


class FoldWindowSpec(Contract):
    fold_id: Text
    train_end: Text
    validation_start: Text
    validation_end: Text
    embargo_days: int = Field(default=0, ge=0)


class SplitPlanProposal(Contract):
    schema_version: Literal["split-plan-proposal.v1"] = "split-plan-proposal.v1"
    split_mode: Literal["chronological", "group_kfold", "stratified_kfold", "kfold"]
    folds: list[FoldWindowSpec] = Field(default_factory=list)
    confirmation_folds: list[FoldWindowSpec] = Field(default_factory=list)
    holdout_start: str | None = None
    confirmation_fraction: float | None = None
    n_splits: int | None = None
    screen_fold_ids: list[str] = Field(min_length=1)
    temporal_rule_baselines: dict[str, dict] = Field(default_factory=dict)
    rule_baselines: list[str] = Field(default_factory=list)
    categorical_rule_baselines: list[str] = Field(default_factory=list)
    slice_specs: list[dict] | None = None
    objective_spec: ObjectiveSpec | None = None
    rationale: Text


def _contract_error_reason(
    error: Exception, model: type[Contract] | None = None, *, fallback: str | None = None,
) -> str:
    if isinstance(error, ValidationError):
        field = None
        for issue in error.errors(include_input=False, include_context=False, include_url=False):
            # Pydantic wraps ValueErrors raised from host model validators.
            message = issue["msg"].removeprefix("Value error, ")
            if message in _SAFE_CONTRACT_DETAILS:
                return f"{_CONTRACT_FAILURE}: {message}"
            location = issue["loc"]
            if field is None and model is not None and location and location[0] in model.model_fields:
                field = location[0]
        if field is not None:
            return f"{_CONTRACT_FAILURE}: Invalid field {field}."
    elif len(error.args) == 1 and type(message := error.args[0]) is str and message in _SAFE_CONTRACT_DETAILS:
        return f"{_CONTRACT_FAILURE}: {message}"
    return f"{_CONTRACT_FAILURE}: {fallback}" if fallback else _CONTRACT_FAILURE


def split_plan_wire_schema(split_mode: str | None = None) -> dict:
    schema = SplitPlanProposal.model_json_schema()
    if split_mode is not None:
        modes = schema["properties"]["split_mode"]
        if split_mode not in modes["enum"]:
            raise ValueError("Invalid fixed split mode.")
        modes["enum"] = [split_mode]
    schema["properties"]["categorical_rule_baselines"]["description"] = (
        "Register the approved columns used to group the agreed comparison. Regression scores "
        "training means and medians for each column and their full combination."
    )
    schema["properties"]["temporal_rule_baselines"] = {
        "type": "string",
        "description": ('JSON object string mapping each rule name to operation and an integer periods (1 to 36500). '
                        'lag uses calendar days, month_lag uses prior calendar months (mean for repeated observations), '
                        'trailing_mean uses prior observations, and same_weekday_mean uses '
                        'prior matching weekdays. Use "{}" when empty.'),
    }
    schema["properties"]["objective_spec"] = {
        "type": ["string", "null"],
        "description": ('JSON object string with metric_id and numeric params, or null if already agreed or unused. '
                        'Use metric IDs and parameter names from objective_options.'),
    }
    scalar_types = ["string", "number", "boolean"]
    schema["properties"]["slice_specs"] = {
        "type": ["array", "null"],
        "description": "Registered predictor slices for customer-critical conditions, or null if none can be defined.",
        "items": {"type": "object", "properties": {
            "slice_id": {"type": "string"},
            "column": {"type": "string"},
            "op": {"type": "string", "enum": [*_COMPARISONS, "in", "is_missing"]},
            "value": {"anyOf": [
                {"type": [*scalar_types, "null"]},
                {"type": "array", "items": {"type": scalar_types}},
            ]},
        }},
    }
    schema["$defs"].pop("ObjectiveSpec")

    def close(node):
        if isinstance(node, dict):
            node.pop("default", None)
            if "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for child in node.values():
                close(child)
        elif isinstance(node, list):
            for child in node:
                close(child)

    close(schema)
    return schema


def decode_split_plan(raw: dict) -> dict:
    """Decode only JSON, never Python literals or executable expressions."""
    fields = set(SplitPlanProposal.model_fields)
    if not isinstance(raw, dict) or not fields - {"slice_specs"} <= raw.keys() <= fields:
        raise ValueError("contract_validation_failed")
    document = deepcopy(raw)
    encoded = document["temporal_rule_baselines"]
    if not isinstance(encoded, str):
        raise ValueError("contract_validation_failed")
    document["temporal_rule_baselines"] = _llm_json.loads(encoded)
    encoded_objective = document["objective_spec"]
    if encoded_objective is not None:
        if not isinstance(encoded_objective, str):
            raise ValueError("contract_validation_failed")
        objective = _llm_json.loads(encoded_objective)
        if not isinstance(objective, dict):
            raise ValueError("contract_validation_failed")
        document["objective_spec"] = objective
    # Enforce required nested wire fields even though the host DTO has defaults.
    for name in ("folds", "confirmation_folds"):
        if not isinstance(document[name], list) or any(
            not isinstance(fold, dict) or set(fold) != set(FoldWindowSpec.model_fields)
            for fold in document[name]
        ):
            raise ValueError("contract_validation_failed")
    parse_search_slice_specs(document.get("slice_specs"))
    return SplitPlanProposal.model_validate(document).model_dump(mode="json")


def _project(record, fields):
    return {name: deepcopy(record[name]) for name in fields if name in record}


def _decision_terms(package):
    agreement = package.agreement
    handoff = agreement.get("handoff")
    handoff = handoff if isinstance(handoff, dict) else {}
    terms = agreement.get("decision_terms", handoff.get("decision_terms", agreement))
    return terms if isinstance(terms, dict) else agreement


def _consultation_summary(package, terms):
    agreement = package.agreement
    handoff = agreement.get("handoff")
    handoff = handoff if isinstance(handoff, dict) else {}
    summary = {name: value for name in ("customer_brief", "proposed_direction", "proposed_grain", "adjustment_reason")
               if isinstance(value := agreement.get(name, handoff.get(name)), str)}
    decision = {name: terms[name] for name in (
        "action", "decision_time", "prediction_target", "prediction_horizon", "comparison", "error_importance", "error_asymmetry",
    ) if isinstance(terms.get(name), str)}
    for name in ("capacity", "miss_cost", "false_alarm_cost", "under_cost", "over_cost"):
        if type(terms.get(name)) in (int, float):
            decision[name] = terms[name]
    critical_slices = terms.get("critical_slices")
    if isinstance(critical_slices, list) and all(isinstance(item, str) for item in critical_slices):
        decision["critical_slices"] = list(critical_slices)
    return dict(summary, recommended_track=package.recommended_track, decision_terms=decision,
                accepted_terms=list(package.accepted_terms or ()))


def _split_metadata_from_csv(content: bytes, package, *, origin_col=None, group_col=None):
    """Reuse the CSV parser and keep only structural axes across batches.

    The immutable CSV snapshot still feeds the unchanged contract/fold
    validator. Parser and group-converter behavior are not changed, and
    neither feature nor outcome values contribute to the metadata.
    """
    axes = list(dict.fromkeys(name for name in (origin_col, group_col) if name is not None))
    converters = {group_col: _referee_data._lexical_value} if group_col is not None else None
    parts = []
    total_rows = 0
    with pd.read_csv(BytesIO(content), converters=converters, chunksize=_SPLIT_METADATA_BATCH_ROWS) as batches:
        for batch in batches:
            total_rows += len(batch)
            if axes:
                # A copy cannot keep the underlying full-width chunk alive.
                parts.append(batch.loc[:, [name for name in axes if name in batch.columns]].copy())
    structural = pd.concat(parts, ignore_index=True) if axes else pd.DataFrame(index=pd.RangeIndex(total_rows))
    return build_split_metadata(structural, package, origin_col=origin_col, group_col=group_col)


def build_split_metadata(
    frame: pd.DataFrame, package: ValidatedDesignPackage, *,
    origin_col: str | None = None, group_col: str | None = None,
) -> dict:
    """Aggregate structure only; omit source locators and free-form evidence.

    Ontology prose/evidence can contain raw observations. Only structural graph
    fields are projected, including observation kinds and property references.
    """
    package = ValidatedDesignPackage.model_validate(package.model_dump(mode="json"))
    if {origin_col, group_col} & set(package.outcome_columns):
        raise ValueError("Outcome columns cannot be structural metadata axes.")
    catalog = package.ontology
    entities = []
    for entity in catalog["entities"]:
        summary = _project(entity, ("entity_id", "grain", "key", "status"))
        summary["properties"] = [
            _project(prop, ("name", "data_type", "role", "availability", "derived_from"))
            for prop in entity["properties"]
        ]
        entities.append(summary)
    metadata = {
        "total_rows": len(frame),
        "approved_inputs": list(package.approved_inputs),
        "history_only_inputs": list(package.history_only_inputs),
        "decision_grain": package.decision_grain,
        "decision_time": package.decision_time,
        "ontology": {
            "entities": entities,
            "relationships": [_project(link, ("relationship_id", "from_entity", "to_entity", "keys",
                                               "cardinality", "status")) for link in catalog["relationships"]],
            "gaps": [_project(gap, ("gap_id", "affected_entities", "blocks_tasks", "required_columns",
                                   "required_timestamp_column", "expected_cadence")) for gap in catalog["gaps"]],
            "observations": [_project(item, ("observation_id", "kind", "related_properties"))
                             for item in catalog.get("observations", [])],
        },
    }
    if origin_col is not None:
        origins = _referee_data._timestamp_series(frame[origin_col], nullable=False)
        distinct = origins.dropna().drop_duplicates().sort_values()
        steps = distinct.diff().dropna().dt.total_seconds() / 86400
        metadata.update(
            min_origin=distinct.iloc[0].isoformat() if len(distinct) else None,
            max_origin=distinct.iloc[-1].isoformat() if len(distinct) else None,
            span_days=float((distinct.iloc[-1] - distinct.iloc[0]).total_seconds() / 86400) if len(distinct) else None,
            distinct_origins=len(distinct),
            median_step_days=float(steps.median()) if len(steps) else None,
            counts_by_year=[{"year": int(year), "rows": int(count)}
                            for year, count in origins.dt.year.value_counts().sort_index().items()],
            counts_by_year_month=[{"year_month": month, "rows": int(count)}
                                  for month, count in origins.dt.strftime("%Y-%m").value_counts().sort_index().items()],
            counts_by_month=[{"month": int(month), "rows": int(count)}
                             for month, count in origins.dt.month.value_counts().sort_index().items()],
        )
    if group_col is not None:
        counts = frame.groupby(group_col, observed=True, dropna=False).size()
        metadata.update(n_groups=len(counts), min_group_rows=int(counts.min()) if len(counts) else 0,
                        median_group_rows=float(counts.median()) if len(counts) else 0.0,
                        max_group_rows=int(counts.max()) if len(counts) else 0)
    validate_output(metadata, "")
    return metadata


class _InvalidSplit(ValueError):
    """Report a host-owned code and optional fold size aggregates."""

    def __init__(self, code: str, fold_row_counts: list[dict] | None = None):
        super().__init__(code)
        self.fold_row_counts = fold_row_counts


class UnresolvedEvaluationCriteria(_InvalidSplit):
    """The accepted terms could not be translated into a usable evaluation."""

    def __init__(self, guidance: str, limitation: str):
        super().__init__(guidance)
        self.limitations = (limitation,)


def _check_critical_slices(terms, recipe, folds):
    labels = terms.get("critical_slices") or []
    required = _scope_keys(labels)
    if not required:
        return
    # Use the referee's own visibility mask, and only Search validation rows.
    # Confirmation values must never determine a revised slice definition.
    for spec in recipe.slice_specs:
        key = _scope_keys([spec.slice_id])
        if not required.intersection(key):
            continue
        for fold in folds:
            if fold.fold_id not in recipe.search_fold_ids:
                continue
            visible = _referee_data._view(fold.evaluation, recipe, (spec.column,), include_target=False)
            try:
                if _slice_mask(visible[spec.column], spec).any():
                    required -= key
                    break
            except (TypeError, ValueError):
                break
    if required:
        missing = ", ".join(label for label in labels if _scope_keys([label]) & required)
        raise UnresolvedEvaluationCriteria(
            "Each critical_slices label needs a matching slice_id and a condition with visible Search rows.",
            f"합의한 중요 구간({missing})을 승인된 입력과 개발 검증 표본으로 평가할 수 없습니다.",
        )


def _windows(windows):
    result = []
    for window in windows:
        try:
            start, end, train = (pd.to_datetime(value, utc=True) for value in
                                 (window.validation_start, window.validation_end, window.train_end))
            if not train < start <= end:
                raise ValueError()
            train -= pd.Timedelta(days=window.embargo_days)
            if pd.isna(train):
                raise ValueError()
        except (ValueError, TypeError, OverflowError):
            raise _InvalidSplit("invalid_fold_order") from None
        result.append(dict(fold_id=window.fold_id, train_end=train.isoformat(),
                           validation_start=start.isoformat(), validation_end=end.isoformat()))
    return result


def _resolve_classes(recipe, search):
    try:
        return _referee_data.resolve_classes(recipe, search)
    except ValueError:
        raise _InvalidSplit("insufficient_fold_classes") from None


def validate_split_plan(
    plan: SplitPlanProposal, frame: pd.DataFrame | bytes, package: ValidatedDesignPackage, base_config: dict, *,
    min_train_rows: int = 20, min_val_rows: int = 5, deployment_conditions: list[str] | None = None,
) -> ExecutionContract:
    if type(min_train_rows) is not int or type(min_val_rows) is not int or min(min_train_rows, min_val_rows) < 1:
        raise ValueError("Row minima must be positive integers.")
    if not isinstance(base_config, dict):
        raise ValueError("base_config must be an object.")
    # Revalidate mutable DTOs; never let extra fields sneak into the merge.
    plan = SplitPlanProposal.model_validate(plan.model_dump(mode="json"))
    fixed_mode = base_config.get("split_mode")
    if fixed_mode is not None and plan.split_mode != fixed_mode:
        raise _InvalidSplit("fixed_split_mode_mismatch")
    if plan.split_mode == "group_kfold" and not base_config.get("group_col"):
        raise _InvalidSplit("group_kfold_requires_group_column")
    updates = plan.model_dump(mode="json", exclude={"schema_version", "rationale", "objective_spec"})
    if plan.split_mode == "chronological":
        if not plan.folds or not plan.confirmation_folds or not plan.holdout_start:
            raise _InvalidSplit("invalid_fold_order")
        updates["folds"] = _windows(plan.folds)
        updates["confirmation_folds"] = _windows(plan.confirmation_folds)
        try:
            holdout = pd.to_datetime(plan.holdout_start, utc=True)
            if pd.isna(holdout):
                raise ValueError()
            if base_config.get("holdout_start") is not None:
                fixed_holdout = pd.to_datetime(base_config["holdout_start"], utc=True)
                if holdout != fixed_holdout:
                    raise _InvalidSplit("fixed_holdout_start_mismatch")
        except _InvalidSplit:
            raise
        except (ValueError, TypeError, OverflowError):
            raise _InvalidSplit("invalid_fold_order") from None
        search = [(pd.Timestamp(w["validation_start"]), pd.Timestamp(w["validation_end"])) for w in updates["folds"]]
        confirmation = [(pd.Timestamp(w["validation_start"]), pd.Timestamp(w["validation_end"]))
                        for w in updates["confirmation_folds"]]
        for windows in (search, confirmation):
            if any(left[1] >= right[0] for left, right in zip(windows, windows[1:])):
                raise _InvalidSplit("fold_overlap")
        if any(s_start <= c_end and c_start <= s_end
               for s_start, s_end in search for c_start, c_end in confirmation):
            raise _InvalidSplit("fold_overlap")
        if max(end for _, end in search) >= min(start for start, _ in confirmation):
            raise _InvalidSplit("invalid_fold_order")
        if any(end >= holdout for _, end in confirmation):
            raise _InvalidSplit("invalid_fold_order")
        search_ids = {fold.fold_id for fold in plan.folds}
    else:
        if base_config.get("holdout_start") is not None:
            raise _InvalidSplit("fixed_holdout_start_mismatch")
        if (plan.n_splits is None or plan.n_splits < 2 or plan.confirmation_fraction is None
                or not .1 <= plan.confirmation_fraction <= .4):
            raise _InvalidSplit("contract_validation_failed")
        if plan.folds or plan.confirmation_folds or plan.holdout_start is not None:
            raise _InvalidSplit("contract_validation_failed")
        updates.pop("folds")
        search_ids = {f"fold-{i}" for i in range(1, plan.n_splits + 1)}
    if (not plan.screen_fold_ids or len(set(plan.screen_fold_ids)) != len(plan.screen_fold_ids)
            or not set(plan.screen_fold_ids) <= search_ids):
        raise _InvalidSplit("invalid_screen_fold_ids")
    terms = _decision_terms(package)
    merged = deepcopy(base_config)
    if (merged.get("primary_slice_id") is not None or terms.get("primary_slice_id") is not None) and not (
        merged.get("slice_specs") or terms.get("slice_specs")
    ):
        raise UnresolvedEvaluationCriteria(
            "primary_slice_id requires a slice defined before split design.",
            "주 평가 구간의 조건을 분할 설계 전에 지정해야 합니다.",
        )
    # A diagnostic requested in the interview is not the scoring population.
    # Never weaken a registered slice, a primary metric, or a locked gate.
    diagnostics = (deployment_conditions is not None and "slice_specs" not in merged
                   and terms.get("slice_specs") is None and not merged.get("primary_slice_id")
                   and not terms.get("primary_slice_id"))
    if plan.slice_specs is None or "slice_specs" in merged or terms.get("slice_specs") is not None:
        updates.pop("slice_specs")
    elif diagnostics:
        labels = _scope_keys(terms.get("critical_slices") or [])
        visible = set(merged.get("feature_cols") or package.approved_inputs)
        updates["slice_specs"] = [spec for spec in plan.slice_specs
                                  if spec["column"] in visible or not _scope_keys([spec["slice_id"]]) & labels]
    for name in _BASELINE_FIELDS:
        if name in merged:
            updates.pop(name)
        if name in terms:
            if name in merged and merged[name] != terms[name]:
                raise _InvalidSplit("contract_validation_failed")
            updates[name] = deepcopy(terms[name])
    merged.update(updates)
    if merged.get("objective_spec") in (None, {}):
        merged.pop("objective_spec", None)
        if terms.get("objective_spec") in (None, {}) and plan.objective_spec is not None:
            merged["objective_spec"] = plan.objective_spec.model_dump(mode="json")
    try:
        contract = build_execution_contract(package, merged)
        # Old receipts may carry explicit ratios in prose only. Flag unhandled
        # ratios without inferring which direction costs more from word order.
        if (contract.task == "regression" and contract.prediction_spec.primary_metric != "asymmetric_cost"
                and terms.get("under_cost") is None and terms.get("over_cost") is None
                and re.search(r"\d\s*(?:배|times\b|(?:[:：]|대|vs\.?|versus)\s*\d)",
                              terms.get("error_asymmetry") or "", re.IGNORECASE)):
            raise RegressionCostConflict()
        recipe_document = execution_contract_to_referee_recipe(contract)
    except RegressionCostConflict:
        raise UnresolvedEvaluationCriteria(
            "Use asymmetric_cost with the agreed under_cost and over_cost, or null for locked numeric costs.",
            "합의한 과소·과대 예측 비용을 반영한 평가 기준을 확정하지 못했습니다.",
        ) from None
    except (ValueError, TypeError, KeyError) as exc:
        raise _InvalidSplit(_contract_error_reason(
            exc, ExecutionContract, fallback="build_execution_contract_failed",
        )) from None
    try:
        recipe = referee.parse_recipe(recipe_document)
    except (ValueError, TypeError, KeyError) as exc:
        raise _InvalidSplit(_contract_error_reason(exc, fallback="parse_recipe_failed")) from None
    forbidden_slice_columns = recipe.internal_times | {recipe.target_col, recipe.row_id_col}
    if any(spec.column in forbidden_slice_columns for spec in recipe.slice_specs):
        raise _InvalidSplit("invalid_slice_specs")
    try:
        development = frame if isinstance(frame, pd.DataFrame) else _referee_data._read_frame(frame, recipe)
        if recipe.chronological:
            cohorts = _referee_data._timestamp_series(development[recipe.cohort_column], nullable=False)
            development = development.loc[cohorts < recipe.holdout_start]
        prepared = _referee_data.prepare_frame(development, recipe)
    except (ValueError, TypeError, KeyError) as exc:
        raise _InvalidSplit(_contract_error_reason(exc, fallback="prepare_frame_failed")) from None
    try:
        search = referee._search_development(prepared, recipe)
    except ValueError:
        raise _InvalidSplit("insufficient_fold_rows") from None
    if recipe.chronological:
        folds = _referee_data._make_time_folds(search, recipe, recipe.folds, allow_empty=True)
        folds += _referee_data._make_time_folds(prepared, recipe, recipe.confirmation_folds, allow_empty=True)
    else:
        recipe = _resolve_classes(recipe, search)
        try:
            folds = _referee_data.make_folds(search, recipe) + _referee_data.make_confirmation_folds(prepared, recipe)
        except ValueError:
            raise _InvalidSplit("insufficient_fold_rows") from None
    insufficient = [
        dict(fold_id=fold.fold_id, train_rows=len(fold.train), val_rows=len(fold.evaluation),
             min_train_rows=min_train_rows, min_val_rows=min_val_rows)
        for fold in folds if len(fold.train) < min_train_rows or len(fold.evaluation) < min_val_rows
    ]
    if insufficient:
        raise _InvalidSplit("insufficient_fold_rows", insufficient)
    try:
        _check_critical_slices(terms, recipe, folds)
    except UnresolvedEvaluationCriteria as error:
        if not diagnostics or recipe.primary_slice_id is not None:
            raise
        deployment_conditions.extend(error.limitations)
    if recipe.primary_slice_id is not None:
        # Never use Confirmation composition to adapt the chosen population or splits.
        try:
            for fold in folds:
                if fold.fold_id in recipe.search_fold_ids:
                    rows, _ = scoring_population(recipe, fold.evaluation)
                    if len(rows) < min_val_rows or (
                        referee._primary_metric(recipe) == "roc_auc" and rows[recipe.target_col].nunique() < 2
                    ):
                        raise ValueError()
        except (ValueError, TypeError, KeyError):
            raise UnresolvedEvaluationCriteria(
                "The primary slice needs enough visible rows in every Search fold and both classes for ROC AUC.",
                "주 평가 구간의 개발 검증 폴드별 표본 수를 확인하세요. ROC AUC는 두 클래스가 모두 필요합니다.",
            ) from None
    if recipe.task in {"binary", "multiclass"}:
        if recipe.chronological:
            recipe = _resolve_classes(recipe, search)
        classes = set(recipe.classes)
        if any(set(part[recipe.target_col]) != classes for fold in folds for part in (fold.train, fold.evaluation)):
            raise _InvalidSplit("insufficient_fold_classes")
    if any(getattr(recipe, name) for name in _BASELINE_FIELDS):
        try:
            # Let the referee select Search before inferring CSV column types.
            referee.evaluate_search_rules(recipe_document, frame, allow_chronological_holdout_rows=recipe.chronological)
        except ValueError:
            guidance = "invalid_rule_baselines: Configured rules could not be scored on Search. "
            if recipe.rule_baselines:
                scale = "probability scores in [0, 1]" if recipe.task == "binary" else f"valid {recipe.task} predictions"
                guidance += (
                    f"The raw values of rule_baselines {list(recipe.rule_baselines)!r} must be {scale}. "
                    "Use categorical_rule_baselines for approved category columns or set rule_baselines: []. "
                )
            if recipe.categorical_rule_baselines or recipe.temporal_rule_baselines:
                guidance += "Check or clear the configured categorical_rule_baselines or temporal_rule_baselines."
            raise _InvalidSplit(guidance.rstrip()) from None
    return contract


def _outcome_components(search, recipe, *, min_rows):
    """Detect exact same-row copies and two-part totals on eligible Search rows only."""
    import numpy as np

    target = search[recipe.target_col].to_numpy(dtype=float)
    if len(target) < min_rows or not np.isfinite(target).all() or np.unique(target).size < 3:
        return []
    # Index short vectors first so a wide table does not require checking
    # every pair over every row. Always verify the complete series.
    rows = np.linspace(0, len(target) - 1, num=min(8, len(target)), dtype=int)
    seen, found = {}, set()
    for name in recipe.feature_cols:
        if name in recipe.feature_available_on or name in (recipe.history_feature_cols or ()):
            continue
        series = search[name]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        values = series.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all() or values.min() == values.max():
            continue
        if np.array_equal(target, values):
            found.add(name)
        for other in seen.get(tuple(target[rows] - values[rows]), ()):
            if np.array_equal(target, values + search[other].to_numpy(dtype=float)):
                found.update((name, other))
        seen.setdefault(tuple(values[rows]), []).append(name)
    return sorted(found)


def design_splits_with_llm(
    transport: APITransport, *, package: ValidatedDesignPackage, data_path: Path, base_config: dict,
    prompts_dir: Path, max_attempts: int = 3, min_train_rows: int = 20, min_val_rows: int = 5,
    registered_plan: dict | None = None, allow_diagnostic_gaps: bool = False,
) -> dict:
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer.")
    if not isinstance(base_config, dict):
        raise ValueError("base_config must be an object.")
    content = data_path.read_bytes()
    if sha256(content).hexdigest() in (base_config.get("holdout_sha256"), base_config.get("holdout_identity_sha256")):
        raise ValueError("Split design input matches the sealed holdout SHA-256.")
    group_col = base_config.get("group_col")
    split_clock = base_config.get("cohort_on_col") or base_config.get("origin_col")
    metadata = _split_metadata_from_csv(content, package, origin_col=split_clock, group_col=group_col)
    # Project approved decisions and metadata without source paths, holdout hashes or samples.
    terms = _decision_terms(package)
    summary = _project(base_config, (
        "task", "target_col", "feature_cols", "history_policy", "history_feature_cols", "history_max_origins", "feature_available_on",
        "origin_col", "target_on_col", "target_maturity_days", "available_on_col", "cohort_on_col",
        "cohort_max_lead_days", "group_col", "row_id_col",
        "split_mode", "holdout_start", "gate", "secondary_gates", "seed", "final_fit_scope",
        "gate_metric", "capacity", "miss_cost", "false_alarm_cost", "slice_specs", "primary_slice_id", *_BASELINE_FIELDS,
    ))
    summary.update({name: value for name, value in _project(
        terms, ("gate_metric", "capacity", "miss_cost", "false_alarm_cost", "slice_specs", "primary_slice_id",
                *_BASELINE_FIELDS),
    ).items() if value is not None})
    task = base_config.get("task")
    if terms.get("preserve_class_ratio"):
        if (task not in {"binary", "multiclass"}
                or base_config.get("split_mode") not in (None, "stratified_kfold")):
            raise UnresolvedEvaluationCriteria(
                "The agreed stratification conflicts with the registered split.",
                "합의한 종류별 비율 유지와 기존 검증 자료 분할 조건을 동시에 지킬 수 없습니다.",
            )
        base_config = dict(base_config, split_mode="stratified_kfold")
        summary["split_mode"] = base_config["split_mode"]
    # A split proposal cannot resolve a conflict between two immutable settings.
    try:
        cost_objective = regression_cost_objective(terms, base_config)
    except RegressionCostConflict:
        raise UnresolvedEvaluationCriteria(
            "The configured objective conflicts with the agreed under_cost and over_cost.",
            "실행 설정의 평가 지표와 합의한 과소·과대 예측 비용이 일치하지 않습니다.",
        ) from None
    agreed_objective = cost_objective or terms.get("objective_spec") or base_config.get("objective_spec")
    if agreed_objective not in (None, {}):
        try:
            requested = validate_objective(task, agreed_objective)
            fixed = base_config.get("objective_spec")
            if fixed and not cost_objective and validate_objective(task, fixed) != requested:
                raise ValueError("Incompatible objectives.")
        except ValueError:
            raise UnresolvedEvaluationCriteria(
                "The agreed metric conflicts with the configured task or objective.",
                "고객이 선택한 주 평가 기준과 설정된 예측 방식 또는 평가 기준이 일치하지 않습니다.",
            ) from None
        summary["objective_spec"] = requested.model_dump(mode="json")
    human = package.agreement.get("consultation_receipt", {}).get("customer_source") == "human"

    def compile_plan(plan, attempt):
        conditions = []
        contract = validate_split_plan(plan, content, package, base_config,
                                       min_train_rows=min_train_rows, min_val_rows=min_val_rows,
                                       deployment_conditions=conditions if human or (
                                           allow_diagnostic_gaps and attempt == max_attempts
                                       ) else None)
        # An availability judgement can be wrong even when the column name
        # looks harmless. Keep the signed scope, split and baseline untouched.
        if human and contract.task == "regression" and contract.split_mode == "chronological":
            recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
            search = _referee_data.prepare_frame(content, recipe, search_only=True)
            excluded = _outcome_components(search, recipe, min_rows=min_train_rows)
            if excluded:
                kept = [c for c in contract.feature_cols if c not in excluded]
                protected = {*contract.rule_baselines, *contract.categorical_rule_baselines,
                             *(spec["column"] for spec in contract.slice_specs or ())}
                if not kept or protected.intersection(excluded):
                    raise UnresolvedEvaluationCriteria(
                        "Search inputs reconstruct the outcome. Preserve the agreed baseline and scope.",
                        "일부 입력으로 같은 시점의 결과가 그대로 계산됩니다. 예측 전에 알 수 있는 입력과 비교 기준을 확인하세요.",
                    )
                contract = validate_split_plan(
                    plan, content, package, dict(base_config, feature_cols=kept),
                    min_train_rows=min_train_rows, min_val_rows=min_val_rows, deployment_conditions=conditions,
                )
                metadata["outcome_component_exclusions"] = excluded
        locked_fields = (*_BASELINE_FIELDS, "slice_specs", "objective_spec")
        plan = plan.model_copy(update={name: getattr(contract, name) for name in locked_fields})
        if conditions:
            metadata["deployment_conditions"] = conditions
        return {"plan": plan.model_dump(mode="json"), "contract": contract,
                "recipe": execution_contract_to_referee_recipe(contract),
                "metadata": metadata, "attempts": attempt}

    if registered_plan is not None:
        # Saved plans contain decoded JSON, not the provider's string fields.
        # Fail closed on any drift; never ask the model to replace a registration.
        validate_output(registered_plan, "")
        plan = SplitPlanProposal.model_validate(registered_plan)
        parse_search_slice_specs(plan.slice_specs)
        result = compile_plan(plan, 0)
        if canonical_json(result["plan"]) != canonical_json(registered_plan):
            raise ValueError("Registered split plan differs from the validated plan.")
        return result

    payload = {
        "metadata": metadata, "base_config": summary, "consultation": _consultation_summary(package, terms),
        "objective_options": {metric_id: {"params": list(metric.params), "lower_is_better": metric.lower_is_better}
                              for metric_id, metric in METRIC_REGISTRY.items() if task in metric.tasks
                              and (not agreed_objective or metric_id == summary["objective_spec"]["metric_id"])},
        "min_train_rows": min_train_rows, "min_val_rows": min_val_rows,
    }
    validate_output(payload, "")
    instruction = split_design_instruction(prompts_dir)
    if (human or allow_diagnostic_gaps) and terms.get("critical_slices"):
        instruction += ("\n전체 표본이 주 평가 대상이면 승인된 입력으로 측정 가능한 추가 구간을 모두 등록한다. "
                        "확인할 수 없는 추가 구간은 추측하거나 대체 열을 쓰지 않고 rationale에 남긴다. "
                        "해당 구간의 검증이 남으면 연구 결과의 업무 적용은 보류된다.")
    schema = canonical_json(split_plan_wire_schema(base_config.get("split_mode")))
    reason = _CONTRACT_FAILURE
    transport_failures = 0
    for attempt in range(1, max_attempts + 1):
        guidance = instruction
        if reason == "insufficient_fold_rows":
            guidance += (
                "\n직전 분할로는 학습 또는 검증에 쓸 행이 부족했다. fold_row_counts와 실제 관측 범위를 확인한다. "
                "결과 확정 지연과 입력 이력 기간을 뺀 뒤에도 필요한 행이 남도록 경계를 다시 잡는다. "
                "검증 구간이 너무 많으면 합의한 비교를 유지하는 범위에서 줄인다. 평가 기준이나 최소 행 수는 낮추지 않는다."
            )
        context = RoleContext((("system", guidance), ("user", canonical_json(payload))),
                              "split_designer", "SplitPlanProposal", schema, is_recovery=attempt > 1)
        result = send_attempt(transport, context)
        if result.status != "completed":
            transport_failures += 1
            _LOG.warning("Split design transport failed (%s).", result.status)
            delay = transport_retry_delay(result.status, transport_failures)
            if delay is None or attempt == max_attempts:
                raise TransportFailure("Split design", result.status)
            payload["transport_status"] = result.status
            validate_output({"transport_status": result.status}, instruction)
            if delay:
                getattr(transport, "wait_before_retry", sleep)(delay)
            continue
        transport_failures = 0
        payload.pop("transport_status", None)
        payload.pop("fold_row_counts", None)
        try:
            try:
                raw = _llm_json.loads(result.output)
                decoded = decode_split_plan(raw)
            except _llm_json.InvalidResponseJSON:
                raise _InvalidSplit("invalid_json_encoding") from None
            validate_output(decoded, "")
            plan = SplitPlanProposal.model_validate(decoded)
            return compile_plan(plan, attempt)
        except _InvalidSplit as exc:
            if isinstance(exc, UnresolvedEvaluationCriteria) and attempt == max_attempts:
                raise
            reason = str(exc)
            if exc.fold_row_counts is not None:
                payload["fold_row_counts"] = exc.fold_row_counts
        except (ValueError, TypeError, KeyError) as exc:
            reason = _contract_error_reason(exc, SplitPlanProposal)
        payload["validation_error"] = reason
        try:
            validate_output(payload, "")
        except InjectionBlocked:
            reason = payload["validation_error"] = _CONTRACT_FAILURE
            payload.pop("fold_row_counts", None)
            validate_output(payload, "")
    if reason == "insufficient_fold_rows":
        # A rejected window is evidence about this plan, not proof that the
        # dataset itself is unusable. Only disclose host-computed row counts.
        counts = payload.get("fold_row_counts")
        observed = ""
        if counts:
            row = counts[0]
            observed = f" 부족한 구간의 학습 자료는 {row['train_rows']:,}건, 검증 자료는 {row['val_rows']:,}건입니다."
        raise UnresolvedEvaluationCriteria(
            reason,
            f"분할을 {max_attempts}회 시도했지만 마지막 계획에서 구간별 최소 학습 {min_train_rows:,}건과 "
            f"검증 {min_val_rows:,}건을 확보하지 못했습니다.{observed} "
            "결과가 확인된 기록을 더 확보하거나 검증 구간을 조정한 뒤 다시 평가하세요.",
        )
    raise ValueError(f"Split design failed after {max_attempts} attempts: {reason}")
