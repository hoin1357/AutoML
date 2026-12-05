"""Independent, outcome-blind split proposals; host-owned contract compilation."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import Field

from harness.broker.context import RoleContext
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json, split_design_instruction
from harness.broker.transport import APITransport
from harness.contracts.common import Contract, Text

from . import referee
from . import _referee_data
from .design_package import (
    ExecutionContract, ValidatedDesignPackage, build_execution_contract,
    execution_contract_to_referee_recipe,
)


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
    rationale: Text


def split_plan_wire_schema() -> dict:
    schema = SplitPlanProposal.model_json_schema()
    schema["properties"]["temporal_rule_baselines"] = {"type": "string"}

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
    if not isinstance(raw, dict) or set(raw) != set(SplitPlanProposal.model_fields):
        raise ValueError("contract_validation_failed")
    document = deepcopy(raw)
    encoded = document["temporal_rule_baselines"]
    if not isinstance(encoded, str):
        raise ValueError("contract_validation_failed")
    document["temporal_rule_baselines"] = json.loads(encoded)
    # Enforce required nested wire fields even though the host DTO has defaults.
    for name in ("folds", "confirmation_folds"):
        if not isinstance(document[name], list) or any(
            not isinstance(fold, dict) or set(fold) != set(FoldWindowSpec.model_fields)
            for fold in document[name]
        ):
            raise ValueError("contract_validation_failed")
    return SplitPlanProposal.model_validate(document).model_dump(mode="json")


def _project(record, fields):
    return {name: deepcopy(record[name]) for name in fields if name in record}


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
        origins = pd.to_datetime(frame[origin_col], utc=True, errors="raise")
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
    """Only these host-owned codes may be fed back to the LLM."""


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


def validate_split_plan(
    plan: SplitPlanProposal, frame: pd.DataFrame, package: ValidatedDesignPackage, base_config: dict, *,
    min_train_rows: int = 20, min_val_rows: int = 5,
) -> ExecutionContract:
    if type(min_train_rows) is not int or type(min_val_rows) is not int or min(min_train_rows, min_val_rows) < 1:
        raise ValueError("Row minima must be positive integers.")
    # Revalidate mutable DTOs; never let extra fields sneak into the merge.
    plan = SplitPlanProposal.model_validate(plan.model_dump(mode="json"))
    updates = plan.model_dump(mode="json", exclude={"schema_version", "rationale"})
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
        if (plan.n_splits is None or plan.n_splits < 2 or plan.confirmation_fraction is None
                or not .1 <= plan.confirmation_fraction <= .4):
            raise _InvalidSplit("contract_validation_failed")
        if plan.folds or plan.confirmation_folds or plan.holdout_start is not None:
            raise _InvalidSplit("contract_validation_failed")
        search_ids = {f"fold-{i}" for i in range(1, plan.n_splits + 1)}
    if (not plan.screen_fold_ids or len(set(plan.screen_fold_ids)) != len(plan.screen_fold_ids)
            or not set(plan.screen_fold_ids) <= search_ids):
        raise _InvalidSplit("invalid_screen_fold_ids")
    merged = deepcopy(base_config)
    if base_config.get("temporal_rule_baselines") and not updates.get("temporal_rule_baselines"):
        updates.pop("temporal_rule_baselines", None)
    merged.update(updates)
    try:
        contract = build_execution_contract(package, merged)
        recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    except (ValueError, TypeError, KeyError):
        raise _InvalidSplit("contract_validation_failed") from None
    if recipe.chronological:
        try:
            origins = pd.to_datetime(frame[recipe.origin_col], utc=True, errors="raise")
            development = frame.loc[origins < recipe.holdout_start].copy()
            prepared = _referee_data.prepare_frame(development, recipe)
        except (ValueError, TypeError, KeyError):
            raise _InvalidSplit("contract_validation_failed") from None
        try:
            folds = _referee_data.make_folds(prepared, recipe) + _referee_data.make_confirmation_folds(prepared, recipe)
            if any(len(fold.train) < min_train_rows or len(fold.evaluation) < min_val_rows for fold in folds):
                raise ValueError()
        except ValueError:
            raise _InvalidSplit("insufficient_fold_rows") from None
    return contract


def design_splits_with_llm(
    transport: APITransport, *, package: ValidatedDesignPackage, data_path: Path, base_config: dict,
    prompts_dir: Path, max_attempts: int = 3, min_train_rows: int = 20, min_val_rows: int = 5,
) -> dict:
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer.")
    frame = pd.read_csv(data_path)
    metadata = build_split_metadata(frame, package, origin_col=base_config.get("origin_col"),
                                    group_col=base_config.get("group_col"))
    # Allowlist only agreed metadata; never forward source paths, holdout hashes,
    # arbitrary caller fields, target samples, or the complete agreement.
    summary = _project(base_config, (
        "task", "target_col", "feature_cols", "history_feature_cols", "feature_available_on",
        "origin_col", "target_on_col", "available_on_col", "group_col", "row_id_col",
        "holdout_start", "temporal_rule_baselines",
        "gate", "secondary_gates", "seed", "final_fit_scope",
    ))
    payload = {"metadata": metadata, "base_config": summary,
               "min_train_rows": min_train_rows, "min_val_rows": min_val_rows}
    validate_output(payload, "")
    instruction = split_design_instruction(prompts_dir)
    schema = canonical_json(split_plan_wire_schema())
    reason = "contract_validation_failed"
    for attempt in range(1, max_attempts + 1):
        context = RoleContext((("system", instruction), ("user", canonical_json(payload))),
                              "split_designer", "SplitPlanProposal", schema)
        result = transport.send(context)
        if result.status != "completed" or not result.output:
            raise ValueError("Split design transport did not complete.")
        try:
            decoded = decode_split_plan(json.loads(result.output))
            validate_output(decoded, "")
            plan = SplitPlanProposal.model_validate(decoded)
            contract = validate_split_plan(plan, frame, package, base_config,
                                           min_train_rows=min_train_rows, min_val_rows=min_val_rows)
        except _InvalidSplit as exc:
            reason = str(exc)
        except (ValueError, TypeError, KeyError):
            reason = "contract_validation_failed"
        else:
            return {"plan": plan.model_dump(mode="json"), "contract": contract,
                    "recipe": execution_contract_to_referee_recipe(contract),
                    "metadata": metadata, "attempts": attempt}
        payload["validation_error"] = reason
    raise ValueError(f"Split design failed after {max_attempts} attempts: {reason}")
