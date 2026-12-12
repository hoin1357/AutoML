"""Validate task, time-split, ontology, and table contracts before model search."""

from collections.abc import Iterable
import re
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_serializer, model_validator

from harness.contracts.common import Contract, ISODate
from harness.contracts.modeling import TaskType
from harness.service_ontology.catalog import PropertyRef, ServiceOntology, SourceTable, require_model_catalog

from . import rows


Task = TaskType
Family = Literal["ridge", "logistic", "random_forest", "lightgbm", "lightgbm_ranker", "median_residual"]
FAMILIES = {
    "regression": ("ridge", "random_forest", "lightgbm", "median_residual"),
    "binary": ("logistic", "random_forest", "lightgbm"),
    "multiclass": ("logistic", "random_forest", "lightgbm"),
    "ranking": ("lightgbm_ranker", "lightgbm", "random_forest", "ridge"),
}
MODEL_TIME_AVAILABILITY = ("static", "known_in_advance", "after_close")
_SERVICE_ID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,20}$")]
_TASK_ID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")]
_COLUMN = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
_NONNEGATIVE = Annotated[float, Field(ge=0, le=rows.NUMERIC_BOUND)]
_RATE = Annotated[float, Field(ge=0, le=1)]
_NUMERIC_TYPES = {
    "integer", "int", "int32", "int64", "float", "float32", "float64", "double", "decimal",
    "number", "numeric", "ratio", "count", "bool", "boolean",
}
_LEXICAL_TYPES = {"string", "categorical", "category", "code", "enum", "text", "identifier"}


class FeatureRef(PropertyRef):
    column: _COLUMN


class LabFold(Contract):
    fold_id: _TASK_ID
    train_end: ISODate
    validation_start: ISODate
    validation_end: ISODate


class LabGate(Contract):
    mean: _NONNEGATIVE
    worst: _NONNEGATIVE
    min_gain: _NONNEGATIVE
    unit_capture: _RATE | None = None
    worst_unit_capture: _RATE | None = None
    worst_scope: Literal["fold"] | None = None

    @model_serializer(mode="wrap")
    def serialize_gate(self, handler):
        value = handler(self)
        if self.worst_scope is None:
            value.pop("worst_scope", None)
        return value


class DecisionPolicy(Contract):
    threshold: _RATE | None = None
    miss_cost: _NONNEGATIVE
    false_alarm_cost: _NONNEGATIVE

    @model_validator(mode="after")
    def nonzero_cost(self) -> Self:
        if self.miss_cost + self.false_alarm_cost == 0:
            raise ValueError("At least one decision error must have a positive cost.")
        return self


FeatureGroups = Annotated[dict[_COLUMN, list[_COLUMN]], Field(min_length=1, max_length=8)]


def check_feature_groups(groups, columns):
    for name, group in (groups or {}).items():
        if (name == "all_features" or not group or len(set(group)) != len(group)
                or not set(group) <= set(columns)):
            raise ValueError("Feature groups need distinct approved columns and a non-reserved name.")


class LabSpec(Contract):
    service_id: _SERVICE_ID
    task_id: _TASK_ID
    task: Task
    target: PropertyRef
    features: list[FeatureRef] = Field(min_length=1, max_length=rows.MAX_FEATURES)
    folds: list[LabFold] = Field(min_length=2, max_length=8)
    holdout_start: ISODate
    holdout_boundary: Literal["target_on"] | None = None
    capacity: Annotated[int, Field(ge=1, le=100)] = 20
    baseline_feature: _COLUMN | None = None
    gate: LabGate
    families: list[Family] = Field(min_length=2, max_length=5)
    trials: Annotated[int, Field(ge=2, le=32)] = 12
    feature_groups: FeatureGroups | None = None
    decision_policy: DecisionPolicy | None = None
    rule_baselines: list[_COLUMN] | None = Field(default=None, min_length=1, max_length=16)
    column_types: dict[_COLUMN, rows.ColumnType] | None = None

    @model_serializer(mode="wrap")
    def serialize_plan(self, handler):
        plan = handler(self)
        for name in ("feature_groups", "decision_policy", "rule_baselines", "holdout_boundary", "column_types"):
            if plan.get(name) is None:
                plan.pop(name, None)
        return plan

    @model_validator(mode="after")
    def check_experiment(self) -> Self:
        rows.columns_for(self.model_dump(mode="json"), "development")
        references = {(item.entity_id, item.property) for item in self.features}
        columns = {item.column for item in self.features}
        check_feature_groups(self.feature_groups, columns)
        types = self.column_types or {}
        if not types.keys() <= columns | {rows.LABEL}:
            raise ValueError("Column types must describe registered inputs or the target.")
        if self.task in {"regression", "ranking"} and types.get(rows.LABEL, "numeric") != "numeric":
            raise ValueError("Regression and ranking targets must be numeric.")
        rules = self.rule_baselines or []
        if len(set(rules)) != len(rules) or not set(rules) <= columns:
            raise ValueError("Rule baselines must be distinct approved feature columns.")
        if self.decision_policy and self.task != "binary":
            raise ValueError("A probability threshold and decision costs require a binary task.")
        if len(references) != len(self.features) or (self.target.entity_id, self.target.property) in references:
            raise ValueError("Features must have distinct ontology properties separate from the target.")
        if self.baseline_feature is not None and self.baseline_feature not in {item.column for item in self.features}:
            raise ValueError("A baseline feature must be an approved model input.")
        if (
            len(set(self.families)) != len(self.families)
            or not set(self.families) <= set(FAMILIES[self.task])
            or self.trials < len(self.families)
        ):
            raise ValueError("Candidate families must be distinct, supported for the task and funded by the budget.")
        if len({fold.fold_id for fold in self.folds}) != len(self.folds):
            raise ValueError("Model-lab fold identifiers must be distinct.")
        previous_end = None
        for fold in self.folds:
            if (
                not fold.train_end < fold.validation_start <= fold.validation_end < self.holdout_start
                or (previous_end is not None and fold.validation_start <= previous_end)
            ):
                raise ValueError("Validation periods must follow training in chronological order and precede final evaluation.")
            previous_end = fold.validation_end
        self._check_gate()
        return self

    def _check_gate(self):
        gate = self.gate
        if gate.worst_scope and self.task != "regression":
            raise ValueError("Fold-level worst error is available for regression only.")
        if self.task == "ranking":
            if self.baseline_feature is None or (self.column_types or {}).get(self.baseline_feature, "numeric") != "numeric":
                raise ValueError("Ranking requires an approved model-time numeric baseline feature.")
            if (
                gate.unit_capture is None or gate.worst_unit_capture is None
                or max(gate.mean, gate.worst, gate.min_gain) > 1
            ):
                raise ValueError("Ranking requires average and worst-week score and capture thresholds within [0,1].")
        elif (
            gate.unit_capture is not None or gate.worst_unit_capture is not None
            or (self.task == "binary" and max(gate.mean, gate.worst, gate.min_gain) > 1)
        ):
            raise ValueError("Capture thresholds are ranking-only, and binary loss thresholds must be in [0,1].")


def _reference(item):
    return item.entity_id, item.property


def _is_numeric(data_type):
    tokens = set(re.findall(r"[a-z0-9]+", data_type.casefold()))
    return bool(tokens & _NUMERIC_TYPES) and not tokens & (_LEXICAL_TYPES | {"timestamp", "date"})


def _is_lexical(data_type):
    return bool(set(re.findall(r"[a-z0-9]+", data_type.casefold())) & _LEXICAL_TYPES)


def _properties(catalog):
    return {(entity.entity_id, prop.name): (entity.status, prop) for entity in catalog.entities for prop in entity.properties}


def _profiled_tables(catalog):
    joined = {item.reference_id for item in catalog.external_references if item.status == "joined"}
    return {
        item.table_id for item in catalog.inventory
        if item.kind == "table" and item.status == "profiled"
        and (item.external_reference_id is None or item.external_reference_id in joined)
    }


def _ancestors(properties, key):
    result = set()
    pending = [key]
    while pending:
        item = pending.pop()
        if item not in result:
            result.add(item)
            pending.extend(map(_reference, properties[item][1].derived_from))
    return result


def _validate_outcome(properties, approved_tables, key, task=None):
    if key not in properties:
        raise ValueError("Model-lab target is absent from the ontology.")
    status, outcome = properties[key]
    supported = _is_numeric(outcome.data_type) or (
        task in {None, "binary", "multiclass"} and _is_lexical(outcome.data_type)
    )
    if status == "unavailable" or outcome.availability != "after_outcome" or not supported:
        raise ValueError("A model-lab target needs an outcome property compatible with its task.")
    lineage = _ancestors(properties, key)
    sources = {ref.table_id for item in lineage for ref in properties[item][1].sources}
    if (
        not sources or not sources <= approved_tables
        or any(properties[item][0] != "materialized" for item in lineage - {key})
    ):
        raise ValueError("Model-lab target requires verified observed source lineage.")


def verified_outcome_refs(catalog: ServiceOntology, task=None) -> list[PropertyRef]:
    """Return candidate outcomes whose source and type checks can be verified."""
    properties = _properties(catalog)
    approved_tables = _profiled_tables(catalog)
    outcomes = []
    for key, (_, prop) in properties.items():
        if prop.availability == "after_outcome":
            try:
                _validate_outcome(properties, approved_tables, key, task)
            except ValueError:
                continue
            outcomes.append(PropertyRef(entity_id=key[0], property=key[1]))
    return outcomes


def validate_ontology(
    spec: LabSpec | dict, ontology: ServiceOntology | dict, observed_inventory: Iterable[SourceTable | dict] | None = None,
) -> str:
    """Link the prepared inputs and outcome to a checked service ontology."""
    spec = LabSpec.model_validate(spec.model_dump(mode="json") if isinstance(spec, LabSpec) else spec)
    catalog = ServiceOntology.model_validate(ontology.model_dump(mode="json") if isinstance(ontology, ServiceOntology) else ontology)
    if catalog.service_id != spec.service_id:
        raise ValueError("Model-lab specification must reference the same service as the ontology.")
    physical = catalog.inventory if observed_inventory is None else [
        item if isinstance(item, SourceTable) else SourceTable.model_validate(item) for item in observed_inventory
    ]
    catalog_digest = require_model_catalog(
        catalog, physical, task_id=spec.task_id, features=spec.features, available=MODEL_TIME_AVAILABILITY,
    )
    properties = _properties(catalog)
    target = _reference(spec.target)
    _validate_outcome(properties, _profiled_tables(catalog), target, spec.task)
    for feature in spec.features:
        key = _reference(feature)
        _, prop = properties[key]
        lineage = _ancestors(properties, key)
        if target in lineage or any(properties[item][1].availability == "after_outcome" for item in lineage):
            raise ValueError(f"Future target lineage in feature {feature.column}.")
        if any(properties[item][1].availability == "unknown" for item in lineage):
            raise ValueError(f"Unknown availability in upstream lineage for feature {feature.column}.")
        column_type = (spec.column_types or {}).get(feature.column, "numeric")
        compatible = _is_numeric if column_type == "numeric" else _is_lexical
        if not compatible(prop.data_type):
            raise ValueError(f"Feature {feature.column} must map to an ontology property with a compatible type.")
        if prop.availability == "after_close" and not prop.availability_basis:
            raise ValueError(f"Closed-history feature {feature.column} needs documented availability.")
    return catalog_digest


def read_rows(data: bytes, spec: LabSpec | dict, *, scope="development") -> list[dict]:
    """Apply the portable checks and validate the received table with Pandera."""
    try:
        import pandas as pd
        import pandera.pandas as pa
    except ImportError as exc:
        raise ValueError("Install the harness model-lab dependencies to validate input CSVs.") from exc
    checked = spec if isinstance(spec, LabSpec) else LabSpec.model_validate(spec)
    plan = checked.model_dump(mode="json")
    parsed = rows.read_rows(data, plan, scope=scope)
    header = rows.columns_for(plan, scope)
    columns = {name: pa.Column(object) for name in rows.METADATA}
    for name in header[len(rows.METADATA):]:
        if (checked.column_types or {}).get(name, "numeric") != "numeric":
            columns[name] = pa.Column(str)
            continue
        checks = [pa.Check.in_range(-rows.NUMERIC_BOUND, rows.NUMERIC_BOUND)]
        if name == rows.LABEL and checked.task == "binary":
            checks.append(pa.Check.isin([0.0, 1.0]))
        if name == rows.LABEL and checked.task == "ranking":
            checks.append(pa.Check.ge(0))
        columns[name] = pa.Column(float, checks)
    schema = pa.DataFrameSchema(columns, strict=True, ordered=True, unique="row_id")
    frame = pd.DataFrame.from_records(parsed, columns=header).astype({"row_id": object})
    try:
        schema.validate(frame)
    except pa.errors.SchemaError as exc:
        raise ValueError("Model-lab CSV failed the approved Pandera schema.") from exc
    return parsed
