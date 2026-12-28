"""Structural locks and app role facts for the combined static-source path.

These checks do not choose a task, target, grain, split, feature, or fallback.
They neither establish approval nor acquire, inspect, score or expose source
rows. The trusted caller must verify accepted role/goal evidence and source
custody separately. Prose meaning and independence cannot be inferred here;
the accepted goal and prior static same-observation scope must remain bound in
the actual app dialogue. Rejection is a technical reason, never permission to
repartition an already admitted source.
"""
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from harness.contracts.common import canonical_sha256
from harness.service_ontology.catalog import ServiceOntology

from .declarative_combined_plan import CombinedOuterSplitPlan, CombinedPublisherDescriptor
from .design_package import ExecutionContract, ValidatedDesignPackage, execution_contract_to_referee_recipe


class CombinedScopeReason(str, Enum):
    INVALID_LOCK = "combined_scope_invalid_lock"
    PLAN_DESCRIPTOR_MISMATCH = "combined_scope_plan_descriptor_mismatch"
    COMPOSITE_GRAIN_UNSUPPORTED = "combined_scope_composite_grain_unsupported"
    COMPOSITE_GROUP_UNSUPPORTED = "combined_scope_composite_group_unsupported"
    GROUP_IDENTITY_CONFLICT = "combined_scope_group_identity_conflict"
    PACKAGE_INVALID = "combined_scope_package_invalid"
    ACCEPTED_SCOPE_MISSING = "combined_scope_accepted_scope_missing"
    SOURCE_STRUCTURE_MISMATCH = "combined_scope_source_structure_mismatch"
    TARGET_MISMATCH = "combined_scope_target_mismatch"
    TASK_MISMATCH = "combined_scope_task_mismatch"
    GRAIN_MISMATCH = "combined_scope_grain_mismatch"
    GROUP_MISMATCH = "combined_scope_group_mismatch"
    GROUP_UNDOCUMENTED = "combined_scope_group_undocumented"
    GROUP_STRATIFICATION_UNSUPPORTED = "combined_scope_group_stratification_unsupported"
    TEMPORAL_UNSUPPORTED = "combined_scope_temporal_unsupported"
    EXTERNAL_INPUT_UNSUPPORTED = "combined_scope_external_input_unsupported"
    PROTECTED_FEATURE = "combined_scope_protected_feature"
    FEATURE_LINEAGE_UNSUPPORTED = "combined_scope_feature_lineage_unsupported"
    CONTRACT_INVALID = "combined_scope_contract_invalid"
    CONTRACT_BINDING_MISMATCH = "combined_scope_contract_binding_mismatch"
    INNER_SPLIT_UNSUPPORTED = "combined_scope_inner_split_unsupported"
    INNER_IDENTITY_MISMATCH = "combined_scope_inner_identity_mismatch"
    INNER_CONSTRAINT_MISMATCH = "combined_scope_inner_constraint_mismatch"
    RECIPE_MISMATCH = "combined_scope_recipe_mismatch"


class CombinedScopeRejected(ValueError):
    """Safe fixed category, without row values, feature names or raw errors."""

    def __init__(self, reason: CombinedScopeReason):
        if type(reason) is not CombinedScopeReason:
            raise TypeError("Use a fixed combined scope rejection reason.")
        self.reason = reason
        self.code = reason.value
        super().__init__(self.code)


def _reject(reason):
    raise CombinedScopeRejected(reason) from None


_STATIC_MODES = {"kfold", "stratified_kfold", "group_kfold"}
_TIME_FIELDS = ("origin_col", "target_on_col", "target_maturity_days", "available_on_col",
                "cohort_on_col", "cohort_max_lead_days", "holdout_start", "history_policy",
                "history_max_origins")
_TIME_COLLECTIONS = ("folds", "confirmation_folds", "feature_available_on",
                     "history_feature_cols", "temporal_rule_baselines")


def _temporal(document):
    return (document.get("split_mode") == "chronological"
            or any(document.get(name) is not None for name in _TIME_FIELDS)
            or any(document.get(name) for name in _TIME_COLLECTIONS))


def _checked_outer(plan, descriptor, *, expected_plan_sha256, expected_descriptor_sha256):
    if type(plan) is not CombinedOuterSplitPlan or type(descriptor) is not CombinedPublisherDescriptor:
        _reject(CombinedScopeReason.INVALID_LOCK)
    try:
        plan = CombinedOuterSplitPlan.model_validate(plan.model_dump(mode="json"))
        descriptor = CombinedPublisherDescriptor.model_validate(descriptor.model_dump(mode="json"))
    except (ValueError, TypeError, KeyError):
        _reject(CombinedScopeReason.INVALID_LOCK)
    if (type(expected_plan_sha256) is not str or type(expected_descriptor_sha256) is not str
            or plan.plan_sha256 != expected_plan_sha256
            or descriptor.descriptor_sha256 != expected_descriptor_sha256):
        _reject(CombinedScopeReason.INVALID_LOCK)
    grains = {frozenset(key) for key in descriptor.documented_grain_keys}
    groups = {frozenset(key) for key in descriptor.documented_group_keys}
    if (plan.target_col not in {column.name for column in descriptor.columns}
            or (plan.grain_columns and frozenset(plan.grain_columns) not in grains)
            or (plan.group_cols and frozenset(plan.group_cols) not in groups)
            or (plan.strategy == "position_hash" and not descriptor.position_independence_documented)):
        _reject(CombinedScopeReason.PLAN_DESCRIPTOR_MISMATCH)
    # The current prospective recipe binds at most one physical row-ID
    # column and one physical grouping column. Do not silently drop parts
    # of a composite key or manufacture a substitute key/feature.
    if len(plan.grain_columns) > 1:
        _reject(CombinedScopeReason.COMPOSITE_GRAIN_UNSUPPORTED)
    if len(plan.group_cols) > 1:
        _reject(CombinedScopeReason.COMPOSITE_GROUP_UNSUPPORTED)
    if set(plan.grain_columns) & set(plan.group_cols):
        _reject(CombinedScopeReason.GROUP_IDENTITY_CONFLICT)
    return plan, descriptor


def validate_combined_outer_lock(plan: CombinedOuterSplitPlan, descriptor: CombinedPublisherDescriptor, *,
                                 expected_plan_sha256: str, expected_descriptor_sha256: str) -> None:
    """Check the locked pre-body plan can be expressed by the inner engine.

    Does not prove source or goal approval. Call before admission where
    possible, so unsupported composite keys never consume source access.
    """
    _checked_outer(plan, descriptor, expected_plan_sha256=expected_plan_sha256,
                   expected_descriptor_sha256=expected_descriptor_sha256)


def _refs(values):
    if type(values) is not list or any(type(value) is not dict
            or set(value) != {"table_id", "column"}
            or any(type(value[k]) is not str or not value[k].strip()
                   for k in ("table_id", "column")) for value in values):
        _reject(CombinedScopeReason.ACCEPTED_SCOPE_MISSING)
    refs = {(value["table_id"], value["column"]) for value in values}
    if len(refs) != len(values):
        _reject(CombinedScopeReason.ACCEPTED_SCOPE_MISSING)
    return refs


def _protected(plan, descriptor):
    # A source-declared outcome, observation ID, group key or clock cannot
    # become an input merely because it was not selected as the main key.
    return ({plan.target_col, *plan.grain_columns, *plan.group_cols}
            | {column.name for column in descriptor.columns
               if column.role in {"outcome", "key", "group", "clock"}}
            | {col for key in (*descriptor.documented_grain_keys, *descriptor.documented_group_keys)
               for col in key})


COMBINED_SCOPE_CONTEXT_NOTE = (
    "\nThe combined_outer_scope object contains app-verified facts from the previously locked "
    "combined-source partition plan. The prior target, task, physical observation grain or "
    "explicit row grain, and required group boundary cannot be revised for this admitted source. "
    "Keep the same static same-observation scope and the prior decision point and prediction horizon "
    "recorded as data in that object. Do not invent identity keys, use protected "
    "structural/label columns as inputs, or request another outer split. If the accepted goal "
    "cannot be satisfied within these facts, stop or explain the limitation; no new evaluation "
    "authority is granted here."
)


@dataclass(frozen=True, repr=False)
class CombinedRoleScopeProjection:
    """Typed, revalidated source of bounded app-authored role facts only."""
    plan: CombinedOuterSplitPlan
    descriptor: CombinedPublisherDescriptor
    expected_plan_sha256: str
    expected_descriptor_sha256: str

    def checked(self):
        return _checked_outer(self.plan, self.descriptor, expected_plan_sha256=self.expected_plan_sha256,
                              expected_descriptor_sha256=self.expected_descriptor_sha256)

    def role_facts(self):
        plan, descriptor = self.checked()
        allowed_groups = (list(plan.group_cols) if plan.strategy == "group_hash" else sorted({
            key[0] for key in descriptor.documented_group_keys
            if len(key) == 1 and key[0] not in plan.grain_columns and key[0] != plan.target_col
        }))
        return {"scope": "static_same_observation", "table_id": descriptor.table_id,
                "task": plan.task, "target_col": plan.target_col,
                "prior_decision_time":plan.decision_time, "prior_prediction_horizon":plan.prediction_horizon,
                "grain_columns": list(plan.grain_columns), "row_grain_table": plan.row_grain_table,
                "outer_strategy": plan.strategy, "required_group_cols": list(plan.group_cols),
                "documented_inner_group_columns": allowed_groups,
                "protected_feature_columns": sorted(_protected(plan, descriptor))}


def _check_accepted_terms(plan, descriptor, terms):
    if type(terms) is not dict or not {"grain_columns", "outcome_columns", "signal_columns",
                                      "prediction_kind"} <= terms.keys():
        _reject(CombinedScopeReason.ACCEPTED_SCOPE_MISSING)
    input_table = descriptor.table_id
    if (_refs(terms["outcome_columns"]) != {(input_table, plan.target_col)} or terms.get("alternative_outcomes")):
        _reject(CombinedScopeReason.TARGET_MISMATCH)
    expected_kind = "quantity" if plan.task == "regression" else "category"
    if terms["prediction_kind"] != expected_kind:
        _reject(CombinedScopeReason.TASK_MISMATCH)
    if (_refs(terms["grain_columns"]) != {(input_table, name) for name in plan.grain_columns}
            or terms.get("row_grain_table") != plan.row_grain_table):
        _reject(CombinedScopeReason.GRAIN_MISMATCH)
    if _temporal(terms):
        _reject(CombinedScopeReason.TEMPORAL_UNSUPPORTED)
    if terms.get("accepted_external_tables") or terms.get("approved_public_sources"):
        _reject(CombinedScopeReason.EXTERNAL_INPUT_UNSUPPORTED)
    signals = _refs(terms["signal_columns"])
    names = {column.name for column in descriptor.columns}
    if any(table != input_table for table, _ in signals):
        _reject(CombinedScopeReason.EXTERNAL_INPUT_UNSUPPORTED)
    if any(col not in names for _, col in signals):
        _reject(CombinedScopeReason.SOURCE_STRUCTURE_MISMATCH)
    if any(col in _protected(plan, descriptor) for _, col in signals):
        _reject(CombinedScopeReason.PROTECTED_FEATURE)
    if plan.strategy == "group_hash" and terms.get("preserve_class_ratio") is True:
        _reject(CombinedScopeReason.GROUP_STRATIFICATION_UNSUPPORTED)


def validate_combined_accepted_terms(projection: CombinedRoleScopeProjection, terms: dict) -> None:
    """Validate accepted physical scope immediately, before ontology dispatch."""
    if type(projection) is not CombinedRoleScopeProjection:
        _reject(CombinedScopeReason.INVALID_LOCK)
    plan, descriptor = projection.checked()
    _check_accepted_terms(plan, descriptor, terms)


def _check_package(plan, descriptor, package):
    if type(package) is not ValidatedDesignPackage:
        _reject(CombinedScopeReason.PACKAGE_INVALID)
    try:
        package = ValidatedDesignPackage.model_validate(package.model_dump(mode="json"))
        catalog = ServiceOntology.model_validate(package.ontology)
        bindings = package.outcome_bindings
    except (ValueError, TypeError, KeyError, RecursionError):
        _reject(CombinedScopeReason.PACKAGE_INVALID)
    terms = package.decision_terms
    _check_accepted_terms(plan, descriptor, terms)
    input_table = descriptor.table_id
    target = (input_table, plan.target_col)
    if (_refs(terms["outcome_columns"]) != {target} or terms.get("alternative_outcomes")
            or package.outcome_columns != [plan.target_col]
            or set(bindings) != {plan.target_col}
            or set(bindings[plan.target_col]) != {target}):
        _reject(CombinedScopeReason.TARGET_MISMATCH)
    expected_kind = "quantity" if plan.task == "regression" else "category"
    if terms["prediction_kind"] != expected_kind:
        _reject(CombinedScopeReason.TASK_MISMATCH)
    required_grain = {(input_table, name) for name in plan.grain_columns}
    if (_refs(terms["grain_columns"]) != required_grain
            or terms.get("row_grain_table") != plan.row_grain_table):
        _reject(CombinedScopeReason.GRAIN_MISMATCH)
    handoff = package.agreement.get("handoff")
    if (_temporal(terms) or _temporal(package.agreement)
            or (isinstance(handoff, dict) and _temporal(handoff))
            or package.feature_available_on or package.history_only_inputs
            or any(entity.available_at_column is not None and entity.status != "unavailable"
                   for entity in catalog.entities)
            or any(link.temporal_condition and link.status != "unavailable"
                   for link in catalog.relationships)):
        _reject(CombinedScopeReason.TEMPORAL_UNSUPPORTED)
    if (terms.get("accepted_external_tables") or terms.get("approved_public_sources")
            or package.include_verified_public is True
            or any(table.kind == "table" and table.status == "profiled" and table.table_id != input_table
                   for table in catalog.inventory)):
        _reject(CombinedScopeReason.EXTERNAL_INPUT_UNSUPPORTED)
    names = {column.name for column in descriptor.columns}
    primary = next((table for table in catalog.inventory if table.table_id == input_table), None)
    if (primary is None or primary.kind != "table" or primary.status != "profiled"
            or primary.external_reference_id is not None or {col.name for col in primary.columns} != names):
        _reject(CombinedScopeReason.SOURCE_STRUCTURE_MISMATCH)

    protected = _protected(plan, descriptor)
    signals = _refs(terms["signal_columns"])
    if any(table != input_table for table, _ in signals):
        _reject(CombinedScopeReason.EXTERNAL_INPUT_UNSUPPORTED)
    if any(col not in names for _, col in signals):
        _reject(CombinedScopeReason.SOURCE_STRUCTURE_MISMATCH)
    if any(col in protected for _, col in signals) or set(package.approved_inputs) & protected:
        _reject(CombinedScopeReason.PROTECTED_FEATURE)

    properties = {(entity.entity_id, prop.name): prop for entity in catalog.entities for prop in entity.properties}

    @lru_cache(maxsize=None)
    def lineage(key):
        prop = properties[key]
        physical = {(source.table_id, source.column) for source in prop.sources}
        for dependency in prop.derived_from:
            physical.update(lineage((dependency.entity_id, dependency.property)))
        return frozenset(physical)

    # The accepted ontology may identify additional protected roles that
    # the publisher described as unknown. Their physical lineage remains
    # structural/label metadata, regardless of a later input alias.
    structural_roles = {"target", "outcome", "label", "key", "id", "identity", "identifier",
                        "group", "group_key", "grouping_key", "clock"}
    structural_properties = {(entity.entity_id, name) for entity in catalog.entities for name in entity.key}
    structural_properties.update(key for key, prop in properties.items()
                                 if (prop.role or "").strip().lower() in structural_roles)
    protected.update(col for key in structural_properties for table, col in lineage(key)
                     if table == input_table)
    if any(col in protected for _, col in signals) or set(package.approved_inputs) & protected:
        _reject(CombinedScopeReason.PROTECTED_FEATURE)

    # Validate the ontology entity behind the exact physical target, not
    # just an identically spelled alias or invented observation index.
    outcomes = [(entity, prop) for entity in catalog.entities for prop in entity.properties
                if prop.name == plan.target_col
                and lineage((entity.entity_id, prop.name)) == {target}]
    if len(outcomes) != 1:
        _reject(CombinedScopeReason.TARGET_MISMATCH)
    outcome_entity, outcome_prop = outcomes[0]
    if outcome_prop.derived_from or outcome_entity.status == "unavailable":
        _reject(CombinedScopeReason.TARGET_MISMATCH)
    entity_grain = set()
    for name in outcome_entity.key:
        key = (outcome_entity.entity_id, name)
        refs = lineage(key)
        if len(refs) != 1 or properties[key].derived_from:
            _reject(CombinedScopeReason.GRAIN_MISMATCH)
        entity_grain.update(refs)
    if entity_grain != required_grain or len(outcome_entity.key) != len(required_grain):
        _reject(CombinedScopeReason.GRAIN_MISMATCH)

    # Prevent protected input lineage through aliases or transformed props.
    # This foundation admits literal CSV columns, no joins/feature generation.
    by_name = {}
    for key in properties:
        by_name.setdefault(key[1], []).append(key)
    for name in package.approved_inputs:
        matches = by_name.get(name, [])
        if any(table == input_table and col in protected
               for key in matches for table, col in lineage(key)):
            _reject(CombinedScopeReason.PROTECTED_FEATURE)
        if (len(matches) != 1 or name not in names or lineage(matches[0]) != {(input_table, name)}
                or properties[matches[0]].derived_from):
            _reject(CombinedScopeReason.FEATURE_LINEAGE_UNSUPPORTED)
    if plan.strategy == "group_hash" and terms.get("preserve_class_ratio") is True:
        # Do not force stratification merely because the task is a category.
        # If the accepted scope actually requires both it and group separation,
        # the current grouped split cannot promise both.
        _reject(CombinedScopeReason.GROUP_STRATIFICATION_UNSUPPORTED)
    return package, terms, protected


def validate_combined_scope(plan: CombinedOuterSplitPlan, descriptor: CombinedPublisherDescriptor,
                            package: ValidatedDesignPackage, *,
                            expected_plan_sha256: str, expected_descriptor_sha256: str) -> None:
    """Check the accepted consultation/ontology did not alter the outer lock."""
    plan, descriptor = _checked_outer(plan, descriptor, expected_plan_sha256=expected_plan_sha256,
                                      expected_descriptor_sha256=expected_descriptor_sha256)
    _check_package(plan, descriptor, package)


def validate_combined_inner_recipe(plan: CombinedOuterSplitPlan, descriptor: CombinedPublisherDescriptor,
                                  package: ValidatedDesignPackage, contract: ExecutionContract,
                                  recipe_document: dict, *, expected_plan_sha256: str,
                                  expected_descriptor_sha256: str) -> None:
    """Check the actual compiled LLM-selected inner contract and recipe.

    Use before Search/freeze/Confirmation as part of the app's own gates.
    An independently approved position outer split does not force kfold,
    stratification, or grouping. If a group inner split is chosen, the
    evaluator still has to verify actual data independence; this function
    checks only expressible documented choices, not populations.
    """
    plan, descriptor = _checked_outer(plan, descriptor, expected_plan_sha256=expected_plan_sha256,
                                      expected_descriptor_sha256=expected_descriptor_sha256)
    package, terms, protected = _check_package(plan, descriptor, package)
    if type(contract) is not ExecutionContract:
        _reject(CombinedScopeReason.CONTRACT_INVALID)
    try:
        contract = ExecutionContract.model_validate(contract.model_dump(mode="json"))
    except (ValueError, TypeError, KeyError):
        _reject(CombinedScopeReason.CONTRACT_INVALID)
    if (contract.package_sha256 != canonical_sha256(package.model_dump(mode="json"))
            or contract.agreement_sha256 != package.agreement_sha256
            or contract.ontology_sha256 != package.ontology_sha256
            or contract.decision_grain != package.decision_grain
            or contract.decision_time != package.decision_time):
        _reject(CombinedScopeReason.CONTRACT_BINDING_MISMATCH)
    if (contract.target_col != plan.target_col or contract.target_source is None
            or (contract.target_source.table_id, contract.target_source.column) !=
            (descriptor.table_id, plan.target_col) or contract.auxiliary_target_cols):
        _reject(CombinedScopeReason.TARGET_MISMATCH)
    if contract.task != plan.task:
        _reject(CombinedScopeReason.TASK_MISMATCH)
    if _temporal(contract.model_dump(mode="json")):
        _reject(CombinedScopeReason.TEMPORAL_UNSUPPORTED)
    if contract.split_mode not in _STATIC_MODES or contract.confirmation_fraction is None:
        _reject(CombinedScopeReason.INNER_SPLIT_UNSUPPORTED)
    expected_identity = plan.grain_columns[0] if plan.grain_columns else None
    if contract.row_id_col != expected_identity or contract.duplicate_unit_col is not None:
        _reject(CombinedScopeReason.INNER_IDENTITY_MISMATCH)
    if plan.strategy == "group_hash":
        if contract.split_mode != "group_kfold" or contract.group_col != plan.group_cols[0]:
            _reject(CombinedScopeReason.GROUP_MISMATCH)
    elif contract.split_mode == "group_kfold":
        # A newly selected inner group boundary must still be one explicitly
        # documented, physically distinct structural key.
        if not contract.group_col or frozenset({contract.group_col}) not in {
            frozenset(key) for key in descriptor.documented_group_keys
        }:
            _reject(CombinedScopeReason.GROUP_UNDOCUMENTED)
        if contract.group_col == expected_identity:
            _reject(CombinedScopeReason.GROUP_IDENTITY_CONFLICT)
    elif contract.group_col is not None:
        _reject(CombinedScopeReason.GROUP_MISMATCH)
    if terms.get("preserve_class_ratio") is True and contract.split_mode != "stratified_kfold":
        _reject(CombinedScopeReason.INNER_CONSTRAINT_MISMATCH)
    if set(contract.feature_cols) & protected:
        _reject(CombinedScopeReason.PROTECTED_FEATURE)
    if not set(contract.feature_cols) <= set(package.approved_inputs):
        _reject(CombinedScopeReason.FEATURE_LINEAGE_UNSUPPORTED)
    try:
        # Canonical JSON comparison, not Python's bool/int or int/float
        # equality: the actual recipe must be exactly the checked compiler's.
        if (type(recipe_document) is not dict
                or canonical_sha256(recipe_document) != canonical_sha256(execution_contract_to_referee_recipe(contract))):
            _reject(CombinedScopeReason.RECIPE_MISMATCH)
    except CombinedScopeRejected:
        raise
    except (ValueError, TypeError, KeyError):
        _reject(CombinedScopeReason.RECIPE_MISMATCH)
