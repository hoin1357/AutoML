"""Private opt-in role for publisher-defined development splits.

No loader, authentic issuer, app route, scorer, fit, or evaluator. A trusted
local host must independently verify and pin every membership attestation.
The resulting proposal is not an authority to open a single row.
"""
from dataclasses import dataclass
from typing import Annotated, Callable, Literal

from pydantic import Field, model_validator

from .broker.capabilities import _column_name, reserved_identifier
from .broker.context import RoleContext
from .broker.injection_guard import validate_output
from .broker.release import canonical_json, digest
from .broker.transport import send_attempt
from .contracts.common import Contract, ID, SHA256, canonical_sha256
from .model_lab.components.objectives import METRIC_REGISTRY
from .studio_intake_custody import FrozenIntakeCustody
from .studio_research_selector import DispatchResult, _parse, _provider_object

Classification = Literal["binary", "multiclass"]
Column = Annotated[str, Field(min_length=1, max_length=120)]
Rows = Annotated[int, Field(gt=0, le=500_000)]


class PublicDevelopmentLayout(Contract, frozen=True):
    option: ID
    source_rows: Rows
    train_rows: Rows
    validation_rows: Rows
    # Facts/identities kept inside the host; only counts and option IDs go to the role.
    publisher_edition_sha256: SHA256
    custodian_receipt_sha256: SHA256
    membership_sha256: SHA256
    training_view_sha256: SHA256
    validation_view_sha256: SHA256
    same_source_disjoint_and_exhaustive: Literal[True]
    scope: Literal["publisher_defined_development_only"]

    @model_validator(mode="after")
    def exact_development_boundary(self):
        if (self.train_rows + self.validation_rows != self.source_rows
                or self.training_view_sha256 == self.validation_view_sha256):
            raise ValueError("incomplete_or_aliased_development_layout")
        return self


class ClassificationTarget(Contract, frozen=True):
    column: Column
    task: Classification


class PredefinedPlanningAdmission(Contract, frozen=True):
    project_id: ID
    source_sha256: SHA256
    intake_pins_sha256: SHA256
    first_intent_sha256: SHA256
    layouts: tuple[PublicDevelopmentLayout, ...] = Field(min_length=1, max_length=4)
    targets: tuple[ClassificationTarget, ...] = Field(min_length=1, max_length=16)
    inputs: tuple[Column, ...] = Field(min_length=1, max_length=96)

    @model_validator(mode="after")
    def exact_admitted_schema(self):
        columns = [*self.inputs, *(target.column for target in self.targets)]
        if (len(set(columns)) != len(columns) or any(
                reserved_identifier(col) or _column_name(col) != col for col in columns)
                or len({item.option for item in self.layouts}) != len(self.layouts)
                or len({item.source_rows for item in self.layouts}) != 1):
            raise ValueError("ambiguous_development_catalog")
        return self


@dataclass(frozen=True)
class PredefinedPlanningCapability:
    # Trusted host provenance and fresh scope retrieval, never deserialize from
    # an offer, HTTP request, previously stopped project or role output.
    independently_verified_admission_sha256: str
    current_verified_admission: Callable[[], PredefinedPlanningAdmission | None]
    # Must consume authoritatively and once *before* starting an RPC. This is a
    # proposal budget, not a permission to fit or to use protected data.
    consume_planning_turn: Callable[[str], bool]


class PredefinedPlan(Contract):
    option: ID
    task: Classification
    target: Column
    features: list[Column] = Field(min_length=1, max_length=96)
    objective_metric_id: ID


class PredefinedDevelopmentEnvelope(Contract):
    action: Literal["propose", "hold"]
    plan: PredefinedPlan | None
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def explicit_action(self):
        if (self.action == "propose") != (self.plan is not None):
            raise ValueError("ambiguous_development_action")
        return self


_INSTRUCTION = (
    "Choose whether the predictor can be investigated within one of the admitted publisher-defined development "
    "partitions, or hold. No partition or metric is selected for you. Choose the exact option, task, target, "
    "ordered features and objective metric explicitly. Do not create new memberships or treat developmental "
    "validation as proof of independent production performance. No measurements have been made. "
    "Do not infer feature availability solely from column names. If the supported scope cannot meet the goal, "
    "hold with plan=null and explain why. A proposal never authorizes execution."
)


def _metrics():
    return {name: {"tasks": [task for task in entry.tasks if task in ("binary", "multiclass")],
                   "lower_is_better": entry.lower_is_better}
            for name, entry in METRIC_REGISTRY.items() if not entry.params
            and any(task in ("binary", "multiclass") for task in entry.tasks)}


def propose_predefined_development(session, capability, review, *, custody):
    """One bounded app-authored role against an independently verified current admission."""
    if (type(capability) is not PredefinedPlanningCapability or type(review) is not dict
            or review.get("research_intent") != "predictive_research"
            or review.get("strategy") != "single" or review.get("indices") != [0]
            or type(custody) is not FrozenIntakeCustody):
        return {"status": "unavailable"}

    def active():
        if not custody.current():
            return None
        try:
            verified = capability.current_verified_admission()
            if type(verified) is not PredefinedPlanningAdmission:
                return None
            obj = PredefinedPlanningAdmission.model_validate_json(verified.model_dump_json())
        except (OSError, ValueError, TypeError):
            return None
        if (canonical_sha256(obj.model_dump(mode="json")) != capability.independently_verified_admission_sha256
                or obj.project_id != custody.project.name or obj.source_sha256 != custody.permit.source_sha256
                or obj.intake_pins_sha256 != custody.pins_sha256
                or obj.first_intent_sha256 != review.get("first_intent_sha256")
                or not (set(obj.inputs) | {target.column for target in obj.targets}) <= set(custody.visible_columns)):
            return None
        return obj

    admitted = active()
    if admitted is None:
        return {"status": "unavailable"}
    metrics = _metrics()
    catalog = {"evaluation_scope": "publisher_defined_development_only",
               "spatial_or_production_independence_established": False,
               "validated_input_availability": False,
               "choices": [{"option": layout.option, "train_rows": layout.train_rows,
                            "validation_rows": layout.validation_rows} for layout in admitted.layouts],
               "target_options": [item.model_dump(mode="json") for item in admitted.targets],
               "feature_options": list(admitted.inputs), "objective_options": metrics}
    validate_output(catalog, _INSTRUCTION)
    schema = _provider_object(PredefinedDevelopmentEnvelope)
    ctx = RoleContext((("system", _INSTRUCTION), ("user", canonical_json(catalog))),
                      "predefined_development_proposal", PredefinedDevelopmentEnvelope.__name__, canonical_json(schema))
    if capability.consume_planning_turn(capability.independently_verified_admission_sha256) is not True or active() != admitted:
        return {"status": "unavailable"}
    result = send_attempt(session, ctx)
    parsed = _parse(result, PredefinedDevelopmentEnvelope, schema, _INSTRUCTION)
    if active() != admitted:
        return {"status": "rejected", "reason": "predefined_scope_changed"}
    if isinstance(parsed, DispatchResult):
        return {"status": "rejected", "reason": parsed.reason_code}
    if parsed.action == "hold":
        return {"status": "held", "reason": parsed.reason, "execution_authority": False}
    plan = parsed.plan
    if (plan.option not in {layout.option for layout in admitted.layouts}
            or (plan.target, plan.task) not in {(target.column, target.task) for target in admitted.targets}
            or len(plan.features) != len(set(plan.features)) or not set(plan.features) <= set(admitted.inputs)
            or plan.task not in metrics.get(plan.objective_metric_id, {}).get("tasks", [])):
        return {"status": "rejected", "reason": "predefined_option_not_admitted"}
    record = {"status": "proposed", "plan": plan.model_dump(mode="json"), "reason": parsed.reason,
              "execution_authority": False, "evaluation_scope": "publisher_defined_development_only",
              "admission_sha256": capability.independently_verified_admission_sha256,
              "intake_pins_sha256": custody.pins_sha256, "first_intent_sha256": admitted.first_intent_sha256,
              "app_role_sha256": digest([ctx.messages, ctx.schema_json, result.output])}
    return {**record, "proposal_sha256": canonical_sha256(record)}
