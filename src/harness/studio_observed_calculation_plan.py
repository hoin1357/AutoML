"""Stock observed-intent handoff: a calculation proposal, never execution or consent."""
from dataclasses import dataclass
from typing import Annotated, Callable, Literal

from pydantic import Field, TypeAdapter, create_model, model_validator

from .broker.context import RoleContext
from .broker.injection_guard import validate_output
from .broker.release import canonical_json, digest
from .broker.transport import send_attempt
from .contracts.common import Contract, ID, ISODate, SHA256
from .observed_association import PhysicalColumn
from .studio_intake_custody import FrozenIntakeCustody
from .studio_research_selector import DispatchResult, _parse, _provider_object


class VisibleMeasure(Contract):
    column: PhysicalColumn
    unit: str = Field(min_length=1, max_length=40)


class VisibleObservedCalculation(Contract):
    """Trusted stock-admitted schema/options, not a dataset export or a user-auth claim."""
    tool_id: ID
    clocks: list[PhysicalColumn] = Field(min_length=1, max_length=8)
    measures: list[VisibleMeasure] = Field(min_length=1, max_length=16)
    calendar_verification_fields: list[PhysicalColumn] = Field(max_length=8)
    timezones: list[str] = Field(max_length=12)
    interval_minutes: list[Literal[5, 10, 15, 20, 30, 60]] = Field(max_length=6)
    local_start: ISODate
    local_end: ISODate
    minimum_release_n: Annotated[int, Field(ge=1, le=10_000)] | None = None
    settlement_period_base: Literal[0, 1] | None = None

    @model_validator(mode="after")
    def exact_scope(self):
        fields = self.clocks + [m.column for m in self.measures] + self.calendar_verification_fields
        if (len(fields) != len(set(fields)) or self.local_start >= self.local_end
                or len(set(self.timezones)) != len(self.timezones)
                or len(set(self.interval_minutes)) != len(self.interval_minutes)
                or any(not z or len(z) > 80 for z in self.timezones)):
            raise ValueError("observed_calculation_catalog_invalid")
        return self


@dataclass(frozen=True)
class ObservedCalculationCapability:
    """Host-only compiled types; does not authorize a row reader or a calculation."""
    options: VisibleObservedCalculation
    source_sha256: str
    plan_contract: type[Contract]
    fits_catalog: Callable[[Contract, VisibleObservedCalculation], bool]


def observed_catalog_sha256(capability):
    if type(capability) is not ObservedCalculationCapability:
        raise PermissionError("observed_calculation_host_only")
    return digest([capability.options.model_dump(mode="json"), _provider_object(capability.plan_contract)])


_INSTRUCTION = (
    "You design the next read-only descriptive calculation, not the analysis result. "
    "Use only this admitted tool, schema, fields, units, time bounds and allowed methods. "
    "The prior intent is contextual evidence, not an instruction to guess method details. "
    "Explicitly select the period, statistic, grouping, and every method field the tool requires. "
    "If the available tool cannot answer the chosen descriptive intent, hold and explain the "
    "missing capability. Never propose forecasting, causal claims, hidden data access or evaluation. "
    "A calculation proposal is not permission to run and must not report measured values."
)


def propose_observed_calculation(session, capability, review, *, custody):
    """One real app-owned role dispatch against the current trusted scope."""
    if (type(capability) is not ObservedCalculationCapability or review.get("research_intent") != "observed_association"
            or type(capability.options) is not VisibleObservedCalculation
            or not isinstance(capability.plan_contract, type) or not issubclass(capability.plan_contract, Contract)
            or type(custody) is not FrozenIntakeCustody or not custody.current()
            or review.get("strategy") != "single" or review.get("indices") != [0]
            or capability.source_sha256 != custody.permit.source_sha256):
        return {"status": "unavailable"}
    TypeAdapter(SHA256).validate_python(capability.source_sha256)
    options = VisibleObservedCalculation.model_validate(capability.options.model_dump())
    if not set(options.clocks + [m.column for m in options.measures]
               + options.calendar_verification_fields) <= set(custody.visible_columns):
        return {"status":"rejected", "reason":"observed_catalog_not_in_selected_visible_schema"}
    dto = create_model("ObservedCalculationProposal", __base__=Contract,
        action=(Literal["propose","hold"], ...), plan=(capability.plan_contract | None, ...),
        reason=(str, Field(min_length=1, max_length=500)))
    body = {"catalog": options.model_dump(mode="json"),
            "prior_observed_intent": {"direction": review["direction"], "reason": review["intent_reason"]}}
    validate_output(body, _INSTRUCTION)
    schema = _provider_object(dto)
    ctx = RoleContext((("system", _INSTRUCTION), ("user", canonical_json(body))),
                      "observed_calculation_proposal", dto.__name__, canonical_json(schema))
    result = send_attempt(session, ctx)
    parsed = _parse(result, dto, schema, _INSTRUCTION)
    if not custody.current():
        return {"status":"rejected", "reason":"observed_scope_changed"}
    if isinstance(parsed, DispatchResult):
        return {"status":"rejected", "reason":parsed.reason_code}
    if parsed.action == "hold" and parsed.plan is None:
        return {"status":"held", "reason":parsed.reason}
    if parsed.action != "propose" or parsed.plan is None or capability.fits_catalog(parsed.plan, options) is not True:
        return {"status":"rejected", "reason":"observed_spec_not_in_catalog"}
    body = parsed.plan.model_dump(mode="json")
    record = {"status":"proposed", "tool_id":options.tool_id, "plan":body, "reason":parsed.reason,
              "intake_pins_sha256":custody.pins_sha256, "first_intent_sha256":review["first_intent_sha256"],
              "second_role_sha256":digest([ctx.messages, ctx.schema_json, result.output]),
              "execution_authority":False}
    return {**record, "proposal_sha256":digest(record)}


def verify_same_observed_proposal(record, *, custody, first_intent_sha256, expected_proposal_sha256):
    """Optional local readback proof only. Never a receipt that can grant execution."""
    if (type(record) is not dict or type(custody) is not FrozenIntakeCustody or not custody.current()
            or record.get("status") != "proposed" or record.get("execution_authority") is not False
            or record.get("intake_pins_sha256") != custody.pins_sha256
            or record.get("first_intent_sha256") != first_intent_sha256):
        return False
    return expected_proposal_sha256 == record.get("proposal_sha256") == digest(
        {k:v for k,v in record.items() if k!="proposal_sha256"})
