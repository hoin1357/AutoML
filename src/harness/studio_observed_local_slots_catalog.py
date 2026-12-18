"""Admit public calendar metadata to the stock calculation-proposal role, not to its kernel."""
from typing import Annotated

from pydantic import Field, model_validator

from .contracts.common import Contract, SHA256
from .observed_association import PhysicalColumn
from .observed_local_slots import AggregateLocalSlots
from .studio_observed_calculation_plan import ObservedCalculationCapability, VisibleObservedCalculation


class LocalCalendarCatalog(Contract, frozen=True):
    """Host-reviewed metadata contract; not an authority, API body or user approval."""
    source_sha256: SHA256
    options: VisibleObservedCalculation
    minimum_release_n: Annotated[int, Field(ge=1, le=10_000)]
    settlement_date: PhysicalColumn | None
    settlement_period: PhysicalColumn | None
    settlement_period_base: int | None

    @model_validator(mode="after")
    def require_explicit_public_contract(self):
        pair=(self.settlement_date,self.settlement_period)
        if (self.options.tool_id!="aggregate_local_slots" or not self.options.timezones
                or not self.options.interval_minutes or len(self.options.measures)!=1
                or self.minimum_release_n!=self.options.minimum_release_n
                or self.settlement_period_base!=self.options.settlement_period_base
                or (pair[0] is None)!=(pair[1] is None)
                or (pair[0] is None)!=(self.settlement_period_base is None)
                or (self.settlement_period_base is not None and
                    (type(self.settlement_period_base) is not int or self.settlement_period_base not in {0,1}))
                or tuple(x for x in pair if x is not None)!=tuple(self.options.calendar_verification_fields)):
            raise ValueError("calendar_proposal_catalog_not_admitted")
        return self


def local_calendar_capability(scope):
    """Return a plan-only capability from an already checked public source contract."""
    if type(scope) is not LocalCalendarCatalog:
        raise PermissionError("local_calendar_proposal_host_only")
    scope=LocalCalendarCatalog.model_validate(scope.model_dump())
    calendar_labels=(scope.settlement_date,scope.settlement_period,scope.settlement_period_base)

    def fits(plan, visible):
        if type(plan) is not AggregateLocalSlots or visible != scope.options:
            return False
        units={option.column:option.unit for option in visible.measures}
        labels=(plan.settlement_date,plan.settlement_period,plan.settlement_period_base)
        return (plan.timestamp_utc in visible.clocks and units.get(plan.measure)==plan.measure_unit
                and plan.timezone_name in visible.timezones and plan.interval_minutes in visible.interval_minutes
                and visible.local_start<=plan.start_local_day<plan.end_local_day<=visible.local_end
                and plan.minimum_valid_n>=scope.minimum_release_n
                and (labels==(None,None,None) or labels==calendar_labels))

    return ObservedCalculationCapability(scope.options,scope.source_sha256,AggregateLocalSlots,fits)
