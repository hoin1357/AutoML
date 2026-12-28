"""Inactive immutable temporal research method, chosen before any Search score."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from harness.contracts.common import Contract, canonical_sha256


TemporalMetric = Literal["mae", "rmse"]
TemporalComparison = Literal["constant_mean", "constant_median"]
TemporalCriterion = Literal["absolute", "named_baseline_gain"]
MAX_TEMPORAL_SEED = 2**32 - 1


def _finite_nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


class TemporalResearchMethod(Contract):
    """Explicit LLM method; no metric, seed, comparator or gate default."""

    schema_version: Literal["temporal-research-method.v1"]
    metric_id: TemporalMetric
    comparison_rule_id: TemporalComparison | None
    criterion_mode: TemporalCriterion
    max_score: float | None
    min_gain: float | None
    seed: int = Field(ge=0, le=MAX_TEMPORAL_SEED)

    @model_validator(mode="before")
    @classmethod
    def numeric_literals(cls, value):
        if isinstance(value, dict):
            for field in ("max_score", "min_gain"):
                number = value.get(field)
                if number is not None and not _finite_nonnegative(number):
                    raise ValueError("Use literal finite nonnegative error/gain values.")
        return value

    @model_validator(mode="after")
    def valid_criterion(self):
        if self.criterion_mode == "absolute":
            if self.max_score is None or self.min_gain is not None:
                raise ValueError("An absolute criterion needs an explicit max_score and null min_gain.")
        elif self.comparison_rule_id is None or self.max_score is not None or self.min_gain is None or self.min_gain <= 0:
            raise ValueError("A relative criterion requires a named comparator and strictly positive min_gain, not a max_score.")
        return self

    @property
    def method_sha256(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


class TemporalMethodLocks(Contract):
    """Optional, explicitly supplied customer agreement facts, not defaults.

    Null fields are unregistered locks. A true comparison_rule_fixed with a
    null rule records an explicit decision to have no comparison.
    """
    metric_id: TemporalMetric | None
    comparison_rule_fixed: bool
    comparison_rule_id: TemporalComparison | None
    criterion_mode: TemporalCriterion | None
    max_score: float | None
    min_gain: float | None
    seed: int | None = Field(ge=0, le=MAX_TEMPORAL_SEED)

    @model_validator(mode="before")
    @classmethod
    def numeric_literals(cls, value):
        if isinstance(value, dict):
            for field in ("max_score", "min_gain"):
                number = value.get(field)
                if number is not None and not _finite_nonnegative(number):
                    raise ValueError("Invalid registered method criterion.")
        return value

    @model_validator(mode="after")
    def compatible_locks(self):
        if (not self.comparison_rule_fixed and self.comparison_rule_id is not None
                or self.criterion_mode == "absolute" and self.min_gain is not None
                or self.criterion_mode == "named_baseline_gain" and self.max_score is not None
                or self.max_score is not None and self.min_gain is not None
                or self.min_gain is not None and self.min_gain <= 0
                or self.comparison_rule_fixed and self.comparison_rule_id is None
                    and (self.criterion_mode == "named_baseline_gain" or self.min_gain is not None)):
            raise ValueError("Conflicting registered method constraints.")
        return self


def validate_temporal_method(method, locks=None) -> TemporalResearchMethod:
    """Check the role's explicit method against registered scope without choosing it."""
    if type(method) is not TemporalResearchMethod:
        raise ValueError("Require exact temporal research method.")
    value = TemporalResearchMethod.model_validate(method.model_dump(mode="json"))
    if locks is not None:
        if type(locks) is not TemporalMethodLocks:
            raise ValueError("Require exact previously registered temporal method constraints.")
        constraints = TemporalMethodLocks.model_validate(locks.model_dump(mode="json"))
        if ((constraints.comparison_rule_fixed and value.comparison_rule_id != constraints.comparison_rule_id)
                or any(getattr(constraints, name) is not None
                       and getattr(value, name) != getattr(constraints, name)
                       for name in ("metric_id", "criterion_mode", "max_score", "min_gain", "seed"))):
            raise ValueError("The proposed method changes a registered constraint.")
    return value


def evaluate_temporal_criterion(method, score, baseline_score) -> bool:
    """Mechanical gate on a supplied measured error; never selects a candidate.

    Even with an absolute criterion, an explicitly registered comparator
    requires its measured score. No comparator may be invented for a
    comparator-free absolute assessment.
    """
    method = validate_temporal_method(method)
    if (not _finite_nonnegative(score)
            or (method.comparison_rule_id is None and baseline_score is not None)
            or (method.comparison_rule_id is not None and not _finite_nonnegative(baseline_score))):
        raise ValueError("Require measured finite registered errors, not an unmeasured comparator.")
    if method.criterion_mode == "absolute":
        return score <= method.max_score
    gain = baseline_score - score
    return gain > 0 and gain >= method.min_gain
