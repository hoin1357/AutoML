"""Opt-in, pre-body contracts for exact full-predictor-tuple exclusion.

An equivalence tuple is a split unit, NOT a row key, entity ID, sampling
independence assertion, or policy for collapsing training observations. The
unit is defined on decoded CSV fields of the approved normalized snapshot,
before any model encoding. Distinct spellings (e.g. 1 and 1.0) stay distinct.
CSV quoting is syntax, not part of a decoded field. Empty and whitespace-only
components are literal strings; no missing-value semantics are inferred. Neither
projection nor transformation is guaranteed to preserve lexical distinctions.

The host supplies and independently pins documentary approval and original
source identity; an app role must choose this plan explicitly for the agreed
goal. These checks do not authenticate that approval/role, establish the
truth of a documentary claim, or authorize access, training or evaluation.
No existing descriptor, role schema, registration or execution route changes.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, model_validator

from harness.contracts.common import Contract, canonical_sha256
from .declarative_combined_plan import _checked_descriptor, _physical_name
from .declarative_limits import MAX_FEATURES


class EquivalencePlanRejected(ValueError):
    """Public technical category only; do not relay raw validation input."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _digest(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Require an exact SHA-256 metadata commitment.")
    return value


def _tuple(values):
    # Accept only a bounded ordered JSON array (or its immutable equivalent).
    # Do not coerce unordered iterables, split a string, or guess an order.
    if type(values) not in (list, tuple) or not 1 <= len(values) <= MAX_FEATURES:
        raise ValueError("Require a bounded ordered list of physical column names.")
    if any(type(v) is not str for v in values) or len(set(values)) != len(values):
        raise ValueError("Require distinct physical column names.")
    return tuple(values)


_Name = Annotated[str, Field(min_length=1, max_length=128), AfterValidator(_physical_name)]
_Columns = Annotated[tuple[_Name, ...], Field(min_length=1, max_length=MAX_FEATURES), BeforeValidator(_tuple)]
_Digest = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$"), AfterValidator(_digest)]
_Scope = Literal["unseen_full_predictor_tuples_only"]


class _FrozenContract(Contract):
    model_config = ConfigDict(frozen=True)


class EquivalenceDescriptor(_FrozenContract):
    """Reviewed extension; separately pin it before planning/acquisition.

    publisher_descriptor_sha256 is the ORIGINAL CombinedPublisherDescriptor
    digest; source_binding_sha256 is the original ApprovedSource.binding_sha256
    (not a body hash, synthetic unit ID, or replacement source edition).
    """

    schema_version: Literal["equivalence-descriptor.v1"]
    publisher_descriptor_sha256: _Digest
    source_binding_sha256: _Digest
    approved_predictor_cols: _Columns
    comparison: Literal["exact_csv_lexical"]
    scope: _Scope

    @property
    def descriptor_sha256(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


class EquivalencePlan(_FrozenContract):
    """Explicit role choice. Fractions are of distinct tuples, not rows."""

    schema_version: Literal["equivalence-plan.v1"]
    descriptor_sha256: _Digest
    task: Literal["regression", "binary", "multiclass"]
    target_col: _Name
    tuple_cols: _Columns
    fraction_numerator: int = Field(ge=1, le=1_000_000)
    fraction_denominator: int = Field(ge=1, le=1_000_000)
    seed: int = Field(ge=0, le=2**32 - 1)
    # No deduplication, class balancing or label-dependent splitting. This
    # version supports one explicit policy and rejects every other choice.
    conflict_policy: Literal["retain_all_rows"]

    @model_validator(mode="after")
    def check_choices(self):
        n, d = self.fraction_numerator, self.fraction_denominator
        if 10 * n < d or 5 * n > 2 * d:
            raise ValueError("Require an exact outer unit fraction between 1/10 and 2/5 inclusive.")
        if self.target_col in self.tuple_cols:
            raise ValueError("Outcome cannot participate in equivalence membership.")
        return self

    @property
    def plan_sha256(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


def _read(value, cls, code):
    # A Python model_copy(update=...) bypasses model validation. Reconstruct
    # even exact DTOs rather than trusting their identity or mutable originals.
    try:
        if type(value) is cls:
            value = value.model_dump(mode="python", warnings="error")
        if type(value) is not dict:
            raise ValueError()
        return cls.model_validate(value)
    except (ValueError, TypeError):
        raise EquivalencePlanRejected(code) from None


def _review(publisher_descriptor, descriptor, source_binding_sha256, expected_descriptor_sha256):
    try:
        _digest(source_binding_sha256)
        _digest(expected_descriptor_sha256)
        publisher = _checked_descriptor(publisher_descriptor)
    except (ValueError, TypeError):
        raise EquivalencePlanRejected("equivalence_source_metadata_invalid") from None
    d = _read(descriptor, EquivalenceDescriptor, "equivalence_descriptor_invalid")
    if (d.source_binding_sha256 != source_binding_sha256 or
            d.publisher_descriptor_sha256 != publisher.descriptor_sha256 or
            d.descriptor_sha256 != expected_descriptor_sha256):
        raise EquivalencePlanRejected("equivalence_binding_mismatch")
    columns = {col.name: col.role for col in publisher.columns}
    if len(columns) != len({name.casefold() for name in columns}):
        raise EquivalencePlanRejected("equivalence_ambiguous_columns")
    structural = {name for key in (*publisher.documented_grain_keys, *publisher.documented_group_keys) for name in key}
    if any(columns.get(name) != "input" or name in structural for name in d.approved_predictor_cols):
        raise EquivalencePlanRejected("equivalence_ineligible_predictor")
    return d, columns


def validate_equivalence_descriptor(*, publisher_descriptor, descriptor, source_binding_sha256,
                                    expected_descriptor_sha256) -> EquivalenceDescriptor:
    """Check the explicitly approved predictor scope before a role makes its choice."""
    d, _ = _review(publisher_descriptor, descriptor, source_binding_sha256, expected_descriptor_sha256)
    return d


def validate_equivalence_plan(*, publisher_descriptor, descriptor, plan, source_binding_sha256,
                              expected_descriptor_sha256, expected_plan_sha256) -> EquivalencePlan:
    """Verify actual documents against independently supplied pre-body pins.

    This narrower opt-in mode does not promote a position/group plan or
    retroactively change the split upon encountering repeated records. Column
    approval is checked by literal name and documentary role, never by values,
    guessed outcome names, storage types, correlations or statistics.
    """
    d, columns = _review(publisher_descriptor, descriptor, source_binding_sha256, expected_descriptor_sha256)
    p = _read(plan, EquivalencePlan, "equivalence_plan_invalid")
    if (p.descriptor_sha256 != expected_descriptor_sha256 or
            type(expected_plan_sha256) is not str or p.plan_sha256 != expected_plan_sha256):
        raise EquivalencePlanRejected("equivalence_binding_mismatch")
    if columns.get(p.target_col) != "outcome":
        raise EquivalencePlanRejected("equivalence_undocumented_target")
    if set(p.tuple_cols) != set(d.approved_predictor_cols):
        raise EquivalencePlanRejected("equivalence_full_tuple_required")
    return p


@dataclass(frozen=True)
class EquivalenceFeatureScope:
    physical_feature_cols: tuple[str, ...]
    uses_all_tuple_columns: bool
    split_claim: _Scope = "unseen_full_predictor_tuples_only"


def describe_equivalence_feature_scope(plan, feature_cols, *, expected_plan_sha256) -> EquivalenceFeatureScope:
    """Check explicit PHYSICAL lineage against an already validated plan.

    Subsets may collapse distinct split tuples. Even if all fields are used,
    model parsing, encoding or preprocessing can collapse distinct spellings.
    The returned claim therefore never asserts disjoint model feature vectors.
    """
    p = _read(plan, EquivalencePlan, "equivalence_plan_invalid")
    if type(expected_plan_sha256) is not str or expected_plan_sha256 != p.plan_sha256:
        raise EquivalencePlanRejected("equivalence_binding_mismatch")
    try:
        fields = _tuple(feature_cols)
    except ValueError:
        raise EquivalencePlanRejected("equivalence_feature_out_of_scope") from None
    selected, full = set(fields), set(p.tuple_cols)
    if not selected <= full:
        raise EquivalencePlanRejected("equivalence_feature_out_of_scope")
    return EquivalenceFeatureScope(fields, selected == full)
