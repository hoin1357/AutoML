"""Inactive receive-only preflight for a versioned point-in-time source.

No catalog inference, network, file opens, model access, or attachment. An
authorized caller still owns source and publication evidence verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, ValidationError, model_validator

from ..contracts.common import Contract, SHA256, canonical_json, canonical_sha256
from ..observed_association import PhysicalColumn


class JoinPair(Contract, frozen=True):
    left: PhysicalColumn
    right: PhysicalColumn


class ExactAsOfIntent(Contract, frozen=True):
    # The host binds this to the exact approved dataset/version before any source load.
    source_identity_sha256: SHA256
    origin_column: PhysicalColumn
    effective_day: JoinPair
    publication_column: PhysicalColumn
    receipt_column: PhysicalColumn | None
    join_keys: tuple[JoinPair, ...] = Field(min_length=1, max_length=32)
    features: tuple[PhysicalColumn, ...] = Field(min_length=1, max_length=100)
    cutoff_policy: Literal["strictly_before", "at_or_before"]
    availability_basis: Literal["known_in_advance", "after_close"]
    effective_timezone: str = Field(min_length=1, max_length=120)

    @model_validator(mode="after")
    def exact_shape(self):
        left, right = [x.left for x in self.join_keys], [x.right for x in self.join_keys]
        clock = {self.publication_column, self.receipt_column} - {None}
        folded_clock = {x.casefold() for x in clock}
        folded_fields = {x.casefold() for x in (*right, *self.features)}
        if (len(set(map(str.casefold, left))) != len(left) or len(folded_fields) != len(right) + len(self.features)
                or self.effective_day not in self.join_keys or len(clock) != len(folded_clock)
                or (self.receipt_column is not None and self.receipt_column == self.publication_column)
                or folded_fields & folded_clock):
            raise ValueError("ambiguous_point_in_time_binding")
        return self


class VerifiedTimeEvidence(Contract, frozen=True):
    """Result from a trusted offline verifier, never from a role or user payload.

    Must connect publisher/documented time meaning (not a header lookalike),
    decision cutoff semantics, and auth for this exact source + plan.
    """
    source_identity_sha256: SHA256
    intent_sha256: SHA256
    publication_evidence_sha256: SHA256
    approved_scope_sha256: SHA256


@dataclass(frozen=True)
class AsOfIntentGap:
    reason_code: str


@dataclass(frozen=True)
class PreparedAsOfIntent:
    """Private normalized plan; not proof any data has been loaded or verified."""
    intent_json: bytes
    evidence_json: bytes
    strict_before: bool


def prepare_explicit_asof(intent, *, verify_time_evidence):
    """Validate declarations before any I/O; verify only previously bound metadata.

    The callback must check trusted existing evidence and authorization, not
    discover a source or establish a clock by name. Unknown evidence fails closed.
    """
    if type(intent) is not ExactAsOfIntent:
        return AsOfIntentGap("exact_point_in_time_plan_required")
    try:
        # Revalidate model_construct/model_copy and recursive records.
        intent = ExactAsOfIntent.model_validate_json(intent.model_dump_json())
        ZoneInfo(intent.effective_timezone)
    except (ValidationError, ValueError, ZoneInfoNotFoundError):
        return AsOfIntentGap("invalid_point_in_time_plan")
    plan = intent.model_dump(mode="json")
    digest = canonical_sha256(plan)
    if not callable(verify_time_evidence):
        return AsOfIntentGap("point_in_time_evidence_unavailable")
    try:
        evidence = verify_time_evidence(intent, digest)
    except (KeyError, OSError, TypeError, ValueError):
        return AsOfIntentGap("point_in_time_evidence_unavailable")
    if type(evidence) is not VerifiedTimeEvidence:
        return AsOfIntentGap("point_in_time_evidence_unavailable")
    try:
        evidence = VerifiedTimeEvidence.model_validate_json(evidence.model_dump_json())
    except (ValidationError, ValueError):
        return AsOfIntentGap("point_in_time_evidence_unavailable")
    if (evidence.intent_sha256 != digest or evidence.source_identity_sha256 != intent.source_identity_sha256):
        return AsOfIntentGap("point_in_time_evidence_mismatch")
    return PreparedAsOfIntent(canonical_json(plan), canonical_json(evidence.model_dump(mode="json")),
                              strict_before=intent.cutoff_policy == "strictly_before")
