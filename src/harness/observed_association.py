"""Unwired, bounded descriptive computation for a host-verified view only.

The caller must check the durable source claim and consent; this module never
creates one, discovers a file, or gives a descriptive view evaluation rights.
"""
from __future__ import annotations

import csv
from datetime import date, datetime, timezone
import io
from math import isfinite
import re
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, TypeAdapter, model_validator

from ._artifact_io import sha256
from .broker.capabilities import _column_name, reserved_identifier
from .contracts.common import Contract, ISODate, SHA256, canonical_sha256

MAX_BYTES = 16_000_000
MAX_ROWS = 250_000
MAX_COLUMNS = 256
MIN_GROUP_ROWS = 5
_PROJECT = re.compile(r"[0-9a-f]{32}")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-9]{2})")
ClockBasis = Literal["date", "utc", "recorded_offset"]
CalendarPart = Literal["month", "iso_weekday", "hour"]


def _physical(value: str) -> str:
    if value != value.strip() or reserved_identifier(value) or _column_name(value) != value:
        raise ValueError("observed_column_not_permitted")
    return value


PhysicalColumn = Annotated[str, Field(min_length=1, max_length=180), AfterValidator(_physical)]


class AggregateObserved(Contract):
    action: Literal["aggregate"]
    clock: PhysicalColumn
    measure: PhysicalColumn
    start: ISODate
    end: ISODate
    basis: ClockBasis
    group_by: CalendarPart
    statistic: Literal["count", "mean"]

    @model_validator(mode="after")
    def check_scope(self):
        if self.start >= self.end or self.clock == self.measure:
            raise ValueError("observed_invalid_scope")
        if self.basis == "date" and self.group_by == "hour":
            raise ValueError("observed_hour_requires_timestamp")
        return self


class ReportObserved(Contract):
    action: Literal["report"]
    evidence_ids: list[SHA256] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def unique_refs(self):
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("observed_duplicate_evidence")
        return self


class HoldObserved(Contract):
    action: Literal["hold"]
    reason: str = Field(min_length=1, max_length=500)


ObservedAssociationTurn = Annotated[AggregateObserved | ReportObserved | HoldObserved, Field(discriminator="action")]
OBSERVED_ASSOCIATION_TURN = TypeAdapter(ObservedAssociationTurn)


class ObservedViewAuthority(Contract, frozen=True):
    """Host-only value, created after verification of a persisted source claim."""
    scope: Literal["description_only"]
    project_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    claim_sha256: SHA256
    consent_sha256: SHA256
    view_sha256: SHA256
    clock: PhysicalColumn
    measure: PhysicalColumn
    start: ISODate
    end: ISODate
    basis: ClockBasis

    @model_validator(mode="after")
    def check_scope(self):
        if self.start >= self.end or self.clock == self.measure:
            raise ValueError("observed_invalid_scope")
        return self


def _clock(value, basis):
    try:
        if basis == "date":
            d = date.fromisoformat(value)
            return d if d.isoformat() == value else None
        if not _TIMESTAMP.fullmatch(value) or value.endswith("-00:00"):
            return None
        instant = datetime.fromisoformat(value)
        return instant.astimezone(timezone.utc) if basis == "utc" else instant
    except (ValueError, OverflowError):
        return None


def _numeric(value):
    if len(value) > 48 or not _NUMBER.fullmatch(value):
        return None
    numeric = float(value)
    return numeric if isfinite(numeric) else None


def aggregate_observed(request: AggregateObserved, *, authority: ObservedViewAuthority,
                       project_id: str, view: bytes, check_limits):
    """Verify one immutable approved view and compute only the requested table."""
    check_limits()
    if (type(request) is not AggregateObserved or type(authority) is not ObservedViewAuthority
            or authority.project_id != project_id or not _PROJECT.fullmatch(project_id)
            or (request.clock, request.measure, request.basis, request.start, request.end) !=
               (authority.clock, authority.measure, authority.basis, authority.start, authority.end)):
        raise ValueError("observed_scope_not_authorized")
    if type(view) is not bytes or not 0 < len(view) <= MAX_BYTES:
        raise ValueError("observed_view_size_limit")
    if sha256(view) != authority.view_sha256:
        raise ValueError("observed_view_digest_mismatch")
    start, end = date.fromisoformat(request.start), date.fromisoformat(request.end)
    groups = {}
    total = bad_clock = outside = bad_value = 0
    try:
        with io.TextIOWrapper(io.BytesIO(view), encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, ())
            if (not 0 < len(header) <= MAX_COLUMNS or len(set(header)) != len(header)
                    or request.clock not in header or request.measure not in header):
                raise ValueError("observed_view_schema_mismatch")
            clock_i, measure_i = header.index(request.clock), header.index(request.measure)
            for total, row in enumerate(reader, 1):
                if total % 256 == 0:
                    check_limits()
                if total > MAX_ROWS:
                    raise ValueError("observed_view_row_limit")
                if len(row) != len(header):
                    raise ValueError("observed_view_invalid_record")
                stamp = _clock(row[clock_i], request.basis)
                if stamp is None:
                    bad_clock += 1
                    continue
                day = stamp.date() if isinstance(stamp, datetime) else stamp
                if not start <= day < end:
                    outside += 1
                    continue
                value = _numeric(row[measure_i])
                if value is None:
                    bad_value += 1
                    continue
                key = (day.month if request.group_by == "month" else
                       day.isoweekday() if request.group_by == "iso_weekday" else stamp.hour)
                n, average = groups.get(key, (0, 0.))
                n += 1
                if request.statistic == "mean":
                    average = average * ((n - 1) / n) + value / n
                    if not isfinite(average):
                        raise ValueError("observed_metric_not_finite")
                groups[key] = (n, average)
    except (csv.Error, UnicodeError):
        raise ValueError("observed_view_invalid_record") from None
    if total == 0:
        raise ValueError("observed_view_empty")
    buckets = [{"bucket": key, "n": n, "value": n if request.statistic == "count" else average}
               for key, (n, average) in sorted(groups.items()) if n >= MIN_GROUP_ROWS]
    evidence = {
        "kind": "observed_association.v1", "descriptive_only": True, "official_evaluation": False,
        "prediction": False, "request": request.model_dump(mode="json"), "rows": total,
        "invalid_clock_rows": bad_clock, "outside_period_rows": outside, "invalid_measure_rows": bad_value,
        "eligible_rows": total - bad_clock - outside - bad_value, "buckets": buckets,
        "suppressed_buckets": len(groups) - len(buckets),
    }
    check_limits()
    return {"evidence_id": canonical_sha256({"authority": authority.model_dump(mode="json"),
                                              "evidence": evidence}), **evidence}

def select_observed_evidence(request: ReportObserved, *, authority: ObservedViewAuthority, records):
    """Select only verified facts from the active run's host-owned records."""
    selected = []
    for identifier in request.evidence_ids:
        if identifier not in records:
            raise ValueError("observed_evidence_unavailable")
        record = records[identifier]
        if record.get("evidence_id") != identifier:
            raise ValueError("observed_evidence_unavailable")
        facts = {key: value for key, value in record.items() if key != "evidence_id"}
        if (facts.get("kind") != "observed_association.v1"
                or canonical_sha256({"authority": authority.model_dump(mode="json"), "evidence": facts})
                != identifier):
            raise ValueError("observed_evidence_unavailable")
        selected.append(record)
    return selected
