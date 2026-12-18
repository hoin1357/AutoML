"""Unwired observations-only grouped summaries over a host-approved exact plan."""
from __future__ import annotations

import csv
import io
from math import isfinite
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, model_validator

from ._artifact_io import json_bytes, sha256
from .contracts.common import Contract, SHA256, canonical_sha256
from .observed_association import (MAX_BYTES, MAX_COLUMNS, MAX_ROWS, MIN_GROUP_ROWS,
                                   PhysicalColumn, ReportObserved, _numeric)

MAX_BUCKETS = 256
MAX_MEASURE_CELLS = 500_000
Statistic = Literal["median", "iqr", "range"]


def _category(value):
    if value != value.strip() or not all(c.isalnum() or c in " _.-+" for c in value):
        raise ValueError("observed_group_domain_invalid")
    return value


DomainValue = Annotated[str, Field(min_length=1, max_length=48), AfterValidator(_category)]


class ObservedGroup(Contract):
    field: PhysicalColumn
    domain: list[DomainValue] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def distinct(self):
        if len(set(self.domain)) != len(self.domain):
            raise ValueError("observed_group_domain_duplicate")
        return self


class AggregateGroupedObserved(Contract):
    action: Literal["aggregate_grouped"]
    groups: list[ObservedGroup] = Field(min_length=1, max_length=3)
    measures: list[PhysicalColumn] = Field(min_length=1, max_length=6)
    statistics: list[Statistic] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def separate_fields(self):
        fields = [group.field for group in self.groups] + self.measures
        if len(set(fields)) != len(fields) or len(set(self.statistics)) != len(self.statistics):
            raise ValueError("observed_group_fields_not_distinct")
        if len(json_bytes(self.model_dump(mode="json"))) > 10_000:
            raise ValueError("observed_group_plan_size_limit")
        return self


class GroupedObservedAuthority(Contract, frozen=True):
    """Created only by the existing Studio approval executor after view verification."""
    scope: Literal["description_only"]
    project_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    claim_sha256: SHA256
    consent_sha256: SHA256
    view_sha256: SHA256
    plan_sha256: SHA256


def _quantile(sorted_values, fraction):
    index = (len(sorted_values) - 1) * fraction
    low = int(index)
    weight = index - low
    if not weight:
        return sorted_values[low]
    return sorted_values[low] * (1 - weight) + sorted_values[low + 1] * weight


def _stat(name, ordered):
    if name == "median":
        value = _quantile(ordered, 0.5)
    elif name == "iqr":
        value = _quantile(ordered, 0.75) - _quantile(ordered, 0.25)
    else:
        value = ordered[-1] - ordered[0]
    if not isfinite(value):
        raise ValueError("observed_group_statistic_not_finite")
    return value


def aggregate_grouped_observed(request, *, authority, project_id, view, check_limits):
    """Calculate exactly the selected metrics; no raw category text leaves the tool."""
    check_limits()
    if (type(request) is not AggregateGroupedObserved or type(authority) is not GroupedObservedAuthority
            or authority.project_id != project_id or authority.plan_sha256 !=
            canonical_sha256(request.model_dump(mode="json"))):
        raise PermissionError("observed_group_scope_not_authorized")
    if type(view) is not bytes or not 0 < len(view) <= MAX_BYTES:
        raise ValueError("observed_view_size_limit")
    if sha256(view) != authority.view_sha256:
        raise ValueError("observed_view_digest_mismatch")
    group_fields = [group.field for group in request.groups]
    encoders = [{text: index for index, text in enumerate(group.domain)} for group in request.groups]
    measure_count = len(request.measures)
    buckets = {}
    missing = [0] * measure_count
    invalid = [0] * measure_count
    used = [0] * measure_count
    total = missing_group = undeclared_group = cells = 0
    try:
        with io.TextIOWrapper(io.BytesIO(view), encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, ())
            if (not 0 < len(header) <= MAX_COLUMNS or len(set(header)) != len(header)
                    or not set(group_fields + request.measures) <= set(header)):
                raise ValueError("observed_view_schema_mismatch")
            group_indices = [header.index(field) for field in group_fields]
            measure_indices = [header.index(field) for field in request.measures]
            for total, row in enumerate(reader, 1):
                if total % 256 == 0:
                    check_limits()
                if total > MAX_ROWS:
                    raise ValueError("observed_view_row_limit")
                if len(row) != len(header):
                    raise ValueError("observed_view_invalid_record")
                group = [row[idx] for idx in group_indices]
                if "" in group:
                    missing_group += 1
                    continue
                key = tuple(domain.get(text) for domain, text in zip(encoders, group, strict=True))
                if None in key:
                    undeclared_group += 1
                    continue
                if key not in buckets:
                    if len(buckets) >= MAX_BUCKETS:
                        raise ValueError("observed_group_bucket_limit")
                    buckets[key] = [0, [[] for _ in request.measures], [0] * measure_count, [0] * measure_count]
                bucket = buckets[key]
                bucket[0] += 1
                for i, col in enumerate(measure_indices):
                    raw = row[col]
                    if raw == "":
                        missing[i] += 1
                        bucket[2][i] += 1
                        continue
                    numeric = _numeric(raw)
                    if numeric is None:
                        invalid[i] += 1
                        bucket[3][i] += 1
                        continue
                    cells += 1
                    if cells > MAX_MEASURE_CELLS:
                        raise ValueError("observed_group_measure_limit")
                    used[i] += 1
                    bucket[1][i].append(numeric)
    except (csv.Error, UnicodeError):
        raise ValueError("observed_view_invalid_record") from None
    if not total:
        raise ValueError("observed_view_empty")
    output = []
    for key, (rows, columns, bucket_missing, bucket_invalid) in sorted(buckets.items()):
        check_limits()
        if rows < MIN_GROUP_ROWS:
            continue
        stats = {}
        for i, (field, series) in enumerate(zip(request.measures, columns, strict=True)):
            counts = {"n": len(series), "missing": bucket_missing[i], "invalid": bucket_invalid[i]}
            if len(series) < MIN_GROUP_ROWS:
                stats[field] = {"status": "insufficient_support", **counts}
                continue
            series.sort()
            stats[field] = {"status": "measured", **counts,
                            "statistics": {name: _stat(name, series) for name in request.statistics}}
        output.append({"group_codes": list(key), "rows": rows, "measures": stats})
    evidence = {
        "kind": "observed_grouped_summary.v1", "descriptive_only": True,
        "official_evaluation": False, "prediction": False, "group_fields": group_fields,
        "plan_sha256": authority.plan_sha256,
        "group_codes_basis": "zero_based_indices_in_approved_domain_order",
        "statistics": request.statistics.copy(), "quantile_method": "linear_index_n_minus_one",
        "rows": total, "missing_group_rows": missing_group, "undeclared_group_rows": undeclared_group,
        "included_group_rows": total - missing_group - undeclared_group,
        "measure_counts": {field: {"valid": used[i], "missing": missing[i], "invalid": invalid[i]}
                           for i, field in enumerate(request.measures)},
        "buckets": output, "suppressed_buckets": len(buckets) - len(output),
    }
    check_limits()
    return {"evidence_id": canonical_sha256({"authority": authority.model_dump(mode="json"),
                                              "evidence": evidence}), **evidence}


def select_grouped_observed_evidence(request: ReportObserved, *, authority: GroupedObservedAuthority, records):
    """Return only the active host's bound facts; no rule, experiment or forecast."""
    result = []
    bound = authority.model_dump(mode="json")
    for ref in request.evidence_ids:
        record = records.get(ref)
        if type(record) is not dict or record.get("evidence_id") != ref:
            raise ValueError("observed_group_evidence_unavailable")
        facts = {key: value for key, value in record.items() if key != "evidence_id"}
        if (facts.get("kind") != "observed_grouped_summary.v1"
                or facts.get("plan_sha256") != authority.plan_sha256
                or canonical_sha256({"authority": bound, "evidence": facts}) != ref):
            raise ValueError("observed_group_evidence_unavailable")
        result.append(record)
    return result
