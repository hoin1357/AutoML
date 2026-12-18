"""Opt-in host seam for exact row-disjoint development measurements.

Unwired: no endpoint, authority implementation, storage, official evaluation,
selection, export or prediction service. Not a group/time validation contract.
"""
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Annotated, Literal, Protocol

import pandas as pd
from pydantic import ConfigDict, Field, model_validator

from harness.contracts.common import Contract, ID, SHA256, canonical_sha256
from harness.contracts.modeling import ObjectiveSpec

from . import kitchen
from ._referee_metrics import score_objective, validate_objective
from .candidates.bundle import source_sha256
from .runtime.common import SCREEN_FAST


_MAX_ROWS = 10_000
_MAX_SOURCE_BYTES = 64 * 1024
_COLUMN = Annotated[str, Field(min_length=1, max_length=200)]
_ORDINAL = Annotated[int, Field(ge=0, lt=_MAX_ROWS)]


class DevelopmentFold(Contract):
    model_config = ConfigDict(frozen=True)
    fold_id: ID
    train: tuple[_ORDINAL, ...] = Field(min_length=1, max_length=_MAX_ROWS)
    validation: tuple[_ORDINAL, ...] = Field(min_length=1, max_length=_MAX_ROWS)


class DevelopmentCVPlan(Contract):
    model_config = ConfigDict(frozen=True)
    project_id: ID
    build_sha256: SHA256
    generation: int = Field(ge=1)
    source_sha256: SHA256
    view_sha256: SHA256
    row_count: int = Field(ge=2, le=_MAX_ROWS)
    task: Literal["regression"]
    target: _COLUMN
    features: tuple[_COLUMN, ...] = Field(min_length=1, max_length=32)
    metric_id: Literal["mae", "rmse"]
    candidate_sha256s: tuple[SHA256, ...] = Field(min_length=1, max_length=4)
    folds: tuple[DevelopmentFold, ...] = Field(min_length=2, max_length=4)
    timeout_seconds: int = Field(ge=1, le=60)

    @model_validator(mode="after")
    def check_scope(self):
        if self.target in self.features or len(set(self.features)) != len(self.features):
            raise ValueError("development_columns_overlap")
        if len(set(self.candidate_sha256s)) != len(self.candidate_sha256s):
            raise ValueError("duplicate_development_candidate")
        if len({f.fold_id for f in self.folds}) != len(self.folds):
            raise ValueError("duplicate_development_fold_id")
        seen_validation = set()
        for fold in self.folds:
            tr, va = set(fold.train), set(fold.validation)
            if (len(tr) != len(fold.train) or len(va) != len(fold.validation)
                    or tr & va or seen_validation & va or max(tr | va) >= self.row_count):
                raise ValueError("invalid_development_fold_ordinals")
            seen_validation.update(va)
        return self

    def digest(self) -> str:
        return canonical_sha256({"contract": "development-cv-exact-plan-v1",
                                 "plan": self.model_dump(mode="json")})


NumericRows = tuple[tuple[int | float, ...], ...]


def development_view_sha256(columns: tuple[str, ...], rows: NumericRows) -> str:
    """Digest exact ordered feature + target values, including row order."""
    return canonical_sha256({"contract": "development-cv-exact-view-v1",
                             "columns": columns, "rows": rows})


@dataclass(frozen=True)
class ApprovedDevelopmentInput:
    proposal_sha256: str
    source_sha256: str
    view_purpose: Literal["development_only"]
    rows: NumericRows
    candidate_sources: tuple[str, ...]


class DevelopmentAuthority(Protocol):
    """Trusted host dependency; never instantiate or inject this from LLM/web inputs.

    Implementations must fail closed unless receipt is current, exact and authorized,
    atomically spend it before opening an admitted development-only snapshot, and
    return only the requested columns and candidates. Reject wrong origin/custody,
    including any protected rows, before returning data. No authority exists here.
    """

    def consume(self, receipt_id: str, *, proposal_sha256: str) -> ApprovedDevelopmentInput: ...


@dataclass(frozen=True)
class DevelopmentFoldMeasurement:
    candidate_sha256: str
    fold_id: str
    train_rows: int
    validation_rows: int
    metric_id: str
    value: float


@dataclass(frozen=True)
class DevelopmentEvidence:
    proposal_sha256: str
    observations: tuple[DevelopmentFoldMeasurement, ...]

    def digest(self) -> str:
        return canonical_sha256({"contract": "development-cv-measurements-v1",
                                 "evidence": asdict(self)})


def _valid_number(value):
    if type(value) is int:
        return -(2**53) <= value <= 2**53
    return type(value) is float and isfinite(value)


def execute_development_cv(plan: DevelopmentCVPlan, *, receipt_id: str,
                           authority: DevelopmentAuthority | None = None,
                           enabled: bool = False) -> DevelopmentEvidence:
    """Return only ordered per-fold values; any failure returns no evidence."""
    if enabled is not True or authority is None:
        raise PermissionError("development_cv_disabled")
    if (type(plan) is not DevelopmentCVPlan or type(receipt_id) is not str
            or not 1 <= len(receipt_id) <= 200):
        raise ValueError("invalid_development_request")
    # Never trust model_construct / model_copy(update=...) across the host boundary.
    validated = DevelopmentCVPlan.model_validate(plan.model_dump(mode="python"))
    proposal_sha256 = validated.digest()
    objective = validate_objective(validated.task, ObjectiveSpec(metric_id=validated.metric_id))
    approved = authority.consume(receipt_id, proposal_sha256=proposal_sha256)
    if (type(approved) is not ApprovedDevelopmentInput
            or approved.proposal_sha256 != proposal_sha256
            or approved.source_sha256 != validated.source_sha256
            or approved.view_purpose != "development_only"):
        raise PermissionError("development_receipt_mismatch")

    columns = (*validated.features, validated.target)
    if (type(approved.rows) is not tuple or len(approved.rows) != validated.row_count
            or any(type(row) is not tuple or len(row) != len(columns)
                   or any(not _valid_number(value) for value in row) for row in approved.rows)
            or development_view_sha256(columns, approved.rows) != validated.view_sha256):
        raise ValueError("development_view_mismatch")
    if (type(approved.candidate_sources) is not tuple
            or len(approved.candidate_sources) != len(validated.candidate_sha256s)):
        raise ValueError("development_candidate_mismatch")
    for digest, source in zip(validated.candidate_sha256s, approved.candidate_sources):
        if (type(source) is not str or not source or len(source) > _MAX_SOURCE_BYTES
                or len(source.encode("utf-8")) > _MAX_SOURCE_BYTES or source_sha256(source) != digest):
            raise ValueError("development_candidate_mismatch")
        kitchen.validate_candidate(source)

    frame = pd.DataFrame(approved.rows, columns=columns, dtype="float64")
    features = list(validated.features)
    observations = []
    for digest, source in zip(validated.candidate_sha256s, approved.candidate_sources):
        for fold in validated.folds:
            train = frame.iloc[list(fold.train)]
            validation = frame.iloc[list(fold.validation)]
            result = kitchen.run_candidate(source, train, validation[features], validated.target,
                                           {"task": validated.task}, timeout=validated.timeout_seconds,
                                           execution_profile=SCREEN_FAST)
            if (result.execution_profile != SCREEN_FAST or result.model_bytes != b""
                    or result.parity_max_error is not None
                    or result.predictions.shape != (len(validation),)):
                raise ValueError("invalid_development_worker_result")
            value = float(score_objective(validated.task, objective, validation[validated.target],
                                          result.predictions))
            if not isfinite(value):
                raise ValueError("invalid_development_metric")
            observations.append(DevelopmentFoldMeasurement(
                digest, fold.fold_id, len(train), len(validation), validated.metric_id, value))
    return DevelopmentEvidence(proposal_sha256, tuple(observations))
