"""Inactive host-only scorer for one explicit publisher development partition.

No source opener, production route, executable grants, official reservation, model
storage, candidate selection or ranking. A separate trusted host must verify the
source ancestry and authenticate the execution receipt before invoking this seam.
"""
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Annotated, Callable, Literal

import pandas as pd
from pydantic import Field

from harness.contracts.common import Contract, ID, SHA256, canonical_sha256
from harness.contracts.modeling import ObjectiveSpec
from harness.studio_predefined_development_plan import PredefinedPlan, PredefinedPlanningAdmission

from . import kitchen
from ._referee_metrics import score_objective, validate_objective
from .candidates.bundle import source_sha256
from .runtime.common import SCREEN_FAST


class FixedDevelopmentCandidates(Contract, frozen=True):
    """Exact later role choice; no default candidate or timeout."""
    candidate_choice_sha256: SHA256
    candidate_sha256s: tuple[SHA256, ...] = Field(min_length=1, max_length=4)
    timeout_seconds: Annotated[int, Field(ge=1, le=60)]


Row = tuple[int | float | str, ...]


@dataclass(frozen=True)
class FixedDevelopmentInputs:
    execution_sha256: str
    source_sha256: str
    cohort: Literal["publisher_defined_development_only"]
    train_ordinals: tuple[int, ...]
    validation_ordinals: tuple[int, ...]
    train_rows: tuple[Row, ...]
    validation_rows: tuple[Row, ...]
    candidate_sources: tuple[str, ...]


@dataclass(frozen=True)
class FixedDevelopmentExecutionCapability:
    # External authority owns a fresh execution grant, distinct from admitted
    # metadata or any LLM response. consume must atomically spend once before opening.
    active_verified_execution: Callable[[str], bool]
    consume_verified_execution: Callable[[str], FixedDevelopmentInputs]


@dataclass(frozen=True)
class DevelopmentClassificationMeasurement:
    candidate_sha256: str
    layout: str
    objective_metric_id: str
    train_rows: int
    validation_rows: int
    value: float


def membership_digest(train, validation):
    return canonical_sha256({"contract": "ordered-public-development-membership-v1",
                             "train": train, "validation": validation})


def view_digest(columns, ordinals, rows):
    return canonical_sha256({"contract": "exact-public-development-view-v1", "columns": columns,
                             "ordinals": ordinals, "rows": rows})


def _require(ok, reason):
    if not ok:
        raise PermissionError(reason)


def _number(value):
    return (type(value) is int and -(2**53) <= value <= 2**53) or (type(value) is float and isfinite(value))


def execute_fixed_development_multiclass(admission, proposal, candidates, capability, *, enabled=False):
    """Return only ordered measurements; raw rows, labels, models and vectors never escape."""
    _require(enabled is True and type(admission) is PredefinedPlanningAdmission and type(proposal) is dict
             and type(candidates) is FixedDevelopmentCandidates
             and type(capability) is FixedDevelopmentExecutionCapability, "fixed_development_disabled")
    admitted = PredefinedPlanningAdmission.model_validate_json(admission.model_dump_json())
    cands = FixedDevelopmentCandidates.model_validate_json(candidates.model_dump_json())
    admission_digest = canonical_sha256(admitted.model_dump(mode="json"))
    proposal_digest = canonical_sha256({k:v for k,v in proposal.items() if k!="proposal_sha256"})
    _require(proposal.get("status")=="proposed" and proposal.get("execution_authority") is False
             and proposal.get("evaluation_scope")=="publisher_defined_development_only"
             and proposal.get("proposal_sha256")==proposal_digest
             and proposal.get("admission_sha256")==admission_digest
             and proposal.get("intake_pins_sha256")==admitted.intake_pins_sha256
             and proposal.get("first_intent_sha256")==admitted.first_intent_sha256,
             "fixed_development_proposal_mismatch")
    plan = PredefinedPlan.model_validate(proposal.get("plan"))
    _require(plan.task=="multiclass"
             and (plan.target, plan.task) in {(item.column,item.task) for item in admitted.targets}
             and set(plan.features)<=set(admitted.inputs) and len(plan.features)==len(set(plan.features))
             and len(set(cands.candidate_sha256s))==len(cands.candidate_sha256s)
             and len(cands.candidate_sha256s)*cands.timeout_seconds<=120, "fixed_development_plan_unavailable")
    layout = next((item for item in admitted.layouts if item.option==plan.option),None)
    _require(layout is not None and layout.source_rows<=50_000,"fixed_development_layout_unavailable")
    objective = validate_objective("multiclass",ObjectiveSpec(metric_id=plan.objective_metric_id))
    execution = canonical_sha256({"contract":"fixed-public-development-multiclass-execution-v1",
        "admission_sha256":admission_digest, "proposal_sha256":proposal_digest,
        "source_sha256":admitted.source_sha256, "layout":layout.model_dump(mode="json"),
        "candidates":cands.model_dump(mode="json")})
    deadline = monotonic() + len(cands.candidate_sha256s)*cands.timeout_seconds

    def current():
        _require(monotonic()<deadline and capability.active_verified_execution(execution) is True,
                 "fixed_development_execution_unavailable")
        return deadline

    current()
    data = capability.consume_verified_execution(execution)
    current()
    _require(type(data) is FixedDevelopmentInputs and data.execution_sha256==execution
             and data.source_sha256==admitted.source_sha256 and data.cohort=="publisher_defined_development_only",
             "fixed_development_input_not_authorized")
    train_ids, val_ids = data.train_ordinals, data.validation_ordinals
    _require(type(train_ids) is type(val_ids) is tuple and len(train_ids)==layout.train_rows
             and len(val_ids)==layout.validation_rows
             and all(type(item) is int and 0<=item<layout.source_rows for item in (*train_ids,*val_ids))
             and len(set(train_ids)|set(val_ids))==layout.source_rows
             and membership_digest(train_ids,val_ids)==layout.membership_sha256,
             "fixed_development_membership_mismatch")
    # Independently pinned full *admitted* development view, in stable custody
    # order, before any role chooses a feature subset or column order. Verify
    # the same private source without forcing a candidate to use every field.
    columns=(*admitted.inputs,*(item.column for item in admitted.targets))
    n_features=len(admitted.inputs)
    for ordinals, rows, approved in ((train_ids,data.train_rows,layout.training_view_sha256),
                                     (val_ids,data.validation_rows,layout.validation_view_sha256)):
        _require(type(rows) is tuple and len(rows)==len(ordinals) and all(
            type(row) is tuple and len(row)==len(columns) and all(_number(v) for v in row[:n_features])
            and all(type(v) is int and _number(v) or type(v) is str and 0<len(v)<=120
                    for v in row[n_features:]) for row in rows)
                 and view_digest(columns,ordinals,rows)==approved,"fixed_development_view_mismatch")
    selected=[*plan.features,plan.target]
    train=pd.DataFrame(data.train_rows,columns=columns)[selected]
    validation=pd.DataFrame(data.validation_rows,columns=columns)[selected]
    classes=set(train[plan.target])
    _require(3<=len(classes)<=128 and len({type(label) for label in classes})==1
             and set(validation[plan.target])==classes,"fixed_development_class_support_mismatch")
    ordered=tuple(sorted(classes))  # Training only; never used to infer a method or expose a class value to the role.
    sources=data.candidate_sources
    _require(type(sources) is tuple and len(sources)==len(cands.candidate_sha256s),"fixed_development_sources_mismatch")
    for pin, source in zip(cands.candidate_sha256s,sources,strict=True):
        _require(type(source) is str and 0<len(source.encode("utf-8"))<=64*1024
                 and source_sha256(source)==pin,"fixed_development_sources_mismatch")
        kitchen.validate_candidate(source)

    measured=[]
    with kitchen.worker_deadline(current):
        for pin, source in zip(cands.candidate_sha256s,sources,strict=True):
            current()
            prediction=kitchen.run_candidate(source,train,validation[plan.features],plan.target,
                {"task":"multiclass","classes":list(ordered)},timeout=cands.timeout_seconds,execution_profile=SCREEN_FAST)
            _require(prediction.execution_profile==SCREEN_FAST and prediction.model_bytes==b""
                and prediction.parity_max_error is None and prediction.predictions.shape==(len(validation),len(ordered)),
                "fixed_development_prediction_shape")
            score=float(score_objective("multiclass",objective,validation[plan.target],prediction.predictions,
                                        classes=ordered))
            _require(isfinite(score),"fixed_development_measurement_invalid")
            measured.append(DevelopmentClassificationMeasurement(pin,layout.option,plan.objective_metric_id,
                                                                   len(train),len(validation),score))
        current()
    return {"evaluation_scope":"publisher_defined_development_only","official_evaluation":False,
            "model_exported":False,"proposal_sha256":proposal_digest,"observations":tuple(measured)}
