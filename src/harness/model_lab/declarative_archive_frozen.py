"""Separate inert retrospective archive artifacts, fitted on frozen Search only.

The caller supplies one verified Search release, one actual measured candidate
or baseline and its independently committed LLM freeze decision binding. This
module never re-splits, chooses a candidate, opens paths, deserializes pickle,
reads Confirmation/final rows or scores them. Observation dates in the
admitted plan prove chronological separation, not information availability.
It reuses only the existing trusted numeric estimator and inert low-level tree/linear replay primitives;
the static recipe, model manifest and final-fit contract are not substituted.
"""
from dataclasses import asdict
import csv
from hashlib import sha256
import io
import math

import numpy as np

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from .components.estimators import make_standard_estimator
from .declarative_frozen import MAX_ARTIFACT_BYTES, _PARITY_TOLERANCE, _export, _predict, _validate_model
from .declarative_limits import MAX_ROWS, validate_csv_bounds
from .declarative_archive_contracts import ArchiveFrozenTrainingBinding, verify_archive_training_binding
from .declarative_temporal_method import TemporalResearchMethod
from .declarative_temporal_numeric import (
    BASELINES, read_temporal_xy, temporal_baseline_value, temporal_engine_digest,
    validate_temporal_model_experiment,
)
from .declarative_archive_numeric import (
    ARCHIVE_CLAIM_SCOPE, ArchiveMeasurementReceipt, ArchiveSearchRelease, validate_archive_search_release,
)
from .declarative_temporal_partition import parse_temporal_numeric
from .declarative_archive_plan import ArchiveChronologyPlan


_MODEL_SCHEMA="trusted-archive-numeric-model.v4"
_BASELINE_SCHEMA="trusted-archive-target-baseline.v4"
_MAX_BASELINE_BYTES=64*1024
_MODEL_FIELDS={"schema_version","claim_scope","binding","task","target_col","estimator_id","objective",
               "feature_cols","experiment","method","metric_id","seed","training_rows","model","parity_max_error"}
_BASELINE_FIELDS={"schema_version","claim_scope","binding","task","target_col","rule_id","method","metric_id","seed",
                  "training_rows","prediction"}


def _current_engine(binding):
    if (type(binding) is not ArchiveFrozenTrainingBinding or binding.study_mode!=ARCHIVE_CLAIM_SCOPE
            or binding.engine_sha256!=temporal_engine_digest()):
        raise ValueError("Archive artifact requires the exact pinned numeric engine.")
    binding.__post_init__()


def _fit_admission(release,plan,method,measurement,binding,kind):
    _current_engine(binding)
    if type(measurement) is not ArchiveMeasurementReceipt or measurement.measurement_kind!=kind:
        raise ValueError("Require an exact measured archive candidate or baseline.")
    measurement.__post_init__()
    plan,method=validate_archive_search_release(release,plan,method,
        expected_dev_receipt_sha256=binding.dev_receipt_sha256,
        expected_plan_sha256=binding.plan_sha256,expected_method_sha256=binding.method_sha256,
        expected_authority_sha256=binding.authority_sha256)
    receipt=release.dev_receipt
    # Independently verify actual measurement and source/method/training pins.
    # The trusted app/custody caller must independently authenticate the
    # common Search evidence and actual freeze-choice digest from the LLM's
    # recorded decision before granting this private binding.
    verify_archive_training_binding(binding,dev_receipt=receipt,plan=plan,
        expected_authority_sha256=measurement.authority_sha256,
        expected_method_sha256=measurement.method_sha256,
        expected_search_evidence_sha256=binding.search_evidence_sha256,
        expected_experiment_sha256=measurement.experiment_sha256,
        expected_measurement_sha256=measurement.measurement_sha256,
        expected_freeze_choice_sha256=binding.freeze_choice_sha256,
        expected_engine_sha256=temporal_engine_digest(),
        candidate_id=measurement.selection_id if kind=="model" else binding.candidate_id,
        baseline_id=measurement.selection_id if kind=="baseline" else binding.baseline_id,
        artifact_kind="candidate" if kind=="model" else "baseline")
    compared=("source_sha256","training_sha256","training_membership_sha256","training_rows",
              "plan_sha256","descriptor_sha256","role_evidence_sha256","dev_receipt_sha256",
              "authority_sha256","method_sha256","engine_sha256","experiment_sha256")
    if (any(getattr(measurement,field)!=getattr(binding,field) for field in compared)
            or measurement.metric_id!=method.metric_id or measurement.seed!=method.seed
            or len(measurement.fold_scores)!=len(receipt.folds)
            or any(s.fold_id!=fold.fold_id or s.training_rows!=fold.training.rows
                   or s.validation_rows!=fold.validation.rows for s,fold in zip(
                       measurement.fold_scores,receipt.folds,strict=True))):
        raise ValueError("Measured archive evidence differs from exact frozen Search.")
    if (method.comparison_rule_id is None)!=(binding.baseline_id is None):
        raise ValueError("Exact selected comparator must match the admitted archive method.")
    return plan,method,measurement.experiment


def _validate_common(payload,binding,kind):
    fields=_MODEL_FIELDS if kind=="candidate" else _BASELINE_FIELDS
    schema=_MODEL_SCHEMA if kind=="candidate" else _BASELINE_SCHEMA
    if (type(payload) is not dict or set(payload)!=fields or payload["schema_version"]!=schema
            or payload["claim_scope"]!=ARCHIVE_CLAIM_SCOPE
            or binding.artifact_kind!=kind or type(payload["binding"]) is not dict
            or canonical_sha256(payload["binding"])!=canonical_sha256(asdict(binding)) or payload["task"]!="regression"
            or type(payload["target_col"]) is not str or not payload["target_col"]
            or type(payload["training_rows"]) is not int or payload["training_rows"]!=binding.training_rows):
        raise ValueError("Invalid exact frozen archive artifact manifest.")
    try:
        method=TemporalResearchMethod.model_validate(payload["method"])
    except (ValueError,TypeError):
        raise ValueError("Invalid frozen archive research method.") from None
    if (canonical_sha256(payload["method"])!=canonical_sha256(method.model_dump(mode="json"))
            or method.method_sha256!=binding.method_sha256 or method.metric_id!=payload["metric_id"]
            or type(payload["seed"]) is not int or method.seed!=payload["seed"]
            or (method.comparison_rule_id is None)!=(binding.baseline_id is None)):
        raise ValueError("Archive artifact differs from its admitted method or comparator.")
    return method


def _validate_model_payload(payload,binding):
    method=_validate_common(payload,binding,"candidate")
    if (type(payload["feature_cols"]) is not list
            or canonical_sha256(payload["experiment"])!=binding.experiment_sha256
            or type(payload["parity_max_error"]) is not float or not math.isfinite(payload["parity_max_error"])
            or not 0<=payload["parity_max_error"]<=_PARITY_TOLERANCE):
        raise ValueError("Invalid exact archive model spec or replay parity evidence.")
    spec=validate_temporal_model_experiment(payload["experiment"],payload["feature_cols"],payload["target_col"])
    if (payload["feature_cols"]!=list(spec.features) or payload["estimator_id"]!=spec.estimator_id
            or payload["objective"]!=spec.objective):
        raise ValueError("Archive model manifest differs from measured model specification.")
    _validate_model(payload,outputs=1,features=len(spec.features))
    return payload


def _validate_baseline_payload(payload,binding):
    method=_validate_common(payload,binding,"baseline")
    if (type(payload["rule_id"]) is not str or payload["rule_id"] not in BASELINES
            or payload["rule_id"]!=method.comparison_rule_id
            or canonical_sha256({"rule_id":payload["rule_id"]})!=binding.experiment_sha256
            or type(payload["prediction"]) is not float or not math.isfinite(payload["prediction"])
            or abs(payload["prediction"])>1e12):
        raise ValueError("Invalid exact frozen archive target-only rule.")
    return payload


def fit_archive_frozen(release:ArchiveSearchRelease,plan:ArchiveChronologyPlan,method:TemporalResearchMethod,
                        measurement:ArchiveMeasurementReceipt,binding:ArchiveFrozenTrainingBinding) -> bytes:
    """Freeze exactly the selected measured numeric candidate on Search union."""
    plan,method,experiment=_fit_admission(release,plan,method,measurement,binding,"model")
    spec=validate_temporal_model_experiment(experiment,plan.feature_cols,plan.target_col)
    X,y=read_temporal_xy(release.frozen_search_csv,spec.features,plan.target_col,binding.training_rows)
    try:
        estimator=make_standard_estimator(spec.estimator_id,task="regression",objective=spec.objective,
                                          seed=method.seed,params=spec.params)
        estimator.fit(X,y)
        payload={"schema_version":_MODEL_SCHEMA,"claim_scope":ARCHIVE_CLAIM_SCOPE,"binding":asdict(binding),"task":"regression",
                 "target_col":plan.target_col,"estimator_id":spec.estimator_id,"objective":spec.objective,
                 "feature_cols":list(spec.features),"experiment":experiment,"method":method.model_dump(mode="json"),
                 "metric_id":method.metric_id,"seed":method.seed,"training_rows":len(y),
                 "model":_export(estimator,spec,"regression"),"parity_max_error":0.0}
        _validate_model_payload(payload,binding)
        # Replay parity from training-only deterministic probes. Never use
        # Confirmation or final values as an export or tuning diagnostic.
        probe=np.vstack((X[:128],X[-128:],X.min(axis=0),X.max(axis=0),(X.min(axis=0)+X.max(axis=0))/2))
        expected=estimator.predict(probe);replayed=_predict(payload,probe)
        if not np.allclose(expected,replayed,atol=_PARITY_TOLERANCE,rtol=_PARITY_TOLERANCE):
            raise ValueError("Archive numeric replay parity failed.")
        payload["parity_max_error"]=float((np.abs(expected-replayed)/np.maximum(1,np.abs(expected))).max())
        _validate_model_payload(payload,binding)
        artifact=json_bytes(payload)
        if not 0<len(artifact)<=MAX_ARTIFACT_BYTES:
            raise ValueError("Archive numeric artifact exceeds size bound.")
    except Exception:
        raise ValueError("Trusted archive frozen fit or numeric export failed.") from None
    _current_engine(binding)
    return artifact


def freeze_archive_baseline(release:ArchiveSearchRelease,plan:ArchiveChronologyPlan,method:TemporalResearchMethod,
                             measurement:ArchiveMeasurementReceipt,binding:ArchiveFrozenTrainingBinding) -> bytes:
    """Freeze only the selected measured target-only rule, with no feature fit."""
    plan,method,experiment=_fit_admission(release,plan,method,measurement,binding,"baseline")
    if (set(experiment)!={"rule_id"} or experiment["rule_id"]!=method.comparison_rule_id
            or experiment["rule_id"] not in BASELINES):
        raise ValueError("Require the selected admitted target-only baseline.")
    _,y=read_temporal_xy(release.frozen_search_csv,(),plan.target_col,binding.training_rows)
    value=temporal_baseline_value(experiment["rule_id"],y)
    payload={"schema_version":_BASELINE_SCHEMA,"claim_scope":ARCHIVE_CLAIM_SCOPE,"binding":asdict(binding),"task":"regression",
             "target_col":plan.target_col,"rule_id":experiment["rule_id"],"method":method.model_dump(mode="json"),
             "metric_id":method.metric_id,"seed":method.seed,"training_rows":len(y),"prediction":value}
    _validate_baseline_payload(payload,binding)
    data=json_bytes(payload)
    if not 0<len(data)<=_MAX_BASELINE_BYTES:
        raise ValueError("Archive baseline artifact exceeds size bound.")
    _current_engine(binding)
    return data


def _load(artifact,expected_sha256,binding,kind):
    _current_engine(binding)
    limit=MAX_ARTIFACT_BYTES if kind=="candidate" else _MAX_BASELINE_BYTES
    if (type(artifact) is not bytes or not 0<len(artifact)<=limit
            or type(expected_sha256) is not str or sha256(artifact).hexdigest()!=expected_sha256):
        raise ValueError("Archive artifact digest differs from the exact admitted snapshot.")
    try:
        payload=_llm_json.loads(artifact)
        return _validate_model_payload(payload,binding) if kind=="candidate" else _validate_baseline_payload(payload,binding)
    except (ValueError,TypeError,KeyError,OverflowError):
        raise ValueError("Invalid exact frozen archive artifact.") from None


def read_archive_frozen_manifest(artifact:bytes,expected_sha256:str,binding:ArchiveFrozenTrainingBinding) -> dict:
    """Private verified metadata without learned coefficients or any row values."""
    payload=_load(artifact,expected_sha256,binding,"candidate")
    return {key:payload[key] for key in ("schema_version","claim_scope","binding","task","target_col","estimator_id","objective",
                                         "feature_cols","metric_id","seed","training_rows","parity_max_error")}


def predict_archive_frozen(artifact:bytes,expected_sha256:str,binding:ArchiveFrozenTrainingBinding,
                            feature_csv:bytes) -> np.ndarray:
    """Replay the exact frozen model on ordered label-free feature bytes.

    This is retrospective same-period replay, not an as-of forecast. No
    feature-only CSV establishes prospective information availability.
    """
    payload=_load(artifact,expected_sha256,binding,"candidate")
    rows=validate_csv_bounds(feature_csv,max_header_chars=256)
    X=np.empty((rows,len(payload["feature_cols"])),dtype=float)
    try:
        with io.TextIOWrapper(io.BytesIO(feature_csv),encoding="utf-8-sig",newline="") as source:
            reader=csv.reader(source,strict=True)
            if next(reader)!=payload["feature_cols"]:
                raise ValueError("Prediction requires exactly the frozen ordered feature columns.")
            for i,row in enumerate(reader):
                X[i]=[parse_temporal_numeric(value) for value in row]
    except (ValueError,TypeError,OverflowError,UnicodeError,csv.Error):
        raise ValueError("Archive prediction requires exact ordered finite feature-only records.") from None
    return _predict(payload,X)


def read_archive_baseline_manifest(artifact:bytes,expected_sha256:str,binding:ArchiveFrozenTrainingBinding) -> dict:
    """Private verified model-free rule metadata including its actual constant."""
    payload=_load(artifact,expected_sha256,binding,"baseline")
    return {key:payload[key] for key in ("schema_version","claim_scope","binding","task","target_col","rule_id",
                                         "metric_id","seed","training_rows","prediction")}


def predict_archive_baseline(artifact:bytes,expected_sha256:str,binding:ArchiveFrozenTrainingBinding,row_count:int) -> np.ndarray:
    if type(row_count) is not int or not 0<row_count<=MAX_ROWS:
        raise ValueError("Archive baseline prediction requires a bounded row count only.")
    payload=_load(artifact,expected_sha256,binding,"baseline")
    return np.full(row_count,payload["prediction"],dtype=float)
