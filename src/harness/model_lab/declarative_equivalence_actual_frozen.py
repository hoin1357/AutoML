"""Native inert model pair for an exact, app-measured full-tuple Search release.

Fitting accepts only a Search projection and authenticated context copied by
the controller (no live transport, held rows, evaluator or file locator). An
artifact is not score authority. Both numeric components bind the same complete
source, original role decisions, measurement, policy, and engine. There is no
fixture envelope conversion, pickle load, estimator fallback, resplit or refit.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.equivalence_fixture_worker import _choice
from . import declarative_dev as dev
from ._referee_metrics import fit_baselines, predict_baselines, lower_is_better, score_objective, validate_objective
from .components.estimators import make_standard_estimator
# Pure, schema-independent CSV, shape and numeric validators. Never load, fit
# or translate a fixture artifact through the Stage-12 serializer.
from .declarative_equivalence_fixture_frozen import _rows, _names, _classes_ok, _baseline_value_ok
from .declarative_equivalence_nested import validate_equivalence_search_view
from .declarative_feature_transform import MAX_DENSE_CELLS, apply_transform_state, fit_transform_state, validate_transform_state
from .declarative_frozen import MAX_ARTIFACT_BYTES, _PARITY_TOLERANCE, _export, _predict, _validate_model
from .declarative_limits import MAX_COLS, MAX_FEATURES, MAX_ROWS

_PAIR = "equivalence-assessment-frozen-pair.v1"
_MODEL = "equivalence-assessment-model.v1"
_BASE = "equivalence-assessment-comparator.v1"
_SCOPE = "unseen_full_predictor_tuples_only"
PINS = ("binding_sha256", "source_binding_sha256", "descriptor_sha256", "outer_plan_sha256", "inner_plan_sha256",
        "outer_role_evidence_sha256", "inner_role_evidence_sha256", "outer_derivation_sha256", "search_projection_sha256",
        "search_sha256", "source_receipt_sha256", "normalized_body_sha256", "nested_receipt_sha256",
        "consultation_sha256", "ontology_sha256", "measurement_sha256", "selection_sha256", "choice_sha256",
        "engine_sha256")
_FIELDS = {*PINS, "split_claim", "task", "target_col", "tuple_cols", "feature_cols", "metric_id", "rule_id",
           "seed", "training_rows", "classes", "estimator_id", "confirmation_policy"}
_LAYOUT = {"original_header", "tuple_types", "measure_choice"}
_COMPONENTS = {"candidate", "baseline", "candidate_sha256", "baseline_sha256"}


def _check(ok):
    if not ok:
        raise ValueError("equivalence_actual_artifact_invalid")


def _pin(v):
    return type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v) is not None


def engine_sha256():
    """Hash actual on-disk app/relay/executor source and installed numeric versions."""
    from importlib.metadata import PackageNotFoundError, version
    from .referee import _engine_digest
    src = Path(__file__).resolve().parents[2]
    sources = {p.relative_to(src).as_posix(): sha256(p.read_bytes()) for p in sorted(src.rglob("*.py"))}
    versions = {}
    for name in ("threadpoolctl", "pydantic", "jsonschema"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return sha256(json_bytes(dict(schema="equivalence-app-build.v1", numerical=_engine_digest(),
                                  sources=sources, interpreter=sys.version, additional=versions)))


def check_policy(policy, metric):
    _check(type(policy) is dict and set(policy) == {"direction", "pass_rule", "minimum_gain"}
           and policy["direction"] == ("minimize" if lower_is_better(metric) else "maximize")
           and policy["pass_rule"] == "gain_at_least" and type(policy["minimum_gain"]) in (float,int)
           and 0 <= policy["minimum_gain"] <= sys.float_info.max)


def require_numeric(choice, profile):
    chosen = _choice(choice, profile)
    _check(chosen is not None)
    if any(t["kind"] != "numeric" for t in chosen[1].preprocessing["features"].values()):
        raise ValueError("equivalence_actual_numeric_features_required")
    return chosen


def _numeric(p):
    return dict(task=p["task"], estimator_id=p["estimator_id"], experiment=p["measure_choice"]["experiment"],
                model=p["candidate"]["model"])


# Versioned native artifact codecs share numeric arithmetic, not wire formats.
# A caller selects a codec BEFORE fitting/loading; never dynamically accept an
# embedded family tag or translate a legacy/fixture artifact.
_FMT = (_PAIR,_MODEL,_BASE,tuple(PINS))
def _fields(fmt):
    return _FIELDS | set(fmt[3])

def _context(p,fmt):
    return sha256(json_bytes({k:p[k] for k in _fields(fmt) | _LAYOUT}))


def _load(blob, expected, fmt=_FMT):
    pair_tag,model_tag,base_tag,pins=fmt
    try:
        _check(_pin(expected) and type(blob) is bytes and 0 < len(blob) <= MAX_ARTIFACT_BYTES and sha256(blob)==expected)
        p = _llm_json.loads(blob)
        _check(type(p) is dict and set(p)==_fields(fmt) | _LAYOUT | _COMPONENTS | {"schema_version"}
               and p["schema_version"]==pair_tag and json_bytes(p)==blob
               and all(_pin(p[k]) for k in (*pins,"candidate_sha256","baseline_sha256"))
               and p["engine_sha256"] == engine_sha256() and p["split_claim"]==_SCOPE)
        _check(_names(p["original_header"], MAX_COLS) and _names(p["tuple_cols"],MAX_FEATURES)
               and _names(p["feature_cols"],MAX_FEATURES)
               and set(p["feature_cols"]) <= set(p["tuple_cols"]) <= set(p["original_header"])
               and p["target_col"] in p["original_header"] and p["target_col"] not in p["tuple_cols"]
               and type(p["tuple_types"]) is dict and set(p["tuple_types"])==set(p["tuple_cols"])
               and all(v in ("number","integer","categorical","text","date","timestamp","boolean","unknown")
                       for v in p["tuple_types"].values()) and type(p["training_rows"]) is int
               and 1 <= p["training_rows"] <= MAX_ROWS and _classes_ok(p["task"],p["classes"]))
        choice = p["measure_choice"]
        _check(sha256(json_bytes(choice)) == p["choice_sha256"])
        profile = dict(task=p["task"],target_col=p["target_col"],approved_inputs=[
            dict(name=n,documented_type=p["tuple_types"][n]) for n in p["tuple_cols"]])
        scope,spec,metric,rule = require_numeric(choice,profile)
        _check(p["estimator_id"] == spec.estimator_id and p["feature_cols"] == list(spec.features)
               and p["metric_id"] == metric.metric_id and p["rule_id"] == rule and type(p["seed"]) is int
               and p["seed"] == scope.seed)
        check_policy(p["confirmation_policy"], p["metric_id"])
        c,b = p["candidate"],p["baseline"]
        context = _context(p,fmt)
        _check(type(c) is dict and set(c)=={"schema_version","context_sha256","transform_state","model","parity_max_error"}
               and c["schema_version"]==model_tag and type(c["parity_max_error"]) is float
               and 0 <= c["parity_max_error"] <= _PARITY_TOLERANCE and sha256(json_bytes(c))==p["candidate_sha256"]
               and type(b) is dict and set(b)=={"schema_version","context_sha256","rule_id","prediction"}
               and b["schema_version"]==base_tag and c["context_sha256"]==b["context_sha256"]==context
               and b["rule_id"]==rule and sha256(json_bytes(b))==p["baseline_sha256"]
               and _baseline_value_ok(scope.task,p["classes"],rule,b["prediction"]))
        width = validate_transform_state(c["transform_state"],expected_feature_cols=p["feature_cols"],
                                         expected_spec=spec.preprocessing)
        _check(width*p["training_rows"]<=MAX_DENSE_CELLS)
        _validate_model(_numeric(p), outputs=len(p["classes"]) if p["task"]=="multiclass" else 1, features=width)
        return p
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError, UnicodeError):
        raise ValueError("equivalence_actual_artifact_invalid") from None


def fit_actual_frozen(*, search_view, pins, profile, header, measure_choice, policy):
    """Fit the measured recipe on all Search observations, including duplicates."""
    return _fit_pair(_FMT, search_view,pins,profile,header,measure_choice,policy)

def _fit_pair(fmt, search_view,pins,profile,header,measure_choice,policy):
    pair_tag,model_tag,base_tag,expected_pins=fmt
    try:
        _check(type(pins) is dict and set(pins)==set(expected_pins) and all(_pin(v) for v in pins.values())
               and pins["engine_sha256"]==engine_sha256() and type(measure_choice) is bytes
               and sha256(measure_choice)==pins["choice_sha256"])
        view = validate_equivalence_search_view(search_view, expected_projection_sha256=pins["search_projection_sha256"])
        _check(all(pins[k]==getattr(view,k) for k in ("source_binding_sha256","descriptor_sha256","outer_plan_sha256",
                   "inner_plan_sha256","outer_derivation_sha256","inner_role_evidence_sha256","search_sha256")))
        choice = _llm_json.loads(measure_choice)
        _check(json_bytes(choice)==measure_choice)
        scope,spec,metric,rule = require_numeric(choice,profile)
        check_policy(policy,metric.metric_id)
        rows,truth = _rows(view.search_csv,header,spec.features,scope.task,scope.target_col)
        _check(len(truth)==profile["row_count"])
        classes = [] if scope.task=="regression" else sorted(set(truth))
        _check(_classes_ok(scope.task,classes))
        klass = {v:i for i,v in enumerate(classes)}
        y = np.array([klass[v] for v in truth] if classes else truth)
        state = fit_transform_state(spec.preprocessing,list(spec.features),scope.column_types,rows)
        X = apply_transform_state(state,rows)
        with threadpool_limits(limits=1):
            estimator = make_standard_estimator(spec.estimator_id,task=scope.task,objective=spec.objective,
                                                seed=scope.seed, params=spec.params)
            estimator.fit(X,y)
            _check(not classes or list(estimator.classes_)==list(range(len(classes))))
            numeric = dict(task=scope.task,estimator_id=spec.estimator_id,experiment=choice["experiment"],
                           model=_export(estimator,spec,scope.task))
            _validate_model(numeric,len(classes) if scope.task=="multiclass" else 1,X.shape[1])
            lo,hi = X.min(axis=0),X.max(axis=0)
            probes = np.vstack((X[:128],X[-128:],lo,hi,(lo+hi)/2))
            native = estimator.predict_proba(probes) if classes else estimator.predict(probes)
            if scope.task=="binary":
                native = native[:,1]
            replay = _predict(numeric,probes)
            _check(native.shape==replay.shape)
            error = float(np.max(np.abs(native-replay)/np.maximum(1,np.abs(native))))
            _check(error<=_PARITY_TOLERANCE)
        constant = fit_baselines(scope.task,pd.DataFrame({scope.target_col:truth}),scope.target_col,
                                 classes=tuple(classes))[rule]["prediction"]
        p = dict(schema_version=pair_tag,**pins,split_claim=_SCOPE,task=scope.task,target_col=scope.target_col,
                 tuple_cols=list(scope.column_types),tuple_types=scope.column_types,feature_cols=list(spec.features),
                 metric_id=metric.metric_id,rule_id=rule,seed=scope.seed,training_rows=len(rows),classes=classes,
                 estimator_id=spec.estimator_id,confirmation_policy=policy,original_header=header,measure_choice=choice)
        context = _context(p,fmt)
        model = dict(schema_version=model_tag,context_sha256=context,model=numeric["model"],transform_state=state,
                     parity_max_error=error)
        base = dict(schema_version=base_tag,context_sha256=context,rule_id=rule,
                    prediction=np.asarray(constant,dtype=float).tolist() if classes else float(constant))
        p.update(candidate=model,baseline=base,candidate_sha256=sha256(json_bytes(model)),baseline_sha256=sha256(json_bytes(base)))
        blob = json_bytes(p)
        _load(blob,sha256(blob),fmt)
        return blob
    except Exception:
        raise ValueError("equivalence_actual_artifact_fit_failed") from None


def read_actual_frozen_manifest(artifact, expected_sha256):
    return _manifest(_FMT,artifact,expected_sha256)

def _manifest(fmt,artifact,expected_sha256):
    p = _load(artifact,expected_sha256,fmt)
    return {k:p[k] for k in _fields(fmt) | {"schema_version","candidate_sha256","baseline_sha256"}} | {
        "training_objective": p["measure_choice"]["experiment"]["objective"]}


def _pred(p, rows):
    return _predict(_numeric(p),apply_transform_state(p["candidate"]["transform_state"],rows))


def predict_actual_frozen(artifact, expected_sha256, feature_csv):
    return _predict_pair(_FMT,artifact,expected_sha256,feature_csv)

def _predict_pair(fmt,artifact,expected_sha256,feature_csv):
    p = _load(artifact,expected_sha256,fmt)
    try:
        rows,_ = _rows(feature_csv,p["feature_cols"],p["feature_cols"],p["task"],None)
        return _pred(p,rows)
    except (csv.Error, TypeError, ValueError, IndexError, KeyError, OverflowError):
        raise ValueError("equivalence_actual_prediction_rejected") from None


def score_actual_frozen(artifact, expected_sha256, held_csv):
    """Evaluator arithmetic, called only after the evaluator's irreversible spend."""
    return _score_pair(_FMT,artifact,expected_sha256,held_csv)

def _score_pair(fmt,artifact,expected_sha256,held_csv):
    p = _load(artifact,expected_sha256,fmt)
    try:
        rows,truth = _rows(held_csv,p["original_header"],p["feature_cols"],p["task"],p["target_col"])
        classes = tuple(p["classes"])
        _check(not classes or set(truth)<=set(classes))
        model = _pred(p,rows)
        rule,value = p["rule_id"],p["baseline"]["prediction"]
        base = predict_baselines({rule:dict(task=p["task"],classes=classes,
            prediction=np.asarray(value) if classes else value)}, pd.DataFrame(index=range(len(rows))))[rule]
        obj = validate_objective(p["task"],{"metric_id":p["metric_id"]})
        scores = [float(score_objective(p["task"],obj,truth,v,classes=classes)) for v in (model,base)]
        _check(all(math.isfinite(v) for v in scores))
        return dict(candidate_score=scores[0],baseline_score=scores[1],rows=len(rows))
    except (csv.Error, TypeError, ValueError, IndexError, KeyError, OverflowError):
        raise ValueError("equivalence_actual_score_rejected") from None
