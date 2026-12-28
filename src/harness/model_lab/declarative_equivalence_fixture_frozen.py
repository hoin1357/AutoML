"""Inert paired model/baseline replay for the synthetic equivalence fixture only.

The original host, not this numeric module, authenticates the planning binding,
Search release, measured role response/evidence, later freeze decision, and
artifact digest. A matching digest is an identity, never an access grant.
Fit takes a physically Search-only view; only the evaluator calls the private
scoring primitive on its opened slice. No split, file locator, role invocation,
model choice, pickle, deployment or official score authorization is provided.
"""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.broker.equivalence_fixture_planning_transport import EquivalenceFixtureBinding
from harness.equivalence_fixture_worker import _choice
from . import declarative_dev as dev
from ._referee_metrics import fit_baselines, predict_baselines, score_objective, validate_objective
from .components.estimators import make_standard_estimator
from .declarative_equivalence_nested import validate_equivalence_search_view
from .declarative_equivalence_search_view import build_equivalence_search_profile
from .declarative_feature_transform import (
    MAX_DENSE_CELLS, _numeric_lexeme, apply_transform_state, fit_transform_state, validate_transform_state,
)
from .declarative_frozen import MAX_ARTIFACT_BYTES, _PARITY_TOLERANCE, _export, _predict, _validate_model
from .declarative_limits import MAX_COLS, MAX_FEATURES, MAX_ROWS, validate_csv_bounds


_SCHEMA = "synthetic-equivalence-frozen-pair.v1"
_CANDIDATE = "synthetic-equivalence-candidate.v1"
_BASELINE = "synthetic-equivalence-target-rule.v1"
_SCOPE = "unseen_full_predictor_tuples_only"
_PINS = (
    "binding_sha256", "source_binding_sha256", "descriptor_sha256", "outer_plan_sha256", "inner_plan_sha256",
    "outer_derivation_sha256", "outer_role_evidence_sha256", "inner_role_evidence_sha256", "search_projection_sha256",
    "search_sha256", "measurement_sha256", "selection_sha256", "choice_sha256", "engine_sha256",
)
_COMMON = {"schema_version", "fixture_only", "split_claim", *_PINS,
           "task", "target_col", "tuple_cols", "feature_cols", "metric_id", "rule_id", "seed", "training_rows",
           "classes", "estimator_id", "candidate_sha256", "baseline_sha256"}
_PRIVATE = {"original_header", "tuple_types", "measure_choice", "candidate", "baseline"}


def _check(condition):
    if not condition:
        raise ValueError("equivalence_fixture_frozen_invalid")


def _pin(value):
    _check(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None)


def _engine():
    # The stock engine pins this module, numeric primitives and dependency versions;
    # the explicit Stage-11 choice parser lives outside that module set.
    from .referee import _engine_digest
    worker = Path(__file__).resolve().parent.parent / "equivalence_fixture_worker.py"
    return sha256(json_bytes([_engine_digest(), sha256(worker.read_bytes())]))


def _names(values, limit):
    return (type(values) is list and 1 <= len(values) <= limit
            and all(type(x) is str and 0 < len(x) <= 256 and x.strip() for x in values)
            and len(set(values)) == len(values))


def _classes_ok(task, classes):
    if (type(classes) is not list or any(type(x) is not str or not x.strip() or len(x) > 1024 for x in classes)
            or classes != sorted(set(classes))):
        return False
    return (not classes if task == "regression" else len(classes) == 2 if task == "binary"
            else 3 <= len(classes) <= dev.MAX_CLASSES if task == "multiclass" else False)


def _rows(raw, header, features, task, target):
    """Bound and parse literal CSV records; retain only the explicitly used fields."""
    count = validate_csv_bounds(raw, max_header_chars=256)
    out, truth = [], []
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        _check(next(reader) == header)
        positions = [header.index(name) for name in features]
        label_pos = None if target is None else header.index(target)
        for record in reader:
            out.append(tuple(record[idx] for idx in positions))
            if label_pos is not None:
                value = record[label_pos]
                if task == "regression":
                    value = _numeric_lexeme(value)
                else:
                    _check(bool(value.strip()))
                truth.append(value)
    _check(len(out) == count)
    return out, truth


def _canonical_measure(raw, expected):
    _pin(expected)
    _check(type(raw) is bytes and 0 < len(raw) <= 65536 and sha256(raw) == expected)
    choice = _llm_json.loads(raw)
    _check(type(choice) is dict and raw == json_bytes(choice) and choice.get("action") == "measure")
    return choice


def _baseline_value_ok(task, classes, rule, value):
    if task == "regression":
        return type(value) is float and math.isfinite(value) and abs(value) <= 1e12
    if (type(value) is not list or len(value) != len(classes)
            or any(type(x) is not float or not math.isfinite(x) or not 0 <= x <= 1 for x in value)
            or not math.isclose(sum(value), 1, rel_tol=0, abs_tol=1e-12)):
        return False
    return (all(x in (0, 1) for x in value) if rule == "majority_class" else all(x > 0 for x in value))


def _pair_context(p):
    # Neither a learned coefficient vector nor a constant is a portable study
    # identity. Stamp BOTH inner components with the exact same study/decision,
    # original ordered physical schema, selected feature order and class order.
    return sha256(json_bytes({key: p[key] for key in
                              (_COMMON - {"candidate_sha256", "baseline_sha256"}) | {"original_header", "tuple_types"}}))


def _load(artifact, expected_sha256):
    """Validate every nested manifest, state, numeric tree, dimension and input order."""
    try:
        _pin(expected_sha256)
        _check(type(artifact) is bytes and 0 < len(artifact) <= MAX_ARTIFACT_BYTES and sha256(artifact) == expected_sha256)
        p = _llm_json.loads(artifact)
        _check(type(p) is dict and set(p) == _COMMON | _PRIVATE and p["schema_version"] == _SCHEMA
               and p["fixture_only"] is True and p["split_claim"] == _SCOPE and json_bytes(p) == artifact)
        for key in (*_PINS, "candidate_sha256", "baseline_sha256"):
            _pin(p[key])
        _check(p["engine_sha256"] == _engine() and _names(p["original_header"], MAX_COLS)
               and _names(p["tuple_cols"], MAX_FEATURES) and _names(p["feature_cols"], MAX_FEATURES)
               and set(p["feature_cols"]) <= set(p["tuple_cols"]) <= set(p["original_header"])
               and p["target_col"] in p["original_header"] and p["target_col"] not in p["tuple_cols"]
               and type(p["training_rows"]) is int and 1 <= p["training_rows"] <= MAX_ROWS
               and type(p["tuple_types"]) is dict and set(p["tuple_types"]) == set(p["tuple_cols"])
               and all(type(x) is str and 0 < len(x) <= 128 for x in p["tuple_types"].values())
               and _classes_ok(p["task"], p["classes"]))
        choice = _canonical_measure(json_bytes(p["measure_choice"]), p["choice_sha256"])
        profile = dict(task=p["task"], target_col=p["target_col"],
                       approved_inputs=[dict(name=n, documented_type=p["tuple_types"][n]) for n in p["tuple_cols"]])
        scope, spec, objective, rule = _choice(choice, profile)
        _check(p["estimator_id"] == spec.estimator_id and p["feature_cols"] == list(spec.features)
               and p["metric_id"] == objective.metric_id and type(p["seed"]) is int and p["seed"] == scope.seed
               and p["rule_id"] == rule)
        c, b = p["candidate"], p["baseline"]
        _check(type(c) is dict and set(c) == {"schema_version", "context_sha256", "transform_state", "model", "parity_max_error"}
               and c["schema_version"] == _CANDIDATE and sha256(json_bytes(c)) == p["candidate_sha256"]
               and type(c["parity_max_error"]) is float and 0 <= c["parity_max_error"] <= _PARITY_TOLERANCE
               and type(b) is dict and set(b) == {"schema_version", "context_sha256", "rule_id", "prediction"}
               and b["context_sha256"] == c["context_sha256"] == _pair_context(p)
               and b["schema_version"] == _BASELINE and b["rule_id"] == rule and sha256(json_bytes(b)) == p["baseline_sha256"]
               and _baseline_value_ok(scope.task, p["classes"], rule, b["prediction"]))
        width = validate_transform_state(c["transform_state"], expected_feature_cols=p["feature_cols"],
                                         expected_spec=spec.preprocessing)
        _check(width * p["training_rows"] <= MAX_DENSE_CELLS)
        _validate_model(_numeric_model(p), outputs=len(p["classes"]) if scope.task == "multiclass" else 1,
                        features=width)
        return p
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeError):
        raise ValueError("equivalence_fixture_frozen_invalid") from None


def _numeric_model(p):
    return dict(task=p["task"], estimator_id=p["estimator_id"], experiment=p["measure_choice"]["experiment"],
                model=p["candidate"]["model"])


def fit_fixture_frozen(*, search_view, expected_projection_sha256, planning_binding, profile, measure_choice: bytes,
                       expected_choice_sha256, measurement_sha256, selection_sha256) -> bytes:
    """One numeric fit on ALL original Search observations, including repeated tuples.

    Caller authenticates exact measured response/measurement + explicit role freeze
    before calling. No numeric code can turn a fabricated pin into a grant.
    """
    try:
        _pin(measurement_sha256)
        _pin(selection_sha256)
        choice = _canonical_measure(measure_choice, expected_choice_sha256)
        view = validate_equivalence_search_view(search_view, expected_projection_sha256=expected_projection_sha256)
        b = planning_binding
        _check(type(b) is EquivalenceFixtureBinding and b.inner_role_evidence_sha256 == view.inner_role_evidence_sha256)
        pub, plan = b.publisher_descriptor, b.outer_plan
        expected_profile = build_equivalence_search_profile(
            publisher_descriptor=pub, descriptor=b.descriptor, plan=plan, search_view=view,
            source_binding_sha256=b.source_binding_sha256, expected_descriptor_sha256=b.descriptor.descriptor_sha256,
            expected_plan_sha256=plan.plan_sha256, expected_inner_plan_sha256=b.inner_plan.plan_sha256,
            expected_projection_sha256=expected_projection_sha256)
        _check(type(profile) is dict and json_bytes(expected_profile) == json_bytes(profile))
        scope, spec, objective, rule = _choice(choice, expected_profile)
        header = [c.name for c in pub.columns]
        rows, labels = _rows(view.search_csv, header, spec.features, scope.task, scope.target_col)
        _check(len(rows) == expected_profile["row_count"])
        classes = [] if scope.task == "regression" else sorted(set(labels))
        _check(_classes_ok(scope.task, classes))
        class_id = {label: i for i, label in enumerate(classes)}
        y = np.asarray([class_id[v] for v in labels], dtype=int) if classes else np.asarray(labels, dtype=float)
        # No validation or Confirmation passed to fitting, parity or transform state.
        state = fit_transform_state(spec.preprocessing, list(spec.features), scope.column_types, rows)
        X = apply_transform_state(state, rows)
        with threadpool_limits(limits=1):
            model = make_standard_estimator(spec.estimator_id, task=scope.task, objective=spec.objective,
                                            seed=scope.seed, params=spec.params)
            model.fit(X, y)
            _check(not classes or list(model.classes_) == list(range(len(classes))))
            numeric = dict(task=scope.task, estimator_id=spec.estimator_id, experiment=choice["experiment"],
                           model=_export(model, spec, scope.task))
            _validate_model(numeric, len(classes) if scope.task == "multiclass" else 1, X.shape[1])
            lo, hi = X.min(axis=0), X.max(axis=0)
            probes = np.vstack((X[:128], X[-128:], lo, hi, (lo+hi)/2))
            native = model.predict(probes) if not classes else model.predict_proba(probes)
            if scope.task == "binary":
                native = native[:, 1]
            replay = _predict(numeric, probes)
            error = float(np.max(np.abs(native-replay)/np.maximum(1, np.abs(native))))
            _check(native.shape == replay.shape and error <= _PARITY_TOLERANCE)
        rule_state = fit_baselines(scope.task, pd.DataFrame({scope.target_col: labels}), scope.target_col,
                                   classes=tuple(classes))[rule]
        constant = rule_state["prediction"]
        baseline = dict(schema_version=_BASELINE, rule_id=rule,
                        prediction=np.asarray(constant, dtype=float).tolist() if classes else float(constant))
        candidate = dict(schema_version=_CANDIDATE, model=numeric["model"], transform_state=state, parity_max_error=error)
        p = dict(schema_version=_SCHEMA, fixture_only=True, split_claim=_SCOPE, binding_sha256=b.binding_sha256,
                 source_binding_sha256=view.source_binding_sha256, descriptor_sha256=view.descriptor_sha256,
                 outer_plan_sha256=view.outer_plan_sha256, inner_plan_sha256=view.inner_plan_sha256,
                 outer_role_evidence_sha256=b.outer_role_evidence_sha256, inner_role_evidence_sha256=view.inner_role_evidence_sha256,
                 outer_derivation_sha256=view.outer_derivation_sha256, search_projection_sha256=expected_projection_sha256,
                 search_sha256=view.search_sha256, measurement_sha256=measurement_sha256, selection_sha256=selection_sha256,
                 choice_sha256=expected_choice_sha256, engine_sha256=_engine(), measure_choice=choice, seed=scope.seed,
                 training_rows=len(labels), task=scope.task, target_col=scope.target_col, tuple_cols=list(plan.tuple_cols),
                 tuple_types=scope.column_types, feature_cols=list(spec.features), metric_id=objective.metric_id, rule_id=rule,
                 estimator_id=spec.estimator_id, classes=classes, original_header=header)
        context = _pair_context(p)
        candidate["context_sha256"] = baseline["context_sha256"] = context
        p.update(candidate=candidate, baseline=baseline, candidate_sha256=sha256(json_bytes(candidate)),
                 baseline_sha256=sha256(json_bytes(baseline)))
        artifact = json_bytes(p)
        _load(artifact, sha256(artifact))
        return artifact
    except Exception:
        raise ValueError("equivalence_fixture_frozen_fit_failed") from None


def read_fixture_frozen_manifest(artifact: bytes, expected_sha256: str) -> dict:
    """Private metadata, not a public/role projection. Never return learned state or Search rows."""
    p = _load(artifact, expected_sha256)
    return {key: p[key] for key in _COMMON} | {"training_objective": p["measure_choice"]["experiment"]["objective"]}


def _candidate_prediction(p, rows):
    return _predict(_numeric_model(p), apply_transform_state(p["candidate"]["transform_state"], rows))


def predict_fixture_frozen(artifact: bytes, expected_sha256: str, feature_csv: bytes) -> np.ndarray:
    """Strictly feature-only ordered CSV, with no refit, abstention repair or header rewriting."""
    p = _load(artifact, expected_sha256)
    try:
        rows, _ = _rows(feature_csv, p["feature_cols"], p["feature_cols"], p["task"], None)
        return _candidate_prediction(p, rows)
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeError, csv.Error):
        raise ValueError("equivalence_fixture_frozen_prediction_rejected") from None


def score_fixture_frozen(artifact: bytes, expected_sha256: str, held_csv: bytes) -> dict:
    """Evaluator-private arithmetic only; caller owns one-shot open/spend/identity of the held bytes."""
    p = _load(artifact, expected_sha256)
    try:
        rows, truth = _rows(held_csv, p["original_header"], p["feature_cols"], p["task"], p["target_col"])
        classes = tuple(p["classes"])
        _check(not classes or set(truth) <= set(classes))
        estimates = _candidate_prediction(p, rows)  # no labels here
        value, rule = p["baseline"]["prediction"], p["rule_id"]
        rule_state = dict(task=p["task"], classes=classes, prediction=np.asarray(value) if classes else value)
        reference = predict_baselines({rule: rule_state}, pd.DataFrame(index=range(len(rows))))[rule]
        obj = validate_objective(p["task"], {"metric_id": p["metric_id"]})
        model_score, rule_score = (score_objective(p["task"], obj, truth, pred, classes=classes)
                                   for pred in (estimates, reference))
        _check(all(type(value) in (float, int) and math.isfinite(value) for value in (model_score, rule_score)))
        return dict(rows=len(rows), candidate_score=float(model_score), baseline_score=float(rule_score))
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeError, csv.Error):
        raise ValueError("equivalence_fixture_frozen_scoring_rejected") from None
