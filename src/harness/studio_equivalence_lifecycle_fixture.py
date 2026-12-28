"""Opt-in invented-data ASGI lifecycle. Not mounted by native/operational Studio.

Bare start only; all roles, data/catalog, independent pins and deadlines are
host-provisioned. Only a completed, committed private fixture can answer a
new label-free prediction. Recovery requires the original host to supply the
separately retained completion pin. No reopening, refit, adjudication or
mid-run resume. The same-UID filesystem is trusted, not an external custodian.
"""
from hashlib import sha256
import math
import os
import re
import stat
from threading import Lock

from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningError
from harness.equivalence_fixture_authority import EquivalenceFixtureHostPins
from harness.equivalence_fixture_lifecycle_authority import LifecycleHostSession
from harness.equivalence_fixture_lifecycle_controller import run_equivalence_fixture_lifecycle
from harness.model_lab.app_equivalence_fixture_process import _open_private_dir
from harness.model_lab.app_equivalence_lifecycle_process import SyntheticEquivalenceLifecycleSession
from harness.model_lab.declarative_equivalence_fixture_frozen import (
    predict_fixture_frozen, read_fixture_frozen_manifest,
)
from harness.model_lab.declarative_dev import pre_design_capabilities, training_objectives
from harness.model_lab.declarative_frozen import MAX_ARTIFACT_BYTES
from harness.model_lab.declarative_limits import MAX_ROWS, validate_csv_bounds


PATH = "/fixture-api/synthetic-equivalence/lifecycle"
_FLAGS = dict(mode="synthetic_equivalence_lifecycle", fixture_only=True, synthetic_only=True,
              split_claim="unseen_full_predictor_tuples_only", official_evaluation=False,
              provider_verified=False, usage_accounting="unknown", counts_toward_100=False)
_NEW = ".equivalence-lifecycle-start-v1"
_BUNDLE = ".equivalence-lifecycle-completed-v1"
_MAGIC = b"SYNTHETIC-EQUIVALENCE-COMPLETED-1\n"
_MODEL_LIMIT = MAX_ARTIFACT_BYTES
_HEAD_LIMIT = 8192
_CSV_LIMIT = 64 * 1024
_ACTIVE = ("search", "freeze", "confirmation", "prefinal", "final")


def _check(ok):
    if not ok:
        raise ValueError("invalid_equivalence_lifecycle_fixture")


def _pin(x):
    return type(x) is str and re.fullmatch(r"[a-f0-9]{64}", x) is not None


def _sha(data):
    return sha256(data).hexdigest()


def _summary(raw):
    """Construct a closed, bounded HTTP/report DTO; never send controller internals."""
    _check(type(raw) is dict)
    if raw.get("status") == "deferred":
        _check(raw.get("stage") in ("search", "freeze", "prefinal"))
        return {"status": "deferred", "stage": raw["stage"]}
    _check(raw.get("status") == "completed" and raw.get("stage") == "final")
    ids = {k: raw[k] for k in ("metric_id", "rule_id", "estimator_id", "training_objective")}
    search = {k: raw["search"][k] for k in ("fold_count", "search_rows", "candidate_mean_score", "baseline_mean_score")}
    caps = pre_design_capabilities()
    _check(all(type(v) is str for v in ids.values()) and ids["estimator_id"] in ("hist_gbdt","linear_regularized")
           and any(ids["metric_id"] in metrics and ids["training_objective"] in training_objectives(task,ids["estimator_id"])
                   and ids["rule_id"] in caps["baseline_rule_ids_by_task"][task]
                   for task, metrics in caps["supported_metrics_by_task"].items()))
    fold_count, search_rows = search["fold_count"], search["search_rows"]
    bounds = caps["registered_search_folds"]
    _check(type(fold_count) is int and bounds["min"] <= fold_count <= bounds["max"]
           and type(search_rows) is int and fold_count <= search_rows <= MAX_ROWS
           and all(type(x) in (float,int) and math.isfinite(x)
                   for x in (search["candidate_mean_score"],search["baseline_mean_score"])))
    policy = raw["confirmation_policy"]
    _check(type(policy) is dict and set(policy) == {"direction", "pass_rule", "minimum_gain"})
    threshold = policy["minimum_gain"]
    _check(policy["direction"] in ("minimize", "maximize") and
           ((policy["pass_rule"] == "role_review" and threshold is None) or
            (policy["pass_rule"] == "gain_at_least" and type(threshold) in (int, float)
             and math.isfinite(threshold) and threshold >= 0)))
    held = {}
    for phase in ("confirmation", "final"):
        dto = {k: raw[phase][k] for k in ("row_count", "candidate_score", "baseline_score")}
        _check(type(dto["row_count"]) is int and 0 < dto["row_count"] <= MAX_ROWS and
               all(type(x) in (float, int) and math.isfinite(x)
                   for x in (dto["candidate_score"], dto["baseline_score"])))
        held[phase] = dto
    _check(search["search_rows"] + sum(dto["row_count"] for dto in held.values()) <= MAX_ROWS)
    return {"status": "completed", "stage": "final", **ids, "confirmation_policy": dict(policy), "search": search, **held}


def _create_file(directory, name, payload):
    # Exclusive even after a crash; never "repair" or overwrite a spent run.
    d = _open_private_dir(directory)
    try:
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=d)
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.fsync(d)
    finally:
        os.close(d)


def _commit(directory, host_pin, result):
    public = _summary(result.public_summary())
    model = result.artifact
    model_pin = result.artifact_sha256
    _check(public["status"] == "completed" and type(model) is bytes and 0 < len(model) <= _MODEL_LIMIT
           and _pin(model_pin) and _sha(model) == model_pin)
    read_fixture_frozen_manifest(model, model_pin)
    header = json_bytes({"host_pin": host_pin, "model_pin": model_pin, "summary": public})
    _check(0 < len(header) <= _HEAD_LIMIT)
    data = _MAGIC + len(header).to_bytes(4, "big") + header + model
    _create_file(directory, _BUNDLE, data)
    return _sha(data)


def _read_bundle(directory, host_pin, completion_pin):
    _check(_pin(host_pin) and _pin(completion_pin))
    d = _open_private_dir(directory)
    try:
        fd = os.open(_BUNDLE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=d)
        with os.fdopen(fd, "rb") as f:
            s = os.fstat(fd)
            _check(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and stat.S_IMODE(s.st_mode) == 0o600
                   and s.st_uid == os.geteuid() and len(_MAGIC)+4 < s.st_size <= len(_MAGIC)+4+_HEAD_LIMIT+_MODEL_LIMIT)
            data = f.read(s.st_size + 1)
            _check(len(data) == s.st_size and _sha(data) == completion_pin and data.startswith(_MAGIC))
    finally:
        os.close(d)
    offset = len(_MAGIC) + 4
    size = int.from_bytes(data[len(_MAGIC):offset], "big")
    _check(0 < size <= _HEAD_LIMIT and offset + size < len(data))
    head = _llm_json.loads(data[offset:offset+size])
    _check(type(head) is dict and set(head) == {"host_pin","model_pin","summary"} and head["host_pin"] == host_pin)
    public = _summary(head["summary"])
    _check(public["status"] == "completed" and public == head["summary"])
    model, model_pin = data[offset+size:], head["model_pin"]
    _check(len(model) <= _MODEL_LIMIT and _pin(model_pin) and _sha(model) == model_pin)
    return public, model, model_pin


def _reply(details, code=200, **additional):
    completed = details.get("status") == "completed"
    return JSONResponse({**_FLAGS, **details, "fixture_model_available": completed,
                         "model_storage_scope": "private_fixture_runtime_only",
                         **additional}, status_code=code, headers={"Cache-Control": "no-store"})


def _invalid(request):
    return bool(request.scope["query_string"] or "origin" in request.headers)


async def _read_bounded(request, limit):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise ValueError("size")
        data.extend(chunk)
    return bytes(data)


def _wire_readback(app, current, load):
    @app.get(PATH)
    def status():
        return _reply(current())

    @app.get(PATH + "/report")
    def report():
        if current()["status"] != "completed":
            return _reply({"status":"unavailable", "stage":"report"}, 409)
        try:
            summary, _, _ = load()
            return _reply(summary)
        except Exception:
            return _reply({"status":"blocked", "stage":"report"}, 409)

    def predict(raw):
        try:
            rows = validate_csv_bounds(raw, max_header_chars=1024)
            _check(0 < rows <= 64)
        except Exception:
            return _reply({"status":"invalid", "stage":"prediction"}, 400)
        try:
            _, model, model_pin = load()
        except Exception:
            return _reply({"status":"blocked", "stage":"prediction"}, 409)
        try:
            a = predict_fixture_frozen(model, model_pin, raw)
            _check(a.ndim in (1,2) and len(a) == rows and (a.ndim == 1 or 2 <= a.shape[1] <= 16))
            _check(all(math.isfinite(float(x)) for x in a.flat))
            return _reply({"status":"completed", "stage":"prediction"}, predictions=a.tolist())
        except Exception:
            return _reply({"status":"invalid", "stage":"prediction"}, 400)

    @app.post(PATH + "/predict")
    async def new_prediction(request: Request):
        if current()["status"] != "completed":
            return _reply({"status":"unavailable", "stage":"prediction"}, 409)
        if _invalid(request) or request.headers.get("content-type") != "text/csv":
            return _reply({"status":"invalid", "stage":"prediction"}, 400)
        try:
            raw = await _read_bounded(request, _CSV_LIMIT)
        except Exception:
            return _reply({"status":"invalid", "stage":"prediction"}, 400)
        return await run_in_threadpool(predict, raw)


def _app():
    return FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)


def create_synthetic_equivalence_lifecycle_readback_app(*, pins, expected_pins_sha256, private_fixture_dir,
                                                       expected_completion_sha256):
    """Recovery only: no authority, planner, source, score, or writable route."""
    _check(type(pins) is EquivalenceFixtureHostPins and pins.pins_sha256 == expected_pins_sha256)
    def load():
        return _read_bundle(private_fixture_dir, expected_pins_sha256, expected_completion_sha256)
    summary, model, pin = load()
    read_fixture_frozen_manifest(model, pin)
    app = _app()
    _wire_readback(app, lambda: summary.copy(), load)
    return app


def create_synthetic_equivalence_lifecycle_fixture_app(*, planning_session, pins, expected_pins_sha256,
        private_fixture_dir, planning_exchange, search_exchange, freeze_exchange, prefinal_exchange,
        retain_completion_pin):
    """All drivers and private pin handoff are explicit. HTTP never sets authority or roles."""
    _check(all(callable(f) for f in (planning_exchange, search_exchange, freeze_exchange, prefinal_exchange,
                                      retain_completion_pin)))
    host = LifecycleHostSession(pins=pins, expected_pins_sha256=expected_pins_sha256,
                                planning_session=planning_session, private_fixture_dir=private_fixture_dir)
    lock = Lock()
    state = {"status": "ready", "stage": "not_started"}
    completion = None
    app = _app()

    def current():
        with lock:
            return state.copy()

    def publish(**fields):
        with lock:
            state.clear()
            state.update(fields)

    def stopped():
        try:
            planning_session.check_live()
            return False
        except EquivalenceFixturePlanningError:
            return True

    def run():
        nonlocal completion
        stage = "admission"
        evaluator = None
        def progress(next_stage):
            nonlocal stage
            _check(next_stage in _ACTIVE)
            stage = next_stage
            publish(status="running", stage=stage)
        try:
            _create_file(private_fixture_dir, _NEW, b"")
            stage = "planning"
            publish(status="running", stage=stage)
            binding = planning_session.run(planning_exchange)
            stage = "source_intake"
            publish(status="running", stage=stage)
            permit = host.prepare_intake(expected_binding_sha256=binding.binding_sha256)
            evaluator = SyntheticEquivalenceLifecycleSession(intake_permit=permit, binding=binding,
                expected_binding_sha256=binding.binding_sha256, source=planning_session.source,
                expected_source_sha256=pins.source_sha256, private_fixture_dir=private_fixture_dir,
                deadline_monotonic=planning_session.deadline_monotonic, cancelled=stopped)
            release = evaluator.acquire()
            result = run_equivalence_fixture_lifecycle(host_session=host, planning_session=planning_session,
                evaluator_session=evaluator, release=release, search_exchange=search_exchange,
                freeze_exchange=freeze_exchange, prefinal_exchange=prefinal_exchange, on_stage=progress)
            summary = _summary(result.public_summary())
            if summary["status"] == "completed":
                stage = "report"
                publish(status="running", stage=stage)
                pin = _commit(private_fixture_dir, expected_pins_sha256, result)
                # Verify the saved bytes without consulting source or judge. Only
                # a private host callback may keep this independent readback pin.
                saved, _, _ = _read_bundle(private_fixture_dir, expected_pins_sha256, pin)
                _check(saved == summary)
                retain_completion_pin(pin)
                completion = pin
            publish(**summary)
            return _reply(current())
        except EquivalenceFixturePlanningError as exc:
            if stage == "planning" and exc.code == "equivalence_fixture_deferred":
                publish(status="deferred", stage=stage)
                return _reply(current())
        except Exception:
            pass  # No exception/raw values/pins or driver prose in HTTP.
        finally:
            if evaluator is not None:
                evaluator.close()
        publish(status="blocked", stage=stage)
        return _reply(current(), 409)

    _wire_readback(app, current, lambda: _read_bundle(private_fixture_dir, expected_pins_sha256, completion))

    @app.post(PATH)
    async def start(request: Request):
        if _invalid(request):
            return _reply(current(), 400)
        try:
            await _read_bounded(request, 0)
        except Exception:
            return _reply(current(), 400)
        with lock:
            fresh = state["status"] == "ready"
            if fresh:
                state.update(status="running", stage="admission")
        if not fresh:
            return _reply(current(), 409)
        return await run_in_threadpool(run)
    return app
