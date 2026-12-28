"""In-process synthetic fixture only. Not imported or mounted by native Studio.

The trusted fixture owner supplies the private synthetic file, its *independent*
pin, a live session and explicit role doubles. HTTP can start the preconfigured
experiment once and read a closed Search-only summary. It cannot submit plans,
model code, source locations, grants, or requests to confirm, freeze or score.
An intake attempt spends its fixed fixture directory, not a cross-directory or
operational source registry.
"""
from math import isfinite
from threading import Lock

from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from harness.broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningError
from harness.equivalence_fixture_authority import EquivalenceFixtureHostSession
from harness.equivalence_fixture_worker import run_equivalence_fixture_search
from harness.model_lab.app_equivalence_fixture_process import SyntheticEquivalenceFixtureSession
from harness.model_lab.declarative_dev import pre_design_capabilities, training_objectives


PATH = "/fixture-api/synthetic-equivalence/search"
_SCOPE = "unseen_full_predictor_tuples_only"
_FLAGS = {"mode": "synthetic_equivalence_search_only", "synthetic_only": True, "split_claim": _SCOPE,
          "official_evaluation": False, "provider_verified": False, "usage_accounting": "unknown",
          "saved_model": False, "counts_toward_100": False}


def _measurement(summary):
    """Whitelist output, including finite aggregate numbers and exact public names."""
    if (type(summary) is not dict or summary.get("fixture_only") is not True
            or summary.get("official_evaluation") is not False or summary.get("provider_verified") is not False
            or summary.get("usage_accounting") != "unknown" or summary.get("saved_model") is not False
            or summary.get("split_claim") != _SCOPE):
        raise ValueError("equivalence_fixture_summary_scope")
    if summary.get("status") == "fixture_research_deferred":
        return {"status": "deferred", "stage": "search"}
    if summary.get("status") != "fixture_search_measured":
        raise ValueError("equivalence_fixture_no_measurement")
    metric, estimator, rule, loss = (summary[k] for k in ("metric_id", "estimator_id", "rule_id", "training_objective"))
    caps = pre_design_capabilities()
    if (not all(type(x) is str for x in (metric, estimator, rule, loss))
            or estimator not in ("hist_gbdt", "linear_regularized")
            or not any(metric in metrics and loss in training_objectives(task,estimator) and rule in caps["baseline_rule_ids_by_task"][task]
                       for task, metrics in caps["supported_metrics_by_task"].items())):
        raise ValueError("equivalence_fixture_measurement_names")
    folds, rows = summary["fold_count"], summary["search_rows"]
    candidate, baseline = summary["candidate_mean_score"], summary["baseline_mean_score"]
    if (type(folds) is not int or not caps["registered_search_folds"]["min"] <= folds <= caps["registered_search_folds"]["max"]
            or type(rows) is not int or not folds <= rows <= caps["data_limits"]["max_rows"]
            or not all(type(x) in (int, float) and isfinite(x) for x in (candidate, baseline))):
        raise ValueError("equivalence_fixture_measurement_values")
    return {"status": "search_measured", "stage": "search", "metric_id": metric, "rule_id": rule,
            "estimator_id": estimator, "training_objective": loss, "fold_count": folds, "search_rows": rows,
            "candidate_mean_score": candidate, "baseline_mean_score": baseline}


def create_synthetic_equivalence_fixture_app(*, planning_session, pins, expected_pins_sha256,
                                             planning_exchange, search_exchange, private_fixture_dir):
    """Create an inert-by-default ASGI fixture; every authority/driver is host provisioned."""
    if not (callable(planning_exchange) and callable(search_exchange)):
        raise ValueError("equivalence_fixture_configuration")
    host = EquivalenceFixtureHostSession(pins=pins, expected_pins_sha256=expected_pins_sha256,
                                         planning_session=planning_session, private_fixture_dir=private_fixture_dir)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    lock = Lock()
    state = {"status": "ready", "stage": "not_started"}

    def view(code=200):
        with lock:
            public = {**_FLAGS, **state}
        return JSONResponse(public, status_code=code, headers={"Cache-Control": "no-store"})

    def publish(**details):
        with lock:
            state.clear()
            state.update(details)

    def stopped():
        try:
            planning_session.check_live()
            return False
        except EquivalenceFixturePlanningError:
            return True

    def run():
        stage = "planning"
        try:
            binding = planning_session.run(planning_exchange)
            stage = "source_intake"
            publish(status="running", stage=stage)
            permit = host.prepare_intake(expected_binding_sha256=binding.binding_sha256)
            evaluator = SyntheticEquivalenceFixtureSession(
                intake_permit=permit, binding=binding, expected_binding_sha256=binding.binding_sha256,
                source=planning_session.source, expected_source_sha256=pins.source_sha256,
                private_fixture_dir=private_fixture_dir, deadline_monotonic=planning_session.deadline_monotonic,
                cancelled=stopped)
            release = evaluator.acquire()
            stage = "search_registration"
            publish(status="running", stage=stage)
            authority = host.issue(evaluator_session=evaluator, release=release)
            stage = "search"
            publish(status="running", stage=stage)
            result = run_equivalence_fixture_search(host_session=host, planning_session=planning_session,
                evaluator_session=evaluator, authority=authority, release=release, exchange=search_exchange)
            measured = _measurement(result.public_summary())
            planning_session.check_live()
            publish(**measured)
            return view()
        except EquivalenceFixturePlanningError as exc:
            if stage == "planning" and exc.code == "equivalence_fixture_deferred":
                publish(status="deferred", stage=stage)
                return view()
        except Exception:
            pass  # no exception message, source body, response prose or private ID crosses HTTP
        publish(status="blocked", stage=stage)
        return view(409)

    @app.get(PATH)
    def status():
        return view()

    @app.post(PATH)
    async def start(request: Request):
        # Accept only a bare start signal, never user-supplied configuration.
        if request.scope["query_string"] or "origin" in request.headers:
            return view(400)
        async for chunk in request.stream():
            if chunk:
                return view(400)
        with lock:
            fresh = state["status"] == "ready"
            if fresh:
                state.update(status="running", stage="planning")
        if not fresh:
            return view(409)
        return await run_in_threadpool(run)

    return app
