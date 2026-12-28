"""Explicit regression training losses through Studio, with invented rows only.

The scripted model role is an integration-test double. The real app creates
its requests, fits and scores models, owns both judges and serves predictions.
The test uses only fresh test ledgers; it is not a provider or a real study.
"""
import csv
import io
import json
import math
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from harness import studio
from harness.combined_admission_runtime import CombinedAdmissionRuntime
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_frozen import read_frozen_manifest
from harness.model_lab.app_evaluator_process import load_committed_app_evaluation
from harness.studio_assessment_publication import AssessmentPublication
import test_studio_combined_fixture_e2e as fixtures


pytestmark = pytest.mark.local_contract
_TRANSFORM = {"version": "static-feature-transform.v1", "features": {
    "x": {"kind": "numeric", "missing_tokens": [], "impute": "reject", "constant": None}}}
_MODELS = [
    pytest.param("linear_regularized", {"alpha": .01}, False, id="linear-numeric"),
    pytest.param("hist_gbdt", {"max_iter": 45, "max_depth": 3, "min_samples_leaf": 5}, True,
                 id="hist-explicit-transform"),
]


def _card(previous, transformed, group):
    card, outer = previous(group)
    # A line plus *positive* contamination, not a performance acceptance
    # target. No tuning with confirmation/final outcomes and no required
    # ordering of the MSE/MAE/baseline measurements.
    body = "".join(f"{fixtures._UNIQUE_ID+i},{i},{2*i+3+(150 if i%9==3 else 0)}\n"
                   for i in range(240)).encode()
    planning = replace(card.planning, feature_transform_version=_TRANSFORM["version"]) if transformed else card.planning
    return replace(card, fixture_bytes=body, planning=planning), outer


def _script(previous, estimator, params, transformed, evidence, req, history, group, mismatch):
    name = req["schema_name"]
    packet = json.loads(req["messages"][1][1])
    schema = json.loads(req["schema_json"])
    if name == evidence["search_schema"]:
        assert "DeclarativeFinalChoice" not in history
        assert packet["registered_metric"] == {"metric_id": "mae", "minimize": True}
        tool = packet["tool_capabilities"]
        assert set(tool["training_objectives"]) == {"mse", "mae"}
        advertised = next(x for x in tool["estimators"] if x["estimator_id"] == estimator)
        assert set(params) <= advertised["parameters_by_objective"]["mae"].keys()
        assert "constant_median" in tool["comparison_rule_ids"]
        spec = {"estimator_id": estimator, "feature_cols": ["x"], "params": params,
                **({"preprocessing": _TRANSFORM} if transformed else {})}
        sequence = []
        if not transformed:
            # This is a valid wire *shape* but max_iter is a Ridge option, not
            # an allowed median-regression option. It must never become MSE or
            # be silently retried with the parameter dropped.
            sequence.append(("screen_candidate", dict(spec, objective="mae", params={"max_iter": 5})))
        sequence.extend([
            ("submit_candidate", dict(spec, objective="mse")),
            ("screen_candidate", dict(spec, objective="mae")),
            ("measure_baseline", {"rule_id": "constant_median"}),
            ("finish_search_for_assessment", None)])
        turn = history.count(name)
        if turn == len(sequence)-1:
            items = packet["declarative_measurements"]
            failed = [r for r in items if r["evaluation_status"] == "failed"]
            assert len(failed) == (0 if transformed else 1)
            for row in failed:
                assert row["error_code"] == "declarative_experiment_rejected" and "measurement" not in row
            completed = [r for r in items if r["evaluation_status"] == "completed"]
            assert len(completed) == 3
            assert len({(r["measurement"]["search_rows"], r["measurement"]["fold_count"],
                         r["measurement"]["metric_id"]) for r in completed}) == 1
            for r in completed:
                assert r["measurement"]["metric_id"] == "mae"
                if r["action"] == "measure_baseline":
                    assert r["experiment"] == {"rule_id": "constant_median"}
                else:
                    assert r["measurement"]["training_objective"] == r["experiment"]["objective"]
        action, experiment = sequence[turn]
        ans = dict(action=action, experiment=json.dumps(experiment) if experiment else None,
                   reason=None if experiment else "Finish this synthetic comparison.", recommended_bundle_id=None,
                   missing_signals=None)
    elif name == "DeclarativeFreezeChoice":
        assert packet["confirmation_performed"] is False and packet["official_evaluation"] is False
        rows = packet["models"]
        assert len(rows) == 2 and all(r["estimator_id"] == estimator and r["parameters"] == params for r in rows)
        by_loss = {r["training_objective"]: r for r in rows}
        assert set(by_loss) == {"mse", "mae"}
        assert len(packet["measured_comparison"]) == 1
        (baseline,) = packet["measured_comparison"]
        assert packet["comparison_rule_id"] == baseline["rule_id"] == "constant_median"
        assert all(r["metric_id"] == "mae" for r in [*rows, baseline])
        evidence["scores"] = {**{k: r["mean_score"] for k,r in by_loss.items()},
                              "constant_median": baseline["mean_score"]}
        assert all(math.isfinite(s) for s in evidence["scores"].values())
        # Distinguishable fits are expected on this particular asymmetric
        # fixture; neither objective is required to *win*.
        assert by_loss["mse"]["mean_score"] != pytest.approx(by_loss["mae"]["mean_score"])
        evidence.update(candidate=by_loss["mae"]["experiment_id"], baseline=baseline["experiment_id"])
        ans = dict(action="freeze_for_confirmation", candidate_id=evidence["candidate"],
                   baseline_id=evidence["baseline"], reason="Exercise this explicitly measured median fit.")
    elif name == "DeclarativeFinalChoice":
        assert packet["candidate_id"] == evidence["candidate"] and packet["baseline_id"] == evidence["baseline"]
        assert packet["confirmation_passed"] is True and packet["official_evaluation_performed"] is False
        ans = dict(action="evaluate_frozen", candidate_id=evidence["candidate"], baseline_id=evidence["baseline"],
                   reason="Evaluate that exact confirmed fit once.")
    else:
        return previous(req, history, group, mismatch)
    assert Draft202012Validator(schema).is_valid(ans)
    return ans


@pytest.mark.parametrize("estimator,params,transformed", _MODELS)
def test_explicit_training_loss_registered_comparator_frozen_reuse(tmp_path, monkeypatch, record_property,
                                                                   estimator, params, transformed):
    pytest.importorskip("cryptography")
    orig_card, orig_role = fixtures._invented_card, fixtures._worker_script
    evidence = {"search_schema": "DeclarativeTransformedAssessmentSearchTurn" if transformed
                else "DeclarativeAssessmentSearchTurn"}
    monkeypatch.setattr(fixtures, "_invented_card", lambda group=False: _card(orig_card, transformed, group))
    monkeypatch.setattr(fixtures, "_worker_script",
                        lambda *args: _script(orig_role, estimator, params, transformed, evidence, *args))
    app, runtime, registry, intake, conf, final, card, outer, root, predictions = fixtures._host(tmp_path)
    session = dict(base_url=fixtures.ORIGIN, headers={"X-Studio": "1"})
    new = b"x\n70.5\n134.25\n"
    with TestClient(app, **session) as c:
        aid, route, body = fixtures._start(c, card)
        admission, seen = fixtures._prebody(c, aid, root, card, [outer])
        assert admission["status"] == "started" and len(seen) == 1, admission
        pid = admission["project_id"]
        path = "/api/projects/" + pid
        project = tmp_path/"projects"/pid
        dev_ids = {r["row_id"] for r in csv.DictReader(io.StringIO((project/"input.csv").read_text()))}
        all_ids = {r[0] for r in csv.reader(io.StringIO(card.fixture_bytes.decode()))}
        final_ids = all_ids-dev_ids
        assert final_ids and dev_ids and dev_ids < all_ids
        view, history, answers = fixtures._worker(c, path, project, held_ids=final_ids)
        assert view.get("assessment_verified") and view.get("report"), (view, history)
        assert view["fixture_only"] and not view["official_evaluation"] and answers == [1, 2]
        assert history.count("DeclarativeFreezeChoice") == history.count("DeclarativeFinalChoice") == 1
        record_property("registered_search_mae", json.dumps(evidence["scores"], sort_keys=True))
        result = view["assessment_result"]
        assert result["rows"] == len(final_ids) and result["metric_id"] == "mae"
        assert result["baseline_rule_id"] == "constant_median" and view["assessment_prediction_available"]
        evaldir = runtime.publication_directory(pid)
        committed = load_committed_app_evaluation(evaldir, registry, pid)
        manifest = committed["manifest"]
        model = read_frozen_manifest(committed["model_bytes"], manifest.model_sha256, manifest.binding)
        experiment = json.loads(committed["model_bytes"])["experiment"]
        assert (manifest.candidate_id, manifest.baseline_id) == (evidence["candidate"], evidence["baseline"])
        assert canonical_sha256(experiment) == manifest.binding.experiment_sha256
        assert experiment["params"] == params and model["feature_cols"] == ["x"]
        assert model["estimator_id"] == estimator and model["objective"] == experiment["objective"] == "mae"
        assert model["training_rows"] == committed["partition"]["training_rows"] < len(dev_ids)
        assert model["training_rows"] + committed["confirmation"]["rows"] == len(dev_ids)
        for record in ("confirmation", "final"):
            assert committed[record]["model_sha256"] == manifest.model_sha256
            assert committed[record]["baseline_sha256"] == manifest.baseline_sha256
        assert c.get(path+"/files/template").content == b"x\n"
        report = c.get(path+"/files/report")
        assert report.is_success and all(ident not in report.text for ident in final_ids)
        assert "학습 손실" in report.text and "절대오차 (mae)" in report.text and "평가 지표" in report.text
        got = c.post(path+"/predict", files={"file": ("new.csv", new, "text/csv")})
        assert got.is_success and got.json()["rows"] == 2, got.text
        pred_id = got.json()["id"]
        output = c.get(path+"/files/"+pred_id).content
        parsed = list(csv.DictReader(io.StringIO(output.decode("utf-8-sig"))))
        assert len(parsed) == 2 and all(math.isfinite(float(row["numeric_value"])) for row in parsed)
        assert json.loads((predictions/pid/(pred_id+".json")).read_bytes())["prediction"]["model_sha256"] == manifest.model_sha256
        committed_receipt = (evaldir/"final.json").read_bytes()
        assert fixtures._rows(intake, "intakes") == fixtures._rows(conf) == fixtures._rows(final) == 1

    # Fresh app, same previously committed test stores, held source unavailable.
    (evaldir/"source.sealed").rename(evaldir/"held-fixture-offline")
    reopened = CombinedAdmissionRuntime(root, registry, sources=(card,), root=fixtures.ROOT)
    publication = AssessmentPublication(registry, reopened.publication_directory, predictions)
    restart = studio.create_app(tmp_path/"projects", fixtures.ORIGIN, "launch-code", root=fixtures.ROOT,
                                assessment_registry=registry, combined_admission=reopened, assessment_publication=publication)
    with TestClient(restart, **session) as c:
        assert c.post("/api/session", headers={"X-Launch": "launch-code"}).is_success
        assert c.get(path).json()["assessment_verified"] and c.get(path+"/files/report").is_success
        assert c.get(path+"/files/"+pred_id).content == output
        got = c.post(path+"/predict", files={"file": ("repeat.csv", new, "text/csv")})
        assert got.is_success and c.get(path+"/files/"+got.json()["id"]).content == output
        assert c.post(path+"/retry", json={}).status_code == 409
        assert c.post(path+"/resume", json={}).status_code == 409
        assert c.post(route, json=body).status_code == 409
        assert (evaldir/"final.json").read_bytes() == committed_receipt
        assert fixtures._rows(intake, "intakes") == fixtures._rows(conf) == fixtures._rows(final) == 1
