"""Authenticated HTTP → stock isolated model fit → Search-only app report.

Test-only role/customer fixtures; not a provider/Dot, dataset or official score.
Never run model source from outside the reviewed repository fixture.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import studio_composite_probe as fixture_http

ROOT = fixture_http.ROOT
PROVIDER = "synthetic-stock-guarded-search-qa"
fixture_http.PROBE = Path(__file__).resolve()
fixture_http.PROVIDER = PROVIDER
GOAL = "점검할 대기열을 정하고 싶어요."
QA_NAME = "Synthetic stock guarded Search QA"
BACKEND = "windows_guarded" if sys.platform == "win32" else "linux_bwrap"
EXPECTED_ORDER = (
    "ontology_preview", "consultation", "consultation", "ontology", "split_designer",
    "ontology_search_eda", "ontology_search_eda", "model_design", "model_design",
)


def load(path):
    return json.loads(path.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def worker(folder):
    from harness import studio_lifecycle, studio_worker
    from harness.broker.transport import TransportResult
    from harness.model_lab.runtime.backend import select_backend

    sys.path.insert(0, str(ROOT / "tests/local"))
    from test_step5_run_pipeline import (
        CANDIDATE, _customer_offer, _ontology_response, _split_response, eda_turn,
    )
    from test_studio_worker import _preview

    top = fixture_http.workpath()
    assert folder.is_dir() and folder.parent == top / "projects"
    settings = json.load(sys.stdin)
    assert settings["provider"] == PROVIDER and "key" not in settings
    studio_lifecycle.check_worker(folder, settings["generation"])
    meta = load(folder / "meta.json")
    assert meta["name"] == QA_NAME and meta["message"] == GOAL
    assert meta["search_only"] is True and meta["public_research"] is False
    assert select_backend() == BACKEND

    offer = _customer_offer("customer-2")
    offer["payload"].update(proposed_grain="item and day", excluded_inputs=[])
    for field in ("critical_slices", "error_asymmetry"):
        offer["payload"]["decision_terms"].pop(field)
    split = _split_response()
    split["holdout_start"] = "2025-03-06"
    responses = {
        "consultation": [
            {"action": "ask_questions", "payload": {"source_turn_ids": ["customer-1"],
                                                    "questions": ["아침에 품목을 몇 개 점검하시나요?"],
                                                    "open_questions": []}},
            offer,
        ],
        "ontology": [_ontology_response()],
        "split_designer": [split],
        "ontology_search_eda": [eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish")],
    }

    class FixtureRole:
        live = False

        def __init__(self):
            self.order = []

        def run_spec(self):
            return dict(provider=PROVIDER, model="test-only-fixture", provider_verified=False)

        def send(self, ctx):
            # Never respond to roles used for independent evaluation or deployment.
            ordinal = len(self.order)
            assert ordinal < len(EXPECTED_ORDER) and ctx.role == EXPECTED_ORDER[ordinal], "unexpected QA role"
            i = self.order.count(ctx.role)
            self.order.append(ctx.role)
            with (folder / "qa-role-sequence.txt").open("a", encoding="ascii") as log:
                log.write(ctx.role + "\n")
            if ctx.role == "ontology_preview":
                return replace(_preview(), input_tokens=None, output_tokens=None)
            # Do not persist or export role request/reply bodies.
            facts = json.loads(ctx.messages[1][1])
            assert "sealed-item" not in ctx.messages[1][1], "non-Search rows reached the fixture role"
            if ctx.role == "model_design":
                schema = json.loads(ctx.schema_json)
                if i == 0:
                    assert facts["runtime_limits"]["backend_name"] == BACKEND, "wrong backend in model context"
                    readiness = facts["libraries"]["installed"]
                    if "sklearn" not in readiness:
                        (folder / "qa-guard-unavailable").touch()
                        return TransportResult("unavailable")
                    response = {"action": "submit_candidate", "source_code": CANDIDATE}
                else:
                    leader = facts["decision_focus"]["current_leader"]
                    assert leader and leader["search_qualified"] is True, "fixed candidate did not qualify in real Search"
                    response = {"action": "stop_and_promote", "recommended_bundle_id": leader["bundle_id"],
                                "reason": "Synthetic fixture: stop after the only qualified Search candidate."}
                if "execution_contract_id" in schema.get("required", []):
                    response["execution_contract_id"] = facts["execution_contract"]["contract_id"]
                return TransportResult("completed", json.dumps(dict.fromkeys(schema["properties"]) | response))
            return TransportResult("completed", json.dumps(responses[ctx.role][i]).replace("events", "input"))

    # The sole worker seam for test role replies (server fixture only launches a subprocess).
    # No change to candidate assembly, policy, referee, kitchen request/worker or report code.
    studio_worker._transport = lambda _: FixtureRole()
    return studio_worker.run(folder, settings, prior_intake=settings.pop("prior_intake", None))


def assert_report(http, top, endpoint, folder, state):
    from harness.model_lab import referee

    run = folder / "run"
    summary = load(run / "pipeline_summary.json")
    assert state["status"] == "completed", (state.get("status"), state.get("diagnostic"))
    role_order = (folder / "qa-role-sequence.txt").read_text("ascii").splitlines()
    assert not (folder / "qa-guard-unavailable").exists(), "stock runtime did not verify isolated sklearn imports"
    assert summary["status"] == "search_only", (summary["status"], role_order)
    assert summary["holdout"] == {"status": "skipped", "reason": "disabled"}
    assert role_order == list(EXPECTED_ORDER)
    design_dir = run / "07_design_run"
    design = load(design_dir / "design_result.json")
    assert design["candidate_attempts"] == 1 and design["confirmation_attempts"] == 0
    assert design["status"] == "search_only" and design["selected_bundle_id"]
    trace = load(design_dir / "orchestration_state.json")
    assert len(trace["candidates"]) == 1
    candidate, = trace["candidates"]
    assert candidate["bundle_id"] == design["selected_bundle_id"] and candidate["evaluation_status"] == "completed"
    assert candidate["search_run"].split("/")[0] == "search"
    search_dir = (design_dir / candidate["search_run"]).resolve(strict=True)
    assert search_dir.is_relative_to(design_dir / "search")

    # Use the app's actual artifact-integrity checks against the fresh QA ledger.
    # Only read the Search report/manifest, never predictions, target rows or sealed artifacts.
    manifest, _ = referee._open_run(search_dir, check_engine=True)
    receipt = json.loads(referee._snapshot(search_dir, manifest, "report.json"))
    assert receipt["stage"] == "search" and receipt["search_qualified"] is True
    assert receipt["leakage_check"]["passed"] is True and receipt["reproducibility"]["passed"] is True
    assert len(receipt["folds"]) == 2
    score = receipt["metrics"][receipt["primary_metric"]]
    assert math.isfinite(score) and 0 <= score < 0.00001, "fixed model was not fit to the synthetic relation"
    assert "model.joblib" not in manifest
    assert not any((top / "ledger" / "holdouts").rglob("*.json")), "official holdout must not be opened"
    assert not any((top / "ledger" / "confirmations").rglob("*.json")), "Hidden Confirmation must not be opened"
    assert not list(run.rglob("model.joblib"))
    assert not state["can_predict"] and not state["can_forecast"] and not state["predictions"]

    report_dir = run / "08_report"
    report = load(report_dir / "customer_report.json")
    assert report["recommendation_code"] == "search_only"
    assert report["holdout_scored"] is False and report["deployment_recommendation"] is None
    assert not (report_dir / "input_template.csv").exists()
    ledger = run / "llm_attempts.jsonl"
    initial = sha(ledger.read_bytes())
    for _ in range(2):
        response = http.get(f"/api/{endpoint}/files/report")
        assert response.status_code == 200
        assert response.content == (report_dir / "customer_report.html").read_bytes()
        assert "개발 자료로만 비교했습니다" in response.text
    assert sha(ledger.read_bytes()) == initial, "report reload dispatched another role attempt"
    assert http.get(f"/api/{endpoint}/files/template").status_code == 404
    return len(receipt["folds"])


def probe():
    sys.path.insert(0, str(ROOT / "tests/local"))
    from test_step5_run_pipeline import _write_dataset

    with tempfile.TemporaryDirectory(prefix="automl-stock-search-qa-") as root:
        top = Path(root).resolve()
        (top / ".synthetic-only").touch()
        (top / "ledger").mkdir()
        prior = os.environ.get("HARNESS_REFEREE_LEDGER")
        os.environ["HARNESS_REFEREE_LEDGER"] = str(top / "ledger")
        try:
            _write_dataset(top / "synthetic.csv", model=True, outcome_delay=2)
            with fixture_http.client(top) as http:
                # The helper requires a real same-origin nonce handshake (unauthed request is 401).
                draft = fixture_http.request(http, "upload", files={
                    "file": ("fixture.csv", (top / "synthetic.csv").read_bytes(), "text/csv")})
                assert draft["rows"] == 80
                state = fixture_http.request(http, "projects", json=dict(
                    name=QA_NAME, draft=draft["id"], message=GOAL, consent=True, public_research=False,
                    research_mode="legacy", search_only=True, max_tokens=100000, max_seconds=180,
                ))
                endpoint = "projects/" + state["id"]
                folder = top / "projects" / state["id"]
                sent = set()
                deadline = time.monotonic() + 200
                while time.monotonic() < deadline:
                    response = http.get("/api/" + endpoint)
                    assert response.status_code == 200
                    state = response.json()
                    if state["status"] not in {"running", "recovering", "waiting"}:
                        break
                    if state["status"] == "waiting" and state["turn"] not in sent:
                        assert state["turn"] in {1, 2} and state["offer"] is (state["turn"] == 2)
                        sent.add(state["turn"])
                        text = "수락" if state["offer"] else "아침 7시에 최대 3건을 점검합니다."
                        fixture_http.request(http, endpoint + "/reply", json={"turn": state["turn"], "text": text})
                    time.sleep(.2)
                else:
                    fixture_http.request(http, endpoint + "/cancel", json={})
                    raise TimeoutError("Synthetic Search fit exceeded its time bound.")
                assert sent == {1, 2}, "unexpected consultation sequence"
                folds = assert_report(http, top, endpoint, folder, state)
        finally:
            if prior is None:
                os.environ.pop("HARNESS_REFEREE_LEDGER", None)
            else:
                os.environ["HARNESS_REFEREE_LEDGER"] = prior
    print(json.dumps({"outcome": "fitted_search_and_served_report", "backend": BACKEND, "search_folds": folds,
                      "fixture_roles": True, "live_provider": False, "official_evaluations": 0, "campaign_count": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    purpose = parser.add_mutually_exclusive_group()
    purpose.add_argument("--server", action="store_true", help=argparse.SUPPRESS)
    purpose.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    # The helper strips inherited settings; the dedicated fixture process pins the guard.
    os.environ["HARNESS_KITCHEN_BACKEND"] = BACKEND
    if args.server:
        os.environ["CODEX_APP_RUNTIME_CLI_PATH"] = str(fixture_http.workpath() / "no-provider")
        fixture_http.server()
    elif args.worker:
        sys.exit(worker(args.worker))
    else:
        probe()
