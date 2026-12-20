"""Invented input through the actual Studio API, worker and Linux guarded Kitchen.

Requires stock Bubblewrap. The only mock is the local role-response fixture,
including scripted answers to the invented consultation. No provider, public
data retrieval, published model, or official evaluator may run.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from fastapi.testclient import TestClient

from harness import studio, studio_lifecycle as lifecycle, studio_worker
from harness.broker import TransportResult
from harness.model_lab import referee
from harness.model_lab.runtime import backend
from test_step5_run_pipeline import _write_dataset
from test_studio_desktop import ORIGIN
from test_studio_worker import _research_service


def _never_score(*_args, **_kwargs):
    raise AssertionError("Official scoring is forbidden in this invented workflow.")


def _child(project, generation):
    if sys.stdin.buffer.readline() != b"go\n":
        raise SystemExit(2)
    lifecycle.check_worker(project, generation)
    if backend.select_backend() != "linux_bwrap":
        raise SystemExit("Synthetic qualification must use Linux Bubblewrap.")
    if not Path(os.environ["HARNESS_REFEREE_LEDGER"]).is_absolute():
        raise SystemExit("Synthetic referee ledger must be private and explicit.")
    referee._score_holdout = referee.freeze_and_evaluate_holdout = _never_score
    fixture = _research_service(holdout_start="2025-03-06", preview=True)
    normal_send = fixture.send
    proposal_sent = False

    def scripted(context):
        nonlocal proposal_sent
        if context.role != "model_design":
            return normal_send(context)
        packet = json.loads(context.messages[1][1])
        inventory = packet.get("libraries", {})
        verified = (packet.get("runtime_limits", {}).get("backend_name") == "linux_bwrap"
                    and inventory.get("installed_status") == "verified"
                    and "sklearn" in inventory.get("installed", []))
        lifecycle.save(project / "fixture-kitchen-check.json", {"verified": verified})
        if not verified:
            raise RuntimeError("The app did not verify scikit-learn inside stock Bubblewrap.")
        answer = dict(
            execution_contract_id=packet["execution_contract"]["contract_id"],
            hypothesis="The invented queue count explains the invented recorded outcome.",
            target_weakness="Prediction error on identical earlier-only validation folds.",
            expected_gain_note="Compare against the same fold-wise rule.",
        )
        if not proposal_sent:
            proposal_sent = True
            answer.update(action="submit_candidate", implementation_kind="compose",
                          compose={"estimator_id": "linear_regularized"})
        else:
            chosen = packet.get("exploration_status", {}).get("best_bundle_id")
            if chosen is None:
                raise RuntimeError("The app has no qualified guarded model candidate to select.")
            answer.update(action="stop_and_promote", recommended_bundle_id=chosen,
                          reason="Close the invented search and retain the measured comparison only.")
        return TransportResult("completed", json.dumps(answer), input_tokens=100, output_tokens=42)

    fixture.send = scripted
    studio_worker._transport = lambda _settings: fixture
    raise SystemExit(studio_worker.run(project, {"generation": generation}))


def _run():
    root = Path(__file__).resolve().parents[2]
    for env in ("OPENAI_API_KEY", "GITHUB_TOKEN", "ACTIONS_RUNTIME_TOKEN", "AUTOML_DESKTOP"):
        if env in os.environ:
            raise SystemExit("Run this smoke with the declared credential-free, non-desktop environment.")
    if os.environ.get("HARNESS_KITCHEN_BACKEND") != "linux_bwrap":
        raise SystemExit("The stock sandbox backend must be selected explicitly.")
    with tempfile.TemporaryDirectory(prefix="studio-cloud-synthetic-") as stage:
        tmp = Path(stage)
        ledger = tmp / "synthetic-judge"
        os.environ.update(HARNESS_PROJECT_ROOT=str(root), HARNESS_REFEREE_LEDGER=str(ledger))
        source = tmp / "invented.csv"
        _write_dataset(source, model=True, outcome_delay=2)
        studio.Connection.settings = lambda _connection: {"provider": "fixture", "model": "synthetic-only"}
        children = []

        def start_local_test_child(project, settings):
            generation = settings["generation"]
            proc = subprocess.Popen(
                [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "child", str(project), generation],
                cwd=root, stdin=subprocess.PIPE,
            )
            children.append(proc)
            lifecycle.register(project, proc.pid, generation)
            proc.stdin.write(b"go\n")
            proc.stdin.close()
            return proc

        # The real Studio lifecycle, worker.run, pipeline, compiler, scorer guard,
        # Kitchen transport and filesystem stay intact. Only inject test replies.
        studio._launch = start_local_test_child
        storage = tmp / "projects"
        app = studio.create_app(storage, ORIGIN, "synthetic-only", root=tmp)
        with TestClient(app, base_url=ORIGIN, headers={"X-Studio": "1"}) as client:
            assert client.post("/api/session", headers={"X-Launch": "synthetic-only"}).status_code == 200
            attach = client.post("/api/upload", files={
                "file": ("invented-observed-history.csv", source.read_bytes(), "text/csv"),
            })
            assert attach.status_code == 200
            profile = attach.json()
            assert profile["rows"] == 80
            created = client.post("/api/projects", json={
                "draft": profile["id"], "name": "Invented guarded Search", "consent": True,
                "message": "점검할 대기열을 정하고 싶어요.", "search_only": True, "max_seconds": 230,
            })
            assert created.status_code == 200 and len(children) == 1
            project = storage / profile["id"]
            url = f"/api/projects/{profile['id']}"
            seen, deadline = set(), time.monotonic() + 260
            while time.monotonic() < deadline:
                info = client.get(url).json()
                if info["status"] == "waiting" and info["turn"] not in seen:
                    response = "수락" if info["offer"] else "아침 7시에 최대 3건을 점검합니다."
                    assert client.post(url + "/reply", json={"turn": info["turn"], "text": response}).status_code == 200
                    seen.add(info["turn"])
                elif info["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.15)
            else:
                client.post(url + "/cancel")
                raise RuntimeError("Synthetic app worker missed its bounded deadline.")
            assert children[0].wait(timeout=20) == 0, "The worker failed before a guard-backed Search receipt."
            assert info["status"] == "completed"
            run = project / "run"
            design_dir = run / "07_design_run"
            result = lifecycle.read_json(design_dir / "design_result.json")
            summary = lifecycle.read_json(run / "pipeline_summary.json")
            measured = result["research"]["search_evidence"]["measured_candidates"]
            checked = project / "fixture-kitchen-check.json"
            if not checked.is_file() or not lifecycle.read_json(checked)["verified"]:
                raise SystemExit("The app did not verify scikit-learn inside stock Bubblewrap; no fit accepted.")
            if measured != 1 or result["candidate_attempts"] != 1 or not result["selected_bundle_id"]:
                raise SystemExit(f"Expected one qualified guarded Search candidate; measured {measured}.")
            assert result["status"] == "search_only" and summary["holdout"]["status"] == "skipped"
            assert not (design_dir / "confirmation").exists() and not (ledger / "holdouts").exists()
            assert (run / "08_report/customer_report.html").is_file()
            assert (run / "08_report/customer_report.json").is_file()
            # A Search-only comparison is not a model reuse grant. Stock Studio
            # must refuse new-input prediction on that project, even in this fixture.
            forecast = client.post(url + "/predict", files={
                "file": ("no-label.csv", b"day,known_on,count\n2025-05-01,2025-05-01,3\n", "text/csv"),
            })
            assert forecast.status_code == 409 and not info["can_predict"]
            print(json.dumps({"scope": "invented-only", "rows": 80, "guard": "linux_bwrap",
                              "studio": "search_only", "measured_ml_candidates": measured,
                              "report": "created", "official_scores": 0,
                              "unapproved_prediction_http": forecast.status_code}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        _child(Path(sys.argv[2]), sys.argv[3])
    else:
        _run()
