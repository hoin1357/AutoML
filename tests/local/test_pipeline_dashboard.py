"""Offline checks of the secondary local dashboard, always in a temporary checkout."""

import json
import shutil

import pytest

from harness import _dashboard, _dashboard_sources
from harness.broker import BrokerError, TransportResult
from harness.paths import project_root
from harness.pipeline import run_pipeline
from test_step5_run_pipeline import RecordingTransport, _config, _customer_offer, _write_dataset


pytestmark = pytest.mark.local_contract


def _read(root):
    data = (root / "var/dashboard/run.js").read_text(encoding="utf-8")
    assert data.startswith("window.AutoMLRun = ") and data.endswith(";\n")
    return json.loads(data.split(" = ", 1)[1][:-2])


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    (root / "docs").mkdir(parents=True)
    (root / "docs/dashboard.html").touch()
    shutil.copytree(project_root() / "prompts", root / "prompts")
    return root


@pytest.mark.parametrize("failure", [False, True])
def test_live_hook_publishes_before_and_after_calls_without_touching_receipts(checkout, tmp_path, monkeypatch, failure):
    snapshots, exports = [], []
    write = _dashboard.write_atomic_bytes

    def record(path, data):
        write(path, data)
        snapshots.append(_read(checkout))

    def broken_export(root):
        exports.append(root)
        raise OSError("source export unavailable")

    monkeypatch.setattr(_dashboard, "write_atomic_bytes", record)
    monkeypatch.setattr(_dashboard_sources, "export_sources", broken_export)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    data, output = tmp_path / "events.csv", tmp_path / "secret-case"
    _write_dataset(data, model=False)
    offer = _customer_offer("customer-1")
    replies = iter([offer["payload"]["decision_terms"]["original_option"], "거절"])
    incomplete = TransportResult("incomplete", input_tokens=51, output_tokens=14)
    service = RecordingTransport([incomplete if failure else offer])
    service.live = True  # Scripted send only, exercising the same path as CLI providers.
    options = dict(root=checkout, data=data, output_dir=output, config=_config(model=False),
                   customer_client=lambda prompt: next(replies), service_client=service,
                   intake_max_attempts=1, no_public_data=True)
    if failure:
        with pytest.raises(BrokerError):
            run_pipeline(**options)
    else:
        assert run_pipeline(**options)["status"] == "declined"

    assert exports == [checkout] and snapshots[0]["stages"] == {}
    assert [s["stages"]["reserve_data"]["status"] for s in snapshots[1:3]] == ["running", "completed"]
    assert [s["llm_usage"]["total"]["calls"] for s in snapshots
            if s["stages"].get("intake", {}).get("status") == "running"] == [0, 1]
    final = snapshots[-1]
    assert final["status"] == ("failed" if failure else "declined")
    assert final["started_at"] == snapshots[0]["started_at"] <= final["updated_at"]
    assert "secret-case" not in json.dumps(snapshots)
    total = final["llm_usage"]["total"]
    assert total == final["llm_usage"]["by_schema"]["ConsultationStep"] == final["stages"]["intake"]["llm_usage"]
    assert total == {"calls": 1, "failed_calls": int(failure), "tokens": 65 if failure else None,
                     "known_tokens": 65 if failure else 0, "unknown_usage_calls": int(not failure)}
    assert len((output / "llm_attempts.jsonl").read_text().splitlines()) == 1
    summary = json.loads((output / "pipeline_summary.json").read_text(encoding="utf-8"))
    assert "started_at" not in summary and summary["status"] == final["status"]


def test_unwritable_dashboard_does_not_change_pipeline_result(checkout, tmp_path, monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    (checkout / "var").write_text("cannot create dashboard folder", encoding="utf-8")
    data, output = tmp_path / "events.csv", tmp_path / "run"
    _write_dataset(data, model=False)
    service = RecordingTransport([])
    service.live = True
    result = run_pipeline(root=checkout, data=data, output_dir=output, config=_config(model=False),
                          customer_client=lambda prompt: "거절", service_client=service, no_public_data=True)
    assert result["status"] == "declined" and not service.contexts
    assert json.loads((output / "pipeline_summary.json").read_text(encoding="utf-8")) == result


def _summary(status="running"):
    return {"schema_version": "pipeline-summary.v1", "status": status, "stages": {},
            "llm_usage": {"total": {"calls": 0, "tokens": 0}, "by_schema": {}}}


def test_import_only_releases_approved_numbers_and_labels(checkout, tmp_path):
    secret = "secret</script>"
    summary = _summary("deploy_ml")
    summary["llm_usage"]["by_schema"][secret] = {"calls": 2}
    summary["llm_usage"]["total"]["tokens"] = secret
    summary["stages"] = {name: {"status": "completed", "llm_usage": {}, "directory": secret}
                         for name in ("design_run", "holdout", secret)}
    summary.update(deployment_recommendation="deploy_ml", pre_holdout_recommendation="deploy_ml",
                   holdout={"status": "OFFICIAL_HOLDOUT_SCORED", "reason": secret})
    path = tmp_path / "pipeline_summary.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    run = tmp_path / "07_design_run"
    (run / "confirmation").mkdir(parents=True)
    (run / "design_result.json").write_text(json.dumps({
        "candidate_attempts": 3, "failed_attempts": 2, "screen_attempts": 7, "turns": secret, "research_note": secret,
    }), encoding="utf-8")
    (run / "confirmation/holdout.json").write_text(json.dumps({
        "status": "OFFICIAL_HOLDOUT_SCORED", "primary_metric": "mae", "metrics": {"mae": 4.2, secret: 8},
        "strongest_baseline_result": {"metrics": {"mae": 5.0}}, "error_diagnostics": secret,
    }), encoding="utf-8")
    assert _dashboard.publish_run(path, root=checkout)
    value = _read(checkout)
    assert secret not in json.dumps(value) and value["llm_usage"]["total"]["tokens"] is None
    assert value["holdout"] == {"status": "OFFICIAL_HOLDOUT_SCORED", "primary_metric": "mae",
                                "score": 4.2, "baseline_score": 5.0}
    assert value["stages"]["design_run"]["candidate_attempts"] == 3
    assert value["stages"]["design_run"]["failed_attempts"] == 2


def test_same_millisecond_newer_run_wins_and_test_runs_leave_it_alone(checkout, tmp_path, monkeypatch):
    monkeypatch.setattr(_dashboard, "time_ns", lambda: 1_000_000_000)
    older = _dashboard._Run(checkout, tmp_path, _summary())
    newer = _dashboard._Run(checkout, tmp_path, _summary("deploy_rule"))
    assert older.publish() and newer.publish() and not older.publish(failed=True)
    assert older.started_at < newer.started_at
    client = RecordingTransport([])
    client.live = True
    with _dashboard.monitor():
        _dashboard.begin(checkout, tmp_path, _summary(), client)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    client.live = False
    with _dashboard.monitor():
        _dashboard.begin(checkout, tmp_path, _summary(), client)
    assert _read(checkout)["status"] == "deploy_rule"


def test_search_only_is_not_a_failure_or_an_independent_score(tmp_path):
    summary = _summary("search_only")
    summary.update(holdout={"status": "skipped", "reason": "disabled"})
    summary["stages"]["holdout"] = {"status": "completed", "evaluation_status": "skipped", "llm_usage": {}}
    snapshot = _dashboard._snapshot(summary, tmp_path, False)
    assert snapshot["status"] == "search_only"
    assert snapshot["holdout"] == {"status": "skipped"}
    assert snapshot["stages"]["holdout"]["evaluation_status"] == "skipped"
    assert _dashboard._snapshot(summary, tmp_path, True)["status"] == "failed"
    assert _dashboard._snapshot(_summary("unknown"), tmp_path, False)["status"] == "failed"
