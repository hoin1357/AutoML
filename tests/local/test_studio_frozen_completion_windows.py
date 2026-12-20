"""Invented-only Studio research protocol integration; never run on source datasets."""
import csv
from dataclasses import replace
import json
from hashlib import sha256
from pathlib import Path
import sys

import pytest

from harness import pipeline
from harness._artifact_io import read_json
from harness.broker import TransportResult
from harness.model_lab import referee
from harness.model_lab.prediction import predict_new_data
import test_step5_run_pipeline as fixture


pytestmark = [
    pytest.mark.local_contract,
    pytest.mark.skipif(sys.platform != "win32", reason="qualifies the native Windows protected worker"),
]


def test_studio_frozen_research_decision_scores_once_reports_and_predicts(tmp_path, monkeypatch):
    """Use only generated rows; AI replies are fixtures; the Windows worker and scorer are real."""
    monkeypatch.setenv("HARNESS_KITCHEN_BACKEND", "windows_guarded")
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "judge-ledger"))
    data = tmp_path / "events.csv"
    fixture._write_dataset(data, model=True, outcome_delay=2)
    records = list(csv.reader(data.read_text(encoding="utf8").splitlines()))
    for row in records[1:]:
        row[-1] = str(2 * int(row[-2]) + 5)
    with data.open("w", encoding="utf8", newline="") as stream:
        csv.writer(stream).writerows(records)

    run = tmp_path / "studio-run"
    observed = []
    original_read = Path.read_bytes
    stage = {"allow": False}

    def read_path(path):
        if path.name == "holdout.csv" and path.is_relative_to(run):
            assert stage["allow"], "synthetic held body reached a forbidden phase"
            decision = read_json(run / "pipeline_summary.json")["pre_holdout_decision"]
            assert decision["status"] == "completed" and decision["decision"]["action"] == "evaluate_frozen"
            observed.append(path)
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", read_path)

    class AppFixtureProvider(fixture.RecordingTransport):
        def remaining(self):
            return None, None

        def send(self, context):
            assert "sealed-item" not in repr(context.messages)
            if context.role == "pre_holdout_decision":
                assert not observed and not stage["allow"]
                self.contexts.append(context)
                packet = json.loads(context.messages[1][1])
                assert packet == {"phase": "after_confirmation", "candidate_id": packet["candidate_id"],
                                  "confirmation_passed": True}
                stage["allow"] = True
                return TransportResult("completed", json.dumps({
                    "action": "evaluate_frozen", "candidate_id": packet["candidate_id"],
                    "reason": "This invented scope uses the confirmed candidate.",
                }), input_tokens=32, output_tokens=12)
            return replace(super().send(context), input_tokens=32, output_tokens=12)

    service = AppFixtureProvider([
        fixture._ontology_response(), fixture._split_response(),
        fixture.eda_turn("read_file", path="search_data.csv", end_line=3), fixture.eda_turn("finish"),
        {"action": "submit_candidate", "source_code": fixture.CANDIDATE},
        {"action": "stop_and_promote", "reason": "Checked linear search.", "recommended_bundle_id": "host-selects"},
    ])
    result = pipeline.run_pipeline(
        data=data, agreement=fixture.evidence(), output_dir=run, service_client=service,
        config=fixture._config(model=True), offline=True, max_attempts=1, llm_owned_research=True,
        design_budget=fixture.DesignBudget(max_turns=2, allow_library_install=False),
    )
    assert result["status"] == "deploy_ml", result["stages"]
    assert len(observed) == 1
    stage["allow"] = False
    assert [context.role for context in service.contexts].count("pre_holdout_decision") == 1
    design = read_json(run / "07_design_run" / "design_result.json")
    assert design["confirmation_attempts"] == 1
    assert result["pre_holdout_decision"]["status"] == "completed"
    assert result["pre_holdout_decision"]["candidate_id"] == design["selected_bundle_id"]
    assert result["pre_holdout_decision"]["decision"]["action"] == "evaluate_frozen"

    frozen = run / "07_design_run" / "confirmation"
    original_model_sha = sha256((frozen / "model.joblib").read_bytes()).hexdigest()
    final = read_json(frozen / "holdout.json")
    assert result["holdout"]["status"] == final["status"]
    assert result["stages"]["holdout"]["receipt"] == "07_design_run/confirmation/holdout.json"
    assert final["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert final["seal"]["model_sha256"] == original_model_sha
    assert final["deployment_recommendation"] == "deploy_ml"
    assert "holdout_row_report" not in final and not (frozen / "holdout_rows.csv").exists()
    assert (frozen / "evaluation.json").read_bytes() == (frozen / "holdout.json").read_bytes()
    assert read_json(run / "08_report" / "customer_report.json")["holdout_scored"]
    assert all((run / "08_report" / ("customer_report." + ext)).is_file() for ext in ("json", "html", "md"))
    with pytest.raises(ValueError, match="one-time official evaluation"):
        referee.freeze_and_evaluate_holdout(frozen, observed[0])
    assert len(observed) == 1

    # Label-free prediction must neither train nor reopen held rows.
    future = tmp_path / "new.csv"
    future.write_text("day,known_on,count\n2025-04-12,2025-04-12,13\n2025-04-11,2025-04-11,5\n")
    output = tmp_path / "predicted.csv"
    from harness.model_lab import kitchen
    worker = kitchen._request
    def prediction_only(payload, timeout):
        assert payload["mode"] == "predict"
        return worker(payload, timeout)
    monkeypatch.setattr(kitchen, "_request", prediction_only)
    stats = predict_new_data(run, future, output)
    assert stats["rows"] == 2
    with output.open(newline="", encoding="utf-8") as stream:
        assert [float(row["prediction"]) for row in csv.DictReader(stream)] == pytest.approx([31, 15])
    assert len(observed) == 1
    assert sha256((frozen / "model.joblib").read_bytes()).hexdigest() == original_model_sha

