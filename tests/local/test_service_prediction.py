"""Reusable prediction must stay bound to an official, frozen deployment."""

import csv
from hashlib import sha256
import json

import pytest

from harness import cli
from harness.model_lab import referee
from harness.model_lab.prediction import predict_new_data, prediction_columns
from harness.pipeline import run_pipeline
import test_step5_run_pipeline as pipeline


pytestmark = pytest.mark.local_contract


def test_frozen_pipeline_predicts_without_labels_or_refitting(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(pipeline.design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    monkeypatch.setattr(pipeline.kitchen, "_request", pipeline._worker)
    data = tmp_path / "events.csv"
    pipeline._write_dataset(data, model=True, outcome_delay=2)
    records = list(csv.reader(data.read_text(encoding="utf-8").splitlines()))
    for row in records[1:]:
        row[-1] = str(2 * int(row[-2]) + 5)
    with data.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(records)
    transport = pipeline.RecordingTransport([
        pipeline._ontology_response(), pipeline._split_response(),
        pipeline.eda_turn("read_file", path="search_data.csv", end_line=3), pipeline.eda_turn("finish"),
        {"action": "submit_candidate", "source_code": pipeline.CANDIDATE},
        {"action": "stop_and_promote", "reason": "Checked linear.", "recommended_bundle_id": "host-selects"},
    ])
    root = tmp_path / "pipeline"
    result = run_pipeline(
        data=data, agreement=pipeline.evidence(), output_dir=root, service_client=transport,
        config=pipeline._config(model=True), offline=True, max_attempts=1,
        design_budget=pipeline.DesignBudget(max_turns=2, allow_library_install=False),
    )
    assert result["status"] == "deploy_ml"
    assert prediction_columns(root) == ["day", "known_on", "count"]
    template = root / result["stages"]["customer_report"]["input_template"]
    assert template.read_text(encoding="utf-8-sig").splitlines() == ["day,known_on,count"]

    def predict_only(payload, timeout):
        assert payload["mode"] == "predict"
        return pipeline._worker(payload, timeout)

    monkeypatch.setattr(pipeline.kitchen, "_request", predict_only)
    future = tmp_path / "new.csv"
    future.write_text("day,known_on,count\n2025-04-12,2025-04-12,13\n2025-04-11,2025-04-11,5\n")
    output = tmp_path / "result.csv"
    args = ["predict", "--run-dir", str(root), "--data", str(future), "--output", str(output)]
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["rows"] == 2
    assert cli.main(args) == 2
    assert "already exists" in capsys.readouterr().err
    rows = list(csv.DictReader(output.read_text().splitlines()))
    assert [float(row["prediction"]) for row in rows] == pytest.approx([31, 15])
    future.write_text("day,known_on,count\n2024-04-12,2024-04-12,13\n")
    with pytest.raises(ValueError, match="deployment boundary"):
        predict_new_data(root, future, output)
    future.write_text("day,known_on,count\n2025-04-12,2025-04-12,13\n")
    (root / "07_design_run/confirmation/model.joblib").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="SHA-256"):
        predict_new_data(root, future, output)


def test_approved_rule_uses_frozen_threshold_capacity_and_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    development = tmp_path / "train.csv"
    development.write_text("id,risk,loss\n" + "".join(f"t{i},{i % 2},{i % 2}\n" for i in range(30)))
    holdout = tmp_path / "sealed.csv"
    holdout.write_text("id,risk,loss\nh1,1,1\nh2,0,0\n")
    recipe = {
        "task": "binary", "classes": [0, 1], "target_col": "loss", "row_id_col": "id",
        "split_mode": "stratified_kfold", "feature_cols": ["risk"], "rule_baselines": ["risk"],
        "threshold_policy": "bayes_cost", "capacity": 1, "false_alarm_cost": 2,
        "holdout_sha256": sha256(holdout.read_bytes()).hexdigest(),
    }
    run = tmp_path / "07_design_run/rule_evaluation"
    recommendation = referee.evaluate_search_rules(recipe, development)
    referee.freeze_search_rule(recipe, development, run, expected_recommendation=recommendation)
    receipt = referee.freeze_and_evaluate_holdout(run, holdout, approve_rule=True)
    assert receipt["deployment_recommendation"] == "deploy_rule"
    summary = {"status": "deploy_rule", "deployment_recommendation": "deploy_rule"}
    (tmp_path / "pipeline_summary.json").write_text(json.dumps(summary))
    holdout.unlink()
    future = tmp_path / "new.csv"
    future.write_text("id,risk\n002,0.8\n001,0.8\n=2,0.6\n")
    output = tmp_path / "result.csv"
    result = predict_new_data(tmp_path, future, output)
    assert result["threshold"] == pytest.approx(2 / 3)
    assert result["actions"] == 1
    assert [list(row.values()) for row in csv.DictReader(output.read_text().splitlines())] == [
        ["1", "002", "0.8", "2", "0"], ["2", "001", "0.8", "1", "1"], ["3", "'=2", "0.6", "3", "0"],
    ]
    future.write_text("id,risk\n003,0.6\n")
    assert predict_new_data(tmp_path, future, tmp_path / "next.csv")["actions"] == 0
    future.write_text("id,risk,loss\n003,0.6,0\n")
    with pytest.raises(ValueError, match="without outcomes"):
        predict_new_data(tmp_path, future, output)
    receipt["threshold"] = 0
    for name in ("holdout.json", "evaluation.json"):
        (run / name).write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="official deployment receipt"):
        predict_new_data(tmp_path, future, output)


def test_prediction_rejects_mixed_and_out_of_scope_rows_before_actions(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    development = tmp_path / "train.csv"
    development.write_text("phase,risk,loss\n" + "".join(f"{i // 10 % 2},{i % 2},{i % 2}\n" for i in range(60)))
    holdout = tmp_path / "sealed.csv"
    holdout.write_text("phase,risk,loss\n1,1,1\n1,0,0\n0,1,0\n")
    recipe = {
        "task": "binary", "classes": [0, 1], "target_col": "loss", "split_mode": "stratified_kfold",
        "feature_cols": ["phase", "risk"], "rule_baselines": ["risk"], "threshold_policy": "bayes_cost",
        "primary_slice_id": "finals", "slice_specs": [{"slice_id": "finals", "column": "phase", "op": "eq", "value": 1}],
        "holdout_sha256": sha256(holdout.read_bytes()).hexdigest(),
    }
    run = tmp_path / "07_design_run/rule_evaluation"
    recommendation = referee.evaluate_search_rules(recipe, development)
    referee.freeze_search_rule(recipe, development, run, expected_recommendation=recommendation)
    receipt = referee.freeze_and_evaluate_holdout(run, holdout, approve_rule=True)
    assert receipt["scored_rows"] == 2 and receipt["metrics"]["brier"] == 0
    summary = {"status": "deploy_rule", "deployment_recommendation": "deploy_rule"}
    (tmp_path / "pipeline_summary.json").write_text(json.dumps(summary))
    future = tmp_path / "new.csv"
    output = tmp_path / "result.csv"
    for rows in ("0,0.9\n", "1,0.2\n0,0.9\n", ",0.9\n"):
        future.write_text("phase,risk\n" + rows)
        with pytest.raises(ValueError, match="primary evaluation slice"):
            predict_new_data(tmp_path, future, output)
        assert not output.exists()
    future.write_text("phase,risk\n1,0.2\n1,0.9\n")
    result = predict_new_data(tmp_path, future, output)
    assert result["actions"] == 1 and result["rows"] == 2
