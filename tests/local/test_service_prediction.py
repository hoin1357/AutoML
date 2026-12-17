"""Reusable prediction must stay bound to an official, frozen deployment."""

import csv
from hashlib import sha256
import json

import pytest

from harness import cli, studio_prediction
from harness.model_lab import referee
from harness.model_lab.prediction import predict_new_data, prediction_columns
from harness.pipeline import run_pipeline
from harness.studio_parquet import prepare_parquet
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
    disk, result = tmp_path / "new.parquet", tmp_path / "disk.csv"
    monkeypatch.setattr(studio_prediction, "_BATCH_ROWS", 1)
    prepare_parquet([future], disk)
    assert studio_prediction.predict_new_data(root, disk, result)["rows"] == 2
    assert result.read_bytes() == output.read_bytes()
    future.write_text("day,known_on,count\n2024-04-12,2024-04-12,13\n")
    with pytest.raises(ValueError, match="deployment boundary"):
        predict_new_data(root, future, output)
    prepare_parquet([future], disk)
    with pytest.raises(ValueError, match="deployment boundary"):
        studio_prediction.predict_new_data(root, disk, result)
    future.write_text("day,known_on,count\n2025-04-12,2025-04-12,13\n")
    prepare_parquet([future], disk)
    (root / "07_design_run/confirmation/model.joblib").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="SHA-256"):
        predict_new_data(root, future, output)
    with pytest.raises(ValueError, match="SHA-256"):
        studio_prediction.predict_new_data(root, disk, result)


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
    disk, result = tmp_path / "new.parquet", tmp_path / "disk.csv"
    monkeypatch.setattr(studio_prediction, "_BATCH_ROWS", 1)
    prepare_parquet([future], disk)
    assert studio_prediction.predict_new_data(tmp_path, disk, result)["actions"] == 1
    assert result.read_bytes() == output.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        studio_prediction.predict_new_data(tmp_path, disk, result)
    future.write_text("id,risk\n001,0.2\n002,0.7\n001,0.8\n")
    prepare_parquet([future], disk)
    with pytest.raises(ValueError, match="unique"):
        studio_prediction.predict_new_data(tmp_path, disk, tmp_path / "invalid.csv")
    assert not (tmp_path / "invalid.csv").exists()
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


def test_prediction_review_cannot_invent_future_inputs_or_pass_a_failed_gate(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from harness.model_lab import prediction
    from harness.service_ontology.prediction_review import review_prediction

    recipe = SimpleNamespace(chronological=False, target_col="loss", origin_col=None, group_col=None, task="binary")
    run = SimpleNamespace(recipe=recipe, manifest_sha256="abc")
    monkeypatch.setattr(prediction, "_approved_run", lambda *_: run)
    monkeypatch.setattr(prediction, "prediction_columns", lambda *_: ["risk"])
    report = SimpleNamespace(recommendation_code="pending_operations", pre_holdout_recommendation="deploy_rule",
                             deployment_conditions=["입력 확정 시각을 확인하세요."], holdout_scored=True,
                             decision_overview=None, prediction_template=None)
    summary = dict(deployment_conditions=report.deployment_conditions, pre_holdout_recommendation="deploy_rule",
                   holdout=dict(status="OFFICIAL_HOLDOUT_SCORED", deployment_recommendation="deploy_rule",
                                official_gate_results={"primary_metric_available": False}),
                   llm_usage={"total": {"unknown_usage_calls": 0}})
    service = pipeline.RecordingTransport([{"mode": mode, "reason": "시점에 맞는 입력이 필요합니다."}
                                           for mode in ("next_day", "needs_data", "new_rows")])
    service.live = True
    args = service, tmp_path, summary, report, tmp_path
    assert review_prediction(*args) == "not_eligible" and not service.contexts
    summary["holdout"]["official_gate_results"]["primary_metric_available"] = True
    assert review_prediction(*args) == "invalid" and "prediction_review" not in summary
    assert review_prediction(*args) == "completed" and summary["prediction_review"]["mode"] == "needs_data"
    assert not (tmp_path / "input_template.csv").exists() and report.prediction_template is None
    summary.pop("prediction_review")
    assert review_prediction(*args) == "completed" and summary["prediction_review"]["mode"] == "new_rows"
    assert (tmp_path / "input_template.csv").read_text(encoding="utf-8-sig").strip() == "risk"


def test_disk_ranking_keeps_queries_and_restores_source_order(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(studio_prediction, "_BATCH_ROWS", 2)
    train, holdout = tmp_path / "train.csv", tmp_path / "holdout.csv"
    train.write_text("id,query,priority,y\n" + "".join(f"t{n},q{n//3},{n%3},{n%3}\n" for n in range(60)))
    holdout.write_text("id,query,priority,y\nh1,Q,0,0\nh2,Q,2,2\nh3,Q,1,1\n")
    recipe = dict(task="ranking", target_col="y", row_id_col="id", group_col="query", split_mode="group_kfold",
                  feature_cols=["priority"], rule_baselines=["priority"], capacity=1,
                  holdout_sha256=sha256(holdout.read_bytes()).hexdigest())
    run = tmp_path / "07_design_run/rule_evaluation"
    recommendation = referee.evaluate_search_rules(recipe, train)
    referee.freeze_search_rule(recipe, train, run, expected_recommendation=recommendation)
    receipt = referee.freeze_and_evaluate_holdout(run, holdout, approve_rule=True)
    assert receipt["deployment_recommendation"] == "deploy_rule"
    (tmp_path / "pipeline_summary.json").write_text(json.dumps({
        "status": "deploy_rule", "deployment_recommendation": "deploy_rule"}))
    future, disk = tmp_path / "new.csv", tmp_path / "new.parquet"
    future.write_text("id,query,priority\n002,01,2\n9,1,1\n001,01,2\n10,1,2\n003,01,1\n")
    prepare_parquet([future], disk)
    output, reference = tmp_path / "disk.csv", tmp_path / "reference.csv"
    predict_new_data(tmp_path, future, reference)
    assert studio_prediction.predict_new_data(tmp_path, disk, output)["actions"] == 2
    assert output.read_bytes() == reference.read_bytes()
    # ML ranking needs all peers, even when one query exceeds the batch size.
    with studio_prediction.duckdb.connect() as db:
        groups = [t.column("id").to_pylist() for t in studio_prediction._batches(db, disk, "query", 2)]
    assert groups == [["002", "001", "003"], ["9", "10"]]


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


@pytest.mark.parametrize("explicit_clock", [False, True])
def test_approved_rolling_predictions_use_only_prior_settled_and_published_observations(tmp_path, monkeypatch, explicit_clock):
    from harness._pipeline_partition import partition_dataset

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(studio_prediction, "_BATCH_ROWS", 1)
    root, source = tmp_path / "run", tmp_path / "input.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["day", "published", "x", "y"] + (["settled"] if explicit_clock else []))
        for i in range(1, 21):
            published = 20 if i == 18 else i
            writer.writerow([f"2025-01-{i:02}", f"2025-01-{published:02}", 0, i]
                            + ([f"2025-01-{i+1:02}"] if explicit_clock else []))
    clock = {"target_on_column": "settled"} if explicit_clock else {"target_maturity_days": 1}
    split = partition_dataset(source, root, target="y", time_column="day", holdout_start="2025-01-17", **clock)
    recipe = dict(
        task="regression", split_mode="chronological", origin_col="day", target_col="y", feature_cols=["x"],
        available_on_col="published", history_policy="rolling_observed",
        temporal_rule_baselines={"recent": {"operation": "trailing_mean", "periods": 1}},
        folds=[dict(train_end="2025-01-07", validation_start="2025-01-08", validation_end="2025-01-10")],
        confirmation_folds=[dict(train_end="2025-01-11", validation_start="2025-01-12", validation_end="2025-01-14")],
        holdout_start=split.holdout_start, holdout_sha256=split.holdout_sha256,
        **({"target_on_col": "settled"} if explicit_clock else clock),
    )
    run = root / "07_design_run/rule_evaluation"
    recommendation = referee.evaluate_search_rules(recipe, split.development_path)
    referee.freeze_search_rule(recipe, split.development_path, run, expected_recommendation=recommendation)
    receipt = referee.freeze_and_evaluate_holdout(run, split.holdout_path, approve_rule=True)
    assert receipt["deployment_recommendation"] == "deploy_rule"
    original = (run / "holdout.json").read_bytes()
    (root / "pipeline_summary.json").write_text(json.dumps(dict(status="deploy_rule", deployment_recommendation="deploy_rule")))
    split.holdout_path.unlink()
    future = tmp_path / "new.csv"
    future.write_text("day,published,x\n2025-01-20,2025-01-20,0\n2025-01-22,2025-01-22,0\n2025-01-17,2025-01-17,0\n")
    for kind in ("csv", "parquet"):
        observed, data = source.with_suffix("." + kind), future.with_suffix("." + kind)
        if kind == "parquet":
            prepare_parquet([source], observed)
            prepare_parquet([future], data)
        dest = tmp_path / f"result_{kind}.csv"
        studio_prediction.predict_new_data(root, data, dest, observed_source=observed)
        # 18 published on 20; 19 settled on 20; neither is known before 20.
        # At the first decision use only Search history, not Confirmation.
        rows = list(csv.DictReader(dest.read_text(encoding="utf-8-sig").splitlines()))
        assert [float(row["prediction"]) for row in rows] == [17, 20, 10]
    assert (run / "holdout.json").read_bytes() == original
