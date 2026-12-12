"""Mock providers and worker transport while exercising the full pipeline."""

import csv
import json
import pickle
from datetime import date, timedelta
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from harness.broker import BrokerError, TransportResult
from harness.model_lab import kitchen
from harness.model_lab._kitchen_worker import predict_batches
from harness.model_lab.orchestration import DesignBudget, context as design_context
from harness.model_lab.split_designer import SplitPlanProposal
from harness.paths import project_root
from test_consultation_design_binding import evidence
from test_ontology_harness import _property, _proposal
from test_ontology_search_eda import RecordingTransport, turn as eda_turn
from test_split_designer import window, wire


pytestmark = pytest.mark.local_contract
HOLDOUT_START = date(2025, 3, 8)
CANDIDATE = """from sklearn.linear_model import LinearRegression

def _check_history(context, cutoff):
    assert context['history_policy'] == 'rolling_observed'
    history = context['history_df']
    assert not history.empty
    outcome_clock = context['target_on_col']
    for clock in ('day', outcome_clock, 'known_on'):
        assert history[clock].lt(cutoff).all()
    assert (history[outcome_clock] - history['day']).dt.days.eq(2).all()
    assert history['resolved'].notna().all()

def fit(train_df, target_col, context):
    _check_history(context, context['history_cutoff'])
    return LinearRegression().fit(train_df[['count']], train_df[target_col])

def predict(eval_df, model_state, context):
    assert 'resolved' not in eval_df
    _check_history(context, eval_df['day'].min())
    return model_state.predict(eval_df[['count']])
"""


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_dataset(path, *, model, outcome_delay=0):
    names = ["item", "day", "known_on", "done_on", "count", "resolved"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        for index in range(80):
            day = date(2025, 1, 1) + timedelta(days=index)
            count = (13 * index) % 19
            outcome = 2 * count + 5 if model else 10
            if model and day >= HOLDOUT_START:
                outcome += 10
            prefix = "sealed-item" if day >= HOLDOUT_START else "item"
            writer.writerow(dict(item=f"{prefix}-{index:03}", day=day, known_on=day,
                                 done_on=day + timedelta(days=outcome_delay),
                                 count=count, resolved=outcome))


def _ontology_response():
    response = _proposal()
    payload = response["payload"]
    payload["decision_grain"] = "item and day"
    payload["entities"][0].update(
        name="events", meaning="Queue events by item and date", grain="item and day",
        source_artifact_id="data-profile", key_columns=["item", "day"], available_at_column="known_on",
        properties=[_property("count"), _property("resolved", role="outcome", availability="after_outcome")],
    )
    payload["gaps"] = [{
        "gap_id": "shift_roster", "description": "Shift staffing may explain unusually busy days.",
        "affected_entities": ["events"], "blocks_decisions": [], "required_source": "Shift roster snapshots",
        "resolution": "service_operator", "data_category": "internal_snapshot", "join_keys": ["day"],
        "required_columns": ["day", "staff_count", "published_at"],
        "required_timestamp_column": "published_at", "expected_cadence": "daily",
    }]
    return response


def _split_response():
    return wire(SplitPlanProposal(
        split_mode="chronological",
        folds=[window("search-a", "2025-01-24", "2025-01-25", "2025-01-31"),
               window("search-b", "2025-02-07", "2025-02-08", "2025-02-14")],
        confirmation_folds=[window("confirm", "2025-02-17", "2025-02-18", "2025-02-24")],
        holdout_start=HOLDOUT_START.isoformat(),
        screen_fold_ids=["search-a", "search-b"],
        rationale="Use successive earlier windows for search and a later window for confirmation.",
    ))


def _config(*, model):
    return {
        "task": "regression", "target_col": "resolved", "feature_cols": ["count"],
        "split_mode": "chronological", "origin_col": "day", "target_on_col": "done_on",
        "available_on_col": "known_on", "holdout_start": HOLDOUT_START.isoformat(),
        "secondary_gates": {"rmse_max": 1} if model else {},
    }


def _worker(payload, _timeout):
    """Execute the fixture candidate and its wrapper without spawning a worker."""
    candidate = {}
    exec(payload["source"], candidate)
    if payload["mode"] == "fit":
        model = candidate["fit"](payload["train"], payload["target_col"], payload["context"])
        artifact = pickle.dumps(model)
    else:
        model = pickle.loads(payload["model"])
        artifact = b""
    module = SimpleNamespace(predict=candidate["predict"])
    predictions = [np.asarray(values) for values in predict_batches(lambda _: (module, model), payload["batches"], np)]
    return kitchen._WorkerResponse(predictions, artifact, None, {})


@pytest.mark.parametrize("decision", ["deploy_ml", "deploy_rule"])
@pytest.mark.parametrize("use_maturity_lag", [False, True])
def test_run_pipeline_seals_scores_and_exports_a_customer_report(tmp_path, monkeypatch, decision, use_maturity_lag):
    from harness.pipeline import run_pipeline

    model = decision == "deploy_ml"
    data = tmp_path / "events.csv"
    _write_dataset(data, model=model, outcome_delay=2)
    config = _config(model=model)
    if use_maturity_lag:
        config.pop("target_on_col")
        config["target_maturity_days"] = 2
        rows = list(csv.reader(data.read_text(encoding="utf-8").splitlines()))
        position = rows[0].index("done_on")
        for row in rows:
            row.pop(position)
        with data.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)
    prepared = evidence()
    agreement = tmp_path / "agreement.json"
    agreement.write_text(json.dumps({key: prepared[key] for key in (
        "handoff", "consultation_receipt", "transcript",
    )}), encoding="utf-8")
    design = [{"action": "deploy_rule"}]
    if model:
        design = [
            {"action": "submit_candidate", "source_code": CANDIDATE},
            {"action": "stop_and_promote", "reason": "Checked the linear candidate.",
             "recommended_bundle_id": "host-selects"},
        ]
    transport = RecordingTransport([
        _ontology_response(), _split_response(),
        eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"), *design,
    ])
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    def dispatch_worker(payload, timeout):
        assert model, "The rule path must not start a model worker."
        return _worker(payload, timeout)

    monkeypatch.setattr(kitchen, "_request", dispatch_worker)
    output = tmp_path / "pipeline"
    summary = run_pipeline(
        data=data, agreement=agreement, output_dir=output, service_client=transport,
        config=config, offline=True, max_attempts=1,
        design_budget=DesignBudget(max_turns=2, allow_library_install=False),
    )

    verdict = "hold_needs_data_or_enrichment" if model else decision
    assert summary["status"] == verdict
    assert summary["pre_holdout_recommendation"] == decision
    assert summary["deployment_recommendation"] == verdict
    assert _read_json(output / "pipeline_summary.json") == summary
    assert summary["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert summary["holdout"]["deployment_recommendation"] == verdict
    evaluation = _read_json(output / summary["stages"]["holdout"]["receipt"])
    assert evaluation["status"] == "OFFICIAL_HOLDOUT_SCORED"
    if model:
        assert evaluation["official_gate_results"]["rmse_max"] is False
        examples = evaluation["error_diagnostics"]["largest_errors"]
        assert 0 < len(examples) <= 5
        assert "sealed-item" not in json.dumps(examples)
    assert len(transport.contexts) == 4 + len(design)
    assert "sealed-item" not in json.dumps([context.messages for context in transport.contexts])

    splits = output / "05_splits"
    private = output / "private" / "holdout.csv"
    assert b"sealed-item" in private.read_bytes()
    assert b"sealed-item" not in (splits / "development.csv").read_bytes()
    contract = _read_json(splits / "execution_contract.json")
    recipe = _read_json(splits / "recipe.json")
    assert contract["target_source"] == {"table_id": "events", "column": "resolved"}
    assert contract["history_policy"] == recipe["history_policy"] == "rolling_observed"
    assert recipe["holdout_sha256"] == sha256(private.read_bytes()).hexdigest()
    assert recipe["gate"] == {}
    assert _read_json(splits / "data_partition.json")["crossing_rows_excluded"] == 2
    if use_maturity_lag:
        assert contract["target_maturity_days"] == recipe["target_maturity_days"] == 2
        assert "target_on_col" not in recipe
        assert b"_harness_target_on" not in private.read_bytes()
    else:
        assert contract["target_on_col"] == recipe["target_on_col"] == "done_on"

    reports = output / "08_report"
    report = _read_json(reports / "customer_report.json")
    page = (reports / "customer_report.html").read_text(encoding="utf-8")
    report_step = summary["stages"]["customer_report"]
    assert report_step["md"] == "08_report/customer_report.md"
    assert report_step["html"] == "08_report/customer_report.html"
    assert report_step["json"] == "08_report/customer_report.json"
    markdown = (output / report_step["md"]).read_text(encoding="utf-8")
    assert markdown.startswith("# ")
    assert "한눈에 보는 결론" in markdown
    assert "성적표" in markdown
    assert '<html lang="ko">' in page
    assert report["pre_holdout_recommendation"] == decision
    assert report["recommendation_code"] == report["deployment_recommendation"] == verdict
    assert report["holdout_scored"] is True
    assert [request["priority"] for request in report["operator_requests"]] == ["high_value_enrichment"]
    settlement = "2일 후에 결과가 확정" if use_maturity_lag else "‘done_on’ 열"
    assert settlement in report["timestamp_notice"]
    assert settlement in page
    assert "published_at" in page
    receipts = {item["label"]: item["value"] for item in report["audit_receipts"]}
    assert receipts["공식 봉인 평가"] == "채점 완료"
    assert receipts["개발 탐색"] == "통과"
    if model:
        assert receipts["숨은 검증"] == "통과"
        assert receipts["데이터 누수 검사"] == "통과"
        assert receipts["재현성 검사"] == "통과"
        assert evaluation["secondary_gate_results"] == {"rmse_max": False}
        assert {item["name"]: item["passed"] for item in report["safety_gates"]}["큰 오차 상한(RMSE)"] is False
        assert "미달" in page
    else:
        assert receipts["숨은 검증"] != "통과"
        assert receipts["데이터 누수 검사"] != "통과"
        assert receipts["재현성 검사"] != "통과"

    with pytest.raises(ValueError, match="new or empty output directory"):
        run_pipeline(data=data, agreement=agreement, output_dir=output, service_client=transport)


def test_customer_report_cli_accepts_md_as_the_only_output(tmp_path):
    from harness.cli import main
    from harness.reporting import CustomerFeedbackReport

    report = CustomerFeedbackReport(
        report_title="수요 예측 결과", service_name="매장 운영",
        recommendation_code="deploy_rule", recommendation_headline="기존 방식으로 운영하세요.",
        official_model_name="수요 예측 모델", strongest_rule_name="최근 평균",
        primary_metric_name="평균 절대 오차", evaluation_window_summary="11월 주문 100건",
        timestamp_notice="주문을 받을 때 확인할 수 있는 정보로 시험했습니다.",
    )
    payload = tmp_path / "report.json"
    payload.write_text(report.model_dump_json(), encoding="utf-8")
    markdown = tmp_path / "exports" / "report.md"

    assert main(["customer-report", "--input", str(payload), "--md", str(markdown)]) == 0
    content = markdown.read_text(encoding="utf-8")
    assert content.startswith("# 수요 예측 결과")
    assert "한눈에 보는 결론" in content
    assert list(markdown.parent.iterdir()) == [markdown]


def test_run_pipeline_exports_the_reason_more_data_is_needed(tmp_path, monkeypatch):
    from harness.pipeline import run_pipeline

    data = tmp_path / "events.csv"
    _write_dataset(data, model=True, outcome_delay=2)
    with data.open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    with data.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for index, row in enumerate(rows):
            row[-1] = str(int(row[-1]) + (index % 2) * 20)
            writer.writerow(row)

    request = {"missing_signals": ["시간대별 근무 인원"], "reason": "바쁜 날의 주문량을 자주 낮게 예상했습니다."}
    transport = RecordingTransport([
        _ontology_response(), _split_response(),
        eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"),
        {"action": "submit_candidate", "source_code": CANDIDATE},
        {"action": "needs_enrichment", **request},
    ])
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    monkeypatch.setattr(kitchen, "_request", _worker)
    output = tmp_path / "pipeline"
    summary = run_pipeline(
        data=data, agreement=evidence(), output_dir=output, service_client=transport,
        config=_config(model=True), offline=True, max_attempts=1,
        design_budget=DesignBudget(max_turns=2, allow_library_install=False),
    )

    assert summary["status"] == "needs_enrichment"
    assert summary["holdout"] == {"status": "skipped", "reason": "needs_enrichment"}
    assert _read_json(output / "07_design_run" / "design_result.json")["enrichment"] == request
    report_step = summary["stages"]["customer_report"]
    report = _read_json(output / report_step["json"])
    assert report["design_summary"]["enrichment"] == request
    for kind in ("html", "md"):
        content = (output / report_step[kind]).read_text(encoding="utf-8")
        assert request["missing_signals"][0] in content
        assert request["reason"] in content

@pytest.mark.parametrize("parity_failure", [False, True], ids=["fit-error", "replay-mismatch"])
def test_selected_finalization_failure_keeps_official_holdout_unclaimed(tmp_path, monkeypatch, parity_failure):
    from harness.model_lab import referee
    from harness.pipeline import run_pipeline

    data = tmp_path / "events.csv"
    _write_dataset(data, model=True, outcome_delay=2)
    config = _config(model=True)
    config.pop("secondary_gates")
    prepared = evidence()
    agreement = tmp_path / "agreement.json"
    agreement.write_text(json.dumps({key: prepared[key] for key in (
        "handoff", "consultation_receipt", "transcript",
    )}), encoding="utf-8")
    transport = RecordingTransport([
        _ontology_response(), _split_response(),
        eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"),
        {"action": "submit_candidate", "source_code": CANDIDATE},
        {"action": "stop_and_promote", "reason": "Checked the linear candidate.",
         "recommended_bundle_id": "host-selects"},
    ])
    ledger = tmp_path / "ledger"
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(ledger))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    monkeypatch.setattr(kitchen, "_request", _worker)

    def failed_final_fit(*args, **kwargs):
        if parity_failure:
            return {}, 2 * referee.TOLERANCE, {}
        raise ValueError("private final fit detail")

    monkeypatch.setattr(referee, "_freeze_state", failed_final_fit)
    output = tmp_path / "pipeline"
    summary = run_pipeline(
        data=data, agreement=agreement, output_dir=output, service_client=transport,
        config=config, offline=True, max_attempts=1,
        design_budget=DesignBudget(max_turns=2, allow_library_install=False),
    )

    decision = json.loads(transport.contexts[-1].messages[1][1])["decision_focus"]
    assert decision["strongest_simple_rule"]["eligible_rule"]
    assert summary["status"] == "confirmation_failed"
    assert summary["deployment_recommendation"] is None
    assert summary["holdout"] == {"status": "skipped", "reason": "confirmation_failed"}
    run_dir = output / "07_design_run"
    result = _read_json(run_dir / "design_result.json")
    reason = "finalization_reproducibility_failed" if parity_failure else "finalization_failed"
    assert result["confirmation_failure"] == {"stage": "finalization", "reason": reason}
    assert result["selected_bundle_id"] and result["confirmation_attempts"] == 1
    assert "rule_recommendation" not in result
    assert not (run_dir / "ready_for_holdout.json").exists()
    assert not (run_dir / "rule_evaluation").exists()
    assert not (run_dir / "confirmation" / "model.joblib").exists()
    assert list((ledger / "confirmations").glob("*.result.json"))
    assert not (ledger / "holdouts").exists()
    report = _read_json(output / "08_report" / "customer_report.json")
    receipts = {item["label"]: item["value"] for item in report["audit_receipts"]}
    assert report["design_summary"]["failure_stage"] == "finalization"
    assert receipts["숨은 검증"] == "통과"
    assert receipts["최종 모델 준비"] == "실패"
    assert receipts["재현성 검사"] == ("미달" if parity_failure else "통과")
    assert receipts["공식 봉인 평가"] == "채점 결과 없음"
    page = (output / "08_report" / "customer_report.html").read_text(encoding="utf-8")
    assert "최종 모델 준비 실패" in page
    assert "private final fit detail" not in page


def test_cli_keeps_customer_separate_and_leaves_supplied_holdout_unclaimed(tmp_path, monkeypatch):
    from harness.cli import main
    from harness.model_lab import cli
    from harness.service_ontology import enrichment

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    header, *records = data.read_bytes().splitlines(keepends=True)
    cut = (HOLDOUT_START - date(2025, 1, 1)).days
    data.write_bytes(header + b"".join(records[:cut]))
    holdout = tmp_path / "sealed.csv"
    holdout.write_bytes(header + b"".join(records[cut:]))
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({"primary_table": "events", "sources": {"events": data.name}}), encoding="utf-8")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({**_config(model=False), "history_policy": None}), encoding="utf-8")
    card = tmp_path / "card.json"
    card.write_text(json.dumps({"case_id": "events", "private_notes": "customer-card-only"}), encoding="utf-8")
    opening = "Keep the original count."
    saved_calls = evidence()["consultation_receipt"]["calls"]
    proposal = saved_calls[0]["envelope"]
    final = saved_calls[1]["envelope"]
    proposal["payload"].update(source_turn_ids=["customer-1"], questions=["Accept this plan?"], open_questions=[],
                               data_evidence_ids=["data-profile"])
    final["payload"].update(source_turn_ids=["customer-1", "customer-2"], data_evidence_ids=["data-profile"])
    rejected_offer = {**proposal["payload"], "source_turn_ids": ["invalid-provider-output"]}
    rejected_ontology = _ontology_response()
    rejected_ontology["payload"]["entities"][0]["meaning"] = ""

    customer = RecordingTransport([
        TransportResult("completed", "invalid-provider-output", "retry-request", "retry-model", 9, 4),
        {"action": "customer_turn", "payload": {"utterance": opening, "can_answer": True, "unknown_items": []}},
        {"action": "customer_turn", "payload": {"utterance": "", "can_answer": True, "unknown_items": []}},
        {"action": "customer_turn", "payload": {"utterance": "Yes, proceed as proposed.", "can_answer": True,
                                             "unknown_items": [], "scope_response": {
                                                 "proposal_turn_id": "consultation-1", "choice": "accept"}}},
    ])
    service = RecordingTransport([
        {"action": proposal["action"], "payload": rejected_offer},
        {"action": proposal["action"], "payload": proposal["payload"]},
        {"action": final["action"], "payload": final["payload"]},
        rejected_ontology,
        _ontology_response(), _split_response(),
        eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"),
        {"action": "deploy_rule"},
    ])
    transports = {
        ("openai", "gpt-6.1-terra", "max"): customer,
        ("codex-cli", "gpt-6.2-sol", "ultra"): service,
    }
    monkeypatch.setattr(cli, "_make_transport", lambda args, root: transports.pop(
        (args.provider, args.model, args.reasoning_effort)
    ))

    def unexpected_http(*args, **kwargs):
        pytest.fail("--offline must skip enrichment HTTP")

    monkeypatch.setattr(enrichment, "fetch_https", unexpected_http)
    monkeypatch.setattr(enrichment, "fetch_pinned_https", unexpected_http)
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    output = tmp_path / "run"
    assert main([
        "run-pipeline", "--sources", str(manifest), "--config", str(config_path),
        "--holdout", str(holdout), "--holdout-sha256", sha256(holdout.read_bytes()).hexdigest(),
        "--customer-card", str(card), "--customer-provider", "openai", "--customer-model", "gpt-6.1-terra",
        "--customer-reasoning-effort", "max", "--provider", "codex-cli", "--model", "gpt-6.2-sol",
        "--reasoning-effort", "ultra", "--output-dir", str(output), "--offline", "--skip-holdout",
        "--intake-max-attempts", "2",
    ]) == 0
    assert _read_json(output / "05_splits" / "execution_contract.json")["history_policy"] is None
    assert not transports
    customer_messages = json.dumps([context.messages for context in customer.contexts])
    service_messages = json.dumps([context.messages for context in service.contexts])
    assert len(customer.contexts) == 4
    assert len(service.contexts) == 9
    assert "customer-card-only" in customer_messages
    assert "customer-card-only" not in service_messages
    assert "sealed-item" not in customer_messages + service_messages
    assert "invalid-provider-output" not in customer_messages + service_messages
    assert "previous_validation_error" not in service.contexts[2].messages[1][1]
    assert "previous_validation_error" not in customer.contexts[2].messages[1][1]
    for contexts, attempts_dir, code, reason in (
        (customer.contexts[:2], output / "02_consultation" / "customer_attempts",
         "LLM_SCHEMA_INVALID", "invalid_json"),
        (customer.contexts[2:4], output / "02_consultation" / "customer_attempts",
         "LLM_SEMANTIC_INVALID", "empty_customer_utterance"),
        (service.contexts[:2], output / "02_consultation" / "service_attempts",
         "LLM_SEMANTIC_INVALID", "invalid_source_turn_ids"),
        (service.contexts[3:5], output / "03_ontology" / "service_attempts",
         "LLM_SEMANTIC_INVALID", "ontology_conversion_invalid"),
    ):
        original, retry = [json.loads(context.messages[1][1]) for context in contexts]
        feedback = retry.pop("previous_validation_error")
        assert set(feedback) == {"code", "reason", "hint"}
        assert (feedback["code"], feedback["reason"]) == (code, reason)
        assert feedback["hint"]
        assert retry == original
        results = [_read_json(path) for path in attempts_dir.glob("*.result.json")]
        [failed] = [result for result in results if result.get("validation_error") == feedback]
        assert failed["status"] == "completed"
        if code == "LLM_SCHEMA_INVALID":
            assert failed["provider_request_id"] == "retry-request"
            assert failed["actual_model"] == "retry-model"
            assert failed["input_tokens"] == 9
            assert failed["output_tokens"] == 4
    transcript = _read_json(output / "02_consultation" / "transcript.json")
    assert [turn["turn_id"] for turn in transcript] == ["customer-1", "consultation-1", "customer-2"]
    consultation_receipt = _read_json(output / "02_consultation" / "consultation_receipt.json")
    assert len(consultation_receipt["customer_calls"]) == len(consultation_receipt["calls"]) == 2
    ontology_receipt = _read_json(output / "03_ontology" / "ontology_receipt.json")
    assert ontology_receipt["envelope"]["payload"]["entities"][0]["meaning"] == "Queue events by item and date"
    assert (output / "private" / "holdout.csv").read_bytes() == holdout.read_bytes()
    assert _read_json(output / "pipeline_summary.json")["holdout"] == {"status": "skipped", "reason": "disabled"}
    assert not list(output.rglob("holdout.json"))


@pytest.mark.parametrize(("response", "expected", "attempts", "options"), [
    ({}, "LLM_SCHEMA_INVALID", 4, {}),
    ({}, "LLM_SCHEMA_INVALID", 2, {"intake_max_attempts": 2}),
    (TransportResult("timeout"), "LLM_TIMEOUT", 4, {}),
    (TransportResult("timeout"), "LLM_TIMEOUT", 2, {"intake_max_attempts": 2}),
    (TransportResult("unavailable"), "LLM_UNAVAILABLE", 2, {"intake_max_attempts": 2}),
    (TransportResult("rate_limited"), "LLM_RATE_LIMITED", 4, {}),
])
def test_first_ontology_turn_stops_at_attempt_limit_or_nonretryable_error(
    tmp_path, monkeypatch, response, expected, attempts, options,
):
    from harness import _pipeline_intake
    from harness._pipeline_intake import run_intake

    delays = []
    monkeypatch.setattr(_pipeline_intake, "sleep", delays.append)
    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    output = tmp_path / "run"
    output.mkdir()
    transport = RecordingTransport([response] * attempts + [_ontology_response()])
    with pytest.raises(BrokerError, match=f"^{expected}$") as raised:
        run_intake(source_paths={"events": data}, primary_table="events", agreement=evidence(),
                   output_dir=output, root=project_root(), service_client=transport, offline=True, **options)

    assert len(transport.contexts) == attempts
    ontology_dir = output / "03_ontology"
    results = [_read_json(path) for path in (ontology_dir / "service_attempts").glob("*.result.json")]
    assert len(results) == attempts
    if expected == "LLM_SCHEMA_INVALID":
        feedback = json.loads(transport.contexts[1].messages[1][1])["previous_validation_error"]
        assert set(feedback) == {"code", "reason", "hint"}
        assert (feedback["code"], feedback["reason"]) == (expected, "invalid_response_shape")
        assert feedback["hint"]
        assert all(result["validation_error"] == feedback for result in results)
        for context in transport.contexts[1:]:
            assert json.loads(context.messages[1][1])["previous_validation_error"] == feedback
    else:
        assert all(result["status"] == response.status for result in results)
        assert all(result["transport_status"] == response.status for result in results)
        assert raised.value.transport_status == response.status
        assert delays == ([] if response.status == "timeout" else [15, 30, 60][:attempts - 1])
        assert all("validation_error" not in result for result in results)
        assert all("previous_validation_error" not in json.loads(context.messages[1][1])
                   for context in transport.contexts)
    assert not (ontology_dir / "ontology_receipt.json").exists()


@pytest.mark.parametrize("status", ["timeout", "unavailable", "rate_limited"])
def test_first_ontology_turn_retries_transient_transport_failure(tmp_path, monkeypatch, status):
    from harness import _pipeline_intake
    from harness._pipeline_intake import run_intake

    delays = []
    monkeypatch.setattr(_pipeline_intake, "sleep", delays.append)
    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    output = tmp_path / "run"
    output.mkdir()
    transport = RecordingTransport([TransportResult(status), _ontology_response()])

    run_intake(source_paths={"events": data}, primary_table="events", agreement=evidence(),
               output_dir=output, root=project_root(), service_client=transport, offline=True, intake_max_attempts=2)

    failed_context, completed_context = transport.contexts
    assert failed_context.messages == completed_context.messages
    assert "previous_validation_error" not in json.loads(completed_context.messages[1][1])
    ontology_dir = output / "03_ontology"
    envelope = _read_json(ontology_dir / "ontology_receipt.json")["envelope"]
    assert envelope["action"] == "propose_ontology"
    results = {path.name: _read_json(path) for path in (ontology_dir / "service_attempts").glob("*.result.json")}
    completed = results.pop(f"{envelope['request_id']}.result.json")
    [failed] = results.values()
    assert (failed["status"], completed["status"]) == (status, "completed")
    assert delays == ([] if status == "timeout" else [15])
    assert "validation_error" not in failed


@pytest.mark.parametrize(("holdout_csv", "message"), [
    ("id,x\n3,5\n", "same columns"),
    ("y,id,x\n0,2,4\n", "share CSV rows"),
])
def test_supplied_static_partitions_are_checked_before_scoring(tmp_path, holdout_csv, message):
    from harness._pipeline_partition import partition_dataset

    development = tmp_path / "development.csv"
    development.write_text("id,x,y\n1,3,0\n2,4,0\n", encoding="utf-8")
    held = tmp_path / "held.csv"
    held.write_text(holdout_csv, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        partition_dataset(development, tmp_path / "run", target="y", holdout_path=held)
    assert not (tmp_path / "run").exists()


def test_offline_attachment_keeps_the_original_holdout_identity(tmp_path):
    from harness._pipeline_intake import IntakeResult, attach_modeling_tables
    from harness._pipeline_partition import partition_dataset
    from harness.contracts.common import canonical_sha256
    from harness.service_ontology.enrichment import enrich_ontology
    from test_approved_local_enrichment import _approval
    from test_ontology_enrichment import _ontology

    source = tmp_path / "source.csv"
    source.write_text(
        "site_id,decision_day,origin,target_on,y\n"
        "001,2024-07-04,2024-07-02T12:00:00Z,2024-07-03T00:00:00Z,1\n"
        "001,2024-07-04,2024-07-03T12:00:00Z,2024-07-04T00:00:00Z,2\n",
        encoding="utf-8",
    )
    output = tmp_path / "run"
    partition = partition_dataset(source, output, target="y", holdout_start="2024-07-03T12:00:00Z")
    approval = _approval(tmp_path)
    agreement = evidence()
    terms = {"accepted_external_tables": [approval.table_id],
             "signal_columns": [{"table_id": approval.table_id, "column": "score"}],
             "outcome_columns": [{"table_id": "events", "column": "y"}]}
    agreement["handoff"]["decision_terms"].update(terms)
    for call in agreement["consultation_receipt"]["calls"]:
        call["envelope"]["payload"]["decision_terms"].update(terms)
        call["envelope_sha256"] = canonical_sha256(call["envelope"])
    enrichment_dir = output / "03_ontology"
    ontology = enrich_ontology(_ontology(), enrichment_dir, offline=True)
    intake = IntakeResult(agreement, ontology, {}, "events", enrichment_dir,
                          enrichment_dir / "operator_data_requests.json", (approval,), "decision",
                          (approval.table_id,), True)
    enriched = attach_modeling_tables(
        intake, partition, output_dir=output, outcome_bindings={"y": {("events", "y"): {"number"}}},
        approved_inputs=["score"],
    )
    assert enriched.metadata["holdout_identity_sha256"] == partition.holdout_sha256
    assert enriched.holdout_sha256 != partition.holdout_sha256
    assert enriched.holdout_path.parent == partition.holdout_path.parent
    assert enriched.development_path.read_text(encoding="utf-8").splitlines()[1].endswith(",1,2")
    assert enriched.holdout_path.read_text(encoding="utf-8").splitlines()[1].endswith(",2,8")
    assert "2024-07-03T12:00:00Z" not in enriched.development_path.read_text(encoding="utf-8")
