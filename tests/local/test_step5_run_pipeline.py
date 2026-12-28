"""Mock providers and worker transport while exercising the full pipeline."""

import csv
import json
import pickle
from pathlib import Path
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


@pytest.mark.parametrize("track", ["rule_first", "blocked_needs_data"])
def test_accepted_non_model_track_ends_with_consultation_report(tmp_path, track):
    from harness.contracts.common import canonical_sha256
    from harness.pipeline import run_pipeline

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    if track == "blocked_needs_data":
        data.write_text("item,day\nonly,2025-01-01\n", encoding="utf-8")
    prepared = evidence()
    for call in prepared["consultation_receipt"]["calls"]:
        call["envelope"]["payload"]["recommended_track"] = track
        call["envelope_sha256"] = canonical_sha256(call["envelope"])
    prepared["handoff"]["recommended_track"] = track
    output = tmp_path / "closed"
    service = RecordingTransport([])
    summary = run_pipeline(data=data, agreement=prepared, output_dir=output, service_client=service,
                           config=_config(model=False), offline=True)
    assert summary["status"] == track and summary["holdout"]["status"] == "skipped"
    assert summary["llm_usage"]["total"]["tokens"] == summary["llm_usage"]["total"]["calls"] == 0
    assert summary["stages"]["customer_report"]["llm_usage"]["calls"] == 0
    assert not service.contexts and not (output / "03_ontology").exists()
    assert not (output / "05_splits").exists()
    assert not (output / "07_design_run").exists()
    report = _read_json(output / "08_report/customer_report.json")
    assert not report["holdout_scored"] and not report["deployment_recommendation"]
    for suffix in ("md", "html"):
        text = (output / f"08_report/customer_report.{suffix}").read_text(encoding="utf-8")
        assert prepared["handoff"]["proposed_direction"] in text and "성적표" not in text
    prepared["handoff"]["proposed_direction"] = "Changed after acceptance"
    with pytest.raises(ValueError, match="differs from the accepted consultation"):
        run_pipeline(data=data, agreement=prepared, output_dir=tmp_path / "changed", service_client=service,
                     config=_config(model=False), offline=True)


def test_pipeline_accounts_for_failed_response_without_double_counting_usage(tmp_path):
    from harness.broker import OpenAIResponsesTransport
    from harness.broker.release import canonical_json
    from harness.pipeline import run_pipeline

    request = {}

    def create(**kwargs):
        request.update(kwargs)
        return SimpleNamespace(status="incomplete", usage=SimpleNamespace(
            input_tokens=51, output_tokens=14, input_tokens_details=SimpleNamespace(cached_tokens=31),
            output_tokens_details=SimpleNamespace(reasoning_tokens=10),
        ))

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    output = tmp_path / "failed"
    client = OpenAIResponsesTransport(
        "test-model", max_output_tokens=100, client_factory=lambda **_: SimpleNamespace(
            responses=SimpleNamespace(create=create)),
    )
    with pytest.raises(BrokerError, match="LLM_INCOMPLETE"):
        run_pipeline(data=data, agreement=evidence(), output_dir=output, service_client=client,
                     config=_config(model=False), no_public_data=True)
    summary = _read_json(output / "pipeline_summary.json")
    assert summary["status"] == "failed"
    total = summary["llm_usage"]["total"]
    assert total == summary["stages"]["intake"]["llm_usage"]
    assert total["failed_calls"] == total["calls"] == 1
    assert total["tokens"] == 65 and total["cached_input_tokens"] == 31 and total["reasoning_output_tokens"] == 10
    assert total["request_bytes"] == len(canonical_json(request["input"]).encode())
    assert total["schema_bytes"] == len(canonical_json(request["text"]["format"]["schema"]).encode())
    assert total["schema_bytes"] < total["original_schema_bytes"]


def test_offline_rejects_live_calls_before_reading_customer_data(tmp_path):
    from harness.pipeline import run_pipeline

    client = RecordingTransport([])
    client.live = True
    with pytest.raises(ValueError, match="--no-public-data"):
        run_pipeline(data=tmp_path / "absent.csv", output_dir=tmp_path / "run", agreement=evidence(),
                     service_client=client, offline=True)
    assert not client.contexts and not (tmp_path / "run").exists()


@pytest.mark.parametrize(("text", "choice"), [
    ("네, 이 제안에 동의합니다. 이대로 진행해 주세요.", "accept"),
    ("이 제안을 수락합니다!", "accept"),
    ("수락", "accept"),
    ("네", "revise"),
    ("동의합니다?", "revise"),
    ("수락합니다. 다만 금요일은 빼 주세요.", "revise"),
    ("이 제안에 동의하지 않아요.", "revise"),
    ("거절", "decline"),
])
def test_interactive_acceptance_requires_a_whole_unconditional_reply(text, choice):
    from harness._pipeline_intake import _customer_reply

    turns = [{"turn_id": "proposal-2", "text": "제안입니다."}]
    reply = _customer_reply(lambda _: text, turns, offer=True)
    assert reply["scope_response"] == {"proposal_turn_id": "proposal-2", "choice": choice}
    assert _customer_reply(lambda _: text, turns, offer=False) == {"utterance": text}


def test_supplement_is_not_labeled_as_an_external_source_and_past_receipts_still_bind():
    from harness.contracts.consultation import matches_consultation_offer, render_consultation_offer

    payload = _customer_offer("customer-1")["payload"]
    payload["enrichment_suggestions"] = ["기존 자료 안에서 두 번째 결과도 검토"]
    shown = render_consultation_offer(payload)
    assert "추가 활용 제안 — 기존 자료" in shown
    old = shown.replace("추가 활용 제안 — ", "확인할 외부 자료 — ")
    for text in (shown, old):
        assert matches_consultation_offer(text, payload)
        assert not matches_consultation_offer(text.replace("두 번째", "세 번째"), payload)


def test_secondary_outcomes_require_a_single_named_primary_and_are_never_inputs(tmp_path):
    from harness.contracts.consultation import DecisionTerms
    from harness.pipeline import _execution_config

    refs = [{"table_id": "records", "column": name} for name in ("extra", "primary")]
    fields = dict(original_option="처리량", keep_original=True, action="인력 준비", decision_time="시작 전",
                  comparison="중앙값", grain_columns=[dict(table_id="records", column="key")],
                  signal_columns=[], outcome_columns=refs, prediction_kind="quantity",
                  accepted_external_tables=[], rejected_external_tables=[])
    terms = DecisionTerms(**fields, alternative_outcomes=refs[:1])
    for invalid in (refs, refs[:1] * 2, [dict(table_id="other", column="extra")]):
        with pytest.raises(ValueError):
            DecisionTerms(**fields, alternative_outcomes=invalid)
    with pytest.raises(ValueError):
        DecisionTerms(**{**fields, "signal_columns": refs[:1]}, alternative_outcomes=refs[:1])
    data = tmp_path / "records.csv"
    data.write_text("x,extra,primary\n1,5,9\n2,6,10\n3,7,11\n")
    package = SimpleNamespace(decision_terms=terms.model_dump(), feature_available_on={}, approved_inputs=["x"],
                              outcome_bindings={"primary": {("records", "primary"): {"integer"}}})
    partition = SimpleNamespace(holdout_start=None, holdout_sha256="unread", metadata={
        "strategy": "kfold", "outcome_sources": {r["column"]: r for r in refs}})
    config = _execution_config({}, package, partition, data)
    assert config["target_col"] == "primary" and config["feature_cols"] == ["x"]
    with pytest.raises(ValueError):
        _execution_config({"target_col": "extra"}, package, partition, data)
    package.decision_terms = {}
    with pytest.raises(ValueError, match="Specify one"):
        _execution_config({}, package, partition, data)


def test_auto_task_uses_development_labels_and_respects_explicit_regression(tmp_path):
    from harness.pipeline import _execution_config

    data = tmp_path / "events.csv"
    data.write_text("count,resolved\n13,0\n7,1\n", encoding="utf-8")
    package = SimpleNamespace(decision_terms={}, outcome_bindings={"resolved": {("events", "resolved"): {"integer"}}},
                              feature_available_on={}, approved_inputs=["count"])
    partition = SimpleNamespace(holdout_start=None, holdout_sha256="unread", metadata={
        "strategy": "kfold", "outcome_sources": {"resolved": {"table_id": "events", "column": "resolved"}}})
    assert _execution_config({}, package, partition, data)["task"] == "binary"
    assert _execution_config({"task": "regression"}, package, partition, data)["task"] == "regression"
    assert _execution_config({"split_mode": "kfold"}, package, partition, data)["split_mode"] == "kfold"
    partition.metadata["observation_key"] = "row_key"
    assert "split_mode" not in _execution_config({"split_mode": "kfold"}, package, partition, data)
    config = _execution_config({"split_mode": "kfold", "task": "regression"}, package, partition, data)
    assert config["split_mode"] == "kfold"
    package.decision_terms = {"prediction_kind": "quantity"}
    assert _execution_config({}, package, partition, data)["task"] == "regression"
    data.write_text("count,resolved\n13,1\n7,2\n2,3\n", encoding="utf-8")
    assert _execution_config({}, package, partition, data)["task"] == "regression"
    package.decision_terms = {"prediction_kind": "category"}
    classified = _execution_config({"split_mode": "kfold"}, package, partition, data)
    assert classified["task"] == "multiclass" and "split_mode" not in classified
    # Studio may find a real identifier instead of generating an observation key.
    del partition.metadata["observation_key"]
    data.write_text("id,count,resolved\nx,13,1\ny,7,2\nz,2,3\n", encoding="utf-8")
    supplied = {"row_id_col": "id", "split_mode": "kfold"}
    classified = _execution_config(supplied, package, partition, data, automatic_static=True)
    assert classified["task"] == "multiclass" and "split_mode" not in classified
    assert classified["row_id_col"] == "id" and classified["feature_cols"] == ["count"]
    assert _execution_config(supplied, package, partition, data)["split_mode"] == "kfold"
    assert partition.metadata["strategy"] == "kfold"
    with pytest.raises(ValueError, match="agreed prediction kind"):
        _execution_config({"task": "regression"}, package, partition, data)


def test_unmapped_critical_slice_reports_a_hold_without_another_consultation(tmp_path):
    from harness.contracts.common import canonical_sha256
    from harness.pipeline import run_pipeline

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    prepared = evidence()
    for call in prepared["consultation_receipt"]["calls"]:
        call["envelope"]["payload"]["decision_terms"]["critical_slices"] = ["busy"]
        call["envelope_sha256"] = canonical_sha256(call["envelope"])
    prepared["handoff"]["decision_terms"]["critical_slices"] = ["busy"]
    client = RecordingTransport([_ontology_response(), _split_response()])
    output = tmp_path / "run"
    summary = run_pipeline(data=data, agreement=prepared, service_client=client, output_dir=output,
                           config=_config(model=False), max_attempts=1, offline=True)
    assert summary["status"] == "evaluation_criteria_unresolved"
    assert len(client.contexts) == 2 and summary["holdout"]["status"] == "skipped"
    assert summary == _read_json(output / "pipeline_summary.json")
    assert "busy" in (output / "08_report/customer_report.md").read_text(encoding="utf-8")
    assert not (output / "07_design_run").exists()


def test_insufficient_validation_rows_retries_then_explains_the_unscored_plan(tmp_path):
    from harness.pipeline import run_pipeline

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    client = RecordingTransport([_ontology_response(), _split_response(), _split_response()])
    output = tmp_path / "run"
    summary = run_pipeline(data=data, agreement=evidence(), service_client=client, output_dir=output,
                           config=_config(model=False), max_attempts=2, split_min_val_rows=100000, offline=True)
    assert summary["status"] == "evaluation_criteria_unresolved" and summary["holdout"]["status"] == "skipped"
    assert len(client.contexts) == 3
    report = _read_json(output / "08_report/customer_report.json")
    assert not report["holdout_scored"] and not (output / "07_design_run").exists()
    evidence_text = report["limitations"][0]
    assert "2회" in evidence_text and "100,000건" in evidence_text and "부족한 구간" in evidence_text
    assert "다시 평가" in evidence_text
    assert "100,000건" in (output / "08_report/customer_report.md").read_text(encoding="utf-8")


def test_ontology_cannot_reopen_customer_conversation(tmp_path):
    from harness.pipeline import run_pipeline

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    output = tmp_path / "closed"
    customer = RecordingTransport([])
    question = "Which review is approved?"
    service = RecordingTransport([{"action": "request_clarification", "payload": {
        "entities": [], "relationships": [], "open_questions": [question]}}])
    prepared = evidence()
    handoff = prepared.pop("handoff")  # The final broker envelope already contains the accepted terms.
    summary = run_pipeline(data=data, agreement=prepared, output_dir=output, service_client=service,
                           customer_client=customer, config=_config(model=False), offline=True)
    assert summary["status"] == "blocked_needs_data" and summary["holdout"]["status"] == "skipped"
    assert not customer.contexts and len(service.contexts) == 1
    assert _read_json(output / "02_consultation/transcript.json") == evidence()["transcript"]
    assert _read_json(output / "02_consultation/design_agreement.json")["handoff"] == handoff
    assert question in _read_json(output / "08_report/customer_report.json")["limitations"]
    assert not (output / "04_package").exists()


def test_blocking_gap_prevents_recommendation_even_with_a_perfect_rule(tmp_path):
    from harness.pipeline import run_pipeline

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    proposal = _ontology_response()
    payload = proposal["payload"]
    payload["actions"] = [{"action_id": "inspect", "entity_name": "events", "decision_time": "07:00 Asia/Seoul",
                           "description": "inspect queue", "target_property": "resolved"}]
    payload["gaps"][0].update(blocks_decisions=["inspect"], description="Staffing is required for inspection.")
    service = RecordingTransport([proposal])
    output = tmp_path / "run"
    summary = run_pipeline(data=data, agreement=evidence(), output_dir=output, service_client=service,
                           config=_config(model=False), offline=True)
    assert summary["status"] == "blocked_needs_data" and summary["holdout"]["status"] == "skipped"
    assert len(service.contexts) == 1 and not (output / "07_design_run").exists()
    report = _read_json(output / "08_report/customer_report.json")
    assert not report["deployment_recommendation"]
    assert any(payload["gaps"][0]["description"] in text for text in report["limitations"])


@pytest.mark.parametrize("reason", ["ontology_outcome_role_conflict", "ontology_publication_clock_conflict"])
def test_ontology_repairs_local_package_mismatch_without_reopening_consultation(tmp_path, monkeypatch, reason):
    from harness.pipeline import run_pipeline

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    data, output = tmp_path / "events.csv", tmp_path / "run"
    _write_dataset(data, model=False, outcome_delay=2)
    proposal = _ontology_response()
    entities = proposal["payload"]["entities"]
    entities[0]["meaning"] = "private-rejected-proposal"
    if reason == "ontology_outcome_role_conflict":
        entities[0]["properties"][-1] = _property("resolved", role="metadata", availability="after_outcome")
        entities[0]["properties"].append(_property("done_on", role="outcome", availability="after_outcome"))
    else:
        entities.append(dict(entities[0], name="other", source_table_id="events", available_at_column="done_on",
                             properties=[_property("count")]))
    service = RecordingTransport([proposal, _ontology_response(), _split_response(),
                                  eda_turn("read_file", path="search_data.csv", end_line=3),
                                  eda_turn("finish"), {"action": "deploy_rule"}])
    summary = run_pipeline(data=data, agreement=evidence(), output_dir=output, service_client=service,
                           config=_config(model=False), offline=True, intake_max_attempts=2)
    assert summary["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"
    first, retry, split = service.contexts[:3]
    assert [context.role for context in (first, retry, split)] == ["ontology", "ontology", "split_designer"]
    assert not first.is_recovery and retry.is_recovery and not split.is_recovery
    payload = json.loads(retry.messages[1][1])
    feedback = payload.pop("previous_validation_error")
    assert payload == json.loads(first.messages[1][1])
    assert feedback["reason"] == reason and feedback["hint"]
    assert "private-rejected-proposal" not in str(retry.messages) and "sealed-item" not in str(retry.messages)
    assert _read_json(output / "02_consultation/design_agreement.json")["handoff"] == evidence()["handoff"]
    package = _read_json(output / "04_package/design_package.json")
    assert package["outcome_columns"] == ["resolved"] and package["feature_available_on"]["count"] == "known_on"


@pytest.mark.parametrize("invalid_key", ["duplicate", "missing"])
def test_materialized_entity_requires_real_composite_key(tmp_path, invalid_key):
    from harness._pipeline_intake import run_intake

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    records = list(csv.reader(data.read_text(encoding="utf-8").splitlines()))
    records[2][:2] = records[1][:2] if invalid_key == "duplicate" else ["  ", records[2][1]]
    with data.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(records)
    with pytest.raises(BrokerError) as error:
        run_intake(source_paths={"events": data}, primary_table="events", agreement=evidence(),
                   output_dir=tmp_path, root=project_root(), service_client=RecordingTransport([_ontology_response()]),
                   offline=True, intake_max_attempts=1)
    assert error.value.reason == "ontology_entity_key_invalid"
    assert not (tmp_path / "03_ontology" / "service_ontology.yaml").exists()


def test_validated_relationship_cannot_claim_unique_keys_when_values_repeat(tmp_path):
    from harness._pipeline_intake import run_intake

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    proposal = _ontology_response()
    proposal["payload"]["relationships"] = [{
        "left_entity": "events", "right_entity": "events", "left_columns": ["count"], "right_columns": ["count"],
        "expected_cardinality": "one_to_one", "status": "validated", "evidence": "Claimed unique counts.",
        "temporal_condition": None,
    }]
    with pytest.raises(BrokerError) as error:
        run_intake(source_paths={"events": data}, primary_table="events", agreement=evidence(),
                   output_dir=tmp_path, root=project_root(), service_client=RecordingTransport([proposal]),
                   offline=True, intake_max_attempts=1)
    assert error.value.reason == "ontology_relationship_key_invalid"


def test_ontology_publication_clock_survives_linkml_and_masks_future_inputs(tmp_path, monkeypatch):
    from harness.model_lab.design_package import build_execution_contract, load_design_package
    from harness.pipeline import run_pipeline
    from harness.service_ontology.linkml_store import load_linkml_ontology

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    records = list(csv.reader(data.read_text(encoding="utf-8").splitlines()))
    records[12][2] = "2025-01-17"  # the January 12 value arrived five days after prediction
    with data.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(records)
    config = _config(model=False)
    del config["available_on_col"]
    transport = RecordingTransport([
        _ontology_response(), _split_response(),
        eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"), {"action": "deploy_rule"},
    ])
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    output = tmp_path / "run"
    run_pipeline(data=data, agreement=evidence(), output_dir=output, service_client=transport,
                 config=config, offline=True, evaluate_holdout=False)
    ontology = load_linkml_ontology(output / "03_ontology/service_ontology.yaml")
    assert ontology.entities[0].available_at_column == "known_on"
    package = load_design_package(output / "04_package/design_package.json")
    contract = _read_json(output / "05_splits/execution_contract.json")
    assert contract["feature_available_on"] == package.feature_available_on == {"count": "known_on"}
    with (output / "07_design_run/search_workspace/search_data.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[11]["count"] == "" and float(rows[10]["count"]) == float(records[11][4])
    with pytest.raises(ValueError, match="cannot override agreed publication clocks"):
        build_execution_contract(package, {**config, "feature_available_on": {"count": "day"}})


@pytest.mark.parametrize("decision", ["deploy_ml", "deploy_rule"])
@pytest.mark.parametrize("use_maturity_lag", [False, True])
@pytest.mark.parametrize("external", [False, True, "crossed"])
def test_run_pipeline_seals_scores_and_exports_a_customer_report(tmp_path, monkeypatch, decision, use_maturity_lag, external):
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
    options, opens = {}, []
    if external:
        with data.open(encoding="utf-8", newline="") as stream:
            header, *rows = csv.reader(stream)
        cutoff = (HOLDOUT_START - date(2025, 1, 1)).days
        sealed = tmp_path / "sealed.csv"
        external_rows = rows[cutoff - 1:] if external == "crossed" else rows[cutoff:]
        for path, records in ((data, rows[:cutoff - 2]), (sealed, external_rows)):
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(records)
        digest = sha256(sealed.read_bytes()).hexdigest()
        options = {"holdout": sealed, "holdout_sha256": digest, "holdout_start": HOLDOUT_START.isoformat()}
        original_open = Path.open

        def check_open(path, *args, **kwargs):
            if path == sealed:
                opens.append(path)
                ticket = _read_json(tmp_path / "ledger" / "holdouts" / f"{digest}.json")
                assert ticket["status"] == "pending"
                assert ticket["seal"]["holdout_sha256"] == digest
                assert (output / "07_design_run" / ("confirmation" if model else "rule_evaluation") / "manifest.json").exists()
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", check_open)
    inputs = dict(
        data=data, agreement=agreement, output_dir=output, service_client=transport,
        config=config, offline=True, max_attempts=1,
        design_budget=DesignBudget(max_turns=2, allow_library_install=False),
        **options,
    )
    if external == "crossed":
        from harness.model_lab import referee
        monkeypatch.setattr(referee, "_score_holdout", lambda *a, **k: pytest.fail("invalid external partition was scored"))
        with pytest.raises(ValueError, match="cross the registered holdout time boundary"):
            run_pipeline(**inputs)
        assert opens == [sealed]
        assert not (output / "private" / "holdout.csv").exists()
        assert _read_json(tmp_path / "ledger" / "holdouts" / f"{digest}.json")["status"] == "pending"
        frozen = output / "07_design_run" / ("confirmation" if model else "rule_evaluation")
        assert not (frozen / "holdout.json").exists()
        with pytest.raises(ValueError, match="outcome is unknown"):
            referee.freeze_and_evaluate_holdout(frozen, sealed, approve_rule=not model)
        assert opens == [sealed]
        return
    summary = run_pipeline(**inputs)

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
    if external:
        assert opens == [sealed] and not private.exists()
        assert _read_json(tmp_path / "ledger" / "holdouts" / f"{digest}.json")["status"] == "committed"
        assert _read_json(splits / "data_partition.json")["holdout_rows"] is None
    else:
        assert b"sealed-item" in private.read_bytes()
    assert b"sealed-item" not in (splits / "development.csv").read_bytes()
    contract = _read_json(splits / "execution_contract.json")
    recipe = _read_json(splits / "recipe.json")
    assert contract["target_source"] == {"table_id": "events", "column": "resolved"}
    assert contract["history_policy"] == recipe["history_policy"] == "rolling_observed"
    assert recipe["holdout_sha256"] == (digest if external else sha256(private.read_bytes()).hexdigest())
    assert recipe["gate"] == {}
    assert _read_json(splits / "data_partition.json")["crossing_rows_excluded"] == (0 if external else 2)
    if use_maturity_lag:
        assert contract["target_maturity_days"] == recipe["target_maturity_days"] == 2
        assert "target_on_col" not in recipe
        if not external:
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
    if verdict == "deploy_rule":
        assert report_step["input_template"] == "08_report/input_template.csv"
        with (output / report_step["input_template"]).open(encoding="utf-8-sig", newline="") as stream:
            header, = csv.reader(stream)
        assert "count" in header and "resolved" not in header and "done_on" not in header
        assert 'href="input_template.csv" download' in page
        assert report["prediction_command"].startswith("harness predict")
    else:
        assert "input_template" not in report_step
        assert not (reports / "input_template.csv").exists()
        assert "input_template.csv" not in page
        assert report["prediction_command"] is None
    markdown = (output / report_step["md"]).read_text(encoding="utf-8")
    assert markdown.startswith("# ")
    assert "다음 단계" in markdown and "평균 오차" in markdown
    assert "성적표" not in markdown and "harness predict" not in page
    assert '<html lang="ko">' in page
    assert report["pre_holdout_recommendation"] == decision
    assert report["recommendation_code"] == report["deployment_recommendation"] == verdict
    assert report["holdout_scored"] is True
    assert [request["priority"] for request in report["operator_requests"]] == ["high_value_enrichment"]
    settlement = "2일 후에 결과가 확정" if use_maturity_lag else "‘done_on’ 열"
    assert settlement in report["timestamp_notice"]
    assert "done_on" not in page and "published_at" not in page
    assert "published_at" in report["operator_requests"][0]["required_columns"]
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
    assert "최종 평가가 남았습니다" in content and "기존 절차를 유지하세요" in content
    assert list(markdown.parent.iterdir()) == [markdown]


def test_design_token_limit_is_reported_separately_from_missing_data(tmp_path, monkeypatch):
    from harness.pipeline import run_pipeline

    data = tmp_path / "events.csv"
    _write_dataset(data, model=True, outcome_delay=2)
    transport = RecordingTransport([
        _ontology_response(), _split_response(),
        eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"),
    ])
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    output = tmp_path / "pipeline"
    summary = run_pipeline(
        data=data, agreement=evidence(), output_dir=output, service_client=transport,
        config=_config(model=True), offline=True, design_budget=DesignBudget(max_tokens=0),
    )
    assert len(transport.contexts) == 4
    assert summary["holdout"] == {"status": "skipped", "reason": "token_budget_exhausted"}
    assert summary["stages"]["design_run"]["tokens_used"] == 0
    report = _read_json(output / summary["stages"]["customer_report"]["json"])
    assert report["recommendation_code"] == "research_budget_exhausted"
    assert any("토큰 한도" in reason for reason in report["limitations"])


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
    assert summary["study_decision"]["status"] == "not_available"
    assert summary["stages"]["study_decision"]["llm_usage"]["calls"] == 0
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
    assert "최종 예측을 준비하지 못했습니다" in page
    assert "적용 보류" in page and "input_template.csv" not in page
    assert "private final fit detail" not in page


def _customer_offer(turn, *, revised=False):
    terms = evidence()["handoff"]["decision_terms"]
    terms.update(original_option="점검할 대기열을 정하고 싶어요.", action="아침에 처리 건수 점검",
                 comparison="전날 대기 건수와 비교", capacity=2 if revised else 3,
                 error_asymmetry="놓침은 헛경보보다 4배 부담", critical_slices=["월요일"])
    return {"action": "propose_scope_adjustment", "payload": {
        "source_turn_ids": ["customer-1", turn] if turn != "customer-1" else [turn],
        "data_evidence_ids": ["data-profile"], "recommended_track": "predictive_modeling",
        "proposed_direction": ("점검 한도를 2건으로 바꾸고 오늘 처리량을 예측합니다."
                               if revised else "오늘 처리량을 예측해 점검 순서를 정합니다."),
        "proposed_grain": "품목별 하루", "decision_terms": terms,
        "adjustment_reason": "customer_revision" if revised else "added_value",
        "accepted_terms": ["점검 한도를 2건으로 설정합니다."] if revised else ["최대 3건을 점검합니다."],
        "rejected_terms": ["자동 배정"], "excluded_inputs": ["done_on"],
        "data_limitations": ["직원별 근무 시간은 기록되지 않음"], "open_hypotheses": ["점검에 따른 지연 감소"],
        "questions": ["수정한 조건으로 진행할까요?" if revised else "이 범위로 진행할까요?"], "open_questions": [],
    }}


def _customer_handoff(offer, turn):
    payload = dict(offer["payload"])
    del payload["questions"]
    payload.update(source_turn_ids=[*payload["source_turn_ids"], turn], customer_brief="대기열 점검",
                   ready_for_training=False, ready_for_ontology=True)
    return {"action": "submit_consultation_handoff", "payload": payload}


def test_simulator_acceptance_is_bound_to_the_last_formal_offer(tmp_path):
    from harness._pipeline_intake import run_intake

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    offer = _customer_offer("customer-2")
    offer["payload"]["recommended_track"] = "rule_first"
    question = {"action": "ask_questions", "payload": {
        "source_turn_ids": ["customer-1"], "open_questions": [],
        "questions": ["점검이 필요합니다.\n아침에 확인하시나요?", "처리 한도가 있나요?"],
    }}
    service = RecordingTransport([question, offer])

    def reply(text, proposal_id=None):
        payload = {"utterance": text, "can_answer": True, "unknown_items": []}
        if proposal_id:
            payload["scope_response"] = {"proposal_turn_id": proposal_id, "choice": "accept"}
        return {"action": "customer_turn", "payload": payload}

    customer = RecordingTransport([
        reply(offer["payload"]["decision_terms"]["original_option"]),
        reply("네, 아침에 3건만 합니다.", "consultation-1"),
        reply("네.", "consultation-1"), reply("수락합니다.", "consultation-2"),
    ])
    run_intake(source_paths={"events": data}, primary_table="events", output_dir=tmp_path, root=project_root(),
               service_client=service, customer_client=customer, customer_card={"case_id": "events"},
               offline=True, intake_max_attempts=2)
    directory = tmp_path / "02_consultation"
    turns = _read_json(directory / "transcript.json")
    assert [turn["turn_id"] for turn in turns] == [
        "customer-1", "consultation-1", "customer-2", "consultation-2", "customer-3",
    ]
    assert turns[1]["text"] == "점검이 필요합니다. 아침에 확인하시나요?\n처리 한도가 있나요?"
    assert "scope_response" not in turns[2] and turns[2]["text"] == "네, 아침에 3건만 합니다."
    assert turns[-1]["scope_response"] == {"proposal_turn_id": "consultation-2", "choice": "accept"}
    assert len(service.contexts) == 2
    contexts = [json.loads(ctx.messages[1][1]) for ctx in customer.contexts]
    assert [ctx["proposal_turn_id"] for ctx in contexts] == [None, None, "consultation-2", "consultation-2"]
    assert contexts[-1]["previous_validation_error"]["reason"] == "invalid_customer_scope_response"
    receipt = _read_json(directory / "consultation_receipt.json")
    assert receipt["handoff_accepted"] and receipt["calls"][-1]["envelope"]["source"] == "accepted_offer"


@pytest.mark.parametrize(("allow", "offline", "restricted", "has_clock"), [
    (True, False, False, True), (False, False, False, True), (True, True, False, True),
    (True, False, True, True), (True, False, False, False),
])
def test_interactive_public_research_uses_project_consent_after_acceptance(tmp_path, allow, offline, restricted, has_clock):
    from urllib.parse import parse_qs, urlsplit

    from harness._pipeline_intake import run_intake

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    offer = _customer_offer("customer-1")
    terms = offer["payload"]["decision_terms"]
    terms["approved_public_sources"] = ["macro_indicator"] if allow else ["crossref", "https://example.org/data.csv"]
    if restricted:
        terms["approved_public_sources"].append("https://example.org/data.csv")
        terms["rejected_external_tables"].append("crossref")
        offer["payload"]["rejected_terms"].append("weather_forecast")
    ontology = _ontology_response()
    ontology["payload"].update(decision_grain=offer["payload"]["proposed_grain"], excluded_inputs=["done_on"])
    ontology["payload"]["external_references"] = [{
        "reference_id": "holidays", "status": "candidate", "connector": "public_holidays",
        "parameters": {"country": "US", "date_start": "2025-01-01", "date_end": "2025-01-03"},
        "base_entity": "events", "left_on": ["day"], "right_on": ["calendar_date"],
        "join_keys": ["calendar_date"], "rationale": "National holidays may change queue sizes.",
    }]
    enabled = allow and not offline
    join = enabled and has_clock
    papers = enabled and not restricted
    topic = [{"domain": "retail", "method": "sales_forecasting"}] if papers else []
    service = RecordingTransport([offer, *topic, ontology])
    requests = []
    replies = iter([terms["original_option"], "수락"])

    def answer(_):
        assert not requests and len(service.contexts) <= 1
        return next(replies)

    def fetch(url):
        request = urlsplit(url)
        requests.append(request.hostname)
        if request.hostname == "api.crossref.org":
            assert parse_qs(request.query)["query.bibliographic"] == ["retail sales forecasting"]
            return b'{"message":{"items":[{"DOI":"10.1234/queues","title":["Queueing"]}]}}'
        assert url == "https://date.nager.at/api/v3/PublicHolidays/2025/US"
        return b'[{"countryCode":"US","global":true,"types":["Public"],"date":"2025-01-01"}]'

    intake = run_intake(source_paths={"events": data}, primary_table="events", output_dir=tmp_path,
                        root=project_root(), service_client=service, customer_client=answer, offline=offline,
                        ontology_options={"public_research": allow, "fetcher": fetch}, intake_max_attempts=1,
                        has_decision_clock=has_clock)
    approved = set(intake.agreement["handoff"]["decision_terms"].get("approved_public_sources") or ())
    expected = {"public_holidays", "macro_indicator", "weather_forecast", "crossref"} if enabled else set()
    assert approved == (expected - {"crossref", "weather_forecast"} if restricted else expected)
    assert requests == (["api.crossref.org"] if papers else []) + (["date.nager.at"] if join else [])
    assert [ctx.schema_name for ctx in service.contexts[1:-1]] == (["PublicResearchTopic"] if papers else [])
    assert ("domain_literature" in service.contexts[-1].messages[1][1]) is papers
    assert (intake.ontology.external_references[0].status == "joined") is join
    summary = tmp_path / "03_ontology/public_research_summary.json"
    assert summary.exists() is enabled
    if enabled:
        assert _read_json(summary) == {
            "status": "available" if papers else "skipped", "papers": int(papers),
            "joined": int(join), "blocked": int(not join),
        }


def test_unselected_inputs_return_to_ontology_without_more_customer_questions(tmp_path):
    from harness._pipeline_intake import run_intake
    from harness.model_lab.design_package import build_design_package

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    offer = _customer_offer("customer-1")
    payload = offer["payload"]
    payload.update(proposed_grain="item and day", excluded_inputs=["count"],
                   enrichment_suggestions=["달력 검토", "계절 효과 검토"])
    payload["decision_terms"]["signal_columns"] = []
    missing = _ontology_response()
    missing["payload"]["entities"][0]["properties"] = [_property("resolved", role="outcome", availability="after_outcome")]
    missing["payload"]["external_references"] = [{
        "reference_id": "holidays", "status": "candidate", "connector": "public_holidays",
        "base_entity": "events", "left_on": ["day"], "right_on": ["calendar_date"],
        "join_keys": ["calendar_date"], "rationale": "Optional calendar.",
    }]
    payload["data_evidence_ids"] *= 2
    payload["enrichment_suggestions"] *= 2
    incomplete = _customer_offer("customer-1")
    incomplete["payload"]["decision_terms"]["grain_columns"] = []
    service = RecordingTransport([incomplete, incomplete, offer, missing, missing, _ontology_response()])
    replies = iter([payload["decision_terms"]["original_option"], "수락"])
    intake = run_intake(source_paths={"events": data}, primary_table="events", output_dir=tmp_path,
                        root=project_root(), service_client=service, customer_client=lambda _: next(replies),
                        offline=True, intake_max_attempts=3)
    assert [ctx.role for ctx in service.contexts] == ["consultation"] * 3 + ["ontology"] * 3
    assert "고객 원문과 자료" in service.contexts[2].messages[0][1]
    assert "previous_validation_error" not in service.contexts[3].messages[1][1]
    assert "같은 오류가 반복" not in service.contexts[-2].messages[0][1]
    assert "원본 입력부터 검토" in service.contexts[-1].messages[0][1]
    assert json.loads(service.contexts[-1].messages[1][1])["previous_validation_error"]["reason"] == "no_eligible_inputs"
    assert intake.agreement["handoff"]["excluded_inputs"] == []
    assert build_design_package(ontology=intake.ontology, design_agreement=intake.agreement).approved_inputs == ["count"]


@pytest.mark.parametrize(("outcome", "model"), [
    ("blocked_needs_data", False), ("deploy_rule", False),
    ("pending_operations", False), ("pending_operations", True),
])
def test_recheck_before_stopping_uses_development_only_and_preserves_deployment_gate(
    tmp_path, monkeypatch, outcome, model,
):
    from harness.model_lab.prediction import predict_new_data
    from harness.pipeline import run_pipeline

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    monkeypatch.setattr(kitchen, "_request", _worker)
    data, output = tmp_path / "events.csv", tmp_path / "run"
    _write_dataset(data, model=model, outcome_delay=2)
    config = _config(model=model)
    config["secondary_gates"] = {}
    offer = _customer_offer("customer-1")
    terms = offer["payload"]["decision_terms"]
    terms.update(critical_slices=[], miss_cost=None, false_alarm_cost=None, error_asymmetry=None)
    offer["payload"]["proposed_grain"] = "item and day"
    replies = iter([terms["original_option"], "수락"])

    initial, revised = _ontology_response(), _ontology_response()
    initial["payload"]["entities"][0]["meaning"] = "unrelated-first-draft-text"
    initial["payload"]["actions"] = revised["payload"]["actions"] = [{
        "action_id": "inspect", "entity_name": "events", "decision_time": terms["decision_time"],
        "description": terms["action"], "target_property": "resolved",
    }]
    concern = "품목과 날짜 조합이 중복인지 확인해야 합니다."
    initial["payload"]["gaps"][0].update(blocks_decisions=["inspect"], description=concern)
    condition = "업무에 적용하기 전에 근무표의 확정 시각을 확인하세요."
    if outcome == "pending_operations":
        revised["payload"]["gaps"][0].update(deployment_only=True, description=condition)
    elif outcome == "blocked_needs_data":
        revised["payload"]["gaps"][0].update(blocks_decisions=["inspect"], description="필수 근무표가 없습니다.")
    design = ([
        {"action": "submit_candidate", "source_code": CANDIDATE},
        {"action": "stop_and_promote", "reason": "Checked the linear candidate.", "recommended_bundle_id": "host-selects"},
    ] if model else [{"action": "deploy_rule"}])
    service = RecordingTransport([offer, initial, revised, _split_response(),
                                  eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"), *design])
    summary = run_pipeline(
        data=data, config=config, output_dir=output, service_client=service, customer_client=lambda _: next(replies),
        offline=True, intake_max_attempts=1, max_attempts=1,
        design_budget=DesignBudget(max_turns=2, allow_library_install=False),
    )
    assert summary["status"] == outcome and summary == _read_json(output / "pipeline_summary.json")
    assert [c.role for c in service.contexts[:3]] == ["consultation", "ontology", "ontology"]
    assert sum(c.role == "ontology" for c in service.contexts) == 2
    first, review = service.contexts[1:3]
    assert not first.is_recovery and review.is_recovery
    assert "sealed-item" not in str([c.messages for c in service.contexts])
    assert "unrelated-first-draft-text" not in str(review.messages)
    directory = output / "03_ontology"
    assert _read_json(directory / "before_review.json")["envelope"]["payload"]["gaps"][0]["description"] == concern
    checks = _read_json(directory / "development_checks.json")
    inputs = json.loads(review.messages[1][1])["artifacts"]
    assert [item["content"] for item in inputs if item["kind"] == "development_checks"] == [checks]
    assert checks["prior_concerns"] == [concern]
    table, = checks["tables"]
    assert table["key_columns"] == ["item", "day"] and table["unique_non_null_key"]
    assert table["rows"] == 64 and table["calendar"]["last_date"] == "2025-03-05"
    assert table["outcomes"] == [{"column": "resolved", "missing": 0, "non_missing": 64}]
    assert "item-000" not in str(checks)
    report = _read_json(output / "08_report/customer_report.json")
    assert concern not in report["limitations"]
    if outcome == "blocked_needs_data":
        assert len(service.contexts) == 3 and not (output / "04_package").exists()
        assert summary["holdout"]["status"] == "skipped"
        assert "필수 근무표가 없습니다." in report["limitations"]
        return
    assert summary["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"
    receipt = _read_json(output / summary["stages"]["holdout"]["receipt"])
    assert receipt["deployment_recommendation"] == ("deploy_ml" if model else "deploy_rule")
    assert summary["holdout"]["deployment_recommendation"] == receipt["deployment_recommendation"]
    if outcome == "pending_operations":
        assert summary["deployment_conditions"] == [condition] and summary["deployment_recommendation"] is None
        assert report["recommendation_code"] == outcome and report["holdout_scored"] and report["comparisons"]
        assert condition in report["limitations"] and not (output / "08_report/input_template.csv").exists()
        with pytest.raises(ValueError, match="deployment"):
            predict_new_data(output, data, tmp_path / "predicted.csv")
        assert not (tmp_path / "predicted.csv").exists()
    else:
        assert "deployment_conditions" not in summary and (output / "08_report/input_template.csv").is_file()


@pytest.mark.parametrize("suggested", [False, True])
def test_unavailable_secondary_slice_keeps_overall_evaluation_but_not_release(tmp_path, monkeypatch, suggested):
    from harness.pipeline import run_pipeline

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    data, output = tmp_path / "events.csv", tmp_path / "study"
    _write_dataset(data, model=False, outcome_delay=2)
    offer = _customer_offer("customer-1")
    offer["payload"]["proposed_grain"] = "item and day"
    terms = offer["payload"]["decision_terms"]
    terms.update(critical_slices=["정기 점검일", "혼잡일"], miss_cost=None, false_alarm_cost=None, error_asymmetry=None)
    split = _split_response()
    split["slice_specs"] = [{"slice_id": "혼잡일", "column": "count", "op": "gt", "value": 1}]
    if suggested:
        split["slice_specs"].append({"slice_id": "정기 점검일", "column": "done_on", "op": "eq", "value": "2025-01-25"})
    service = RecordingTransport([offer, _ontology_response(), split, eda_turn("read_file", path="search_data.csv",
                                 end_line=3), eda_turn("finish"), {"action": "deploy_rule"}])
    replies = iter([terms["original_option"], "수락"])
    result = run_pipeline(data=data, config=_config(model=False), output_dir=output, service_client=service,
                          customer_client=lambda _: next(replies), offline=True, max_attempts=1,
                          design_budget=DesignBudget(max_turns=2, allow_library_install=False))
    assert result["status"] == "pending_operations" and result["deployment_recommendation"] is None
    assert result["holdout"]["deployment_recommendation"] == "deploy_rule"
    plan = _read_json(output / "05_splits/split_plan.json")
    assert [item["slice_id"] for item in plan["slice_specs"]] == ["혼잡일"]
    limitation, = result["deployment_conditions"]
    assert "정기 점검일" in limitation and "혼잡일" not in limitation
    assert limitation in _read_json(output / "08_report/customer_report.json")["limitations"]
    assert not (output / "08_report/input_template.csv").exists()


def test_recheck_keeps_timing_and_gap_validation_with_bounded_retries(tmp_path):
    from harness._pipeline_intake import run_intake

    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    offer = _customer_offer("customer-1")
    offer["payload"]["proposed_grain"] = "item and day"
    replies = iter([offer["payload"]["decision_terms"]["original_option"], "수락"])
    clarification = {"action": "request_clarification", "payload": {
        "entities": [], "relationships": [], "open_questions": ["자료의 고유 키를 확인해야 합니다."]}}
    unsafe, inconsistent = _ontology_response(), _ontology_response()
    unsafe["payload"]["entities"][0]["properties"][0]["availability"] = "after_outcome"
    inconsistent["payload"]["gaps"][0].update(deployment_only=True, blocks_decisions=["inspect"])
    service = RecordingTransport([offer, clarification, unsafe, inconsistent, _ontology_response()])
    with pytest.raises(BrokerError) as error:
        run_intake(source_paths={"events": data}, primary_table="events", output_dir=tmp_path,
                   root=project_root(), service_client=service, customer_client=lambda _: next(replies),
                   offline=True, intake_max_attempts=2)
    assert error.value.reason == "invalid_ontology_gap"
    assert [ctx.role for ctx in service.contexts] == ["consultation", "ontology", "ontology", "ontology"]
    retry = json.loads(service.contexts[-1].messages[1][1])
    assert retry.pop("previous_validation_error")["reason"] == "invalid_ontology_input_clock"
    assert retry == json.loads(service.contexts[-2].messages[1][1])
    assert not (tmp_path / "03_ontology/ontology_receipt.json").exists()


def test_interactive_cli_revises_then_closes_consultation(tmp_path, monkeypatch, capsys):
    from harness.cli import main
    from harness.contracts.common import canonical_sha256
    from harness.model_lab import cli
    from harness.model_lab.design_agreement import bind_customer_decision

    data, output = tmp_path / "events.csv", tmp_path / "run"
    _write_dataset(data, model=False)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(_config(model=False)), encoding="utf-8")
    question = "지금은 언제 몇 건을 점검하시나요?"
    first = _customer_offer("customer-2")
    first["payload"]["decision_terms"]["signal_columns"] = []
    changed = _customer_offer("customer-3", revised=True)
    changed["payload"]["questions"] = first["payload"]["questions"]
    changed["payload"]["proposed_direction"] += " count를 입력에 포함합니다."
    delta = {"action": "propose_scope_adjustment", "payload": {
        "proposed_direction": changed["payload"]["proposed_direction"], "questions": changed["payload"]["questions"],
        "changes": [
            {"field": "decision_terms.capacity", "value": 2},
            {"field": "decision_terms.signal_columns", "value": changed["payload"]["decision_terms"]["signal_columns"]},
            {"field": "accepted_terms", "value": changed["payload"]["accepted_terms"]},
        ],
    }}
    service = RecordingTransport([
        {"action": "ask_questions", "payload": {"source_turn_ids": ["customer-1"],
                                               "questions": [question], "open_questions": []}},
        first, delta,
        {"action": "request_clarification", "payload": {"entities": [], "relationships": [],
                                                       "open_questions": ["당시 조회 가능 시각 확인 필요"]}},
        {"action": "request_clarification", "payload": {"entities": [], "relationships": [],
                                                       "open_questions": ["결정 전 확정된 기록이 필요합니다."]}},
    ])
    prompts = []
    replies = ["점검할 대기열을 정하고 싶어요.", "아침 7시에 최대 3건을 점검합니다.",
               "점검 한도를 2건으로 바꿔 주세요. count를 입력에 포함해 주세요.", "수락"]

    def answer(prompt):
        prompts.append(prompt)
        return replies[len(prompts) - 1]

    monkeypatch.setattr("builtins.input", answer)
    monkeypatch.setattr(cli, "_make_transport", lambda args, root: service)
    assert main(["run-pipeline", "--data", str(data), "--config", str(config), "--interactive",
                 "--provider", "codex-cli", "--model", "test", "--offline", "--output-dir", str(output)]) == 0
    assert "customer_report.html" in capsys.readouterr().err
    assert len(prompts) == 4 and "최근" in prompts[0] and question in prompts[1]
    assert all(term in prompts[2] for term in (replies[0], "품목별 하루", "전날 대기 건수와 비교", "월요일",
                                              "놓침 비용", "헛경보 비용", "자동 배정", "done_on", "기록되지 않음",
                                              "점검에 따른 지연 감소", "원안 유지", "거절", "수락"))
    assert "점검 한도를 2건으로" in prompts[3]
    consult = output / "02_consultation"
    receipt = _read_json(consult / "consultation_receipt.json")
    assert receipt["handoff_accepted"] and receipt["customer_source"] == "human"
    assert [ctx.role for ctx in service.contexts] == ["consultation"] * 3 + ["ontology"] * 2
    checks = _read_json(output / "03_ontology/development_checks.json")
    assert checks["prior_concerns"] == ["당시 조회 가능 시각 확인 필요"]
    assert checks["tables"][0]["key_columns"] == ["item", "day"] and checks["tables"][0]["unique_non_null_key"]
    assert service.contexts[-1].is_recovery and "sealed-item" not in str(service.contexts[-1].messages)
    limitations = _read_json(output / "08_report/customer_report.json")["limitations"]
    assert "결정 전 확정된 기록이 필요합니다." in limitations and "당시 조회 가능 시각 확인 필요" not in limitations
    assert all("① 항목명 — 설명" not in ctx.messages[0][1] for ctx in service.contexts)
    assert len(service.contexts[2].schema_json) < len(service.contexts[1].schema_json)
    assert '"column_defaults"' in service.contexts[2].messages[1][1]
    from jsonschema import Draft202012Validator
    Draft202012Validator(json.loads(service.contexts[2].schema_json)).validate(delta)
    merged = receipt["calls"][-2]["envelope"]["payload"]
    assert merged["decision_terms"] == changed["payload"]["decision_terms"]
    assert merged["excluded_inputs"] == []
    assert any("done_on" in note for note in merged["data_limitations"])
    assert merged["rejected_terms"] == first["payload"]["rejected_terms"]
    assert merged["source_turn_ids"] == ["customer-1", "customer-2", "customer-3"]
    assert receipt["calls"][-1]["envelope"]["source"] == "accepted_offer"
    assert "customer_calls" not in receipt and not (consult / "customer_attempts").exists()
    turns = _read_json(consult / "transcript.json")
    assert [turn["text"] for turn in turns[::2]] == replies
    assert turns[4]["scope_response"] == {"proposal_turn_id": "consultation-2", "choice": "revise"}
    assert turns[6]["scope_response"] == {"proposal_turn_id": "consultation-3", "choice": "accept"}
    assert _read_json(consult / "design_agreement.json")["handoff"]["decision_terms"]["capacity"] == 2
    assert _read_json(output / "pipeline_summary.json")["status"] == "blocked_needs_data"
    turns[4]["text"] = "점검 한도만 바꿔 주세요."
    receipt["transcript_prefix_sha256"] = canonical_sha256(turns)
    with pytest.raises(ValueError, match="recorded customer turn"):
        bind_customer_decision(None, consultation_receipt=receipt, transcript=turns)


@pytest.mark.parametrize(("reply", "choice"), [
    ("거절", "decline"), ("원안 유지", "keep_original"), ("수락, 다만 월요일은 빼주세요.", "revise"),
])
def test_customer_decision_requires_explicit_assent_to_last_offer(tmp_path, reply, choice):
    from harness.pipeline import run_pipeline

    data, output = tmp_path / "events.csv", tmp_path / "run"
    _write_dataset(data, model=False)
    offer = _customer_offer("customer-1")
    service = RecordingTransport([offer, _customer_handoff(offer, "customer-2")])
    responses = iter([offer["payload"]["decision_terms"]["original_option"], reply])
    options = dict(data=data, output_dir=output, config=_config(model=False), offline=True,
                   customer_client=lambda prompt: next(responses), service_client=service, intake_max_attempts=1)
    if choice == "decline":
        summary = run_pipeline(**options)
        assert summary["status"] == "declined" and len(service.contexts) == 1
        assert _read_json(output / "pipeline_summary.json") == summary
        assert not (output / "08_report").exists()
    else:
        with pytest.raises(BrokerError) as exc:
            run_pipeline(**options)
        assert exc.value.reason == "handoff_not_accepted"
    consult = output / "02_consultation"
    assert _read_json(consult / "transcript.json")[-1]["scope_response"]["choice"] == choice
    assert not _read_json(consult / "consultation_receipt.json")["handoff_accepted"]
    assert not (consult / "design_agreement.json").exists() and not (output / "03_ontology").exists()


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
    proposal["payload"].update(source_turn_ids=["customer-1"], questions=["Accept this plan?"], open_questions=[],
                               data_evidence_ids=["data-profile"])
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
    digest = sha256(holdout.read_bytes()).hexdigest()
    original_open = Path.open

    def no_holdout_open(path, *args, **kwargs):
        if path == holdout:
            pytest.fail("A skipped external Holdout must not be opened")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_holdout_open)
    assert main([
        "run-pipeline", "--sources", str(manifest), "--config", str(config_path),
        "--holdout", str(holdout), "--holdout-sha256", digest,
        "--customer-card", str(card), "--customer-provider", "openai", "--customer-model", "gpt-6.1-terra",
        "--customer-reasoning-effort", "max", "--provider", "codex-cli", "--model", "gpt-6.2-sol",
        "--reasoning-effort", "ultra", "--output-dir", str(output), "--offline", "--skip-holdout",
        "--intake-max-attempts", "2", "--max-tokens", "30000", "--max-runtime-seconds", "240",
    ]) == 0
    assert _read_json(output / "05_splits" / "execution_contract.json")["history_policy"] is None
    assert not transports
    customer_messages = json.dumps([context.messages for context in customer.contexts])
    service_messages = json.dumps([context.messages for context in service.contexts])
    assert len(customer.contexts) == 4
    assert len(service.contexts) == 8
    summary = _read_json(output / "pipeline_summary.json")
    usage = summary["llm_usage"]
    contexts = [*customer.contexts, *service.contexts]
    assert usage["total"]["calls"] == len(contexts)
    assert usage["total"]["unknown_usage_calls"] == len(contexts) - 1
    assert usage["total"]["known_tokens"] == 13 and usage["total"]["tokens"] is None
    assert usage["total"]["message_bytes"] == sum(len(text.encode()) for ctx in contexts for _, text in ctx.messages)
    assert usage["total"]["schema_bytes"] == sum(len(ctx.schema_json.encode()) for ctx in contexts)
    assert usage["by_schema"]["CustomerTurn"]["calls"] == 4
    assert usage["by_schema"]["CandidateDesignTurn"]["calls"] == 1
    assert summary["stages"]["design_run"]["tokens_used"] == 0
    raw = (output / "llm_attempts.jsonl").read_text(encoding="utf-8")
    attempts = [json.loads(line) for line in raw.splitlines()]
    assert [row["call"] for row in attempts] == list(range(1, len(contexts) + 1))
    assert attempts[0]["input_tokens"] == 9 and attempts[0]["output_tokens"] == 4
    assert attempts[1]["input_tokens"] is None and all(row["seconds"] >= 0 for row in attempts)
    assert all(value not in raw for value in ("customer-card-only", "invalid-provider-output", "retry-request"))
    remaining = json.loads(service.contexts[-1].messages[1][1])["remaining_budget"]
    assert remaining["tokens"] == 30000 and 0 < remaining["runtime_seconds"] <= 240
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
        (service.contexts[2:4], output / "03_ontology" / "service_attempts",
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
    assert not (output / "private" / "holdout.csv").exists()
    assert _read_json(output / "05_splits" / "data_partition.json")["holdout_rows"] is None
    assert _read_json(output / "pipeline_summary.json")["holdout"] == {"status": "skipped", "reason": "disabled"}
    assert not list(output.rglob("holdout.json"))


@pytest.mark.parametrize(("response", "expected", "attempts", "options"), [
    ({}, "LLM_SCHEMA_INVALID", 4, {}),
    ({}, "LLM_SCHEMA_INVALID", 2, {"intake_max_attempts": 2}),
    (TransportResult("timeout"), "LLM_TIMEOUT", 4, {}),
    (TransportResult("timeout"), "LLM_TIMEOUT", 2, {"intake_max_attempts": 2}),
    (TransportResult("unavailable"), "LLM_UNAVAILABLE", 2, {"intake_max_attempts": 2}),
    (TransportResult("rate_limited"), "LLM_RATE_LIMITED", 4, {}),
    (TransportResult("quota_exceeded"), "LLM_QUOTA_EXCEEDED", 1, {}),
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
    partition = partition_dataset(source, output, target="y", time_column="origin", target_on_column="target_on",
                                  holdout_start="2024-07-03T12:00:00Z")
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


def test_openai_responses_interactive_research_to_report(tmp_path, monkeypatch):
    """Exercise strict SDK wire serialization and development reporting without Studio."""
    openai = pytest.importorskip("openai")
    import httpx
    from jsonschema import Draft202012Validator
    from harness.broker import OpenAIResponsesTransport
    from harness.broker.dto import ConsultationStep, OntologyProposal
    from harness.model_lab import referee
    from harness.pipeline import run_pipeline

    data, output = tmp_path / "events.csv", tmp_path / "run"
    _write_dataset(data, model=True, outcome_delay=2)
    config = _config(model=True)
    config["secondary_gates"] = {}
    offer = _customer_offer("customer-1")
    terms = offer["payload"]["decision_terms"]
    terms.update(critical_slices=[], miss_cost=None, false_alarm_cost=None, error_asymmetry=None)
    replies = iter([terms["original_option"], "수락"])
    ontology = _ontology_response()
    offer["payload"]["proposed_grain"] = ontology["payload"]["decision_grain"]
    ontology["payload"]["excluded_inputs"] = offer["payload"]["excluded_inputs"]
    wire_offer = ConsultationStep.model_validate(offer).model_dump(mode="json")
    # Stored receipts omit an unused policy, but the strict provider schema
    # requires the reply to carry the nullable key explicitly.
    wire_offer["payload"]["decision_terms"]["rule_policy"] = None
    responses = iter([
        wire_offer,
        OntologyProposal.model_validate(ontology).model_dump(mode="json"),
        _split_response(), eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"),
        {"action": "submit_candidate", "source_code": CANDIDATE},
        {"action": "stop_and_promote", "reason": "Checked the linear candidate.", "recommended_bundle_id": "host-selects"},
    ])
    calls = []

    def respond(request):
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert request.headers["Authorization"] == "Bearer local-fixture"
        body = json.loads(request.content)
        assert body["store"] is False and body["reasoning"]["effort"] == "high"
        assert not {"tools", "previous_response_id", "conversation"} & body.keys()
        assert b"sealed-item" not in request.content and b"local-fixture" not in request.content
        form = body["text"]["format"]
        assert form["type"] == "json_schema" and form["strict"] is True
        calls.append(form["name"])
        payload = next(responses, None)
        if payload is None:
            pytest.fail("Unexpected extra API call")
        schema = form["schema"]
        if form["name"] == "CandidateDesignTurn":
            if payload.get("recommended_bundle_id") == "host-selects":
                payload = {**payload, "recommended_bundle_id":
                           json.loads(body["input"][1]["content"])["exploration_status"]["best_bundle_id"]}
            payload = dict.fromkeys(schema["properties"]) | payload
        errors = list(Draft202012Validator(schema).iter_errors(payload))
        if errors:
            pytest.fail(errors[0].message)
        return httpx.Response(200, json={
            "id": "resp_local", "object": "response", "status": "completed", "model": body["model"],
            "usage": {"input_tokens": 75, "output_tokens": 25, "total_tokens": 100,
                      "input_tokens_details": {"cached_tokens": 30}, "output_tokens_details": {"reasoning_tokens": 5}},
            "output": [{"type": "reasoning", "id": "rs_local", "summary": []}, {
                "type": "message", "id": "msg_local", "status": "completed", "role": "assistant",
                "content": [{"type": "output_text", "text": json.dumps(payload, ensure_ascii=False), "annotations": []}],
            }],
        })

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    monkeypatch.setattr(kitchen, "_request", _worker)

    def unexpected_scoring(*args, **kwargs):
        pytest.fail("Only Studio may run an official evaluation with a live transport")

    monkeypatch.setattr(referee, "freeze_and_evaluate_holdout", unexpected_scoring)
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        transport = OpenAIResponsesTransport(
            "fixture-model", api_key="local-fixture", max_output_tokens=16000, reasoning_effort="high",
            client_factory=lambda **options: openai.OpenAI(http_client=http, **options),
        )
        summary = run_pipeline(
            data=data, config=config, output_dir=output, service_client=transport,
            customer_client=lambda _: next(replies), no_public_data=True, max_attempts=1, intake_max_attempts=1,
            search_eda_max_turns=2, evaluate_holdout=False,
            design_budget=DesignBudget(max_turns=2, allow_library_install=False),
        )
    assert calls == ["ConsultationStep", "OntologyProposal", "SplitPlanProposal", "SearchEDATurn", "SearchEDATurn",
                     "CandidateDesignTurn", "CandidateDesignTurn"]
    assert summary["status"] == "ready_for_holdout"
    assert summary["holdout"] == {"status": "skipped", "reason": "disabled"}
    assert summary["deployment_recommendation"] is None
    assert "receipt" not in summary["stages"]["holdout"]
    assert "study_decision" not in summary and "study_decision" not in summary["stages"]
    assert summary["stages"]["customer_report"]["narrative"] == "not_approved"
    for ext in ("json", "md", "html"):
        assert (output / f"08_report/customer_report.{ext}").is_file()
    assert summary["llm_usage"]["total"]["tokens"] == 100 * len(calls)
    assert summary["llm_usage"]["total"]["cached_input_tokens"] == 30 * len(calls)
    assert summary["llm_usage"]["total"]["reasoning_output_tokens"] == 5 * len(calls)
    assert not (output / "08_report/input_template.csv").exists()
    assert "local-fixture" not in json.dumps(summary)
