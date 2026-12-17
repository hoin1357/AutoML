"""Studio's execution-role gate. No provider, fitting, or evaluation runs."""
from dataclasses import replace
from hashlib import sha256
import json

import pytest

from harness import pipeline, studio_worker as worker
from harness._artifact_io import read_json
from harness.broker import RoleContext, TransportResult
from harness.contracts.common import canonical_sha256
from harness.model_lab import referee
from harness.model_lab.orchestration import rule_selection
from test_step5_run_pipeline import design_context
from test_studio_worker import _project, _research_service

pytestmark = pytest.mark.local_contract


@pytest.mark.parametrize("metered", [False, True])
def test_missing_usage_cannot_release_rule_for_official_evaluation(tmp_path, monkeypatch, metered):
    meta = dict(_project(tmp_path), provider="codex-cli", model="synthetic", research_mode="guided",
                public_research=False, max_tokens=100_000)
    worker.atomic_json(tmp_path / "meta.json", meta)
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    service = _research_service()
    service.live = True
    original = service.send

    def send(context):
        result = original(context)
        if context.role == "model_design":
            assert json.loads(result.output)["action"] == "deploy_rule"
            if not metered:
                return replace(result, input_tokens=None, output_tokens=None)
        return result

    monkeypatch.setattr(service, "send", send)
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    answers = iter(["아침 7시에 최대 3건을 점검합니다.", "수락"])

    def answer(_):
        turn = read_json(tmp_path / "state.json")["turn"]
        worker.atomic_json(tmp_path / f"reply-{turn}.json", {"text": next(answers)})

    monkeypatch.setattr(worker, "sleep", answer)
    # Stub the Search result at the exact named-rule interface; do not compute a score.
    def search_facts(recipe, development, policy, agreement_sha256):
        assert policy["allowed_fallback_rule_ids"] == ["constant_median"]
        return {
            "strongest_baseline": "constant_median", "development_sha256": sha256(development.read_bytes()).hexdigest(),
            "choice_evidence": {
                "version": "studio-explicit-rule.v2", "agreement_sha256": agreement_sha256,
                "policy_sha256": canonical_sha256(policy), "comparison_rule_id": "constant_median",
                "comparison_score": 1.25, "eligible_rules": {"constant_median": 1.25}, "primary_metric": "mae",
            },
        }

    monkeypatch.setattr(rule_selection, "measure", search_facts)
    dispatches = []

    def observe_explicit_freeze(recipe, development, output, package, choice):
        assert choice["recommended_rule_id"] == "constant_median"
        dispatches.append("attempted_freeze")
        raise RuntimeError("synthetic sentinel before final fitting or scoring")

    monkeypatch.setattr(rule_selection, "freeze", observe_explicit_freeze)
    monkeypatch.setattr(referee, "freeze_search_rule", lambda *a, **kw: pytest.fail("no implicit rule path"))
    monkeypatch.setattr(referee, "freeze_and_evaluate_holdout", lambda *a, **kw: pytest.fail("must never score"))
    # Only the execution path matters: this is not a report quality or rendering test.
    monkeypatch.setattr(worker, "_report_interruption", lambda *a: None)
    monkeypatch.setattr(pipeline, "_finish_pipeline",
                        lambda output, summary, status, *a, **kw: {**summary, "status": status})
    assert worker.run(tmp_path, {}) == 1
    assert dispatches == (["attempted_freeze"] if metered else [])
    assert read_json(tmp_path / "run/pipeline_summary.json")["research_execution_policy"] == "llm-owned-v1"
    result = read_json(tmp_path / "run/07_design_run/design_result.json")
    assert result["status"] == ("deploy_rule" if metered else "transport_failed")
    journal = [json.loads(line) for line in (tmp_path / "run/llm_attempts.jsonl").read_bytes().splitlines()]
    assert len([c for c in service.contexts if c.role == "model_design"]) == 1
    final, = [row for row in journal if row["role"] == "model_design"]
    if metered:
        assert final["transport_status"] == "completed" and final["input_tokens"] == 60
    else:
        assert result["stop_reason"] == "transport_usage_unknown"
        assert final["transport_status"] == "usage_unconfirmed"
        assert final["input_tokens"] is final["output_tokens"] is None
        state = read_json(tmp_path / "state.json")
        assert state["usage_missing"]
        assert "사용량을 확인할 수 없어 해당 연구 작업을 실행하지 않았어요." in state["error"]


@pytest.mark.parametrize(("role", "schema"), [("ontology_preview", "OntologyOverview"),
                                             ("customer_report", "ReportNarrative")])
def test_unmetered_read_only_reply_remains_a_receipt(tmp_path, role, schema):
    from harness.broker.transport import observe_attempts, send_attempt

    class ReadOnly:
        live = True

        def send(self, context):
            assert context.role == role
            return TransportResult("completed", '{"preview":"observed"}')

    session = worker._Session(tmp_path, dict(message="", max_tokens=None, max_seconds=20),
                              ReadOnly(), {"tokens": 0, "status": "running"})
    context = RoleContext((("user", "synthetic"),), role, schema, "{}")
    recorded = []
    with observe_attempts(lambda *row: recorded.append(row)):
        assert send_attempt(session, context).output == '{"preview":"observed"}'
        with pytest.raises(worker._Stopped, match="사용량"):
            send_attempt(session, context)
    assert len(recorded) == 1 and session.state["usage_missing"]
    assert not (tmp_path / "run").exists()


def test_unmetered_advice_cannot_change_the_recorded_assessment(tmp_path, monkeypatch):
    class Advice:
        live = True

        def send(self, context):
            assert context.role == "study_decision"
            return TransportResult("completed", json.dumps({
                "action": "recommend_separate_study", "reason": "새 근거를 확인하세요.",
                "evidence_refs": ["confirmation.assessment_passed"],
            }), input_tokens=12)  # Partially reported usage is still not settled.

    monkeypatch.setattr(referee, "study_decision_evidence", lambda *a, **kw: [
        {"evidence_id": "confirmation.assessment_completed", "kind": "study_status",
         "code": "assessment_completed", "value": True},
        {"evidence_id": "confirmation.assessment_passed", "kind": "study_status",
         "code": "assessment_passed", "value": False},
    ])
    monkeypatch.setattr(referee, "freeze_and_evaluate_holdout", lambda *a, **kw: pytest.fail("must never score"))
    holdout = {"status": "skipped", "reason": "confirmation_failed"}
    summary = {"stages": {}, "llm_usage": {"total": pipeline._empty_usage(), "by_schema": {}},
               "holdout": holdout, "deployment_recommendation": None}
    pipeline._review_study_assessment(tmp_path, summary, Advice(), "confirmation")
    assert summary["holdout"] == holdout and summary["deployment_recommendation"] is None
    assert summary["study_decision"]["status"] == "usage_unconfirmed"
    assert "decision" not in summary["study_decision"]
    assert summary["llm_usage"]["total"]["tokens"] is None
    assert summary["llm_usage"]["total"]["known_tokens"] == 12
