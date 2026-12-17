"""Advisory wiring, using a local synthetic response and no provider requests."""
import json

import pytest

from harness import pipeline
from harness.broker import TransportResult
from harness.model_lab import referee


pytestmark = pytest.mark.local_contract


@pytest.mark.parametrize("action, expected", [
    ("recommend_separate_study", "completed"), ("recommend_scoped_use", "invalid_decision"),
])
def test_failed_assessment_advice_cannot_promote_or_replace_the_official_result(tmp_path, monkeypatch, action, expected):
    run = tmp_path / "07_design_run"
    run.mkdir()
    holdout = {"status": "skipped", "reason": "confirmation_failed"}
    summary = {"stages": {}, "llm_usage": {"total": pipeline._empty_usage(), "by_schema": {}},
               "holdout": holdout, "deployment_recommendation": None}
    calls = []

    def evidence(folder, *, phase):
        assert folder == run / "confirmation" and phase == "confirmation"
        return [
            {"evidence_id": "confirmation.assessment_completed", "kind": "study_status",
             "code": "assessment_completed", "value": True},
            {"evidence_id": "confirmation.assessment_passed", "kind": "study_status",
             "code": "assessment_passed", "value": False},
        ]

    class LocalMock:
        live = True

        def send(self, context):
            calls.append(context)
            assert context.role == "study_decision"
            schema = json.loads(context.schema_json)
            assert "recommend_scoped_use" not in schema["properties"]["action"]["enum"]
            return TransportResult("completed", json.dumps({
                "action": action, "reason": "별도 확인에 필요한 조건을 먼저 검토하세요.",
                "evidence_refs": ["confirmation.assessment_passed"],
            }), input_tokens=23, output_tokens=4)

    monkeypatch.setattr(referee, "study_decision_evidence", evidence)
    pipeline._review_study_assessment(tmp_path, summary, LocalMock(), "confirmation")
    assert len(calls) == 1 and summary["llm_usage"]["total"]["known_tokens"] == 27
    assert summary["study_decision"]["status"] == expected
    assert ("decision" in summary["study_decision"]) is (expected == "completed")
    assert summary["holdout"] == holdout and summary["deployment_recommendation"] is None
    assert not (run / "rule_evaluation").exists()


def test_unsettled_usage_blocks_even_a_first_advisory_attempt(tmp_path):
    class LocalMock:
        live = True

        def send(self, _):
            pytest.fail("Unknown spend must block additional advice")

    summary = {"stages": {}, "llm_usage": {"total": {**pipeline._empty_usage(), "unknown_usage_calls": 1},
                                          "by_schema": {}}}
    pipeline._review_study_assessment(tmp_path, summary, LocalMock(), "holdout")
    assert summary["study_decision"]["status"] == "usage_unconfirmed"
    assert summary["llm_usage"]["total"]["calls"] == 0
