"""Invented in-process projection/runtime boundaries, not provider/score evidence."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from harness import assessment_runtime, studio


META = {"assessment_mode": True, "execution_kind": "trusted_declarative_assessment",
        "provider": "dot-assessment-research-mailbox"}
DEV = {"development_report_verified": True, "development_action": "report",
       "official_evaluation": False, "provider_verified": False, "fixture_only": True,
       "development_report_formats": ["development_report", "development_markdown"]}
TERMINAL = "development_report_completed"


@pytest.mark.parametrize("action", ["report", "hold", "separate_study", "report_dev_results"])
@pytest.mark.parametrize("status", [TERMINAL, "failed"])
def test_verified_development_publication_does_not_enable_official_or_model_surfaces(action, status):
    card = {**DEV, "development_action": action}
    view = studio._assessment_details(META, {"status": status}, verified_development=card)
    assert view["status"] == view["assessment_status"] == view["progress"]["status"] == TERMINAL
    assert view["report"] and view["development_report_verified"] and view["development_action"] == action
    assert view["fixture_only"] and view["synthetic"] and view["assessment_failure"] is None and not view["error"]
    assert view["report_formats"] == DEV["development_report_formats"] and view["predictions"] == []
    assert view["evaluation_attempt"] is None and "assessment_result" not in view
    for name in ("assessment_verified", "assessment_prediction_available", "fixture_prediction_available",
                 "official_evaluation", "official_evaluation_authorized", "can_predict", "can_forecast",
                 "can_resume", "resume_research", "can_review_prediction", "resume_design", "can_skip_comparisons"):
        assert view[name] is False


@pytest.mark.parametrize("changes", [{"development_action": "freeze_for_confirmation"},
                                    {"development_report_verified": 1}, {"official_evaluation": True},
                                    {"provider_verified": True}, {"fixture_only": 1},
                                    {"development_report_formats": ["report","markdown","template"]}])
def test_unverified_or_malformed_publication_never_completes(changes):
    forged = deepcopy(DEV)
    state = {"status": TERMINAL, **forged, "report": True, "assessment_verified": True}
    for card in (None, {**DEV, **changes}):
        view = studio._assessment_details(META, state, verified_development=card)
        assert view["status"] == "failed" and view["assessment_status"] == "development_report_unverified"
        assert not view["report"] and not view["assessment_verified"] and not view["can_predict"]
        assert "development_report_verified" not in view


def test_verified_final_has_priority_even_with_stale_worker_terminal():
    from test_studio_assessment_projection import _card
    view = studio._assessment_details(META, {"status": TERMINAL}, verified_publication=_card(native=True, passed=True),
                                      verified_development=DEV)
    assert view["assessment_verified"] and view["status"] == "completed" and view["evaluation_attempt"] == "score_recorded"
    assert view["can_predict"] and view["report_formats"] == ["report", "markdown", "template"]
    assert "development_report_verified" not in view


def test_nonterminal_never_finishes_early_and_conflicting_final_packet_fails_closed():
    for state, final in (({"status": "waiting"}, None), ({"status": "running"}, None),
                         ({"status": TERMINAL}, {"assessment_verified": True})):
        view = studio._assessment_details(META, state, verified_publication=final, verified_development=DEV)
        assert view["status"] != TERMINAL and not view["report"] and not view["can_resume"]


@pytest.mark.parametrize("outcome, expected", [
    ({"status":"hold","development_report_verified":True,"official_evaluation":False}, 2),
    ({"status":"hold","official_evaluation":False}, 1),
    ({"status":"report","official_evaluation":False,"confirmation":{},"development_report_verified":True}, 1),
    ({"status":"invalid_freeze_choice"}, 1),
    ({"status":"research_budget_exhausted"}, 1),
    ({"status":"assessment_completed"}, 0),
])
def test_runtime_distinguishes_development_receipt_from_legacy_stops(tmp_path, monkeypatch, outcome, expected):
    from harness import assessment_worker
    from harness.model_lab import declarative_app_assessment
    search = SimpleNamespace(ready_for_freeze_choice=lambda: True)
    monkeypatch.setattr(assessment_worker, "run_assessment_intake_and_search", lambda *args, **kw: search)
    monkeypatch.setattr(declarative_app_assessment, "run_app_owned_assessment", lambda *args, **kw: outcome)
    assert assessment_runtime.run_assessment(project=tmp_path, claim=None, session=None, evaluator=None) == expected


def test_direct_search_flag_cannot_create_a_receipt_or_advance(tmp_path, monkeypatch):
    from harness import assessment_worker
    from harness.model_lab import declarative_app_assessment
    public_flag = assessment_worker.AssessmentSearchResult(status="search_only", development_receipt_sha256="a"*64)
    monkeypatch.setattr(assessment_worker, "run_assessment_intake_and_search", lambda *args, **kw: public_flag)
    monkeypatch.setattr(declarative_app_assessment, "run_app_owned_assessment",
                        lambda *args, **kw: pytest.fail("A direct report cannot call the evaluator"))
    assert assessment_runtime.run_assessment(project=tmp_path, claim=None, session=None, evaluator=None) == 1
    assert not list(tmp_path.iterdir())
