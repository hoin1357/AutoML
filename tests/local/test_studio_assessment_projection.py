"""Public Studio projection contract tests.

Invented cards check UI gate/shape only; they are not actual receipt
verification, a provider call, or an official evaluation. Existing HTTP
fixture tests separately exercise the actual publication verifier.
"""
from copy import deepcopy
import json

import pytest

from harness import studio


def _card(*, native, passed):
    return {
        "assessment_verified":True,"assessment_status":"app_owned_final_committed" if native else "fixture_final_committed",
        "fixture_only":not native,"synthetic":not native,"official_evaluation":native,"provider_verified":False,"report":True,
        "fixture_prediction_available":not native and passed,"assessment_prediction_available":passed,
        "report_formats":["report","markdown"]+(["template"] if passed else []),"predictions":[],
        "assessment_result":{"metric_id":"mae","lower_is_better":True,"rows":20,"score":1.2 if passed else 99.1,
            "baseline_rule_id":"constant_mean","baseline_score":20.0,"baseline_gain":18.8 if passed else -79.1,"passed":passed},
    }


@pytest.mark.parametrize("native",[True,False])
@pytest.mark.parametrize("passed",[True,False])
@pytest.mark.parametrize("terminal",["completed","failed","cancelled"])
def test_exact_verified_publication_distinguishes_native_and_fixture(native,passed,terminal):
    card=_card(native=native,passed=passed)
    view=studio._assessment_details({"assessment_mode":True}, {"status":terminal},verified_publication=card)
    assert view["assessment_verified"] and view["report"] and view["status"]=="completed"
    assert view["worker_status"]==terminal
    assert view["assessment_result"]==card["assessment_result"]
    assert view["official_evaluation"] is native
    assert view["fixture_only"] is view["synthetic"] is not native
    assert view["can_predict"] is (native and passed)
    assert view["assessment_prediction_available"] is passed
    assert view["fixture_prediction_available"] is (not native and passed)
    assert view["evaluation_attempt"]==("score_recorded" if native else None)
    assert view["official_evaluation_authorized"] is False and view["provider_verified"] is False
    assert view["usage_missing"] and view["total_tokens"] is view["provider_cost"] is None
    assert not view["can_resume"] and not view["can_review_prediction"] and not view["can_forecast"]


@pytest.mark.parametrize("change",[
    {"assessment_verified":False},{"assessment_status":"fixture_final_committed"},{"official_evaluation":False},
    {"fixture_only":True},{"synthetic":True},{"provider_verified":True},{"report":False},
    {"fixture_prediction_available":True},{"assessment_prediction_available":False},{"assessment_prediction_available":1},
    {"report_formats":["report","markdown"]},{"predictions":[{"id":"private/path","created":0}]},
    {"assessment_result":None},
])
def test_mismatched_or_malformed_native_card_does_not_publish(change):
    card={**_card(native=True,passed=True),**change}
    view=studio._assessment_details({"assessment_mode":True},{"status":"completed"},verified_publication=card)
    assert view["status"]=="failed"
    assert not view["assessment_verified"] and not view["report"] and not view["can_predict"]
    assert not view["official_evaluation"] and not view["assessment_prediction_available"]
    assert view["evaluation_attempt"] is None and "assessment_result" not in view


@pytest.mark.parametrize("bad_result",[{"passed":False},{"score":float("inf")},{"rows":True},{"rows":0},
                                      {"baseline_gain":None},{"private_locator":"secret"}])
def test_malformed_aggregate_never_grants_prediction(bad_result):
    card=_card(native=True,passed=True)
    card["assessment_result"].update(bad_result)
    view=studio._assessment_details({"assessment_mode":True},{"status":"completed"},verified_publication=card)
    assert not view["assessment_verified"] and not view["report"] and not view["can_predict"]


def test_worker_state_cannot_supply_publication_or_usage():
    fake=_card(native=True,passed=True)
    view=studio._assessment_details({"assessment_mode":True},{"status":"completed",**deepcopy(fake),
        "can_predict":True,"total_tokens":100,"provider_cost":25})
    assert view["status"]=="failed" and not view["report"] and not view["can_predict"]
    assert not view["official_evaluation"] and not view["assessment_verified"]
    assert view["total_tokens"] is view["provider_cost"] is None


def test_running_worker_does_not_advertise_native_prediction_control():
    view=studio._assessment_details({"assessment_mode":True},{"status":"running"},
                                    verified_publication=_card(native=True,passed=True))
    assert view["status"]=="running" and view["report"] and view["assessment_prediction_available"]
    assert not view["can_predict"] and view["evaluation_attempt"]=="score_recorded"


@pytest.mark.parametrize("stage,status,reason,expected,text", [
    ("final_split_plan", "evaluation_criteria_unresolved", None,
        "evaluation_criteria_unresolved", "평가 기준"),
    ("final_split_plan", "evaluation_criteria_unresolved", "unsupported_registered_plan",
        "unsupported_registered_plan", "지원하지"),
    ("final_split_plan", "evaluation_criteria_unresolved", "plan_recovery_exhausted",
        "plan_recovery_exhausted", "재작성 횟수"),
    ("final_split_plan", "research_budget_exhausted", "research_budget_exhausted",
        "research_budget_exhausted", "연구 호출 수"),
    ("search", "runtime_exhausted", "runtime_exhausted", "runtime_exhausted", "연구 시간"),
    ("freeze", "hold", None, "hold", "진행하지 않기"),
    ("prefinal", "transport_failed", None, "transport_failed", "연구 응답"),
])
def test_known_worker_stop_is_visible_but_never_authorizes_new_work(stage, status, reason, expected, text):
    state = {"status":"failed","assessment_stage":stage,"assessment_status":status,"assessment_reason":reason,
             "diagnostic":{"stage":stage,"kind":"_Stopped"}}
    view = studio._assessment_details({"assessment_mode":True}, state)
    assert view["status"] == view["worker_status"] == "failed"
    assert view["assessment_status"] == status and view["assessment_stage"] == stage
    assert view["assessment_reason"] == expected
    assert text in view["error"] and "권한은 다시 쓰지" in view["error"]
    assert not view["assessment_verified"] and not view["report"] and not view["can_predict"]
    assert not view["official_evaluation"] and not view["official_evaluation_authorized"]
    assert view["evaluation_attempt"] is None and not view["can_resume"] and not view["resume_research"]
    assert not view["resume_design"] and not view["can_review_prediction"]


def test_unallowlisted_or_cross_stage_reason_is_never_echoed():
    private = "/private/held/source.csv SECRET_LABEL_712"
    state = {"status":"failed","assessment_stage":"final_split_plan","assessment_status":"evaluation_criteria_unresolved",
             "assessment_reason":private, "limitations":[private], "error":private}
    view = studio._assessment_details({"assessment_mode":True}, state)
    assert view["assessment_reason"] == "evaluation_criteria_unresolved"
    assert private not in json.dumps(view)
    for overrides in ({"assessment_status":private}, {"assessment_stage":private}, {"assessment_stage":"holdout"},
                      {"assessment_stage":[]}, {"assessment_status":[]},
                      {"diagnostic":{"stage":"final_split_plan","kind":"ValueError"}},
                      {"diagnostic":{"stage":"search","kind":"_Stopped"}}):
        view = studio._assessment_details({"assessment_mode":True}, {**state, **overrides})
        assert view["assessment_status"] == "launch_or_worker_failed"
        assert view["assessment_reason"] is None and private not in json.dumps(view)
        assert not view["report"] and not view["can_resume"]


@pytest.mark.parametrize("worker_status", ["running", "waiting", "completed", "cancelled"])
def test_stale_stop_never_masquerades_as_terminal_research_outcome(worker_status):
    view = studio._assessment_details({"assessment_mode":True},
        {"status":worker_status,"assessment_stage":"final_split_plan",
         "assessment_status":"evaluation_criteria_unresolved","assessment_reason":"unsupported_registered_plan"})
    assert view["assessment_status"] != "evaluation_criteria_unresolved"
    assert view["assessment_reason"] is None
    assert not view["report"] and not view["can_predict"]


def test_verified_publication_supersedes_unverified_stop():
    view = studio._assessment_details({"assessment_mode":True},
        {"status":"failed","assessment_stage":"final_split_plan",
         "assessment_status":"evaluation_criteria_unresolved","assessment_reason":"plan_recovery_exhausted"},
         verified_publication=_card(native=True,passed=True))
    assert view["assessment_status"] == "app_owned_final_committed" and view["assessment_stage"] == "publication"
    assert view["assessment_reason"] is None and view["error"] == ""
    assert view["assessment_verified"] and view["can_predict"] and not view["can_resume"]
