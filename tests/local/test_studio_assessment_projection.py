"""Public Studio projection contract tests.

Invented cards check UI gate/shape only; they are not actual receipt
verification, a provider call, or an official evaluation. Existing HTTP
fixture tests separately exercise the actual publication verifier.
"""
from copy import deepcopy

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
