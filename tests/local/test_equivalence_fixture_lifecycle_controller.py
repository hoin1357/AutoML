"""Invented only. Role doubles, app-owned split, training, and literal measurements."""
import json
import pickle
import sys

import pytest

from harness import equivalence_fixture_lifecycle_controller as controller
from harness._artifact_io import json_bytes
from harness.model_lab.app_equivalence_lifecycle_process import SyntheticEquivalenceLifecycleSession
from test_equivalence_fixture_lifecycle_authority import armed
from test_equivalence_fixture_worker import choice, fixture


pytestmark = pytest.mark.local_contract


def policy(direction="minimize", rule="role_review", gain=None):
    return dict(direction=direction, pass_rule=rule, minimum_gain=gain)


@pytest.mark.parametrize("bad", [None, {}, {"direction":"minimize"}, policy("up"), policy("maximize"),
                                 policy(rule="extra"), policy(gain=0), policy(rule="gain_at_least",gain=False),
                                 policy(rule="gain_at_least",gain=-.001), policy(rule="gain_at_least",gain="1")])
def test_no_invented_or_mismatched_confirmation_criterion(bad):
    _, _, profile = fixture()
    raw = dict(choice(), confirmation_policy=bad)
    with pytest.raises(ValueError, match="confirmation_policy"):
        controller._choice(raw, profile)


def test_search_does_not_autofill_policy_and_binds_the_original_numeric_choice():
    _, _, profile = fixture()
    raw = choice()
    with pytest.raises(ValueError):
        controller._choice(raw, profile)
    for p in [policy(),policy(rule="gain_at_least",gain=0)]:
        chosen, numeric, actual = controller._choice(dict(raw,confirmation_policy=p),profile)
        assert chosen[1].estimator_id == raw["experiment"]["estimator_id"] and numeric == raw and actual == p
    stop = dict(action="defer",metric_id=None,rule_id=None,experiment=None,seed=None)
    assert controller._choice(dict(stop,confirmation_policy=None),profile) == (None,stop,None)
    with pytest.raises(ValueError):
        controller._choice(dict(stop,confirmation_policy=policy()),profile)


@pytest.mark.parametrize("direction,a,b,threshold,ok", [
    ("minimize", 2, 3, 1, True), ("minimize", 4, 3, 0, False), ("maximize", .8, .75, .04, True),
    ("maximize", .75, .8, .01, False)])
def test_predeclared_gain_is_directional_and_not_an_implicit_ranking(direction, a, b, threshold, ok):
    p, s = policy(direction,"gain_at_least",threshold), {"candidate_score":a, "baseline_score":b}
    if ok:
        controller._require_eligible(p,s)
    else:
        with pytest.raises(ValueError,match="confirmation_gate"):
            controller._require_eligible(p,s)
    # Role-only review does not add even a minimum-zero gain test.
    controller._require_eligible(policy(direction), s)


@pytest.mark.parametrize("phase,action", [("freeze","freeze"),("prefinal","evaluate_final")])
def test_decision_must_name_the_exact_observed_candidate_not_an_estimator_family(phase,action):
    for cid in (None, "linear_regularized", 1, "wrong"):
        with pytest.raises(ValueError):
            controller._decision({"action":action,"candidate_id":cid},phase,"opaque")
    assert controller._decision({"action":action,"candidate_id":"opaque"},phase,"opaque") == action
    with pytest.raises(ValueError):
        controller._decision({"action":action,"candidate_id":"opaque","score":2},phase,"opaque")


def _classification_design(p):
    design = choice("multiclass", metric="accuracy",rule="majority_class")
    exp = design["experiment"]
    exp["feature_cols"] = ["mark"]
    exp["preprocessing"]["features"] = {"mark":{"kind":"one_hot", "missing_tokens":[""],
                                                 "missing":"bucket", "unknown":"all_zero"}}
    return dict(design, confirmation_policy=p)


@pytest.mark.skipif(sys.platform != "linux", reason="requires guarded Linux fixture child")
@pytest.mark.parametrize("mode", ["role_review", "missed_threshold", "held"])
def test_actual_controller_never_grants_final_without_both_decision_and_eligible_confirmation(tmp_path, mode):
    directory=tmp_path / "src"
    directory.mkdir(mode=0o700)
    host, planner, raw, args = armed(directory)
    path=directory / "source.fixture.csv"
    path.write_bytes(raw)
    path.chmod(0o600)
    ev = SyntheticEquivalenceLifecycleSession(**args)
    stages, calls = [], []
    p = policy("maximize","gain_at_least",2) if mode=="missed_threshold" else policy("maximize")
    def exchange(wire, **limits):
        req = json.loads(wire)
        name = req["schema_name"]
        calls.append(req)
        if name == "EquivalenceFixtureSearchTurn":
            ans = _classification_design(p)
        else:
            ctx=req["context"]
            assert ctx["confirmation_policy"] == p and ctx["training_objective"] == "logloss"
            if name == "EquivalenceFixtureFreezeTurn":
                assert set(ctx)=={"candidate_id","metric_id","estimator_id","training_objective","rule_id","search","confirmation_policy"}
                ans={"action":"freeze","candidate_id":ctx["candidate_id"]}
            else:
                assert name == "EquivalenceFixturePrefinalTurn"
                assert set(ctx)=={"candidate_id","metric_id","estimator_id","training_objective","rule_id","confirmation","confirmation_policy"}
                assert set(ctx["confirmation"])=={"row_count","candidate_score","baseline_score"}
                ans=({"action":"hold","candidate_id":None} if mode=="held"
                     else {"action":"evaluate_final","candidate_id":ctx["candidate_id"]})
        return json_bytes(dict(request_id=req["request_id"], request_sha256=req["request_sha256"],raw_response=json.dumps(ans)))
    flow=controller.EquivalenceFixtureLifecycleController(host_session=host,planning_session=planner,
        evaluator_session=ev,release=ev.acquire(),search_exchange=exchange,freeze_exchange=exchange,
        prefinal_exchange=exchange,on_stage=stages.append)
    with pytest.raises(TypeError):
        pickle.dumps(flow)
    if mode=="missed_threshold":
        with pytest.raises(ValueError,match="confirmation_gate"):
            flow.run()
    else:
        result=flow.run()
        summary=result.public_summary()
        if mode=="held":
            assert summary == {"stage":"prefinal","status":"deferred"} and result.artifact is None
        else:
            assert summary["status"]=="completed" and summary["metric_id"]=="accuracy" and result.artifact
            assert summary["search"]["fold_count"]==3 and summary["confirmation"]["row_count"]==48
            assert summary["final"]["row_count"]==48 and summary["confirmation_policy"] == p
    assert [m["schema_name"] for m in calls] == ["EquivalenceFixtureSearchTurn","EquivalenceFixtureFreezeTurn",
                                                "EquivalenceFixturePrefinalTurn"]
    assert planner.calls_consumed==5 and planner.remaining_calls==0
    assert stages == ["search","freeze","confirmation","prefinal"] + (["final"] if mode=="role_review" else [])
    assert not any(v in json.dumps(calls) for v in ("fixture-outcome-", "fixture-note-", "fixture-key-",
                                                   "source.fixture.csv", "fixture-band-", str(directory)))
    with pytest.raises(ValueError,match="spent"):
        flow.run()


@pytest.mark.parametrize("alter", ["score", "criterion", "estimator", "loss", "role"])
def test_self_consistent_role_reply_cannot_replace_actual_measurement_or_criterion(alter):
    """A packet may have a matching echo while still not being the one the app authored."""
    from types import SimpleNamespace
    scope = SimpleNamespace(model="fixture", effort="high")
    p, names = policy(), {"metric_id":"mae","rule_id":"constant_mean","estimator_id":"linear_regularized","training_objective":"mse"}
    score = {"fold_count":2,"search_rows":50,"candidate_mean_score":1.25,"baseline_mean_score":2.75}
    packet = controller._decision_packet("freeze",scope,"opaque",names,score.copy(),p.copy())
    packet.pop("request_sha256")
    if alter=="score": packet["context"]["search"]["candidate_mean_score"]=0.0
    elif alter=="criterion": packet["context"]["confirmation_policy"]["direction"]="maximize"
    elif alter=="loss": packet["context"]["training_objective"]="mae"
    elif alter=="estimator": packet["context"]["estimator_id"]="hist_gbdt"
    else: packet["role"]="substitute"
    packet = controller._packet(packet)
    answer = {"action":"freeze","candidate_id":"opaque"}
    turn = controller._Turn(json_bytes(packet),json_bytes(dict(request_id=packet["request_id"],
        request_sha256=packet["request_sha256"],raw_response=json.dumps(answer))))
    assert turn.answer()==answer
    inert = SimpleNamespace(_turns={"freeze":turn},_choice=json_bytes(choice()),_policy=json_bytes(p),
                            _scores=json_bytes(score),_planner=SimpleNamespace(scope=scope),_candidate_id="opaque")
    with pytest.raises(ValueError, match="decision_context"):
        controller.EquivalenceFixtureLifecycleController._decision_id(inert,"freeze")
