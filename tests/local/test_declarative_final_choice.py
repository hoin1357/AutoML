"""Prospective app-role choices only; all evidence invented, never actual final authority."""
import json
from copy import deepcopy

import pytest
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_final_choice import build_freeze_choice, build_final_choice, decode_assessment_choice


def fixtures():
    state = {"execution_kind":"trusted_declarative_dev", "status":"search_completed_for_assessment",
             "binding":{key:"b"*64 for key in ("development","contract","recipe","engine","search_folds")} | {
                 "assessment_authority":"a"*64,"decision_policy":"trusted_declarative_assessment"}, "declarative_measurements":[]}
    values=[("hist_gbdt",.8),("linear_regularized",.9),("majority_class",.5)]
    for kind, score in values:
        is_base=kind=="majority_class"
        ex={"rule_id":kind} if is_base else {"estimator_id":kind,"feature_cols":["x"],"params":{}}
        b={key+"_sha256":state["binding"][key] for key in ("development","contract","recipe","engine","search_folds")}|{"spec_sha256":canonical_sha256(ex)}
        val={"status":"DEV_SEARCH_MEASURED","official_evaluation":False,"execution_kind":"trusted_declarative_dev","metric_id":"accuracy",
             "minimize":False,"search_rows":100,"fold_count":2,"fold_scores":[score,score],"mean_score":score,"worst_score":score,
             "search_folds_sha256":"b"*64}|({"measurement_kind":"baseline","rule_id":kind} if is_base else {"estimator_id":kind})
        state["declarative_measurements"].append({"action":"measure_baseline" if is_base else "screen_candidate", "evaluation_status":"completed",
           "experiment":ex,"binding":b,"experiment_id":"decl-"+canonical_sha256(b)[:24],"measurement":val,"measurement_sha256":canonical_sha256(val)})
    return state


def test_app_role_can_choose_any_exact_measured_model_not_program_best():
    state=fixtures(); packet=build_freeze_choice(state,authority_sha256="a"*64,recipe_sha256="b"*64,comparison_rule_id="majority_class")
    # The invented role deliberately selects the lower-performing model. The
    # app validator must not substitute a winner. The judge will assess it.
    model=state["declarative_measurements"][0]["experiment_id"]
    baseline=state["declarative_measurements"][2]["experiment_id"]
    raw=json.dumps({"action":"freeze_for_confirmation","candidate_id":model,"baseline_id":baseline,"reason":"Measure the specified model in Confirmation."})
    receipt=decode_assessment_choice(packet,raw)
    assert receipt["decision"]["candidate_id"]==model
    assert receipt["official_access_authorized"] is receipt["provider_verified"] is False
    assert "freeze_for_confirmation" in packet.available_actions
    assert packet.role_context.role=="model_design"
    for bad in (json.loads(raw)|{"candidate_id":"decl-"+"a"*24},json.loads(raw)|{"baseline_id":None}):
        with pytest.raises(ValueError): decode_assessment_choice(packet,json.dumps(bad))


def test_prior_dev_run_or_wrong_binding_cannot_be_used_for_final_choice():
    s=fixtures(); s["status"]="search_only"
    with pytest.raises(ValueError): build_freeze_choice(s,authority_sha256="a"*64,recipe_sha256="b"*64,comparison_rule_id=None)
    s=fixtures(); s["binding"].pop("assessment_authority")
    with pytest.raises(ValueError): build_freeze_choice(s,authority_sha256="a"*64,recipe_sha256="b"*64,comparison_rule_id=None)
    s=fixtures(); s["declarative_measurements"].pop()
    p=build_freeze_choice(s,authority_sha256="a"*64,recipe_sha256="b"*64,comparison_rule_id="majority_class")
    assert "freeze_for_confirmation" not in p.available_actions


def test_prefinal_packet_does_not_allow_evaluate_if_confirmation_failed_or_change_candidate():
    ident="decl-"+"a"*24
    args=dict(authority_sha256="a"*64,frozen_manifest_sha256="b"*64,confirmation_receipt_sha256="c"*64,candidate_id=ident)
    p=build_final_choice(**args,confirmation_passed=False)
    raw={"action":"evaluate_frozen","candidate_id":ident,"baseline_id":None,"reason":"Proceed."}
    with pytest.raises(ValueError): decode_assessment_choice(p,json.dumps(raw))
    p=build_final_choice(**args,confirmation_passed=True)
    receipt=decode_assessment_choice(p,json.dumps(raw))
    assert receipt["decision"]["action"]=="evaluate_frozen" and not receipt["official_access_authorized"]
    with pytest.raises(ValueError): decode_assessment_choice(p,json.dumps(raw|{"candidate_id":"decl-"+"b"*24}))
