"""Development-only audit: a revised target controls ontology and the execution plan."""

from types import SimpleNamespace

import pytest

from harness.broker import BrokerError
from harness.model_lab.design_package import build_design_package, build_execution_contract
from harness.pipeline import _execution_config
from harness.service_ontology.bridge import ontology_proposal_to_service_ontology
from test_consultation_design_consent import ref
from test_ontology_harness import _artifact, _dispatch, _property
from test_studio_semantic_consultation import OPEN, scenario


pytestmark = pytest.mark.local_contract
CHANGE_TARGET = ("판단은 검사 직전에 하는 그대로예요. 이제는 등급이 아니라 수치 점수를 예측하고, "
                 "이전 결과인 등급은 입력에 쓰지 마세요.")
CHANGE_WITH_KNOWN = ("정오 재검토 직전 수치 점수를 예측해 주세요. 등급은 오전 검사 직후 이미 확정됩니다. "
                     "그렇게 확정된 등급도 새 입력에 쓰세요.")
NEW_DECISION = "정오 재검토 직전"
KNOWN_AT = "오전 검사 직후 등급 기록 확정"


def revise_target(*, exclude_retired=True, timed=False, claim_timing=True, restore=False):
    changes = {
        "decision_terms.outcome_columns": [ref("settled_score")],
        "decision_terms.prediction_kind": "quantity",
        "decision_terms.prediction_target": "검사 수치 점수",
        "decision_terms.objective_spec": {"metric_id": "mae"},
        "decision_terms.comparison": "기록의 중앙값과 차이 비교",
    }
    if timed:
        changes.update({"decision_terms.signal_columns": [ref("temp"), ref("grade")],
                        "decision_terms.decision_time": NEW_DECISION})
        if claim_timing:
            changes["decision_terms.input_timing"] = [{
                **ref("grade"), "availability": "at_event", "known_at": KNOWN_AT, "decision_time": NEW_DECISION,
                "customer_turn_id": "customer-1" if claim_timing == "stale" else "customer-2",
                "quote": OPEN.split(" 처음에는")[0] if claim_timing == "stale" else "등급은 오전 검사 직후 이미 확정됩니다.",
            }]
    if exclude_retired:
        # Excluding a field from predictors does not prevent it becoming the label.
        changes["excluded_inputs"] = ["ledger.pressure", "ledger.settled_score", "ledger.grade"]
    if restore:
        changes["excluded_inputs"] = ["ledger.pressure", "ledger.settled_score"]
    return {"action": "propose_scope_adjustment", "payload": {
        "proposed_direction": "검사 전 수치 점수를 예상하고 기존 등급은 입력에서 뺍니다.",
        "questions": ["수치 점수로 바꾼 범위를 승인하시나요?"],
        "changes": [{"field": key, "value": value} for key, value in changes.items()],
        "intent": {"evidence": [{"turn_id": "customer-2", "quote": CHANGE_WITH_KNOWN if timed else CHANGE_TARGET}],
                   "restored_inputs": [ref("grade")] if restore else []},
    }}


def consult(tmp_path, *, exclude_retired=True, timed=False, claim_timing=True, restore=False):
    run, draft, _ = scenario(tmp_path)
    terms = draft["payload"]["decision_terms"]
    terms["input_scope"] = "eligible_discretion"
    # Before the revision grade is already a protected label; an extra input
    # exclusion is not needed until it is no longer the active outcome.
    if not restore:
        draft["payload"]["excluded_inputs"].remove("ledger.grade")
    return run("switch", [OPEN, CHANGE_WITH_KNOWN if timed else CHANGE_TARGET, "수락합니다."],
               [draft, revise_target(exclude_retired=exclude_retired, timed=timed,
                                     claim_timing=claim_timing, restore=restore)])


def ontology(agreement, *, revive_retired=False, timed=False):
    profile = _artifact("profile", "data_profile", agreement["source_profile"])
    handoff = agreement["handoff"]
    properties = [_property("temp"),
                  {**_property("settled_score", role="outcome", availability="after_outcome"), "data_type": "number"}]
    if revive_retired:
        timing = {"availability": "at_event", "basis": KNOWN_AT} if timed else {}
        properties.append({**_property("grade", **timing), "data_type": "string"})
    payload = {"entities": [{
        "name": "ledger", "meaning": "Inspection records", "source_artifact_id": "profile",
        "source_status": "materialized", "key_columns": ["row_id"], "available_at_column": None,
        "properties": properties,
    }], "relationships": [], "open_questions": [], "decision_grain": handoff["proposed_grain"],
        "excluded_inputs": handoff["excluded_inputs"]}
    receipt = _dispatch({"action": "propose_ontology", "payload": payload},
                        (profile, _artifact("handoff", "consultation_handoff", handoff)))
    return ontology_proposal_to_service_ontology(receipt, profile, service_id="inspection")


def test_revised_and_accepted_target_updates_generic_execution_plan(tmp_path):
    agreement = consult(tmp_path)
    catalog = ontology(agreement)
    package = build_design_package(ontology=catalog, design_agreement=agreement)
    assert package.decision_terms["outcome_columns"] == [ref("settled_score")]
    assert package.agreement["acceptance"]["customer_turn_id"] == "customer-3"
    assert package.outcome_columns == ["settled_score"]
    assert package.approved_inputs == ["temp"]
    assert "ledger.grade" in package.excluded_inputs or "grade" in package.excluded_inputs
    # The planning code only receives an existing development CSV plus a
    # synthetic split descriptor, not private rows or an evaluator.
    descriptor = SimpleNamespace(holdout_start=None, holdout_sha256="a" * 64,
                                 metadata={"strategy": "kfold", "outcome_sources": {"settled_score": ref("settled_score")}})
    options = _execution_config({}, package, descriptor, tmp_path / "ledger.csv", automatic_static=True)
    assert options["task"] == "regression" and options["target_col"] == "settled_score"
    assert options["feature_cols"] == ["temp"]
    assert options["target_source"] == ref("settled_score")
    for invalid in [{"target_col": "grade"}, {"feature_cols": ["temp", "grade"]}]:
        with pytest.raises(ValueError):
            config = _execution_config(invalid, package, descriptor, tmp_path / "ledger.csv", automatic_static=True)
            build_execution_contract(package, config)


def test_ontology_cannot_restore_retired_result_from_approved_exclusion(tmp_path):
    agreement = consult(tmp_path)
    with pytest.raises(BrokerError) as blocked:
        ontology(agreement, revive_retired=True)
    assert blocked.value.reason == "invalid_ontology_exclusion"


def test_switch_without_recorded_retired_outcome_cannot_be_accepted(tmp_path):
    with pytest.raises(BrokerError) as blocked:
        consult(tmp_path, exclude_retired=False)
    assert blocked.value.reason == "unconfirmed_retired_outcome_input"


@pytest.mark.parametrize("confirmed", [True, False, "stale"])
@pytest.mark.parametrize("restore", [False, True])
def test_prior_result_requires_fresh_known_time_and_new_approval(tmp_path, confirmed, restore):
    if confirmed is not True:
        with pytest.raises(BrokerError) as blocked:
            consult(tmp_path, exclude_retired=False, timed=True, claim_timing=confirmed, restore=restore)
        assert blocked.value.reason == "unconfirmed_retired_outcome_input"
        return
    agreement = consult(tmp_path, exclude_retired=False, timed=True, restore=restore)
    assert agreement["handoff"]["decision_terms"]["decision_time"] == NEW_DECISION
    assert agreement["handoff"]["decision_terms"]["input_timing"][0]["quote"] in CHANGE_WITH_KNOWN
    package = build_design_package(ontology=ontology(agreement, revive_retired=True, timed=True),
                                   design_agreement=agreement)
    assert package.outcome_columns == ["settled_score"]
    assert package.approved_inputs == ["grade", "temp"]
