from copy import deepcopy

import pytest

from harness.broker import BrokerError
from harness.broker.column_eligibility import PREDECISION_BASIS
from harness.broker.dto import OntologyProposal
from harness.broker.ontology_validation import OntologyValidationError, validate_ontology
from harness.contracts.common import canonical_sha256
from harness.model_lab.design_agreement import bind_customer_decision
from harness.model_lab.design_package import build_design_package
from harness.model_lab.onboard import inspect_sources
from harness.service_ontology.bridge import ontology_proposal_to_service_ontology
from test_ontology_harness import _property
from test_studio_semantic_consultation import scenario

pytestmark = pytest.mark.local_contract
BASIS = "고객이 오전 9시 준비 계획 결정을 할 때 이미 이 주문 수를 안다고 합의했다."


def _timed_scenario(tmp_path, *, proof=True, availability="at_event"):
    run, draft, _ = scenario(tmp_path)
    offer = draft["payload"]
    terms = offer["decision_terms"]
    fixture_text = "접수 9시에 온도 값을 이미 알고 있어요. 나중에 측정되는 결과는 비교에만 사용합니다."
    terms["original_option"] = fixture_text
    terms["decision_time"] = "오전 9시 자료 확인 직후"
    source_ref = terms["signal_columns"][0]
    timing = {**source_ref, "availability": availability, "known_at": "오전 9시 조회한 스냅샷",
              "decision_time": terms["decision_time"], "customer_turn_id": "customer-1",
              "quote": fixture_text}
    if proof:
        terms["input_timing"] = [timing]
    return run, draft, fixture_text


def _prechecked(tmp_path, *, availability="at_event", **kwargs):
    run, draft, text = _timed_scenario(tmp_path, availability=availability, **kwargs)
    result = run("approved", [text, "수락합니다."], [draft])
    accepted = bind_customer_decision(None, consultation_receipt=result["consultation_receipt"],
                                     transcript=result["transcript"])
    source = inspect_sources({"ledger": tmp_path / "ledger.csv"})
    profile = {"artifact_id": "meta", "kind": "data_profile", "content": source}
    ontology = OntologyProposal.model_validate({"action": "propose_ontology", "payload": {
        "entities": [{"name": "ledger", "key_columns": ["row_id"], "source_artifact_id": "meta",
                      "source_status": "materialized", "source_table_id": "ledger", "meaning": "검사 기록",
                      "available_at_column": None,
                      "grain": "검사 기록 한 건", "properties": [
                          _property("temp", availability=availability, basis=BASIS),
                          _property("grade", role="outcome", availability="after_outcome"),
                      ]}],
        "relationships": [], "open_questions": [], "decision_grain": "검사 기록 한 건",
        "actions": [], "gaps": [], "excluded_inputs": accepted.handoff["excluded_inputs"],
    }})
    handoff = {"artifact_id": "handoff", "kind": "consultation_handoff", "content": accepted.handoff}
    return result, accepted, ontology, profile, handoff


@pytest.mark.parametrize("availability", ["at_event", "after_close"])
def test_real_unrecognized_wording_works_only_with_confirmed_exact_timing(tmp_path, availability):
    assert not PREDECISION_BASIS.search(BASIS)  # Original live answer was rejected.
    receipt, accepted, proposal, profile, handoff = _prechecked(tmp_path, availability=availability)
    assert accepted.terms["input_timing"][0]["availability"] == availability
    assert "결정 전에 실제 확인되는 입력 — ledger.temp:" in receipt["transcript"][1]["text"]
    validate_ontology(proposal.action, proposal.payload, [profile, handoff])
    catalog = ontology_proposal_to_service_ontology(proposal, profile["content"])
    package = build_design_package(ontology=catalog, consultation_receipt=receipt["consultation_receipt"],
                                   transcript=receipt["transcript"])
    assert package.approved_inputs == ["temp"]
    # An archived release still demands its legacy phrasing; it doesn't gain any new permission.
    del handoff["content"]["decision_terms"]["input_timing"]
    with pytest.raises(OntologyValidationError, match="basis"):
        validate_ontology(proposal.action, proposal.payload, [profile, handoff])


def test_keyword_alone_cannot_create_permissions_in_new_handoff(tmp_path):
    _, accepted, proposal, profile, handoff = _prechecked(tmp_path, proof=False)
    assert accepted.terms["input_timing"] == []
    proposal.payload.entities[0].properties[0].availability_basis = "결정 전 조회 가능"
    with pytest.raises(OntologyValidationError, match="basis") as error:
        validate_ontology(proposal.action, proposal.payload, [profile, handoff])
    assert error.value.reason == "unconfirmed_ontology_input_timing"
    del handoff["content"]["decision_terms"]["input_timing"]
    validate_ontology(proposal.action, proposal.payload, [profile, handoff])


@pytest.mark.parametrize("violation", ["clock", "basis", "registered_late", "veto"])
def test_typed_evidence_never_overrides_exclusions(tmp_path, violation):
    _, _, proposal, profile, handoff = _prechecked(tmp_path)
    prop = proposal.payload.entities[0].properties[0]
    if violation == "clock":
        prop.availability = "static"
    elif violation == "basis":
        prop.availability_basis = "결정 후에만 사용 가능합니다."
    elif violation == "registered_late":
        column = next(col for col in profile["content"]["tables"][0]["columns"] if col["name"] == "temp")
        column["available_before_decision"] = False
    else:
        handoff["content"]["excluded_inputs"].append("ledger.temp")
    with pytest.raises(OntologyValidationError):
        validate_ontology(proposal.action, proposal.payload, [profile, handoff])


@pytest.mark.parametrize("violation", ["invented_quote", "wrong_cutoff", "wrong_column", "late_quote", "wrong_author"])
def test_consultation_rejects_unauthenticated_or_late_timing(tmp_path, violation):
    run, offer, text = _timed_scenario(tmp_path)
    entry = offer["payload"]["decision_terms"]["input_timing"][0]
    if violation == "invented_quote":
        entry["quote"] = "사용자가 하지 않은 확인 발언입니다."
    elif violation == "wrong_cutoff":
        entry["decision_time"] = "오후 6시"
    elif violation == "wrong_column":
        entry["column"] = "settled_score"
    elif violation == "late_quote":
        entry["quote"] = "온도는 결정 후에만 쓸 수 있습니다."
        text += " " + entry["quote"]
    else:
        entry["customer_turn_id"] = "assistant-1"
    with pytest.raises(BrokerError):
        run("rejected", [text, "수락합니다."], [offer])


def test_replayed_receipts_must_retain_genuine_customer_quote(tmp_path):
    result, _, _, _, _ = _prechecked(tmp_path)
    updated = deepcopy(result["consultation_receipt"])
    for call in updated["calls"]:
        terms = call["envelope"].get("payload", {}).get("decision_terms") or {}
        if timing := terms.get("input_timing"):
            timing[0]["quote"] = "이 승인된 화면에 없는 거짓 인용입니다."
            call["envelope_sha256"] = canonical_sha256(call["envelope"])
            if "receipt_sha256" in call:
                call["receipt_sha256"] = canonical_sha256({k: v for k, v in call.items() if k != "receipt_sha256"})
    with pytest.raises(ValueError, match="earlier, recorded customer statement"):
        bind_customer_decision(None, consultation_receipt=updated, transcript=result["transcript"])
