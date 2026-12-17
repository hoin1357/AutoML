"""Step 2 packages use the actual consultation offer and customer acceptance."""

import json
from copy import deepcopy

import pytest

from harness.contracts.common import canonical_sha256
from harness.contracts.consultation import Transcript
from harness.model_lab.design_agreement import bind_customer_decision, check_recipe_agreement, prepare_design_agreement
from harness.model_lab.design_package import (
    build_design_package, build_execution_contract, load_design_package, save_design_package,
)
from harness.service_ontology.catalog import ServiceOntology
from test_consultation_design_binding import evidence, package as design_artifacts


pytestmark = pytest.mark.local_contract


def _accepted(**scope):
    accepted = evidence()
    accepted["handoff"].update(scope)
    for call in accepted["consultation_receipt"]["calls"]:
        call["envelope"]["payload"].update(scope)
        call["envelope_sha256"] = canonical_sha256(call["envelope"])
    return accepted


def _record_customer_turns(turns):
    calls = []
    for turn in turns:
        if turn["role"] == "customer":
            envelope = dict(actor="customer_simulator", action="customer_turn",
                            payload=dict(utterance=turn["text"], scope_response=turn.get("scope_response")))
            calls.append(dict(envelope=envelope, envelope_sha256=canonical_sha256(envelope)))
    return calls


def test_receipt_forms_compile_and_persist_the_same_customer_approved_scope(tmp_path):
    terms = dict(evidence()["handoff"]["decision_terms"], prediction_target="Resolved queue",
                 prediction_horizon="Through closing", error_importance="Delayed checks",
                 error_asymmetry="Misses cost more than extra checks", critical_slices=["Busy days"])
    accepted = _accepted(decision_terms=terms, accepted_terms=["Present same-day queue count"], rejected_terms=["Automatic staffing"],
                         open_hypotheses=["Measure impacts on weekends"], excluded_inputs=["known_on"],
                         data_limitations=["Receipt clock is observational"])
    catalog = ServiceOntology.model_validate(design_artifacts(accepted)["ontology"])
    receipt, turns = accepted["consultation_receipt"], accepted["transcript"]
    package = build_design_package(ontology=catalog, consultation_receipt=receipt, transcript={"turns": turns})
    assert package == build_design_package(ontology=catalog, design_agreement=accepted)
    assert package == build_design_package(ontology=catalog, design_agreement=prepare_design_agreement(**accepted))
    assert package == build_design_package(ontology=catalog, design_agreement=accepted["handoff"],
                                           consultation_receipt=receipt, transcript=turns)
    assert package.approved_inputs == ["count", "prior"]
    assert package.decision_terms == accepted["handoff"]["decision_terms"]
    assert package.accepted_terms == ["Present same-day queue count"]
    assert package.rejected_terms == ["Automatic staffing"]
    assert package.rejected_external_tables == ["unverified-calendar"]
    assert "known_on" in package.excluded_inputs
    assert package.open_hypotheses == ["Measure impacts on weekends"]
    assert package.data_limitations == ["Receipt clock is observational"]
    assert package.agreement["acceptance"]["customer_turn_id"] == "u2"
    path = save_design_package(package, tmp_path / "package.json")
    assert load_design_package(path) == package

    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["agreement"]["handoff"]["accepted_terms"] = ["Measure impacts on weekends"]
    doc["agreement_sha256"] = canonical_sha256(doc["agreement"])
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the accepted consultation"):
        load_design_package(path)


def test_transcript_contract_uses_recorded_turns_including_final_consultation():
    accepted = _accepted()
    turns, receipt = accepted["transcript"], accepted["consultation_receipt"]
    for index, turn in enumerate(turns):
        turn["received_at"] = f"2026-12-09T10:00:0{index}+09:00"
    receipt["transcript_prefix_sha256"] = canonical_sha256(turns)
    transcript = Transcript.model_validate(dict(schema_version="2.2", artifact_scope="test_only", case_id="case",
                                                episode_id="episode", turns=turns))
    catalog = ServiceOntology.model_validate(design_artifacts(accepted)["ontology"])
    assert build_design_package(ontology=catalog, consultation_receipt=receipt, transcript=transcript).agreement["transcript"] == turns
    with pytest.raises(ValueError, match="original transcript"):
        build_design_package(ontology=catalog, consultation_receipt=receipt, transcript=turns[:-1])


def test_customer_broker_records_and_visible_offer_are_checked_when_supplied():
    accepted = _accepted()
    turns, receipt = accepted["transcript"], accepted["consultation_receipt"]
    receipt["customer_calls"] = _record_customer_turns(turns)
    offer = receipt["calls"][0]
    offer["envelope"]["payload"]["questions"] = ["Accept these terms?"]
    offer["envelope_sha256"] = canonical_sha256(offer["envelope"])
    catalog = ServiceOntology.model_validate(design_artifacts(accepted)["ontology"])
    assert build_design_package(ontology=catalog, design_agreement=accepted).approved_inputs == ["count", "prior"]

    turns[1]["text"] = "Inspect the queue."
    receipt["transcript_prefix_sha256"] = canonical_sha256(turns)
    with pytest.raises(ValueError, match="display the recorded offer questions"):
        build_design_package(ontology=catalog, design_agreement=accepted)

    turns[2]["text"] = "Changed answer."
    receipt["transcript_prefix_sha256"] = canonical_sha256(turns)
    with pytest.raises(ValueError, match="recorded customer turn"):
        build_design_package(ontology=catalog, design_agreement=accepted)


def test_revised_offers_cannot_remove_prior_customer_rejections():
    accepted = _accepted(excluded_inputs=[])
    receipt = accepted["consultation_receipt"]
    earlier = deepcopy(receipt["calls"][0])
    earlier["consultation_turn_id"] = "c0"
    body = earlier["envelope"]["payload"]
    body["excluded_inputs"] = ["events.count"]
    body["decision_terms"]["signal_columns"] = []
    earlier["envelope_sha256"] = canonical_sha256(earlier["envelope"])
    receipt["calls"].insert(0, earlier)
    accepted["transcript"][1:1] = [
        dict(turn_id="c0", role="consultation", text="Review the queue without the count."),
        dict(turn_id="u0", role="customer", text="Revise the review window.",
             scope_response=dict(proposal_turn_id="c0", choice="revise")),
    ]
    receipt["transcript_prefix_sha256"] = canonical_sha256(accepted["transcript"])
    with pytest.raises(ValueError, match="previously rejected source, term or input"):
        build_design_package(ontology="invalid ontology", design_agreement=accepted)


@pytest.mark.parametrize("invalid", [None, "wrong offer", "unrecorded clarification", "unrecorded customer"])
def test_receipt_binds_input_revision_after_recorded_clarification(invalid):
    accepted = _accepted(excluded_inputs=[], proposed_direction="Inspect the queue using count.",
                         adjustment_reason="customer_revision")
    turns, receipt = accepted["transcript"], accepted["consultation_receipt"]
    draft = receipt["calls"][0]
    payload = draft["envelope"]["payload"]
    payload.update(source_turn_ids=["u-edit"], open_questions=[], questions=["Accept these terms?"])
    draft["envelope_sha256"] = canonical_sha256(draft["envelope"])
    turns[1]["text"] = f'{payload["proposed_direction"]} Accept these terms?'

    previous = deepcopy(payload)
    previous.update(source_turn_ids=["u1"], questions=["Proceed without count?"],
                    proposed_direction="Inspect the queue without count.", adjustment_reason="added_value",
                    excluded_inputs=["events.count"])
    previous["decision_terms"]["signal_columns"] = []
    question = "Which input should we use?"
    for index, (turn_id, action, body) in enumerate([
        ("c0", "propose_scope_adjustment", previous),
        ("q0", "ask_questions", {"questions": [question]}),
    ]):
        envelope = {"actor": "consultation", "action": action, "payload": body}
        receipt["calls"].insert(index, {"envelope": envelope, "envelope_sha256": canonical_sha256(envelope),
                                         "consultation_turn_id": turn_id})
    turns[1:1] = [
        dict(turn_id="c0", role="consultation", text="Inspect the queue without count. Proceed without count?"),
        dict(turn_id="u0", role="customer", text="Can we change the inputs?"),
        dict(turn_id="q0", role="consultation", text="Please clarify." if invalid == "unrecorded clarification" else question),
        dict(turn_id="u-edit", role="customer", text="Include count as an input.",
             scope_response=dict(proposal_turn_id="q0" if invalid == "wrong offer" else "c0", choice="revise")),
    ]
    receipt["transcript_prefix_sha256"] = canonical_sha256(turns)
    if invalid != "unrecorded customer":
        receipt["customer_calls"] = _record_customer_turns(turns)

    if invalid is None:
        decision = bind_customer_decision(None, consultation_receipt=receipt, transcript=turns)
        assert decision.terms["signal_columns"] == [{"table_id": "events", "column": "count"}]
    else:
        with pytest.raises(ValueError, match="previously rejected source, term or input"):
            bind_customer_decision(None, consultation_receipt=receipt, transcript=turns)


@pytest.mark.parametrize("override", [{"decision_time": "Different clock"}, {"approved_inputs": ["known_on"]},
                                       {"accepted_terms": ["Measure impacts on weekends"]}, {"excluded_inputs": []}])
def test_receipt_wrapper_cannot_override_verified_terms(override):
    accepted = _accepted(open_hypotheses=["Measure impacts on weekends"], excluded_inputs=["known_on"])
    with pytest.raises(ValueError, match="cannot override"):
        build_design_package(ontology="invalid ontology", design_agreement={**accepted, **override})


@pytest.mark.parametrize("scope,error", [
    ({"excluded_inputs": ["events.count"]}, "accepted signal"),
    ({"rejected_external_tables": ["events"]}, "rejected source"),
    ({"accepted_terms": ["Weekends"], "open_hypotheses": ["weekends"]}, "open hypothesis"),
    ({"excluded_inputs": ["events.count"], "accepted_terms": ["events.count"]}, "accepted signal"),
])
def test_receipted_overlap_is_invalid_even_when_offer_matches(scope, error):
    accepted = _accepted(**scope)
    with pytest.raises(ValueError, match=error):
        build_design_package(ontology="invalid ontology", design_agreement=accepted)


def test_rejected_source_url_and_excluded_property_cannot_enter_approved_lineage():
    accepted = _accepted(rejected_terms=["URN:DATASET:EVENTS"])
    catalog = ServiceOntology.model_validate(design_artifacts(accepted)["ontology"])
    with pytest.raises(ValueError, match="rejected.*source"):
        build_design_package(ontology=catalog, consultation_receipt=accepted["consultation_receipt"],
                             transcript=accepted["transcript"])
    with pytest.raises(ValueError, match="rejected source"):
        prepare_design_agreement(**accepted)

    accepted = _accepted(rejected_terms=["PRIOR"])
    catalog = ServiceOntology.model_validate(design_artifacts(accepted)["ontology"])
    package = build_design_package(ontology=catalog, design_agreement=accepted)
    assert package.approved_inputs == ["count"] and "prior" in package.excluded_inputs
    with pytest.raises(ValueError, match="customer-excluded"):
        check_recipe_agreement(prepare_design_agreement(**accepted), design_artifacts(accepted)["recipe"])


def test_joined_public_data_does_not_enroll_itself_in_receipt_bound_inputs():
    accepted = _accepted()
    doc = design_artifacts(accepted)["ontology"]
    holiday = {"table_id": "calendar", "column": "holiday"}
    doc["inventory"].append(dict(table_id="calendar", source_url="urn:calendar", asset="calendar.csv", table="calendar",
                                 status="profiled", grain="day", rows=20, sha256="b" * 64, external_reference_id="public",
                                 columns=[dict(name="day_id", data_type="date", meaning="Calendar day"),
                                          dict(name="holiday", data_type="number", meaning="Holiday")]))
    doc["entities"].append(dict(
        entity_id="calendar", description="Holidays", grain="day", status="materialized", key=["day_id"],
        properties=[dict(name="day_id", data_type="date", meaning="Calendar day", availability="static",
                         sources=[{"table_id": "calendar", "column": "day_id"}]),
                    dict(name="holiday", data_type="number", meaning="Holiday", role="input",
                         availability="known_in_advance", sources=[holiday])],
    ))
    doc["relationships"] = [dict(relationship_id="calendar_join", from_entity="events", to_entity="calendar",
                                 keys=[dict(from_property="day", to_property="day_id")], meaning="Published calendar",
                                 cardinality="1:1", status="validated", evidence="Calendar matched to dates")]
    doc["external_references"] = [dict(reference_id="public", name="Public Calendar", url="urn:calendar",
                                       status="joined", connector="public_holidays", rationale="Holidays",
                                       join_or_blocker="Date match", license="Open", evidence="Published before day",
                                       relationship_ids=["calendar_join"])]
    catalog = ServiceOntology.model_validate(doc)
    package = build_design_package(ontology=catalog, consultation_receipt=accepted["consultation_receipt"],
                                   transcript=accepted["transcript"])
    assert "holiday" not in package.approved_inputs and "holiday" in package.excluded_inputs

    terms = accepted["handoff"]["decision_terms"]
    approved_table = _accepted(decision_terms=dict(terms, accepted_external_tables=["calendar"]))
    package = build_design_package(ontology=catalog, consultation_receipt=approved_table["consultation_receipt"],
                                   transcript=approved_table["transcript"])
    assert "holiday" not in package.approved_inputs and "holiday" in package.excluded_inputs

    approved_calendar = _accepted(decision_terms=dict(terms, accepted_external_tables=["calendar"],
                                                       signal_columns=[*terms["signal_columns"], holiday]))
    package = build_design_package(ontology=catalog, consultation_receipt=approved_calendar["consultation_receipt"],
                                   transcript=approved_calendar["transcript"])
    assert "holiday" in package.approved_inputs


def test_simple_dict_can_express_three_columns_and_reject_overlaps():
    from test_design_package import agreement, ontology

    plain = dict(agreement(), accepted_terms=["Check the queue"], rejected_terms=["Staffing"], open_hypotheses=["weekends"])
    package = build_design_package(ontology=ontology(), design_agreement=plain)
    assert package.accepted_terms == ["Check the queue"] and package.open_hypotheses == ["weekends"]
    with pytest.raises(ValueError, match="excluded or remains an open hypothesis"):
        build_design_package(ontology=ontology(), design_agreement=dict(plain, open_hypotheses=["x"]))


@pytest.mark.parametrize("basis,approved", [(None, []), ("Published after the decision", []),
                                            ("예측 대상일보다 앞선 날짜 중 결정 시점까지 확정된 실적만 과거 신호로 사용한다.", []),
                                            ("Prior dates only. Available before the decision.", []),
                                            ("이미 시차를 적용한 값으로 결정 전 조회 가능", ["count", "prior"]),
                                            ("Published before the decision", ["count", "prior"])])
def test_close_time_feature_and_its_alias_need_a_predecision_basis(basis, approved):
    accepted = _accepted()
    doc = design_artifacts(accepted)["ontology"]
    count = next(prop for prop in doc["entities"][0]["properties"] if prop["name"] == "count")
    count.update(availability="after_close", availability_basis=basis)
    catalog = ServiceOntology.model_validate(doc)
    package = build_design_package(ontology=catalog, consultation_receipt=accepted["consultation_receipt"],
                                   transcript=accepted["transcript"])
    assert package.approved_inputs == approved


@pytest.mark.parametrize("track", ["predictive_modeling", "reframed_prediction"])
@pytest.mark.parametrize("restricted", [False, True])
def test_receipt_admits_safe_pre_call_inputs_within_agreed_scope(track, restricted, tmp_path):
    from test_design_package import config

    features = [
        "age", "job", "marital", "education", "default", "balance", "housing", "loan",
        "contact", "day", "month", "campaign", "pdays", "previous", "poutcome",
    ]
    signals = features[:5]

    def ref(column):
        return {"table_id": "calls", "column": column}

    def prop(name, *, role="input", data_type="categorical", availability="static", **extra):
        return dict(name=name, meaning=name, role=role, data_type=data_type,
                    availability=availability, sources=[ref(name)], **extra)

    terms = dict(evidence()["handoff"]["decision_terms"], grain_columns=[ref("row_id")],
                 signal_columns=[ref(name) for name in signals], outcome_columns=[ref("y")])
    if restricted:
        terms["input_scope"] = "only_listed"
    accepted = _accepted(recommended_track=track, decision_terms=terms, excluded_inputs=["calls.blocked"],
                         rejected_terms=["CALLS.REJECTED"], open_hypotheses=["experimental"],
                         data_limitations=["Agreed static K-fold snapshot without historical value timestamps."])
    del accepted["source_profile"], accepted["source_register"]
    rejected = [
        prop("row_id", data_type="integer"),
        prop("y", role="outcome", availability="after_outcome"),
        prop("duration", data_type="number", availability="at_event", availability_basis="Known after the decision"),
        prop("recorded_at", data_type="timestamp"), prop("customer_id", data_type="identifier"),
        prop("unverified", availability="at_event"), prop("post_call_status", availability="after_outcome"),
        prop("late_release", availability_basis="Published after the decision"),
        prop("blocked"), prop("rejected"), prop("experimental"), prop("annotation", role="metadata"),
    ]
    properties = [*(prop(name) for name in features), *rejected]
    next(p for p in properties if p["name"] == "balance").update(role="feature", data_type="number", availability="static")
    next(p for p in properties if p["name"] == "poutcome").update(
        role="predictor", availability="after_close", availability_basis="Prior campaign finalized before the decision",
    )
    catalog = ServiceOntology.model_validate(dict(
        service_id="outreach", service_name="Outreach", scope="Predict a response before placing a call",
        inventory=[dict(table_id="calls", source_url="urn:calls", asset="calls.csv", table="calls", status="profiled",
                        rows=20, sha256="a" * 64, grain="call", columns=[
                            {key: p[key] for key in ("name", "data_type", "meaning")} for p in properties
                        ])],
        entities=[dict(entity_id="calls", description="Campaign calls", grain="call", status="materialized",
                       key=["row_id"], properties=properties)],
    ))

    package = build_design_package(ontology=catalog, design_agreement=accepted)
    allowed = sorted(signals if restricted else features)
    assert package.approved_inputs == allowed
    assert {p["name"] for p in rejected} <= set(package.excluded_inputs)
    assert package.outcome_columns == ["y"]
    assert package.decision_terms["signal_columns"] == [ref(name) for name in signals]
    contract = build_execution_contract(package, {**config("binary"), "target_col": "y", "row_id_col": "row_id"})
    assert contract.feature_cols == allowed
    assert contract.split_mode == "stratified_kfold"

    plain = accepted["handoff"]
    for pinned in (dict(plain, approved_inputs=["age"]),
                   dict(plain, decision_terms=dict(terms, approved_inputs=["age"]))):
        assert build_design_package(ontology=catalog, design_agreement=pinned).approved_inputs == ["age"]

    path = save_design_package(package, tmp_path / "package.json")
    assert load_design_package(path) == package
    legacy = package.model_dump(mode="json")
    del legacy["include_first_party_inputs"]
    legacy["approved_inputs"] = sorted(signals)
    legacy["excluded_inputs"] = sorted(set(legacy["excluded_inputs"]) | (set(features) - set(signals)))
    path.write_text(json.dumps(legacy), encoding="utf-8")
    assert load_design_package(path).model_dump(mode="json") == legacy
