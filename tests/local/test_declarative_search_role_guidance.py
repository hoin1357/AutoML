"""Synthetic-only snapshots of declarative role semantics and phase capabilities."""
import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from harness.broker.release import canonical_json
from harness.model_lab.orchestration.context import trusted_declarative_dev_instruction
from harness.model_lab.orchestration.declarative_controller import _search_role_capability
from harness.model_lab.orchestration.schema import (
    ASSESSMENT_SEARCH_FINISH_ACTION,
    ASSESSMENT_SEARCH_FINISH_GUIDANCE,
    declarative_assessment_search_schema,
    declarative_dev_schema,
    decode_declarative_assessment_search_turn,
    decode_declarative_dev_turn,
)


def test_normal_dev_wire_unchanged_and_no_assessment_authority():
    instruction, wire, name, phase = _search_role_capability(None)
    assert instruction == trusted_declarative_dev_instruction()
    assert wire == canonical_json(declarative_dev_schema())
    # The pre-existing DEV instruction and schema remain byte-identical.
    assert hashlib.sha256(instruction.encode()).hexdigest() == "89f207c30731de96e6fbf7aeca02b176db0333aade290dd564aa911cdc15abeb"
    assert hashlib.sha256(wire.encode()).hexdigest() == "9df2eab7707350a6a8d5ec634077b3b457bc2e7850364e46c4198ca59b4e5bbc"
    assert name == "DeclarativeDevDesignTurn" and phase is None
    assert ASSESSMENT_SEARCH_FINISH_ACTION not in instruction
    assert ASSESSMENT_SEARCH_FINISH_ACTION not in json.loads(wire)["properties"]["action"]["enum"]


@pytest.mark.parametrize("fixture_only,mode", [(True, "fixture"), (False, "app-owned")])
def test_prospective_role_and_wire_describe_the_same_search_only_phase(fixture_only, mode):
    instruction, wire, name, phase = _search_role_capability(
        {"fixture_only": fixture_only, "comparison_rule_id": "constant_median"})
    assert phase == {"fixture_only": fixture_only, "comparison_rule_id": "constant_median",
                     "finish_action": ASSESSMENT_SEARCH_FINISH_ACTION, "official_evaluation": False}
    assert name == "DeclarativeAssessmentSearchTurn"
    # Both real and fixture Search must use the same schema that the exact
    # request/response finish-evidence verifier reconstructs.
    assert wire == canonical_json(declarative_assessment_search_schema())
    schema = json.loads(wire)
    assert schema["required"] == declarative_dev_schema()["required"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["action"]["enum"] == (
        declarative_dev_schema()["properties"]["action"]["enum"] + [ASSESSMENT_SEARCH_FINISH_ACTION])
    description = schema["properties"]["action"]["description"]
    assert "either a prospective fixture or a prospective app-owned assessment" in description
    assert "fixture only" not in description
    assert f"This is a prospective {mode} Search stage." in instruction
    assert ASSESSMENT_SEARCH_FINISH_GUIDANCE in instruction and ASSESSMENT_SEARCH_FINISH_GUIDANCE in description
    assert "It selects no candidate or baseline, freezes nothing and authorizes no evaluation." in description
    assert "a separate explicit post-Confirmation role choice" in description
    assert "report_dev_results ends with a development-only report instead." in description
    assert "This Search role has no authority to access protected data" in instruction
    assert "No token estimate is actual billed usage." in instruction
    assert ("fixture-only assessment remains a synthetic test" in instruction) is fixture_only

    finish = {"action": ASSESSMENT_SEARCH_FINISH_ACTION, "reason": "Synthetic test only.",
              "experiment": None, "recommended_bundle_id": None, "missing_signals": None}
    assert Draft202012Validator(schema).is_valid(finish)
    assert decode_declarative_assessment_search_turn(finish) == finish
    for illegal in ({"recommended_bundle_id": "decl-" + "a" * 24}, {"experiment": "{}"},
                    {"missing_signals": ["x"]}, {"reason": None}):
        with pytest.raises(ValueError):
            decode_declarative_assessment_search_turn(finish | illegal)
    with pytest.raises(ValueError):
        decode_declarative_dev_turn(finish)
    # Declining further assessment in favor of an actual measured-DEV report
    # remains an allowed role decision; the app may never force a finish.
    report = finish | {"action": "report_dev_results"}
    assert decode_declarative_assessment_search_turn(report) == decode_declarative_dev_turn(report)


def test_role_capability_limits_match_pre_design_facts():
    from harness.model_lab import declarative_dev, referee
    from harness.model_lab.declarative_final_plan import compile_final_split_plan
    from harness.model_lab.orchestration.context import _declarative_tool
    from test_declarative_final_plan import case, proposal, relative

    package, base, authority = case()
    authority = authority.model_copy(update={"fixture_evaluator_capability": "synthetic_named_baseline_v1"})
    compilation = compile_final_split_plan(proposal(assessment_criterion=relative()), package, base, authority)
    limits = _declarative_tool(referee.parse_recipe(compilation.recipe))["limits"]
    assert all(limits[key] == value for key, value in declarative_dev.pre_design_capabilities()["data_limits"].items())


def test_assessment_consultation_accepts_row_grain_despite_source_local_counter(tmp_path, monkeypatch):
    from harness.broker import AutoMessageBroker, PromptRelease, RoleArtifact, RoleScope, TransportResult
    from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
    from harness.contracts.consultation import render_consultation_offer
    from test_assessment_worker import GOAL, _offer, _ontology, _pad

    transport = DotAssessmentResearchTransport(tmp_path / "synthetic-mailbox", model="gpt-6.2-astra",
        reasoning_effort="ultra", assessment_authority_sha256="a" * 64,
        max_calls=2, max_seconds=60, max_response_bytes=100_000)
    release = PromptRelease.load(Path(__file__).resolve().parents[2] / "prompts", model_config=transport.run_spec())
    broker = AutoMessageBroker(release, transport, authorize_attempt=lambda r: None,
        record_attempt_result=lambda r, result: None)
    scope = RoleScope("invented", "episode", "consultation", "CONSULTING")
    state = {"case_id": scope.case_id, "episode_id": scope.episode_id, "workflow_state": scope.stage,
             "awaiting_offer": True, "semantic_consultation": True, "public_research": False}
    profile = {"tables": [{"table_id": "input", "rows": 100, "columns": [
        {"name": "row_id", "data_type": "integer", "missing_rate": 0,
         "column_profile": {"distinct_count": 100, "cardinality_ratio": 1.0, "monotonic": True}},
        {"name": "x", "data_type": "number", "missing_rate": 0},
        {"name": "outcome", "data_type": "number", "missing_rate": 0},
    ]}]}
    artifacts = tuple(RoleArtifact.freeze(name, kind, scope.case_id, scope.episode_id, frozenset({scope.actor}), value)
                      for name, kind, value in (
                          ("dialogue", "transcript", {"turns": [
                              {"turn_id": "customer-1", "role": "customer", "text": GOAL}]}),
                          ("data-profile", "data_profile", profile)))
    request = broker.prepare(scope, state, artifacts, artifact_scope="service")
    system = request.context.messages[0][1]
    assert "원천 내부에서만 유일한 행 번호·순번과 원천 간에도 같은 관측을 가리키는 식별자를 구분하세요." in system
    assert "원천 간 고유성은 근거가 있을 때만 주장하세요." in system
    assert "근거 있는 다른 관측 키를 제안하세요." in system
    facts = json.loads(request.context.messages[1][1])
    assert facts["app_tool_capabilities"]["observation_unit"]["physical_key_or_explicit_row_grain"] is True
    # The fixture has a distinct row counter, but the role explicitly chooses
    # row-grain rather than claiming global identity. No app inference or
    # actual provider call occurs in this fixture.
    answer = _offer()
    answer["payload"]["decision_terms"].update(grain_columns=[], row_grain_table="input")
    answer["payload"]["excluded_inputs"] = ["row_id"]
    schema = json.loads(request.context.schema_json)
    response = _pad(answer, schema)
    monkeypatch.setattr("harness.broker.service.send_attempt",
        lambda t, context: TransportResult("completed", json.dumps(response, ensure_ascii=False)))
    receipt = broker.accept(request, broker.send(request), current_state=state).envelope
    terms = receipt["payload"]["decision_terms"]
    assert terms["grain_columns"] == []
    assert terms["row_grain_table"] == "input"

    # Preserve the role's explicit observation grain on handoff and let the
    # ontology omit any key for the physically present source-local counter.
    accepted_turns = {"turns": [
        {"turn_id": "customer-1", "role": "customer", "text": GOAL},
        {"turn_id": "adviser-1", "role": "consultation", "text": render_consultation_offer(receipt["payload"])},
        {"turn_id": "customer-2", "role": "customer", "text": "수락합니다",
         "scope_response": {"proposal_turn_id": "adviser-1", "choice": "accept"}},
    ]}
    transcript = RoleArtifact.freeze("dialogue", "transcript", scope.case_id, scope.episode_id,
                                     frozenset({"consultation"}), accepted_turns)
    handoff = broker.finalize_consultation(scope, (transcript, artifacts[1]), receipt)["payload"]
    onto_scope = RoleScope(scope.case_id, scope.episode_id, "ontology", "ONTOLOGY_BUILDING")
    onto_state = {"case_id": scope.case_id, "episode_id": scope.episode_id,
                  "workflow_state": onto_scope.stage, "public_research": False}
    onto_artifacts = tuple(RoleArtifact.freeze(name, kind, scope.case_id, scope.episode_id,
                                              frozenset({"ontology"}), value)
                           for name, kind, value in (("handoff", "consultation_handoff", handoff),
                                                     ("data-profile", "data_profile", profile)))
    onto_request = broker.prepare(onto_scope, onto_state, onto_artifacts, artifact_scope="service")
    assert "원천 간 고유성은 근거가 있을 때만 주장하세요." in onto_request.context.messages[0][1]
    ontology = _ontology()
    ontology["payload"]["entities"][0].update(key_columns=[], source_status="documented")
    ontology["payload"]["excluded_inputs"] = ["row_id"]
    ontology_response = _pad(ontology, json.loads(onto_request.context.schema_json))
    monkeypatch.setattr("harness.broker.service.send_attempt",
        lambda t, context: TransportResult("completed", json.dumps(ontology_response, ensure_ascii=False)))
    envelope = broker.accept(onto_request, broker.send(onto_request), current_state=onto_state).envelope
    assert envelope["payload"]["entities"][0]["key_columns"] == []
    assert envelope["payload"]["entities"][0]["source_status"] == "documented"
