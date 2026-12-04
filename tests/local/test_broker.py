import json
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import pytest

from harness.broker import (
    AutoMessageBroker,
    BrokerError,
    ContextBuilder,
    OpenAIResponsesTransport,
    PromptRelease,
    RoleArtifact,
    RoleScope,
    ScriptedTransport,
    TransportResult,
    provider_schema,
    replay_consultation,
)


pytestmark = pytest.mark.local_contract
ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "prompts"
GOLDEN = ROOT / "tests" / "fixtures" / "broker"


def fixture(name):
    return json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8-sig"))


def consultation_inputs():
    scope = RoleScope("case", "episode", "consultation", "CONSULTING")
    state = {"case_id": scope.case_id, "episode_id": scope.episode_id, "workflow_state": scope.stage}
    transcript = RoleArtifact.freeze(
        "transcript", "transcript", scope.case_id, scope.episode_id, frozenset({"consultation"}),
        {"turns": [
            {"turn_id": "u0", "role": "customer", "text": "판매 수량을 확인하고 싶어요."},
            {"turn_id": "secret", "role": "model_design", "text": "private_model_input"},
        ]},
    )
    return scope, state, transcript


def question(**changes):
    payload = {
        "source_turn_ids": ["u0"],
        "questions": ["어느 상품을 보시나요?"],
        "customer_brief": None,
        "ready_for_ontology": None,
        "ready_for_training": None,
        "open_questions": [],
    }
    return {"action": "ask_questions", "payload": {**payload, **changes}}


def test_original_handoff_and_three_question_replay():
    expected = fixture("broker_response_completed")
    transcript = fixture("fixture_transcript")
    results = replay_consultation(transcript, fixture_handoff=expected, prompt_root=PROMPTS)
    assert [response["action"] for response in results] == ["ask_questions"] * 3 + [expected["action"]]
    assert results[-1] == expected
    assert [r["payload"]["questions"][0] for r in results[:-1]] == [turn["text"] for turn in transcript["turns"][1::2]]


def test_independent_context_filters_other_roles_and_denies_bad_scope():
    scope, _, transcript = consultation_inputs()
    builder = ContextBuilder(PromptRelease.load(PROMPTS))
    own = builder.build(scope, (transcript,))
    fresh = builder.build(scope, ())
    assert "판매 수량" in own.messages[1][1]
    assert "private_model_input" not in own.messages[1][1]
    assert json.loads(fresh.messages[1][1]) == {"artifacts": []}
    for denied in (
        replace(transcript, case_id="another"),
        replace(transcript, episode_id="earlier"),
        replace(transcript, kind="evaluation_rubric"),
        replace(transcript, kind="customer_card"),
        replace(transcript, audiences=frozenset({"model_design"})),
    ):
        with pytest.raises(PermissionError):
            builder.build(scope, (denied,))
    with pytest.raises(PermissionError):
        builder.build(replace(scope, stage="DESIGNING"), ())
    with pytest.raises(ValueError, match="digest"):
        builder.build(scope, (replace(transcript, sha256="0" * 64),))


def test_idempotent_conflict_and_late_attempt():
    scope, state, transcript = consultation_inputs()
    broker = AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([question(), question()]))
    request = broker.prepare(scope, state, (transcript,), logical_request_id="initial")
    retry = broker.prepare(scope, state, (transcript,), logical_request_id="initial")
    result = broker.send(request)
    late_result = broker.send(retry)
    receipt = broker.accept(request, result, current_state=state)
    assert not receipt.duplicate
    assert receipt.envelope["request_id"] == request.request_id
    advanced = {**state, "workflow_state": "ONTOLOGY_BUILDING"}
    assert broker.accept(request, result, current_state=advanced).duplicate
    with pytest.raises(BrokerError, match="LLM_RESPONSE_CONFLICT"):
        broker.accept(request, TransportResult("incomplete"), current_state=state)
    with pytest.raises(BrokerError, match="LLM_LOGICAL_REQUEST_COMMITTED"):
        broker.accept(retry, late_result, current_state=state)
    with pytest.raises(BrokerError, match="LLM_ATTEMPT_ALREADY_SENT"):
        broker.send(request)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (question(source_turn_ids=["missing"]), "LLM_SEMANTIC_INVALID"),
        (question(questions=["a", "b", "c"]), "LLM_SEMANTIC_INVALID"),
        (question(ready_for_training=True), "LLM_SCHEMA_INVALID"),
        ({"request_id": "spoof", **question()}, "LLM_SCHEMA_INVALID"),
        (TransportResult("completed", '{"action":"duplicate","action":"other"}'), "LLM_SCHEMA_INVALID"),
        (TransportResult("incomplete", '{"action":'), "LLM_INCOMPLETE"),
        (TransportResult("refusal"), "LLM_REFUSAL"),
        (TransportResult("missing_output"), "LLM_MISSING_OUTPUT"),
    ],
)
def test_response_failures_do_not_commit(reply, expected):
    scope, state, transcript = consultation_inputs()
    broker = AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([reply, question()]))
    with pytest.raises(BrokerError, match=expected):
        broker.dispatch(scope, state, (transcript,), logical_request_id="request")
    assert broker.dispatch(scope, state, (transcript,), logical_request_id="request").envelope["actor"] == scope.actor


def test_stale_response_cannot_apply_even_if_payload_is_valid():
    scope, state, transcript = consultation_inputs()
    broker = AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([question()]))
    request = broker.prepare(scope, state, (transcript,))
    result = broker.send(request)
    with pytest.raises(BrokerError, match="LLM_STALE_RESPONSE"):
        broker.accept(request, result, current_state={**state, "new_message": True})


def test_prompt_release_includes_each_contributing_hash(tmp_path):
    prompts = tmp_path / "prompts"
    copytree(PROMPTS, prompts)
    before = PromptRelease.load(prompts)
    consultation_file = prompts / "consultation.md"
    consultation_file.write_text("바뀐 프롬프트.", encoding="utf-8")
    after = PromptRelease.load(prompts)
    assert before.release_id != after.release_id
    assert before.for_role("ontology").prompt_hash == after.for_role("ontology").prompt_hash
    assert "바뀐" not in before.for_role("consultation").instruction
    production = PromptRelease.load(prompts, model_config={"provider": "other"})
    assert after.release_id != production.release_id


def test_live_transport_builds_strict_independent_calls_and_never_retries():
    calls = []
    payload = json.dumps(question(), ensure_ascii=False)

    def create_response(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="message", status="completed", content=[
                SimpleNamespace(type="output_text", text=payload)
            ])],
            model="configured-snapshot",
            _request_id="mock-1",
            usage=SimpleNamespace(input_tokens=150, output_tokens=40),
        )

    def create_client(**kwargs):
        assert kwargs["max_retries"] == 0
        assert kwargs["timeout"] == 30
        return SimpleNamespace(responses=SimpleNamespace(create=create_response))

    transport = OpenAIResponsesTransport(
        "configured-model", max_output_tokens=800, timeout_seconds=30, client_factory=create_client,
    )
    scope, state, transcript = consultation_inputs()
    release = PromptRelease.load(PROMPTS, model_config=transport.run_spec())
    with pytest.raises(BrokerError, match="LLM_LIVE_BUDGET_REQUIRED"):
        AutoMessageBroker(release, transport).prepare(scope, state, (transcript,), artifact_scope="service")
    ledger = []
    broker = AutoMessageBroker(
        release, transport,
        authorize_attempt=lambda request: ledger.append(("reserved", request.request_id)),
        record_attempt_result=lambda request, result: ledger.append(("accounted", result.input_tokens)),
    )
    with pytest.raises(BrokerError, match="LLM_LIVE_FIXTURE_DENIED"):
        broker.prepare(scope, state, (transcript,))
    response = broker.dispatch(scope, state, (transcript,), artifact_scope="service")
    assert response.envelope["payload"]["questions"] == ["어느 상품을 보시나요?"]
    assert ledger == [("reserved", response.envelope["request_id"]), ("accounted", 150)]
    assert len(calls) == 1
    assert not ({"previous_response_id", "conversation", "tools"} & calls[0].keys())
    assert calls[0]["store"] is False
    assert calls[0]["text"] == {"format": {
        "type": "json_schema", "name": "ConsultationStep", "strict": True, "schema": provider_schema("consultation"),
    }}


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (SimpleNamespace(status="incomplete"), "incomplete"),
        (SimpleNamespace(status="completed", output=[SimpleNamespace(
            type="message", status="completed", content=[SimpleNamespace(type="refusal")]
        )]), "refusal"),
        (SimpleNamespace(status="completed", output=[SimpleNamespace(type="function_call")]), "missing_output"),
    ]
)
def test_openai_partial_refusal_and_tool_only_are_rejected(response, expected):
    scope, _, transcript = consultation_inputs()
    context = ContextBuilder(PromptRelease.load(PROMPTS)).build(scope, (transcript,))
    transport = OpenAIResponsesTransport(
        "configured-model", max_output_tokens=800,
        client_factory=lambda **_: SimpleNamespace(responses=SimpleNamespace(create=lambda **_: response)),
    )
    assert transport.send(context).status == expected


def test_all_committed_provider_schemas_match_role_dtos():
    release = PromptRelease.load(PROMPTS)
    for role in release.roles:
        schema_file = ROOT / "schemas" / "llm" / f"{role.schema_name}.schema.json"
        declared_schema = json.loads(schema_file.read_text(encoding="utf-8"))
        assert declared_schema == provider_schema(role.actor)
        assert declared_schema["type"] == "object"
        assert declared_schema["additionalProperties"] is False
        assert set(declared_schema["required"]) == declared_schema["properties"].keys()


def test_optional_local_credential_only_reaches_sdk_client():
    fake_key = "fake-test-credential"
    received = []

    def create_client(**kwargs):
        received.append(kwargs["api_key"])
        raise RuntimeError("SDK setup detail contains " + fake_key)

    transport = OpenAIResponsesTransport(
        "model", max_output_tokens=800, api_key=fake_key, client_factory=create_client,
    )
    scope, _, transcript = consultation_inputs()
    context = ContextBuilder(PromptRelease.load(PROMPTS)).build(scope, (transcript,))
    assert received == []
    assert "api_key" not in transport.run_spec()
    assert fake_key not in json.dumps(transport.run_spec())
    result = transport.send(context)
    assert received == [fake_key]
    assert result == TransportResult("not_configured")
    assert fake_key not in repr(result)
