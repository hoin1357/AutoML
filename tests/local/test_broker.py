import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from harness._pipeline_intake import _broker as intake_broker, _dispatch as dispatch_intake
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
from harness.broker.context import _validation_feedback
from harness.broker.dto import ConsultationStep
from harness.broker.release import autonomous_model_design_instruction, customer_report_instruction, split_design_instruction
from harness.contracts.common import canonical_sha256
from harness.model_lab.design_agreement import bind_customer_decision
from test_consultation_design_consent import SCOPE, broker_for, dispatch, exchange, handoff, offer, ref, revision_broker
from test_ontology_harness import _artifact, _dispatch, _inputs, _property, _proposal


pytestmark = pytest.mark.local_contract
ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "prompts"
GOLDEN = ROOT / "tests" / "fixtures" / "broker"


def fixture(name):
    return json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8-sig"))


def test_input_meaning_belongs_to_the_displayed_scope_and_must_be_unambiguous():
    from harness.broker.service import _displayed_input_labels

    names = [ref("InspectionYear", "items"), ref("InspectionMonth", "items")]
    scope = {"proposed_direction": "검사 연월을 뺍니다.", "excluded_inputs": ["items.InspectionMonth", "items.InspectionYear"]}
    result = _displayed_input_labels(scope, names)
    assert all("검사 연월" in result[column["column"]] for column in names)
    assert all("배송 연월" not in labels for labels in result.values())
    scope["excluded_inputs"].append("items.DispatchMonth")
    assert "검사 연월" not in _displayed_input_labels(scope, names).get("InspectionYear", set())


def test_preserving_inputs_does_not_hide_a_separate_requested_revision():
    from harness.broker.service import _revision_clauses, _revision_focus

    edit = "전체 반응 수를 별도 연구 대상으로 지정해 주세요"
    assert _revision_focus(_revision_clauses(edit + ". 입력 조건은 그대로 유지해 주세요.")) == edit
    assert not _revision_focus(_revision_clauses("입력 조건은 그대로 유지해 주세요."))
    assert "10건" in _revision_focus(_revision_clauses("입력 조건은 그대로 유지해 주세요. 10건으로 바꿔 주세요."))


def test_offer_revision_schema_accepts_the_same_structured_metric_as_the_original():
    from harness.broker.dto import consultation_revision_schema

    revision = consultation_revision_schema(provider_schema("consultation"))
    validator = Draft202012Validator(revision)
    change = {"field": "decision_terms.objective_spec", "value": {"metric_id": "mae"}}
    payload = {"action": "propose_scope_adjustment", "payload": {
        "proposed_direction": "단가의 평균 절대오차로 비교합니다.", "questions": ["진행할까요?"], "changes": [change]}}
    validator.validate(payload)
    change["value"] = {"metric_id": "unregistered"}
    assert not validator.is_valid(payload)
    change["value"] = None
    validator.validate(payload)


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
    assert "바뀐 프롬프트." not in before.for_role("consultation").instruction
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
    transmitted = provider_schema("consultation")
    transmitted.pop("title", None)
    assert calls[0]["text"] == {"format": {
        "type": "json_schema", "name": "ConsultationStep", "strict": True, "schema": transmitted,
    }}


@pytest.mark.parametrize("configured,request_limit,expected", [
    (None, None, None), (None, 24000, 24000), (800, None, 800), (800, 500, 500), (800, 900, 800),
])
def test_openai_uses_only_explicit_output_limits(configured, request_limit, expected):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status="incomplete")

    transport = OpenAIResponsesTransport(
        "fixture-model", max_output_tokens=configured,
        client_factory=lambda **_: SimpleNamespace(responses=SimpleNamespace(create=create)),
    )
    scope, _, transcript = consultation_inputs()
    context = ContextBuilder(PromptRelease.load(PROMPTS)).build(scope, (transcript,))
    assert transport.send(replace(context, max_output_tokens=request_limit)).status == "incomplete"
    assert transport.run_spec()["max_output_tokens"] == configured
    assert len(calls) == 1
    if expected is None:
        assert "max_output_tokens" not in calls[0]
    else:
        assert calls[0]["max_output_tokens"] == expected


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_openai_rejects_invalid_explicit_output_limits(limit):
    with pytest.raises(ValueError):
        OpenAIResponsesTransport("fixture-model", max_output_tokens=limit)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (SimpleNamespace(status="incomplete"), "incomplete"),
        (SimpleNamespace(status="completed", output=[SimpleNamespace(
            type="message", status="completed", content=[SimpleNamespace(type="refusal")]
        )]), "refusal"),
        (SimpleNamespace(status="completed", output=[SimpleNamespace(type="function_call")]), "missing_output"),
        (SimpleNamespace(status="completed", output=5), "missing_output"),
        (SimpleNamespace(status="completed", output=[SimpleNamespace(
            type="message", status="completed", content=5,
        )]), "missing_output"),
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


@pytest.mark.parametrize("code,kind,status", [
    ("rate_limit_exceeded", "tokens", "rate_limited"),
    ("insufficient_quota", "insufficient_quota", "quota_exceeded"),
    ("credit_balance_exhausted", "billing_error", "quota_exceeded"),
    ("project_spend_limit_exceeded", "billing_error", "quota_exceeded"),
    (None, "insufficient_quota", "quota_exceeded"),
])
def test_openai_429_retries_only_transient_limits(code, kind, status):
    openai = pytest.importorskip("openai")
    import httpx
    from harness.broker.transport import transport_retry_delay

    def respond(request):
        return httpx.Response(429, json={"error": {"type": kind, "code": code, "message": "private detail"}})

    scope, _, transcript = consultation_inputs()
    context = ContextBuilder(PromptRelease.load(PROMPTS)).build(scope, (transcript,))
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        transport = OpenAIResponsesTransport(
            "fixture-model", api_key="local-fixture", max_output_tokens=800,
            client_factory=lambda **options: openai.OpenAI(http_client=http, **options),
        )
        result = transport.send(context)
    assert result.status == status
    assert transport_retry_delay(result.status, 1) == (15 if status == "rate_limited" else None)
    assert "private detail" not in repr(result)


def test_all_committed_provider_schemas_match_role_dtos():
    release = PromptRelease.load(PROMPTS)
    for role in release.roles:
        schema_file = ROOT / "schemas" / "llm" / f"{role.schema_name}.schema.json"
        declared_schema = json.loads(schema_file.read_text(encoding="utf-8"))
        assert declared_schema == provider_schema(role.actor)
        assert declared_schema["type"] == "object"
        assert declared_schema["additionalProperties"] is False
        assert set(declared_schema["required"]) == declared_schema["properties"].keys()


def test_ontology_provider_schema_documents_public_connector_join_keys():
    definitions = provider_schema("ontology")["$defs"]
    reference = definitions["ExternalReferenceProposal"]["properties"]
    for field in ("join_keys", "left_on", "right_on"):
        description = reference[field]["description"]
        assert '["calendar_date"]' in description
        assert '["forecast_target_date"]' in description
        assert '["observation_date"]' in description
        assert "generic_public_table" in description
        assert "null" in description
        assert '["date"]' not in description
        assert "['date']" not in description

    parameters = definitions["PublicParametersProposal"]["properties"]
    for field in ("weather_provider", "date_start"):
        description = parameters[field]["description"]
        assert "open_meteo가 2022-01-01" in description
        assert "gfs_archive가 2021-05-01" in description


@pytest.mark.parametrize(("name", "loader"), [
    ("split_designer", split_design_instruction),
    ("autonomous_model_design", autonomous_model_design_instruction),
    ("customer_report", customer_report_instruction),
])
def test_active_design_workflows_share_the_release_manifest(tmp_path, name, loader):
    prompts = tmp_path / "prompts"
    copytree(PROMPTS, prompts)
    active = PromptRelease.load(prompts)
    assert "model_design" not in {role.actor for role in active.roles}
    assert PromptRelease.load(prompts, version="2.4.0").for_role("model_design")

    manifest_path = prompts / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["workflows"][name]["prompt"] = "alternate_design.md"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    selected = prompts / "alternate_design.md"
    selected.write_text("등록한 설계 지침\n", encoding="utf-8")
    renamed = PromptRelease.load(prompts)
    assert "등록한 설계 지침" in loader(prompts)

    selected.write_text("수정한 설계 지침\n", encoding="utf-8")
    assert PromptRelease.load(prompts).release_id != renamed.release_id
    assert PromptRelease.load(prompts).roles == active.roles

    del manifest["workflows"][name]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="active workflows"):
        PromptRelease.load(prompts)


def test_current_provider_schema_accepts_a_short_consultation_question():
    schema = provider_schema("consultation")
    validator = Draft202012Validator(schema)
    short_question = {"action": "ask_questions", "payload": {
        "source_turn_ids": ["u0"], "questions": ["What time is the review?"], "open_questions": [],
    }}
    assert validator.is_valid(short_question)
    short_question["payload"]["decision_terms"] = None
    assert not validator.is_valid(short_question)


_EMPTY_QUESTION_SCOPE_FIELDS = (
    "infeasible_requests", "required_additional_data", "enrichment_suggestions", "unobserved_signals",
    "accepted_terms", "rejected_terms", "rejected_external_tables", "excluded_inputs", "open_hypotheses",
    "data_limitations",
)


@pytest.mark.parametrize("empty", [None, []])
def test_current_broker_accepts_and_normalizes_empty_scope_lists_on_questions(empty):
    schema = provider_schema("consultation")
    fields = schema["$defs"]["ConsultationPayload"]["properties"]
    reply = question()
    reply["payload"] = {
        **dict.fromkeys(fields), **reply["payload"], **dict.fromkeys(_EMPTY_QUESTION_SCOPE_FIELDS, empty),
    }
    Draft202012Validator(schema).validate(reply)
    scope, state, transcript = consultation_inputs()
    broker = AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([reply]), require_decision_terms=True)
    payload = broker.dispatch(scope, state, (transcript,)).envelope["payload"]
    assert payload == {"source_turn_ids": ["u0"], "questions": ["어느 상품을 보시나요?"], "open_questions": []}


def test_broker_normalizes_null_open_questions_for_question_receipts():
    scope, state, transcript = consultation_inputs()
    reply = question(open_questions=None)
    broker = AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([reply]))
    assert broker.dispatch(scope, state, (transcript,)).envelope["payload"]["open_questions"] == []


def test_question_normalization_still_checks_raw_fields_against_the_pinned_schema():
    scope, state, transcript = consultation_inputs()
    release = PromptRelease.load(PROMPTS, version="2.4.0")
    broker = AutoMessageBroker(release, ScriptedTransport([question(accepted_terms=[])]))
    with pytest.raises(BrokerError, match="LLM_SCHEMA_INVALID") as error:
        broker.dispatch(scope, state, (transcript,))
    assert error.value.reason == "invalid_pinned_contract"


@pytest.mark.parametrize("field", _EMPTY_QUESTION_SCOPE_FIELDS)
def test_current_broker_rejects_substantive_scope_lists_on_questions(field):
    scope, state, transcript = consultation_inputs()
    reply = question(**{field: ["하루에 한 번 확인합니다."]})
    broker = AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([reply]), require_decision_terms=True)
    with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID") as error:
        broker.dispatch(scope, state, (transcript,))
    assert error.value.reason == "question_contains_scope"


def test_current_broker_rejects_decision_terms_on_questions():
    scope, state, transcript = consultation_inputs()
    reply = question(decision_terms={
        "original_option": "판매 수량을 확인하고 싶어요.", "keep_original": True,
        "action": "판매 수량 확인", "decision_time": "매일 아침", "comparison": "전날 수량",
        "grain_columns": [], "signal_columns": [], "outcome_columns": [],
        "accepted_external_tables": [], "rejected_external_tables": [],
    })
    broker = AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([reply]), require_decision_terms=True)
    with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID") as error:
        broker.dispatch(scope, state, (transcript,))
    assert error.value.reason == "question_contains_scope"


@pytest.mark.parametrize("action", ["propose_scope_adjustment", "submit_consultation_handoff"])
def test_consultation_dto_preserves_explicit_empty_scope_lists_when_defining_scope(action):
    reply = question(**dict.fromkeys(_EMPTY_QUESTION_SCOPE_FIELDS, []))
    step = ConsultationStep.model_validate({**reply, "action": action})
    for field in _EMPTY_QUESTION_SCOPE_FIELDS:
        assert getattr(step.payload, field) == []
    with pytest.raises(ValidationError, match="open_questions"):
        ConsultationStep.model_validate({**question(open_questions=None), "action": action})


@pytest.mark.parametrize(("reply", "code", "reason"), [
    (TransportResult("completed", '{"raw_data_SENTINEL":'), "LLM_SCHEMA_INVALID", "invalid_json"),
    (question(ready_for_training=True), "LLM_SCHEMA_INVALID", "invalid_response_shape"),
    (question(source_turn_ids=["raw_data_SENTINEL"]), "LLM_SEMANTIC_INVALID", "invalid_source_turn_ids"),
])
def test_broker_replays_safe_validation_reason(reply, code, reason):
    scope, state, transcript = consultation_inputs()
    broker = AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([reply]))
    request = broker.prepare(scope, state, (transcript,))
    result = broker.send(request)
    for _ in range(2):
        with pytest.raises(BrokerError) as error:
            broker.accept(request, result, current_state=state)
        assert str(error.value) == error.value.code == code
        assert error.value.reason == reason


@pytest.mark.parametrize(("reply", "status", "code"), [
    (TransportResult("rate_limited", provider_request_id="req-123"), "rate_limited", "LLM_RATE_LIMITED"),
    (TransportResult("unavailable", provider_request_id="req-123"), "unavailable", "LLM_UNAVAILABLE"),
    (TransportResult("completed", "  "), "missing_output", "LLM_MISSING_OUTPUT"),
])
def test_broker_replays_transport_status_without_raw_metadata(reply, status, code):
    scope, state, transcript = consultation_inputs()
    reply = replace(reply, actual_model="C:/private_dir/provider_debug", input_tokens="provider_debug")
    broker = AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([reply]))
    request = broker.prepare(scope, state, (transcript,))
    result = broker.send(request)
    assert result.status == status
    assert result.provider_request_id == reply.provider_request_id
    assert result.actual_model is result.input_tokens is None
    for _ in range(2):
        with pytest.raises(BrokerError) as error:
            broker.accept(request, result, current_state=state)
        assert str(error.value) == code
        assert error.value.transport_status == status


@pytest.mark.parametrize(("message", "status"), [
    ("rate_limit_exceeded", "rate_limited"),
    ("usage_limit_reached", "rate_limited"),
    ("HTTP 503 Service Unavailable", "unavailable"),
    ("request timed out", "timeout"),
    ("not logged in", "not_configured"),
])
def test_codex_reports_safe_failure_status_for_failed_turn(tmp_path, message, status):
    from harness.broker.codex_transport import CodexEphemeralTransport

    transport = object.__new__(CodexEphemeralTransport)
    process = SimpleNamespace(
        returncode=1, stderr="",
        stdout="\n".join(json.dumps(event) for event in (
            {"type": ["unrecognized"]},
            {"type": "turn.failed", "error": {"message": message, "detail": "provider value"}},
        )),
    )
    assert transport._result(process, tmp_path / "reply.json") == TransportResult(status)


# The fixture uses aliases for the three Ames headers that start with digits.
_HOUSE_PRICE_INPUTS = """
    MSSubClass MSZoning LotFrontage LotArea Street Alley LotShape LandContour Utilities LotConfig LandSlope
    Neighborhood Condition1 Condition2 BldgType HouseStyle OverallQual OverallCond YearBuilt YearRemodAdd
    RoofStyle RoofMatl Exterior1st Exterior2nd MasVnrType MasVnrArea ExterQual ExterCond Foundation
    BsmtQual BsmtCond BsmtExposure BsmtFinType1 BsmtFinSF1 BsmtFinType2 BsmtFinSF2 BsmtUnfSF TotalBsmtSF
    Heating HeatingQC CentralAir Electrical FirstFlrSF SecondFlrSF LowQualFinSF GrLivArea BsmtFullBath BsmtHalfBath
    FullBath HalfBath BedroomAbvGr KitchenAbvGr KitchenQual TotRmsAbvGrd Functional Fireplaces FireplaceQu
    GarageType GarageYrBlt GarageFinish GarageCars GarageArea GarageQual GarageCond PavedDrive WoodDeckSF
    OpenPorchSF EnclosedPorch ThreeSsnPorch ScreenPorch PoolArea PoolQC Fence MiscFeature MiscVal SaleType SaleCondition
    MoSold YrSold
""".split()
_HOUSE_PRICE_REQUEST = "제안은 바꿔 주세요. 거래 연월도 확인할 수 있으니 Id를 제외한 사전 속성 79개를 모두 써 주세요"


@pytest.fixture
def house_price_revision():
    opening = {"turn_id": "u1", "role": "customer", "text": "매매 가격을 예측해 주세요."}
    sources = {"meta": {"tables": [{"table_id": "t", "status": "profiled", "columns": [
        "Id", *_HOUSE_PRICE_INPUTS, {"name": "log_sale_price", "availability": "after_outcome"},
    ]}]}}
    first = offer()
    first["payload"].update(
        questions=["거래 연월을 뺀 범위로 진행할까요?"], recommended_track="predictive_modeling",
        proposed_direction="거래 연월을 언제 확인하는지 알 수 없어 거래 연월을 뺀 속성으로 매매 가격을 예측합니다.",
        proposed_grain="주택 거래별", adjustment_reason=None,
        excluded_inputs=["t.log_sale_price", "t.MoSold", "t.YrSold"],
        rejected_terms=["임대 가격 예측"], rejected_external_tables=["broker_prices"],
    )
    first["payload"]["decision_terms"].update(
        original_option=opening["text"], action="매매 가격 예측", decision_time="거래 전",
        comparison="중앙값 예측과 비교", grain_columns=[ref("Id", "t")],
        signal_columns=[ref(column, "t") for column in _HOUSE_PRICE_INPUTS[:-2]],
        outcome_columns=[ref("log_sale_price", "t")], rejected_external_tables=["vendor_estimates"],
    )
    revised = deepcopy(first)
    revised["payload"].update(
        source_turn_ids=["u1", "u2"], questions=["거래 연월을 포함한 범위로 진행할까요?"],
        proposed_direction="거래 연월도 확인할 수 있으므로 Id를 제외한 사전 속성 79개를 모두 사용합니다.",
        adjustment_reason="customer_revision", excluded_inputs=["t.log_sale_price", "t.Id"],
    )
    revised["payload"]["decision_terms"]["signal_columns"] = [ref(column, "t") for column in _HOUSE_PRICE_INPUTS]
    return opening, first, revised, sources


@pytest.mark.parametrize("text", [
    "학교 방학에는 매출 예측을 어떤 결정에 활용하시나요?",
    "날씨를 반영한 매출 예상치를 며칠 전에 알면 좋을까요?",
])
def test_interactive_consultation_guides_questions_without_blocking_business_vocabulary(text):
    scope, state, transcript = consultation_inputs()
    state.update(awaiting_offer=True, public_research=True)
    broker = broker_for(question(questions=[text]))
    request = broker.prepare(scope, state, (transcript,))
    instruction = request.context.messages[0][1]
    assert all(key in instruction for key in ("목적", "시점", "활용", "우선순위", "온톨로지", "허용"))
    assert "감당할 수 있는 비용 차이를 확인한다" not in instruction
    assert "시점 또는 의미가 맞지 않아 뺀 입력" not in instruction
    fields = json.loads(request.context.schema_json)["$defs"]
    assert "온톨로지" in fields["ConsultationPayload"]["properties"]["excluded_inputs"]["description"]
    assert "고객 지정" in fields["DecisionTerms"]["properties"]["signal_columns"]["description"]
    receipt = broker.accept(request, broker.send(request), current_state=state)
    assert receipt.envelope["payload"]["questions"] == [text]


def test_studio_normalizes_empty_question_fields_and_only_identical_references():
    scope, state, transcript = consultation_inputs()
    state.update(awaiting_offer=True, public_research=False)
    response = question(source_turn_ids=["u0", "u0"], excluded_inputs=[], infeasible_requests=[],
                        enrichment_suggestions=[], data_evidence_ids=[])
    receipt = broker_for(response).dispatch(scope, state, (transcript,))
    assert receipt.envelope["payload"] == {"source_turn_ids": ["u0"], "questions": ["어느 상품을 보시나요?"],
                                           "open_questions": []}
    for changes, reason in [({"source_turn_ids": ["unknown", "unknown"]}, "invalid_source_turn_ids"),
                            ({"excluded_inputs": ["Sales"]}, "question_contains_scope")]:
        with pytest.raises(BrokerError) as exc:
            broker_for(question(**changes)).dispatch(scope, state, (transcript,))
        assert exc.value.reason == reason


def _interactive_offer(proposal, opening, profile, *, public_research=False):
    state = dict(case_id=SCOPE.case_id, episode_id=SCOPE.episode_id, workflow_state=SCOPE.stage,
                 awaiting_offer=True, public_research=public_research)
    inputs = tuple(RoleArtifact.freeze(name, kind, SCOPE.case_id, SCOPE.episode_id,
                                       frozenset({"consultation"}), data) for name, kind, data in (
        ("dialogue", "transcript", {"turns": [opening]}), ("meta", "data_profile", profile),
    ))
    return broker_for(proposal).dispatch(SCOPE, state, inputs).envelope["payload"]


@pytest.mark.parametrize("field", ["excluded_inputs", "open_hypotheses", "rejected_terms"])
def test_interactive_scope_keeps_unselected_columns_open(house_price_revision, field):
    opening, first, _, sources = house_price_revision
    first["payload"]["excluded_inputs"] = ["t.log_sale_price", "t.Id"]
    first["payload"].setdefault(field, []).append("t.MoSold")
    draft = _interactive_offer(first, opening, sources["meta"])
    assert "t.MoSold" not in (draft.get(field) or [])
    assert "임대 가격 예측" in draft["rejected_terms"]
    opening["text"] += " 거래 월은 제외해 주세요."
    assert "t.MoSold" in _interactive_offer(first, opening, sources["meta"])[field]


def test_punctuation_in_physical_columns_never_authorizes_a_blank_or_partial_name():
    from harness.broker.service import _input_labels, _input_mentions, _requests_named_input

    for qualified in ("ledger.Length avg.", "ledger.Depth avg.", "ledger.raw.depth"):
        labels = _input_labels(qualified.partition(".")[2], "ledger")
        assert "" not in labels and "depth" not in labels
        mention = _input_mentions(labels)
        assert not _requests_named_input(mention, "검토 순서를 정하는 용도로만 씁니다")
        assert not _requests_named_input(mention, "depth를 입력에 포함해 주세요")
        assert _requests_named_input(mention, qualified.partition(".")[2].lower() + "를 입력에 포함해 주세요")


@pytest.mark.parametrize("public_research", [True, False])
def test_sales_offer_defers_unrequested_inputs_and_respects_customer_vetoes(public_research):
    goal = "내일 매장별 매출을 예측해 주세요."
    turn = {"turn_id": "u1", "role": "customer", "text": goal + " Promo는 제외해 주세요."}
    profile = {"tables": [{"table_id": "ledger", "status": "profiled", "columns": [
        "Store", {"name": "Date", "data_type": "date"}, "Sales", "Customers", "SchoolHoliday", "Promo",
    ]}]}
    proposal = offer()
    proposal["payload"].update(
        recommended_track="predictive_modeling", proposed_direction="매장별 매출을 예상해 과잉 준비를 줄입니다.",
        questions=["이대로 진행할까요?"], excluded_inputs=["Customers", "ledger.Promo"],
        rejected_external_tables=["weather_forecast"], open_hypotheses=["휴일에 매출 변화가 있는지 확인"],
    )
    proposal["payload"]["decision_terms"].update(
        original_option=goal, action="매장별 준비량 결정", decision_time="전날", comparison="지난주 같은 요일",
        grain_columns=[ref("Store"), ref("Date")], outcome_columns=[ref("Sales")],
        signal_columns=[ref("SchoolHoliday")], approved_public_sources=["https://example.org/raw.csv"],
    )
    draft = _interactive_offer(proposal, turn, profile, public_research=public_research)
    terms = draft["decision_terms"]
    assert terms["signal_columns"] == []
    assert terms["grain_columns"] == [ref("Store"), ref("Date")]
    assert terms["outcome_columns"] == [ref("Sales")]
    assert draft["excluded_inputs"] == ["ledger.Promo"]
    assert draft["open_hypotheses"] == ["휴일에 매출 변화가 있는지 확인"]
    assert draft["rejected_external_tables"] == ["weather_forecast"]
    allowed = set(terms.get("approved_public_sources") or [])
    assert allowed == ({"public_holidays", "macro_indicator", "crossref"} if public_research else set())
    turn["text"] += " SchoolHoliday를 입력에 포함해 주세요."
    requested = _interactive_offer(proposal, turn, profile, public_research=public_research)
    assert requested["decision_terms"]["signal_columns"] == [ref("SchoolHoliday")]
    assert requested["excluded_inputs"] == ["ledger.Promo"]


@pytest.mark.parametrize("reply, allowed", [
    ("사전 속성 79개를 모두 사용해 주세요.", True),
    ("사전 속성 78개만 사용해 주세요.", False),
    ("이 작업은 중단하겠습니다.", False),
])
def test_revision_survives_a_clarifying_question_but_still_needs_acceptance(house_price_revision, reply, allowed):
    opening, first, revised, sources = house_price_revision
    ask = question(source_turn_ids=["u2"], questions=["빠진 속성도 포함해 모두 몇 개를 쓸까요?"])
    edit = {"action": "propose_scope_adjustment", "payload": {
        "proposed_direction": revised["payload"]["proposed_direction"],
        "questions": revised["payload"]["questions"],
        "changes": [
            {"field": "excluded_inputs", "value": revised["payload"]["excluded_inputs"]},
            {"field": "decision_terms.signal_columns", "value": revised["payload"]["decision_terms"]["signal_columns"]},
        ],
    }}
    final = handoff(revised, "u4")
    final["payload"]["ready_for_ontology"] = True
    broker = broker_for(first, ask, edit, final)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", _HOUSE_PRICE_REQUEST)]
    followup = dispatch(broker, turns, sources=sources)
    turns.extend([{"turn_id": "q2", "role": "consultation", "text": ask["payload"]["questions"][0]},
                  {"turn_id": "u3", "role": "customer", "text": reply}])
    state = dict(case_id=SCOPE.case_id, episode_id=SCOPE.episode_id, workflow_state=SCOPE.stage, awaiting_offer=True)
    artifacts = tuple(
        RoleArtifact.freeze(name, kind, SCOPE.case_id, SCOPE.episode_id, frozenset({SCOPE.actor}), content)
        for name, kind, content in (
            ("dialogue", "transcript", {"turns": turns}), ("meta", "data_profile", sources["meta"]),
        )
    )
    request = broker.prepare(SCOPE, state, artifacts)
    if not allowed:
        with pytest.raises(BrokerError):
            broker.accept(request, broker.send(request), current_state=state)
        return
    assert "previous_selection" in json.loads(request.context.messages[1][1])
    counteroffer = broker.accept(request, broker.send(request), current_state=state).envelope
    assert counteroffer["action"] == "propose_scope_adjustment"
    assert counteroffer["payload"]["rejected_terms"] == first["payload"]["rejected_terms"]
    turns.extend(exchange(counteroffer, index=3, text="네, 그대로 진행해 주세요."))
    accepted = dispatch(broker, turns, sources=sources)
    decision = _bind_house_price_decision(
        turns, (draft, "q1"), (followup, "q2"), (counteroffer, "q3"), (accepted, "c4"),
    )
    assert decision.evidence["acceptance"]["customer_turn_id"] == "u4"
    assert decision.handoff["excluded_inputs"] == revised["payload"]["excluded_inputs"]


@pytest.mark.parametrize(("customer", "allowed"), [
    ("SaleType은 어떤 모델에도 입력으로 쓰지 마세요. 기존 비교 기준은 유지합니다. 바뀐 제안을 보여 주세요.", True),
    ("SaleType을 넣지 마세요. 나머지 속성으로 바뀐 제안을 보여 주세요.", True),
    ("SaleType은 그대로 두고 다른 입력을 쓰지 마세요. 바뀐 제안을 보여 주세요.", False),
    ("SaleType은 입력으로 쓰지 마세요. 전체 작업은 중단해 주세요.", False),
])
def test_named_veto_before_a_display_request_must_match_the_actual_exclusion(house_price_revision, customer, allowed):
    opening, first, _, sources = house_price_revision
    first["payload"]["decision_terms"]["signal_columns"] = []
    counter = deepcopy(first)
    counter["payload"].update(source_turn_ids=["u1", "u2"], questions=["제외한 조건으로 진행할까요?"],
                              proposed_direction="SaleType은 입력에서 제외하고 나머지 속성으로 비교합니다.",
                              adjustment_reason="customer_revision")
    counter["payload"]["excluded_inputs"].append("t.SaleType")
    broker = broker_for(first, counter)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", customer)]
    if not allowed:
        with pytest.raises(BrokerError):
            dispatch(broker, turns, sources=sources)
        return
    proposal = dispatch(broker, turns, sources=sources)
    assert proposal["action"] == "propose_scope_adjustment"
    assert "t.SaleType" in proposal["payload"]["excluded_inputs"]


def test_expand_two_inputs_to_four_preserves_unmodified_terms(house_price_revision):
    opening, first, _, sources = house_price_revision
    columns = ["area", "age", "distance", "height"]
    sources["meta"]["tables"][0]["columns"].extend(columns)
    previous = first["payload"]["decision_terms"]
    previous["signal_columns"] = [ref(c, "t") for c in columns[:2]]
    counter = deepcopy(first)
    counter["payload"]["decision_terms"]["signal_columns"] = [ref(c, "t") for c in columns]
    counter["payload"].update(source_turn_ids=["u1", "u2"], questions=["이대로 진행할까요?"],
                              proposed_direction="area, age를 유지하고 distance, height를 추가합니다.",
                              adjustment_reason="customer_revision")
    broker = broker_for(first, counter)
    draft = dispatch(broker, [opening], sources=sources)
    text = "area, age 외에 distance, height를 추가해서 총 4개 입력으로 바꿔 주세요. 다른 조건은 그대로입니다."
    result = dispatch(broker, [opening, *exchange(draft, "revise", text)], sources=sources)
    terms = result["payload"]["decision_terms"]
    assert terms["signal_columns"] == [ref(c, "t") for c in columns]
    for field in ("grain_columns", "outcome_columns", "decision_time", "prediction_target", "prediction_horizon"):
        assert terms.get(field) == previous.get(field)


@pytest.mark.parametrize(("total", "valid"), [(3, True), (4, False)])
def test_newly_named_inputs_count_towards_total_even_when_not_previously_excluded(house_price_revision, total, valid):
    opening, first, _, sources = house_price_revision
    cols = ["Feature avg.", "Value", "Raw amount"]
    sources["meta"]["tables"][0]["columns"].extend(cols)
    first["payload"]["decision_terms"]["signal_columns"] = [ref(cols[0], "t")]
    counter = deepcopy(first)
    counter["payload"]["decision_terms"]["signal_columns"] = [ref(c, "t") for c in cols]
    counter["payload"].update(
        source_turn_ids=["u1", "u2"], questions=["추가한 조건으로 진행할까요?"],
        proposed_direction="Value, Raw amount를 입력에 추가하고 Feature avg.도 그대로 포함합니다.",
        adjustment_reason="customer_revision")
    broker = broker_for(first, counter)
    draft = dispatch(broker, [opening], sources=sources)
    text = f"Value, Raw amount를 입력에 추가하고 Feature avg.도 그대로 포함해서 총 {total}개 입력으로 수정해 주세요. 나머지 조건은 그대로입니다."
    turns = [opening, *exchange(draft, "revise", text)]
    if not valid:
        with pytest.raises(BrokerError):
            dispatch(broker, turns, sources=sources)
        return
    result = dispatch(broker, turns, sources=sources)
    assert result["payload"]["decision_terms"]["signal_columns"] == [ref(c, "t") for c in cols]


def test_customer_revision_restores_adviser_excluded_inputs_to_an_accepted_handoff(house_price_revision):
    opening, first, revised, sources = house_price_revision
    final = handoff(revised, "u3")
    final["payload"]["ready_for_ontology"] = True
    broker = broker_for(first, revised, final)
    draft = dispatch(broker, [opening], sources=sources)
    assert draft["payload"]["excluded_inputs"] == ["t.log_sale_price", "t.MoSold", "t.YrSold"]
    turns = [opening, *exchange(draft, "revise", _HOUSE_PRICE_REQUEST)]
    counteroffer = dispatch(broker, turns, sources=sources)
    assert counteroffer["action"] == "propose_scope_adjustment"
    turns.extend(exchange(counteroffer, index=2, text="네, 그대로 진행해 주세요."))
    accepted = dispatch(broker, turns, sources=sources)
    assert accepted["action"] == "submit_consultation_handoff"
    decision = _bind_house_price_decision(turns, (draft, "q1"), (counteroffer, "q2"), (accepted, "c3"))
    assert decision.evidence["acceptance"]["customer_turn_id"] == "u3"
    assert decision.handoff["excluded_inputs"] == ["t.log_sale_price", "t.Id"]
    assert decision.handoff["decision_terms"]["outcome_columns"] == [ref("log_sale_price", "t")]
    signals = decision.handoff["decision_terms"]["signal_columns"]
    assert len(signals) == 79
    assert {(signal["table_id"], signal["column"]) for signal in signals} == {
        ("t", name) for name in _HOUSE_PRICE_INPUTS
    }


@pytest.mark.parametrize("change", ["valid", "count", "vague", "partial", "duplicate", "excluded", "negative"])
def test_customer_can_name_excluded_signals_in_korean_without_column_ids(change):
    opening = {"turn_id": "u1", "role": "customer", "text": "소요 시간을 예측해 주세요."}
    columns = [f"attr_{i}" for i in range(7)]
    added = ["scheduled_departure_local_min", "scheduled_arrival_local_min"]
    sources = {"meta": {"tables": [{"table_id": "t", "columns": ["Id", *columns, *added, "target"]}]}}
    first = offer()
    first["payload"].update(
        recommended_track="predictive_modeling", proposed_direction="현재 입력으로 소요 시간을 예측합니다.",
        excluded_inputs=[f"t.{name}" for name in ["Id", "target", *added]], adjustment_reason=None,
    )
    first["payload"]["decision_terms"].update(
        original_option=opening["text"], grain_columns=[ref("Id", "t")], outcome_columns=[ref("target", "t")],
        signal_columns=[ref(name, "t") for name in columns],
    )
    if change == "excluded":
        opening["text"] += " 예정 출발 시각은 제외해 주세요."
    revision = ("입력에서 빠진 예정 출발 시각과 예정 도착 시각도 각 공항 현지 자정부터 센 분 단위로 "
                "포함해서 총 9개 항목을 써 주세요.")
    revision = {"count": revision.replace("9개", "8개"), "vague": "빠진 항목도 포함해 총 9개 항목을 써 주세요.",
                "partial": "예정 출발 시각을 써 주세요.", "negative": "예정 출발 시각과 예정 도착 시각을 쓰지 마세요."
                }.get(change, revision)
    revised = deepcopy(first)
    direction = ("“예정 출발 시각”(t.scheduled_departure_local_min)과 “예정 도착 시각”(t.scheduled_arrival_local_min)을 "
                 "추가해 총 9개 항목으로 소요 시간을 예측합니다.")
    if change == "duplicate":
        direction = direction.replace("예정 도착 시각", "예정 출발 시각")
    revised["payload"].update(questions=["두 시각을 추가한 안으로 진행할까요?"], source_turn_ids=["u1", "u2"],
                              proposed_direction=direction, adjustment_reason="customer_revision",
                              excluded_inputs=["t.Id", "t.target"])
    revised["payload"]["decision_terms"]["signal_columns"].extend(ref(name, "t") for name in added)
    final = handoff(revised, "u3")
    final["payload"]["ready_for_ontology"] = True
    broker = broker_for(first, revised, final)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", revision)]
    if change != "valid":
        with pytest.raises(BrokerError) as failure:
            dispatch(broker, turns, sources=sources)
        assert failure.value.detail_code == "invalid_scope_revision_excluded_restore"
        return
    updated = dispatch(broker, turns, sources=sources)
    turns.extend(exchange(updated, index=2, text="수락합니다."))
    accepted = dispatch(broker, turns, sources=sources)
    decision = _bind_house_price_decision(turns, (draft, "q1"), (updated, "q2"), (accepted, "c3"))
    assert decision.handoff["decision_terms"]["signal_columns"] == [ref(name, "t") for name in [*columns, *added]]


@pytest.mark.parametrize(("detail", "hint_field"), [
    ("displayed_reply", "keep_original"),
    ("original_option", "original_option"),
    ("rejected_drop", "rejected_terms"),
    ("rejected_drop", "changes에서"),
    ("excluded_restore", "excluded_inputs"),
    ("unmatched", "ask_questions"),
])
def test_intake_retry_gives_specific_scope_revision_guidance(
    house_price_revision, detail, hint_field, tmp_path, monkeypatch,
):
    opening, first, revised, sources = house_price_revision
    invalid = deepcopy(revised)
    payload = invalid["payload"]
    provider_only_text = "provider-only-sentinel"
    payload["questions"] = [provider_only_text]
    if detail == "displayed_reply":
        payload["proposed_direction"] = first["payload"]["proposed_direction"]
    elif detail == "original_option":
        payload["decision_terms"]["original_option"] = "매매 가격"
    elif detail == "rejected_drop":
        payload["rejected_terms"] = []
    elif detail == "excluded_restore":
        payload["excluded_inputs"].remove("t.log_sale_price")
    else:
        payload["proposed_direction"] = "Add a rental management view."
    contexts = []
    transport = ScriptedTransport([first, invalid, revised])
    send_response = transport.send

    def record_context(context):
        contexts.append(context)
        return send_response(context)

    monkeypatch.setattr(transport, "send", record_context)
    audit_dir = tmp_path / "attempts"
    broker = intake_broker(ROOT, transport, audit_dir, 3)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", _HOUSE_PRICE_REQUEST)]
    artifacts = tuple(
        RoleArtifact.freeze(name, kind, SCOPE.case_id, SCOPE.episode_id, frozenset({SCOPE.actor}), content)
        for name, kind, content in (
            ("dialogue", "transcript", {"turns": turns}), ("meta", "data_profile", sources["meta"]),
        )
    )
    receipt, _ = dispatch_intake(broker, SCOPE, artifacts, audit_dir=audit_dir, max_attempts=2)
    assert receipt["payload"]["proposed_direction"] == revised["payload"]["proposed_direction"]
    records = [json.loads(path.read_text(encoding="utf-8")) for path in audit_dir.glob("*.json")]
    requests = [r for r in records if "prompt_release_id" in r]
    assert len(requests) == len(contexts)
    assert len({r["intake_rules_sha256"] for r in requests}) == 1
    assert all(len(r["response_schema_sha256"]) == len(r["intake_rules_sha256"]) == 64 for r in requests)
    before, retry = (json.loads(context.messages[1][1]) for context in contexts[1:])
    feedback = retry.pop("previous_validation_error")
    assert retry == before
    assert feedback["code"] == "LLM_SEMANTIC_INVALID"
    assert feedback["reason"] == "invalid_scope_revision"
    assert feedback["detail_code"] == f"invalid_scope_revision_{detail}"
    assert hint_field in feedback["hint"]
    [failed] = [result["validation_error"] for path in audit_dir.glob("*.result.json")
                if "validation_error" in (result := json.loads(path.read_text(encoding="utf-8")))]
    assert failed == feedback
    assert provider_only_text not in contexts[-1].messages[1][1]
    assert _HOUSE_PRICE_REQUEST not in json.dumps(feedback, ensure_ascii=False)


def _bind_house_price_decision(turns, *consultation_calls, scope=SCOPE):
    customer_broker = broker_for(*({"action": "customer_turn", "payload": {
        "utterance": turn["text"], "scope_response": turn.get("scope_response"),
        "can_answer": True, "unknown_items": [],
    }} for turn in turns[::2]))
    customer_scope = replace(scope, actor="customer_simulator")
    customer_envelopes = [dispatch(customer_broker, turns[:index], scope=customer_scope)
                          for index in range(0, len(turns), 2)]
    receipt = {
        "handoff_accepted": True, "transcript_prefix_sha256": canonical_sha256(turns),
        "calls": [
            {"envelope": envelope, "envelope_sha256": canonical_sha256(envelope), "consultation_turn_id": turn_id}
            for envelope, turn_id in consultation_calls
        ],
        "customer_calls": [
            {"envelope": envelope, "envelope_sha256": canonical_sha256(envelope)} for envelope in customer_envelopes
        ],
    }
    return bind_customer_decision(None, consultation_receipt=receipt, transcript=turns)


@pytest.mark.parametrize("episode_id,revision,direction,data_limitation,revision_terms", [
    pytest.param(
        "rmsle_run4",
        "원안을 수정해 주세요. 계약 직전에는 말씀하신 주택 정보와 거래 연월·유형·조건을 포함해 "
        "표의 모든 사전 속성을 볼 수 있어요. "
        "Id는 빼고 활용해 주세요. 과거 주택 정보와 비교 거래 매매가의 최초 조회 시각은 정적 표본에 없어 모릅니다. "
        "그 한계를 남기고 검증해 주세요. 고가와 일반 주택의 비율 오차를 똑같이 중요하게 보고, "
        "동네와 품질별 차이도 확인하고 싶습니다.",
        "매매 연월과 매매 유형과 매매 조건이 반영된 자료로 예상 가격을 산출합니다.",
        "과거 주택 정보와 비교 거래 매매가를 처음 볼 수 있었던 시각은 정적 표본에서 확인할 수 없습니다.",
        {"error_importance": "고가 주택과 일반 주택의 비율 오차를 같은 비중으로 봅니다.",
         "critical_slices": ["동네", "주택 품질"]},
        id="rmsle_run4",
    ),
    pytest.param(
        "rmsle_run6",
        "제안에서 거래 연월·유형·조건을 빼는 조건은 바꿔 주세요. 이 항목들도 계약 직전에 이미 확정된 값이라, "
        "Id를 제외한 모든 사전 주택·거래 정보와 함께 써 주셨으면 해요. CSV는 행별 최초 조회 시각이 없는 정적 표본이고, "
        "당시 조회 기록이 별도로 있는지는 모르겠어요. 그 한계를 남기고 바로 검증해 주세요.",
        "거래 연월·유형·조건을 포함한 사전 주택·거래 정보로 계약 직전 매매가를 예측합니다.",
        "CSV에는 행별 최초 조회 시각이 없고 별도의 당시 조회 기록이 있는지 확인되지 않았습니다.",
        {},
        id="rmsle_run6",
    ),
])
def test_ames_rmsle_revision_restores_sale_attributes_but_not_id(
    episode_id, revision, direction, data_limitation, revision_terms,
):
    table = "ames_housing_rmsle"
    scope = replace(SCOPE, case_id=table, episode_id=episode_id)
    sale_columns = ["MoSold", "YrSold", "SaleType", "SaleCondition"]
    permanent_exclusions = [f"{table}.Id", f"{table}.log_sale_price"]
    original_option = "계약 직전에 집마다 다른 조건을 반영해 적정가를 더 정확히 검토하고 싶습니다."
    opening = {"turn_id": "u1", "role": "customer", "text": (
        "지금은 같은 동네나 비슷한 품질의 과거 평균 로그 매매가를 참고하고 있어요. " + original_option
    )}
    sources = {"data-profile": {"tables": [{"table_id": table, "status": "profiled", "columns": [
        "Id", *_HOUSE_PRICE_INPUTS, {"name": "log_sale_price", "availability": "after_outcome"},
    ]}]}}
    first = offer()
    first["payload"].update(
        questions=["계약 전에 조회할 수 있는 속성과 과거 매매가의 최초 조회 시각을 확인할 수 있나요?"],
        recommended_track="predictive_modeling", adjustment_reason=None, data_evidence_ids=["data-profile"],
        proposed_grain="검토할 주택 거래 한 건",
        proposed_direction="계약 전에 조회할 수 있는 주택 특성으로 적정가를 예측하고 거래 월·연도·유형·조건은 뺍니다.",
        excluded_inputs=[f"{table}.{column}" for column in ["Id", *sale_columns, "log_sale_price"]],
        data_limitations=[data_limitation],
    )
    first["payload"]["decision_terms"].update(
        original_option=original_option, action="예상 매매가로 계약 예정 가격 검토", decision_time="매매계약 직전",
        comparison="같은 동네나 비슷한 품질의 과거 평균 로그 매매가와 비교", grain_columns=[ref("Id", table)],
        signal_columns=[ref(column, table) for column in (
            "Neighborhood", "OverallQual", "OverallCond", "GrLivArea", "LotArea", "YearBuilt",
        )],
        outcome_columns=[ref("log_sale_price", table)], rejected_external_tables=[], miss_cost=None, false_alarm_cost=None,
    )
    revised = deepcopy(first)
    revised["payload"].update(
        source_turn_ids=["u1", "u2"], questions=["이 수정안으로 진행할까요?"], adjustment_reason="customer_revision",
        proposed_direction=direction,
        excluded_inputs=permanent_exclusions,
    )
    revised["payload"]["decision_terms"].update(
        signal_columns=[ref(column, table) for column in _HOUSE_PRICE_INPUTS],
        **revision_terms,
    )
    invalid = deepcopy(revised)
    invalid["payload"]["excluded_inputs"].remove(f"{table}.Id")
    invalid["payload"]["decision_terms"]["signal_columns"].append(ref("Id", table))
    final = handoff(revised, "u3")
    final["payload"]["ready_for_ontology"] = True

    broker = broker_for(first, invalid, revised, final)
    draft = dispatch(broker, [opening], scope=scope, sources=sources)
    assert draft["payload"]["excluded_inputs"] == first["payload"]["excluded_inputs"]
    turns = [opening, *exchange(draft, "revise", revision)]
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        dispatch(broker, turns, scope=scope, sources=sources)
    assert error.value.reason == "invalid_scope_revision"

    counteroffer = dispatch(broker, turns, scope=scope, sources=sources)
    assert counteroffer["action"] == "propose_scope_adjustment"
    turns.extend(exchange(counteroffer, index=2, text="네, 그대로 진행해 주세요."))
    accepted = dispatch(broker, turns, scope=scope, sources=sources)
    assert accepted["action"] == "submit_consultation_handoff"
    decision = _bind_house_price_decision(turns, (draft, "q1"), (counteroffer, "q2"), (accepted, "c3"), scope=scope)
    assert decision.evidence["acceptance"]["customer_turn_id"] == "u3"
    assert decision.handoff["excluded_inputs"] == permanent_exclusions
    assert decision.handoff["data_limitations"] == first["payload"]["data_limitations"]
    terms = decision.handoff["decision_terms"]
    assert terms["grain_columns"] == [ref("Id", table)]
    assert terms["outcome_columns"] == [ref("log_sale_price", table)]
    assert terms["signal_columns"] == [ref(column, table) for column in _HOUSE_PRICE_INPUTS]
    assert {name: terms[name] for name in revision_terms} == revision_terms

    # Exercise receipt binding independently of the failed broker dispatch.
    invalid_scope = {name: invalid["payload"][name] for name in ("excluded_inputs", "decision_terms")}
    invalid_offer = {**counteroffer, "payload": {**counteroffer["payload"], **invalid_scope}}
    invalid_handoff = {**accepted, "payload": {**accepted["payload"], **invalid_scope}}
    with pytest.raises(ValueError, match=r"^An offer cannot restore a previously rejected source, term or input\.$"):
        _bind_house_price_decision(turns, (draft, "q1"), (invalid_offer, "q2"), (invalid_handoff, "c3"), scope=scope)


@pytest.mark.parametrize("customer,direction,columns", [
    pytest.param("Include MoSold.", "Include MoSold as an input.", ["MoSold"], id="column-name"),
    pytest.param("Include `t.BsmtFinSF1`.", "Include BsmtFinSF1 as an input.", ["BsmtFinSF1"], id="quoted-digit-in-name"),
    pytest.param("거래 연월을 포함해 주세요.", "거래 연월(MoSold, YrSold)을 입력에 포함합니다.", ["MoSold", "YrSold"],
                 id="column-meaning"),
    pytest.param("거래 연월을 제외하는 조건은 바꿔 주세요.", "거래 연월을 입력에 포함합니다.", ["MoSold", "YrSold"],
                 id="revoke-named-exclusion"),
    pytest.param("MoSold는 제외하지 마세요.", "거래 월을 입력에 포함합니다.", ["MoSold"],
                 id="do-not-exclude-column"),
    pytest.param("Remove the exclusion of MoSold.", "Use MoSold as an input.", ["MoSold"],
                 id="english-revocation"),
    pytest.param("모든 사전 정보로 바꿔 주세요.", "거래 연월을 입력에 포함합니다.", ["MoSold", "YrSold"],
                 id="change-to-all-inputs"),
    pytest.param("거래 연월·유형·조건을 포함해 주세요.", "매매 연월과 매매 유형과 매매 조건을 입력에 포함합니다.",
                 ["MoSold", "YrSold", "SaleType", "SaleCondition"], id="korean-middle-dot-list"),
    # The request and offer share no keywords, and the offer names no restored column.
    pytest.param("거래 전에 확인한 모든 변수를 활용해 주세요.", "사전 특성 전체를 사용합니다.",
                 ["MoSold", "YrSold", "SaleType", "SaleCondition"], id="korean-all-input-offer"),
    pytest.param("아직도 75개만 쓰겠다는 건 제 요청과 달라요. 나머지 사전 정보는 전부 활용해 주세요.",
                 "사전 특성 전체를 사용합니다.", ["MoSold", "YrSold", "SaleType", "SaleCondition"],
                 id="old-count-rejected"),
    pytest.param("나머지 사전 정보는 다 활용해 주세요. 손실이 줄어드는 게 숫자로 보이면 바로 운영에 참고하겠습니다.",
                 "사전 특성 전체를 사용합니다.", ["MoSold", "YrSold"], id="separate-deployment-decision"),
    pytest.param("나머지 사전 정보는 전부 폭넓게 써 주세요. 지금 가진 3년치 약 12만 건을 공정하게 나눠 시험해 봅시다.",
                 "사전 특성 전체를 사용합니다.", ["MoSold", "YrSold"], id="existing-collection-description"),
    pytest.param("총 79개로 해 주세요. 사전에 알 수 있는 정보는 최대한 다 활용합시다.",
                 "사전 특성 전체를 사용합니다.", ["MoSold", "YrSold"], id="all-available-with-count"),
    pytest.param("나머지 사전 정보는 다 활용해 주세요. 지금 가진 3년치 약 12만 건 안에서 공정하게 나눠 시험해 봅시다.",
                 "사전 특성 전체를 사용합니다.", ["MoSold", "YrSold"], id="existing-collection-split"),
    pytest.param("Include every available attribute.", "Use all pre-decision features.",
                 ["MoSold", "YrSold", "SaleType", "SaleCondition"], id="english-all-input-offer"),
])
def test_customer_revision_can_restore_an_adviser_excluded_input(house_price_revision, customer, direction, columns):
    opening, first, _, sources = house_price_revision
    for column in columns:
        signals = first["payload"]["decision_terms"]["signal_columns"]
        if ref(column, "t") in signals:
            signals.remove(ref(column, "t"))
            first["payload"]["excluded_inputs"].append(f"t.{column}")
    revised = deepcopy(first)
    payload = revised["payload"]
    payload.update(source_turn_ids=["u2"], questions=["확인한 거래 시점을 포함할까요?"],
                   proposed_direction=direction, adjustment_reason="customer_revision")
    for column in columns:
        payload["excluded_inputs"].remove(f"t.{column}")
        payload["decision_terms"]["signal_columns"].append(ref(column, "t"))
    broker = broker_for(first, revised)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", customer)]
    result = dispatch(broker, turns, sources=sources)["payload"]
    assert set(result["excluded_inputs"]) == set(first["payload"]["excluded_inputs"]) - {f"t.{column}" for column in columns}
    assert all(ref(column, "t") in result["decision_terms"]["signal_columns"] for column in columns)


@pytest.mark.parametrize("condition", [
    "손실이 줄면 운영에 참고할 입력을 추가해 주세요.",
    "지금 가진 3년치 중에서 2만 건만 시험해 주세요.",
    "지금 가진 3년치 약 12만 건 중 최근 2년만 시험해 주세요.",
    "지금 가진 3년치 약 12만 건을 공정하게 나누고 매일 18건까지만 확인해 주세요.",
])
def test_customer_revision_keeps_conditions_on_inputs_and_limits(house_price_revision, condition):
    opening, first, revised, sources = house_price_revision
    broker = broker_for(first, revised)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", "나머지 사전 정보는 다 활용해 주세요. " + condition)]
    with pytest.raises(BrokerError) as error:
        dispatch(broker, turns, sources=sources)
    assert error.value.reason == "invalid_scope_revision"


@pytest.mark.parametrize("field, replacement", [
    pytest.param("excluded_inputs", ["t.Id"], id="outcome-exclusion"),
    pytest.param("rejected_terms", [], id="rejected-term"),
    pytest.param("rejected_external_tables", [], id="rejected-source"),
    pytest.param("decision_terms.rejected_external_tables", [], id="nested-rejected-source"),
    pytest.param("decision_terms.signal_columns", [ref(name, "t") for name in _HOUSE_PRICE_INPUTS[1:]],
                 id="only-78-inputs"),
])
@pytest.mark.parametrize("customer", [
    pytest.param(_HOUSE_PRICE_REQUEST, id="counted-attributes"),
    pytest.param("거래 연월도 확인할 수 있으니 Id를 제외한 모든 사전 주택·거래 정보 79개를 써 주세요.",
                 id="counted-housing-and-transaction-information"),
])
def test_customer_revision_cannot_discard_protected_scope_or_misstate_input_count(
    house_price_revision, field, replacement, customer,
):
    opening, first, revised, sources = house_price_revision
    invalid = deepcopy(revised)
    group, separator, key = field.partition(".")
    target = invalid["payload"][group] if separator else invalid["payload"]
    target[key if separator else group] = replacement
    broker = broker_for(first, invalid, revised)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", customer)]
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        dispatch(broker, turns, sources=sources)
    assert error.value.reason == "invalid_scope_revision"
    assert dispatch(broker, turns, sources=sources)["action"] == "propose_scope_adjustment"


@pytest.mark.parametrize("customer,changed_term,restore_signal", [
    pytest.param("절대 오차도 비교해 주세요.", "절대 오차도 비교합니다.", False, id="silent-drop"),
    pytest.param("Please use all rows.", "Use all rows.", True, id="rows-are-not-inputs"),
    pytest.param("Please do not include MoSold.", "Do not include MoSold.", True, id="negated-inclusion"),
    pytest.param("Use all columns except MoSold.", "Use all columns except MoSold.", True, id="explicit-exception"),
    pytest.param("MoSold를 제외하고 검토 용량을 바꿔 주세요.", "검토 용량을 바꿉니다.", True,
                 id="keep-exclusion-and-change-capacity"),
    pytest.param("Please include other.MoSold.", "Include other.MoSold.", True, id="another-table"),
    pytest.param("Explain how to use all columns.", "Explain how to use all columns.", True, id="explanation"),
    pytest.param("모든 사전 정보의 사용 방법을 설명해 주세요.", "모든 사전 정보의 사용 방법을 설명합니다.",
                 True, id="korean-explanation"),
    pytest.param("모든 사전 정보로 바꾸는 방법을 설명해 주세요.", "전체 범위를 바꾸는 방법을 설명합니다.",
                 True, id="explain-how-to-change-inputs"),
    pytest.param("거래 월을 제외하는 조건을 바꾸는 방법을 설명해 주세요.", "조건을 바꾸는 방법을 설명합니다.",
                 True, id="explain-how-to-revoke-exclusion"),
    pytest.param("Explain when we can revise and use all columns.", "Explain when we can revise and use all columns.",
                 True, id="indirect-explanation"),
    pytest.param("거래 연월·유형·조건을 포함해 표의 모든 사전 속성을 볼 수 있어요. 절대 오차도 비교해 주세요.",
                 "절대 오차도 비교합니다.", True, id="availability-with-unrelated-request"),
    pytest.param("거래 연월·유형·조건을 포함해 표의 모든 사전 속성은 볼 수 없어요. "
                 "Id는 빼고 활용해 주세요. 절대 오차도 비교해 주세요.",
                 "절대 오차도 비교합니다.", True, id="negated-availability-with-exclusion"),
    pytest.param("모든 사전 속성을 볼 수 있어요? Id는 빼고 활용해 주세요.",
                 "Id는 빼고 이전 입력 범위를 활용해 검증합니다.", True, id="availability-question-with-exclusion"),
    pytest.param("모든 사전 속성을 볼 수 있어요. 사전 속성 전체를 빼고 활용해 주세요.",
                 "사전 속성 전체를 제외합니다.", True, id="availability-with-exclusion-of-all-inputs"),
])
def test_customer_revision_requires_a_request_to_restore_the_excluded_input(
    house_price_revision, customer, changed_term, restore_signal,
):
    opening, first, _, sources = house_price_revision
    sources["meta"]["tables"].append({"table_id": "other", "status": "profiled", "columns": ["MoSold"]})
    revised = deepcopy(first)
    revised["payload"].update(
        source_turn_ids=["u2"], questions=["수정안으로 진행할까요?"], proposed_direction=changed_term,
        adjustment_reason="customer_revision", accepted_terms=[changed_term],
    )
    invalid = deepcopy(revised)
    invalid["payload"]["excluded_inputs"].remove("t.MoSold")
    if restore_signal:
        invalid["payload"]["decision_terms"]["signal_columns"].append(ref("MoSold", "t"))
    broker = broker_for(first, invalid, revised)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", customer)]
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        dispatch(broker, turns, sources=sources)
    assert error.value.reason == "invalid_scope_revision"
    assert dispatch(broker, turns, sources=sources)["action"] == "propose_scope_adjustment"


@pytest.mark.parametrize("customer,other_inputs", [
    pytest.param("거래 연월도 확인할 수 있으니 Id를 제외한 사전 속성을 모두 써 주세요.",
                 ["MoSold", "YrSold"], id="all-inputs"),
    pytest.param("Include duration.", [], id="named-input"),
])
def test_customer_revision_cannot_restore_an_input_the_customer_previously_excluded(
    house_price_revision, customer, other_inputs,
):
    opening, first, _, sources = house_price_revision
    opening["text"] += " duration은 제외해 주세요."
    first["payload"]["excluded_inputs"].append("t.duration")
    sources["meta"]["tables"][0]["columns"].append("duration")
    invalid = deepcopy(first)
    payload = invalid["payload"]
    payload.update(source_turn_ids=["u2"], questions=["수정한 입력 범위로 진행할까요?"],
                   proposed_direction=customer, adjustment_reason="customer_revision")
    for column in ["duration", *other_inputs]:
        payload["excluded_inputs"].remove(f"t.{column}")
        payload["decision_terms"]["signal_columns"].append(ref(column, "t"))
    if other_inputs:
        payload["excluded_inputs"].append("t.Id")
    broker = broker_for(first, invalid)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", customer)]
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        dispatch(broker, turns, sources=sources)
    assert error.value.reason == "invalid_scope_revision"


@pytest.mark.parametrize("mode", [
    "direct", "confirmed", "qualified", "ambiguous", "not-revoked", "conditional", "mismatched-count", "partial-list",
    "later-veto", "silent-drop", "different-target", "negated-revocation", "question-not-command",
])
def test_exact_input_permission_survives_clarification_without_reopening_other_terms(mode):
    text = "검사 전 확인한 값으로 품질을 구분해 주세요."
    opening = {"role": "customer", "turn_id": "u1",
               "text": text + " 처음에는 센서 두 개를 빼 주세요. offset은 빼 주세요."}
    names = ("current", "voltage", "sensor_a", "sensor_b")
    sources = {"meta": {"tables": [{"table_id": "t", "status": "profiled",
                                    "columns": ["id", *names, "offset", "quality"]}]}}
    if mode != "direct":
        opening["text"] += " sensor_a와 sensor_b는 빼 주세요."
    original = offer()
    original["payload"].update(
        recommended_track="predictive_modeling", proposed_direction="전류와 전압으로 품질을 구분합니다.",
        adjustment_reason=None, excluded_inputs=["sensor_a", "sensor_b", "t.offset", "t.quality", "t.id"],
        rejected_terms=["실제 업무 적용 금지"], rejected_external_tables=["site"],
    )
    original["payload"]["decision_terms"].update(
        original_option=text, action="검사 우선순위 정하기", decision_time="검사 직전", comparison="최빈값",
        prediction_target="품질", prediction_horizon="검사 직후",
        grain_columns=[ref("id", "t")], outcome_columns=[ref("quality", "t")],
        signal_columns=[ref(name, "t") for name in names[:2]],
    )
    revised = deepcopy(original)
    terms = revised["payload"]["decision_terms"]
    terms["signal_columns"] = [ref(name, "t") for name in names]
    excluded = ["t.offset", "t.quality", "t.id"]
    direction = ("기존 두 입력과 “첫 번째 센서”(t.sensor_a), “두 번째 센서”(t.sensor_b)를 써서 품질을 구분합니다."
                 if mode == "direct" else "전류, 전압, sensor_a, sensor_b로 같은 품질을 구분합니다.")
    answer = ("네 가지 모두 사용해 주세요. current, voltage, sensor_a, sensor_b 모두 검사 전 아는 값입니다. "
              "이전에 말씀드린 센서 제외 조건을 철회합니다.")
    edit_request = ("조건을 바꿀게요. 처음에 빼 달라고 했던 첫 번째 센서와 두 번째 센서도 둘 다 써 주세요. "
                    "나머지 조건은 그대로입니다.")
    if mode in {"ambiguous", "qualified"}:
        sources["meta"]["tables"].append({"table_id": "archive", "status": "profiled", "columns": ["sensor_b"]})
        original["payload"]["excluded_inputs"].append("archive.sensor_b")
        excluded.append("archive.sensor_b")
    if mode == "qualified":
        answer = answer.replace("sensor_b 모두", "t.sensor_b 모두")
    if mode == "not-revoked":
        answer = answer.split(" 이전에")[0]
    if mode == "conditional":
        answer = "가능하면 " + answer
    if mode == "mismatched-count":
        answer = answer.replace("네 가지", "세 가지")
    if mode == "partial-list":
        answer = answer.replace(", sensor_b", "")
    if mode == "later-veto":
        answer += " sensor_b는 계속 제외해 주세요."
    if mode == "silent-drop":
        excluded.remove("t.offset")
    if mode == "different-target":
        terms["prediction_target"] = "매출"
    if mode == "negated-revocation":
        answer = answer.replace("철회합니다", "철회하지 않습니다")
    if mode == "question-not-command":
        answer = answer.replace("사용해 주세요.", "사용해 주세요?")
    revised["payload"].update(
        questions=["새 범위로 진행할까요?"], source_turn_ids=["u1", "u2"] if mode == "direct" else ["u1", "u3"],
        adjustment_reason="customer_revision", proposed_direction=direction, excluded_inputs=excluded,
    )
    q = "네 가지를 모두 사용할까요?"
    ask = question(source_turn_ids=["u2"], questions=[q])
    last_user = "u3" if mode == "direct" else "u4"
    final = handoff(revised, last_user)
    final["payload"]["ready_for_ontology"] = True
    broker = broker_for(original, *([] if mode == "direct" else [ask]), revised, final)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", edit_request)]
    calls = [(draft, "q1")]
    if mode != "direct":
        followup = dispatch(broker, turns, sources=sources)
        turns.extend([{"turn_id": "q2", "role": "consultation", "text": q},
                      {"turn_id": "u3", "role": "customer", "text": answer}])
        calls.append((followup, "q2"))
    if mode not in {"direct", "confirmed", "qualified"}:
        with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$"):
            dispatch(broker, turns, sources=sources)
        return
    counteroffer = dispatch(broker, turns, sources=sources)
    assert counteroffer["action"] == "propose_scope_adjustment"
    turns.extend(exchange(counteroffer, index=2 if mode == "direct" else 3, text="수락합니다."))
    accepted = dispatch(broker, turns, sources=sources)
    calls.extend(((counteroffer, "q2" if mode == "direct" else "q3"), (accepted, "c3" if mode == "direct" else "c4")))
    decision = _bind_house_price_decision(turns, *calls)
    assert decision.evidence["acceptance"]["customer_turn_id"] == last_user
    assert decision.handoff["decision_terms"]["signal_columns"] == [ref(name, "t") for name in names]
    assert decision.handoff["decision_terms"]["outcome_columns"] == [ref("quality", "t")]
    assert decision.handoff["excluded_inputs"] == excluded
    assert decision.handoff["rejected_external_tables"] == ["site"]
    assert decision.handoff["rejected_terms"] == ["실제 업무 적용 금지"]


@pytest.mark.parametrize("case", [
    "restore", "unspecified-first-inputs", "unrelated-ban", "external-data", "stop", "conditional",
    "missing-name", "prior-veto", "extra-input", "wrong-total", "outcome", "negation",
])
def test_explicit_input_limit_change_requires_named_permission_and_preserves_other_bans(case):
    text = "측정값을 이용해 종류를 구분해 주세요."
    opening = dict(role="customer", turn_id="u1", text=text + " 길이와 폭만 쓰고 무게와 온도는 제외해 주세요.")
    sources = {"meta": {"tables": [{"table_id": "t", "status": "profiled",
                                    "columns": ["id", "a", "b", "c", "d", "other", "category"]}]}}
    first = offer()
    first["payload"].update(
        questions=["두 입력으로 진행할까요?"], recommended_track="predictive_modeling",
        proposed_direction="길이와 폭만으로 종류를 구분합니다.", adjustment_reason=None,
        excluded_inputs=["c", "d", "other", "category"], rejected_terms=["무게와 온도 사용", "운영 승인"],
        rejected_external_tables=["extra"], proposed_grain="측정 한 건")
    first["payload"]["decision_terms"].update(
        original_option=text, action="측정 기록 분류", decision_time="접수 직후", comparison="최빈값",
        grain_columns=[ref("id", "t")], outcome_columns=[ref("category", "t")],
        signal_columns=[] if case == "unspecified-first-inputs" else [ref(k, "t") for k in ("a", "b")])
    revised = deepcopy(first)
    updated = revised["payload"]
    updated.update(
        source_turn_ids=["u1", "u2"], questions=["수정한 범위로 진행할까요?"], adjustment_reason="customer_revision",
        proposed_direction="길이와 폭에 “무게”(t.c)와 “온도”(t.d)를 추가해 종류를 구분합니다.",
        excluded_inputs=["other", "category"], rejected_terms=["운영 승인"])
    updated["decision_terms"]["signal_columns"] = [ref(k, "t") for k in ("a", "b", "c", "d")]
    change = "두 항목 제한을 취소하고, 접수 때 아는 무게와 온도도 포함해 주세요."
    if case == "unrelated-ban":
        updated["rejected_terms"] = []
    if case == "external-data":
        updated["rejected_external_tables"] = []
    if case == "stop":
        change += " 연구는 취소해 주세요."
    if case == "conditional":
        change = "가능하면 " + change
    if case == "missing-name":
        change = change.replace("무게와 ", "")
    if case == "prior-veto":
        change = "무게와 온도도 포함해 주세요."
    if case == "negation":
        change = change.replace("포함해", "포함하지 말아")
    if case == "wrong-total":
        change += " 총 5개로 해 주세요."
    if case in {"extra-input", "outcome"}:
        extra = "category" if case == "outcome" else "other"
        updated["excluded_inputs"].remove(extra)
        updated["decision_terms"]["signal_columns"].append(ref(extra, "t"))
    broker = broker_for(first, revised)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", change)]
    if case in {"restore", "unspecified-first-inputs"}:
        result = dispatch(broker, turns, sources=sources)
        assert result["action"] == "propose_scope_adjustment"
        assert result["payload"]["rejected_terms"] == ["운영 승인"]
        assert result["payload"]["excluded_inputs"] == ["other", "category"]
    else:
        with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID"):
            dispatch(broker, turns, sources=sources)


_HOTEL_BOOKING_REVISION = (
    "전화 대상부터 시험해 보죠. 체크인 며칠 전에 목록을 뽑을지는 아직 모르겠어요. "
    "보증금과 리드타임만 쓰지 말고, 그때 프런트에서 볼 수 있었다고 확인되는 예약 정보는 다 써 주세요. "
    "취소 결과나 사후 기록은 빼고요. 지금 있는 CSV를 공정하게 나눠서 팀장들 방식과 과거 평균 취소율보다 "
    "손해가 확실히 줄어드는지 도심이랑 리조트 따로 봅시다. "
    "예약 취소를 맞히는 시험에서는 헛경보를 놓친 취소의 두 배로 쳐 주세요. "
    "전화 한 통의 손해가 두 배라는 뜻은 아니에요. "
    "대기 손님 방 확정은 보류하고, 확정 직전에 남은 방을 호텔·숙박일·객실 유형별로 "
    "몇 시에 조회했는지 기록이 남는지 객실 담당자에게 물어볼게요."
)


@pytest.mark.parametrize("customer, multiplier, accepted, context_version", [
    pytest.param(_HOTEL_BOOKING_REVISION, 2, True, None, id="hotel-cancellation-and-waitlist-hold"),
    pytest.param(
        _HOTEL_BOOKING_REVISION.replace("체크인 며칠 전에 목록을 뽑을지는", "체크인 3일 전인지")
        .replace("지금 있는 CSV를", "지금 있는 119,390행 CSV를"),
        2, True, None, id="source-row-count-and-unconfirmed-timing",
    ),
    pytest.param(_HOTEL_BOOKING_REVISION, 3, False, None, id="wrong-prediction-error-weight"),
    pytest.param("이번 건은 보류하겠습니다.", 2, False, None, id="hold-entire-project"),
    pytest.param("중단할게요.", 2, False, None, id="stop-entire-project"),
    pytest.param("진행하지 않겠습니다.", 2, False, None, id="decline-entire-project"),
    pytest.param(
        _HOTEL_BOOKING_REVISION + " 이번 작업은 취소하기로 했습니다.",
        2, False, None, id="cancel-after-concrete-revision",
    ),
    pytest.param(
        "분기 급여 명세서를 보내 주세요. 예약 취소 예측에서는 놓친 취소 대신 헛경보를 더 무겁게 볼 수도 있어요.",
        2, False, None, id="explanation-is-not-the-request",
    ),
    pytest.param(
        _HOTEL_BOOKING_REVISION + " 이번 건은 보류하겠습니다.",
        2, False, None, id="hold-after-concrete-revision",
    ),
    pytest.param(
        _HOTEL_BOOKING_REVISION + " 전체 작업은 보류해 주세요.",
        2, False, None, id="hold-all-work-after-concrete-revision",
    ),
    pytest.param(_HOTEL_BOOKING_REVISION, 2, True, "5", id="v5-hotel-cancellation-and-waitlist-hold"),
    pytest.param(_HOTEL_BOOKING_REVISION, 3, False, "5", id="v5-wrong-prediction-error-weight"),
    pytest.param("여기서 취소하겠습니다. " + _HOTEL_BOOKING_REVISION, 2, False, "5", id="v5-cancel-before-revision"),
    pytest.param(
        _HOTEL_BOOKING_REVISION + " 이번 건은 보류하겠습니다.",
        2, False, "5", id="v5-hold-after-concrete-revision",
    ),
])
def test_hotel_booking_revision_distinguishes_cancellation_prediction_from_stopping(
    customer, multiplier, accepted, context_version,
):
    table = "hotel_bookings"
    opening = {"turn_id": "u1", "role": "customer", "text": "예약 취소 가능성을 미리 보고 전화 대상을 검토하고 싶어요."}
    initial_signals = ["deposit_type", "lead_time"]
    signal_columns = [*initial_signals, "hotel", "market_segment"]
    excluded_inputs = [f"{table}.is_canceled", f"{table}.reservation_status"]
    sources = {"meta": {"tables": [{
        "table_id": table, "status": "profiled", "columns": [
            "booking_id",
            *({"name": name, "availability": "known_in_advance"} for name in signal_columns),
            {"name": "is_canceled", "availability": "after_outcome"},
            {"name": "reservation_status", "availability": "after_outcome"},
        ],
    }]}}
    first = offer()
    first["payload"].update(
        questions=["보증금과 리드타임으로 전화 대상을 먼저 시험할까요?"],
        recommended_track="predictive_modeling", proposed_grain="예약 한 건", adjustment_reason=None,
        proposed_direction="보증금과 리드타임으로 예약 취소 가능성을 시험합니다.",
        excluded_inputs=excluded_inputs,
    )
    first["payload"]["decision_terms"].update(
        original_option=opening["text"], action="전화 대상 검토", decision_time="체크인 전",
        comparison="과거 평균 취소율", grain_columns=[ref("booking_id", table)],
        signal_columns=[ref(column, table) for column in initial_signals],
        outcome_columns=[ref("is_canceled", table)], miss_cost=None, false_alarm_cost=None,
        rejected_external_tables=[],
    )
    revised = deepcopy(first)
    revised["payload"].update(
        source_turn_ids=["u1", "u2"], adjustment_reason="customer_revision",
        questions=["이 조건으로 전화 대상 시험을 진행할까요?"],
        proposed_direction=(
            "프런트에서 확인 가능한 예약 정보로 전화 대상을 시험합니다. "
            "팀장들 방식과 과거 평균 취소율을 기준으로 도심과 리조트를 따로 비교합니다. "
            "예약 취소 예측에서 놓친 취소보다 헛경보를 더 무겁게 평가하고 대기 손님 방 확정은 보류합니다."
        ),
        open_questions=["체크인 며칠 전에 전화 대상을 뽑을까요?"],
        rejected_terms=["대기 손님 방 확정"],
    )
    revised["payload"]["decision_terms"].update(
        comparison="팀장들 방식과 과거 평균 취소율",
        signal_columns=[ref(column, table) for column in signal_columns],
        prediction_target="예약 취소",
        error_asymmetry=f"예약 취소 예측에서 헛경보를 놓친 취소의 {multiplier}배로 평가합니다.",
        critical_slices=["도심", "리조트"],
    )
    broker = broker_for(first, revised) if context_version is None else revision_broker(context_version, first, revised)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", customer)]

    if not accepted:
        with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
            dispatch(broker, turns, sources=sources)
        assert error.value.reason == "invalid_scope_revision"
        assert error.value.detail_code == "invalid_scope_revision_unmatched"
        return

    counteroffer = dispatch(broker, turns, sources=sources)
    assert counteroffer["action"] == "propose_scope_adjustment"
    payload = counteroffer["payload"]
    assert payload["excluded_inputs"] == excluded_inputs
    assert payload["rejected_terms"] == ["대기 손님 방 확정"]
    assert payload["open_questions"] == ["체크인 며칠 전에 전화 대상을 뽑을까요?"]
    terms = payload["decision_terms"]
    assert terms["signal_columns"] == [ref(column, table) for column in signal_columns]
    assert terms["critical_slices"] == ["도심", "리조트"]
    assert terms["error_asymmetry"] == "예약 취소 예측에서 헛경보를 놓친 취소의 2배로 평가합니다."
    assert terms.get("miss_cost") is None
    assert terms.get("false_alarm_cost") is None


@pytest.mark.parametrize("failure", ["input_clock", "grain", "exclusion"])
def test_broker_reports_specific_ontology_validation_reason(failure):
    proposal = _proposal()
    payload = proposal["payload"]
    exclusions = ["entries.private_measure"]
    artifacts = (*_inputs(), _artifact("handoff", "consultation_handoff", {
        "proposed_grain": payload["decision_grain"], "excluded_inputs": exclusions,
    }))
    payload["excluded_inputs"] = exclusions
    properties = payload["entities"][0]["properties"]
    properties.append(_property("private_measure", role="metadata"))
    assert _dispatch(proposal, artifacts).envelope["action"] == "propose_ontology"

    if failure == "input_clock":
        properties[0]["availability"] = "unknown"
    elif failure == "grain":
        payload["decision_grain"] = "per quarter"
    else:
        properties[1]["role"] = "input"

    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        _dispatch(proposal, artifacts)
    assert error.value.code == "LLM_SEMANTIC_INVALID"
    assert error.value.reason == f"invalid_ontology_{failure}"


@pytest.mark.parametrize("track", ["predictive_modeling", "reframed_prediction"])
def test_broker_requires_every_eligible_agreed_first_party_signal_as_input(track):
    table_id = "bank_marketing"
    signals = ["age", "job", "balance", "poutcome"]
    profile = _artifact("bank-snapshot", "data_profile", {"tables": [{
        "table_id": table_id, "status": "profiled",
        "columns": ["snapshot_row_id", *signals, "duration", "y"],
    }]})
    handoff = _artifact("handoff", "consultation_handoff", {
        "recommended_track": track, "ready_for_ontology": True,
        "excluded_inputs": ["duration"],
        "decision_terms": {
            "signal_columns": [{"table_id": table_id, "column": column} for column in signals],
            "outcome_columns": [{"table_id": table_id, "column": "y"}],
        },
    })
    proposal = _proposal()
    payload = proposal["payload"]
    properties = [_property(column, role="metadata", availability="unknown") for column in signals]
    payload["entities"][0].update(
        name="campaign_calls", source_artifact_id=profile.artifact_id, source_table_id=table_id,
        key_columns=["snapshot_row_id"], available_at_column=None, properties=properties,
    )
    payload["excluded_inputs"] = ["duration"]
    payload["external_references"] = [{
        "reference_id": "national_calendar", "source_artifact_id": None, "status": "candidate",
        "effective_at_column": None, "published_at_column": None, "join_keys": [],
        "connector": "public_holidays", "rationale": "Check whether holidays affect call outcomes.",
    }]

    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        _dispatch(proposal, (profile, handoff))
    assert error.value.reason == "invalid_ontology_agreed_signal_role"

    payload["entities"][0]["key_columns"].extend(signals)
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        _dispatch(proposal, (profile, handoff))
    assert error.value.reason == "invalid_ontology_agreed_signal_role"

    payload["entities"][0]["key_columns"] = ["snapshot_row_id"]
    for prop in properties:
        prop.update(role="input", availability="static")
    assert _dispatch(proposal, (profile, handoff)).envelope["action"] == "propose_ontology"


def test_ontology_input_clock_feedback_has_static_korean_guidance():
    code = "LLM_SEMANTIC_INVALID"
    reason = "invalid_ontology_input_clock"
    feedback = _validation_feedback(code, reason)
    assert feedback["code"] == code
    assert feedback["reason"] == reason
    for text in (
        'role="input"', '"static"', '"known_in_advance"', '"at_event"', '"after_close"',
        '"unknown"', '"after_outcome"', "availability_basis", 'role="metadata"', "observations", "gaps",
        "결정 전 전일 값 조회", "predictive_modeling", "reframed_prediction", "signal_columns",
    ):
        assert text in feedback["hint"]


def test_repeated_input_failure_asks_a_question_for_simulated_customers(house_price_revision, tmp_path, monkeypatch):
    opening, first, revised, sources = house_price_revision
    edit = {"action": "propose_scope_adjustment", "payload": {
        "proposed_direction": revised["payload"]["proposed_direction"],
        "questions": revised["payload"]["questions"],
        "changes": [{"field": "excluded_inputs", "value": []}],
    }}
    retry = question(source_turn_ids=["u2"], questions=["사용할 수 있는 입력을 확인해 주시겠어요?"])
    transport = ScriptedTransport([first, edit, edit, retry])
    send_response = transport.send
    views = []

    def record_context(context):
        views.append(context)
        return send_response(context)

    monkeypatch.setattr(transport, "send", record_context)
    audit_dir = tmp_path / "attempts"
    broker = intake_broker(ROOT, transport, audit_dir, 4)
    draft = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(draft, "revise", _HOUSE_PRICE_REQUEST)]
    artifacts = tuple(
        RoleArtifact.freeze(name, kind, SCOPE.case_id, SCOPE.episode_id, frozenset({SCOPE.actor}), content)
        for name, kind, content in (
            ("dialogue", "transcript", {"turns": turns}), ("meta", "data_profile", sources["meta"]),
        )
    )
    receipt, _ = dispatch_intake(broker, SCOPE, artifacts, audit_dir=audit_dir, max_attempts=3, awaiting_offer=True)
    assert receipt["action"] == "ask_questions"
    assert json.loads(views[-1].schema_json)["properties"]["action"]["enum"] == ["ask_questions"]
    assert "confirmed_scope" not in json.loads(views[-1].messages[1][1])


def test_input_restoration_retry_preserves_active_offer_and_asks_for_clarification():
    scope, _, _ = consultation_inputs()
    turns = [
        ("customer", "표에 있는 기호를 구분하고 싶어요."),
        ("consultation", "처음 요청 — 기호 구분\n제안 — 첫 제안\n제외 조건 — 이전 제외 목록"),
        ("customer", "다시 제안해 주세요."),
        ("consultation", "처음 요청 — 기호 구분\n제안 — 두 번째 제안\n제외 조건 — x와 y"),
        ("customer", "나머지 사전 정보는 폭넓게 써 주세요."),
        ("consultation", "측정 기록도 볼 수 있나요?"),
        ("customer", "네, 둘 다 넣어 주세요."),
    ]
    transcript = RoleArtifact.freeze(
        "dialogue", "transcript", scope.case_id, scope.episode_id, frozenset({"consultation"}),
        {"turns": [{"turn_id": f"t{i}", "role": role, "text": text} for i, (role, text) in enumerate(turns)]},
    )
    context = ContextBuilder(PromptRelease.load(PROMPTS)).build(scope, (transcript,))
    error = {"code": "LLM_SEMANTIC_INVALID", "reason": "invalid_scope_revision",
             "detail_code": "invalid_scope_revision_excluded_restore"}
    for repeated in (False, True):
        retry = context.with_previous_validation_error(error, repeated=repeated)
        view = retry.for_consultation(revision=True, proposal_turn_id="t3")
        assert "제외 조건 — x와 y" in view.messages[1][1]
        assert "이전 제외 목록" not in view.messages[1][1]
        assert "이전 제외 목록" in retry.messages[1][1]
        fields = json.loads(view.schema_json)["properties"]
        assert ("propose_scope_adjustment" in fields["action"]["enum"]) is not repeated
        if repeated:
            assert fields["action"]["enum"] == ["ask_questions"]
            assert fields["payload"] == {"$ref": "#/$defs/ConsultationQuestions"}
    prior = {"rejected_terms": ["제삼자 자료 제외"], "excluded_inputs": ["x", "y"], "proposed_grain": "일별",
             "decision_terms": {"signal_columns": [{"table_id": "t", "column": "v"}],
                                "grain_columns": [{"table_id": "t", "column": "date"}],
                                "prediction_horizon": "4일 후", "prediction_target": "수요",
                                "decision_time": "영업 종료", "preserve_class_ratio": False}}
    protected = context.with_previous_validation_error(dict(error, detail_code="invalid_scope_revision_rejected_drop"))
    recovery = protected.for_consultation(revision=True, proposal_turn_id="t3", revision_scope=prior)
    selection = json.loads(recovery.messages[1][1])["previous_selection"]
    assert selection["rejected_terms"] == prior["rejected_terms"]
    assert selection["excluded_inputs"] == ["x", "y"]
    assert "표 이름 유무까지 원문 그대로" in recovery.messages[0][1]
    assert "이미 답한 항목은 되묻지 않는다" in recovery.messages[0][1]
    assert selection["proposed_grain"] == "일별"
    assert prior["decision_terms"].items() <= selection.items()
    changes = json.loads(recovery.schema_json)["properties"]["payload"]["anyOf"][0]["properties"]["changes"]
    allowed = changes["items"]["properties"]["field"]["enum"]
    assert "rejected_terms" not in allowed and "rejected_external_tables" not in allowed
    assert "excluded_inputs" in allowed and "decision_terms.signal_columns" in allowed
    normal = context.for_consultation(revision=True, proposal_turn_id="t3")
    assert "propose_scope_adjustment" in json.loads(normal.schema_json)["properties"]["action"]["enum"]


def test_broker_validation_feedback_uses_only_static_hints():
    scope, _, transcript = consultation_inputs()
    context = ContextBuilder(PromptRelease.load(PROMPTS)).build(scope, (transcript,))
    sentinel = "raw_data_SENTINEL"

    def feedback(code, reason, detail_code=None):
        retry = context.with_previous_validation_error({
            "code": code, "reason": reason, "detail_code": detail_code, "hint": sentinel,
            "raw_payload": sentinel, "exception": "C:\\private\\Confirmation\\Holdout\\source.csv",
        })
        assert sentinel not in retry.messages[1][1]
        assert "Holdout" not in retry.messages[1][1]
        return json.loads(retry.messages[1][1])["previous_validation_error"]

    semantic = "LLM_SEMANTIC_INVALID"
    assert feedback(semantic, "invalid_source_turn_ids") == {
        "code": semantic,
        "reason": "invalid_source_turn_ids",
        "hint": 'source_turn_ids에는 대화에서 role이 customer인 turn_id만 넣으세요(예: ["customer-1"]). '
                "최신 고객 발언을 포함하고 중복, data-profile, consultation-* ID는 빼세요.",
    }
    for reason in (sentinel, "invalid_json", None, {"reason": sentinel}):
        assert feedback(semantic, reason) == {"code": semantic}
    for detail in (sentinel, {"detail_code": sentinel}, "ontology_entity_invalid"):
        assert feedback(semantic, "invalid_scope_revision", detail) == feedback(semantic, "invalid_scope_revision")
    assert feedback(semantic, "invalid_source_turn_ids", "invalid_scope_revision_original_option") == feedback(
        semantic, "invalid_source_turn_ids",
    )
    with pytest.raises(ValueError, match="^Unsupported broker validation feedback code\\.$"):
        feedback(sentinel, "invalid_source_turn_ids")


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
