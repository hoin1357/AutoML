"""Consultation evidence, scope negotiation and safe delivery across the broker boundary."""

import json
from copy import deepcopy
from pathlib import Path
from shutil import copytree

import pytest

from harness.broker._capabilities_v1 import project as project_v1
from harness.broker import (AutoMessageBroker, BrokerError, ContextBuilder, PromptRelease, RoleArtifact,
                            RoleScope, ScriptedTransport, build_data_capability_summary, provider_schema,
                            replay_consultation)
from harness.model_lab.onboard import inspect_sources

pytestmark = pytest.mark.local_contract
ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "prompts"
GOLDEN = ROOT / "tests" / "fixtures" / "broker"


def read(path):
    return json.loads(path.read_bytes())


def artifact(case, kind, data, ref=None, episode="ep"):
    return RoleArtifact.freeze(ref or kind, kind, case, episode, frozenset({"consultation"}), data)


def proposal(case, track):
    direction = "판매 증가 상품을 먼저 확인한다." if case == "D01" else "전일 품절 품목부터 매대를 확인한다."
    missing = ["상품별 결정 시각 가용재고", "매장별 확정 입고 수량과 도착 예정 시각"]
    if track == "blocked_needs_data":
        direction = "개점 전 재고와 확정 입고를 연결한 뒤 다시 상담한다."
    return {"action": "propose_scope_adjustment", "payload": {
        "source_turn_ids": ["u1"], "questions": ["이렇게 하면 아침에 도움이 될까요?"],
        "customer_brief": None, "ready_for_ontology": None, "ready_for_training": None, "open_questions": [],
        "recommended_track": track, "infeasible_requests": ["개점 전 재고와 확정 입고가 없어 발주량을 계산할 수 없다."],
        "proposed_direction": direction, "required_additional_data": missing, "data_evidence_ids": ["source-profile"],
    }}


def handoff(step, ontology=None):
    track = step["payload"]["recommended_track"]
    return {"action": "submit_consultation_handoff", "payload": {
        **step["payload"], "questions": None, "source_turn_ids": ["u1", "u2"],
        "customer_brief": "아침에 상품을 확인할 방법이 필요하다.",
        "ready_for_ontology": track in {"predictive_modeling", "reframed_prediction"} if ontology is None else ontology,
        "ready_for_training": False,
    }}


def conversation(case, step):
    payload = step["payload"]
    messages = [("u1", "customer", "아침에 얼마를 더 시켜야 할지 알려줄래요?"),
                ("q1", "consultation", " ".join([*payload["infeasible_requests"], payload["proposed_direction"],
                                                 *payload["questions"]])),
                ("u2", "customer", "네, 그 순서로 해볼게요. 발주 전에는 제가 다시 볼게요.")]
    return {"schema_version": "2.2", "artifact_scope": "test_only", "case_id": case, "episode_id": "ep",
            "turns": [{"turn_id": key, "role": role, "text": text, "received_at": f"2025-01-01T01:0{i}:00Z"}
                      for i, (key, role, text) in enumerate(messages)]}


def ledger(case):
    if case == "D01":
        return {"columns": ["Invoice", "StockCode", "Quantity", "Price", "InvoiceDate"]}
    return {"tables": [{"table_id": "ledger", "time_resolution": "daily", "columns": [
        {"name": col, "data_type": dtype, "availability": "after_close"} for col, dtype in (
            ("sale_amount", "DOUBLE"), ("hours_stock_status", "BIGINT[]"), ("stock_hour6_22_cnt", "INTEGER"),
            ("discount", "DOUBLE"), ("activity_flag", "INTEGER"), ("holiday_flag", "INTEGER"),
            ("precpt", "DOUBLE"))]}]}


def test_original_envelope_and_provider_schema_contract():
    expected = read(GOLDEN / "broker_response_completed.json")
    replies = replay_consultation(read(GOLDEN / "fixture_transcript.json"), prompt_root=PROMPTS, fixture_handoff=expected)
    assert replies[-1] == expected
    assert "recommended_track" not in replies[-1]["payload"]
    provider = provider_schema("consultation")
    assert provider == read(ROOT / "schemas/llm/ConsultationStep.schema.json")
    payload = provider["$defs"]["ConsultationPayload"]
    assert set(payload["properties"]) == set(payload["required"])
    assert payload["additionalProperties"] is False
    for key in ("recommended_track", "infeasible_requests", "proposed_direction", "required_additional_data", "data_evidence_ids"):
        assert {"type": "null"} in payload["properties"][key]["anyOf"]
        assert "default" not in payload["properties"][key]


def test_structural_column_metadata_preserves_safe_display_punctuation():
    columns = ["Vendor's category", "Buyer’s code", "Regular/expedited delivery"]
    summary = project_v1({"tables": [{"table_id": "orders", "columns": columns}]})
    assert [item["name"] for item in summary["tables"][0]["columns"]] == columns
    assert project_v1(summary) == summary


@pytest.mark.parametrize(("table_id", "column"), [
    ("records/archive history", "category"),
    ("orders", "private/credentials.txt"),
    ("orders", "private/archive/credentials"),
    ("orders", "../private credentials"),
    ("orders", "C:/private credentials"),
    ("orders", "Vendor's sk-proj-exampletoken"),
])
def test_punctuation_does_not_admit_locators_or_secrets(table_id, column):
    with pytest.raises(ValueError, match="Invalid metadata identifier"):
        project_v1({"tables": [{"table_id": table_id, "columns": [column]}]})


@pytest.mark.parametrize("kind", ["data_profile", "data_capability_summary", "file_descriptions"])
@pytest.mark.parametrize("version", [None, "2.4.0"])
def test_metadata_is_reprojected_on_every_entry(kind, version):
    raw = {"case_id": "D23", "tables": [
        {"table_id": "sales", "rows": [{"buyer": "PII_CANARY"}], "time_resolution": "hour",
         "observation_period": {"start": "2024-01-01", "end": "2024-01-31", "details": "HIDDEN"},
         "columns": [{"name": "units_sold", "data_type": "INTEGER", "nullable": True, "null_rate": .25,
                      "sample": "ROW_CANARY", "max": "FUTURE_CANARY"},
                     {"name": "futureOutcome", "data_type": "number", "missing_rate": .12345}]},
        {"table_id": "reserved", "asset": "eval.parquet", "columns": [{"name": "SECRET_RESERVED"}]},
    ], "signals": {"inventory_quantity": {"status": "FORGED"}}, "as_of_cautions": ["SPOOFED"],
        "target_sign_counts": {"positive": 12345678}, "other_customers": ["UNRELATED_CUSTOMER"]}
    ref = artifact("D23", kind, raw)
    scope = RoleScope("D23", "ep", "consultation", "CONSULTING")
    message = ContextBuilder(PromptRelease.load(PROMPTS, version=version)).build(scope, (ref,)).messages[1][1]
    projected = json.loads(message)["artifacts"][0]["content"]
    assert projected["tables"][0]["columns"] == [
        {"name": "units_sold", "data_type": "integer", "nullable": True, "missing_rate": .25, "availability": "unknown"}]
    assert projected["tables"][0]["observation_period"]["end"] == "2024-01-31"
    assert projected["tables"][0]["time_resolution"] == "hour"
    if version:
        assert projected["signals"]["inventory_quantity"]["status"] == "not_identified"
        assert projected == project_v1(projected, column_profile_metadata=False)
    else:
        assert "inventory_quantity" not in projected["signals"]
        assert projected == build_data_capability_summary(projected)
    for sentinel in ("CANARY", "HIDDEN", "SECRET_RESERVED", "FORGED", "SPOOFED", "12345678", "UNRELATED_CUSTOMER", ".12345"):
        assert sentinel not in message


@pytest.mark.parametrize("kind,ref,content", [
    ("holdout", "a", {}), ("approved_evaluation_data", "b", {}),
    ("data_profile", "source", {"split": "holdout", "columns": ["Price"]}),
    ("data_profile", "combined", {"splits": ["train", "evaluation"], "columns": ["Price"]}),
    ("data_profile", "holdout-results", {"columns": ["Price"]}),
    ("data_profile", "meta", {"tables": [{"table_id": "ledger", "episode_id": "other", "columns": ["Price"]}]}),
    ("data_capability_summary", "meta", {"columns": [{"name": "Price", "case_id": "other"}]}),
    ("file_descriptions", "meta", {"files": [{"case_id": "other", "filename": "orders.csv"}]}),
])
def test_consultation_denies_reserved_and_cross_case_inputs(kind, ref, content):
    scope = RoleScope("D01", "ep", "consultation", "CONSULTING")
    with pytest.raises(PermissionError):
        ContextBuilder(PromptRelease.load(PROMPTS)).build(scope, (artifact("D01", kind, content, ref),))


def test_raw_profile_measured_rates_and_development_profile_drops_outcomes(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text("Invoice,Quantity,Customer ID\nA,1,buyer_private\nB,3,\n", encoding="utf-8")
    raw = inspect_sources({"orders": path}, include_missing_rates=True)
    summary = project_v1(raw)
    columns = {col["name"]: col for col in summary["tables"][0]["columns"]}
    assert columns["Customer ID"]["missing_rate"] == .5
    assert "buyer_private" not in json.dumps(summary)
    assert summary["signals"]["sales"]["status"] == "observed_column"
    old = project_v1(inspect_sources({"orders": path}))
    assert all(col["missing_rate"] is None for col in old["tables"][0]["columns"])
    dev = project_v1({"schema_version": "model-lab-development-profile.v1",
                                         "first_origin": "2020-01-01", "last_origin": "2021-01-01",
                                         "target_sign_counts": {"private_outcome": 10}})
    assert dev["development_origin_period"] == {"start": "2020-01-01", "end": "2021-01-01"}
    assert "private_outcome" not in json.dumps(dev)
    with pytest.raises(ValueError, match="development sources"):
        inspect_sources({"orders": tmp_path / "holdout" / "orders.csv"}, include_missing_rates=True)


def test_outcome_metadata_and_dates_require_correct_provenance():
    raw = {"tables": [{"table_id": "orders", "asset": "train.csv", "sha256": "a" * 64, "columns": [
        {"name": "label", "data_type": "integer", "nullable": False, "missing_rate": .123},
        {"name": "holiday", "data_type": "boolean"}]}], "entities": [{"properties": [
            {"name": "holiday", "availability": "known_in_advance", "sources": [{"table_id": "orders", "column": "holiday"}]}]}]}
    meta = {"files": {"train.csv": {"sha256": "b" * 64, "start": "2024-01-01", "end": "2024-01-31"}}}
    summary = project_v1(raw, source_metadata=meta)
    assert summary["tables"][0]["observation_period"] is None
    assert summary["tables"][0]["columns"][0] == {"name": "label", "data_type": "integer", "nullable": None,
                                                  "missing_rate": None, "availability": "after_outcome"}
    assert summary["signals"]["holiday"]["known_in_advance"]
    meta["files"]["train.csv"]["sha256"] = "a" * 64
    assert project_v1(raw, source_metadata=meta)["tables"][0]["observation_period"]["end"] == "2024-01-31"
    raw["entities"][0]["properties"][0]["name"] = "historical_holiday_rate"
    assert not project_v1(raw)["signals"]["holiday"]["known_in_advance"]
    assert project_v1({"columns": ["order_id", "quantity"]})["signals"]["sales"]["status"] == "not_identified"


def test_documented_unlinked_empty_or_all_missing_inventory_is_not_usable_stock():
    available = {"table_id": "log", "columns": [{"name": "on_hand_qty", "missing_rate": 1,
                                                  "availability": "known_in_advance"}]}
    raw = {"inventory": [available, {"table_id": "manual", "kind": "documentation", "columns": ["confirmed_inbound"]},
                         {"table_id": "planned", "status": "unavailable", "columns": ["opening_stock_qty"]},
                         {"table_id": "empty", "rows": 0, "columns": ["inventory_units"]},
                         {"table_id": "other_retailer", "external_reference_id": "external", "columns": ["inventory_qty"]}],
           "external_references": [{"reference_id": "external", "status": "reference_only"}]}
    summary = project_v1(raw)
    inventory = summary["signals"]["inventory_quantity"]
    assert inventory == {"status": "all_missing", "columns": [{"table_id": "log", "column": "on_hand_qty"}],
                         "known_in_advance": False}
    assert summary["signals"]["confirmed_inbound"]["status"] == "not_identified"
    assert [t["source_status"] for t in summary["tables"]] == ["profiled", "documented", "unavailable", "empty", "unlinked"]
    assert project_v1(summary) == summary
    raw["inventory"].append({"table_id": "measured", "columns": ["stock_qty"]})
    assert project_v1(raw)["signals"]["inventory_quantity"]["columns"] == [
        {"table_id": "measured", "column": "stock_qty"}]


@pytest.mark.parametrize("case,track", [("D01", "reframed_prediction"), ("D01", "blocked_needs_data"),
                                       ("D23", "rule_first"), ("D23", "reframed_prediction")])
def test_retail_consultation_negotiates_with_data_and_customer(case, track):
    data = project_v1(ledger(case))
    assert data["signals"]["inventory_quantity"]["status"] == data["signals"]["confirmed_inbound"]["status"] == "not_identified"
    if case == "D01":
        assert data["signals"]["sales"]["status"] == "observed_column"
        assert data["signals"]["discount"]["status"] == data["signals"]["stock_status"]["status"] == "not_identified"
    else:
        assert data["signals"]["stock_status"]["status"] == "observed_column"
        assert not data["signals"]["stock_status"]["known_in_advance"]
    step = proposal(case, track)
    agreed = handoff(step)
    replies = replay_consultation(conversation(case, step), prompt_root=PROMPTS, scripted_steps=[step, agreed],
                                  metadata=(artifact(case, "data_capability_summary", data, "source-profile"),))
    assert [r["action"] for r in replies] == ["propose_scope_adjustment", "submit_consultation_handoff"]
    assert replies[-1]["payload"]["recommended_track"] == track
    assert replies[-1]["payload"]["ready_for_training"] is False
    assert replies[-1]["payload"]["required_additional_data"] == step["payload"]["required_additional_data"]
    assert replies[-1]["payload"]["source_turn_ids"] == ["u1", "u2"]
    assert "source-profile" in replies[-1]["payload"]["data_evidence_ids"]


def call(step, turns):
    scope = RoleScope("D01", "ep", "consultation", "CONSULTING")
    state = {"case_id": "D01", "episode_id": "ep", "workflow_state": "CONSULTING"}
    refs = (artifact("D01", "data_profile", ledger("D01"), "source-profile"), artifact("D01", "transcript", {"turns": turns}))
    return AutoMessageBroker(PromptRelease.load(PROMPTS), ScriptedTransport([step])).dispatch(scope, state, refs)


@pytest.mark.parametrize("action,track,changes", [
    ("propose", "reframed_prediction", {"proposed_direction": None}),
    ("propose", "reframed_prediction", {"recommended_track": None}),
    ("propose", "rule_first", {"infeasible_requests": [" "]}),
    ("propose", "rule_first", {"data_evidence_ids": []}),
    ("propose", "rule_first", {"data_evidence_ids": ["not-an-input"]}),
    ("propose", "rule_first", {"data_evidence_ids": ["transcript"]}),
    ("propose", "reframed_prediction", {"ready_for_ontology": True}),
    ("propose", "reframed_prediction", {"ready_for_training": False}),
    ("propose", "rule_first", {"questions": ["재고가 있나요?", "재고가   있나요？"]}),
    ("propose", "rule_first", {"questions": []}),
    ("propose", "rule_first", {"questions": ["A?", "B?", "C?"]}),
    ("propose", "rule_first", {"source_turn_ids": ["q1"]}),
    ("handoff", "blocked_needs_data", {"ready_for_ontology": True}),
    ("handoff", "blocked_needs_data", {"required_additional_data": []}),
    ("handoff", "blocked_needs_data", {"ready_for_training": None}),
    ("handoff", "reframed_prediction", {"ready_for_ontology": False}),
    ("handoff", "predictive_modeling", {"proposed_direction": " "}),
    ("handoff", "rule_first", {"ready_for_ontology": None}),
    ("handoff", "rule_first", {"data_evidence_ids": ["foreign"]}),
])
def test_invalid_consultation_actions_are_semantic_errors(action, track, changes):
    base = proposal("D01", track)
    step = deepcopy(base) if action == "propose" else handoff(base)
    step["payload"].update(changes)
    if "proposed_direction" in changes and changes["proposed_direction"] is None:
        del step["payload"]["proposed_direction"]
    turns = conversation("D01", base)["turns"]
    with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID"):
        call(step, turns[:1] if action == "propose" else turns)


def test_previously_answered_question_and_unconfirmed_or_changed_handoff_rejected():
    step = proposal("D01", "rule_first")
    transcript = conversation("D01", step)
    duplicate = deepcopy(step)
    transcript["turns"][1]["text"] = "매일 확인하세요?\n재고가 있나요?"
    duplicate["payload"]["questions"] = ["재고가 있나요？"]
    with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID"):
        call(duplicate, transcript["turns"])
    for edit in ({"source_turn_ids": ["u1"]}, {"recommended_track": "blocked_needs_data"},
                 {"proposed_direction": "발주를 자동 실행한다."}):
        final = handoff(step)
        final["payload"].update(edit)
        with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID"):
            replay_consultation(conversation("D01", step), prompt_root=PROMPTS, scripted_steps=[step, final],
                                metadata=(artifact("D01", "data_profile", ledger("D01"), "source-profile"),))


def test_customer_can_reject_first_alternative_and_accept_a_different_one():
    first = proposal("D01", "reframed_prediction")
    transcript = conversation("D01", first)
    transcript["turns"][-1]["text"] = "점검표는 지금은 필요 없어요. 재고를 기록한 다음에 봐 주세요."
    second = proposal("D01", "blocked_needs_data")
    second["payload"].update(source_turn_ids=["u2"], questions=["그 기록이 생기면 다시 볼까요?"])
    second_turn = conversation("D01", second)["turns"][1]
    transcript["turns"].extend([
        {**second_turn, "turn_id": "q2", "received_at": "2025-01-01T01:03:00Z"},
        {"turn_id": "u3", "role": "customer", "text": "네, 자료부터 준비할게요.", "received_at": "2025-01-01T01:04:00Z"},
    ])
    final = handoff(second)
    final["payload"]["source_turn_ids"] = ["u2", "u3"]
    result = replay_consultation(transcript, prompt_root=PROMPTS, scripted_steps=[first, second, final],
                                 metadata=(artifact("D01", "data_profile", ledger("D01"), "source-profile"),))
    assert [reply["payload"]["recommended_track"] for reply in result] == [
        "reframed_prediction", "blocked_needs_data", "blocked_needs_data"]
    final["payload"]["source_turn_ids"] = ["u2"]
    with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID"):
        replay_consultation(transcript, prompt_root=PROMPTS, scripted_steps=[first, second, final],
                            metadata=(artifact("D01", "data_profile", ledger("D01"), "source-profile"),))


def test_customer_dialogue_contributes_to_release_hash(tmp_path):
    directory = tmp_path / "prompts"
    copytree(PROMPTS / "releases" / "2.3.0", directory)
    before = PromptRelease.load(directory)
    path = directory / "service_customer_dialogue.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n추가 질문\n", encoding="utf-8")
    after = PromptRelease.load(directory)
    assert before.version == "2.3.0" and after.release_id != before.release_id
    assert after.for_role("customer_simulator").prompt_hash != before.for_role("customer_simulator").prompt_hash
    assert after.for_role("consultation") == before.for_role("consultation")
