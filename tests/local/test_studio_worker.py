"""Exercise the Studio worker against the actual consultation and report pipeline."""

import json

import pytest

from harness import studio_worker as worker
from harness._artifact_io import read_json
from harness.broker import TransportResult
from harness.broker.context import RoleContext
from harness.model_lab.orchestration.journal import atomic_json
from test_step5_run_pipeline import (
    RecordingTransport, _config, _customer_offer, _ontology_response, _split_response, _write_dataset,
    design_context, eda_turn,
)


pytestmark = pytest.mark.local_contract


def _project(project):
    _write_dataset(project / "input.csv", model=False, outcome_delay=2)
    meta = dict(message="점검할 대기열을 정하고 싶어요.", config=_config(model=False),
                max_tokens=500, max_seconds=100)
    atomic_json(project / "meta.json", meta)
    return meta


def _preview(**changes):
    plan = dict(direction="날짜별 자료를 기준으로 볼 수 있어요.", question="", strategy="single", suggested=[1],
                roles=["main"], mode="time", origin="day", settled="done_on", lag=None, id="", group="")
    return TransportResult("completed", json.dumps({**plan, **changes}), input_tokens=23, output_tokens=7)


def _research_service(holdout_start=None, *, preview=False, plans=(), authorize_rule=True):
    offer = _customer_offer("customer-2")
    offer["payload"].update(proposed_grain="item and day", excluded_inputs=[])
    for field in ("critical_slices", "error_asymmetry"):
        offer["payload"]["decision_terms"].pop(field)
    named_choice = {"action": "deploy_rule"}
    if authorize_rule:
        offer["payload"]["decision_terms"]["rule_policy"] = {
            "comparison_rule_id": "constant_median",
            "allowed_fallback_rule_ids": ["constant_median"],
        }
        named_choice.update(recommended_rule_id="constant_median", reason="The accepted safe baseline.")
    split = _split_response()
    if holdout_start is not None:
        split["holdout_start"] = holdout_start
    responses = [
        {"action": "ask_questions", "payload": {"source_turn_ids": ["customer-1"],
                                               "questions": ["언제 몇 건을 점검하시나요?"], "open_questions": []}},
        offer, _ontology_response(), split,
        eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"), named_choice,
    ]
    return RecordingTransport(([_preview()] if preview else list(plans)) + [
        TransportResult("completed", json.dumps(item).replace("events", "input"), input_tokens=60, output_tokens=7)
        for item in responses
    ])


def test_studio_conversation_confirm_then_report(tmp_path, monkeypatch):
    meta = _project(tmp_path)
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    service = _research_service()
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    now = [1]
    monkeypatch.setattr(worker, "monotonic", lambda: now[0])
    replies = ["아침 7시에 최대 3건을 점검합니다.", "수락"]
    waiting = []

    def answer(_):
        now[0] += 600  # Human input time does not exhaust the research budget.
        state = read_json(tmp_path / "state.json")
        waiting.append(state)
        atomic_json(tmp_path / f"reply-{state['turn']}.json", {"text": replies[len(waiting) - 1]})

    monkeypatch.setattr(worker, "sleep", answer)
    assert worker.run(tmp_path, {}) == 0
    assert [(item["status"], item["offer"], item["turn"]) for item in waiting] == [
        ("waiting", False, 1), ("waiting", True, 2)]
    assert "item and day" in waiting[-1]["messages"][-1]["text"]
    result = read_json(tmp_path / "state.json")
    assert result["tokens"] == 469 and result["status"] == "completed"
    assert all(s["waiting_since"] for s in waiting)
    assert result["waited_seconds"] == 1200 and result["waiting_since"] is None
    assert [m["text"] for m in result["messages"] if m["role"] == "user"] == [meta["message"], *replies]
    assert (tmp_path / "run/08_report/customer_report.html").is_file()
    summary = read_json(tmp_path / "run/pipeline_summary.json")
    assert summary["status"] == "deploy_rule" and summary["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert (tmp_path / "run/08_report/input_template.csv").is_file()
    receipt = read_json(tmp_path / "run/02_consultation/consultation_receipt.json")
    assert receipt["handoff_accepted"] and receipt["customer_source"] == "human"


@pytest.mark.parametrize("offer_turn,reply", [(8, "수락"), (10, "거절"), (34, "수락")])
def test_human_can_review_a_late_offer_without_another_model_call(tmp_path, monkeypatch, offer_turn, reply):
    meta = dict(_project(tmp_path), max_seconds=None, max_tokens=None)
    atomic_json(tmp_path / "meta.json", meta)
    questions = [{"action": "ask_questions", "payload": {
        "source_turn_ids": [f"customer-{i}"], "questions": [f"{i}번 점검 조건은 무엇인가요?"],
        "open_questions": []}} for i in range(1, offer_turn)]
    offer = _customer_offer(f"customer-{offer_turn}")
    offer["payload"].update(recommended_track="rule_first", excluded_inputs=[])
    service = RecordingTransport([json.loads(json.dumps(item).replace("events", "input"))
                                  for item in [*questions, offer]])
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    now = [0]
    monkeypatch.setattr(worker, "monotonic", lambda: now[0])
    waiting = []

    def answer(_):
        state = read_json(tmp_path / "state.json")
        assert state["status"] == "waiting" and state["turn"] <= offer_turn
        assert state["offer"] == (state["turn"] == offer_turn)
        waiting.append(state["turn"])
        now[0] += 3600
        text = reply if state["offer"] else "아침에 최대 3건을 점검합니다."
        atomic_json(tmp_path / f"reply-{state['turn']}.json", {"text": text})

    monkeypatch.setattr(worker, "sleep", answer)
    assert worker.run(tmp_path, {}) == 0
    assert waiting == list(range(1, offer_turn + 1)) and len(service.contexts) == offer_turn
    receipt = read_json(tmp_path / "run/02_consultation/consultation_receipt.json")
    assert receipt["handoff_accepted"] == (reply == "수락")
    assert read_json(tmp_path / "run/pipeline_summary.json")["status"] == ("rule_first" if reply == "수락" else "declined")


def test_ontology_arranges_tables_before_partition_and_repairs_without_manual_selection(tmp_path, monkeypatch):
    from harness.studio_desktop import prepare_upload

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    files = [tmp_path / f"private-name-{i}.csv" for i in range(3)]
    _write_dataset(files[0], model=False, outcome_delay=2)
    files[1].write_text("product,price\nsecret-row,20\n", encoding="utf8")
    files[2].write_text("store,week,quantity\nshop-A,11,12\n", encoding="utf8")
    profile = dict(prepare_upload(files, tmp_path), id="abc", files=[f.name for f in files])
    atomic_json(tmp_path / "meta.json", dict(message="상담시작", profile=profile, source_profile=profile,
                                             desktop=True, max_tokens=10000, max_seconds=100))
    service = _research_service("2025-03-06", plans=[
        _preview(strategy="clarify", suggested=[], question="어떤 일을 돕고 싶으세요?", roles=["other"]*3),
        _preview(strategy="join", suggested=[1, 2], roles=["main", "lookup", "other"]),
        _preview(roles=["main", "other", "other"]),
    ])
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    replies = [dict(text="점검할 대기열을 정하고 싶어요."), dict(text="아침 7시에 최대 3건을 점검합니다."), dict(text="수락")]

    def answer(_):
        state = read_json(tmp_path / "state.json")
        turn = state["turn"]
        assert "selecting" not in state and "selection_error" not in state
        if turn == 1:
            assert not state["offer"] and len(service.contexts) == 1
            assert not (tmp_path / "input.csv").exists() and not (tmp_path / "run").exists()
        else:
            assert read_json(tmp_path / "meta.json")["selected_indices"] == [0]
        atomic_json(tmp_path / f"reply-{turn}.json", replies[turn - 1])

    monkeypatch.setattr(worker, "sleep", answer)
    assert worker.run(tmp_path, {}) == 0
    preview, revised, repair, first, second, ontology = service.contexts[:6]
    assert [c.role for c in (preview, revised, repair, first, second, ontology)] == [
        "ontology_preview", "ontology_preview", "ontology_preview", "consultation", "consultation", "ontology"]
    assert [c.brief for c in service.contexts] == [True]*5 + [False]*5
    assert 30 < preview.timeout_seconds <= 100 and preview.max_output_tokens == 10000
    assert replies[0]["text"] in revised.messages[1][1]
    assert "retry" in json.loads(repair.messages[1][1])
    assert "상담시작" in preview.messages[1][1]
    assert len(json.loads(preview.messages[1][1])["tables"]) == 3
    for word in ("private-name", "secret-row", "sealed-item", "shop-A"):
        assert word not in str(preview.messages)
    assert "ontology_hint" in first.messages[1][1] and "ontology_hint" not in second.messages[1][1]
    for context in (first, second):
        assert "① 항목명 — 설명" in context.messages[0][1] and "흐름도" in context.messages[0][1]
    assert all("① 항목명 — 설명" not in c.messages[0][1] for c in (preview, ontology))
    assert "ontology_hint" not in ontology.messages[1][1] and "secret-row" not in str(service.contexts)
    assert (tmp_path / "sources/1.csv").is_file() and (tmp_path / "input.csv").read_bytes() == files[0].read_bytes()
    state = read_json(tmp_path / "state.json")
    summary = read_json(tmp_path / "run/pipeline_summary.json")
    assert state["tokens"] == summary["llm_usage"]["total"]["known_tokens"] == 559
    assert summary["llm_usage"]["by_schema"]["OntologyOverview"]["calls"] == 3
    assert summary["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"


def test_preview_has_no_one_question_or_48_table_cutoff(tmp_path):
    meta = dict(_project(tmp_path), max_seconds=None, max_tokens=None,
                message="가" * 900 + "고객 수" + "나" * 900,
                profile={"columns": ["day"], "ids": [], "filename": "input.csv"})
    service = RecordingTransport([
        _preview(strategy="clarify", suggested=[], question="어떤 일을 하시나요?"),
        _preview(strategy="clarify", suggested=[], question="언제 결정하세요?"), _preview(mode="static"),
        _preview(roles=["other"]*49 + ["main"], suggested=[50]),
    ])
    session = worker._Session(tmp_path, meta, service, {"messages": [], "tokens": 0, "turn": 0})
    for index, text in enumerate(["인력 배치", "7일 전"], 1):
        atomic_json(tmp_path / f"reply-{index}.json", {"text": text})
    session.select_tables()
    assert session.state["turn"] == 2
    assert session.design_budget().max_runtime_seconds is None
    assert service.contexts[0].timeout_seconds is None and service.contexts[0].max_output_tokens is None
    tables = [{"columns": [f"col{i}" for i in range(51)]}]*50
    assert session.overview(tables)["indices"] == [49]
    request = json.loads(service.contexts[-1].messages[1][1])
    assert request["tables"][49]["columns"][-1] == "col50" and "고객 수" in request["goal"]


@pytest.mark.parametrize("result", [

    TransportResult("completed", '{"direction":"확인","question":"목표?","strategy":"single","suggested":[0]}'),
    TransportResult("completed", '{"direction":"확인","question":"목표?","strategy":"join","suggested":[1,1]}'),
    TransportResult("completed", '{"direction":"확인","question":"목표?","strategy":"single","suggested":[3]}'),
    TransportResult("completed", "invalid"),
])
def test_unusable_review_never_merges_or_repeats(tmp_path, result):
    service = RecordingTransport([result])
    meta = dict(max_tokens=10000, max_seconds=50, message="상담시작")
    session = worker._Session(tmp_path, meta, service, {"tokens": 0})
    assert session.overview([{"columns": ["x"]}, {"columns": ["unrelated"]}]) is None
    assert len(service.contexts) == 1 and session.consultation_hint is None
    assert not (tmp_path / "input.csv").exists()


@pytest.mark.parametrize("contents,expected", [
    ("store,units\n03,4\n", "store,units\n01,2\n02,3\n03,4\n"),
    ("store,city\n01,A\n02,B\n", "store,units,city\n01,2,A\n02,3,B\n"),
])
def test_only_chosen_tables_can_be_combined_after_review(tmp_path, contents, expected):
    from harness.studio_desktop import prepare_upload

    paths = [tmp_path / f"part{i}.csv" for i in range(3)]
    for path, text in zip(paths, [contents, "store,units\n01,2\n02,3\n", "a,b\nsecret,4\n"]):
        path.write_text(text, encoding="utf8")
    source = dict(prepare_upload(paths, tmp_path), id="abc", files=[p.name for p in paths])
    profile, config = worker.prepare_choice(tmp_path, dict(desktop=True, source_profile=source),
                                            dict(indices=[1, 0], strategy="append" if "units" in contents else "join",
                                                 options={"mode": "static"}))
    assert config["split_mode"] == "kfold" and profile["files"] == ["part1.csv", "part0.csv"]
    assert (tmp_path / "input.csv").read_text(encoding="utf8") == expected


def test_ambiguous_single_test_name_needs_customer_confirmation_before_preview(tmp_path):
    meta = dict(max_tokens=10000, max_seconds=50, message="측정 결과를 비교해 주세요.",
                profile=dict(filename="measurement_test.csv", rows=103, columns=["amount", "reading"], dates=[], ids=[]))
    service = RecordingTransport([_preview(mode="static", origin="", settled="")])
    session = worker._Session(tmp_path, meta, service, {"tokens": 0, "turn": 0, "messages": []})
    atomic_json(tmp_path / "reply-1.json", {"text": "과거 기록"})
    session.select_tables()
    assert session.state["turn"] == 1 and session.state["messages"][-1]["text"] == "과거 기록"
    assert "평가" in session.state["messages"][-2]["text"]
    assert session.meta["config"]["split_mode"] == "kfold" and len(service.contexts) == 1
    assert "measurement_test" not in str(service.contexts)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("filename,reply", [
    ("measurement_test.csv", "아니요"), ("archive_test.csv", "과거 기록이 아닙니다"),
    ("test.csv", "과거 기록"), ("test_01.csv", "과거 기록"), ("sales_holdout_test.csv", "과거 기록"),
    ("submission_test.csv", "과거 기록"), ("private_predict_test.csv", "과거 기록"),
])
def test_prediction_or_evaluation_input_cannot_be_unlocked_by_a_role_guess(tmp_path, filename, reply):
    meta = dict(max_tokens=10000, max_seconds=50, message="시작", profile=dict(
        filename=filename, columns=["x", "y"], dates=[], ids=[]))
    service = RecordingTransport([])
    session = worker._Session(tmp_path, meta, service, {"tokens": 0, "turn": 0, "messages": []})
    atomic_json(tmp_path / "reply-1.json", {"text": reply})
    with pytest.raises(worker._Stopped, match="평가"):
        session.select_tables()
    assert not service.contexts and not (tmp_path / "run").exists()


@pytest.mark.parametrize("filename", ["test_random.csv", "sample_submission_123.csv", "holdout.csv"])
def test_ontology_cannot_mix_prediction_tables_into_training(tmp_path, filename):
    tables = [dict(columns=["x", "y"])] * 2
    meta = dict(max_tokens=10000, max_seconds=50, message="전부", source_profile={"files": ["train.csv", filename]})
    service = RecordingTransport([_preview(strategy="append", suggested=[1, 2], roles=["main", "part"])])
    session = worker._Session(tmp_path, meta, service, {"tokens": 0})
    assert session.overview(tables) is None
    assert filename not in str(service.contexts)


def test_bad_reference_keys_use_safe_main_after_one_repair(tmp_path):
    from harness.studio_desktop import prepare_upload

    paths = [tmp_path / f"part{i}.csv" for i in range(2)]
    paths[0].write_text("store,units\n1,10\n2,20\n", encoding="utf8")
    paths[1].write_text("store,area\n1,A\n1,B\n", encoding="utf8")
    source = dict(prepare_upload(paths, tmp_path), id="abc", files=[p.name for p in paths])
    meta = dict(source_profile=source, desktop=True, max_tokens=10000, max_seconds=50, message="매장별 판매량")
    plan = _preview(strategy="join", suggested=[1, 2], roles=["main", "lookup"], mode="static")
    service = RecordingTransport([plan, plan])
    session = worker._Session(tmp_path, meta, service, {"tokens": 0, "messages": []})
    session.select_tables()
    assert len(service.contexts) == 2 and session.meta["selected_indices"] == [0]
    # The native import canonicalizes CSV line endings before table selection.
    staged_main = tmp_path / "sources/0.csv"
    assert staged_main.read_text(encoding="utf8").splitlines() == ["store,units", "1,10", "2,20"]
    assert (tmp_path / "input.csv").read_bytes() == staged_main.read_bytes()
    assert "별도로" in session.state["messages"][-1]["text"]


@pytest.mark.parametrize("mode", [None, "team", "legacy"])
def test_studio_budget_accounts_for_retries_and_limits_design(tmp_path, mode):
    service = RecordingTransport([
        TransportResult("incomplete", input_tokens=90, output_tokens=15),
        TransportResult("completed", "{}", input_tokens=400, output_tokens=4),
    ])
    context = RoleContext((), "consultation", "ConsultationStep", "{}")
    meta = _project(tmp_path)
    if mode:
        meta["research_mode"] = mode
    session = worker._Session(tmp_path, meta, service, {"tokens": 0})
    session.send(context)
    budget = session.design_budget()
    assert budget.research_mode == (mode or "guided")
    assert budget.max_tokens == 395 and 0 < budget.max_runtime_seconds <= 100
    assert not budget.allow_library_install
    session.send(context)
    with pytest.raises(worker._Stopped, match="토큰"):
        session.send(context)
    assert len(service.contexts) == 2 and service.contexts[-1].max_output_tokens == 395


@pytest.mark.parametrize("choice", [None, False, True])
def test_worker_public_research_never_grants_library_installation(tmp_path, monkeypatch, choice):
    meta = _project(tmp_path)
    if choice is not None:
        atomic_json(tmp_path / "meta.json", {**meta, "public_research": choice})
    monkeypatch.setattr(worker, "_transport", lambda settings: RecordingTransport([]))
    received = {}

    def run_pipeline(**kwargs):
        received.update(kwargs)
        return {"status": "deploy_rule"}

    monkeypatch.setattr(worker, "run_pipeline", run_pipeline)
    assert worker.run(tmp_path, {}) == 0
    assert received["no_public_data"] is (choice is not True)
    assert received["llm_owned_research"] is True
    assert received["ontology_options"]["public_research"] is (choice is True)
    assert not received["design_budget"]().allow_library_install


def test_cancel_before_first_call(tmp_path, monkeypatch):
    _project(tmp_path)
    service = RecordingTransport([])
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    (tmp_path / "cancel").touch()
    assert worker.run(tmp_path, {}) == 0
    assert not service.contexts
    assert not (tmp_path / "run/08_report").exists()
    assert read_json(tmp_path / "state.json")["status"] == "cancelled"


@pytest.mark.parametrize("resource", ["token_budget_exhausted", "runtime_exhausted"])
def test_studio_early_budget_stop_leaves_an_unscored_report(tmp_path, monkeypatch, resource):
    from harness import studio

    meta = _project(tmp_path)
    if resource == "token_budget_exhausted":
        atomic_json(tmp_path / "meta.json", {**meta, "max_tokens": 67})
    now = [0]
    service = _research_service()
    send = service.send

    def first_question(context):
        if resource == "runtime_exhausted":
            now[0] += meta["max_seconds"]
        return send(context)

    monkeypatch.setattr(worker, "monotonic", lambda: now[0])
    monkeypatch.setattr(service, "send", first_question)
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    assert worker.run(tmp_path, {}) == 1 and len(service.contexts) == 1
    detail = studio._details(tmp_path)
    assert detail["report"] and not detail["can_predict"] and detail["status"] == "failed"
    assert detail["progress"]["status"] == resource
    assert detail["progress"]["holdout"]["status"] == "skipped"
    report = tmp_path / "run/08_report"
    data = read_json(report / "customer_report.json")
    assert data["recommendation_code"] == "research_budget_exhausted"
    assert data["holdout_scored"] is False and not data["comparisons"]
    assert not (report / "input_template.csv").exists()
    for extension in ("md", "html"):
        body = (report / f"customer_report.{extension}").read_text(encoding="utf-8")
        assert "멈춘 단계" in body and "상담" in body and "67개" in body
        assert "연구 예산" in body


def test_live_budget_refusal_is_not_a_billable_attempt(tmp_path):
    from harness.broker.transport import observe_attempts, send_attempt

    service = RecordingTransport([])
    service.live = True
    session = worker._Session(tmp_path, _project(tmp_path), service, {"tokens": 0})
    observed = []
    with observe_attempts(lambda *args: observed.append(args)), pytest.raises(worker._BudgetExhausted):
        send_attempt(session, RoleContext((("user", "x"*3000),), "consultation", "ConsultationStep", "{}"))
    assert not observed and not service.contexts and session.state["tokens"] == 0


def test_studio_eda_requests_finish_while_design_budget_remains(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "monotonic", lambda: 0)
    service = RecordingTransport([TransportResult("completed", "{}", input_tokens=65, output_tokens=15)])
    session = worker._Session(tmp_path, {**_project(tmp_path), "max_tokens": 300}, service, {"tokens": 0})
    assert session.eda_turns_left(12) == 12
    session.send(RoleContext((), "ontology_search_eda", "SearchEDATurn", "{}", is_recovery=True))
    assert session.eda_turns_left(11) == 1
    assert session.design_budget().reserve_finalization and session.design_budget().max_tokens == 220
    assert read_json(tmp_path / "state.json")["recoveries"] == 1


def test_codex_estimate_includes_observed_cli_overhead_before_next_request(tmp_path):
    service = RecordingTransport([TransportResult("completed", "{}", input_tokens=16_000, output_tokens=1500)])
    service.live = True
    meta = {**_project(tmp_path), "max_tokens": 30_000, "provider": "codex-cli"}
    session = worker._Session(tmp_path, meta, service, {"tokens": 0})
    context = RoleContext((("user", "x"*3000),), "ontology_search_eda", "SearchEDATurn", "{}")
    session.send(context)
    with pytest.raises(worker._BudgetExhausted):
        session.send(context)
    assert len(service.contexts) == 1 and session.state["tokens"] == 17_500


def test_automatic_tokens_keep_role_limits_and_time_budget(tmp_path, monkeypatch):
    now = [0.]
    monkeypatch.setattr(worker, "monotonic", lambda: now[0])
    service = RecordingTransport([TransportResult("completed", "{}", input_tokens=22_000, output_tokens=100)] * 2)
    service.live = True
    meta = {**_project(tmp_path), "max_tokens": None, "provider": "codex-cli"}
    session = worker._Session(tmp_path, meta, service, {"tokens": 999_000})
    session.send(RoleContext((), "ontology_preview", "OntologyOverview", "{}", max_output_tokens=1200))
    assert session.design_budget().max_tokens is None
    assert service.contexts[0].max_output_tokens == 1200
    session.send(RoleContext((), "ontology_search_eda", "SearchEDATurn", "{}"))
    assert service.contexts[1].max_output_tokens is None
    assert session.state["tokens"] == 1_043_200
    assert session.eda_turns_left(11) == 11
    now[0] = meta["max_seconds"]
    with pytest.raises(worker._BudgetExhausted, match="작업 시간"):
        session.design_budget()


def test_preview_does_not_force_unavailable_low_effort(tmp_path):
    service = RecordingTransport([_preview(), TransportResult("completed", "{}")])
    session = worker._Session(tmp_path, _project(tmp_path), service, {"tokens": 0}, allow_brief_effort=False)
    session.overview([{"columns": ["day"]}])
    session.send(RoleContext((), "consultation", "ConsultationStep", "{}"))
    assert all(c.reasoning_effort("high", cli=True) == "high" for c in service.contexts)
    assert session.run_spec()["brief_roles"] == []


def test_automatic_tokens_still_stop_on_missing_usage(tmp_path):
    service = RecordingTransport([TransportResult("completed", "{}")])
    service.live = True
    session = worker._Session(tmp_path, {**_project(tmp_path), "max_tokens": None}, service, {"tokens": 0})
    session.send(RoleContext((), "consultation", "ConsultationStep", "{}"))
    with pytest.raises(worker._Stopped, match="사용량"):
        session.remaining()


def test_studio_quota_error_is_actionable(tmp_path, monkeypatch):
    _project(tmp_path)
    service = RecordingTransport([TransportResult("quota_exceeded")])
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    assert worker.run(tmp_path, {}) == 1
    state = read_json(tmp_path / "state.json")
    assert "잔액" in state["error"] and len(service.contexts) == 1


def test_key_and_exception_details_never_reach_files(tmp_path, monkeypatch):
    _project(tmp_path)
    secret = "private-credential-not-in-artifacts"

    def fail(**kwargs):
        assert kwargs["service_client"].run_spec()["provider"] == "openai_responses"
        raise RuntimeError(secret)

    monkeypatch.setattr(worker, "run_pipeline", fail)
    assert worker.run(tmp_path, {"provider": "openai", "model": "sample", "key": secret}) == 1
    assert read_json(tmp_path / "state.json")["status"] == "failed"
    assert all(secret.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
