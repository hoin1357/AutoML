"""Local browser API contracts. No live model, OS credentials or spawned processes."""

import csv
import json
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from harness import studio, studio_connection, studio_worker
from test_step5_run_pipeline import _write_dataset, design_context
from test_studio_worker import _research_service


pytestmark = pytest.mark.local_contract
ORIGIN = "http://127.0.0.1:41911"
TEST_KEY = "private-test-credential"


def test_current_prediction_derives_month_end_weekday_before_comparing_to_history(tmp_path):
    from hashlib import sha256
    from harness.model_lab._referee_data import parse_recipe, prepare_frame
    from harness.studio_prediction import _observed_history

    source = tmp_path / "input.csv"
    source.write_text("t,y\n2024-01,8\n2024-02,12\n2024-03,3\n", encoding="utf-8")
    split = tmp_path / "run/05_splits"
    split.mkdir(parents=True)
    (split / "data_partition.json").write_text(json.dumps({"calendar_inputs": {"w": "iso_weekday"}}))
    recipe = parse_recipe(dict(
        task="regression", split_mode="chronological", origin_col="t", target_maturity_days=0,
        target_col="y", feature_cols=["w"], history_policy="rolling_observed",
        folds=[dict(train_end="2024-01-31", validation_start="2024-02-29", validation_end="2024-02-29")],
        holdout_start="2024-03-31", holdout_sha256=sha256(b"unused").hexdigest(),
    ))
    frozen = prepare_frame(b"w,t,y\n3,2024-01-31,8\n4,2024-02-29,12\n", recipe)
    observed = _observed_history(source, recipe, frozen)
    assert observed["w"].tolist() == [3, 4, 7]
    assert observed["t"].dt.day.tolist() == [31, 29, 31]


def test_month_end_settlement_is_shared_by_intake_folds_and_current_forecast(tmp_path):
    from harness._pipeline_partition import partition_dataset
    from harness.model_lab._referee_data import parse_recipe, prepare_frame
    from harness.service_ontology.prediction_review import daily_inputs
    from harness.studio_overview import OntologyOverview, prepare_choice
    from harness.studio_prediction import _observed_history

    review = OntologyOverview(direction="월말 확정", question="", strategy="single", suggested=[1],
                              roles=["main"], mode="time", origin="t", lag="month_end", group="", settled="", id="")
    profile = {"columns": ["t", "w", "y"], "rows": 4, "ids": [], "dates": ["t"]}
    _, plan = prepare_choice(tmp_path, {"profile": profile},
                             {"options": review.model_dump(), "indices": [0], "strategy": "single"})
    source = tmp_path / "data.csv"
    source.write_text("t,w,y\n2024-01-01,1,8\n2024-02-01,2,12\n2024-03-01,3,10\n2024-04-01,4,7\n")
    split = partition_dataset(source, tmp_path / "run", target="y", time_column="t",
                              holdout_start="2024-04-01", target_maturity_days=plan["target_maturity_days"])
    recipe = parse_recipe(dict(
        **plan, task="regression", target_col="y", feature_cols=["w"], history_policy="rolling_observed",
        folds=[dict(train_end="2024-02-29", validation_start="2024-03-01", validation_end="2024-03-31")],
        holdout_start=split.holdout_start, holdout_sha256=split.holdout_sha256,
    ))
    frozen = prepare_frame(split.development_path, recipe)
    assert frozen[recipe.target_on_col].dt.day.tolist() == [31, 29, 31]
    observed = _observed_history(source, recipe, frozen)
    assert observed[recipe.target_on_col].dt.day.tolist() == [31, 29, 31, 30]
    assert daily_inputs(recipe, observed) == {"w": "month"}
    import pandas as pd
    observed["t"] = pd.date_range("2024-01-01", periods=len(observed), tz="UTC")
    assert daily_inputs(recipe, observed) is None


def test_current_prediction_rederives_calendar_with_training_types_and_checks_history(tmp_path):
    from hashlib import sha256
    from harness.model_lab._referee_data import parse_recipe, prepare_frame
    from harness.studio_prediction import _observed_history

    source = tmp_path / "input.csv"
    source.write_text("t,y\n2025-01-01,8\n2025-01-02,12\n2025-01-03,3\n", encoding="utf-8")
    development = b"m,w,t,y\n1,3,2025-01-01,8\n1,4,2025-01-02,12\n"
    split = tmp_path / "run/05_splits"
    split.mkdir(parents=True)
    (split / "data_partition.json").write_text(json.dumps({"calendar_inputs": {"w": "iso_weekday", "m": "month"}}))
    recipe = parse_recipe(dict(
        task="regression", split_mode="chronological", origin_col="t", target_maturity_days=0,
        target_col="y", feature_cols=["w", "m"], history_policy="rolling_observed",
        folds=[dict(train_end="2025-01-01", validation_start="2025-01-02", validation_end="2025-01-02")],
        holdout_start="2025-01-03", holdout_sha256=sha256(b"unused").hexdigest(),
    ))
    frozen = prepare_frame(development, recipe)
    assert _observed_history(source, recipe, frozen)["w"].tolist() == [3, 4, 5]
    source.write_text(source.read_text().replace(",12", ",15"), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the frozen"):
        _observed_history(source, recipe, frozen)


def test_forecast_period_requires_consistent_observed_spacing():
    import pandas as pd
    from harness.service_ontology.prediction_review import next_observation, observation_interval

    days = pd.Series(pd.to_datetime(["2024-01-15", "2024-02-15", "2024-03-15", "2024-04-15"]))
    interval = observation_interval(days)
    assert next_observation(days.iloc[-1], interval) == pd.Timestamp("2024-05-15")
    assert observation_interval(days.drop(index=1)) is None
    assert observation_interval(days.iloc[:2]) is None
    weekly = pd.Series(pd.date_range("2024-12-23", periods=4, freq="7D"))
    assert next_observation(weekly.iloc[-1], observation_interval(weekly)) == pd.Timestamp("2025-01-20")


@pytest.fixture
def browser(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(studio_connection, "verify_openai", lambda *args, **kw: {"status": "VERIFIED_MODEL_ACCESS"})
    app = studio.create_app(tmp_path / "projects", ORIGIN, "launch-code", root=tmp_path)
    with TestClient(app, base_url=ORIGIN) as client:
        yield client


def _unlock(client):
    client.headers.update({"X-Studio": "1"})
    response = client.post("/api/session", headers={"X-Launch": "launch-code"})
    assert response.status_code == 200 and "httponly" in response.headers["set-cookie"].lower()


def test_chat_chart_only_projects_development_missing_rates(tmp_path):
    studio._save(tmp_path / "meta.json", {})
    path = tmp_path / "run/01_profile/source_profile.json"
    path.parent.mkdir(parents=True)
    assert studio._details(tmp_path)["coverage"] is None
    table = {"table_id": "input", "rows": 20, "columns": [
        {"name": "day", "missing_rate": 0, "column_profile": {"sample": "private"}},
        {"name": "offer", "missing_rate": 0.25}, {"name": "cost", "missing_rate": 1},
    ]}
    studio._save(path, {"tables": [table], "raw": "private"})
    assert studio._details(tmp_path)["coverage"] == {
        "rows": 20, "columns": 3, "missing": [{"name": "cost", "rate": 1}, {"name": "offer", "rate": 0.25}]}
    invalid = dict(table, columns=[{"name": "x", "missing_rate": 2}])
    for i, changed in enumerate((dict(table, table_id="holdout"), invalid)):
        studio._save(path, {"tables": [changed]})
        os.utime(path, (1000 + i, 1000 + i))
        assert studio._details(tmp_path)["coverage"] is None


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_upload_progress_before_and_after_saving(browser, monkeypatch, suffix):
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    from threading import Event
    from harness import studio_data

    key = "a" * 32
    query = "/api/progress/" + key
    upload = "/api/upload?progress=" + key
    assert browser.get(query).status_code == 401
    _unlock(browser)
    assert browser.get(query).json() == {"percent": 0}
    if suffix == "xlsx":
        from openpyxl import Workbook
        book = Workbook(write_only=True)
        sheet = book.create_sheet()
        sheet.append(["id", "value"])
        for index in range(4096):
            sheet.append([index, index * 31])
        buf = BytesIO()
        book.save(buf)
        data = buf.getvalue()
    else:
        data = b"id,value\n" + b"1,20\n" * 4096

    halfway, resume = Event(), Event()
    validate = studio_data._validated_rows

    def pause(rows):
        for index, row in enumerate(validate(rows)):
            if index == 1200:
                halfway.set()
                assert resume.wait(10)
            yield row

    monkeypatch.setattr(studio_data, "_validated_rows", pause)
    files = {"file": ("private." + suffix, data)}
    with ThreadPoolExecutor(1) as pool:
        request = pool.submit(browser.post, upload, files=files)
        try:
            assert halfway.wait(10)
            result = browser.get(query).json()
            assert set(result) == {"percent"} and 0 < result["percent"] < 99
            assert browser.get("/api/progress/" + "b" * 32).json() == {"percent": 0}
            assert browser.post(upload, files=files).status_code == 409
        finally:
            resume.set()
        assert request.result().json()["rows"] == 4096
    assert browser.get(query).json() == {"percent": 100}


def test_failed_upload_progress_is_cleared(browser):
    _unlock(browser)
    key = "f" * 32
    query = "/api/progress/" + key
    upload = "/api/upload?progress=" + key
    files = [("file", ("ok.csv", b"id,name\n1,ok")), ("file", ("bad.csv", b"a,b\n1"))]
    assert browser.post("/api/upload?progress=invalid", files=files[:1]).status_code == 400
    assert browser.post(upload, files=files).status_code == 400
    assert browser.get(query).json() == {"percent": 0}
    assert browser.post(upload, files=files[:1]).is_success
    assert browser.get(query).json() == {"percent": 100}


def test_session_and_local_request_boundaries(browser):
    assert browser.get("/api/settings").status_code == 401
    assert browser.post("/api/session", headers={"X-Studio": "1", "X-Launch": "wrong"}).status_code == 403
    assert browser.post("/api/session", headers={"X-Launch": "launch-code"}).status_code == 400
    _unlock(browser)
    assert browser.get("/api/projects").json() == []
    for headers in ({"Origin": "https://example.org"}, {"host": "example.org"}, {"sec-fetch-site": "cross-site"}):
        assert browser.get("/api/projects", headers=headers).status_code == 403
    invalid = browser.post("/api/settings", json={"model": "bad name", "provider": "openai", "key": TEST_KEY})
    assert invalid.status_code == 422 and TEST_KEY not in invalid.text
    assert browser.get("/api/projects/unknown").status_code == 404
    assert browser.post("/api/upload", files={"file": ("broken.txt", b"one,two")}).status_code == 400


def test_report_pdf_requires_studio_preparation_and_reuses_current_copy(browser, tmp_path, monkeypatch):
    from harness.reporting import customer_report

    folder = tmp_path / "projects" / ("d" * 32)
    directory = folder / "run/08_report"
    directory.mkdir(parents=True)
    studio._save(folder / "meta.json", {})
    studio._save(folder / "state.json", {"status": "completed"})
    url = "/api/projects/" + folder.name
    assert browser.post(url + "/pdf", headers={"X-Studio": "1"}).status_code == 401
    _unlock(browser)
    assert browser.post(url + "/pdf").status_code == 404
    source = directory / "customer_report.html"
    source.write_text("<html>report</html>", encoding="utf-8")
    assert browser.get(url + "/files/pdf").status_code == 404
    assert browser.get(url + "/files/input_template.csv").status_code == 404
    monkeypatch.setattr(customer_report, "find_pdf_browser", lambda *args: None)
    response = browser.post(url + "/pdf")
    assert response.status_code == 503 and "HTML" in response.json()["detail"]
    assert browser.get(url + "/files/report").is_success
    calls = []

    def export(html, target):
        assert html == source
        calls.append(target)
        target.write_bytes(b"%PDF-example")

    monkeypatch.setattr(customer_report, "export_customer_report_pdf", export)
    assert browser.post(url + "/pdf").is_success
    response = browser.get(url + "/files/pdf")
    assert response.content == b"%PDF-example"
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("attachment")
    assert browser.post(url + "/pdf").is_success
    assert calls == [directory / "customer_report.pdf"]
    os.utime(calls[0], (1, 1))
    assert browser.post(url + "/pdf").is_success and len(calls) == 2


def test_studio_demo_uses_the_bundled_dataset_without_rewriting_the_schema(browser, tmp_path):
    _unlock(browser)
    example = tmp_path / "benchmarks/studio_example.csv"
    example.parent.mkdir()
    data = "code,measurement\nA,12\nB,23\n"
    example.write_text(data, encoding="utf-8")
    profile = browser.post("/api/upload?demo=true").json()
    assert profile["columns"] == ["code", "measurement"] and profile["rows"] == 2
    draft = tmp_path / "projects/.drafts" / profile["id"] / "input.csv"
    assert draft.read_text(encoding="utf-8") == example.read_text(encoding="utf-8") == data


def test_folder_upload_creates_one_draft_with_all_parts(browser, tmp_path):
    _unlock(browser)
    files = [("file", ("../jan/sales.csv", b"id,sales\n01,15\n")),
             ("file", ("feb/sales.csv", b"sales,id\n25,02\n"))]
    profile = browser.post("/api/upload", files=files).json()
    assert profile["files"] == ["sales.csv", "sales.csv"]
    assert profile["rows"] == 2 and profile["columns"] == []
    assert [table["columns"] for table in profile["tables"]] == [["id", "sales"], ["sales", "id"]]
    assert [table["ids"] for table in profile["tables"]] == [["id"], ["id"]]
    drafts = tmp_path / "projects" / ".drafts"
    draft = drafts / profile["id"]
    assert list(drafts.iterdir()) == [draft]
    assert sorted(p.name for p in draft.iterdir()) == ["profile.json", "sources"]
    paths = [draft / "sources" / f"{i}.csv" for i in range(2)]
    assert [p.read_text(encoding="utf8").splitlines() for p in paths] == [
        ["id,sales", "01,15"], ["sales,id", "25,02"]]
    studio.desktop.prepare_selected(paths, tmp_path, desktop=False)
    assert (tmp_path / "input.csv").read_text(encoding="utf8").splitlines() == ["id,sales", "01,15", "02,25"]
    assert browser.post("/api/discard/" + profile["id"]).is_success
    assert not list(drafts.iterdir())


def test_folder_upload_checks_all_files_and_cleans_failed_attempts(browser, tmp_path):
    _unlock(browser)
    base = ("file", ("train.csv", b"store,sales\nA,10\nA,20\n"))
    for extra in [("invalid.txt", b"abc"), ("empty.xlsx", b""),
                  ("store.csv", b"store,city\nA,NY\nA\n")]:
        response = browser.post("/api/upload", files=[base, ("file", extra)])
        assert response.status_code == 400
        assert not list((tmp_path / "projects" / ".drafts").iterdir())
    profile = browser.post("/api/upload", files=[base, ("file", ("store.csv", b"store,city\nA,NY\n"))]).json()
    assert profile["rows"] == 3 and profile["columns"] == []
    assert profile["files"] == ["train.csv", "store.csv"]
    sources = tmp_path / "projects" / ".drafts" / profile["id"] / "sources"
    combined = studio.desktop.prepare_selected([sources / "0.csv", sources / "1.csv"], tmp_path, desktop=False)
    assert combined["rows"] == 2 and combined["columns"] == ["store", "sales", "city"]


def test_web_table_choice_handles_normalized_parquet_with_browser_limits(browser, tmp_path, monkeypatch):
    _unlock(browser)
    monkeypatch.setattr(studio.desktop, "plan_resources", lambda *a, **kw: SimpleNamespace(use_disk=True))
    files = [("file", ("first.csv", b"id,qty\n012,8\n")), ("file", ("second.csv", b"qty,id\n3,006\n"))]
    profile = browser.post("/api/upload", files=files).json()
    assert all(t["storage"] == "parquet" for t in profile["tables"])
    sources = tmp_path / "projects" / ".drafts" / profile["id"] / "sources"
    paths = [sources / "0.parquet", sources / "1.parquet"]
    monkeypatch.setattr(studio.desktop, "plan_resources", lambda *a, **kw: SimpleNamespace(use_disk=False))
    assert studio.desktop.prepare_selected(paths, tmp_path, desktop=False)["rows"] == 2
    assert (tmp_path / "input.csv").read_text(encoding="utf8").splitlines() == ["id,qty", "012,8", "006,3"]
    monkeypatch.setattr("harness.studio_data._MAX_BYTES", 10)
    with pytest.raises(ValueError, match="70MB"):
        studio.desktop.prepare_selected(paths, tmp_path, desktop=False)


def test_independent_tables_need_consent_then_text_only(browser, tmp_path, monkeypatch):
    _unlock(browser)
    files = [("file", ("transactions.csv", b"date,qty\n2026-01-01,2\n")),
             ("file", ("sales.csv", b"store,sales\nA,10\nA,20\n")),
             ("file", ("demand.csv", b"week,orders\n1,12\n2,13\n"))]
    bundle = browser.post("/api/upload", files=files).json()
    assert [t["rows"] for t in bundle["tables"]] == [1, 2, 2]
    assert bundle["tables"][0]["dates"] == ["date"]
    body = dict(draft=bundle["id"], name="매출", message="상담시작",
                max_seconds=600, max_tokens=200_000, consent=False)
    browser.post("/api/settings", json={"provider": "openai", "model": "test", "key": TEST_KEY})
    monkeypatch.setattr(studio, "_launch", lambda *args: SimpleNamespace(pid=os.getpid(), poll=lambda: None))
    assert browser.post("/api/projects", json=body).status_code == 400
    project = browser.post("/api/projects", json={**body, "consent": True}).json()
    assert project["source_profile"] == project["profile"] == bundle and project["config"] == {}
    assert not project["desktop"]
    folder = tmp_path / "projects" / bundle["id"]
    assert not (folder / "input.csv").exists()
    assert not (folder.parent / ".drafts" / bundle["id"]).exists()
    url = "/api/projects/" + bundle["id"]
    studio._save(folder / "state.json", {"status": "waiting", "turn": 1})
    answer = {"turn": 1, "text": "주문량을 보고 싶어요."}
    for invalid in ({"indices": [2, 1]}, {"options": {"mode": "static"}}, {"text": ""}):
        assert browser.post(url + "/reply", json={**answer, **invalid}).status_code == 422
    assert browser.post(url + "/reply", json={**answer, "text": " "}).status_code == 409
    assert browser.post(url + "/reply", json=answer).is_success
    assert browser.post(url + "/reply", json=answer).status_code == 409
    assert studio.read_json(folder / "reply-1.json") == {"text": answer["text"]}
    studio._save(folder / "meta.json", {**studio.read_json(folder / "meta.json"), "profile": bundle["tables"][2]})
    studio._save(folder / "state.json", {"status": "failed"})
    retry = browser.post(url + "/retry").json()
    assert retry["id"] != bundle["id"] and {**retry, "id": bundle["id"]} == bundle
    draft = folder.parent / ".drafts" / retry["id"]
    for index in range(3):
        name = f"sources/{index}.csv"
        assert (draft / name).read_bytes() == (folder / name).read_bytes()
    os.utime(draft / "profile.json", (1, 1))
    studio.create_app(folder.parent, ORIGIN, "new-token", root=tmp_path)
    assert not draft.exists() and (folder / "sources/0.csv").is_file()


@pytest.fixture
def prepared(browser, tmp_path, monkeypatch, request):
    _unlock(browser)
    launched = []

    def capture(folder, settings):
        launched.append((folder, settings))
        return SimpleNamespace(pid=os.getpid(), poll=lambda: None)

    monkeypatch.setattr(studio, "_launch", capture)
    monkeypatch.setattr(studio, "_stop", lambda folder: None)
    path = tmp_path / "events.csv"
    _write_dataset(path, model=False, outcome_delay=2)
    storage = getattr(request, "param", "csv")
    if storage == "parquet":
        monkeypatch.setattr(studio.desktop, "plan_resources", lambda *a, **kw: SimpleNamespace(use_disk=True))
    profile = browser.post("/api/upload", files={"file": ("업무.csv", path.read_bytes())}).json()
    assert profile["rows"] == 80 and "day" in profile["dates"]
    assert profile.get("storage", "csv") == storage and "large" not in profile
    body = dict(draft=profile["id"], name="처리량", message="점검할 대기열을 정하고 싶어요.",
                consent=True,
                max_seconds=600, max_tokens=200_000)
    assert browser.post("/api/projects", json=body).status_code == 400
    response = browser.post("/api/settings", json={"provider": "openai", "model": "test", "key": TEST_KEY})
    assert response.json()["ready"] and TEST_KEY not in response.text
    return body, launched


@pytest.mark.parametrize("prepared", ["csv", "parquet"], indirect=True)
def test_resume_failed_consultation_keeps_exact_replies_and_usage(browser, prepared, tmp_path, monkeypatch):
    from harness.broker import TransportResult

    body, launched = prepared
    url = "/api/projects/" + browser.post("/api/projects", json=body).json()["id"]
    folder, settings = launched[0]
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    service = _research_service("2025-03-06", preview=True)
    send = service.send
    rejected = []

    def interrupt(context):
        if len(service.contexts) == 2 and len(rejected) < 4:
            rejected.append(context.role)
            return TransportResult("completed", "{}", input_tokens=7, output_tokens=3)
        return send(context)

    monkeypatch.setattr(service, "send", interrupt)
    monkeypatch.setattr(studio_worker, "_transport", lambda settings: service)
    waits = []

    def respond(_):
        job = browser.get(url).json()
        waits.append((job["turn"], job["offer"]))
        answer = "수락" if job["offer"] else "아침 7시에 최대 3건을 점검합니다."
        assert browser.post(url + "/reply", json={"turn": job["turn"], "text": answer}).is_success

    monkeypatch.setattr(studio_worker, "sleep", respond)
    assert studio_worker.run(folder, settings) == 1
    failed = browser.get(url).json()
    assert failed["can_resume"] and failed["tokens"] == 30 + 67 + 40
    # The fake launcher uses our own PID. Simulate the terminated worker.
    studio._save(folder / "worker.json", {})
    transcript = folder / "run/02_consultation/transcript.json"
    original = studio.read_json(transcript)
    studio._save(transcript, original[:-1] + [{**original[-1], "text": "수락"}])
    assert browser.post(url + "/resume", json={}).status_code == 409
    studio._save(transcript, original)
    resumed = browser.post(url + "/resume", json={}).json()
    assert resumed["id"] == failed["id"] and resumed["status"] == "running"
    assert resumed["messages"] == failed["messages"] and resumed["tokens"] == failed["tokens"]
    assert browser.post(url + "/resume", json={}).status_code == 409
    assert len(launched) == 2
    _, settings = launched[-1]
    assert studio_worker.run(folder, settings, prior_intake=settings.pop("prior_intake")) == 0
    assert waits == [(1, False), (2, True)]
    assert studio.read_json(transcript)[:len(original)] == original
    assert len(list(folder.glob("interrupted-*/studio_state.json"))) == 1
    final = browser.get(url).json()
    assert not final["can_resume"] and final["status"] == "completed"
    usage = studio.read_json(folder / "run/pipeline_summary.json")["llm_usage"]["total"]
    assert final["tokens"] == usage["known_tokens"] == 30 + 7 * 67 + 40
    assert usage["calls"] == 12
    assert browser.post(url + "/resume", json={}).status_code == 409


@pytest.mark.parametrize("interrupt", [False, True, "unregistered", "registered", "crash", "automatic", "memory"])
def test_old_data_stop_resumes_with_checked_approval_without_repeating_interview(
        browser, prepared, tmp_path, monkeypatch, interrupt):
    from harness.broker import TransportResult

    body, launched = prepared
    url = "/api/projects/" + browser.post("/api/projects", json=body).json()["id"]
    folder, settings = launched[0]
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    service = _research_service("2025-03-06", preview=True)
    monkeypatch.setattr(studio_worker, "_transport", lambda settings: service)
    send = service.send
    waits = []

    def respond(_):
        job = browser.get(url).json()
        waits.append(job["turn"])
        answer = "수락" if job["offer"] else "아침 7시에 최대 3건을 점검합니다."
        assert browser.post(url + "/reply", json={"turn": job["turn"], "text": answer}).is_success

    def missing(context):
        if context.role == "ontology":
            return TransportResult("completed", json.dumps({"action": "request_clarification", "payload": {
                "entities": [], "relationships": [], "open_questions": ["키 고유성 확인 필요"]}}),
                input_tokens=50, output_tokens=7)
        return send(context)

    monkeypatch.setattr(studio_worker, "sleep", respond)
    monkeypatch.setattr(service, "send", missing)
    assert studio_worker.run(folder, settings) == 0
    studio._save(folder / "worker.json", {})
    run = folder / "run"
    assert not browser.get(url).json()["can_resume"]  # A reviewed stop is final.
    (run / "03_ontology/before_review.json").rename(tmp_path / "initial-review.json")
    stopped = browser.get(url).json()
    assert stopped["can_resume"] and stopped["progress"]["status"] == "blocked_needs_data"
    assert not stopped["can_skip_comparisons"]
    assert browser.post(url + "/resume?skip_remaining_comparisons=true", json={}).status_code == 409
    signed = run / "02_consultation/design_agreement.json"
    original = studio.read_json(signed)
    studio._save(signed, {**original, "transcript": original["transcript"][:-1]})
    assert browser.post(url + "/resume", json={}).status_code == 409
    studio._save(signed, original)
    monkeypatch.setattr(service, "send", send)
    restarted = browser.post(url + "/resume", json={}).json()
    assert restarted["status"] == "running" and restarted["tokens"] == stopped["tokens"]
    _, settings = launched[-1]
    if interrupt:
        # Interrupt the worker at model design, before any confirmation can be requested.
        import itertools
        service._responses, replay = itertools.tee(service._responses)

        def stop_at_design(context):
            if context.role == "model_design":
                if interrupt == "memory":
                    class AllocationError(MemoryError):
                        pass
                    raise AllocationError
                raise SystemExit
            return send(context)

        monkeypatch.setattr(service, "send", stop_at_design)
        if interrupt == "unregistered":
            # Older imports only checked the ledger before exploratory calls.
            from harness.model_lab import referee
            monkeypatch.setattr(referee, "register_search_recipe", referee.check_registered_recipe)
        if interrupt == "memory":
            assert studio_worker.run(folder, settings, prior_intake=settings.pop("prior_intake")) == 1
        else:
            with pytest.raises(SystemExit):
                studio_worker.run(folder, settings, prior_intake=settings.pop("prior_intake"))
        crashed = interrupt in ("crash", "automatic", "memory")
        if not crashed:
            assert browser.post(url + "/cancel", json={}).is_success
        studio._save(folder / "worker.json", {})
        resume_saved = crashed or interrupt is True
        if resume_saved:
            # Even a cancelled job can restore the registered plan after explicit resume.
            for _ in range(4):  # The revalidated Search receipt already covers the two EDA turns.
                next(replay)
        if interrupt == "registered":
            # A failed rerun can have a different plan from the one actually
            # registered. Only the original approved design may be restored.
            import shutil
            from harness.model_lab import referee
            splits = run / "05_splits"
            referee.prepare_search_development(splits / "recipe.json", splits / "development_indexed.csv")
            locked = studio.read_json(splits / "recipe.json")
            archive = folder / "interrupted-registered"
            for stage in ("02_consultation", "03_ontology", "05_splits"):
                shutil.copytree(run / stage, archive / stage)
            studio._save(splits / "recipe.json", {**locked, "contract_id": "different"})
            assert browser.post(url + "/resume", json={}).status_code == 409
            archive.rename(folder / ("interrupted-" + "a" * 32))
            # Ontology and split design already have registered decisions.
            next(replay)
            next(replay)
        job = browser.get(url).json()
        assert job["status"] == ("failed" if crashed else "cancelled")
        assert job["can_resume"] and job["resume_research"] and job["resume_design"] is resume_saved
        journal = run / "07_design_run/orchestration_state.json"
        saved = studio.read_json(journal)
        studio._save(journal, {**saved, "confirmation": {"status": "reserved"}})
        assert browser.post(url + "/resume", json={}).status_code == 409
        studio._save(journal, saved)
        with monkeypatch.context() as patch:
            def unavailable(*args):
                raise OSError("Cannot launch worker")
            patch.setattr(studio, "_launch", unavailable)
            assert browser.post(url + "/resume", json={}).status_code == 409
            assert (folder / "cancel").exists() != crashed and studio.read_json(journal) == saved
        monkeypatch.setattr(service, "send", send)
        service._responses = replay
        if interrupt in ("automatic", "memory"):
            raw = studio.read_json(folder / "state.json")
            studio._save(folder / "state.json", {**raw, "llm_in_flight": True})
            with pytest.raises(ValueError):
                studio._resume_project(folder, settings, automatic=True)
            studio._save(folder / "state.json", raw)
            studio._resume_project(folder, settings, automatic=True)
            resumed = browser.get(url).json()
            assert resumed["worker_recoveries"] == [
                dict(stage="design_run", completed=0, reason="memory" if interrupt == "memory" else "worker_exit")]
            assert resumed["waited_seconds"] == raw["waited_seconds"]
        else:
            resumed = browser.post(url + "/resume", json={}).json()
        assert resumed["tokens"] == job["tokens"] == stopped["tokens"] + 4 * 67
        assert not (folder / "cancel").exists() and not journal.exists()
        assert len(list(folder.glob("interrupted-*/cancel"))) == int(not crashed)
        _, settings = launched[-1]
    assert studio_worker.run(folder, settings, prior_intake=settings.pop("prior_intake")) == 0
    final = browser.get(url).json()
    assert waits == [1, 2] and final["messages"] == stopped["messages"]
    assert studio.read_json(signed) == original and final["can_predict"] and not final["can_resume"]
    new_calls = 7 if interrupt == "registered" else 9 if interrupt == "unregistered" else 5
    if interrupt is True or interrupt in ("crash", "automatic", "memory"):
        stages = studio.read_json(run / "pipeline_summary.json")["stages"]
        assert stages["search_eda"]["restored"] and stages["design_run"]["resumed"]
    assert final["tokens"] == stopped["tokens"] + new_calls * 67
    if interrupt == "registered":
        assert studio.read_json(splits / "recipe.json") == locked
        assert studio.read_json(run / "pipeline_summary.json")["stages"]["design_splits"]["registration_reused"]
    usage = studio.read_json(run / "pipeline_summary.json")["llm_usage"]
    assert usage["total"]["known_tokens"] == final["tokens"]
    if interrupt:
        assert usage["previous_runs"]["known_tokens"] == job["tokens"]
    review = studio.read_json(run / "03_ontology/development_checks.json")
    assert review["tables"][0]["unique_non_null_key"] and review["prior_concerns"] == ["키 고유성 확인 필요"]
    assert len(list(folder.glob("interrupted-*/08_report/customer_report.html"))) == 1 + int(interrupt == "memory")


@pytest.mark.parametrize("prepared", ["csv", "parquet"], indirect=True)
def test_local_flow_through_approved_report_and_repeat_prediction(browser, prepared, tmp_path, monkeypatch):
    body, launched = prepared
    body["max_tokens"] = None
    body["max_seconds"] = None
    assert browser.post("/api/projects", json={**body, "consent": False}).status_code == 400
    assert browser.post("/api/projects", json={**body, "options": {}}).status_code == 400
    assert launched == []
    project = browser.post("/api/projects", json=body).json()
    assert project["research_mode"] == "guided" and project["max_tokens"] is project["max_seconds"] is None
    url = "/api/projects/" + project["id"]
    folder, settings = launched[0]
    assert "large" not in project and (folder / studio.desktop.input_name(project["profile"])).is_file()
    assert settings["key"] == TEST_KEY and TEST_KEY not in (folder / "meta.json").read_text(encoding="utf-8")
    assert browser.post("/api/projects", json=body).status_code == 404
    assert browser.get(url + "/files/report").status_code == 404
    rows = {"file": ("예측.csv", b"day,known_on,count\n2025-05-01,2025-05-01,3\n")}
    assert browser.post(url + "/predict", files=rows).status_code == 409

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    service = _research_service("2025-03-06", preview=True)  # Final 20% of the 80-day example.
    monkeypatch.setattr(studio_worker, "_transport", lambda settings: service)
    turns = []

    def respond(_):
        state = browser.get(url).json()
        turns.append((state["turn"], state["offer"]))
        answer = {"turn": state["turn"], "text": "수락" if state["offer"] else "아침 7시에 최대 3건을 점검합니다."}
        assert browser.post(url + "/reply", json=answer).is_success
        assert browser.post(url + "/reply", json=answer).status_code == 409

    monkeypatch.setattr(studio_worker, "sleep", respond)
    assert studio_worker.run(folder, settings) == 0
    assert turns == [(1, False), (2, True)]
    detail = browser.get(url).json()
    assert detail["report"] and detail["can_predict"]
    assert detail["progress"]["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert browser.get(url + "/events").text.startswith("data: ")
    assert browser.get("/api/projects").json()[0]["status"] == "completed"
    assert browser.get(url + "/files/report").headers["content-disposition"].startswith("attachment")
    assert browser.get(url + "/files/report?inline=true").headers["content-type"].startswith("text/html")
    assert browser.get(url + "/files/markdown").is_success
    assert browser.get(url + "/files/template").content.decode("utf-8-sig").strip() == "day,known_on,count"
    assert browser.get(url + "/files/input_template.csv").content == browser.get(url + "/files/template").content
    assert browser.get(url + "/files/input").status_code == 404
    assert TEST_KEY not in json.dumps(detail)

    assert browser.post("/api/clear").is_success
    assert browser.post(url + "/predict", files={"file": ("wrong.csv", b"a,b\n1,2\n")}).status_code == 400
    result = browser.post(url + "/predict", files=rows).json()
    assert result["rows"] == 1 and browser.get(url).json()["predictions"][0]["id"] == result["id"]
    output = browser.get(url + "/files/" + result["id"])
    assert float(next(csv.DictReader(output.text.splitlines()))["prediction"]) == 10
    assert len(service.contexts) == 8


def test_studio_defaults_to_no_caps_and_rejects_invalid_explicit_caps(browser, prepared):
    body, launched = prepared
    for limit in (0, 9999, 2**53):
        assert browser.post("/api/projects", json={**body, "max_tokens": limit}).status_code == 422
    for limit in (0, 59, 2**53):
        assert browser.post("/api/projects", json={**body, "max_seconds": limit}).status_code == 422
    assert not launched
    del body["max_tokens"]
    del body["max_seconds"]
    project = browser.post("/api/projects", json=body).json()
    assert project["max_tokens"] is None and project["max_seconds"] is None
    assert studio.read_json(launched[0][0] / "meta.json")["max_tokens"] is None


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
def test_reference_prediction_uses_review_and_latest_history_without_rescoring(
    browser, tmp_path, monkeypatch, existing, irregular,
):
    from datetime import date
    from hashlib import sha256
    from harness import pipeline
    from harness.broker import TransportResult
    from harness.model_lab import referee
    from harness.reporting.customer_report import CustomerFeedbackReport
    from harness.studio_parquet import prepare_parquet
    from test_ontology_search_eda import RecordingTransport

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    _unlock(browser)
    browser.post("/api/settings", json={"provider": "openai", "model": "test", "key": TEST_KEY})
    folder = tmp_path / "projects" / ("a" * 32)
    root = folder / "run"
    root.mkdir(parents=True)
    url = "/api/projects/" + folder.name
    development, sealed, source = tmp_path / "dev.csv", tmp_path / "sealed.csv", folder / "input.csv"
    header = "series,day,weekday,kind,y\n"
    rows = [f"00{k},2025-01-{day:02},{date(2025, 1, day).isoweekday()},private{k},{day + k*100}\n"
            for day in range(1, 21) for k in (1, 2)]
    for path, subset in [(development, rows[:32]), (sealed, rows[32:]), (source, rows)]:
        if irregular:
            subset = [row for row in subset if "2025-01-04" not in row]
        path.write_text(header + "".join(subset), encoding="utf-8")
    if existing:
        prepare_parquet([source], folder / "input.parquet")
    recipe = dict(task="regression", split_mode="chronological", origin_col="day", group_col="series",
                  column_types={"series": "identifier", "kind": "text"}, target_maturity_days=0,
                  target_col="y", feature_cols=["weekday", "kind"], history_policy="rolling_observed",
                  temporal_rule_baselines={"last": {"operation": "lag", "periods": 1}},
                  folds=[dict(train_end="2025-01-07", validation_start="2025-01-08", validation_end="2025-01-10"),
                         dict(train_end="2025-01-11", validation_start="2025-01-12", validation_end="2025-01-16")],
                  holdout_start="2025-01-17", holdout_sha256=sha256(sealed.read_bytes()).hexdigest())
    directory = root / "07_design_run/rule_evaluation"
    rule = referee.evaluate_search_rules(recipe, development)
    referee.freeze_search_rule(recipe, development, directory, expected_recommendation=rule)
    receipt = referee.freeze_and_evaluate_holdout(directory, sealed, approve_rule=True)
    sealed.unlink()
    original = (directory / "holdout.json").read_bytes()
    conditions = ["마감 시각을 확인하세요."]
    summary = dict(llm_usage={"total": pipeline._empty_usage(), "by_schema": {}}, stages={}, status="running",
                   holdout={k: receipt[k] for k in ("status", "deployment_recommendation", "official_gate_results")},
                   pre_holdout_recommendation="deploy_rule", deployment_conditions=conditions, deployment_recommendation=None)
    report = CustomerFeedbackReport(
        report_title="일별 예상", service_name="테스트", recommendation_code="pending_operations",
        decision_overview={"prediction_horizon": "다음 날", "objective_explanation": "하루 단위의 절대 오차"},
        recommendation_headline="확인 필요", official_model_name="규칙", strongest_rule_name="전날",
        primary_metric_name="평균 절대 오차", lower_is_better=True, evaluation_window_summary="마지막 기간",
        timestamp_notice="확인 필요", pre_holdout_recommendation="deploy_rule", holdout_scored=True,
        deployment_conditions=conditions)
    reply = dict(mode="new_rows" if irregular else "next_day", reason="고정된 속성이 유지된다고 가정해 다음 날을 예측합니다.")
    transport = RecordingTransport([TransportResult("completed", json.dumps(reply), input_tokens=37, output_tokens=8)])
    transport.live = True
    monkeypatch.setattr(studio_worker, "_transport", lambda settings: transport)
    studio._save(folder / "meta.json", dict(provider="openai", model="test", message="다음 날", max_tokens=None,
                  max_seconds=None, profile={"storage": "parquet" if existing else "csv"}))
    pipeline._finish_pipeline(root, summary, "pending_operations", lambda: report, False,
                              service_client=None if existing else transport)
    studio._save(folder / "state.json", dict(status="completed", tokens=0 if existing else 45))
    if existing:
        assert browser.get(url).json()["can_review_prediction"]
        assert browser.post(url + "/predict-current").status_code == 409
        assert browser.post(url + "/review-prediction").is_success
    assert browser.post(url + "/review-prediction").status_code == 409
    job = browser.get(url).json()
    assert job["can_forecast"] is (not irregular)
    assert job["can_predict"] and job["reference_only"] and job["tokens"] == 45
    assert "참고용 예측 가능" in browser.get(url + "/files/report").text
    assert "마감 시각" in browser.get(url + "/files/markdown").text
    context, = transport.contexts
    assert context.role == "ontology_prediction" and "private1" not in str(context.messages)
    expected_inputs = None if irregular else {"weekday": "iso_weekday", "kind": "constant"}
    assert json.loads(context.messages[1][1])["daily_inputs"] == expected_inputs
    response = browser.post(url + "/predict-current")
    if irregular:
        assert response.status_code == 409
    else:
        assert response.is_success, response.text
        assert response.json()["date"] == "2025-01-21"
        csv_bytes = browser.get(url + "/files/" + response.json()["id"]).content
        forecasts = list(csv.DictReader(csv_bytes.decode("utf-8-sig").splitlines()))
        assert [(row["대상"], float(row["예측값"])) for row in forecasts] == [("001", 120), ("002", 220)]
        assert all(row["용도"] == "참고용" for row in forecasts)
    upload = {"file": ("new.csv", b"series,day,weekday,kind\n001,2025-01-21,2,private1\n")}
    predicted = browser.post(url + "/predict", files=upload)
    assert predicted.is_success and predicted.json()["actions"] is None
    result = browser.get(url + "/files/" + predicted.json()["id"]).text
    row, = csv.DictReader(result.lstrip("\ufeff").splitlines())
    assert row["prediction_use"] == "참고용" and float(row["prediction"]) == 120
    if irregular:
        # The source includes later measurements. An earlier origin may see only its own past.
        earlier = {"file": ("rows.csv", b"series,day,weekday,kind\n001,2025-01-19,7,private1\n")}
        previous = browser.post(url + "/predict", files=earlier)
        assert previous.is_success
        text = browser.get(url + "/files/" + previous.json()["id"]).text
        entry, = csv.DictReader(text.lstrip("\ufeff").splitlines())
        assert float(entry["prediction"]) == 118
    if not existing and not irregular:
        source.write_text(source.read_text().replace("private1,120", "changed,120"))
        assert browser.post(url + "/predict-current").status_code == 400
        assert len(browser.get(url).json()["predictions"]) == 2
    assert (directory / "holdout.json").read_bytes() == original
    saved = studio.read_json(root / "pipeline_summary.json")
    assert saved["deployment_recommendation"] is None and saved["llm_usage"]["total"]["known_tokens"] == 45
    saved["holdout"]["official_gate_results"]["primary_metric_available"] = False
    studio._save(root / "pipeline_summary.json", saved)
    assert browser.post(url + "/predict-current").status_code == 409
    assert browser.post(url + "/predict", files=upload).status_code == 409


def test_waiting_chat_does_not_block_another_project(browser, prepared):
    body, launched = prepared
    first = browser.post("/api/projects", json=body).json()
    folder = launched[0][0]
    url = "/api/projects/" + first["id"]
    studio._save(folder / "state.json", {"status": "waiting", "turn": 1})
    second = browser.post("/api/upload", files={"file": ("other.csv", (folder / "input.csv").read_bytes())}).json()
    request = dict(body, draft=second["id"], max_tokens=20_000_000, max_seconds=604860, message="분석" * 4100)
    assert browser.post("/api/projects", json=request).is_success
    answer = {"turn": 1, "text": "설명" * 4100}
    assert browser.post(url + "/reply", json=answer).status_code == 409
    studio._save(launched[1][0] / "state.json", {"status": "waiting", "turn": 1})
    assert browser.post(url + "/reply", json=answer).is_success
    assert studio.read_json(folder / "reply-1.json") == {"text": answer["text"]}


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_delete_only_the_selected_finished_project(browser, tmp_path, status):
    root = tmp_path / "projects"
    ident, other = "a"*32, "b"*32
    folder = root / ident
    original = tmp_path / "source.csv"
    original.write_bytes(b"external")
    for key in (ident, other):
        target = root / key
        (target / "sources").mkdir(parents=True)
        (target / "sources/0.csv").write_bytes(original.read_bytes())
        studio._save(target / "meta.json", {"id": key, "name": "같은 이름", "created": 1})
        studio._save(target / "state.json", {"status": status})
    url = "/api/projects/" + ident + "/delete"
    assert browser.post(url).status_code == 400
    assert browser.post(url, headers={"X-Studio": "1"}).status_code == 401
    _unlock(browser)
    assert browser.get(url).status_code == 405
    assert browser.post("/api/projects/.drafts/delete").status_code == 404
    for active in ("running", "waiting"):
        studio._save(folder / "state.json", {"status": active, "turn": 1})
        assert browser.post(url).status_code == 409
    studio._save(folder / "state.json", {"status": status})
    studio._save(folder / "worker.json", {"pid": os.getpid(), "born": studio.psutil.Process().create_time()})
    assert browser.post(url).status_code == 409
    (folder / "worker.json").unlink()
    assert browser.post(url).json() == {"ok": True}
    assert not folder.exists() and browser.post(url).status_code == 404
    assert [row["id"] for row in browser.get("/api/projects").json()] == [other]
    assert original.read_bytes() == (root / other / "sources/0.csv").read_bytes() == b"external"


def test_delete_rejects_links_to_other_directories(browser, tmp_path):
    _unlock(browser)
    outside = tmp_path / "outside"
    outside.mkdir()
    original = outside / "original"
    original.write_text("keep")
    ident = "e"*32
    folder = tmp_path / "projects" / ident
    folder.mkdir()
    studio._save(folder / "meta.json", {"id": ident})
    studio._save(folder / "state.json", {"status": "completed"})
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(folder / "sources"))
    else:
        (folder / "sources").symlink_to(outside, target_is_directory=True)
    assert browser.post("/api/projects/" + ident + "/delete").status_code == 409
    assert original.read_text() == "keep" and folder.is_dir()


@pytest.mark.parametrize("mode", ["team", "legacy"])
def test_studio_persists_research_strategy_without_changing_budget(browser, prepared, mode):
    body, launched = prepared
    assert browser.post("/api/projects", json={**body, "research_mode": "unknown"}).status_code == 422
    assert not launched
    project = browser.post("/api/projects", json={**body, "research_mode": mode}).json()
    folder, _ = launched[0]
    meta = studio.read_json(folder / "meta.json")
    assert project["research_mode"] == meta["research_mode"] == mode
    assert "research_mode" not in meta["config"]
    assert meta["max_tokens"] == body["max_tokens"] and meta["max_seconds"] == body["max_seconds"]


@pytest.mark.parametrize("choice", [None, False, True])
def test_public_research_needs_separate_project_consent(browser, prepared, choice):
    body, launched = prepared
    if choice is None:
        for invalid in ("yes", 1, None):
            assert browser.post("/api/projects", json={**body, "public_research": invalid}).status_code == 422
        assert not launched
    else:
        body["public_research"] = choice
    if choice:
        assert browser.post("/api/projects", json={**body, "consent": False}).status_code == 400
    project = browser.post("/api/projects", json=body).json()
    folder, _ = launched[0]
    meta = studio.read_json(folder / "meta.json")
    assert project["public_research"] is meta["public_research"] is bool(choice)
    assert project.get("public_research_summary") is None
    path = folder / "run/03_ontology/public_research_summary.json"
    path.parent.mkdir(parents=True)
    summary = dict(status="available", papers=2, joined=1, blocked=1)
    studio._save(path, summary)
    details = browser.get("/api/projects/" + project["id"]).json()
    assert details.get("public_research_summary") == (summary if choice else None)


def test_selected_codex_effort_is_pinned_to_each_new_project(browser, prepared, monkeypatch):
    body, launched = prepared
    monkeypatch.setattr(studio_connection, "_codex_available", lambda: True)
    monkeypatch.setattr(studio_connection, "_codex_catalog", lambda: [dict(
        model="local", isDefault=True, supportedReasoningEfforts=[dict(reasoningEffort=e) for e in ("low", "max")])])
    assert browser.post("/api/models", json={"provider": "codex-cli"}).is_success
    command = {"provider": "codex-cli", "model": "local", "effort": "max"}
    assert browser.post("/api/settings", json=command).is_success
    project = browser.post("/api/projects", json=body).json()
    assert browser.post("/api/settings", json={**command, "effort": "low"}).is_success
    folder, settings = launched[0]
    assert settings["effort"] == project["effort"] == studio.read_json(folder / "meta.json")["effort"] == "max"
    assert browser.get("/api/settings").json()["effort"] == "low"


def test_cancel_and_prepare_new_project(browser, prepared):
    body, launched = prepared
    project = browser.post("/api/projects", json=body).json()
    url = "/api/projects/" + project["id"]
    assert browser.post(url + "/retry").status_code == 409
    assert browser.post(url + "/cancel").json()["status"] == "cancelled"
    assert (launched[0][0] / "cancel").exists()
    draft = browser.post(url + "/retry").json()
    assert draft["id"] != project["id"] and draft["rows"] == 80
    assert browser.post("/api/discard/" + draft["id"]).is_success
    assert browser.get(url).json()["status"] == "cancelled"


@pytest.mark.parametrize("execution_kind", [None, "trusted_declarative_dev"])
def test_explicit_bounded_dot_dev_start_is_per_project_and_never_retryable(browser, prepared, monkeypatch, execution_kind):
    body, launched = prepared
    mode = {"provider": "dot-dev-mailbox", "model": "fixture-agent", "effort": "medium",
            "max_calls": 24, "max_response_bytes": 200_000}
    if execution_kind is not None:
        mode["execution_kind"] = execution_kind
    request = {**body, "dot_dev": mode, "search_only": True, "max_tokens": None, "max_seconds": 1800}
    before = browser.get("/api/settings").json()
    monkeypatch.delenv("HARNESS_STUDIO_DOT_DEV_MAILBOX", raising=False)
    assert browser.post("/api/projects", json=request).status_code == 400
    monkeypatch.setenv("HARNESS_STUDIO_DOT_DEV_MAILBOX", "1")
    for change in (
        {"search_only": False}, {"public_research": True}, {"max_tokens": 10000},
        {"max_seconds": None}, {"max_seconds": 1801}, {"input_price": 0}, {"output_price": 0},
        {"options": {"mode": "auto", "holdout": "not-authorized"}},
        {"dot_dev": {**mode, "max_calls": 25}}, {"dot_dev": {**mode, "max_response_bytes": 2_000_001}},
        {"dot_dev": {**mode, "effort": ""}}, {"dot_dev": {**mode, "model": "codex-default"}},
        {"dot_dev": {**mode, "execution_kind": "auto"}},
        {"dot_dev": {**mode, "mailbox": "/unapproved"}}, {"dot_dev": {**mode, "provider": "openai"}},
    ):
        assert browser.post("/api/projects", json={**request, **change}).status_code in (400, 422)
    assert launched == []
    response = browser.post("/api/projects", json=request)
    assert response.is_success, response.text
    project = response.json()
    folder, settings = launched[0]
    meta = studio.read_json(folder / "meta.json")
    assert settings["provider"] == meta["provider"] == "dot-dev-mailbox"
    assert settings["model"] == meta["model"] == mode["model"]
    assert settings["effort"] == meta["effort"] == mode["effort"]
    assert settings["dev_only"] is meta["dev_only"] is True
    assert settings["execution_kind"] == meta["dot_dev"]["execution_kind"] == project["execution_kind"] == (execution_kind or "kitchen")
    assert settings["max_calls"] == meta["max_calls"] == 24
    assert settings["max_response_bytes"] == meta["max_response_bytes"] == mode["max_response_bytes"]
    assert meta["max_seconds"] == 1800 and meta["max_tokens"] is None
    assert meta["search_only"] and meta["reasoning_effort_policy"] == "as_selected"
    assert project["provider_verified"] is project["usage_available"] is False
    assert "key" not in settings and browser.get("/api/settings").json() == before
    url = "/api/projects/" + project["id"]
    assert browser.post(url + "/cancel").is_success
    assert browser.post(url + "/retry").status_code == 409
    assert browser.post(url + "/resume").status_code == 409
    assert not browser.get(url).json()["can_resume"]
    assert not browser.get(url).json()["can_predict"]
    assert len(launched) == 1


def test_search_scores_only_expose_comparable_metrics(tmp_path):
    folder = tmp_path / "07_design_run"
    folder.mkdir()
    stage = {"stages": {"design_run": {}}}
    assert studio._experiments(tmp_path, stage) == []
    candidate = {"family_id": "ridge", "source_code": "PRIVATE", "bundle_id": "abc",
                 "search": {"primary_metric": "mae", "search_qualified": True,
                            "metrics": {"mae": 4.2}, "folds": ["PRIVATE"]}}
    studio._save(folder / "orchestration_state.json", {
        "selected_bundle_id": "abc", "candidates": [{"search": None}, candidate]})
    assert studio._experiments(tmp_path, stage) == [
        {"number": 2, "family": "ridge", "metric": "mae", "score": 4.2, "qualified": True, "selected": True}]
    candidate["search"].update(search_qualified=False, leakage_check={"failed_checks": [
        {"reason_code": "kitchen_timeout", "trace": "PRIVATE"}]})
    studio._save(folder / "orchestration_state.json", {"candidates": [candidate]})
    trial, = studio._experiments(tmp_path, stage)
    assert trial["incomplete_check"] and not trial["qualified"] and "PRIVATE" not in str(trial)


@pytest.mark.skipif(os.name != "nt", reason="Windows temporary journal locks")
def test_journal_retry_outlasts_short_viewer_lock(tmp_path, monkeypatch):
    from harness import _artifact_io

    path = tmp_path / "journal"
    path.write_bytes(b"old")
    replace = os.replace
    sleeps = []

    def temporarily_busy(source, target):
        if sum(sleeps) < 4.5:
            assert path.read_bytes() == b"old"
            raise PermissionError
        replace(source, target)
    monkeypatch.setattr(_artifact_io, "sleep", sleeps.append)
    monkeypatch.setattr(_artifact_io.os, "replace", temporarily_busy)
    _artifact_io.write_atomic_bytes(path, b"new")
    assert path.read_bytes() == b"new"


def test_declarative_dev_experiments_are_measured_not_qualified(tmp_path):
    folder = tmp_path / "07_design_run"
    folder.mkdir()
    stage = {"stages": {"design_run": {}}}
    value = {"status": "DEV_SEARCH_MEASURED", "official_evaluation": False,
             "execution_kind": "trusted_declarative_dev", "estimator_id": "hist_gbdt", "metric_id": "accuracy",
             "minimize": False, "fold_count": 2, "search_rows": 100, "mean_score": .75,
             "worst_score": .5, "fold_scores": [.5, 1]}
    from harness.contracts.common import canonical_sha256

    run_binding = {key: "b"*64 for key in ("development", "contract", "recipe", "engine")}
    experiment = {"estimator_id": "hist_gbdt", "feature_cols": ["PRIVATE"], "params": {"max_iter": 10}}
    binding = {key+"_sha256": value for key,value in run_binding.items()} | {"spec_sha256": canonical_sha256(experiment)}
    item = {"experiment_id": "decl-" + canonical_sha256(binding)[:24], "evaluation_status": "completed", "measurement": value,
            "measurement_sha256": canonical_sha256(value), "binding": binding, "experiment": experiment}
    studio._save(folder / "orchestration_state.json", {"execution_kind": "trusted_declarative_dev", "binding": run_binding,
        "declarative_measurements": [item, {**item, "experiment_id": "decl-" + "c"*24, "evaluation_status": "reserved"},
           {**item, "experiment_id": "decl-" + "d"*24, "measurement": {**value, "mean_score": .99}}]})
    trial, = studio._experiments(tmp_path, stage)
    assert trial["development_measured"] and trial["score"] == .75
    assert not trial["qualified"] and not trial["selected"] and "PRIVATE" not in str(trial)


def test_declarative_baseline_receipt_distinct_and_fold_bound(tmp_path):
    from harness.contracts.common import canonical_sha256
    folder = tmp_path / "07_design_run"
    folder.mkdir()
    run_binding = {key: "b"*64 for key in ("development", "contract", "recipe", "engine", "search_folds")}
    experiment = {"rule_id": "majority_class"}
    binding = {key+"_sha256": value for key,value in run_binding.items()} | {"spec_sha256": canonical_sha256(experiment)}
    value = {"status": "DEV_SEARCH_MEASURED", "official_evaluation": False, "measurement_kind": "baseline",
        "execution_kind": "trusted_declarative_dev", "rule_id": "majority_class", "metric_id": "accuracy", "minimize": False,
        "fold_count": 2, "search_rows": 100, "mean_score": .4, "worst_score": .3, "fold_scores": [.3,.5],
        "search_folds_sha256": run_binding["search_folds"]}
    item = {"action": "measure_baseline", "experiment_id": "decl-" + canonical_sha256(binding)[:24], "evaluation_status": "completed",
            "measurement": value, "measurement_sha256": canonical_sha256(value), "binding": binding, "experiment": experiment}
    state = {"execution_kind": "trusted_declarative_dev", "binding": run_binding, "declarative_measurements": [item]}
    studio._save(folder / "orchestration_state.json", state)
    stage = {"stages": {"design_run": {}}}
    trial, = studio._experiments(tmp_path, stage)
    assert trial["measurement_kind"] == "baseline" and trial["family"] == "majority_class" and trial["score"] == .4
    assert not trial["qualified"] and not trial["selected"]
    state["binding"]["search_folds"] = "c"*64
    studio._save(folder / "orchestration_state.json", state)
    assert not studio._experiments(tmp_path, stage)
