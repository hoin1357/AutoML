"""Invented combined source & scripted research replies; no provider or real data."""
import json
from time import monotonic, sleep

from fastapi.testclient import TestClient

from harness import studio
from harness._artifact_io import json_bytes, write_atomic_bytes
from test_studio_combined_fixture_e2e import ORIGIN, ROOT, _host, _prebody, _rows, _start, _worker_script


def test_http_repaired_research_stop_publishes_only_development_report(tmp_path):
    app, runtime, reg, intake, conf, final, source, proposed, root, predictions = _host(tmp_path)
    with TestClient(app, base_url=ORIGIN, headers={"X-Studio":"1"}) as c:
        admission, route, body = _start(c, source)
        admitted, _ = _prebody(c, admission, root, source, [proposed])
        assert admitted["status"] == "started", admitted
        ident = admitted["project_id"]
        project = tmp_path/"projects"/ident
        path = "/api/projects/"+ident
        seen, turns, history = set(), set(), []
        deadline = monotonic() + 90
        while monotonic() < deadline:
            for req in sorted((project/"dot-assessment-mailbox").glob("*/request.json")):
                if req in seen:
                    continue
                request = json.loads(req.read_bytes())
                name = request["schema_name"]
                if name == "DeclarativeFreezeChoice":
                    packet = json.loads(request["messages"][1][1])
                    schema = json.loads(request["schema_json"])["properties"]
                    cited = next(v for v in schema["baseline_id"]["enum"] if v)
                    attempt = history.count(name)
                    if attempt == 0:
                        candidate = next(v for v in schema["candidate_id"]["enum"] if v)
                    else:
                        # Request 1 did not grant freeze. Request 2 may only
                        # refine that stop, and may cite the exact comparator.
                        assert attempt == 1 and "freeze_for_confirmation" not in schema["action"]["enum"]
                        assert packet["previous_validation_error"]["reason"] == "stop_named_candidate"
                        candidate = None
                    reply = {"action":"report","candidate_id":candidate,"baseline_id":cited,
                             "reason":"Invented research fixture reports measured comparisons only."}
                else:
                    assert name != "DeclarativeFinalChoice"
                    reply = _worker_script(request, history)
                seen.add(req)
                history.append(name)
                write_atomic_bytes(req.parent/"response.json", json_bytes({"request_id":request["request_id"],
                    "request_sha256":request["request_sha256"],"raw_response":json.dumps(reply,ensure_ascii=False)}))
            view = c.get(path).json()
            card = view.get("assessment_card")
            if card and card["turn"] not in turns:
                reply = {k:card[k] for k in ("generation","turn","card_sha256")}
                reply["text"] = "수락합니다" if card["kind"] == "scope_offer" else "예. 예측 연구만 진행해 주세요. 실제 업무 적용은 별도로 판단합니다."
                assert c.post(path+"/reply", json=reply).status_code == 200
                turns.add(card["turn"])
            if view["status"] not in ("waiting","running"):
                break
            sleep(.02)
        assert view["status"] == view["assessment_status"] == "development_report_completed", view
        assert history.count("DeclarativeFreezeChoice") == 2 and turns == {1,2}
        assert view["development_report_verified"] and view["development_action"] == "report"
        assert view["report_formats"] == ["development_report", "development_markdown"]
        assert not view["assessment_verified"] and not view["official_evaluation"] and view["evaluation_attempt"] is None
        assert not view["can_predict"] and not view["can_resume"] and not view["assessment_failure"]
        assert not (project/"assessment_failure.json").exists()
        assert "development_report_completed" in c.get(path+"/events").text
        assert c.get("/api/projects").json()[0]["status"] == "development_report_completed"
        html = c.get(path+"/files/development_report?inline=true")
        md = c.get(path+"/files/development_markdown")
        assert html.status_code == md.status_code == 200 and html.headers["content-type"].startswith("text/html")
        assert "content-disposition" not in html.headers and "attachment" in md.headers["content-disposition"]
        for value in ("앱 측정 결과","연구 역할의 결정",cited):
            assert value in html.text and value in md.text
        assert c.post(path+"/retry").status_code == c.post(path+"/resume").status_code == 409
        assert c.post(path+"/pdf").status_code == c.post(path+"/predict-current").status_code == 409
        assert c.post(path+"/predict", files={"file":("unlabelled.csv",b"x\n17\n","text/csv")}).status_code == 409
        for kind in ("report","markdown","template","input_template.csv"):
            assert c.get(path+"/files/"+kind).status_code == 404
        assert _rows(conf) == _rows(final) == 0 and _rows(intake, "intakes") == 1
        assert not (predictions/ident).exists() and c.post(route, json=body).status_code == 409
        for name in ("freeze_model_binding.json","partition.json","confirmation.json","prefinal_attempt.json"):
            assert not (project/"run/08_assessment"/name).exists()
    # Restart with no evaluator, launch callback or mailbox consumer. Only
    # the committed receipt and its exact fixed-path bindings are needed.
    restarted = studio.create_app(tmp_path/"projects", ORIGIN, "fresh", root=ROOT, assessment_registry=reg)
    with TestClient(restarted, base_url=ORIGIN, headers={"X-Studio":"1"}) as c:
        assert c.post("/api/session", headers={"X-Launch":"fresh"}).is_success
        assert c.get(path).json()["status"] == "development_report_completed"
        assert c.get(path+"/files/development_report").content == html.content
        assert c.get(path+"/files/development_markdown").content == md.content
        outcome = project/"run/08_assessment/outcome.json"
        write_atomic_bytes(outcome, json_bytes({"status":"report","development_report_verified":True}))
        damaged = c.get(path).json()
        assert damaged["status"] == "failed" and not damaged["report"] and not damaged["assessment_verified"]
        assert c.get(path+"/files/development_report").status_code == 404
        assert c.get(path+"/files/development_markdown").status_code == 404
        assert c.post(path+"/retry").status_code == c.post(path+"/resume").status_code == 409
        assert _rows(conf) == _rows(final) == 0 and _rows(intake,"intakes") == 1
