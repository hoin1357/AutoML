"""Run exact fallback choice through the actual Windows Studio HTTP/worker (synthetic only)."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time

import studio_composite_probe as http_fixture

# Reuse only the isolated launcher. Role definitions and input data are independent.
http_fixture.PROBE = Path(__file__).resolve()
ROOT = http_fixture.ROOT
CASES = ("missing-id", "unknown-id", "unrestricted", "forbidden", "disallowed-id", "allowed", "corrected")
POSITIVE = {"unrestricted", "allowed", "corrected"}
DENIAL = "no_registered_fallback_matches_selection"
DECISION = "constant_mean"
COMPARATOR = "feature:count"
SEARCH_WINNER = "constant_median"
GOAL = "점검할 대기열을 정하고 싶어요."
REPLY = "아침 7시에 있는 3건을 점검합니다."


def sources(case, namespace):
    from datetime import date, timedelta
    # Ensure different whole-source and sealed-slice identities across trials.
    number = CASES.index(case) + 1
    shift = int(hashlib.sha256(namespace.encode()).hexdigest()[:4],16) % 10000
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerow(("item","day","known_on","done_on","count","resolved"))
    w = csv.writer(buf, lineterminator="\n")
    for i in range(80):
        d = date(2025, 1, 1) + timedelta(days=i)
        # Repeated skew: mean's absolute error is strictly higher than median's on Search and Holdout.
        resolved = 25*number + shift + (8 if i%4 == 3 else 0)
        w.writerow((f"fixture-{number}-{i}", d, d, d+timedelta(days=2), (i*9)%17, resolved))
    return buf.getvalue().encode()


def worker(folder):
    from harness import studio_worker, studio_lifecycle
    from harness.broker import TransportResult
    from harness.model_lab import referee
    sys.path.insert(0, str(ROOT / "tests/local"))
    from test_studio_worker import _preview
    from test_step5_run_pipeline import _customer_offer, _ontology_response, _split_response, design_context, eda_turn
    top = http_fixture.workpath()
    assert folder.parent == top / "projects"
    settings = json.load(sys.stdin)
    assert settings["provider"] == http_fixture.PROVIDER and "key" not in settings
    studio_lifecycle.check_worker(folder, settings["generation"])
    meta = json.loads((folder / "meta.json").read_bytes())
    mode, case = meta["name"].split("-qa: ",1)[1].split("/")
    assert mode in {"baseline","candidate"} and case in CASES
    original_score = referee.freeze_and_evaluate_holdout
    def observed_score(*args, **kwargs):
        with (folder / "qa-final-score-calls.txt").open("a",encoding="ascii") as f:
            f.write("attempt\n")
        if mode != "candidate" or case not in POSITIVE:
            raise AssertionError("Rejected case tried to enter the official scorer")
        return original_score(*args, **kwargs)
    referee.freeze_and_evaluate_holdout = observed_score
    design_context._runtime_context = lambda: ({}, [], "unavailable")
    def wire(payload):
        return json.loads(json.dumps(payload, ensure_ascii=False).replace("events", "input"))
    offer = _customer_offer("customer-2")
    offer["payload"].update(proposed_grain="item and day", excluded_inputs=[])
    terms = offer["payload"]["decision_terms"]
    for key in ("critical_slices","error_asymmetry"):
        terms.pop(key, None)
    if case != "unrestricted" and mode == "candidate":
        terms["rule_policy"] = {
            "comparison_rule_id": COMPARATOR,
            "allowed_fallback_rule_ids": ([] if case=="forbidden" else [COMPARATOR] if case=="disallowed-id" else [DECISION])}
    split = _split_response()
    split["holdout_start"] = "2025-03-06"
    if mode=="candidate": split["rule_baselines"] = ["count"]
    common = {
        "consultation":[{"action":"ask_questions","payload":{"source_turn_ids":["customer-1"],
            "questions":["아침에 품목을 몇 개 점검하시나요?"],"open_questions":[]}}, offer],
        "ontology":[_ontology_response()],
        "split_designer":[split],
        "ontology_search_eda":[eda_turn("read_file",path="search_data.csv",end_line=3),eda_turn("finish")],
        "study_decision":[{"action":"recommend_scoped_use","reason":"합성 시험에서 확인된 범위에 한해 참고합니다.",
                              "evidence_refs":["holdout.assessment_passed"]}],
    }
    class Role:
        live = False

        def __init__(self):
            self.call = {}

        def run_spec(self):
            return dict(provider=http_fixture.PROVIDER, model="fallback-fixture-role", provider_verified=False)

        def send(self, ctx):
            k = ctx.role
            n = self.call.get(k,0)
            self.call[k] = n+1
            with (folder / "qa-role-sequence.txt").open("a",encoding="ascii") as f:
                f.write(k+"\n")
            inp = json.loads(ctx.messages[1][1])
            assert "fixture-" not in ctx.messages[1][1], "synthetic raw identifiers exposed to role"
            if k=="ontology_preview":
                return _preview()
            if k=="model_design":
                focus=inp.get("decision_focus",{})
                (folder / f"qa-focus-{n}.json").write_text(json.dumps(focus,ensure_ascii=False),encoding="utf-8")
                schema=json.loads(ctx.schema_json)
                if n >= 1:
                    # This role chooses its next action after the app's targeted denial.
                    assert any(x.get("code")==DENIAL for x in inp.get("feedback",[])),inp.get("feedback")
                if n==0 or (case=="corrected" and n==1):
                    response={"action":"deploy_rule"}
                    if mode=="candidate":
                        response["reason"]="사전에 합의되고 Search에서 검증된 규칙만 선택합니다."
                        if case!="missing-id":
                            response["recommended_rule_id"]=("constant_unmeasured" if case=="unknown-id"
                                                              or (case=="corrected" and n==0) else DECISION)
                else:
                    response={"action":"needs_enrichment",
                              "reason":"지정한 규칙은 사용할 수 없어 최종 평가를 열지 않습니다.",
                              "missing_signals":["고객이 제한한 범위에서 쓸 수 있는 적격 검증 규칙"]}
                if "execution_contract_id" in schema.get("required",[]):
                    response["execution_contract_id"] = inp["execution_contract"]["contract_id"]
                return TransportResult("completed",json.dumps(dict.fromkeys(schema["properties"])|response,
                                                                    ensure_ascii=False))
            if n>=len(common.get(k,[])):
                return TransportResult("unavailable")
            return TransportResult("completed",json.dumps(wire(common[k][n]),ensure_ascii=False))
    studio_worker._transport=lambda _:Role()
    return studio_worker.run(folder,settings,prior_intake=settings.pop("prior_intake",None))


def load(p):
    return json.loads(p.read_bytes())


def project(http, top, mode, case):
    raw=sources(case,top.name)
    d=http_fixture.request(http,"upload",files={"file":("events.csv",raw,"text/csv")})
    state=http_fixture.request(http,"projects",json=dict(name=f"Fallback-qa: {mode}/{case}",draft=d["id"],
        message=GOAL,consent=True,public_research=False,research_mode="legacy",max_seconds=150,max_tokens=100000))
    endpoint="projects/"+state["id"]
    folder=top/"projects"/state["id"]
    sent=set()
    deadline=time.monotonic()+155
    while time.monotonic()<deadline:
        state=http.get("/api/"+endpoint).json()
        if state["status"] not in {"running","recovering","waiting"}:
            break
        if state["status"]=="waiting" and state["turn"] not in sent:
            sent.add(state["turn"])
            assert len(sent)<=3, "unexpected repeated business offer"
            if state["offer"] and mode=="candidate" and case!="unrestricted":
                msg=state["messages"][-1]["text"]
                assert COMPARATOR in msg, msg
                if case not in {"disallowed-id","forbidden"}: assert DECISION in msg, msg
            text="수락" if state["offer"] else REPLY
            if not state["offer"] and mode=="candidate" and case!="unrestricted":
                restriction = {
                    "forbidden": "대체 규칙은 어떤 것도 사용하지 마세요.",
                    "disallowed-id": f"대체 규칙은 {COMPARATOR} 하나만 사용 가능해요.",
                }.get(case, f"대체 규칙은 {DECISION} 하나만 사용 가능해요.")
                text += f" 비교할 때는 {COMPARATOR}을(를) 써 주세요. " + restriction
            http_fixture.request(http,endpoint+"/reply",json={"turn":state["turn"],"text":text})
        time.sleep(.2)
    else:
        http_fixture.request(http,endpoint+"/cancel",json={})
        raise TimeoutError("Synthetic role fixture exhausted the wall clock.")
    assert sent == {1,2}, "Research requested extra customer approvals after consultation"
    return endpoint,folder,state,raw


def scored(top):
    # Only the newly created, isolated synthetic ledger, no other registry.
    return {p.relative_to(top).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (top/"ledger"/"holdouts"/"results").glob("*/holdout.json")}


def main(mode, select):
    top=Path(tempfile.mkdtemp(prefix="automl-fallback-qa-")).resolve()
    (top/".synthetic-only").touch()
    (top/"ledger").mkdir()
    print("Private synthetic QA output:",top,flush=True)
    for case in (["missing-id"] if mode=="baseline" else select or CASES):
        old=scored(top)
        with http_fixture.client(top) as http:
            end,folder,st,raw=project(http,top,mode,case)
            calls=folder/"qa-final-score-calls.txt"
            path=folder/"run"
            design=load(path/"07_design_run/design_result.json")
            summary=load(path/"pipeline_summary.json")
            roles=(folder/"qa-role-sequence.txt").read_text().splitlines()
            # Verify reaching actual model decision, not an early failed mock.
            assert "model_design" in roles, (roles,st)
            assert (folder/"qa-focus-0.json").is_file()
            row=dict(case=case,source_sha=hashlib.sha256(raw).hexdigest(),status=st["status"],
                     design=design["status"],feedback=design.get("feedback"),
                     final_score_calls=calls.read_text().splitlines() if calls.exists() else [])
            if mode=="baseline":
                assert design["status"]=="deploy_rule"
                assert row["final_score_calls"]==["attempt"],row
                assert scored(top)==old
            elif case not in POSITIVE:
                assert not row["final_score_calls"],row
                assert scored(top)==old and not st.get("can_predict"),row
                assert summary.get("holdout",{}).get("status")!="OFFICIAL_HOLDOUT_SCORED"
                trace=load(path/"07_design_run/orchestration_state.json")
                assert design["status"]=="needs_enrichment" and roles.count("model_design")==2,design
                assert any(x.get("code")==DENIAL for x in trace["feedback"]),trace["feedback"]
                assert not (path/"07_design_run/rule_evaluation").exists()
            else:
                assert row["final_score_calls"]==["attempt"] and len(scored(top))==len(old)+1,row
                official=load(path/"07_design_run/rule_evaluation/holdout.json")
                report=load(path/"07_design_run/rule_evaluation/report.json")
                assert official["status"]=="OFFICIAL_HOLDOUT_SCORED",official
                assert report["deployed_rule"]==official["deployed_rule"]==DECISION,report
                assert report["strongest_baseline"]==official["strongest_baseline"]==SEARCH_WINNER,report
                comparator=None if case=="unrestricted" else COMPARATOR
                assert report["comparison_rule_id"]==summary["rule_choice"]["comparison_rule_id"]==comparator
                assert summary["rule_choice"]["recommended_rule_id"]==DECISION
                if comparator is None:
                    assert summary["rule_choice"]["comparison_search_score"] is None
                else:
                    assert comparator in official["registered_baseline_metrics"]
                assert roles.count("model_design")==1+(case=="corrected"),roles
                if case=="corrected":
                    trace=load(path/"07_design_run/orchestration_state.json")
                    assert any(x.get("code")==DENIAL for x in trace["feedback"]),trace["feedback"]
                receipt=hashlib.sha256((path/"07_design_run/rule_evaluation/holdout.json").read_bytes()).hexdigest()
                row.update(selected_rule=DECISION,comparison=comparator,observed_winner=SEARCH_WINNER,holdout_receipt=receipt)
        if mode=="candidate" and case in POSITIVE:
            before=scored(top)
            with http_fixture.client(top) as http:
                after=http.get("/api/"+end).json()
                assert after["status"]==st["status"] and http.post("/api/"+end+"/resume",json={}).status_code==409
                assert http.post("/api/"+end+"/reply",json={"turn":st["turn"],"text":"수락"}).status_code==409
                assert scored(top)==before
                assert calls.read_text().splitlines()==["attempt"]
                assert hashlib.sha256((path/"07_design_run/rule_evaluation/holdout.json").read_bytes()).hexdigest()==receipt
                row["retained_after_restart"]=True
        print(json.dumps(row,ensure_ascii=False),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--worker",type=Path)
    ap.add_argument("--server",action="store_true")
    ap.add_argument("--expect",choices=("baseline","candidate"))
    ap.add_argument("--case",action="append",choices=CASES)
    opt=ap.parse_args()
    if opt.worker:sys.exit(worker(opt.worker.resolve()))
    if opt.server:http_fixture.server()
    elif opt.expect:main(opt.expect,opt.case)
