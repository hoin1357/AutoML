"""Two roles from the actual opt-in stock Studio entry; fixture replies, no calculation."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from threading import Thread
from time import monotonic, sleep

import pytest

from harness import studio_dot_assisted, studio_intake_custody, studio_lifecycle
from harness.broker import dot_assisted_transport as relay
from harness.observed_association import AggregateObserved
from harness.studio_intake_custody import IntakeTransmissionPermit
from harness.studio_observed_calculation_plan import (ObservedCalculationCapability, VisibleObservedCalculation,
    observed_catalog_sha256, verify_same_observed_proposal)

pytestmark = pytest.mark.local_contract


@pytest.mark.skipif(os.name != "nt", reason="Physical Windows stock Studio entry")
@pytest.mark.parametrize("response", ["plan","hold","wrong_measure","source_changed","policy_revoked","unlisted_catalog","unknown_schema","worker_changed","hard_link",
    "build_changed","schema_changed","source_before_first","catalog_changed","schema_before_first"])
def test_observed_route_asks_the_ai_for_exact_spec_without_calculating(tmp_path,response,monkeypatch):
    source=tmp_path.resolve()/"history.csv"
    source.write_bytes(b"when_day,recorded_total,unavailable\r\n2024-01-01,7,20\r\n2024-01-02,4,30\r\n2024-01-03,9,40\r\n")
    path=tmp_path.resolve()/"stock-observed"
    policy=["7"*64]
    permit=IntakeTransmissionPermit(sha256(source.read_bytes()).hexdigest(),
        ("when_day","recorded_total","unavailable"), policy[0], lambda:policy[0])
    capability=ObservedCalculationCapability(
        options=VisibleObservedCalculation(tool_id="single_calendar_bucket",clocks=["when_day"],
            measures=[{"column":"not_in_schema" if response=="unlisted_catalog" else "recorded_total","unit":"count"}],calendar_verification_fields=[],
            timezones=[],interval_minutes=[],local_start="2024-01-01",local_end="2024-01-04"),
        source_sha256=sha256(source.read_bytes()).hexdigest(),plan_contract=AggregateObserved,
        fits_catalog=lambda p,o: (p.clock in o.clocks and p.measure in {m.column for m in o.measures}
             and o.local_start<=p.start<p.end<=o.local_end))
    permit=replace(permit, admitted_calculation_catalog_sha256=observed_catalog_sha256(capability))
    ready={}
    terminal={}
    actual_seal=studio_intake_custody.seal_intake
    def expose_seal(*args,**kwargs):
        permitted=actual_seal(*args,**kwargs)
        terminal["custody"]=permitted
        return permitted
    monkeypatch.setattr(studio_intake_custody,"seal_intake",expose_seal)
    def on_ready(_origin,_launch,project,mailbox):
        ready.update(project=project,mailbox=mailbox)
        if response == "source_before_first":
            (project/"input.csv").write_bytes(source.read_bytes()+b"\r\n")
        if response in {"unknown_schema","schema_before_first"}:
            meta=json.loads((project/"meta.json").read_bytes())
            if response=="unknown_schema":
                meta["profile"].pop("columns")
            else:
                meta["profile"]["dates"]=["unavailable"]
            (project/"meta.json").write_text(json.dumps(meta),encoding="utf-8")
    def run():
        terminal["code"]=studio_dot_assisted.run(path,source,"Study the supplied past observations accurately.",
             max_calls=2,max_seconds=40,on_ready=on_ready,autonomous_research_intake=True,
             _observed_calculation=capability,_intake_transmission=permit)
    th=Thread(target=run,daemon=True)
    th.start()
    old=None
    def next_request(role,schema):
        until=monotonic()+10
        while th.is_alive() and monotonic()<until:
            box=ready.get("mailbox")
            if box and (box/"run.json").exists():
                state=relay._read_json(box/"run.json")
                ticket=state["active"]
                if ticket and ticket!=old and (box/ticket/"waiting.json").exists():
                    p=relay.pending(box)
                    if p is not None:
                        assert p["role"]==role and p["schema_name"]==schema
                        raw,h=relay.claim_envelope(box,ticket)
                        return box,ticket,json.loads(raw),h
            sleep(.05)
        pytest.fail("Expected exact pending stock app request.")
    try:
        if response in {"unknown_schema","source_before_first","schema_before_first"}:
            th.join(12)
            assert not th.is_alive()
            p=ready["project"]
            state=json.loads((p/"state.json").read_bytes())
            assert terminal["code"]==1 and state["status"]=="failed"
            assert not (p/"run").exists()
            assert json.loads((ready["mailbox"]/"run.json").read_bytes())["calls"]==0
            return
        box,old,_,h=next_request("ontology_preview","AutonomousOntologyOverview")
        observed={"direction":"Describe the previously recorded totals.","intent_reason":"They are closed observations.",
            "research_intent":"observed_association","question":"","strategy":"single","suggested":[1],"roles":["main"],
            "mode":"time","origin":"when_day","settled":"","lag":None,"group":"","id":"","composite":None}
        relay.submit(box,old,h,json.dumps(observed).encode())
        if response=="unlisted_catalog":
            th.join(12)
            state=json.loads((ready["project"]/"state.json").read_bytes())
            assert terminal["code"]==0 and state["llm_calls"]==1 and state["intake_only"] is True
            assert state["observed_calculation"]=={
                "status":"rejected","reason":"observed_catalog_not_in_selected_visible_schema"}
            return
        box,ticket,request,h=next_request("observed_calculation_proposal","ObservedCalculationProposal")
        body=json.loads(request["messages"][1][1])
        assert body["catalog"]==capability.options.model_dump(mode="json")
        assert body["prior_observed_intent"]=={"direction":observed["direction"],"reason":observed["intent_reason"]}
        assert "unavailable" not in json.dumps(body) and "2024-01-01,7" not in json.dumps(body)
        plan={"action":"aggregate","clock":"when_day","measure":"recorded_total","start":"2024-01-01",
              "end":"2024-01-04","basis":"date","group_by":"iso_weekday","statistic":"mean"}
        reply={"action":"propose","reason":"Compare recorded daily readings by day of week.","plan":plan.copy()}
        if response=="hold":
            reply.update(action="hold",plan=None)
        elif response=="wrong_measure":
            reply["plan"]["measure"]="unavailable"
        elif response=="source_changed":
            (ready["project"]/"input.csv").write_bytes(source.read_bytes()+b"\r\n")
        elif response=="policy_revoked":
            policy[0]="8"*64
        elif response=="worker_changed":
            worker=ready["project"]/"worker.json"
            body=json.loads(worker.read_bytes())
            body["generation"]="1"*32
            worker.write_text(json.dumps(body),encoding="utf-8")
        elif response=="schema_changed":
            meta=ready["project"]/"meta.json"
            changed=json.loads(meta.read_bytes())
            changed["profile"]["columns"].reverse()
            meta.write_text(json.dumps(changed),encoding="utf-8")
        elif response=="build_changed":
            monkeypatch.setattr(studio_lifecycle.resume_contract,"__wrapped__",lambda:"1"*64)
        elif response=="catalog_changed":
            capability.options.measures[0].unit="different_unit"
        elif response=="hard_link":
            target=ready["project"]/"input.csv"
            target.unlink()
            os.link(source,target)
        relay.submit(box,ticket,h,json.dumps(reply).encode())
        th.join(15)
        assert not th.is_alive()
        p=ready["project"]
        state=json.loads((p/"state.json").read_bytes())
        assert state["turn"]==0 and state["llm_calls"]==2 and not (p/"run").exists()
        if response in {"source_changed","policy_revoked","worker_changed","hard_link","build_changed","schema_changed","catalog_changed"}:
            assert terminal["code"]==1 and state["status"]=="failed"
            assert "observed_calculation" not in state
            return
        assert terminal["code"]==0 and state["intake_only"] is True
        result=state["observed_calculation"]
        if response=="plan":
            assert result["status"]=="proposed" and result["plan"]==plan and result["execution_authority"] is False
            assert len(result["proposal_sha256"])==64
            assert result["intake_pins_sha256"]==state["research_intake"]["intake_pins_sha256"]
            assert result["first_intent_sha256"]==state["research_intake"]["first_intent_sha256"]
            assert len(result["second_role_sha256"])==64
            actual=terminal["custody"]
            validation={"custody":actual,"first_intent_sha256":result["first_intent_sha256"],
                        "expected_proposal_sha256":result["proposal_sha256"]}
            assert verify_same_observed_proposal(result,**validation)
            assert not verify_same_observed_proposal(result,**{**validation,"first_intent_sha256":"0"*64})
            assert not verify_same_observed_proposal(result,**{**validation,"custody":replace(actual,generation="2"*32)})
            assert not verify_same_observed_proposal(result,**{**validation,"custody":replace(actual,project=source.parent)})
            from harness.broker.release import digest
            forged={**result,"plan":{**result["plan"],"statistic":"count"}}
            forged["proposal_sha256"]=digest({k:v for k,v in forged.items() if k!="proposal_sha256"})
            assert not verify_same_observed_proposal(forged,**validation)
            policy[0]="0"*64
            assert not verify_same_observed_proposal(result,**validation)
        elif response=="hold":
            assert result["status"]=="held" and "plan" not in result
        else:
            assert result["status"]=="rejected" and "plan" not in result
    finally:
        if th.is_alive() and "mailbox" in ready:
            relay.cancel(ready["mailbox"])
            th.join(45)
