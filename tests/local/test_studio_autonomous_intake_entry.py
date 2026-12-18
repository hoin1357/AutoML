"""Actual stock local Studio entry: no role provider or candidate fit."""
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest

from harness import studio_dot_assisted
from harness.broker import dot_assisted_transport as relay
from harness.studio_intake_custody import IntakeTransmissionPermit
from harness.studio_overview import _AUTONOMOUS_INSTRUCTION

pytestmark = pytest.mark.local_contract


@pytest.mark.skipif(os.name != "nt", reason="Physical Windows stock intake readiness")
@pytest.mark.parametrize("outcome", ["observed_association","hold","method_menu","invalid_linkage","invalid_predictive_id","predictive_plan_only","removed_marker"])
def test_real_stock_opt_in_dispatches_intent_not_user_method(tmp_path,outcome,monkeypatch):
    src=tmp_path.resolve()/"historical_observations.csv"
    src.write_bytes(b"reading_id,zone,measurement\r\n1,a,7\r\n2,b,4\r\n3,a,9\r\n")
    directory=tmp_path.resolve()/"stock_run"
    received={}
    done={}
    continued=[]
    if outcome in {"predictive_plan_only","removed_marker"}:
        from harness import studio_worker

        def capture_pipeline(**kwargs):
            continued.append(kwargs)
            return {"status":"completed"}
        monkeypatch.setattr(studio_worker, "run_pipeline", capture_pipeline)
    def ready(_origin,_launch,project,mailbox):
        received.update(project=project,mailbox=mailbox)
        assert (project/"input.csv").read_bytes()==src.read_bytes()
        if outcome=="removed_marker":
            meta=project/"meta.json"
            profile=json.loads(meta.read_bytes())
            profile.pop("autonomous_research_intake")
            meta.write_text(json.dumps(profile),encoding="utf-8")
    def run():
        done["code"]=studio_dot_assisted.run(directory,src,"Explore a suitable research direction for this registry.",
            max_calls=1,max_seconds=32,on_ready=ready,autonomous_research_intake=True,
            _intake_transmission=IntakeTransmissionPermit(sha256(src.read_bytes()).hexdigest(),
                ('reading_id','zone','measurement'), 'a'*64, lambda:'a'*64))
    thread=Thread(target=run,daemon=True)
    thread.start()
    deadline=monotonic()+8
    ticket=None
    try:
        if outcome=="removed_marker":
            thread.join(12)
            assert not thread.is_alive()
            project=received["project"]
            state=json.loads((project/"state.json").read_bytes())
            assert state["status"]=="failed" and done["code"]==1 and not continued
            assert not (project/"run").exists()
            assert json.loads((received["mailbox"]/"run.json").read_bytes())["calls"]==0
            return
        while thread.is_alive() and monotonic()<deadline and ticket is None:
            box=received.get("mailbox")
            if box and any(p.is_dir() and (p/"waiting.json").exists() for p in box.iterdir()):
                pending=relay.pending(box)
                if pending:
                    ticket=pending["ticket"]
                    assert pending["role"]=="ontology_preview" and pending["schema_name"]=="AutonomousOntologyOverview"
                    break
            sleep(.04)
        assert ticket
        raw,h=relay.claim_envelope(box,ticket)
        packet=json.loads(raw)
        assert packet["messages"][0][1].startswith(_AUTONOMOUS_INSTRUCTION)
        assert "clarify로 묻는다" not in packet["messages"][0][1]
        user=json.loads(packet["messages"][1][1])
        table,=user["tables"]
        assert set(table["columns"])=={"reading_id","zone","measurement"}
        assert "values" not in table and b"1,a,7" not in raw
        payload={"direction":"Describe only what is directly visible to this study.","question":"","strategy":"single",
                 "suggested":[1],"roles":["main"],"mode":"static","origin":"","settled":"","lag":None,
                 "group":"","id":"","composite":None,"research_intent":"observed_association",
                 "intent_reason":"Only closed historical readings are in the declared scope."}
        if outcome=="hold":
            payload.update(research_intent="hold",strategy="hold",suggested=[])
        elif outcome=="method_menu":
            payload.update(question="Should we describe or predict?",strategy="clarify",suggested=[])
        elif outcome=="invalid_linkage":
            payload.update(strategy="join",suggested=[1])
        elif outcome=="invalid_predictive_id":
            payload.update(research_intent="predictive_research",id="absent_unknown")
        elif outcome=="predictive_plan_only":
            payload.update(research_intent="predictive_research")
        relay.submit(box,ticket,h,json.dumps(payload).encode())
        thread.join(15)
        assert not thread.is_alive()
        project=received["project"]
        state=json.loads((project/"state.json").read_bytes())
        assert not (project/"run").exists() and not list(project.glob("reply-*.json"))
        assert not state["offer"] and state["llm_calls"]==1
        if outcome in {"hold","observed_association"}:
            assert done["code"]==0 and state["intake_only"] is True and state["intake_stop_reason"]==outcome
            assert state["research_intake"]["intent"]==outcome
            assert state["research_intake"]["approved_for_fitting"] is False
        elif outcome=="predictive_plan_only":
            assert done["code"]==0 and not continued
            assert state["research_intake"]["intent"]=="predictive_research"
            assert state["intake_only"] is True and state["intake_stop_reason"]=="predictive_research"
            assert state["research_intake"]["approved_for_fitting"] is False
        else:
            assert done["code"]==1 and state["status"]=="failed"
            assert "research_intake" not in state and not continued
    finally:
        if thread.is_alive() and "mailbox" in received:
            relay.cancel(received["mailbox"])
            thread.join(35)
