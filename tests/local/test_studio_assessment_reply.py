"""Synthetic-only Studio lifecycle and actual HTTP replies, not a model run."""
import json
import time

import pytest

from harness import studio_lifecycle
from harness._pipeline_intake import _call_record, _customer_reply
from harness.contracts.common import canonical_sha256
from harness.contracts.consultation import render_consultation_offer
from harness.studio_worker import assessment_launcher
from test_consultation_design_consent import offer
from test_studio_assessment_admission import _stores, _start_client, _draft, _register, _body, _GOAL


def _fixture_dialogue(*, project, claim, session):
    # Deliberately invented consultation receipt, no provider response or
    # evaluation. Exercise the actual child validation and dialogue wait only.
    goal = session.answer("")
    assert goal == _GOAL
    directory = project / "run" / "02_consultation"; directory.mkdir(parents=True)
    turns = [{"turn_id":"customer-1", "role":"customer", "text":goal}]
    calls = []

    def ask(step):
        number = len(calls) + 1
        ident = f"consultation-{number}"
        action, payload = step["action"],step["payload"]
        question = (render_consultation_offer(payload) if action == "propose_scope_adjustment"
                    else "\n".join(payload["questions"]))
        envelope = {"actor":"consultation","action":action,"payload":payload}
        calls.append(_call_record(envelope,consultation_turn_id=ident))
        turns.append({"turn_id":ident,"role":"consultation","text":question})
        studio_lifecycle.save(directory/"transcript.json", turns)
        studio_lifecycle.save(directory/"consultation_receipt.json",{
            "customer_source":"human","handoff_accepted":False,"calls":calls,
            "customer_turn_hashes":[canonical_sha256(t) for t in turns[::2]],
            "transcript_prefix_sha256":canonical_sha256(turns)})
        result = _customer_reply(session.answer, turns,offer=action=="propose_scope_adjustment",
                                 semantic_consultation=True)
        turn = {"turn_id":f"customer-{number+1}","role":"customer","text":result["utterance"]}
        if "scope_response" in result:turn["scope_response"]=result["scope_response"]
        turns.append(turn)
        return result

    q={"action":"ask_questions","payload":{"source_turn_ids":["customer-1"],
                                             "open_questions":[],"questions":["어떤 목표를 원하시나요?"]}}
    assert ask(q)=={"utterance":"수락합니다"}  # clarification is not acceptance
    step=offer(); step["payload"]["decision_terms"]["original_option"]=goal
    step["payload"]["source_turn_ids"]=["customer-1","customer-2"]
    assert ask(step)["scope_response"]["choice"]=="revise"  # conditional text is not approval
    step["payload"]["questions"]=["변경된 범위를 수락하시나요?"]
    step["payload"]["source_turn_ids"].append("customer-3")
    assert ask(step)["scope_response"]=={"proposal_turn_id":"consultation-3","choice":"accept"}
    studio_lifecycle.save(directory/"fixture_authored_answers.json", turns[::2])
    return 0


def _wait_card(client,path,turn):
    end=time.monotonic()+15
    while time.monotonic()<end:
        result=client.get(path).json()
        if result.get("assessment_card",{} ) and result["assessment_card"]["turn"]==turn:
            return result["assessment_card"],result
        assert result["status"]!="failed",result
        time.sleep(.05)
    pytest.fail("Synthetic child did not publish expected card.")


def test_live_http_child_card_revision_acceptance_no_replay(tmp_path,monkeypatch):
    registry,receipt,custody=_stores(tmp_path)
    with _start_client(tmp_path,monkeypatch,registry=registry,
                       launcher=assessment_launcher(_fixture_dialogue)) as client:
        ident,draft,staged=_draft(client,tmp_path); handle=_register(registry,receipt,custody,ident,staged)
        response=client.post("/api/projects",json=_body(ident,handle))
        assert response.status_code==200,response.text
        path="/api/projects/"+ident
        folder=tmp_path/"projects"/ident
        card,view=_wait_card(client,path,1)
        assert card["kind"]=="question" and view["offer"] is False
        assert view["messages"][-1]=={"role":"assistant","text":card["text"]}
        assert view["turn"]==1 and view["assessment_status"]=="consultation_waiting"
        assert all(secret not in json.dumps(view) for secret in (handle,receipt.source.locator,receipt.receipt_sha256))
        url=path+"/reply"
        text="수락합니다"
        valid={k:card[k] for k in ("generation","turn","card_sha256")}|{"text":text}
        for bad in ({"turn":1,"text":text}, {**valid,"turn":True}, {**valid,"turn":"1"},
                    {**valid,"generation":"0"*32},{**valid,"card_sha256":"0"*64},
                    {**valid,"choice":"accept"},{**valid,"text":"   "},{**valid,"text":"a\0b"}):
            got=client.post(url,json=bad); assert got.status_code in (409,422),got.text
        receipt_path=folder/"run/02_consultation/consultation_receipt.json"
        original_receipt=receipt_path.read_bytes()
        altered=json.loads(original_receipt)
        altered["calls"][0]["envelope"]["payload"]["questions"]=["다른 질문"]
        studio_lifecycle.save(receipt_path,altered)
        assert client.get(path).json()["assessment_card"] is None
        assert client.post(url,json=valid).status_code==409
        receipt_path.write_bytes(original_receipt)
        assert client.post(url,json=valid).status_code==200
        assert client.post(url,json=valid).status_code==409
        reply=studio_lifecycle.assessment_reply_path(folder,card["generation"],1)
        assert json.loads(reply.read_text())["choice"] is None
        card2,view2=_wait_card(client,path,2)
        assert card2["kind"]=="scope_offer" and view2["offer"] is True
        second={k:card2[k] for k in ("generation","turn","card_sha256")}|{"text":"수락합니다만 입력을 수정해 주세요"}
        assert client.post(url,json={**second,"card_sha256":card["card_sha256"]}).status_code==409
        assert client.post(url,json=second).status_code==200
        card3,view3=_wait_card(client,path,3)
        third={k:card3[k] for k in ("generation","turn","card_sha256")}|{"text":"수락합니다"}
        assert client.post(url,json=second).status_code==409
        assert client.post(url,json=third).status_code==200
        assert client.post(url,json=third).status_code==409
        end=time.monotonic()+10
        while time.monotonic()<end:
            view=client.get(path).json()
            if view.get("worker_status")=="completed":break
            assert view["status"]!="failed",view
            time.sleep(.05)
        assert view["worker_status"]=="completed" and view["assessment_verified"] is False
        assert view["status"]=="failed" and view["report"] is False and view["can_predict"] is False
        assert view["usage_missing"] is True and view["total_tokens"] is None
        answers=json.loads((folder/"run/02_consultation/fixture_authored_answers.json").read_text())
        assert "scope_response" not in answers[1]
        assert answers[2]["scope_response"]["choice"]=="revise"
        assert answers[3]["scope_response"]["choice"]=="accept"
        assert registry.public_status(handle)["status"]=="claimed"
        assert not (folder/"reply-1.json").exists()
