"""Unexpected technical failures in the actual Studio child, synthetic input only."""
import json
import os
import stat
import time

from harness import studio
from harness.studio_worker import (
    assessment_launcher, _assessment_failure_receipt, _record_assessment_failure,
)
from test_studio_assessment_admission import _stores, _start_client, _draft, _register, _body

import pytest

_PRIVATE = "FAKE_SECRET_VALUE_8243; /private/source/dataset.csv; target_class=EXAMPLE_LABEL"


def _fixture_unexpected_failure(*, project, claim, session):
    # Invented diagnostic payload, no model call and no evaluator/source access.
    session.publish(assessment_stage="consultation_ontology", assessment_status="running")
    raise ValueError(_PRIVATE)


def test_actual_studio_child_records_private_bounded_failure(tmp_path,monkeypatch):
    registry,receipt,custody=_stores(tmp_path)
    with _start_client(tmp_path,monkeypatch,registry=registry,
                       launcher=assessment_launcher(_fixture_unexpected_failure)) as client:
        ident,draft,staged=_draft(client,tmp_path)
        handle=_register(registry,receipt,custody,ident,staged)
        started=client.post("/api/projects",json=_body(ident,handle))
        assert started.status_code==200,started.text
        path="/api/projects/"+ident
        folder=tmp_path/"projects"/ident
        end=time.monotonic()+15
        while time.monotonic()<end:
            state=json.loads((folder/"state.json").read_text())
            if state.get("status")=="failed" and state.get("ended"):
                break
            time.sleep(.05)
        else:
            pytest.fail("Synthetic worker did not persist terminal failure.")
        result=client.get(path).json()
        failure={"stage":"consultation_ontology","kind":"ValueError"}
        assert result["status"]=="failed" and result["assessment_failure"]==failure
        assert result["evaluation_attempt"] is None and not result["can_resume"] and not result["report"]
        assert result["usage_missing"] and result["total_tokens"] is None
        private_path=folder/"assessment_failure.json"
        raw=private_path.read_text()
        diagnostic=json.loads(raw)
        assert diagnostic["schema_version"]=="assessment-technical-failure.v1"
        assert diagnostic["generation"]==state["generation"]
        assert diagnostic["stage"]=="consultation_ontology" and diagnostic["stage_state"]=="running"
        assert diagnostic["kind"]=="ValueError" and diagnostic["status"]=="failed"
        assert 1<=len(diagnostic["frames"])<=12
        assert diagnostic["frames"][-1]["module"]=="harness.studio_worker"
        assert diagnostic["frames"][-1]["function"]=="run_assessment_studio_worker"
        assert diagnostic["frames"][-1]["line"]>0
        assert all(set(frame)=={"module","function","line"} for frame in diagnostic["frames"])
        if os.name!="nt":
            assert stat.S_IMODE(private_path.stat().st_mode)==0o600
        assert state["diagnostic"]=={**failure,"receipt_recorded":True}
        public=json.dumps(result)
        for secret in ("FAKE_SECRET_VALUE_8243","/private/source/dataset.csv","EXAMPLE_LABEL",
                       receipt.source.locator, str(folder), "fixture_unexpected_failure"):
            assert secret not in raw and secret not in public and secret not in json.dumps(state)
        assert "frames" not in result["assessment_failure"] and "receipt_recorded" not in result["assessment_failure"]
        assert registry.public_status(handle)["status"]=="claimed"
        assert client.post(path+"/retry").status_code==409 and client.post(path+"/resume").status_code==409
        assert client.post("/api/projects",json=_body(ident,handle)).status_code in (404,409)
        assert private_path.read_text()==raw


def test_private_diagnostic_does_not_overwrite_or_leak_unknown_labels(tmp_path):
    # Even deliberately crafted dynamic class names and stage strings are
    # outside the fixed public diagnostic vocabulary.
    try:
        raise type("FAKE_SECRET_VALUE_8243",(Exception,),{})(_PRIVATE)
    except Exception as exc:
        receipt=_assessment_failure_receipt(exc,generation="a"*32,stage=_PRIVATE,
                                            stage_state=_PRIVATE,terminal="failed")
    assert receipt["stage"]==receipt["stage_state"]=="unknown"
    assert receipt["kind"]=="UnexpectedException"
    assert receipt["frames"]==[]  # test-code frames are not app source coordinates
    assert "FAKE_SECRET_VALUE_8243" not in json.dumps(receipt)
    _record_assessment_failure(tmp_path,receipt)
    with pytest.raises(FileExistsError):
        _record_assessment_failure(tmp_path,{**receipt,"kind":"ValueError"})
    assert json.loads((tmp_path/"assessment_failure.json").read_text())==receipt


def test_public_technical_failure_is_allowlisted_and_does_not_copy_extra_fields():
    view=studio._assessment_details({"assessment_mode":True},{"status":"failed","diagnostic":{
        "stage":"search","kind":"ValueError","raw":_PRIVATE,"frames":[_PRIVATE]}})
    assert view["assessment_failure"]=={"stage":"search","kind":"ValueError"}
    assert "FAKE_SECRET_VALUE_8243" not in json.dumps(view)
    for diag in ({"stage":_PRIVATE,"kind":"ValueError"},{"stage":"search","kind":_PRIVATE},
                 {"stage":[],"kind":"ValueError"}, {"stage":"search","kind":[]}):
        view=studio._assessment_details({"assessment_mode":True},{"status":"failed","diagnostic":diag})
        assert view["assessment_failure"] is None


def _fixture_evaluator_failure(*, project, claim, session):
    from harness.evaluator_failure import EvaluatorProcessFailure
    session.publish(assessment_stage="holdout",assessment_status="running")
    raise EvaluatorProcessFailure("final","final_source_overlap","closed_without_result",True)


def test_studio_public_failure_has_only_allowlisted_evaluator_error_code(tmp_path,monkeypatch):
    registry,receipt,custody=_stores(tmp_path)
    with _start_client(tmp_path,monkeypatch,registry=registry,
                       launcher=assessment_launcher(_fixture_evaluator_failure)) as client:
        ident,draft,staged=_draft(client,tmp_path)
        handle=_register(registry,receipt,custody,ident,staged)
        assert client.post("/api/projects",json=_body(ident,handle)).status_code==200
        folder=tmp_path/"projects"/ident
        end=time.monotonic()+15
        while time.monotonic()<end:
            state=json.loads((folder/"state.json").read_text())
            if state.get("status")=="failed" and state.get("ended"):break
            time.sleep(.05)
        else:pytest.fail("Typed fixture failure not persisted.")
        expected={"stage":"holdout","kind":"EvaluatorProcessFailure","error_code":"final_source_overlap"}
        view=client.get("/api/projects/"+ident).json()
        assert view["assessment_failure"]==expected
        assert state["diagnostic"]=={**expected,"receipt_recorded":True}
        private=json.loads((folder/"assessment_failure.json").read_bytes())
        assert private["evaluator_ledger_status"]=="closed_without_result"
        assert private["evaluator_failure_receipt_recorded"] is True
        assert not view["report"] and not view["can_resume"]
        assert "evaluator_ledger_status" not in view["assessment_failure"]


def test_unrecognised_evaluator_codes_are_not_projected():
    from harness.studio_worker import public_assessment_failure
    from harness.evaluator_failure import EvaluatorProcessFailure
    diag={"stage":"holdout","kind":"EvaluatorProcessFailure","error_code":_PRIVATE}
    assert public_assessment_failure(diag)=={"stage":"holdout","kind":"EvaluatorProcessFailure"}
    error=EvaluatorProcessFailure("final",_PRIVATE, _PRIVATE)
    assert error.error_code=="evaluator_protocol_failed" and error.ledger_status=="unknown"
    assert _PRIVATE not in str(error) and _PRIVATE not in json.dumps(error.envelope())
    assert EvaluatorProcessFailure.from_envelope({**error.envelope(),"raw":_PRIVATE},"final").error_code=="evaluator_protocol_failed"


def _fixture_plan_stop(*, project, claim, session):
    # The app returned a known unsupported-plan outcome, not an exception
    # containing a copied role response or private source detail.
    session.publish(assessment_stage="final_split_plan", assessment_status="evaluation_criteria_unresolved",
                    assessment_reason="unsupported_registered_plan", limitations=[_PRIVATE])
    return 1


def _fixture_budget_stop(*, project, claim, session):
    from harness.studio_worker import _BudgetExhausted
    session.publish(assessment_stage="consultation_ontology", assessment_status="running")
    raise _BudgetExhausted("research_budget_exhausted")


@pytest.mark.parametrize("entrypoint,stage,status,reason,text", [
    (_fixture_plan_stop, "final_split_plan", "evaluation_criteria_unresolved",
        "unsupported_registered_plan", "지원하지"),
    (_fixture_budget_stop, "consultation_ontology", "research_budget_exhausted",
        "research_budget_exhausted", "연구 호출 수"),
])
def test_actual_studio_child_stop_has_safe_stage_and_resource_or_plan_reason(
        tmp_path, monkeypatch, entrypoint, stage, status, reason, text):
    registry, receipt, custody = _stores(tmp_path)
    with _start_client(tmp_path, monkeypatch, registry=registry,
                       launcher=assessment_launcher(entrypoint)) as client:
        ident, _, staged = _draft(client, tmp_path)
        handle = _register(registry, receipt, custody, ident, staged)
        assert client.post("/api/projects", json=_body(ident, handle)).status_code == 200
        folder = tmp_path / "projects" / ident
        end = time.monotonic() + 15
        while time.monotonic() < end:
            state = json.loads((folder / "state.json").read_text())
            if state.get("status") == "failed" and state.get("ended"):
                break
            time.sleep(.05)
        else:
            pytest.fail("Synthetic worker did not persist its terminal research stop.")
        path = "/api/projects/" + ident
        response = client.get(path)
        view = response.json()
        assert view["assessment_stage"] == state["assessment_stage"] == stage
        assert view["assessment_status"] == state["assessment_status"] == status
        assert view["assessment_reason"] == state["assessment_reason"] == reason
        assert view["status"] == "failed" and text in view["error"]
        assert view["evaluation_attempt"] is None and not view["report"] and not view["can_resume"]
        assert not view["official_evaluation"] and not view["official_evaluation_authorized"] and not view["can_predict"]
        events = client.get(path + "/events").text
        assert reason in events and _PRIVATE not in response.text and _PRIVATE not in events
        assert receipt.source.locator not in response.text and receipt.source.locator not in events
        assert registry.public_status(handle)["status"] == "claimed"
        assert client.post(path+"/retry").status_code == 409 and client.post(path+"/resume").status_code == 409
        assert client.post("/api/projects", json=_body(ident, handle)).status_code in (404,409)
