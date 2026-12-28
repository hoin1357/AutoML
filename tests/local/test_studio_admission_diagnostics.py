"""Invented failure IPC/public journal regressions; no source retrieval or score."""
import json

import pytest
from fastapi.testclient import TestClient

from harness._artifact_io import json_bytes
from harness.admission_progress import archive_acquisition_journal_reason, public_admission_reason
from harness.evaluator_failure import (
    ARCHIVE_ACQUIRE_ERROR_CODES, ARCHIVE_SOURCE_LEDGER_STATES, EvaluatorProcessFailure,
)
from harness.archive_admission_runtime import ArchiveAdmissionRuntime
from harness.combined_admission_runtime import CombinedAdmissionRuntime
from test_studio_archive_fixture_e2e import (
    _app_host,_start,_settle_planning,_count,ORIGIN,
)

_PRIVATE="INVENTED_PROTECTED_CELL_FAKE_SOURCE_PATH"
_ID="a"*32


def test_all_fixed_acquire_codes_roundtrip_without_data_or_authority():
    for code in ARCHIVE_ACQUIRE_ERROR_CODES:
        for ledger in ARCHIVE_SOURCE_LEDGER_STATES:
            # The typed IPC status may be unknown. This test checks literal
            # propagation, not whether a real source has been committed.
            error=EvaluatorProcessFailure("acquire",code,ledger,receipt_recorded=True)
            reason=archive_acquisition_journal_reason(error)
            public=ArchiveAdmissionRuntime._public((_ID,"failed",reason,1,0))
            assert public["reason"]==code
            assert public["acquisition_failure"]=={"stage":"acquire","error_code":code,"ledger_status":ledger,
                "failure_receipt_recorded":True,"retry_permitted":False}
            assert isinstance(public["reason_message"],str) and public["reason_message"]
            assert public["project_id"] is None and not public["official_evaluation_authorized"]
            assert public["provider_verified"] is False and public["provider_cost"] is None


def test_untyped_or_mutated_failure_does_not_publish_raw_data_or_custody_state():
    for error in (ValueError(_PRIVATE), EvaluatorProcessFailure("final","final_source_overlap","reserved",True)):
        assert archive_acquisition_journal_reason(error)=="acquiring_failed"
    bound=archive_acquisition_journal_reason(EvaluatorProcessFailure(
        "acquire","archive_acquire_release_failed","committed",False))
    document=json.loads(bound)
    for change in ({"error_code":_PRIVATE},{"ledger_status":_PRIVATE},
                   {"failure_receipt_recorded":_PRIVATE},{"retry_permitted":True},{"stage":"final"}, {"raw":_PRIVATE}):
        mutated={**document,"failure":{**document["failure"],**change}}
        view=ArchiveAdmissionRuntime._public((_ID,"failed",json_bytes(mutated).decode(),1,0))
        assert view["reason"]=="acquiring_failed" and "acquisition_failure" not in view
        assert _PRIVATE not in json.dumps(view)
    for reason in (_PRIVATE, "{"+_PRIVATE):
        result=public_admission_reason("failed",reason,archive=True)
        assert _PRIVATE not in json.dumps(result)
    # A combined/later route cannot wield an archive failure record.
    assert "acquisition_failure" not in CombinedAdmissionRuntime._public((_ID,"failed",bound,1,0))


@pytest.mark.parametrize("kind",[ArchiveAdmissionRuntime,CombinedAdmissionRuntime])
def test_legacy_terminal_and_active_statuses_keep_old_values(kind):
    for status,reason in (("planning",None),("acquiring",None),("staging",None),("started",None),
                           ("cancelled","cancelled"),("deferred","deferred"),("failed","acquiring_failed"),
                           ("failed","interrupted"),("failed","timeout")):
        view=kind._public((_ID,status,reason,2,int(status=="cancelled")))
        assert view["id"]==_ID and view["status"]==status and view["reason"]==reason
        assert view["calls_consumed"]==2 and view["cancel_requested"] is (status=="cancelled")
        assert view["project_id"]==(_ID if status=="started" else None)
        assert "acquisition_failure" not in view
        assert view["official_evaluation_authorized"] is False


@pytest.mark.parametrize("reason",["combined_scope_group_identity_conflict",
    "combined_scope_composite_grain_unsupported","combined_scope_composite_group_unsupported"])
def test_combined_final_unaccepted_plan_reason_has_fixed_public_explanation(reason):
    view=CombinedAdmissionRuntime._public((_ID,"failed",reason,3,0))
    assert view["reason"]==reason and view["reason_message"]
    assert view["project_id"] is None and "acquisition_failure" not in view


@pytest.mark.parametrize("code,state,recorded",[
    ("archive_acquire_fetch_timeout","closed_without_receipt",True),
    ("archive_acquire_release_failed","committed",False),
    ("archive_acquire_metadata_rejected","unknown",True),
    (None,None,False),
])
def test_actual_http_admission_propagates_invented_evaluator_failure_only(tmp_path,monkeypatch,code,state,recorded):
    """Transport adapter fixture; no pretend source reservation is written.

    The real Stage5 child tests separately prove the ledger failure itself.
    Here the full HTTP app/role planner calls the evaluator interface once and
    projects the exact supplied diagnostic instead of raw text or retrying.
    """
    from harness.model_lab import app_archive_evaluator_process as module
    attempted=[]
    class FailingEvaluator:
        def __init__(self,*args,fixture_only):
            assert fixture_only is True
        def acquire_fixture(self,**kwargs):
            attempted.append(1)
            if code is None:raise ValueError(_PRIVATE)
            raise EvaluatorProcessFailure("acquire",code,state,recorded)
        def close(self):pass
    monkeypatch.setattr(module,"ArchiveAppEvaluatorProcess",FailingEvaluator)
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root,_=_app_host(tmp_path)
    with TestClient(app,base_url=ORIGIN,headers={"X-Studio":"1"}) as c:
        ident,start_route,start_body=_start(c)
        view,requests=_settle_planning(c,ident,runtime_root,card.descriptor,[proposal],intake=intake)
        assert view["status"]=="failed" and view["project_id"] is None and view["calls_consumed"]==1
        assert attempted==[1] and len(requests)==1 and _PRIVATE not in json.dumps(view)
        if code is None:
            assert view["reason"]=="acquiring_failed" and "acquisition_failure" not in view
        else:
            assert view["reason"]==code
            assert view["acquisition_failure"]=={"stage":"acquire","error_code":code,"ledger_status":state,
                "failure_receipt_recorded":recorded,"retry_permitted":False}
            assert view["reason_message"]
        assert c.get("/api/archive-admissions/"+ident).json()==view
        assert c.post(start_route,json=start_body).status_code==409
        assert c.get("/api/projects/"+ident).status_code==404
        assert _count(intake,"intakes")==_count(confirmation)==_count(final)==0
        assert attempted==[1]
    # The initialized journal reopens with the precise same reasons; no
    # schema migration, body read, new planner or reacquisition.
    reopened=ArchiveAdmissionRuntime(runtime_root,registry,sources=(card,),initialize=False)
    assert reopened.status(ident)==view
    assert reopened.cards()[0]["available"] is False
