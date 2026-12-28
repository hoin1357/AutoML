"""Read-only native study evidence audit for already committed publication only.

Never creates a transport or evaluator. Never opens study rows. Each original
wire is validated in order against its app template and its predecessor, and
all reported aggregate facts/choices are rebound to the original artifact and
independently verified Confirmation/Final ledger receipts. A digest on its own
does not establish a fresh source, provider identity, or authorization to score.
"""
from contextlib import contextmanager
import os
import re
import stat

from . import _llm_json
from ._artifact_io import json_bytes, sha256
from .broker import dot_equivalence_transport as relay
from . import equivalence_actual_controller as ctrl
from .model_lab.app_equivalence_fixture_process import _open_private_dir


@contextmanager
def _fd(fd):
    try:
        yield fd
    finally:
        os.close(fd)


def _read(fd,name,limit):
    with os.fdopen(os.open(name, os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK, dir_fd=fd), "rb") as s:
        meta=os.fstat(s.fileno())
        ctrl._need(stat.S_ISREG(meta.st_mode) and meta.st_uid==os.geteuid() and meta.st_nlink==1
                   and 0<meta.st_size<=limit,"original_files")
        raw=s.read(limit+1)
        ctrl._need(len(raw)==meta.st_size,"original_files")
        return raw


def _turns(mailbox,binding,*,protocol=relay,turn_type=relay.NativeEquivalenceTurn,stages=None):
    turns={}
    stages=tuple(protocol._ROLES) if stages is None else stages
    with _fd(_open_private_dir(str(mailbox))) as root:
        # Read ONLY the original boxes at the private project mailbox.
        rids=os.listdir(root)
        ctrl._need(len(rids)==len(stages) and all(re.fullmatch("[a-f0-9]{32}",s) for s in rids),"original_files")
        for rid in rids:
            with _fd(os.open(rid,os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECTORY,dir_fd=root)) as box:
                info=os.fstat(box)
                ctrl._need(stat.S_IMODE(info.st_mode)==0o700 and info.st_uid==os.geteuid(),"original_files")
                t=turn_type(*(_read(box,k,n) for k,n in (
                    ("request.json",2_000_000),("response.json",6*binding.scope.max_response_bytes+4096),
                    ("diagnostic.json",16384))))
                req=_llm_json.loads(t.request_json)
                stage=req["native_phase"]
                ctrl._need(req["request_id"]==rid and stage in stages and stage not in turns,"original_files")
                turns[stage]=t
    return turns


def verify_committed_equivalence_decisions(mailbox,saved,binding):
    """Caller first opens BOTH immutable score commitments from the pinned ledgers."""
    try:
        ctrl._need(type(binding) is relay.EquivalenceBinding and saved["binding"] is binding,"source")
        m,artifact=saved["manifest"],saved["model_bytes"]
        r,confirm,final=saved["source_receipt"],saved["confirmation"],saved["final"]
        turns=_turns(mailbox,binding)
        ctrl._need(turns["outer"]==binding.outer_wire and turns["inner"]==binding.inner_wire and
                   m["binding_sha256"]==binding.binding_sha256 and m["source_receipt_sha256"]==r.receipt_sha256 and
                   m["consultation_sha256"]==turns["consultation"].evidence_sha256 and
                   m["ontology_sha256"]==turns["ontology"].evidence_sha256,"source")
        parent=None
        answers,inputs={},{}
        for stage in relay._ROLES:
            t=turns[stage]
            req=_llm_json.loads(t.request_json)
            if stage in ("outer","inner"):
                context=relay._plan_context(binding._doc,stage,binding.outer_plan if stage=="inner" else None)
            elif stage in ("consultation","ontology"):
                context=relay._locked_context(binding._doc,binding,stage)
            else:
                p=_llm_json.loads(req["messages"][-1][1])
                template=(ctrl._search_schema(binding.outer_plan.task) if stage=="search"
                          else ctrl._decision_schema(stage,p["candidate_id"]))
                ctrl.verify_equivalence_research_packet(stage,p,template,binding)
                inputs[stage]=p
                context=relay._context(stage,p,template)
            answers[stage]=relay._replay(t,binding.scope,context,stage,parent)
            parent=t.evidence_sha256
        ctrl._need(all(answers[stage]["action"]=="confirm" for stage in ("consultation","ontology")),"scope")
        from .model_lab.declarative_equivalence_actual_frozen import PINS
        return _review_numeric_decisions(saved,binding,turns,answers,inputs,PINS,"equivalence")
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError,RecursionError):
        raise ValueError("equivalence_actual_original_decisions_unverified") from None


def _review_numeric_decisions(saved,binding,turns,answers,inputs,PINS,namespace):
    m,artifact=saved["manifest"],saved["model_bytes"]
    confirm,final=saved["confirmation"],saved["final"]
    search=answers["search"].copy()
    policy=search.pop("confirmation_policy")
    measured=inputs["freeze"]["search"]
    cid=inputs["freeze"]["candidate_id"]
    names={k:m[k] for k in ("metric_id","estimator_id","rule_id","training_objective")}
    c=ctrl._held(confirm,"confirmation",m["metric_id"])
    ctrl._need(sha256(json_bytes(search))==m["choice_sha256"] and policy==m["confirmation_policy"]
               and ctrl._eligible(policy,c)
               and ctrl._accept(answers["freeze"],"freeze",cid)=="freeze"
               and ctrl._accept(answers["prefinal"],"prefinal",cid)=="evaluate_final"
               and inputs["freeze"]==ctrl._decision_payload("freeze",cid,names,measured,policy)
               and inputs["prefinal"]==ctrl._decision_payload("prefinal",cid,names,c,policy)
               and inputs["search"]["search_profile"]["row_count"]==measured["search_rows"]==m["training_rows"],
               "decision")
    source={k:m[k] for k in set(PINS)-{"engine_sha256","measurement_sha256","selection_sha256","choice_sha256"}}
    measured_pin=sha256(json_bytes(dict(kind=namespace+"-paired-search-measurement.v1",source=source,
        engine=m["engine_sha256"],turn=turns["search"].evidence_sha256,comparison=sha256(json_bytes(measured)),
        choice=m["choice_sha256"],policy=sha256(json_bytes(policy)),candidate_id=cid)))
    ctrl._need(measured_pin==m["measurement_sha256"]==confirm.measurement_sha256==final.measurement_sha256,"measurement")
    artifact_pin=sha256(artifact)
    ctrl._need(confirm.artifact_sha256==final.artifact_sha256==artifact_pin,"artifact")
    for stage,rec in (("freeze",confirm),("prefinal",final)):
        phase="confirmation" if stage=="freeze" else "final"
        decision=dict(kind=namespace+"-decision.v1",stage=stage,measurement=measured_pin,candidate_id=cid,
                      turn=turns[stage].evidence_sha256,action=answers[stage]["action"])
        if stage=="prefinal":
            decision.update(freeze=m["selection_sha256"],artifact=artifact_pin,confirmation=confirm.receipt_sha256)
        decision_pin=sha256(json_bytes(decision))
        if stage=="freeze":
            ctrl._need(decision_pin==m["selection_sha256"]==confirm.selection_sha256==final.selection_sha256,"freeze")
        g=dict(phase=phase,metric=m["metric_id"],artifact_sha256=artifact_pin,search_projection_sha256=m["search_projection_sha256"],
            previous_receipt_sha256=None if stage=="freeze" else confirm.receipt_sha256,selection_sha256=m["selection_sha256"],
            measurement_sha256=measured_pin)
        ctrl._need(all(getattr(rec,k)==v for k,v in g.items()) and rec.grant_sha256==
            sha256(json_bytes(dict(kind=namespace+"-native-score-permit.v1",grant=g,decision=decision_pin))),"permit")
    return measured
