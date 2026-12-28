"""Read-only reconstruction of the original v2 role and measurement chain.

A DEV publication commits a Search-only digest to the existing host registry;
it is not a substitute for a frozen pair or a Final receipt. No method here
obtains a source, fits, scores, approves a permit, or opens a sealed body.
"""
from dataclasses import dataclass,asdict
import os
import re
import sqlite3

from . import _llm_json
from ._artifact_io import sha256,json_bytes
from .broker import dot_native_loop_transport as relay
from . import native_loop_controller as ctrl
from . import native_loop_packets as packets
from . import native_loop_trials as trials
from .bundle_actual_audit import _no_score,_read_private
from .equivalence_actual_audit import _turns,_fd
from .model_lab.app_equivalence_fixture_process import _open_private_dir
from .model_lab import app_native_loop_process as proc
from .model_lab.app_evaluator_process import _write_once

def _need(ok):
    if not ok: raise ValueError("native_loop_audit_scope")


def _ordered(mailbox,b,*,bundle,prefinal):
    prefix=(("join",) if bundle else ())+("outer","inner","consultation","ontology","search")
    typ=relay.NativeBundleLoopTurn if bundle else relay.NativeEquivalenceLoopTurn
    _need(type(b) is (relay.BundleLoopBinding if bundle else relay.EquivalenceLoopBinding))
    with _fd(_open_private_dir(str(mailbox))) as fd: count=len(os.listdir(fd))
    n=count-len(prefix)-int(prefinal)
    _need(1<=n<=trials.MAX_TRIALS)
    stages=prefix+tuple("decision_"+str(i+1) for i in range(n))+(("prefinal",) if prefinal else ())
    turns=_turns(mailbox,b,turn_type=typ,stages=stages)
    answers,inputs=relay.replay_loop_trace(b,[(s,turns[s]) for s in stages])
    _need(all(answers[s]["action"]=="confirm" for s in ("consultation","ontology")))
    return turns,answers,inputs,"decision_"+str(n)


def _public(entries,lock):
    attempts=[]
    for _,_,answer,row in entries:
        recipe=row["recipe"]
        exp=dict(estimator_id=None,objective=None,feature_cols=[],params={},preprocessing={}) if recipe is None else dict(
            estimator_id=recipe["estimator_id"],objective=recipe["training_objective"],feature_cols=recipe["feature_cols"],
            params=recipe["params"],preprocessing=recipe["preprocessing"])
        status="duplicate" if row["reused_from"] is not None else "measured" if row["status"]=="measured" else "failed"
        attempts.append(dict(status=status,candidate_id=row["candidate_id"],error=row["reason_code"] if status=="failed" else None,
            scores=row["search"] if status=="measured" else None,reused_from=row["reused_from"],
            choice=dict(metric_id=lock["metric_id"],rule_id=lock["rule_id"],seed=answer["seed"],experiment=exp)))
    return dict(attempts=attempts)


def _evidence(mailbox,b,r,*,bundle,prefinal):
    turns,answers,inputs,last=_ordered(mailbox,b,bundle=bundle,prefinal=prefinal)
    history=inputs[last]["history"]
    _need(inputs["search"]["search_profile"]["row_count"]==r.nested.search_rows and
          inputs["search"]["fold_count"]==b.inner_plan.n_splits)
    entries=[]
    for i,row in enumerate(history):
        stage="decision_"+str(i) if i else "search"
        t=turns[stage]
        _need(answers[stage]["action"]=="measure")
        entries.append((stage,t.evidence_sha256,answers[stage],row))
    lock=trials.lock_from_search(answers["search"])
    src=ctrl.source_pins(b,r,turns,bundle)
    engine=proc.codec.engine_sha256()
    chain=trials.trial_chain_sha256(src,engine,entries)
    return turns,answers,inputs,last,entries,lock,src,engine,chain


def _freeze(evidence,manifest):
    turns,answers,inputs,last,entries,lock,source,engine,chain=evidence
    freeze=answers[last]
    _need(freeze["action"]=="freeze")
    cid=freeze["candidate_id"]
    choice,names,scores=trials.select_trial(cid,entries)
    measured=ctrl._measurement(chain,cid,choice,scores)
    selection=ctrl._decision(last,cid,turns[last],measured)
    pins=source|dict(trial_chain_sha256=chain,measurement_sha256=measured,selection_sha256=selection,
                     choice_sha256=sha256(json_bytes(choice)),engine_sha256=engine)
    m=manifest
    _need(all(m[k]==v for k,v in (pins|names).items()) and m["confirmation_policy"]==lock["confirmation_policy"])
    return cid,names,scores,measured,selection


def _score_grant(evidence,frozen_selection,artifact_sha256,phase,confirmation=None):
    turns,answers,inputs,last,entries,lock,source,engine,chain=evidence
    cid,names,scores,measured,selection=frozen_selection
    previous=None; decision=selection
    if phase=="final":
        # Reconstruct the exact same Confirmation authorization before using
        # its receipt as the predecessor for the explicit Final decision.
        cgrant=ctrl._grant("confirmation",names["metric_id"],artifact_sha256,source["search_projection_sha256"],None,selection,measured,selection)
        _need(confirmation is not None and all(getattr(confirmation,k)==v for k,v in cgrant.items()))
        c=ctrl.common._held(confirmation,"confirmation",names["metric_id"])
        _need(inputs["prefinal"]==packets.prefinal_packet(cid,names,c,lock["confirmation_policy"])[0]
              and answers["prefinal"]==dict(action="evaluate_final",candidate_id=cid)
              and ctrl.common._eligible(lock["confirmation_policy"],c))
        previous=confirmation.receipt_sha256
        decision=ctrl._decision("prefinal",cid,turns["prefinal"],measured,selection=selection,
                                artifact=artifact_sha256,confirmation=previous)
    else: _need(phase=="confirmation" and confirmation is None)
    return ctrl._grant(phase,names["metric_id"],artifact_sha256,source["search_projection_sha256"],
                       previous,selection,measured,decision)


def verify_native_loop_score_role_witness(mailbox,binding,receipt,manifest,artifact_sha256,grant,*,bundle,confirmation=None):
    """Reconstruct the exact pre-score ordered role decision without scoring.

    Only the original private native mailbox at the exact score boundary is
    accepted: Confirmation ends with freeze; Final ends with evaluate_final.
    Callers independently authenticate the receipt, actual artifact/manifest,
    and (for Final) committed Confirmation against the original immutable
    ledgers. This method replays each original wire and validates the grant
    against those facts, returning no role bodies, recipes or score values.
    It cannot grant authority, open protected populations or advance a phase.
    """
    try:
        _need(type(bundle) is bool and type(grant) is dict and type(artifact_sha256) is str and
              re.fullmatch("[a-f0-9]{64}",artifact_sha256) and grant["phase"] in ("confirmation","final") and
              grant["artifact_sha256"]==artifact_sha256)
        phase=grant["phase"]
        if phase=="final":
            _need(type(confirmation) is (proc.BundleLoopMeasurement if bundle else proc.EquivalenceLoopMeasurement)
                  and confirmation.source_receipt_sha256==receipt.receipt_sha256)
        else: _need(confirmation is None)
        # The existing evaluator's grant/manifest checks also apply offline;
        # the manifest has already been read from the exact artifact by caller.
        proc.flat._wire_grant(grant,phase,receipt,confirmation)
        proc.flat._check_numeric_manifest(manifest,grant,receipt,binding)
        ev=_evidence(mailbox,binding,receipt,bundle=bundle,prefinal=phase=="final")
        turns,answers,inputs,last,entries,lock,source,engine,chain=ev
        checked=_score_grant(ev,_freeze(ev,manifest),artifact_sha256,phase,confirmation)
        _need(checked==grant)
        return ctrl._role_witness(bundle=bundle,turns=turns,freeze_stage=last,cid=answers[last]["candidate_id"],
                                  chain=chain,grant=checked)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,IndexError,OverflowError,RecursionError):
        raise ValueError("native_loop_score_role_witness_unverified") from None


def _selected(evidence,manifest,blob,confirm,final=None):
    turns,answers,inputs,last,entries,lock,source,engine,chain=evidence
    frozen_selection=_freeze(evidence,manifest)
    cid,names,scores,measured,selection=frozen_selection
    model=sha256(blob); c=ctrl.common._held(confirm,"confirmation",names["metric_id"])
    _need(inputs["prefinal"]==packets.prefinal_packet(cid,names,c,lock["confirmation_policy"])[0])
    for phase,rec in (("confirmation",confirm),("final",final)):
        if rec is None: continue
        grant=_score_grant(evidence,frozen_selection,model,phase,confirm if phase=="final" else None)
        _need(all(getattr(rec,k)==v for k,v in grant.items()))
    return dict(search=scores,candidates=_public(entries,lock),candidate_id=cid)


def verify_committed_native_loop_decisions(mailbox,saved,binding,*,bundle=False):
    """Caller first verifies *both* durable scores and their artifact via the process loader."""
    try:
        _need(type(bundle) is bool and saved["binding"] is binding)
        ev=_evidence(mailbox,binding,saved["source_receipt"],bundle=bundle,prefinal=True)
        return _selected(ev,saved["manifest"],saved["model_bytes"],saved["confirmation"],saved["final"])
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError,RecursionError):
        raise ValueError("native_loop_committed_decisions_unverified") from None


@dataclass(frozen=True,slots=True)
class _DevReceipt:
    schema_version:str
    stage:str
    project_id:str
    authority_sha256:str
    binding_sha256:str
    source_receipt_sha256:str
    trial_chain_sha256:str
    terminal_role_sha256:str
    engine_sha256:str
    confirmation_receipt_sha256:str|None

    def __post_init__(self):
        _need(self.schema_version in ("bundle-loop-dev-report.v2","equivalence-loop-dev-report.v2") and
              (self.stage=="prefinal" or re.fullmatch("decision_[1-8]",self.stage)) and re.fullmatch("[a-f0-9]{32}",self.project_id))
        for k,v in asdict(self).items():
            if k.endswith("sha256") and not (v is None and k=="confirmation_receipt_sha256" and self.stage!="prefinal"):
                _need(type(v) is str and re.fullmatch("[a-f0-9]{64}",v))
        _need((self.stage=="prefinal") == (self.confirmation_receipt_sha256 is not None))

    receipt_sha256=property(lambda self:sha256(json_bytes(asdict(self))))


def _read_record(root):
    raw=_read_private(root,"development.json",4096)
    value=_DevReceipt(**_llm_json.loads(raw)); _need(json_bytes(asdict(value))==raw)
    return value


def _dev(mailbox,ctx,record,bundle,registry,cdb,fdb):
    root,b,r,a,mode=ctx
    pre=record.stage=="prefinal"
    _need(record.schema_version==("bundle" if bundle else "equivalence")+"-loop-dev-report.v2"
          and (record.authority_sha256,record.binding_sha256,record.source_receipt_sha256,record.project_id)==
              (a.authority_sha256,b.binding_sha256,r.receipt_sha256,a.project_id))
    _no_score(registry._final,fdb,r)
    _need(not os.path.lexists(root/"final.json"))
    ev=_evidence(mailbox,b,r,bundle=bundle,prefinal=pre)
    turns,answers,inputs,last,entries,lock,src,engine,chain=ev
    _need(record.trial_chain_sha256==chain and record.engine_sha256==engine and record.stage==("prefinal" if pre else last)
          and record.terminal_role_sha256==turns[record.stage].evidence_sha256 and answers[record.stage]["action"]=="report")
    if not pre:
        _no_score(registry._confirmation,cdb,r)
        _need(not any(os.path.lexists(root/n) for n in ("artifact.json","confirmation.json")))
        result=dict(candidates=_public(entries,lock),candidate_id=None)
    else:
        m=proc._parse(_read_private(root,"confirmation.json",proc.flat._RECEIPT_LIMIT),bundle=bundle)
        g=proc.flat._wire_grant({k:getattr(m,k) for k in proc.flat._GRANT_KEYS},"confirmation",r,None)
        proc.flat._verify_measured(m,r,g,a,mode)
        blob=_read_private(root,"artifact.json",proc.codec.MAX_ARTIFACT_BYTES)
        manifest=proc._check_manifest(blob,g,r,b,bundle=bundle)
        fr=proc._frozen("confirmation",r,manifest,g,a,bundle=bundle)
        state=registry._confirmation._read(cdb,fr)
        _need(state is not None and state[2:]==("committed",m.receipt_sha256) and m.receipt_sha256==record.confirmation_receipt_sha256)
        result=_selected(ev,manifest,blob,m)
    # No held scores or prediction capability in a development report.
    return result|dict(status="reported",action="report_dev_results",role_action="report",stage=record.stage,
        source_binding_sha256=b.source_binding_sha256,planning_sha256=b.scope.planning_sha256,receipt_sha256=record.receipt_sha256,
        source_receipt_sha256=r.receipt_sha256,confirmation_receipt_sha256=record.confirmation_receipt_sha256,
        fixture_only=a.fixture_only,binding=b,metric_id=lock["metric_id"],rule_id=lock["rule_id"])


def commit_native_loop_development_report(controller,stage):
    c=controller
    _need(type(c) in (ctrl.ActualBundleLoopController,ctrl.ActualEquivalenceLoopController))
    c._guard()
    e,b,relay,book=c._evaluator,c._binding,c._relay,c._book
    _need(c._spent and c._armed is None and relay._terminal and relay._binding is b and
          e.verify_returned_release(c._release)==c._commit and e._state==("final" if stage=="prefinal" else "confirmation"))
    for k,t in c._turns.items(): _need(relay.turn_evidence(t,k) is t)
    _need(list(c._turns)[-1]==stage and c._turns[stage].answer["action"]=="report")
    r=c._release.source_receipt; a=e._claim; reg=e._registry; root=e.state_dir; bundle=c._bundle
    chain=book.chain_sha256(ctrl.source_pins(b,r,c._turns,bundle),c._engine)
    prev=e.verify_measurement(c._confirmation).receipt_sha256 if stage=="prefinal" else None
    value=_DevReceipt(("bundle" if bundle else "equivalence")+"-loop-dev-report.v2",stage,a.project_id,a.authority_sha256,
              b.binding_sha256,r.receipt_sha256,chain,c._turns[stage].evidence_sha256,c._engine,prev)
    ctx=proc._claim_context(root,reg,a.project_id,bundle=bundle)
    _need(ctx[1:4]==(b,r,a))
    with reg._transaction(True) as db,reg._confirmation._transaction(False) as cdb,reg._final._transaction(False) as fdb:
        verified=_dev(relay._mailbox,ctx,value,bundle,reg,cdb,fdb)
        _need(verified["candidates"]==_public(book.entries,book.lock) and
              db.execute("SELECT 1 FROM loop16_development WHERE project_id=?",(a.project_id,)).fetchone() is None)
        c._guard()
        _write_once(root/"development.json",json_bytes(asdict(value)))
        db.execute("INSERT INTO loop16_development VALUES (?,?)",(a.project_id,value.receipt_sha256))
    return load_native_loop_development_report(relay._mailbox,root,reg,project_id=a.project_id,bundle=bundle)


def load_native_loop_development_report(mailbox,evaluator_dir,registry,*,project_id,bundle=False):
    try:
        _need(type(bundle) is bool)
        ctx=proc._claim_context(evaluator_dir,registry,project_id,bundle=bundle)
        value=_read_record(ctx[0]); _need(value.project_id==project_id)
        with registry._transaction(False) as db,registry._confirmation._transaction(False) as cdb,registry._final._transaction(False) as fdb:
            _need(db.execute("SELECT receipt_sha256 FROM loop16_development WHERE project_id=?",(project_id,)).fetchone()==(value.receipt_sha256,))
            return _dev(mailbox,ctx,value,bundle,registry,cdb,fdb)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError,RecursionError,sqlite3.Error):
        raise ValueError("native_loop_development_report_unverified") from None
