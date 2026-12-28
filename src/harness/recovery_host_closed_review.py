"""Exact original-app closure evidence; no generic failure reconciliation.

A live, explicit settled defer/report can close a family only before any body
or after confirmed intake, with no uncertain score. Neither status alone nor
the checkpoint request supplies evidence. Only role/receipt digests and exact
observed content hashes from an already committed intake leave this review.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import sqlite3

from ._artifact_io import json_bytes,sha256
from .assessment_host import AssessmentHostRegistry
from .equivalence_admission_runtime import _private
from .native_loop_admission_runtime import (
    NativeLoopAdmissionRuntime, VERSION, _frozen_card, _kind,
)
from .native_admission_intent import native_intent_keys
from .recovery_epoch_guard import RecoveryEpochBinding, RecoveryEpochManifest, _digest,_id,_need
from .recovery_epoch_journal import RecoveryCheckpointJournal
from .recovery_checkpoint_mailbox import RecoveryCheckpointMailbox,_version
from .recovery_library_operator import ReviewedTransition
from .recovery_runtime_gate import (
    NativeLoopRecoveryConfig,_local,_journal,_source_keys,_declared_content,
    _require_documentary_aliases,_require_flat_promise,reviewed_source_intent_sha256,
    reviewed_card_sha256,runtime_build_pins,
)
from .recovery_host_intake_review import _fresh_local_source,_read_metadata


@dataclass(frozen=True,repr=False)
class _ClosedProof:
    transition: ReviewedTransition
    outcome: str
    terminal_stage: str
    ordered_roles: tuple[tuple[str,str],...]


def _no_score(ledger,source,keys,observed):
    """No attempt of any status for the source or its exact aliases/content."""
    keys=tuple(sorted(set(keys)|{"content:"+h for h in observed}))
    slots=",".join("?" for _ in keys)
    with ledger._transaction(False) as db:
        _need(db.execute("SELECT 1 FROM attempts WHERE family=?",(source.family,)).fetchone() is None and
              db.execute(f"SELECT 1 FROM aliases WHERE key IN ({slots})",keys).fetchone() is None)


def _read_prebody(root,wrapper,*,bundle):
    from .broker import dot_native_loop_transport as relay
    from .equivalence_actual_audit import _turns
    card=wrapper.base
    docs=(card.metadata,) if bundle else (card.publisher_descriptor,card.descriptor)
    document=relay._document(wrapper.planning,wrapper.expected_planning_sha256,card.source,*docs,
                              accepted_goal=card.accepted_goal,research_mode=card.research_mode)
    stages=(("join",) if bundle else ())+("outer","inner")
    mailbox=_private(root/"mailbox")
    n=len(os.listdir(mailbox))
    _need(1<=n<=len(stages))
    stages=stages[:n]
    typ=relay.NativeBundleLoopTurn if bundle else relay.NativeEquivalenceLoopTurn
    turns=_turns(mailbox,document,turn_type=typ,stages=stages)
    prior={}; parent=None
    for stage in stages:
        ctx=relay._planning_context(document,stage,prior)
        wire=turns[stage]
        answer=relay._replay(wire,document.scope,ctx,stage,parent)
        if stage==stages[-1]:
            _need(answer.get("action")=="defer" and answer.get("plan") is None)
        else:
            _need(answer.get("action")=="propose")
        prior[stage],parent=wire,wire.evidence_sha256
    _need(not os.path.lexists(root/"evaluator"))
    return stages[-1],tuple((s,turns[s].evidence_sha256) for s in stages)


def _post_stages(stage,*,bundle):
    prefix=(("join",) if bundle else ())+("outer","inner")
    if stage in ("consultation","ontology","search"):
        suffix=("consultation","ontology","search")
        return prefix+suffix[:suffix.index(stage)+1]
    _need(type(stage) is str and re.fullmatch(r"decision_[1-8]",stage) is not None)
    return prefix+("consultation","ontology","search")+tuple(
        "decision_"+str(i+1) for i in range(int(stage[9:])))


def _read_postbody(root,registry,wrapper,stage,calls,prior,binding,keys,*,bundle):
    from .broker import dot_native_loop_transport as relay
    from .equivalence_actual_audit import _turns
    from .model_lab import app_native_loop_process as proc
    from .evaluator_reservation import LedgerState
    from .native_loop_audit import _evidence,_selected,load_native_loop_development_report

    card=wrapper.base
    path,b,r,a,mode=proc._claim_context(root/"evaluator",registry,root.name,bundle=bundle)
    _need(r.source==card.source and b.scope==wrapper.planning and
          b.accepted_goal==card.accepted_goal and b.research_mode==card.research_mode and
          a.planning_sha256==wrapper.expected_planning_sha256 and a.fixture_only is card.fixture_only)
    if bundle:
        _need(b.metadata==card.metadata and r.binding==proc.BundleIntakeBinding.from_planning(
            card.source,b,member_aliases=card.member_aliases,ignored_members=card.ignored_members))
    else:
        _need(b.publisher_descriptor==card.publisher_descriptor and b.descriptor==card.descriptor)
        promised=card.normalization.expected_raw_sha256
        _need(promised is None or r.raw_sha256==promised)
    observed=tuple(sorted(r.content_digests))
    intake=prior[1]
    _need(intake.phase=="intake_committed" and intake.evidence_sha256==r.receipt_sha256
          and intake.observed_content_sha256==observed)
    _need(not any(os.path.lexists(path/name) for name in ("final.json","score-final.review.json")))
    _no_score(registry._final,card.source,keys,observed)
    confirmation=None
    if len(prior)==2:
        # A no-score terminal may not have any candidate freeze, score review,
        # receipt, reservation or otherwise uncertain attempt.
        _need(not any(os.path.lexists(path/name) for name in
                      ("artifact.json","confirmation.json","score-confirmation.review.json")))
        _no_score(registry._confirmation,card.source,keys,observed)
        stages=_post_stages(stage,bundle=bundle)
        typ=relay.NativeBundleLoopTurn if bundle else relay.NativeEquivalenceLoopTurn
        turns=_turns(root/"mailbox",b,turn_type=typ,stages=stages)
        answers,inputs=relay.replay_loop_trace(b,[(s,turns[s]) for s in stages])
        if "search" in inputs:
            _need(inputs["search"]["search_profile"]["row_count"]==r.nested.search_rows
                  and inputs["search"]["fold_count"]==b.inner_plan.n_splits)
        terminal=answers[stage]
    else:
        # A completed C is permissible only with the exact durable C receipt,
        # unchanged frozen pair and original explicit prefinal report/defer.
        # Never interpret a threshold failure or evaluate_final as consent
        # to close an uncertain score. No model bytes leave this routine.
        _need(len(prior)==4 and stage=="prefinal")
        ev=_evidence(root/"mailbox",b,r,bundle=bundle,prefinal=True)
        turns,answers,inputs,last,entries,lock,src,engine,chain=ev
        prefix=(("join",) if bundle else ())+("outer","inner","consultation","ontology","search")
        stages=prefix+tuple("decision_"+str(i+1) for i in range(len(entries)))+("prefinal",)
        terminal=answers["prefinal"]
        c=proc._parse(_read_metadata(path,"confirmation.json",proc.flat._RECEIPT_LIMIT),bundle=bundle)
        grant=proc.flat._wire_grant({k:getattr(c,k) for k in proc.flat._GRANT_KEYS},"confirmation",r,None)
        proc.flat._verify_measured(c,r,grant,a,mode)
        artifact=_read_metadata(path,"artifact.json",proc.codec.MAX_ARTIFACT_BYTES)
        m=proc._check_manifest(artifact,grant,r,b,bundle=bundle)
        _selected(ev,m,artifact,c)
        _need(m["engine_sha256"]==binding.engine_sha256 and
              proc._read_review(path,"confirmation",bundle=bundle)==(proc._review_manifest(m,bundle=bundle),grant) and
              prior[2].evidence_sha256==proc.recovery_score_evidence("confirmation",r,m,grant,a,bundle=bundle) and
              prior[3].evidence_sha256==c.receipt_sha256 and
              registry._confirmation.state(proc._frozen("confirmation",r,m,grant,a,bundle=bundle))==
                  LedgerState("committed",c.receipt_sha256))
        confirmation=c.receipt_sha256
    _need(stages[-1]==stage and calls==len(stages)-1)
    action=terminal.get("action")
    _need(action in ("defer","report"))
    outcome="reported" if action=="report" else "deferred"
    development=None
    if outcome=="reported":
        # Only an original committed report-only receipt is accepted. Its
        # verifier also binds the role action, trial chain and any C receipt.
        report=load_native_loop_development_report(root/"mailbox",path,registry,project_id=root.name,bundle=bundle)
        _need(report["binding"]==b and report["source_receipt_sha256"]==r.receipt_sha256 and
              report["confirmation_receipt_sha256"]==confirmation and report["stage"]==stage and
              report["role_action"]=="report")
        development=report["receipt_sha256"]
    else:
        _need(not os.path.lexists(path/"development.json"))
        with registry._transaction(False) as db:
            _need(db.execute("SELECT 1 FROM loop16_development WHERE project_id=?",(root.name,)).fetchone() is None)
    return (outcome,tuple((s,turns[s].evidence_sha256) for s in stages),r.receipt_sha256,a.authority_sha256,
            confirmation,development,observed)


def _closed_proof(*,project_dir,registry,project_id,wrapper,binding,expected_binding_sha256,
                  manifest,expected_store_identity_sha256,current_version,current_journal):
    root=_private(Path(project_dir).absolute())
    _need(root.name==_id(project_id) and type(registry) is AssessmentHostRegistry and
          type(binding) is RecoveryEpochBinding and type(manifest) is RecoveryEpochManifest and
          type(current_journal) is RecoveryCheckpointJournal and
          _version(current_version)>=len(current_journal.events) and
          binding.sha256==_digest(expected_binding_sha256)==_digest(expected_store_identity_sha256))
    _journal(current_journal,binding,expected_store_identity_sha256)
    _need(RecoveryCheckpointJournal.read(current_journal.bytes)==current_journal)
    _local(registry,manifest,binding,binding.manifest_sha256,expected_binding_sha256)
    _need(runtime_build_pins()==(binding.engine_sha256,binding.dependency_sha256))
    wrapper=_frozen_card(wrapper)
    card=wrapper.base; source=card.source; bundle=_kind(wrapper)=="bundle"
    publisher=card.metadata.publisher if bundle else None
    manifest.require_new_source(source,expected_manifest_sha256=binding.manifest_sha256)
    _require_documentary_aliases(source,publisher)
    if not bundle:_require_flat_promise(source,card.normalization)
    promised=_declared_content(source,publisher)
    manifest.require_new_content(promised,expected_manifest_sha256=binding.manifest_sha256)
    keys=tuple(sorted(set(native_intent_keys(source,bundle_publisher=publisher))|_source_keys(source)|
                      {"content:"+h for h in promised}))
    _private(root/"checkpoint"); _private(root/"mailbox")
    card_pin=reviewed_card_sha256(wrapper)
    with registry._transaction(False) as db:
        _need(db.execute("SELECT version,private_root FROM loop16_location").fetchall()==
              [(VERSION,str(_private(root.parent)))] and
              db.execute("SELECT recovery_binding_sha256 FROM identity").fetchall()==[(expected_binding_sha256,)] and
              db.execute("SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?",(project_id,)).fetchone()==(card_pin,) and
              keys==tuple(sorted(r[0] for r in db.execute("SELECT key FROM loop16_aliases WHERE id=?",(project_id,)))))
        run=db.execute("SELECT kind,source,authority,stage,calls,cancelled FROM loop16_runs WHERE id=?",(project_id,)).fetchone()
        _need(run is not None and run[:3]==(_kind(wrapper),source.binding_sha256,wrapper.expected_planning_sha256)
              and run[-1]==0)
        stage,calls=run[3:5]
    # Only exact known parked phase sequences can close. No confirmation or
    # final spend without a committed matching receipt, no closed recovery.
    last=current_journal.events[-1]
    phases={"source":("source",),"intake_committed":("source","intake_committed"),
            "confirmation_committed":("source","intake_committed","confirmation","confirmation_committed")}
    required=phases[last.phase]
    prior=current_journal.events[-len(required):]
    _need(tuple(e.phase for e in prior)==required and
          all((e.family,e.source_binding_sha256)==(source.family,source.binding_sha256) for e in prior) and
          (prior[0].evidence_sha256,prior[0].source_identity_keys)==
          (reviewed_source_intent_sha256(project_id,wrapper),tuple(sorted(_source_keys(source)))))
    if last.phase=="source":
        _need(stage=="planning" and calls==0)
        _fresh_local_source(registry,project_id,keys)
        terminal,roles=_read_prebody(root,wrapper,bundle=bundle)
        outcome="deferred"; receipt=authority=confirmation=development=None; observed=()
    else:
        terminal=stage
        outcome,roles,receipt,authority,confirmation,development,observed=_read_postbody(
            root,registry,wrapper,stage,calls,prior,binding,keys,bundle=bundle)
        manifest.require_new_content(observed,expected_manifest_sha256=binding.manifest_sha256)
    # Pin full original terminal evidence, exact completed intake identities
    # and prior external head. This is stronger than the old status-only
    # v1 closed event, and it is not derived from any checkpoint request.
    evidence=sha256(json_bytes(dict(kind="native-loop-role-terminal.v2",project_id=project_id,
        source_binding_sha256=source.binding_sha256,reviewed_card_sha256=card_pin,
        prior_version=current_version,prior_checkpoint_sha256=current_journal.sha256,
        prior_event_sha256=last.sha256,outcome=outcome,terminal_stage=terminal,ordered_roles=roles,
        intake_receipt_sha256=receipt,authority_sha256=authority,confirmation_receipt_sha256=confirmation,
        development_receipt_sha256=development,observed_content_sha256=observed)))
    result=ReviewedTransition(source.binding_sha256,"closed",evidence,observed)
    nxt=current_journal.next(manifest=manifest,source=source,phase="closed",
                            evidence_sha256=evidence,observed_content_sha256=observed)
    result.verify(nxt.events[-1])
    return _ClosedProof(result,outcome,terminal,roles)


def read_native_host_closed_review(**kwargs):
    """Host-only mechanical read, independent of the checkpoint request."""
    try:return _closed_proof(**kwargs).transition
    except (ValueError,OSError,sqlite3.Error,TypeError,AttributeError,IndexError,KeyError,OverflowError,RecursionError):
        raise ValueError("native_host_closed_review_unverified") from None


def produce_native_closed_review(registry,gate,*,wrapper,authority,project_id,outcome,terminal_stage):
    """Original live app producer; independently replay, then bind live issuer.

    Never opens a body or issues a score. Operator must rederive this same
    proof from its original runtime and external current head before CAS.
    """
    from .recovery_runtime_gate import require_gate_context
    bundle=_kind(wrapper)=="bundle"
    card=wrapper.base
    require_gate_context(registry,gate,source=card.source,
                bundle_publisher=card.metadata.publisher if bundle else None,authority=authority)
    authority.check_live()
    root=gate._directory.parent
    _need(type(gate) is RecoveryCheckpointMailbox and not gate.blocked and gate.waiting_phase is None
          and root.name==project_id and gate._directory==root/"checkpoint"
          and authority._mailbox==root/"mailbox" and authority._terminal)
    p=_closed_proof(project_dir=root,registry=registry,project_id=project_id,wrapper=wrapper,
        binding=gate.binding,expected_binding_sha256=gate.expected_binding_sha256,manifest=gate.manifest,
        expected_store_identity_sha256=gate.expected_store_identity_sha256,current_version=gate.current_version,
        current_journal=gate.journal)
    _need((p.outcome,p.terminal_stage)==(outcome,terminal_stage)
          and tuple(s for s,_ in p.ordered_roles)==tuple(authority._turns)
          and authority.calls_consumed==len(p.ordered_roles)
          and all(authority.stage_evidence(s).evidence_sha256==pin for s,pin in p.ordered_roles))
    authority.check_live()
    return p.transition


@dataclass(frozen=True,repr=False)
class NativeHostClosedReviewContext:
    """Original parked live app context, independently selected before request."""
    runtime: NativeLoopAdmissionRuntime
    project_id: str
    wrapper: object

    def __post_init__(self):
        _need(type(self.runtime) is NativeLoopAdmissionRuntime)
        _id(self.project_id)
        object.__setattr__(self,"wrapper",_frozen_card(self.wrapper))

    @property
    def project_directory(self):return _private(_private(self.runtime.private_root)/self.project_id)

    @property
    def source(self):return self.wrapper.base.source

    @property
    def phase(self):return "closed"

    def verify_current_run(self,*,expected_binding_sha256):
        registry=self.runtime.registry
        gate=self.runtime._gates.get(self.project_id)
        _need(type(gate) is RecoveryCheckpointMailbox and gate.expected_binding_sha256==
              _digest(expected_binding_sha256) and gate.expected_source_binding_sha256==self.source.binding_sha256
              and gate._directory==self.project_directory/"checkpoint" and gate.waiting_phase=="closed" and not gate.blocked)
        with registry._transaction(False) as db:
            self.runtime._check_location(db)
            _need(db.execute("SELECT recovery_binding_sha256 FROM identity").fetchall()==[(expected_binding_sha256,)] and
                  db.execute("SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?",(self.project_id,)).fetchone()==
                      (reviewed_card_sha256(self.wrapper),))
            run=db.execute("SELECT kind,source,authority,stage,cancelled FROM loop16_runs WHERE id=?",
                           (self.project_id,)).fetchone()
            _need(run is not None and run[:3]==(_kind(self.wrapper),self.source.binding_sha256,
                  self.wrapper.expected_planning_sha256) and run[4]==0 and
                  (run[3] in ("planning","consultation","ontology","search","prefinal")
                   or re.fullmatch(r"decision_[1-8]",run[3]) is not None))
            (row,)=self.runtime._rows(db,self.project_id,reconcile=False)
            _need(row[:3]==(self.project_id,_kind(self.wrapper),run[3]) and row[4] is False)

    def review(self,*,current_version,current_journal,binding,expected_binding_sha256,manifest):
        try:
            cfg=self.runtime._recovery
            _need(type(cfg) is NativeLoopRecoveryConfig and cfg.binding==binding and cfg.manifest==manifest and
                  cfg.expected_binding_sha256==_digest(expected_binding_sha256)==binding.sha256 and
                  cfg.expected_store_identity_sha256==binding.sha256)
            cfg.verify_local(self.runtime.registry);cfg.check_card(self.wrapper)
            self.verify_current_run(expected_binding_sha256=expected_binding_sha256)
            gate=self.runtime._gates[self.project_id]
            initial=cfg.journal
            _need(type(current_journal) is RecoveryCheckpointJournal and current_journal.events[:len(initial.events)]==initial.events
                  and current_version-cfg.initial_version==len(current_journal.events)-len(initial.events) and
                  gate.current_version==current_version and gate.checkpoint_sha256==current_journal.sha256)
            result=read_native_host_closed_review(project_dir=self.project_directory,registry=self.runtime.registry,
                    project_id=self.project_id,wrapper=self.wrapper,binding=binding,expected_binding_sha256=expected_binding_sha256,
                    manifest=manifest,expected_store_identity_sha256=binding.sha256,current_version=current_version,
                    current_journal=current_journal)
            self.verify_current_run(expected_binding_sha256=expected_binding_sha256)
            return result
        except (ValueError,OSError,sqlite3.Error,TypeError,AttributeError,IndexError,KeyError,OverflowError,RecursionError):
            raise ValueError("native_host_closed_review_unverified") from None

    def verify(self,claim,*,binding,expected_binding_sha256,manifest,prior):
        current=RecoveryCheckpointJournal.read(prior.content)
        event=RecoveryCheckpointJournal.read(claim.next_journal_bytes).events[-1]
        _need(claim.request_path.absolute().parent==self.project_directory/"checkpoint"
              and (event.family,event.source_binding_sha256,event.phase)==
                  (self.source.family,self.source.binding_sha256,"closed"))
        reviewed=self.review(current_version=prior.version,current_journal=current,binding=binding,
                            expected_binding_sha256=expected_binding_sha256,manifest=manifest)
        reviewed.verify(event)
        return reviewed
