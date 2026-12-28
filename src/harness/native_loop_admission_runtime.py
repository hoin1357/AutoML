"""Explicit v2 admission, shared native intent journal, and read-only restart.

The host must opt in to v2. HTTP cannot supply a locator, model, role callback
or evaluator authority. A spent intent cannot be resumed or reopened.
"""
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path
import secrets
from threading import Thread
from time import time
from uuid import uuid4

import psutil

from .assessment_host import AssessmentHostRegistry
from .equivalence_admission_runtime import EquivalenceApprovedSource, _ID, _private
from .bundle_admission_runtime import BundleApprovedSource
from .native_admission_intent import native_intent_available, native_intent_keys
from .recovery_runtime_gate import (NativeLoopRecoveryConfig, recovery_marked, require_gate_context,
                                    _source_keys, _declared_content, arm_reviewed_source, close_prebody_defer, reviewed_card_sha256, _intent_pin)

VERSION = 'studio-native-research-loop.v2'
ACTIVE = ('planning','acquiring','consultation','ontology','search','freeze','confirmation',
          'prefinal','final','publication',*(f'decision_{i}' for i in range(1,9)))
TERMINAL = ('completed','reported','deferred','failed','cancelled')


def _need(ok):
    if not ok:
        raise ValueError('Invalid native loop admission or publication.')


@dataclass(frozen=True, repr=False)
class EquivalenceLoopApprovedSource:
    base: EquivalenceApprovedSource
    planning: object
    expected_planning_sha256: str
    schema_version: str = VERSION

    def __post_init__(self):
        from .broker.dot_native_loop_transport import EquivalenceLoopPlanningScope
        self._validate(EquivalenceApprovedSource, EquivalenceLoopPlanningScope)

    def _validate(self, base_type, scope_type):
        _need(self.schema_version==VERSION and type(self.base) is base_type and type(self.planning) is scope_type)
        self.base.__post_init__()
        self.planning.__post_init__()
        _need(self.planning.planning_sha256==self.expected_planning_sha256
              and self.base.expected_planning_sha256!=self.expected_planning_sha256
              and asdict(self.planning)==asdict(self.base.planning))


@dataclass(frozen=True, repr=False)
class BundleLoopApprovedSource(EquivalenceLoopApprovedSource):
    base: BundleApprovedSource

    def __post_init__(self):
        from .broker.dot_native_loop_transport import BundleLoopPlanningScope
        self._validate(BundleApprovedSource, BundleLoopPlanningScope)


def _kind(card):
    return 'bundle' if type(card) is BundleLoopApprovedSource else 'equivalence'


def _frozen_card(card):
    _need(type(card) in (EquivalenceLoopApprovedSource, BundleLoopApprovedSource))
    base=card.base
    if _kind(card)=='bundle':
        base=replace(base,metadata=base.metadata.model_copy(deep=True),member_aliases=dict(base.member_aliases))
    else:
        base=replace(base,descriptor=base.descriptor.model_copy(deep=True),
                     publisher_descriptor=base.publisher_descriptor.model_copy(deep=True))
    return replace(card,base=base)


class NativeLoopAdmissionRuntime:
    def __init__(self, private_root, registry, *, sources=(), initialize=False, enable_live_sources=False, recovery=None):
        _need(type(registry) is AssessmentHostRegistry and type(sources) is tuple
              and type(initialize) is bool and type(enable_live_sources) is bool)
        self.private_root=_private(Path(private_root).absolute())
        self.registry=registry
        registry._verify_store_identities()
        _need(recovery is None or type(recovery) is NativeLoopRecoveryConfig)
        self._recovery,self._gates,self._used_pin=recovery,{},False
        if recovery is not None:
            recovery.verify_local(registry)
        elif sources or initialize:
            _need(not recovery_marked(registry))
        # No source, file or worker is opened by this constructor. Marked
        # publication without a fresh external readback never verifies a result.
        self._cards={}
        for original in sources:
            card=_frozen_card(original)
            if card.base.fixture_only or enable_live_sources:
                self._cards[secrets.token_hex(32)]=card
        with registry._transaction(initialize) as db:
            if initialize:
                _need(not any(self.private_root.iterdir()))
                db.execute('CREATE TABLE loop16_location (version TEXT PRIMARY KEY, private_root TEXT NOT NULL)')
                db.execute('INSERT INTO loop16_location VALUES (?,?)',(VERSION,str(self.private_root)))
                db.execute('''CREATE TABLE loop16_runs (id TEXT PRIMARY KEY, kind TEXT NOT NULL, source TEXT NOT NULL,
                    authority TEXT NOT NULL, stage TEXT NOT NULL, calls INTEGER NOT NULL, cancelled INTEGER NOT NULL,
                    pid INTEGER NOT NULL, born REAL NOT NULL, reason TEXT)''')
                db.execute('CREATE TABLE loop16_development (project_id TEXT PRIMARY KEY, receipt_sha256 TEXT NOT NULL)')
                db.execute('CREATE TABLE loop16_aliases (key TEXT PRIMARY KEY, id TEXT NOT NULL)')
                if recovery is not None:
                    db.execute('CREATE TABLE loop17_reviewed (project_id TEXT PRIMARY KEY, card_sha256 TEXT NOT NULL)')
            self._check_location(db)

    def _check_location(self,db):
        _need(db.execute('SELECT version,private_root FROM loop16_location').fetchall()==
              [(VERSION,str(_private(self.private_root)))])

    def _keys(self,card):
        keys=set(native_intent_keys(card.base.source,bundle_publisher=card.base.metadata.publisher
                                   if _kind(card)=='bundle' else None))
        if self._recovery is not None:
            keys.update(_source_keys(card.base.source))
            publisher=card.base.metadata.publisher if _kind(card)=='bundle' else None
            keys.update('content:'+h for h in _declared_content(card.base.source,publisher))
        return tuple(sorted(keys))

    def _available(self,card,db):
        if self._recovery is not None:
            if self._used_pin:return False
            try:
                self._recovery.check_card(card)
            except ValueError:
                return False
        elif recovery_marked(self.registry):
            return False
        return native_intent_available(self.registry,db,self._keys(card))

    def cards(self):
        with self.registry._transaction(False) as db:
            self._check_location(db)
            return [dict(schema_version=VERSION,source_kind=_kind(c),handle=h,name=c.base.display_name,
                         message=c.base.accepted_goal,research_mode=c.base.research_mode,fixture_only=c.base.fixture_only,
                         model=c.planning.model,effort=c.planning.effort,max_calls=c.planning.max_calls,
                         max_seconds=c.planning.max_seconds,available=self._available(c,db),
                         recovery_guarded=self._recovery is not None)
                    for h,c in self._cards.items()]

    def _journal_for(self,pid):
        # Never load untrusted local mailbox responses on restart.
        gate=self._gates.get(pid)
        if gate is not None:return gate.journal
        if self._recovery is None:return None
        return self._recovery.journal

    def require_published_checkpoint(self,pid,*,source,phase,evidence_sha256):
        if self._recovery is None:
            _need(not recovery_marked(self.registry))
            return
        from .source_intake_reservation import ApprovedSource
        from .recovery_runtime_gate import _local
        _need(type(pid) is str and _ID.fullmatch(pid) and phase in
              ('final_committed','confirmation_committed','intake_committed'))
        pin=source.binding_sha256 if type(source) is ApprovedSource else source
        c=self._recovery
        _local(self.registry,c.manifest,c.binding,c.expected_manifest_sha256,c.expected_binding_sha256)
        with self.registry._transaction(False) as db:
            self._check_location(db)
            _need(db.execute('SELECT source FROM loop16_runs WHERE id=?',(pid,)).fetchone()==(pin,))
            reviewed=db.execute('SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?',(pid,)).fetchone()
            _need(reviewed is not None)
            intent=_intent_pin(pid,pin,reviewed[0])
        j=self._journal_for(pid)
        _need(j is not None and any(e.source_binding_sha256==pin and e.phase=='source'
                and e.evidence_sha256==intent for e in j.events) and sum(e.source_binding_sha256==pin and e.phase==phase
                    and e.evidence_sha256==evidence_sha256 for e in j.events)==1)

    def _rows(self,db,ident=None,*,reconcile=True):
        self._check_location(db)
        if ident is not None:
            _need(type(ident) is str and _ID.fullmatch(ident))
        rows=db.execute('SELECT id,kind,stage,calls,cancelled,pid,born FROM loop16_runs'+
                          (' WHERE id=?' if ident else ''),(ident,) if ident else ()).fetchall()
        for key,kind,stage,calls,cancel,pid,born in rows:
            if stage in ACTIVE:
                try: alive=psutil.Process(pid).create_time()==born
                except psutil.NoSuchProcess: alive=False
                if not alive:
                    stage='failed'
                    if reconcile:
                        db.execute("UPDATE loop16_runs SET stage='failed' WHERE id=?",(key,))
            yield key,kind,stage,calls,bool(cancel)

    def active(self):
        with self.registry._transaction(True) as db:
            return any(r[2] in ACTIVE for r in self._rows(db))

    def status(self,ident):
        from .model_lab.bundle_intake_diagnostics import validated_intake_reason,intake_reason_message
        # Polling never takes a writer slot from the committed DEV report.
        with self.registry._transaction(False) as db:
            (key,kind,stage,calls,cancel),=self._rows(db,ident,reconcile=False)
            reason=(validated_intake_reason(db.execute('SELECT reason FROM loop16_runs WHERE id=?',(ident,)).fetchone()[0])
                    if kind=='bundle' and stage=='failed' else None)
            source=db.execute('SELECT source FROM loop16_runs WHERE id=?',(ident,)).fetchone()[0]
        status='staging' if stage in ACTIVE[2:] else 'started' if stage=='completed' else stage
        j=self._journal_for(ident)
        latest=next((e.phase for e in reversed(j.events) if e.source_binding_sha256==source),None) if j else None
        gate=self._gates.get(ident)
        return dict(schema_version=VERSION,id=key,source_kind=kind,status=status,stage=stage,reason=reason,
                    recovery_guarded=self._recovery is not None or recovery_marked(self.registry),
                    checkpoint_phase=latest,checkpoint_blocked=bool(gate and gate.blocked),
                    checkpoint_waiting_phase=gate.waiting_phase if gate else None,
                    reason_message=intake_reason_message(reason),calls_consumed=calls,cancel_requested=cancel,
                    project_id=key if status in ('started','reported') else None,
                    official_evaluation_authorized=False,provider_verified=False,usage_available=False)

    def cancel(self,ident):
        with self.registry._transaction(True) as db:
            (_,_,stage,_,_),=self._rows(db,ident)
            if stage in ACTIVE:
                db.execute('UPDATE loop16_runs SET cancelled=1 WHERE id=?',(ident,))
        return self.status(ident)

    def _stage(self,ident,stage,calls,reason=None):
        _need(stage in (*ACTIVE,*TERMINAL) and type(calls) is int and 0<=calls<=24)
        with self.registry._transaction(True) as db:
            self._check_location(db)
            cur=db.execute("UPDATE loop16_runs SET stage=?,calls=max(calls,?),reason=? WHERE id=? AND stage NOT IN (?,?,?,?,?)",
                           (stage,calls,reason,ident,*TERMINAL))
            _need(cur.rowcount==1)

    def begin(self,handle,*,name,message,research_mode,consent,storage):
        from . import studio_lifecycle as life
        _need(type(handle) is str and type(name) is str and 0<len(name.strip())<=80 and consent is True)
        wrapper=self._cards.get(handle)
        _need(wrapper is not None)
        card=wrapper.base
        _need(message==card.accepted_goal and research_mode==card.research_mode)
        if self._recovery is not None:
            self._recovery.verify_local(self.registry)
        else:
            _need(not recovery_marked(self.registry))
        ident,kind=uuid4().hex,_kind(wrapper)
        with self.registry._transaction(True) as db:
            _need(not any(r[2] in ACTIVE for r in self._rows(db)) and self._available(wrapper,db))
            db.execute("INSERT INTO loop16_runs VALUES (?,?,?,?,'planning',0,0,?,?,NULL)",
                       (ident,kind,card.source.binding_sha256,wrapper.expected_planning_sha256,
                        os.getpid(),psutil.Process().create_time()))
            db.executemany('INSERT INTO loop16_aliases VALUES (?,?)',((k,ident) for k in self._keys(wrapper)))
            # One new project per independently verified opening snapshot.
            # After failure, even before send, no implicit refresh or retry.
            if self._recovery is not None:
                db.execute('INSERT INTO loop17_reviewed VALUES (?,?)',(ident,reviewed_card_sha256(wrapper)))
                self._used_pin=True
        try:
            folder=Path(storage)/ident
            (self.private_root/ident).mkdir(mode=0o700)
            folder.mkdir(mode=0o700)
            desc=card.metadata.publisher.fact.descriptor if kind=='bundle' else card.publisher_descriptor
            life.save(folder/'meta.json',dict(id=ident,name=name.strip(),filename=card.display_name,created=time(),
                profile=dict(id=ident,filename=card.display_name,columns=[c.name for c in desc.columns],
                             dates=[],ids=[],warnings=[]),
                message=message,research_mode=research_mode,assessment_mode=True,native_loop_version=VERSION,
                provider='dot-native-loop-mailbox',execution_kind='trusted_native_loop_assessment',
                model=wrapper.planning.model,effort=wrapper.planning.effort,max_calls=wrapper.planning.max_calls,
                max_seconds=wrapper.planning.max_seconds,final_capable=True))
            life.save(folder/'state.json',dict(status='running',messages=[],tokens=0,turn=0,offer=False))
            Thread(target=self._run,args=(ident,wrapper,folder),daemon=True).start()
        except Exception:
            self._stage(ident,'failed',0)
            raise
        return self.status(ident)

    def _run(self,ident,wrapper,folder):
        from . import studio_lifecycle as life
        relay=evaluator=gate=None
        card,p,directory=wrapper.base,wrapper.planning,self.private_root/ident
        def cancelled():
            with self.registry._transaction(False) as db:
                self._check_location(db)
                return db.execute('SELECT cancelled FROM loop16_runs WHERE id=?',(ident,)).fetchone()!=(0,)
        def stage(value):
            self._stage(ident,value,relay.calls_consumed)
        last,reason='failed',None
        try:
            from .broker.dot_native_loop_transport import DotBundleLoopTransport,DotEquivalenceLoopTransport
            from .native_loop_controller import ActualBundleLoopController,ActualEquivalenceLoopController
            from .model_lab import app_native_loop_process as proc,declarative_native_loop_registry as reg
            from .studio_native_loop_publication import NativeLoopPublication
            bundle=_kind(wrapper)=='bundle'
            if self._recovery is not None:
                self._recovery.verify_local(self.registry)
                self._recovery.check_card(wrapper)
                gate=self._recovery.open_mailbox(directory/'checkpoint',source=card.source,cancelled=cancelled)
                self._gates[ident]=gate
            # No planning role may run before history, current epoch, reviewed
            # card + constituent roster, and source-pinned journal agree.
            if gate is None:require_gate_context(self.registry,None,source=card.source)
            transport=DotBundleLoopTransport if bundle else DotEquivalenceLoopTransport
            docs=(dict(metadata=card.metadata) if bundle else
                  dict(publisher_descriptor=card.publisher_descriptor,descriptor=card.descriptor))
            relay=transport(directory/'mailbox',scope=p,expected_planning_sha256=wrapper.expected_planning_sha256,
                            source=card.source,accepted_goal=card.accepted_goal,research_mode=card.research_mode,
                            cancelled=cancelled,**docs)
            if gate is not None:
                arm_reviewed_source(self.registry,gate,config=self._recovery,wrapper=wrapper,authority=relay,project_id=ident)
            binding=relay.run_planning()
            relay.check_live()
            stage('acquiring')
            evaluator_cls=proc.ActualBundleLoopEvaluator if bundle else proc.ActualEquivalenceLoopEvaluator
            inputs=(dict(member_aliases=card.member_aliases,ignored_members=card.ignored_members) if bundle else
                    dict(normalization=card.normalization))
            evaluator=evaluator_cls(registry=self.registry,state_dir=directory/'evaluator',authority=relay,
                         approved_publisher_host=card.approved_publisher_host,enable_actual=not card.fixture_only,
                         test_transport=card.fixture_bytes,recovery_gate=gate,**inputs)
            release=evaluator.acquire(binding=binding)
            relay.check_live()
            register=reg.register_bundle_loop if bundle else reg.register_equivalence_loop
            claim=reg.claim_bundle_loop if bundle else reg.claim_equivalence_loop
            ticket=register(self.registry,draft_id=ident,project_id=ident,receipt=release.source_receipt,
                            planning_session=relay,expected_binding_sha256=binding.binding_sha256)
            evaluator.bind_claim(claim(self.registry,ticket['handle'],draft_id=ident,project_id=ident,
                                 search_sha256=release.search_view.search_sha256,approved_scope_sha256=p.approved_scope_sha256))
            controller=ActualBundleLoopController if bundle else ActualEquivalenceLoopController
            result=controller(relay=relay,evaluator=evaluator,binding=binding,release=release,on_stage=stage).run()
            summary=result.public_summary()
            status=summary['status']
            if status=='completed':
                stage('publication')
                pub=NativeLoopPublication(self)
                saved=pub._read_verified_local(ident) if gate else pub.read(ident)
                _need(saved['final']==result.final_receipt and saved['model_bytes']==result.artifact)
                if gate is not None:
                    require_gate_context(self.registry,gate,source=card.source,authority=relay)
                    gate.checkpoint(source=card.source,phase='final_committed',
                                    evidence_sha256=result.final_receipt.receipt_sha256)
                    pub.read(ident) # original local publication with external proof; NOT a completion or restart check
            else:
                _need(status in ('deferred','reported') and result.artifact is None and result.final_receipt is None)
                if status=='reported':
                    NativeLoopPublication(self).read_development(ident)
            if gate is not None and status in ('deferred','reported'):
                # A threshold/technical terminal is not an explicit role
                # closure. Preserve the controller's status, but leave its
                # independent checkpoint unresolved. Never turn a failure
                # or an evaluate_final choice into a close.
                if relay._terminal:
                    from .recovery_host_closed_review import produce_native_closed_review
                    change=produce_native_closed_review(self.registry,gate,wrapper=wrapper,authority=relay,
                                project_id=ident,outcome=status,terminal_stage=summary['stage'])
                    gate.checkpoint(source=card.source,phase='closed',evidence_sha256=change.evidence_sha256,
                                    observed_content_sha256=change.observed_content_sha256)
                else:
                    _need(status=='deferred' and summary.get('reason')=='confirmation_threshold_not_met')
            last=status
        except Exception as exc:
            with suppress(Exception):
                from .model_lab.bundle_intake_diagnostics import public_intake_reason
                if _kind(wrapper)=='bundle':
                    reason=public_intake_reason(exc)
                if cancelled():
                    last='cancelled'
                elif gate is not None and relay is not None and evaluator is None and not gate.blocked:
                    # Some planning transports hit their bounded phase end
                    # after an explicit defer. Verify the original settled wire
                    # rather than treating every planning exception as a defer.
                    close_prebody_defer(self.registry,gate,authority=relay,project_id=ident)
                    last='deferred'
                elif gate is None and getattr(exc,'code',None)=='equivalence_native_deferred':
                    last='deferred'
        finally:
            if evaluator is not None:
                with suppress(Exception): evaluator.close()
            try:
                self._stage(ident,last,relay.calls_consumed if relay is not None else 0,reason if last=='failed' else None)
            finally:
                public={'reported':'development_report_completed','completed':'completed','cancelled':'cancelled'}.get(last,'failed')
                life.save(folder/'state.json',dict(status=public,messages=[],turn=0,tokens=0,offer=False))
