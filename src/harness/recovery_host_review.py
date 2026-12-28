"""Read-only trusted operator review of native non-score checkpoint evidence.

No Library transport, app launch, protected population, new fit or score. The
host selects the exact externally reviewed card, project, native runtime and
phase independently of the checkpoint request. The current version and journal
come from independently pinned Library readback, never the proposal. Only
original native receipts/roles and committed ledger state authorize a derived
transition. Terminal closure/completion are *not* inferred from status.
"""
from dataclasses import dataclass
from pathlib import Path
import os
import sqlite3

from .recovery_epoch_guard import _digest,_id,_need
from .recovery_epoch_journal import RecoveryCheckpointJournal
from .recovery_library_operator import ReviewedTransition
from .recovery_runtime_gate import NativeLoopRecoveryConfig,reviewed_source_intent_sha256,reviewed_card_sha256
from .native_loop_admission_runtime import NativeLoopAdmissionRuntime,_frozen_card,_kind,_private

_STAGES={'source':'planning','intake_committed':'acquiring',
         'confirmation_committed':'confirmation','final_committed':'publication'}
_PREVIOUS={'source':(), 'intake_committed':('source',),
           'confirmation_committed':('source','intake_committed','confirmation'),
           'final_committed':('source','intake_committed','confirmation','confirmation_committed','final')}


@dataclass(frozen=True,repr=False)
class NativeHostReviewContext:
    runtime: NativeLoopAdmissionRuntime
    project_id: str
    wrapper: object
    phase: str

    def __post_init__(self):
        _need(type(self.runtime) is NativeLoopAdmissionRuntime and type(self.phase) is str and self.phase in _STAGES,
              'Only independently supported native non-score phases may be reviewed.')
        _id(self.project_id)
        object.__setattr__(self,'wrapper',_frozen_card(self.wrapper))

    @property
    def source(self):return self.wrapper.base.source

    @property
    def project_directory(self):return _private(_private(self.runtime.private_root)/self.project_id)

    @property
    def bundle(self):return _kind(self.wrapper)=='bundle'

    def verify_current_run(self, *, expected_binding_sha256):
        # Read only; never reconcile (which could write a terminal stage).
        # A late cancel/old process/stage switch is not a new admission.
        registry=self.runtime.registry
        try:
            with registry._transaction(False) as db:
                self.runtime._check_location(db)
                _need(db.execute('SELECT recovery_binding_sha256 FROM identity').fetchall()==[(_digest(expected_binding_sha256),)])
                run=db.execute('SELECT kind,source,authority,stage,cancelled FROM loop16_runs WHERE id=?',
                               (self.project_id,)).fetchone()
                _need(run==(_kind(self.wrapper),self.source.binding_sha256,self.wrapper.expected_planning_sha256,
                           _STAGES[self.phase],0), 'Native phase no longer current.')
                _need(db.execute('SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?',(self.project_id,)).fetchone()
                      ==(reviewed_card_sha256(self.wrapper),))
                _need(set(self.runtime._keys(self.wrapper))=={r[0] for r in db.execute(
                      'SELECT key FROM loop16_aliases WHERE id=?',(self.project_id,))})
                (row,)=self.runtime._rows(db,self.project_id,reconcile=False)
                _need(row[0:3]==(self.project_id,_kind(self.wrapper),_STAGES[self.phase]) and row[4] is False,
                      'Native run not live or cancelled.')
        except (OSError,sqlite3.Error,AttributeError,TypeError,ValueError):
            raise ValueError('native_host_review_run_unverified') from None

    def _verified_prior(self,*,current_version,current_journal,binding,expected_binding_sha256,manifest):
        cfg=self.runtime._recovery
        _need(type(cfg) is NativeLoopRecoveryConfig and cfg.binding==binding and cfg.manifest==manifest
              and cfg.expected_binding_sha256==_digest(expected_binding_sha256)==binding.sha256
              and cfg.expected_store_identity_sha256==binding.sha256)
        cfg.verify_local(self.runtime.registry)
        cfg.check_card(self.wrapper)
        j=current_journal; initial=cfg.journal
        _need(type(j) is RecoveryCheckpointJournal and j.schema_version=='recovery-checkpoint-journal.v2'
              and RecoveryCheckpointJournal.read(j.bytes)==j
              and (j.epoch_id,j.history_manifest_sha256,j.store_identity_sha256)==
                  (binding.epoch_id,binding.manifest_sha256,binding.sha256)
              and type(current_version) is int and current_version>=0
              and j.events[:len(initial.events)]==initial.events
              and current_version-cfg.initial_version==len(j.events)-len(initial.events))
        prior=j.events[len(initial.events):]
        _need(tuple(e.phase for e in prior)==_PREVIOUS[self.phase]
              and all((e.family,e.source_binding_sha256)==(self.source.family,self.source.binding_sha256) for e in prior),
              'Unexpected independent checkpoint sequence for this project.')
        if prior:
            _need(prior[0].evidence_sha256==reviewed_source_intent_sha256(self.project_id,self.wrapper))
        return prior

    def review(self, *, current_version,current_journal,binding,expected_binding_sha256,manifest):
        """Derive exact transition from current native state; no caller evidence hash.

        Requires a fresh caller-pinned current Library read and this original
        runtime on the same live project. A committed result can be read, not
        produced, by this method. Call a second time immediately before CAS.
        """
        try:
            project=self.project_directory
            _need(project.resolve()==project and _private(project/'checkpoint').resolve()==project/'checkpoint')
            prior=self._verified_prior(current_version=current_version,current_journal=current_journal,binding=binding,
                    expected_binding_sha256=expected_binding_sha256,manifest=manifest)
            self.verify_current_run(expected_binding_sha256=expected_binding_sha256)
            if self.phase in ('source','intake_committed'):
                from .recovery_host_intake_review import read_native_host_intake_review
                result=read_native_host_intake_review(project_dir=project,registry=self.runtime.registry,
                         project_id=self.project_id,wrapper=self.wrapper,phase=self.phase,binding=binding,
                         expected_binding_sha256=expected_binding_sha256,manifest=manifest,
                         expected_store_identity_sha256=binding.sha256,current_version=current_version,current_journal=current_journal)
            else:
                result=self._score_committed(project,prior,binding)
            _need(type(result) is ReviewedTransition and (result.phase,result.source_binding_sha256)==
                  (self.phase,self.source.binding_sha256))
            self.verify_current_run(expected_binding_sha256=expected_binding_sha256)
            return result
        except (ValueError,OSError,sqlite3.Error,AttributeError,TypeError,KeyError,IndexError,OverflowError,RecursionError):
            raise ValueError('native_host_transition_unverified') from None

    def _score_committed(self,project,prior,binding):
        from .bundle_actual_audit import _read_private
        from .evaluator_reservation import LedgerState
        from .model_lab import app_native_loop_process as proc
        from .studio_native_loop_publication import NativeLoopPublication
        from ._artifact_io import sha256

        registry=self.runtime.registry; bundle=self.bundle
        root,b,r,a,mode=proc._claim_context(project/'evaluator',registry,self.project_id,bundle=bundle)
        _need(r.source==self.source and b.scope==self.wrapper.planning and a.fixture_only is self.wrapper.base.fixture_only
              and a.planning_sha256==self.wrapper.expected_planning_sha256
              and prior[1].evidence_sha256==r.receipt_sha256
              and prior[1].observed_content_sha256==tuple(sorted(r.content_digests)))
        if self.phase=='confirmation_committed':
            # C is already committed but prefinal has not yet been invoked.
            # Do not require C to pass its threshold: app decides after ACK.
            _need(not os.path.lexists(root/'final.json'))
            c=proc._parse(_read_private(root,'confirmation.json',proc.flat._RECEIPT_LIMIT),bundle=bundle)
            gc=proc.flat._wire_grant({k:getattr(c,k) for k in proc.flat._GRANT_KEYS},'confirmation',r,None)
            proc.flat._verify_measured(c,r,gc,a,mode)
            blob=_read_private(root,'artifact.json',proc.codec.MAX_ARTIFACT_BYTES)
            m=proc._check_manifest(blob,gc,r,b,bundle=bundle)
            _need(m['engine_sha256']==binding.engine_sha256
                  and proc._read_review(root,'confirmation',bundle=bundle)==(proc._review_manifest(m,bundle=bundle),gc)
                  and prior[-1].evidence_sha256==proc.recovery_score_evidence('confirmation',r,m,gc,a,bundle=bundle)
                  and registry._confirmation.state(proc._frozen('confirmation',r,m,gc,a,bundle=bundle))
                            ==LedgerState('committed',c.receipt_sha256))
            proc._role_witness(project/'mailbox',b,r,m,gc,None,bundle=bundle)
            return ReviewedTransition(self.source.binding_sha256,self.phase,c.receipt_sha256)

        # Use the original app's full local Final publication validator, never
        # its HTTP endpoint or a new evaluator. It already checks C+F receipt,
        # actual frozen artifact, original role replay and committed ledgers.
        saved=NativeLoopPublication(self.runtime)._read_verified_local(self.project_id)
        c,f,m=saved['confirmation'],saved['final'],saved['manifest']
        _need(saved['source_receipt']==r and saved['binding']==b and saved['bundle'] is bundle
              and m['engine_sha256']==binding.engine_sha256 and c.artifact_sha256==f.artifact_sha256==sha256(saved['model_bytes']))
        for phase,measurement,spend_index in (('confirmation',c,2),('final',f,4)):
            grant={k:getattr(measurement,k) for k in proc.flat._GRANT_KEYS}
            _need(proc._read_review(root,phase,bundle=bundle)==(proc._review_manifest(m,bundle=bundle),grant)
                  and prior[spend_index].evidence_sha256==proc.recovery_score_evidence(phase,r,m,grant,a,bundle=bundle))
        _need(prior[3].evidence_sha256==c.receipt_sha256 and saved['receipt_sha256']==f.receipt_sha256)
        return ReviewedTransition(self.source.binding_sha256,self.phase,f.receipt_sha256)

    def verify(self,claim,*,binding,expected_binding_sha256,manifest,prior):
        """Operator binding to a claimed proposal; the proposal supplies no proof."""
        current=RecoveryCheckpointJournal.read(prior.content)
        event=RecoveryCheckpointJournal.read(claim.next_journal_bytes).events[-1]
        _need(claim.request_path.absolute().parent==self.project_directory/'checkpoint'
              and (event.family,event.source_binding_sha256,event.phase)==(self.source.family,self.source.binding_sha256,self.phase),
              'Claim differs from independently selected native app run.')
        reviewed=self.review(current_version=prior.version,current_journal=current,binding=binding,
                             expected_binding_sha256=expected_binding_sha256,manifest=manifest)
        reviewed.verify(event)
        return reviewed
