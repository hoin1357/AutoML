"""Read-only terminal completion review for the original marked native app.

No request-supplied digest, new prediction, score, source access, archive
creation, connector write or journal append is performed here. Completion
requires exact app-owned published evidence, independent new-input and serving
restart evidence, and independently verified private archive residency.

Legacy outputs without the exact submitted-input record are not proof. Merely
changing boot IDs or re-creating a Python runtime is not a genuine restart.
Actual completion requires the original supervisor's live authenticated
restart evidence and the exact v3 persisted prediction input; the old invented
fixture observation cannot be used for actual sources. External input origin
and private scope evidence must still be independently authenticated by the
trusted host; neither simulated native results nor a digest alone prove them.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
import io
import os
from pathlib import Path
import sqlite3
import stat
from zipfile import ZipFile,BadZipFile,ZIP_DEFLATED,ZipInfo

from .native_loop_admission_runtime import NativeLoopAdmissionRuntime,_frozen_card,_kind
from .recovery_archive_connector_review import PrivateArchivePin,PrivateArchiveScopeEvidence,verify_archive_connector_readback
from .recovery_checkpoint_mailbox import ClaimedCheckpoint,_directory
from .recovery_epoch_guard import RecoveryEpochBinding,RecoveryEpochManifest,_need,_id,_digest
from .recovery_epoch_journal import RecoveryCheckpointJournal,_canonical,_hash,_fixture_only_source
from .recovery_library_operator import ReviewedTransition,LibraryReadback
from .recovery_publication_backup import (ArchivedPublication,PreRestartObservation,_csv,_prediction_inventory,
                                         _serving_pins,_verify_supervised_restart)
from .recovery_runtime_gate import NativeLoopRecoveryConfig,reviewed_card_sha256,reviewed_source_intent_sha256
from .studio_native_loop_publication import NativeLoopPublication


class CompletionEvidenceUnsupported(ValueError):
    """No authenticated native process/request witness currently available."""


@dataclass(frozen=True,slots=True,repr=False)
class InventedHostCompletionObservation:
    """Explicit synthetic-test host transcript, not a real process attestation.

    Supplied by the fixture host which observed exactly one fresh label-free
    input and recorded the original returned prediction before re-opening the
    app. Neither a caller-supplied boot ID nor this type can prove production
    process restart or genuine freshness. Actual-source callers are refused.
    """
    before:PreRestartObservation
    before_sha256:str
    new_input:bytes
    prediction_ids_before:tuple[str,...]
    returned_prediction_id:str
    returned_rows:int
    new_boot_id:str
    restart_proof_sha256:str

    def __post_init__(self):
        b=self.before
        _need(type(b) is PreRestartObservation and b.synthetic is True
              and b.sha256==_digest(self.before_sha256) and type(self.new_input) is bytes
              and 0<len(self.new_input)<=70_000_000 and _hash(self.new_input)==b.prediction_input_sha256)
        _need(type(self.prediction_ids_before) is tuple and len(self.prediction_ids_before)<=50000
              and all(_id(p) for p in self.prediction_ids_before)
              and len(set(self.prediction_ids_before))==len(self.prediction_ids_before)
              and _id(self.returned_prediction_id)==b.prediction_id and b.prediction_id not in self.prediction_ids_before
              and type(self.returned_rows) is int and 0<self.returned_rows<=50000
              and self.prediction_ids_before==b.prediction_ids_before and self.returned_rows==b.prediction_rows)
        _need(_id(self.new_boot_id)!=b.boot_id)
        _digest(self.restart_proof_sha256)


@dataclass(frozen=True,slots=True,repr=False)
class SupervisedHostCompletionObservation:
    """Original live supervisor observation plus independent input provenance.

    The exact original before object must be the supervisor's retained live
    observation, tied to the actual HTTP serving process, persisted submitted
    input and post-exit restart witness. No arbitrary boolean restart callback
    is supported. Input freshness remains separate and must be independently
    authenticated again by the trusted host at each review.
    """
    before:PreRestartObservation
    before_sha256:str
    new_input:bytes
    new_boot_id:str
    restart_proof_sha256:str
    supervisor:object
    restart_evidence:object
    verify_fresh_input:object

    def __post_init__(self):
        from .recovery_serving_process import TrustedServingSupervisor,ServingRestartEvidence
        b=self.before
        _need(type(b) is PreRestartObservation and b.sha256==_digest(self.before_sha256)
              and type(self.new_input) is bytes and 0<len(self.new_input)<=70_000_000
              and _hash(self.new_input)==b.prediction_input_sha256 and _id(self.new_boot_id)!=b.boot_id
              and type(self.supervisor) is TrustedServingSupervisor and type(self.restart_evidence) is ServingRestartEvidence
              and self.restart_evidence.sha256==_digest(self.restart_proof_sha256) and callable(self.verify_fresh_input))

    @property
    def prediction_ids_before(self): return self.before.prediction_ids_before
    @property
    def returned_prediction_id(self): return self.before.prediction_id
    @property
    def returned_rows(self): return self.before.prediction_rows

    def verify(self,source,binding,journal,current_version):
        b=self.before
        _need(b.source_binding_sha256==source.binding_sha256 and b.checkpoint_version==current_version
              and self.verify_fresh_input(source,b.prediction_input_sha256,b.input_origin_sha256) is True,
              'Independent genuine new-input origin is not established again.')
        pins=_serving_pins(b.project_id,source,binding,journal,current_version)
        _verify_supervised_restart(self.supervisor,self.restart_evidence,b,self.new_boot_id,self.restart_proof_sha256,pins)


@dataclass(frozen=True,slots=True,repr=False)
class NativeCompletionArchiveEvidence:
    """Trusted host's original native backup transfer and current scope reader.

    The earlier `read_current_metadata` and boolean `current_private_scope`
    ports remain for invented fixtures only. The available native Library
    metadata does not establish authoritative current owner-private ACLs.
    Actual completion cannot infer such approval from a digest or callback.
    The verifier only reads evidence and rechecks bytes, never re-uploads or
    repeats connector materialization. No actual connector is called here.
    """
    pin:PrivateArchivePin
    creation_result:dict
    materialize_args:dict
    materialize_result:dict
    materialized_bytes:bytes
    installed_xattrs:list
    installed_path:str
    scope_evidence:PrivateArchiveScopeEvidence
    read_current_metadata:object
    current_private_scope:object

    def __post_init__(self):
        _need(type(self.pin) is PrivateArchivePin and type(self.scope_evidence) is PrivateArchiveScopeEvidence
              and callable(self.read_current_metadata) and callable(self.current_private_scope))

    def verify(self,original_bytes,*,actual=False):
        _need(type(actual) is bool)
        if actual:
            raise CompletionEvidenceUnsupported('Actual archive review unavailable: no authenticated authoritative current owner-private ACL observation is supported.')
        return verify_archive_connector_readback(self.pin,creation_result=self.creation_result,
                    current_metadata=self.read_current_metadata(self.pin),materialize_args=self.materialize_args,
                    materialize_result=self.materialize_result,materialized_bytes=self.materialized_bytes,
                    original_bytes=original_bytes,installed_xattrs=self.installed_xattrs,installed_path=self.installed_path,
                    scope_evidence=self.scope_evidence,current_private_scope=self.current_private_scope)


def _private_archive_bytes(path,expected_size):
    from .recovery_metadata_snapshot import _plain
    p=_plain(path)
    _need(type(expected_size) is int and 0<expected_size<=150_000_000)
    with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as stream:
        before=os.fstat(stream.fileno())
        _need(stat.S_ISREG(before.st_mode) and before.st_uid==os.geteuid() and before.st_nlink==1
              and not before.st_mode&0o077 and before.st_size==expected_size)
        raw=stream.read(expected_size+1)
        after=os.fstat(stream.fileno())
        _need(len(raw)==after.st_size==expected_size and before.st_ino==after.st_ino and before.st_dev==after.st_dev
              and before.st_mtime_ns==after.st_mtime_ns and before.st_ctime_ns==after.st_ctime_ns)
        return raw


def _exact_members(raw,expected):
    # Fixed archive allowlist; never extract a file, open a nested member or
    # parse a model/receipt supplied by an archive. Match trusted app bytes.
    with ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist()
        _need(len(names)==len(expected) and set(names)==set(expected))
        for member in z.infolist():
            want=expected[member.filename]
            _need(not member.is_dir() and not member.flag_bits&1 and member.file_size==len(want)
                  and stat.S_IFMT(member.external_attr>>16) in (0,stat.S_IFREG))
            with z.open(member,'r') as entry:
                _need(entry.read(len(want)+1)==want)
    # The existing app writes a fixed, deterministic sorted ZIP of those
    # app-authenticated bytes. Reject prepended/appended material, arbitrary
    # ZIP comments, gaps and alternate envelopes that a member-only check
    # would miss. This is an in-memory verification reference for fixtures,
    # not another archive file or a new upload.
    with io.BytesIO() as canonical:
        with ZipFile(canonical,'w') as z:
            for name,body in sorted(expected.items()):
                inf=ZipInfo(name);inf.compress_type=ZIP_DEFLATED;z.writestr(inf,body)
        _need(canonical.getvalue()==raw,'Archive envelope differs from original allowlisted app serialization.')


@dataclass(frozen=True,slots=True,repr=False)
class NativeHostCompletionReviewContext:
    """Trusted host-selected project, independent mailbox and terminal review.

    `review` reconstructs the exact terminal digest from original native state
    and independently verified archive evidence. `verify` additionally binds
    it to the claimed checkpoint and its previously externally read journal.
    Both are read-only and can be repeated before dispatch without consuming a
    one-shot connector operation. The operator still owns durable CAS.
    """
    runtime:NativeLoopAdmissionRuntime
    project_id:str
    wrapper:object
    completion_directory:Path
    archived:ArchivedPublication
    observation:InventedHostCompletionObservation|SupervisedHostCompletionObservation
    archive_evidence:NativeCompletionArchiveEvidence

    def __post_init__(self):
        _need(type(self.runtime) is NativeLoopAdmissionRuntime)
        _id(self.project_id)
        object.__setattr__(self,'wrapper',_frozen_card(self.wrapper))
        if self.wrapper.base.fixture_only is not True and type(self.observation) is not SupervisedHostCompletionObservation:
            raise CompletionEvidenceUnsupported('Actual completion requires an authenticated original prediction-input and genuine serving-process restart witness.')
        if self.wrapper.base.fixture_only: _fixture_only_source(self.source)
        _need(type(self.observation) in (InventedHostCompletionObservation,SupervisedHostCompletionObservation)
              and type(self.archived) is ArchivedPublication
              and type(self.archive_evidence) is NativeCompletionArchiveEvidence
              and self.observation.before.project_id==self.project_id
              and self.observation.before.source_binding_sha256==self.source.binding_sha256
              and self.archived.source_binding_sha256==self.source.binding_sha256
              and self.archived.synthetic is self.observation.before.synthetic is self.wrapper.base.fixture_only)
        if self.wrapper.base.fixture_only is not True:
            raise CompletionEvidenceUnsupported('Actual completion unavailable: authoritative current owner-private archive ACL proof is not supported.')
        pin=self.archive_evidence.pin
        _need((pin.source_binding_sha256,pin.archive_sha256,pin.witness_sha256)==
              (self.source.binding_sha256,self.archived.archive_sha256,self.archived.witness_sha256)
              and Path(self.archived.path).name==pin.basename)
        p=Path(self.completion_directory).absolute()
        _directory(p,create=False)
        _need(p==p.resolve())
        object.__setattr__(self,'completion_directory',p)

    @property
    def source(self): return self.wrapper.base.source

    @property
    def bundle(self): return _kind(self.wrapper)=='bundle'

    def _verified_prior(self,*,current_version,current_journal,binding,expected_binding_sha256,manifest):
        rt=self.runtime; c=rt._recovery;j=current_journal
        _need(type(c) is NativeLoopRecoveryConfig and type(binding) is RecoveryEpochBinding and type(manifest) is RecoveryEpochManifest
              and type(j) is RecoveryCheckpointJournal and j.schema_version=='recovery-checkpoint-journal.v2'
              and j==RecoveryCheckpointJournal.read(j.bytes) and c.binding==binding and c.manifest==manifest
              and c.expected_binding_sha256==_digest(expected_binding_sha256)==binding.sha256==c.expected_store_identity_sha256
              and type(current_version) is int and current_version>=len(j.events) and current_version==c.initial_version
              and c.journal==j and rt._journal_for(self.project_id)==j
              and not rt._cards and not rt._gates and not c.reviewed_cards,
              'Require exact current independently pinned read-only app snapshot; old launch-enabled runtime is not sufficient.')
        c.verify_local(rt.registry)
        prior=j.events[-6:]
        _need(tuple(e.phase for e in prior)==('source','intake_committed','confirmation','confirmation_committed','final','final_committed')
              and all((e.family,e.source_binding_sha256)==(self.source.family,self.source.binding_sha256) for e in prior)
              and prior[0].evidence_sha256==reviewed_source_intent_sha256(self.project_id,self.wrapper)
              and prior[-1].evidence_sha256==self.observation.before.final_receipt_sha256
              and self.observation.before.checkpoint_version==current_version,
              'Source already closed/completed, not the current Final, or prior scope differs.')
        with rt.registry._transaction(False) as db:
            rt._check_location(db)
            _need(db.execute('SELECT recovery_binding_sha256 FROM identity').fetchall()==[(binding.sha256,)]
                  and db.execute('SELECT kind,source,authority,stage,cancelled FROM loop16_runs WHERE id=?',(self.project_id,)).fetchone()==
                      (_kind(self.wrapper),self.source.binding_sha256,self.wrapper.expected_planning_sha256,'completed',0)
                  and db.execute('SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?',(self.project_id,)).fetchone()==
                      (reviewed_card_sha256(self.wrapper),)
                  and {r[0] for r in db.execute('SELECT key FROM loop16_aliases WHERE id=?',(self.project_id,))}==set(rt._keys(self.wrapper)),
                  'Original native app run/card is missing, cancelled or differs.')
        if type(self.observation) is SupervisedHostCompletionObservation:
            self.observation.verify(self.source,binding,j,current_version)
        else: _need(self.wrapper.base.fixture_only is True)
        return prior

    def _app_members(self,binding,prior,journal):
        from .model_lab import app_native_loop_process as proc
        p=NativeLoopPublication(self.runtime);pid=self.project_id;o=self.observation;b=o.before
        v=p.read(pid) # original native app validator verifies C/F/ledger and ordered roles
        r=v['source_receipt']; c,f,m=v['confirmation'],v['final'],v['manifest']
        expected_transport='invented_test_transport' if b.synthetic else 'approved_publisher_https'
        _need(v['bundle'] is self.bundle and r.source==self.source and v['binding'].scope==self.wrapper.planning
              and v['receipt_sha256']==f.receipt_sha256==b.final_receipt_sha256
              and c.transport_kind==f.transport_kind==expected_transport and b.synthetic is self.wrapper.base.fixture_only
              and f.artifact_sha256==c.artifact_sha256==_hash(v['model_bytes'])==b.frozen_sha256
              and m['engine_sha256']==binding.engine_sha256 and prior[1].evidence_sha256==r.receipt_sha256
              and prior[1].observed_content_sha256==tuple(sorted(r.content_digests))
              and prior[3].evidence_sha256==c.receipt_sha256)
        root,plan,receipt,authority,mode=proc._claim_context(p._directory(pid)/'evaluator',self.runtime.registry,pid,bundle=self.bundle)
        _need(receipt==r and plan==v['binding'] and authority.fixture_only is b.synthetic)
        for phase,measurement,index in (('confirmation',c,2),('final',f,4)):
            grant={k:getattr(measurement,k) for k in proc.flat._GRANT_KEYS}
            _need(proc._read_review(root,phase,bundle=self.bundle)==(proc._review_manifest(m,bundle=self.bundle),grant)
                  and prior[index].evidence_sha256==proc.recovery_score_evidence(phase,r,m,grant,authority,bundle=self.bundle))
        report=p.report(pid,'markdown')[0]; template=p.report(pid,'template')[0]
        prediction=p.report(pid,b.prediction_id)[0]
        _need(_hash(report)==b.report_sha256 and _hash(template)==b.input_template_sha256 and _hash(prediction)==b.prediction_sha256)
        kind='bundle_fact_csv' if self.bundle else 'flat_feature_csv'
        _need(b.prediction_input_kind==kind and p.verify_prediction_input(pid,b.prediction_id,
              expected_input_sha256=b.prediction_input_sha256,expected_kind=kind)==b.prediction_record_sha256)
        headers=list(_csv(template)); rows=_csv(o.new_input)
        _need(len(headers)==1 and headers[0] and next(rows,None)==headers[0] and m['target_col'] not in headers[0]
              and b.prediction_input_sha256==_hash(o.new_input)
              and b.prediction_input_sha256 not in {h for e in journal.events for h in e.observed_content_sha256})
        n=0
        for row in rows:
            _need(len(row)==len(headers[0]) and n<50000); n+=1
        _need(n==o.returned_rows)
        snap=p._snapshot(pid,v)
        record=snap._record(snap._pred_dir(pid)/(b.prediction_id+'.json'),v)
        history=_prediction_inventory(p,pid,v)
        _need(record['id']==o.returned_prediction_id and record['final']==f.receipt_sha256
              and record['model']==f.artifact_sha256 and len(record['predictions'])==n
              and history==set(o.prediction_ids_before)|{b.prediction_id})
        files={'artifact.json':v['model_bytes'],'report.md':report}
        for phase,measurement in (('confirmation',c),('final',f)):
            raw=_canonical(asdict(measurement)); _need(_hash(raw)==measurement.receipt_sha256)
            files[phase+'.json']=raw
        return files

    def review(self,*,current_version,current_journal,binding,expected_binding_sha256,manifest):
        # Reassert on every review, including the second operator readback.
        # A context allocated without its constructor or retained from a
        # different scope cannot bypass the missing authoritative ACL proof.
        if self.wrapper.base.fixture_only is not True:
            raise CompletionEvidenceUnsupported('Actual completion unavailable: authoritative current owner-private archive ACL proof is not supported.')
        try:
            prior=self._verified_prior(current_version=current_version,current_journal=current_journal,binding=binding,
                                      expected_binding_sha256=expected_binding_sha256,manifest=manifest)
            files=self._app_members(binding,prior,current_journal)
            o=self.observation; pin=self.archive_evidence.pin; archived=self.archived
            witness=dict(schema='publication-restart-witness.v1',prior=asdict(o.before),epoch_binding_sha256=binding.sha256,
                         history_manifest_sha256=manifest.sha256,checkpoint_sha256=current_journal.sha256,
                         new_boot_id=o.new_boot_id,restart_proof_sha256=o.restart_proof_sha256,
                         engine_sha256=binding.engine_sha256,dependency_sha256=binding.dependency_sha256,
                         members={k:_hash(v) for k,v in files.items()},archival_only=True)
            files['witness.json']=_canonical(witness)
            _need(_hash(files['witness.json'])==pin.witness_sha256==archived.witness_sha256)
            raw=_private_archive_bytes(archived.path,pin.archive_size_bytes)
            _need(_hash(raw)==pin.archive_sha256==archived.archive_sha256)
            _exact_members(raw,files)
            receipt=self.archive_evidence.verify(raw,actual=not self.wrapper.base.fixture_only)
            evidence=_hash(_canonical(dict(schema='reviewed-publication-residency.v1',archive_sha256=pin.archive_sha256,
                                witness_sha256=pin.witness_sha256,archive_receipt_sha256=receipt.sha256,synthetic=archived.synthetic)))
            reviewed=ReviewedTransition(self.source.binding_sha256,'completed',evidence)
            nxt=current_journal.next(manifest=manifest,source=self.source,phase='completed',evidence_sha256=evidence)
            reviewed.verify(nxt.events[-1])
            self._verified_prior(current_version=current_version,current_journal=current_journal,binding=binding,
                                 expected_binding_sha256=expected_binding_sha256,manifest=manifest)
            return reviewed
        except CompletionEvidenceUnsupported: raise
        except (ValueError,OSError,sqlite3.Error,TypeError,AttributeError,IndexError,KeyError,OverflowError,RecursionError,BadZipFile,RuntimeError):
            raise ValueError('native_host_completion_unverified') from None

    def verify(self,claim,*,binding,expected_binding_sha256,manifest,prior):
        _need(type(claim) is ClaimedCheckpoint and type(prior) is LibraryReadback
              and claim.request_path.absolute().parent==self.completion_directory and claim.expected_version==prior.version,
              'Checkpoint request differs from independently selected completion mailbox.')
        current=RecoveryCheckpointJournal.read(prior.content)
        event=RecoveryCheckpointJournal.read(claim.next_journal_bytes).events[-1]
        _need((event.family,event.source_binding_sha256,event.phase)==(self.source.family,self.source.binding_sha256,'completed'))
        reviewed=self.review(current_version=prior.version,current_journal=current,binding=binding,
                             expected_binding_sha256=expected_binding_sha256,manifest=manifest)
        reviewed.verify(event)
        _need(claim.next_journal_bytes==current.next(manifest=manifest,source=self.source,phase='completed',
                                                    evidence_sha256=reviewed.evidence_sha256).bytes)
        return reviewed
