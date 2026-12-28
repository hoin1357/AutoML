"""Post-Final evidence and allowlisted backups; no new source/Confirmation/Final path.

Only a trusted host invokes this against the original authenticated Studio app.
External provenance (truly new input, verified old-process exit/new-app startup,
owner-private destination/readback) needs independent evidence, not answers
from the app role. Invented fixtures remain synthetic and cannot be counted.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import io
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

from .recovery_checkpoint_mailbox import _directory
from .recovery_epoch_guard import _need,_id,_digest
from .recovery_epoch_journal import RecoveryCheckpointJournal,_canonical,_hash
from .recovery_library_operator import ReviewedTransition


def _response(response):
    _need(response.status_code==200,'Required Studio publication/forecast HTTP 200 was not observed.')
    return response


def _digest_content(client,url):
    raw=_response(client.get(url)).content
    _need(type(raw) is bytes and 0<len(raw)<=70_000_000,'Missing bounded published output.')
    return _hash(raw)


def _csv(raw):
    _need(type(raw) is bytes and 0<len(raw)<=70_000_000)
    return csv.reader(io.StringIO(raw.decode('utf-8-sig'),newline=''),strict=True)


@dataclass(frozen=True)
class PreRestartObservation:
    project_id:str
    source_binding_sha256:str
    final_receipt_sha256:str
    frozen_sha256:str
    report_sha256:str
    prediction_id:str
    prediction_sha256:str
    prediction_input_sha256:str
    input_origin_sha256:str
    input_template_sha256:str
    boot_id:str
    synthetic:bool

    def __post_init__(self):
        for f in ('project_id','prediction_id','boot_id'):_id(getattr(self,f))
        for f in self.__dataclass_fields__:
            if f.endswith('_sha256'):_digest(getattr(self,f))
        _need(type(self.synthetic) is bool)

    @property
    def sha256(self):return _hash(_canonical(asdict(self)))


def _app(publication,project_id,source,binding,journal,expected_checkpoint_sha256):
    from .studio_native_loop_publication import NativeLoopPublication
    _need(type(publication) is NativeLoopPublication and type(journal) is RecoveryCheckpointJournal)
    _id(project_id)
    cfg=publication.runtime._recovery
    _need(cfg is not None and cfg.binding==binding and cfg.expected_binding_sha256==binding.sha256
          and publication.runtime._journal_for(project_id).sha256==journal.sha256,
          'Require app with matching externally guarded publication head.')
    _need((journal.sha256,journal.epoch_id,journal.history_manifest_sha256,journal.store_identity_sha256)==
          (_digest(expected_checkpoint_sha256),binding.epoch_id,binding.manifest_sha256,binding.sha256))
    v=publication.read(project_id)  # independently rechecks app-native receipt/ledger/frozen/role decisions
    events=[e for e in journal.events if e.family==source.family]
    f=v['final']
    _need(events and events[-1].phase=='final_committed' and events[-1].evidence_sha256==v['receipt_sha256']==f.receipt_sha256
          and events[-1].source_binding_sha256==v['source_receipt'].source.binding_sha256==source.binding_sha256
          and f.artifact_sha256==_hash(v['model_bytes']) and v['manifest']['engine_sha256']==binding.engine_sha256,
          'Publication is not the pinned final-committed original.')
    return v


def observe_new_prediction(publication,client,*,project_id,source,binding,journal,expected_checkpoint_sha256,
                           new_input,expected_input_sha256,input_origin_sha256,verify_fresh_input,boot_id):
    """Call only after independent Final receipt; submit ONE new, label-free prediction.

    The verifier must check why these observations are genuinely new without
    inspecting held rows. It must not just confirm a different file hash.
    Any uncertainty stops; never infer it from a successful prediction.
    """
    _id(boot_id);_digest(input_origin_sha256)
    _need(type(new_input) is bytes and _hash(new_input)==_digest(expected_input_sha256)
          and callable(verify_fresh_input) and verify_fresh_input(source,expected_input_sha256,input_origin_sha256) is True)
    v=_app(publication,project_id,source,binding,journal,expected_checkpoint_sha256)
    p='/api/projects/'+project_id
    template=_response(client.get(p+'/files/template')).content
    expected=list(_csv(template)); rows=_csv(new_input)
    _need(len(expected)==1 and expected[0] and next(rows,None)==expected[0] and v['manifest']['target_col'] not in expected[0],
          'New input differs from exact label-free template.')
    total=0
    for row in rows:
        _need(len(row)==len(expected[0]) and total<50000);total+=1
    _need(total>0 and expected_input_sha256 not in {h for e in journal.events for h in e.observed_content_sha256})
    view=_response(client.get(p)).json()
    old={_id(rec['id']) for rec in view['predictions']}
    report=_digest_content(client,p+'/files/markdown')
    endpoint='/predict-bundle-fact' if v['bundle'] else '/predict'
    submitted=_response(client.post(p+endpoint,files={'file':('new-fact.csv',new_input)})).json()
    pid=_id(submitted['id'])
    _need(pid not in old and type(submitted['rows']) is int and submitted['rows']==total)
    view=_response(client.get(p)).json(); _need(pid in {_id(rec['id']) for rec in view['predictions']})
    from_app=_digest_content(client,p+'/files/'+pid)
    expected_prediction,_,_=publication.report(project_id,pid)
    expected_report,_,_=publication.report(project_id,'markdown')
    _need(from_app==_hash(expected_prediction) and report==_hash(expected_report),'Published HTTP bytes do not match pinned app verification.')
    return PreRestartObservation(project_id,source.binding_sha256,v['receipt_sha256'],v['final'].artifact_sha256,report,
                                 pid,from_app,expected_input_sha256,input_origin_sha256,_hash(template),boot_id,
                                 v['final'].transport_kind=='invented_test_transport')


@dataclass(frozen=True)
class ArchivedPublication:
    path:Path
    archive_sha256:str
    witness_sha256:str
    source_binding_sha256:str
    synthetic:bool

    def reviewed_completion(self,*,verify_private_archive):
        """Final journal transition only after separate exact private archive readback.

        A callback must independently re-read/check durable identity and complete
        archive bytes at the approved private destination; a local copy or a
        filename is not proof. It returns a SHA-256 commitment to that receipt.
        """
        from .recovery_metadata_snapshot import _plain
        _need(_hash(_plain(self.path).read_bytes())==_digest(self.archive_sha256)
              and type(self.synthetic) is bool and callable(verify_private_archive))
        _digest(self.witness_sha256); _digest(self.source_binding_sha256)
        receipt=_digest(verify_private_archive(self.archive_sha256))
        evidence=_hash(_canonical(dict(schema='reviewed-publication-residency.v1',archive_sha256=self.archive_sha256,
                            witness_sha256=self.witness_sha256,archive_receipt_sha256=receipt,synthetic=self.synthetic)))
        return ReviewedTransition(self.source_binding_sha256,'completed',evidence)


def archive_after_restart(publication,client,*,source,binding,journal,expected_checkpoint_sha256,
                          before,expected_before_sha256,new_boot_id,restart_proof_sha256,
                          verify_restart,destination):
    """Read only already-published outputs; never submit a prediction or re-evaluate.

    verify_restart must verify independent operator evidence of the *serving
    Studio process* exiting, a different process starting on the same frozen
    project/build and launch-only paths disabled. Distinct UUIDs are not proof.
    """
    _need(type(before) is PreRestartObservation and before.sha256==_digest(expected_before_sha256)
          and before.boot_id!=_id(new_boot_id) and before.source_binding_sha256==source.binding_sha256)
    _digest(restart_proof_sha256)
    _need(callable(verify_restart) and verify_restart(before,new_boot_id,restart_proof_sha256) is True,'Serving app restart not independently verified.')
    v=_app(publication,before.project_id,source,binding,journal,expected_checkpoint_sha256)
    p='/api/projects/'+before.project_id
    hashes={kind:_digest_content(client,p+'/files/'+kind) for kind in ('markdown','template',before.prediction_id)}
    visible=_response(client.get(p)).json()
    _need(before.prediction_id in {row['id'] for row in visible['predictions']}
          and (v['receipt_sha256'],v['final'].artifact_sha256,hashes['markdown'],hashes['template'],hashes[before.prediction_id])
          == (before.final_receipt_sha256,before.frozen_sha256,before.report_sha256,before.input_template_sha256,before.prediction_sha256)
          and before.synthetic is (v['final'].transport_kind=='invented_test_transport'),'Restart report, model or stored prediction differs.')
    report=publication.report(before.project_id,'markdown')[0]
    _need(_hash(report)==before.report_sha256 and _hash(publication.report(before.project_id,before.prediction_id)[0])==before.prediction_sha256)
    # Fixed filenames/allowlist; never walk project directories. No CSV inputs,
    # rowwise predictions, source caches, held partitions, launch claims or keys.
    files={'artifact.json':v['model_bytes'],'report.md':report}
    for phase in ('confirmation','final'):
        raw=_canonical(asdict(v[phase]))
        _need(_hash(raw)==v[phase].receipt_sha256)
        files[phase+'.json']=raw
    witness=dict(schema='publication-restart-witness.v1',prior=asdict(before),epoch_binding_sha256=binding.sha256,
                 history_manifest_sha256=binding.manifest_sha256,checkpoint_sha256=expected_checkpoint_sha256,
                 new_boot_id=new_boot_id,restart_proof_sha256=restart_proof_sha256,
                 engine_sha256=binding.engine_sha256,dependency_sha256=binding.dependency_sha256,
                 members={k:_hash(v) for k,v in files.items()},archival_only=True)
    files['witness.json']=_canonical(witness)
    dest=Path(destination).absolute();_directory(dest.parent,create=False)
    _need(dest==dest.resolve() and dest.suffix=='.zip' and not os.path.lexists(dest))
    with tempfile.TemporaryDirectory(prefix='.frozen-',dir=dest.parent) as td:
        tmp=Path(td)/'archive.zip'
        fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as out:
            with ZipFile(out,'w') as z:
                for name,body in sorted(files.items()):
                    inf=ZipInfo(name);inf.compress_type=ZIP_DEFLATED;z.writestr(inf,body)
            out.flush();os.fsync(out.fileno())
        with ZipFile(tmp,'r') as z:
            _need(set(z.namelist())==files.keys() and all(z.read(k)==v for k,v in files.items()))
        digest=_hash(tmp.read_bytes())
        os.link(tmp,dest);dfd=os.open(dest.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(dfd)
        finally:os.close(dfd)
    return ArchivedPublication(dest,digest,_hash(files['witness.json']),source.binding_sha256,before.synthetic)


def request_archived_completion(gate,*,source,archived,expected_archive_sha256,verify_private_archive):
    """Post-verification client only. Separate live operator must still check & CAS.

    Never runs publication, starts a fresh registry or grants a spend. No retry
    on uncertain completion. Real-data counting remains a separate decision.
    """
    import json
    from .recovery_checkpoint_mailbox import RecoveryCheckpointMailbox
    _need(type(gate) is RecoveryCheckpointMailbox and type(archived) is ArchivedPublication
          and _digest(expected_archive_sha256)==archived.archive_sha256)
    change=archived.reviewed_completion(verify_private_archive=verify_private_archive)
    with ZipFile(archived.path) as z:
        raw=z.read('witness.json'); _need(_hash(raw)==archived.witness_sha256)
    witness=json.loads(raw)
    _need(type(witness) is dict and _canonical(witness)==raw and witness['schema']=='publication-restart-witness.v1'
          and witness['archival_only'] is True and witness['epoch_binding_sha256']==gate.expected_binding_sha256
          and witness['checkpoint_sha256']==gate.checkpoint_sha256
          and witness['history_manifest_sha256']==gate.manifest.sha256
          and witness['prior']['source_binding_sha256']==change.source_binding_sha256==source.binding_sha256
          and witness['prior']['synthetic'] is archived.synthetic,
          'Archived publication disagrees with the epoch, current head or approved source.')
    latest=gate.journal.events[-1] if gate.journal.events else None
    _need(latest and latest.phase=='final_committed' and latest.source_binding_sha256==source.binding_sha256
          and latest.evidence_sha256==witness['prior']['final_receipt_sha256'],
          'Independent Final already closed, missing, or differs.')
    return gate.checkpoint(source=source,phase='completed',evidence_sha256=change.evidence_sha256)
