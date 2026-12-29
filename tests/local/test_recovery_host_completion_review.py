"""Invented app data, local fixture HTTP, simulated native archive connector only.

Reopening the app in-process is expressly a fixture, not actual restart proof.
No real dataset, provider, Library operation or official count.
"""
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

from harness._artifact_io import sha256
from harness.recovery_archive_connector_review import PrivateArchivePin,PrivateArchiveScopeEvidence
from harness.recovery_checkpoint_mailbox import ClaimedCheckpoint
from harness.recovery_host_completion_review import (
    CompletionEvidenceUnsupported,InventedHostCompletionObservation,SupervisedHostCompletionObservation,
    NativeCompletionArchiveEvidence,NativeHostCompletionReviewContext,
)
from harness.recovery_library_operator import LibraryReadback
from harness.recovery_publication_backup import observe_new_prediction,archive_after_restart
from harness.studio_native_loop_publication import NativeLoopPublication
from test_studio_recovery_checkpoint_e2e import _recovery_host,_restore,_client,_start,_drive,_counts
import test_studio_equivalence_native_e2e as single
import test_studio_bundle_native_e2e as multi


def archive_evidence(saved,*,scope_ok=True):
    raw=saved.path.read_bytes()
    pin=PrivateArchivePin('8'*32,saved.source_binding_sha256,saved.witness_sha256,saved.archive_sha256,len(raw),
                           'lib-invented','file-invented',saved.path.name)
    scope=PrivateArchiveScopeEvidence(pin.review_id,pin.sha256,'4'*64,'5'*64,scope_ok,scope_ok)
    create={'isError':False,'structuredContent':dict(operation='create_library_file',status='succeeded',
                library_file_id=pin.library_file_id,file_id=pin.file_id,file_name=pin.basename,
                directory_id=pin.directory_id,current_version_number=0,file_size_bytes=len(raw),external_connectors_accessed=False)}
    meta=dict(kind='file',surface='library',mime_type='application/zip',name=pin.basename,path='/'+pin.basename,
              library_file_id=pin.library_file_id,file_id=pin.file_id,version_id='0',size_bytes=len(raw),is_shared=False)
    attrs=[{'name':'user.library-file-version','value':'0'}]
    folder='/invented/fresh'
    args=dict(items=[pin.materialize_item()],destination=dict(directory=folder))
    transfer=dict(library_file_id=pin.library_file_id,file_id=pin.file_id,file_name=pin.basename,
                    xattrs=attrs,workspace_path=folder+'/'+pin.basename)
    result={'structuredContent':dict(result=dict(transfers=[transfer]))}
    return NativeCompletionArchiveEvidence(pin,create,args,result,raw,
           attrs+[{'name':'user.library-file-id','value':pin.library_file_id}],folder+'/'+pin.basename,
           scope,lambda p:meta,lambda p,s:scope_ok and p==pin and s==scope)


@pytest.mark.parametrize('bundle',[False,True])
def test_typed_fixture_completion_rederives_real_app_publication_and_verified_archive(tmp_path,bundle):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,bundle,timeout=45)
    with _client(app(rt)) as c:
        pid,_,_=_start(c,card)
        _drive(c,rt,reg,card,pid,cfg,fake,bundle=bundle,terminal='final')
        j=fake.journal
        raw=(multi.csv_bytes([multi.HEADER,['z','01',40]]) if bundle else
             (','.join(single.HEADER[:2])+'\n81,4\n82,5\n').encode())
        prior_predictions=tuple(row['id'] for row in c.get('/api/projects/'+pid).json()['predictions'])
        before=observe_new_prediction(NativeLoopPublication(rt),c,project_id=pid,source=card.base.source,binding=cfg.binding,
              journal=j,expected_checkpoint_sha256=j.sha256,new_input=raw,expected_input_sha256=sha256(raw),
              input_origin_sha256='a'*64,boot_id='1'*32,
              verify_fresh_input=lambda s,h,o:s==card.base.source and h==sha256(raw) and o=='a'*64)
    rt2=_restore(rt,reg,cfg,fake)
    with _client(app(rt2)) as c2:
        assert c2.post('/api/session',headers={'X-Launch':'start'}).is_success
        saved=archive_after_restart(NativeLoopPublication(rt2),c2,source=card.base.source,binding=cfg.binding,
                   journal=j,expected_checkpoint_sha256=j.sha256,before=before,expected_before_sha256=before.sha256,
                   new_boot_id='2'*32,restart_proof_sha256='b'*64,
                   verify_restart=lambda old,new,h:old==before and new=='2'*32 and h=='b'*64,
                   destination=tmp_path/'verified.zip')
        observation=InventedHostCompletionObservation(before,before.sha256,raw,prior_predictions,before.prediction_id,
                              1 if bundle else 2,'2'*32,'b'*64)
        mailbox=tmp_path/'completion-mailbox';mailbox.mkdir(mode=0o700)
        e=archive_evidence(saved)
        context=NativeHostCompletionReviewContext(rt2,pid,card,mailbox,saved,observation,e)
        args=dict(current_version=fake.version,current_journal=j,binding=cfg.binding,
                  expected_binding_sha256=cfg.binding.sha256,manifest=cfg.manifest)
        expected=context.review(**args)
        assert context.review(**args)==expected # repeated read-only, no repeat connector operation
        receipt=e.verify(saved.path.read_bytes())
        assert expected==saved.reviewed_completion(verify_private_archive=lambda h:receipt.sha256 if h==saved.archive_sha256 else False)
        assert _counts(reg)==[1,1,1] and fake.journal==j
        nxt=j.next(manifest=cfg.manifest,source=card.base.source,phase='completed',evidence_sha256=expected.evidence_sha256)
        claim=ClaimedCheckpoint(mailbox/'invented.request.json',b'invented',nxt.bytes,fake.version)
        p=LibraryReadback(fake.version,j.bytes,'fixture-file')
        k=dict(binding=cfg.binding,expected_binding_sha256=cfg.binding.sha256,manifest=cfg.manifest,prior=p)
        assert context.verify(claim,**k)==expected
        with pytest.raises(ValueError): context.verify(replace(claim,request_path=tmp_path/'elsewhere'/'invented.request.json'),**k)
        with pytest.raises(ValueError): context.verify(replace(claim,expected_version=fake.version+1),**k)
        with pytest.raises(ValueError): context.review(**(args|{'current_journal':nxt,'current_version':fake.version+1}))
        with pytest.raises(ValueError): replace(context,archive_evidence=archive_evidence(saved,scope_ok=False)).review(**args)
        with pytest.raises(ValueError): replace(context,observation=replace(observation,new_boot_id='9'*32)).review(**args)
        with pytest.raises(ValueError): replace(context,observation=replace(observation,returned_rows=50000)).review(**args)
        with pytest.raises(ValueError): replace(context,runtime=rt).review(**args) # old launch-enabled runtime

        # Fabricate an otherwise correctly pinned, exact read-back, synthetic
        # ZIP with an extra member. Full app-derived member verification must
        # still reject; no caller archive digest supplies completion authority.
        wrong=tmp_path/'wrong.zip'
        with ZipFile(saved.path) as src,ZipFile(wrong,'w') as dest:
            for name in src.namelist(): dest.writestr(name,src.read(name))
            dest.writestr('extra.txt',b'invented')
        wrong.chmod(0o600)
        forged=replace(saved,path=wrong,archive_sha256=sha256(wrong.read_bytes()))
        with pytest.raises(ValueError): replace(context,archived=forged,archive_evidence=archive_evidence(forged)).review(**args)
        trailing=tmp_path/'trailing.zip'
        trailing.write_bytes(saved.path.read_bytes()+b'invented trailing payload');trailing.chmod(0o600)
        altered=replace(saved,path=trailing,archive_sha256=sha256(trailing.read_bytes()))
        with pytest.raises(ValueError): replace(context,archived=altered,archive_evidence=archive_evidence(altered)).review(**args)
        assert _counts(reg)==[1,1,1] and len(c2.get('/api/projects/'+pid).json()['predictions'])==1


def test_actual_documentary_completion_requires_missing_authenticated_process_witness(tmp_path):
    # Actual-style documentary metadata, but deliberately no execution, no
    # source/HTTP request to publisher, no archive or external store write.
    rt,_,card,_,_,_=_recovery_host(tmp_path,live=True)
    assert card.base.fixture_only is False
    with pytest.raises(CompletionEvidenceUnsupported,match='serving-process restart witness'):
        NativeHostCompletionReviewContext(rt,'1'*32,card,Path(tmp_path),None,None,None)


def test_supervised_genuine_subprocess_restart_with_invented_fixture(tmp_path):
    """Actual owned Studio subprocess lifecycle, only invented fixture/source.

    The operator emulates the independent journal and Library. This proves
    original serving PID/one submitted prediction/exit/reopened app mechanics,
    NOT a production dataset, real private ACL, provider or official count.
    """
    from harness.recovery_serving_process import ServingLaunchConfig,TrustedServingSupervisor
    from harness.model_lab.app_evaluator_process import _registry_config
    rt,reg,card,_,cfg,fake=_recovery_host(tmp_path,False,timeout=60)
    storage=tmp_path/'projects';storage.mkdir(mode=0o700)
    launch=ServingLaunchConfig(_registry_config(reg),cfg,rt.private_root,storage,(card,))
    supervisor=TrustedServingSupervisor(launch)
    try:
        client=supervisor.start()
        entry,=client.get('/api/native-loop-sources').json()['sources']
        result=client.post('/api/native-loop-sources/'+entry['handle']+'/start',
                        json={k:entry[k] for k in ('name','message','research_mode')}|{'consent':True})
        assert result.is_success,result.text
        pid=result.json()['id']
        _drive(client,rt,reg,card,pid,cfg,fake,bundle=False,terminal='final')
        j=fake.journal;version=fake.version
        # Host's local read-only mirror with independently pinned current head;
        # the only HTTP client submitting prediction is supervisor's real child.
        view_rt=_restore(rt,reg,cfg,fake); pub=NativeLoopPublication(view_rt)
        raw=(','.join(single.HEADER[:2])+'\n81,4\n82,5\n').encode()
        fresh=lambda s,h,o:s==card.base.source and h==sha256(raw) and o=='a'*64
        args=dict(project_id=pid,source=card.base.source,binding=cfg.binding,journal=j,expected_checkpoint_sha256=j.sha256,
            new_input=raw,expected_input_sha256=sha256(raw),input_origin_sha256='a'*64,
            boot_id=supervisor.current_boot_id(),verify_fresh_input=fresh,supervisor=supervisor,current_version=version)
        before=observe_new_prediction(pub,client,**args)
        # Failed rearm occurs before any second POST. No re-submission.
        with pytest.raises(ValueError): observe_new_prediction(pub,client,**args)
        assert [p['id'] for p in client.get('/api/projects/'+pid).json()['predictions']]==[before.prediction_id]
        proof=supervisor.restart_publication(before=before,current_journal=j,current_version=version)
        assert proof.old_boot_id==before.boot_id and proof.new_boot_id!=before.boot_id and proof.synthetic
        assert supervisor.current_boot_id()==proof.new_boot_id
        client2=supervisor.client
        args2=dict(source=card.base.source,binding=cfg.binding,journal=j,expected_checkpoint_sha256=j.sha256,
                   before=before,expected_before_sha256=before.sha256,new_boot_id=proof.new_boot_id,
                   restart_proof_sha256=proof.sha256,supervisor=supervisor,restart_evidence=proof,
                   destination=tmp_path/'verified.zip')
        with pytest.raises(ValueError): archive_after_restart(pub,client2,**(args2|{'restart_evidence':replace(proof)}))
        saved=archive_after_restart(pub,client2,**args2)
        o=SupervisedHostCompletionObservation(before,before.sha256,raw,proof.new_boot_id,proof.sha256,supervisor,proof,fresh)
        mailbox=tmp_path/'complete';mailbox.mkdir(mode=0o700)
        review=NativeHostCompletionReviewContext(view_rt,pid,card,mailbox,saved,o,archive_evidence(saved))
        kw=dict(current_version=version,current_journal=j,binding=cfg.binding,
                expected_binding_sha256=cfg.binding.sha256,manifest=cfg.manifest)
        reviewed=review.review(**kw)
        assert reviewed.phase=='completed' and review.review(**kw)==reviewed
        assert _counts(reg)==[1,1,1] and fake.journal==j and saved.synthetic
        with pytest.raises(ValueError): replace(review,observation=replace(o,verify_fresh_input=lambda *_:False)).review(**kw)
        supervisor.close()
        with pytest.raises(ValueError): review.review(**kw)
    finally: supervisor.close()
