"""Invented Studio HTTP/model/prediction; restart attestation and Library mocked, NOT production."""
from dataclasses import replace
from zipfile import ZipFile
import json
import pytest
from harness._artifact_io import sha256
from harness.recovery_publication_backup import observe_new_prediction,archive_after_restart,request_archived_completion
from harness.studio_native_loop_publication import NativeLoopPublication
from test_studio_recovery_checkpoint_e2e import _recovery_host,_restore,_client,_start,_drive,_counts
import test_studio_equivalence_native_e2e as single
import test_studio_bundle_native_e2e as multi


@pytest.mark.parametrize('bundle',[False,True])
def test_invented_final_publication_backup_after_restarted_http_app(tmp_path,bundle):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,bundle,timeout=40)
    with _client(app(rt)) as c:
        pid,_,_=_start(c,card)
        _drive(c,rt,reg,card,pid,cfg,fake,bundle=bundle,terminal='final')
        j=fake.journal
        raw=(multi.csv_bytes([multi.HEADER,['z','01',40]]) if bundle else
             (','.join(single.HEADER[:2])+'\n81,4\n82,5\n').encode())
        arg=dict(project_id=pid,source=card.base.source,binding=cfg.binding,journal=j,expected_checkpoint_sha256=j.sha256,
             new_input=raw,expected_input_sha256=sha256(raw),input_origin_sha256='a'*64,boot_id='1'*32,
             verify_fresh_input=lambda source,h,origin:source==card.base.source and h==sha256(raw) and origin=='a'*64)
        with pytest.raises(ValueError):observe_new_prediction(NativeLoopPublication(rt),c,**(arg|{'verify_fresh_input':None}))
        before=observe_new_prediction(NativeLoopPublication(rt),c,**arg)
        assert before.synthetic
        assert before.prediction_record_sha256==NativeLoopPublication(rt).verify_prediction_input(pid,before.prediction_id,
            expected_input_sha256=sha256(raw),expected_kind='bundle_fact_csv' if bundle else 'flat_feature_csv')
        assert before.prediction_ids_before==() and before.prediction_rows==(1 if bundle else 2)
        assert before.checkpoint_version==fake.version
    rt2=_restore(rt,reg,cfg,fake)
    with _client(app(rt2)) as c2:
        assert c2.post('/api/session',headers={'X-Launch':'start'}).is_success
        p=NativeLoopPublication(rt2)
        kw=dict(source=card.base.source,binding=cfg.binding,journal=j,expected_checkpoint_sha256=j.sha256,
                before=before,expected_before_sha256=before.sha256,new_boot_id='2'*32,restart_proof_sha256='8'*64,
                verify_restart=lambda old,new,pin:old==before and new=='2'*32 and pin=='8'*64,destination=tmp_path/'verified.zip')
        for bad in ({'verify_restart':None},{'new_boot_id':'1'*32},{'expected_before_sha256':'0'*64},
                    {'before':replace(before,prediction_sha256='0'*64)}):
            with pytest.raises(ValueError):archive_after_restart(p,c2,**(kw|bad))
        forged=replace(before,prediction_record_sha256='0'*64)
        with pytest.raises(ValueError):archive_after_restart(p,c2,**(kw|dict(before=forged,expected_before_sha256=forged.sha256)))
        # UI history can filter malformed records; the backup must not.
        malformed=rt2.private_root/pid/'published-predictions'/('e'*32+'.json')
        malformed.write_bytes(b'{}');malformed.chmod(0o600)
        try:
            with pytest.raises(ValueError):archive_after_restart(p,c2,**kw)
        finally: malformed.unlink()
        assert not kw['destination'].exists()
        saved=archive_after_restart(p,c2,**kw)
        assert sha256(saved.path.read_bytes())==saved.archive_sha256 and saved.synthetic
        with ZipFile(saved.path) as z:
            assert set(z.namelist())=={'artifact.json','report.md','confirmation.json','final.json','witness.json'}
            assert sha256(z.read('artifact.json'))==before.frozen_sha256 and sha256(z.read('report.md'))==before.report_sha256
            witness=json.loads(z.read('witness.json'))
            assert witness['prior']['synthetic'] and witness['prior']['prediction_sha256']==before.prediction_sha256
        with pytest.raises(ValueError):archive_after_restart(p,c2,**kw)
        with pytest.raises(ValueError):saved.reviewed_completion(verify_private_archive=lambda h:False)
        reviewed=saved.reviewed_completion(verify_private_archive=lambda h:'b'*64 if h==sha256(saved.path.read_bytes()) else None)
        assert reviewed.phase=='completed' and _counts(reg)==[1,1,1]
        assert j.events[-1].phase=='final_committed' and len(c2.get('/api/projects/'+pid).json()['predictions'])==1

        from concurrent.futures import ThreadPoolExecutor
        from time import monotonic,sleep
        from harness.recovery_checkpoint_mailbox import RecoveryCheckpointMailbox,service_checkpoint_request
        directory=tmp_path/'completion-mailbox'
        gate=RecoveryCheckpointMailbox(directory,binding=cfg.binding,expected_binding_sha256=cfg.expected_binding_sha256,
                manifest=cfg.manifest,expected_store_identity_sha256=cfg.expected_store_identity_sha256,
                initial_version=fake.version,initial_journal_bytes=j.bytes,expected_initial_checkpoint_sha256=j.sha256,
                timeout_seconds=6,poll_seconds=.01)
        custodian=lambda h:'b'*64 if h==sha256(saved.path.read_bytes()) else None
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(request_archived_completion,gate,source=card.base.source,archived=saved,
                               expected_archive_sha256=saved.archive_sha256,verify_private_archive=custodian)
            limit=monotonic()+3
            while not list(directory.glob('*.request.json')) and monotonic()<limit:sleep(.01)
            req,=directory.glob('*.request.json')
            assert json.loads(req.read_bytes())['evidence_sha256']==reviewed.evidence_sha256
            service_checkpoint_request(req,store=fake,fixture_source=card.base.source,binding=cfg.binding,expected_binding_sha256=cfg.binding.sha256,
                         manifest=cfg.manifest,expected_store_identity_sha256=cfg.binding.sha256)
            assert future.result().phase=='completed' and len(fake.journal.events)==7
        with pytest.raises(ValueError):request_archived_completion(gate,source=card.base.source,archived=saved,
                               expected_archive_sha256=saved.archive_sha256,verify_private_archive=custodian)
        assert _counts(reg)==[1,1,1] and saved.synthetic
