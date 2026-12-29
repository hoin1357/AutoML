"""Original synthetic Studio receipt served by an explicitly restricted restart.

No real provider, source, external store, data or Windows. Native connector
results remain the invented independent CAS fixture from the host relay tests.
"""
from dataclasses import replace
from pathlib import Path
import json
import os
from time import time
from uuid import uuid4

import pytest

from harness import studio
from harness._artifact_io import sha256,write_atomic_bytes
from harness.contracts.common import canonical_sha256
from harness.native_loop_admission_runtime import NativeLoopAdmissionRuntime
from harness.studio_native_loop_publication import NativeLoopPublication
from test_studio_combined_fixture_e2e import ORIGIN,ROOT
from test_studio_recovery_checkpoint_e2e import _recovery_host,_counts,_client,_start
from test_recovery_host_relay_integration import _InventedNativeToolProbe,_make_relay,_exercise,PHASES
import test_studio_bundle_native_e2e as multi

pytestmark=pytest.mark.local_contract


def _snap(folder):
    # The only files hashed here belong to the disposable invented test run.
    return {str(p.relative_to(folder)):sha256(p.read_bytes()) for p in folder.rglob('*') if p.is_file()}


def _restart(rt,registry,cfg,fake):
    v,raw=fake.read()
    return NativeLoopAdmissionRuntime(rt.private_root,registry,recovery=replace(cfg,
        initial_version=v,initial_journal_bytes=raw,expected_initial_checkpoint_sha256=sha256(raw),reviewed_cards=()))


def _publication(rt,registry,pid,storage):
    return studio.create_app(storage,ORIGIN,'publication-token',root=ROOT,assessment_registry=registry,
                native_loop_admission=rt,recovery_publication_only_project=pid)


@pytest.mark.parametrize('bundle',[False,True])
def test_restarted_recovery_publication_only_exact_original_reads_no_mutation(tmp_path,bundle,monkeypatch):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,bundle,timeout=30)
    stage=tmp_path/'invented-operator';stage.mkdir(mode=0o700)
    storage=tmp_path/'projects'
    with _client(app(rt)) as c:
        pid,route,body=_start(c,card)
        p='/api/projects/'+pid
        probe=_InventedNativeToolProbe(fake,reg,c,pid)
        relay=_make_relay(rt,pid,card,cfg,probe,stage)
        state,phases,_=_exercise(c,rt,reg,card,pid,cfg,probe,relay,bundle=bundle)
        assert state['stage']=='completed' and phases==PHASES and _counts(reg)==[1,1,1]
        # Actually submit new target-free fixture inputs to the original app,
        # not directly to fitting/model code, before restricted restart.
        inputs=[]
        if bundle:
            fact=multi.csv_bytes([multi.HEADER,['z','01',40],['a','1',38]])
            packed=multi.archive([(multi.LOOKUP,multi.LOOK),(multi.FACT,fact)])
            inputs=[('predict-bundle-fact','new.csv',fact,'bundle_fact_csv'),
                    ('predict-bundle','new.zip',packed,'bundle_archive_zip')]
        else:
            inputs=[('predict','new.csv',b'height,width\n81,4\n82,5\n','flat_feature_csv')]
        stored={};input_proofs={}
        for endpoint,name,raw,kind in inputs:
            r=c.post(p+'/'+endpoint,files={'file':(name,raw)})
            assert r.is_success,r.text
            ident=r.json()['id']
            data=c.get(p+'/files/'+ident)
            assert data.is_success
            stored[ident]=data.content
            digest=NativeLoopPublication(rt).verify_prediction_input(pid,ident,
                        expected_input_sha256=sha256(raw),expected_kind=kind)
            input_proofs[ident]=(sha256(raw),kind,digest)
        before_view=c.get(p).json()
        formats={k:c.get(p+'/files/'+k).content for k in ('report','markdown','template')}
        assert all(formats.values()) and before_view['assessment_verified'] and before_view['report']
        assert before_view['counts_toward_100'] is False and not before_view['official_evaluation']
        old_cookie=dict(c.cookies)
    assert len(stored)==len(inputs) and fake.calls==list(range(len(PHASES))) and _counts(reg)==[1,1,1]

    # A live/original authority instance is not a restarted publication app.
    with pytest.raises(ValueError):_publication(rt,reg,pid,storage)
    restored=_restart(rt,reg,cfg,fake)
    receipt_service=NativeLoopPublication(restored)
    for ident,(digest,kind,record) in input_proofs.items():
        assert receipt_service.verify_prediction_input(pid,ident,expected_input_sha256=digest,expected_kind=kind)==record
        with pytest.raises(ValueError):
            receipt_service.verify_prediction_input(pid,ident,expected_input_sha256='1'*64,expected_kind=kind)
    # Intentionally create a stale *invented* upload before restart: the
    # publication-only factory must neither expire it nor initialize providers.
    draft=storage/'.drafts'/uuid4().hex;draft.mkdir()
    profile=draft/'profile.json';profile.write_bytes(b'{"invented":true}')
    old=time()-172800;os.utime(profile,(old,old))
    profile_mtime=profile.stat().st_mtime_ns
    before=_snap(storage)
    # Check private project metadata/artifacts and CAS/ledger counts too.
    private_before=_snap(rt.private_root/pid)
    def forbidden(*args,**kwargs):raise AssertionError('Publication-only entered mutable generic Studio initialization.')
    for name in ('Connection','Uploads','_discard_draft','_start_worker'):
        monkeypatch.setattr(studio,name,forbidden)
    monkeypatch.setattr(studio.desktop,'Picker',forbidden)
    monkeypatch.setenv('AUTOML_DESKTOP','1')
    with pytest.raises(ValueError):
        studio.create_app(storage,ORIGIN,'publication-token',assessment_registry=reg,native_loop_admission=restored,
                          recovery_publication_only_project=pid,assessment_launcher=forbidden)
    with pytest.raises(ValueError):_publication(restored,reg,uuid4().hex,storage)
    with pytest.raises(ValueError):
        studio.create_app(storage,'http://example.test:4444','publication-token',assessment_registry=reg,
                           native_loop_admission=restored,recovery_publication_only_project=pid)
    restricted=_publication(restored,reg,pid,storage)
    with _client(restricted) as c:
        assert c.get('/api/health').status_code==401
        assert c.get(p).status_code==401 and c.get(p+'/files/report').status_code==401
        assert c.get(p,cookies=old_cookie).status_code==401  # fresh independent session
        assert c.post('/api/session',headers={'X-Launch':'wrong'}).status_code==403
        assert c.post('/api/session',headers={'X-Launch':'publication-token','X-Studio':'0'}).status_code==400
        assert c.post('/api/session',headers={'X-Launch':'publication-token'}).is_success
        health=c.get('/api/health')
        assert health.is_success and health.json()=={'ok':True,'publication_only':True}
        detail=c.get(p);assert detail.is_success
        view=detail.json()
        assert view['publication_only'] and view['new_prediction_allowed'] is False and view['can_predict'] is False
        assert view['assessment_verified'] and view['counts_toward_100'] is False and not view['official_evaluation']
        assert view['assessment_result']==before_view['assessment_result']
        assert set(r['id'] for r in view['predictions'])==set(stored)
        for kind,raw in formats.items():
            r=c.get(p+'/files/'+kind);assert r.is_success and r.content==raw
            assert r.headers['Cache-Control']=='no-store' and r.headers['Referrer-Policy']=='no-referrer'
        assert c.get(p+'/files/report?inline=true').content==formats['report']
        for ident,data in stored.items():
            r=c.get(p+'/files/'+ident);assert r.is_success and r.content==data
        assert c.get(p,headers={'Host':'example.test'}).status_code==403
        assert c.get(p,headers={'Origin':'http://example.test'}).status_code==403
        assert c.get(p,headers={'Sec-Fetch-Site':'cross-site'}).status_code==403
        foreign='/api/projects/'+uuid4().hex
        for path in ('/','/app.js','/app.css','/docs','/api/settings','/api/projects','/api/native-loop-sources',
                     '/api/desktop',p+'/events',foreign,foreign+'/files/report',p+'/files/development_report',
                     p+'/files/'+uuid4().hex,p+'/files/../settings',p+'/files/%2e%2e%2fmeta.json',p+'/files/report/'):
            assert c.get(path,follow_redirects=False).status_code==404,path
        assert c.get(p+'?project='+uuid4().hex).status_code==400
        assert c.get(p+'/files/report?inline=true&download=1').status_code==400
        # Every mutating API remains absent even for an authenticated caller.
        for path in ('/api/settings','/api/models','/api/clear','/api/upload','/api/desktop/import','/api/desktop/pick',
                     '/api/projects','/api/native-loop-sources/'+uuid4().hex+'/start',
                     '/api/native-loop-admissions/'+pid+'/cancel','/api/combined-sources/'+uuid4().hex+'/start',
                     '/api/discard/'+uuid4().hex,p+'/predict',p+'/predict-bundle',p+'/predict-bundle-fact',
                     p+'/predict-current',p+'/review-prediction',p+'/desktop-predict',p+'/resume',p+'/retry',
                     p+'/reply',p+'/cancel',p+'/delete',p+'/pdf',p+'/files/report'):
            assert c.post(path,json={}).status_code==403,path
        for verb in ('HEAD','OPTIONS','DELETE','PUT','PATCH'):
            assert c.request(verb,p).status_code==403
        assert _snap(storage)==before and profile.stat().st_mtime_ns==profile_mtime
        assert _snap(rt.private_root/pid)==private_before and _counts(reg)==[1,1,1]
        assert fake.calls==list(range(len(PHASES)))
        # No stale cached content if the pinned original project record changes
        # after the publication app is started. Only this invented file changes.
        state_path=storage/pid/'state.json';original=state_path.read_bytes()
        state=json.loads(original);state['invented_changed_state']=True
        write_atomic_bytes(state_path,json.dumps(state).encode())
        for path in ('/api/health',p,p+'/files/report',p+'/files/'+next(iter(stored))):
            assert c.get(path).status_code==404
        write_atomic_bytes(state_path,original)
        assert c.get('/api/health').is_success
        # Even a same-ID/time prediction rehashed into a valid-looking new
        # local record is not the original restarted publication evidence.
        ident=next(iter(stored));record_path=rt.private_root/pid/'published-predictions'/(ident+'.json')
        raw=record_path.read_bytes();record=json.loads(raw)
        record['predictions'][0][0]+=0.125
        record['digest']=canonical_sha256({k:v for k,v in record.items() if k!='digest'})
        write_atomic_bytes(record_path,json.dumps(record,ensure_ascii=False).encode())
        for path in ('/api/health',p,p+'/files/report',p+'/files/'+ident):
            assert c.get(path).status_code==404
        write_atomic_bytes(record_path,raw)
        assert c.get(p+'/files/'+ident).content==stored[ident]
    assert _snap(storage)==before and _snap(rt.private_root/pid)==private_before
    assert _counts(reg)==[1,1,1] and fake.calls==list(range(len(PHASES)))
