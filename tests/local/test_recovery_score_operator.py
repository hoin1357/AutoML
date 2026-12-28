"""Invented journal/app metadata only; no Library connector or publisher access.

Unit separation: substitute the authoritative app metadata reader, never the
actual sidecar verifier or operator. Full original-app reconstruction is tested
in the dedicated Studio integration harness.
"""
from dataclasses import replace
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import pytest

from harness.recovery_checkpoint_mailbox import _proposal,_pins,_path,_publish,_canonical,service_checkpoint_request
from harness.recovery_epoch_journal import _hash
from harness.recovery_library_operator import (PrivateLibraryPin,ReviewedTransition,ScoreReviewContext,
                                              prepare_library_checkpoint,service_library_checkpoint)
from harness.recovery_score_attestation import (ScoreAttestationScope,ScoreAttestation,ScoreGrant,
                                              publish_score_attestation)
from harness.model_lab import app_native_loop_process as proc
from test_recovery_library_operator import A,B,J,M,CREATE,META,P


def _hashes(*names):return tuple((name,_hash(name.encode())) for name in names)


class FixtureRegistry:
    """Only invented run-state metadata; the app reader is substituted separately."""
    def __init__(self,project_id,source,phase):
        self.identity=[(B.sha256,)]
        self.run=('equivalence',source.binding_sha256,phase,0)
        self.project_id=project_id
        self.error=False
        self.reads=0

    @contextmanager
    def _transaction(self,write):
        assert write is False
        if self.error:raise sqlite3.OperationalError('invented read failure')
        self.reads+=1
        yield self

    def execute(self,query,args=()):
        if query=='SELECT recovery_binding_sha256 FROM identity' and args==():
            return SimpleNamespace(fetchall=lambda:self.identity)
        assert query=='SELECT kind,source,stage,cancelled FROM loop16_runs WHERE id=?' and args==(self.project_id,)
        return SimpleNamespace(fetchone=lambda:self.run)


def fixture(tmp,monkeypatch,phase='confirmation',*,request_digest=None,sidecar=True):
    src=replace(A,family='synthetic:test',edition='synthetic:edition')
    current=J.next(manifest=M,source=src,phase='source',evidence_sha256='1'*64)
    current=current.next(manifest=M,source=src,phase='intake_committed',evidence_sha256='2'*64,
                         observed_content_sha256=('3'*64,))
    if phase=='final':
        current=current.next(manifest=M,source=src,phase='confirmation',evidence_sha256='4'*64)
        current=current.next(manifest=M,source=src,phase='confirmation_committed',evidence_sha256='5'*64)
    grant=ScoreGrant(phase,'mae','6'*64,'7'*64,'8'*64,'5'*64 if phase=='final' else None,'9'*64,'a'*64)
    scope=ScoreAttestationScope(B.epoch_id,B.sha256,M.sha256,B.sha256,len(current.events),current.sha256,
                                 src.binding_sha256,'2'*64,'b'*64,'c'*64)
    roles=_hashes('outer','inner','consultation','ontology','search','decision_1',*(('prefinal',) if phase=='final' else ()))
    att=ScoreAttestation(scope,grant,roles,'d'*64)
    project=tmp/('e'*32); checkpoint=project/'checkpoint';stage=tmp/'stage'
    checkpoint.mkdir(mode=0o700,parents=True);project.chmod(0o700);stage.mkdir(mode=0o700)
    registry=FixtureRegistry(project.name,src,phase)  # authoritative app reader substituted here only
    context=ScoreReviewContext(project,registry,project.name,False,src,phase)
    expect=att; reviews=[]
    def read_app(project_dir,reg,**pins):
        assert project_dir==project and reg is registry
        assert pins==dict(project_id=context.project_id,bundle=False,source=src,phase=phase,binding=B,
                          expected_binding_sha256=B.sha256,expected_store_identity_sha256=B.sha256,
                          current_version=scope.expected_version,current_journal=current)
        reviews.append(expect)
        return reviews[-1]
    monkeypatch.setattr(proc,'read_native_loop_score_review',read_app,raising=False)
    att_path=publish_score_attestation(checkpoint,attestation=att) if sidecar else None
    pins=_pins(B,B.sha256,M,B.sha256)
    nxt,req=_proposal(pins=pins,expected_version=scope.expected_version,current=current,manifest=M,source=src,
                      phase=phase,evidence_sha256=request_digest or att.evidence_sha256,observed_content_sha256=(),
                      request_id='f'*32)
    path=_path(checkpoint,B.epoch_id,scope.expected_version)
    _publish(path,_canonical(req))
    pin=PrivateLibraryPin(P.library_file_id,P.basename,P.directory_id,scope.expected_version,current.sha256)
    meta=META|dict(version_id=str(pin.version),size_bytes=len(current.bytes),file_id='prior')
    def read_result(raw,v,file_id):
        return {'structuredContent':{'results':[dict(version_id=str(v),name=pin.basename,size_bytes=len(raw),
                       library_file_id=pin.library_file_id,file_id=file_id,start_line=1,end_line=1,total_lines=1,
                       has_more=False,warnings=[],content=[raw.decode('utf-8')])]}}
    read=read_result(current.bytes,pin.version,'prior')
    kw=dict(staging_directory=stage,pin=pin,binding=B,expected_binding_sha256=B.sha256,manifest=M,
            reviewed_transition=None,score_review=context,creation_result=CREATE,native_metadata=meta,
            current_private_scope=lambda p,f:p==pin and f=='prior')
    return path,kw,read,att,att_path,nxt,reviews,read_result


@pytest.mark.parametrize('phase',['confirmation','final'])
def test_exact_score_context_prepares_and_rereads_before_dispatch(tmp_path,monkeypatch,phase):
    path,kw,read,att,att_path,nxt,reviews,read_result=fixture(tmp_path,monkeypatch,phase)
    op=prepare_library_checkpoint(path,prior_current_read=read,**kw)
    assert reviews==[att] and not list(path.parent.glob('*.response.json'))
    args=op.replace_args()
    assert reviews==[att,att] and Path(args['file']).read_bytes()==nxt.bytes
    assert kw['score_review'].registry.reads==1  # late read-only run-state check
    assert args['expected_current_version']==kw['pin'].version
    receipt={'structuredContent':dict(operation='replace_library_file',status='succeeded',
              library_file_id=P.library_file_id,file_name=P.basename,directory_id=P.directory_id,
              file_id='next',file_size_bytes=len(nxt.bytes),current_version_number=kw['pin'].version+1,
              external_connectors_accessed=False,xattrs=[])}
    assert op.readback_args(receipt)==P.read_args()
    response,pin=op.finish(read_result(nxt.bytes,kw['pin'].version+1,'next'))
    assert response.exists() and pin.checkpoint_sha256==nxt.sha256
    assert not list(path.parent.glob('*.abandoned'))
    with pytest.raises(ValueError):op.replace_args()
    with pytest.raises((ValueError,FileExistsError)):prepare_library_checkpoint(path,prior_current_read=read,**kw)


@pytest.mark.parametrize('phase',['confirmation','final'])
@pytest.mark.parametrize('fault',['transition_only','transition_plus','no_context','missing','tampered','digest','wrong_card',
                                 'wrong_phase','wrong_project','scope','binding','truncated','forged_role'])
def test_score_denies_even_plausible_request_without_independent_evidence(tmp_path,monkeypatch,phase,fault):
    path,kw,read,att,att_path,nxt,reviews,_=fixture(tmp_path,monkeypatch,phase,
        request_digest='f'*64 if fault=='digest' else None,sidecar=fault!='missing')
    event=nxt.events[-1]
    if fault in ('transition_only','transition_plus'):
        kw['reviewed_transition']=ReviewedTransition(event.source_binding_sha256,event.phase,event.evidence_sha256)
        if fault=='transition_only':kw['score_review']=None
    elif fault=='no_context':kw['score_review']=None
    elif fault=='tampered':att_path.write_bytes(replace(att,frozen_sha256='f'*64).bytes)
    elif fault=='truncated':att_path.write_bytes(att.bytes[:-1])
    elif fault=='forged_role':
        forged=replace(att,ordered_roles=(*att.ordered_roles[:-1],(att.ordered_roles[-1][0],'0'*64)))
        assert forged.evidence_sha256==att.evidence_sha256
        att_path.write_bytes(forged.bytes)
    elif fault=='wrong_card':kw['score_review']=replace(kw['score_review'],source=replace(kw['score_review'].source,edition='synthetic:other'))
    elif fault=='wrong_phase':kw['score_review']=replace(kw['score_review'],phase='final' if phase=='confirmation' else 'confirmation')
    elif fault=='wrong_project':
        other=tmp_path/('d'*32);other.mkdir(mode=0o700);(other/'checkpoint').mkdir(mode=0o700)
        kw['score_review']=replace(kw['score_review'],project_dir=other,project_id=other.name)
    elif fault=='scope':kw['current_private_scope']=lambda *a:False
    elif fault=='binding':kw['expected_binding_sha256']='f'*64
    with pytest.raises((ValueError,OSError)):
        service_library_checkpoint(path,read=lambda args:read,replace=lambda _:pytest.fail('No CAS on unverified app evidence'),**kw)
    assert not list(path.parent.glob('*.response.json')) and not list(kw['staging_directory'].iterdir())


@pytest.mark.parametrize('fault',['sidecar','abandoned','payload','request','scope'])
def test_dispatch_denies_after_preparation_if_any_check_changes(tmp_path,monkeypatch,fault):
    path,kw,read,att,att_path,nxt,reviews,_=fixture(tmp_path,monkeypatch)
    authorized=[True]
    kw['current_private_scope']=lambda *a:authorized[0]
    op=prepare_library_checkpoint(path,prior_current_read=read,**kw)
    if fault=='scope':authorized[0]=False
    elif fault=='sidecar':att_path.unlink()
    elif fault=='abandoned':path.with_name(path.name.replace('.request.json','.abandoned')).write_bytes(b'abandoned')
    elif fault=='payload':op._payload.write_bytes(b'bad')
    elif fault=='request':path.write_bytes(b'bad')
    with pytest.raises((ValueError,OSError)):op.replace_args()
    with pytest.raises(ValueError,match='already dispatched'):op.replace_args()
    assert not list(path.parent.glob('*.response.json'))


@pytest.mark.parametrize('phase',['confirmation','final'])
@pytest.mark.parametrize('fault',['abandoned','claim_changed','claim_missing','request_changed','payload_changed',
                                 'response','cancelled','terminal','wrong_source','wrong_kind','missing_run',
                                 'wrong_binding','registry_read_failed'])
def test_late_changes_during_second_review_never_yield_cas_arguments(tmp_path,monkeypatch,phase,fault):
    path,kw,read,att,att_path,nxt,reviews,_=fixture(tmp_path,monkeypatch,phase)
    op=prepare_library_checkpoint(path,prior_current_read=read,**kw)
    assert reviews==[att]
    registry=kw['score_review'].registry
    original=proc.read_native_loop_score_review
    marker=path.with_name(path.name.replace('.request.json','.response.json'))
    claim=path.with_name(path.name.replace('.request.json','.claim'))

    def change_after_app_review(*args,**pins):
        # The costly second appraisal still returns the exact same attestation.
        # Simulate a concurrent late update while it was in progress, before
        # any dispatch arguments can be returned to the connector host.
        result=original(*args,**pins)
        if fault=='abandoned':path.with_name(path.name.replace('.request.json','.abandoned')).write_bytes(b'late-cancel')
        elif fault=='claim_changed':claim.write_bytes(b'changed')
        elif fault=='claim_missing':claim.unlink()
        elif fault=='request_changed':path.write_bytes(b'changed')
        elif fault=='payload_changed':op._payload.write_bytes(b'changed')
        elif fault=='response':marker.write_bytes(b'not-a-valid-ack')
        elif fault=='cancelled':registry.run=(*registry.run[:3],1)
        elif fault=='terminal':registry.run=(*registry.run[:2],'cancelled',0)
        elif fault=='wrong_source':registry.run=(registry.run[0],'0'*64,*registry.run[2:])
        elif fault=='wrong_kind':registry.run=('bundle',*registry.run[1:])
        elif fault=='missing_run':registry.run=None
        elif fault=='wrong_binding':registry.identity=[('0'*64,)]
        elif fault=='registry_read_failed':registry.error=True
        return result

    monkeypatch.setattr(proc,'read_native_loop_score_review',change_after_app_review)
    with pytest.raises((ValueError,OSError)):op.replace_args()
    assert reviews==[att,att]
    with pytest.raises(ValueError,match='already dispatched'):op.replace_args()
    # No new ACK was emitted; only our deliberately injected invalid marker,
    # if any, remains. No fake CAS call or connector was made.
    assert marker.read_bytes()==b'not-a-valid-ack' if fault=='response' else not marker.exists()


@pytest.mark.parametrize('phase',['confirmation','final'])
def test_v2_score_request_refuses_legacy_schema_and_generic_actual_source(tmp_path,monkeypatch,phase):
    import json
    path,kw,read,att,att_path,nxt,reviews,_=fixture(tmp_path,monkeypatch,phase)
    req=json.loads(path.read_bytes());assert req['schema_version']=='recovery-score-checkpoint-request.v2'
    old=dict(req,schema_version='recovery-checkpoint-request.v1')
    path.write_bytes(_canonical(old))
    with pytest.raises(ValueError):prepare_library_checkpoint(path,prior_current_read=read,**kw)
    assert not list(path.parent.glob('*.claim')) and not reviews
    actual=replace(kw['score_review'].source,family='not-a-fixture',edition='reviewed',locator='https://example.test/no-body')
    class Forbidden:
        def read(self):pytest.fail('Generic CAS cannot service actual source')
    with pytest.raises(ValueError,match='invented-fixture-only'):
        service_checkpoint_request(path,store=Forbidden(),binding=B,expected_binding_sha256=B.sha256,
            manifest=M,expected_store_identity_sha256=B.sha256,fixture_source=actual)
