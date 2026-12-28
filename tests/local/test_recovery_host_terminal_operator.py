"""Invented terminal operator wiring; no actual Library or publication source.

Substitute phase-specific authoritative reviewers here only. The corresponding
original app/terminal and archive review modules have independent fixture tests;
these tests check that native CAS cannot bypass them or use wrong/stale proof.
"""
from dataclasses import replace
from pathlib import Path
import pytest

from harness.recovery_checkpoint_mailbox import _canonical,_path,_pins,_proposal,_publish
from harness.recovery_library_operator import PrivateLibraryPin,ReviewedTransition,prepare_library_checkpoint
from test_recovery_library_operator import A,B,J,M,CREATE,META,P


def fixture(tmp_path,phase,source=A):
    q=J
    phases=('source',) if phase=='closed' else ('source','intake_committed','confirmation','confirmation_committed','final','final_committed')
    for step in phases:
        q=q.next(manifest=M,source=source,phase=step,evidence_sha256='1'*64,
                 observed_content_sha256=('2'*64,) if step=='intake_committed' else ())
    d=tmp_path/'checkpoint';d.mkdir(mode=0o700)
    stage=tmp_path/'stage';stage.mkdir(mode=0o700)
    version=len(q.events);pin=PrivateLibraryPin(P.library_file_id,P.basename,P.directory_id,version,q.sha256)
    nxt,req=_proposal(pins=_pins(B,B.sha256,M,B.sha256),expected_version=version,current=q,manifest=M,source=source,
                      phase=phase,evidence_sha256='4'*64,observed_content_sha256=(),request_id='5'*32)
    path=_path(d,B.epoch_id,version);_publish(path,_canonical(req))
    def read_result(raw,v,file_id):
        return {'structuredContent':{'results':[dict(version_id=str(v),name=P.basename,size_bytes=len(raw),
                    library_file_id=P.library_file_id,file_id=file_id,start_line=1,end_line=1,total_lines=1,
                    has_more=False,warnings=[],content=[raw.decode('utf-8')])]}}
    kw=dict(staging_directory=stage,pin=pin,prior_current_read=read_result(q.bytes,version,'prior'),
            binding=B,expected_binding_sha256=B.sha256,manifest=M,reviewed_transition=None,
            creation_result=CREATE,native_metadata=META|dict(version_id=str(version),size_bytes=len(q.bytes),file_id='prior'),
            current_private_scope=lambda p,f:p==pin and f=='prior')
    return path,kw,nxt,read_result


def reviewers():
    from harness.recovery_host_closed_review import NativeHostClosedReviewContext
    from harness.recovery_host_completion_review import NativeHostCompletionReviewContext
    return {'closed':NativeHostClosedReviewContext,'completed':NativeHostCompletionReviewContext}


def typed_stub(monkeypatch,phase,source,calls,*,fault=None):
    cls=reviewers()[phase];ctx=object.__new__(cls)
    expected=ReviewedTransition(source.binding_sha256,phase,'4'*64)
    monkeypatch.setattr(cls,'source',property(lambda self:source),raising=False)
    def verify(self,claim,**pins):
        assert type(self) is cls and pins['binding']==B and pins['manifest']==M and pins['expected_binding_sha256']==B.sha256
        assert claim.expected_version==pins['prior'].version
        calls.append('review')
        if fault=='bad_evidence' or (fault=='late_change' and calls.count('review')==2):
            return replace(expected,evidence_sha256='0'*64)
        return expected
    monkeypatch.setattr(cls,'verify',verify)
    if phase=='closed':
        def current(self,*,expected_binding_sha256):
            assert expected_binding_sha256==B.sha256
            calls.append('current')
            if fault=='late_cancel':raise ValueError('invented late cancel')
        monkeypatch.setattr(cls,'verify_current_run',current)
    return ctx


@pytest.mark.parametrize('phase,source_mode',[('closed','synthetic'),('closed','actual_style'),('completed','synthetic')])
def test_typed_terminal_review_rechecked_before_args_and_exact_readback(tmp_path,monkeypatch,phase,source_mode):
    # The actual-style case is a reserved example locator and invented proof;
    # it checks the typed operator route, not real source access or evaluation.
    source=(replace(A,family='reviewed:example',edition='reviewed:edition',locator='https://example.test/no-body')
            if source_mode=='actual_style' else A)
    path,kw,nxt,read_result=fixture(tmp_path,phase,source);calls=[]
    kw['native_host_review']=typed_stub(monkeypatch,phase,source,calls)
    op=prepare_library_checkpoint(path,**kw)
    assert calls==['review'] and not list(path.parent.glob('*.response.json'))
    args=op.replace_args()
    assert calls==['review','review']+(['current'] if phase=='closed' else [])
    assert Path(args['file']).read_bytes()==nxt.bytes and args['expected_current_version']==kw['pin'].version
    v=kw['pin'].version+1
    receipt={'structuredContent':dict(operation='replace_library_file',status='succeeded',library_file_id=P.library_file_id,
              file_name=P.basename,directory_id=P.directory_id,file_id='next',file_size_bytes=len(nxt.bytes),
              current_version_number=v,external_connectors_accessed=False,xattrs=[])}
    assert op.readback_args(receipt)==P.read_args()
    ack,pin=op.finish(read_result(nxt.bytes,v,'next'))
    assert ack.exists() and pin.checkpoint_sha256==nxt.sha256
    with pytest.raises((ValueError,FileExistsError)):prepare_library_checkpoint(path,**kw)


@pytest.mark.parametrize('phase',['closed','completed'])
@pytest.mark.parametrize('fault',['bad_evidence','late_change','wrong_type'])
def test_terminal_operator_refuses_wrong_type_or_changed_review(tmp_path,monkeypatch,phase,fault):
    path,kw,nxt,_=fixture(tmp_path,phase);calls=[]
    kw['native_host_review']=typed_stub(monkeypatch,('completed' if phase=='closed' else 'closed') if fault=='wrong_type' else phase,A,calls,fault=fault)
    if fault=='late_change':
        op=prepare_library_checkpoint(path,**kw)
        with pytest.raises(ValueError):op.replace_args()
        with pytest.raises(ValueError):op.replace_args()
        assert calls==['review','review']
    else:
        with pytest.raises(ValueError):prepare_library_checkpoint(path,**kw)
        assert calls==([] if fault=='wrong_type' else ['review'])
        assert not list(kw['staging_directory'].iterdir())
    assert not list(path.parent.glob('*.response.json'))


def test_closed_operator_refuses_late_cancellation(tmp_path,monkeypatch):
    path,kw,nxt,_=fixture(tmp_path,'closed');calls=[]
    kw['native_host_review']=typed_stub(monkeypatch,'closed',A,calls,fault='late_cancel')
    op=prepare_library_checkpoint(path,**kw)
    with pytest.raises(ValueError):op.replace_args()
    with pytest.raises(ValueError):op.replace_args()
    assert calls==['review','review','current'] and not list(path.parent.glob('*.response.json'))


@pytest.mark.parametrize('source_mode',['actual','different_fixture'])
def test_completed_cannot_activate_actual_or_mismatched_source_even_with_typed_review(tmp_path,monkeypatch,source_mode):
    source=replace(A,family='reviewed:example',edition='reviewed:edition',locator='https://example.test/no-body') if source_mode=='actual' else replace(A,edition='synthetic:different')
    path,kw,nxt,_=fixture(tmp_path,'completed',source);calls=[]
    kw['native_host_review']=typed_stub(monkeypatch,'completed',source if source_mode=='actual' else A,calls)
    with pytest.raises(ValueError):prepare_library_checkpoint(path,**kw)
    assert not calls and not list(kw['staging_directory'].iterdir()) and not list(path.parent.glob('*.response.json'))
