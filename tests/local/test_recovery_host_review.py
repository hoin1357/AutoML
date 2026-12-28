"""Non-score native host boundary; only invented journal/connector metadata.

The actual source/intake and committed-score reconstruction are exercised in
Studio's synthetic host integration. Here use no real app registry/Library,
source/model data, protected bodies, or external connector.
"""
from dataclasses import replace
from pathlib import Path
import pytest

from harness.native_loop_admission_runtime import NativeLoopAdmissionRuntime
from harness.recovery_checkpoint_mailbox import _canonical,_path,_pins,_proposal,_publish
from harness.recovery_library_operator import PrivateLibraryPin,ReviewedTransition,prepare_library_checkpoint
from harness.recovery_host_review import NativeHostReviewContext
from test_recovery_library_operator import A,B,J,M,CREATE,META,P


@pytest.mark.parametrize('phase', ['source','intake_committed','confirmation_committed','final_committed','completed','closed'])
@pytest.mark.parametrize('fault',['missing_fixture_pin','actual_fixture_pin','wrong_synthetic_pin','untyped_review'])
def test_actual_transition_cannot_use_legacy_or_untyped_review(tmp_path,phase,fault):
    src=replace(A,family='reviewed:example',edition='reviewed:edition',locator='https://example.test/no-body')
    cur=J
    preceding={'source':(), 'intake_committed':('source',),
        'confirmation_committed':('source','intake_committed','confirmation'),
        'final_committed':('source','intake_committed','confirmation','confirmation_committed','final'),
        'completed':('source','intake_committed','confirmation','confirmation_committed','final','final_committed'),
        'closed':('source',)}
    for q in preceding[phase]:
        cur=cur.next(manifest=M,source=src,phase=q,evidence_sha256='1'*64,
                     observed_content_sha256=('2'*64,) if q=='intake_committed' else ())
    d=tmp_path/'request';d.mkdir(mode=0o700)
    stage=tmp_path/'staging';stage.mkdir(mode=0o700)
    v=len(cur.events)
    pin=PrivateLibraryPin(P.library_file_id,P.basename,P.directory_id,v,cur.sha256)
    hashes=('3'*64,) if phase=='intake_committed' else ()
    nxt,req=_proposal(pins=_pins(B,B.sha256,M,B.sha256),expected_version=v,current=cur,manifest=M,source=src,
                      phase=phase,evidence_sha256='4'*64,observed_content_sha256=hashes,request_id='5'*32)
    path=_path(d,B.epoch_id,v);_publish(path,_canonical(req))
    result={'structuredContent':{'results':[dict(version_id=str(v),name=P.basename,size_bytes=len(cur.bytes),
                    library_file_id=P.library_file_id,file_id='prior',start_line=1,end_line=1,total_lines=1,
                    has_more=False,warnings=[],content=[cur.bytes.decode('utf-8')])]}}
    # Even the exact forged copy of a request's proposed transition does not
    # establish actual non-score/terminal evidence.
    kw=dict(staging_directory=stage,pin=pin,prior_current_read=result,binding=B,expected_binding_sha256=B.sha256,
            manifest=M,reviewed_transition=ReviewedTransition(src.binding_sha256,phase,'4'*64,hashes),
            creation_result=CREATE,native_metadata=META|dict(version_id=str(v),size_bytes=len(cur.bytes),file_id='prior'),
            current_private_scope=lambda p,f:p==pin and f=='prior')
    if fault=='actual_fixture_pin':kw['fixture_source']=src
    elif fault=='wrong_synthetic_pin':kw['fixture_source']=A
    elif fault=='untyped_review':kw['native_host_review']=lambda *x,**y:kw['reviewed_transition']
    with pytest.raises(ValueError):prepare_library_checkpoint(path,**kw)
    assert not list(stage.iterdir()) and not list(d.glob('*.response.json'))


@pytest.mark.parametrize('phase',['closed','completed','confirmation','final'])
def test_unsupported_native_host_review_cannot_be_constructed(phase):
    # Deliberately no actual runtime construction, card, ledger or files.
    rt=object.__new__(NativeLoopAdmissionRuntime)
    with pytest.raises(ValueError,match='supported native non-score'):
        NativeHostReviewContext(rt,'6'*32,object(),phase)
