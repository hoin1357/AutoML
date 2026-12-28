"""Documentary-only collision checks. Reserved .test names; no worker, body, provider or evaluation."""
from dataclasses import asdict,replace

import pytest

from harness.broker.dot_native_loop_transport import BundleLoopPlanningScope
from harness.native_loop_admission_runtime import BundleLoopApprovedSource,NativeLoopAdmissionRuntime
from harness.equivalence_admission_runtime import EquivalenceAdmissionRuntime
from harness.native_admission_intent import native_intent_keys
import test_studio_bundle_native_e2e as multi
import test_studio_equivalence_native_e2e as single
from test_studio_combined_fixture_e2e import _rows

pytestmark=pytest.mark.local_contract


@pytest.mark.parametrize('first_bundle',[False,True])
def test_spent_prebody_constituent_intent_blocks_standalone_other_version(tmp_path,monkeypatch,first_bundle):
    from threading import Thread
    disabled=[]
    monkeypatch.setattr(Thread,'start',lambda self:disabled.append(True))
    pair=tmp_path/'pair';one=tmp_path/'one'
    pair.mkdir();one.mkdir()
    _,_,reg,b=multi._host(pair)
    _,_,_,e,_=single._host(one)
    host='research.example.test';href='https://'+host+'/reference.csv'
    src=replace(b.source,family='invented:archive',edition='v1',aliases=('invented:fact',href),locator='https://'+host+'/pair.zip')
    plan=replace(b.planning,source_binding_sha256=src.binding_sha256)
    b=replace(b,source=src,planning=plan,expected_planning_sha256=plan.planning_sha256,
              member_aliases={multi.FACT:('invented:fact',),multi.LOOKUP:(href,)},approved_publisher_host=host,fixture_bytes=None)
    plan=BundleLoopPlanningScope(**asdict(plan))
    wrapped=BundleLoopApprovedSource(b,plan,plan.planning_sha256)
    src=replace(e.source,family='invented:solo',edition='v2',aliases=('invented:standalone',),locator=href)
    desc=e.descriptor.model_copy(update={'source_binding_sha256':src.binding_sha256})
    plan=replace(e.planning,source_binding_sha256=src.binding_sha256,descriptor_sha256=desc.descriptor_sha256)
    e=replace(e,source=src,descriptor=desc,planning=plan,expected_planning_sha256=plan.planning_sha256,
              fixture_bytes=None,approved_publisher_host=host)
    root=tmp_path/'v2';root.mkdir(mode=0o700)
    loop=NativeLoopAdmissionRuntime(root,reg,sources=(wrapped,),initialize=True,enable_live_sources=True)
    root=tmp_path/'v1';root.mkdir(mode=0o700)
    old=EquivalenceAdmissionRuntime(root,reg,sources=(e,),initialize=True,enable_live_sources=True)
    storage=tmp_path/'projects';storage.mkdir()
    (r1,r2),(card1,card2)=((loop,old),(b,e)) if first_bundle else ((old,loop),(e,b))
    source1,=r1.cards();source2,=r2.cards()
    assert source1['available'] and source2['available']
    def begin(rt,source,card):
        return rt.begin(source['handle'],name='invented',message=card.accepted_goal,research_mode=card.research_mode,
                        consent=True,storage=storage)
    pid=begin(r1,source1,card1)['id']
    r1.cancel(pid);r1._stage(pid,'cancelled',0)
    assert r1.status(pid)['stage']=='cancelled'
    assert not r2.cards()[0]['available']
    with pytest.raises(ValueError):
        begin(r2,source2,card2)
    assert disabled==[True] and [_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]==[0,0,0]
    # Both old namespaces survive: no rewrites of pre-v2 spent rows are required.
    assert b.source._keys() & set(native_intent_keys(e.source))
    assert e.source._keys() & set(native_intent_keys(b.source,bundle_publisher=b.metadata.publisher))


def test_known_member_digest_in_existing_intake_has_no_new_role_or_reservation(tmp_path):
    """Existing registry, ordinary prior intake only, no prior score and no alias intersection."""
    from hashlib import sha256
    from harness.broker.dot_bundle_native_transport import BundleNativeMetadata
    from harness.bundle_admission_runtime import BundleAdmissionRuntime
    _,old,reg,b=multi._host(tmp_path)
    digest=sha256(b'invented prior member bytes').hexdigest()
    pub=b.metadata.model_dump(mode='json')
    pub['publisher']['lookups'][0]['publisher_sha256']=digest
    m=BundleNativeMetadata.model_validate(pub)
    source=replace(b.source,descriptor_sha256=m.publisher.descriptor_sha256)
    plan=replace(b.planning,source_binding_sha256=source.binding_sha256,descriptor_sha256=m.descriptor_sha256)
    card=replace(b,source=source,metadata=m,planning=plan,expected_planning_sha256=plan.planning_sha256)
    scope=BundleLoopPlanningScope(**asdict(plan))
    wrapped=BundleLoopApprovedSource(card,scope,scope.planning_sha256)
    home=tmp_path/'v2';home.mkdir(mode=0o700)
    loop=NativeLoopAdmissionRuntime(home,reg,sources=(wrapped,),initialize=True)
    v1=BundleAdmissionRuntime(old.private_root,reg,sources=(card,))
    assert v1.cards()[0]['available'] and loop.cards()[0]['available']
    prior=replace(b.source,family='synthetic:earlier-solo',aliases=('synthetic:unrelated',),locator='https://prior.invalid/one.csv')
    token=reg._intake.reserve(prior)
    reg._intake.commit(prior,token,retrieved_locator=prior.locator,raw_sha256=digest,normalized_sha256=digest,
                       custody_artifact_sha256=sha256(b'invented retained artifact').hexdigest())
    for rt in (v1,loop):
        src,=rt.cards()
        assert not src['available']
        with pytest.raises(ValueError):
            rt.begin(src['handle'],name='demo',message=b.accepted_goal,research_mode=b.research_mode,consent=True,storage=tmp_path)
    assert not list(home.iterdir()) and not list(old.private_root.iterdir())
    assert [_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]==[1,0,0]
