"""Guarded native host tests. All rows, identities, manifests/stores and role wires invented."""
from dataclasses import asdict,replace
import sqlite3
from time import monotonic,sleep

import pytest

from harness.assessment_host import AssessmentHostRegistry
from harness.evaluator_reservation import CustodyLedger
from harness.source_intake_reservation import SourceIntakeLedger
from harness.native_loop_admission_runtime import NativeLoopAdmissionRuntime
from harness.recovery_epoch_guard import (HistoricalExclusion, RecoveryEpochBinding,
                                   RecoveryEpochManifest, install_new_epoch_exclusions)
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.recovery_runtime_gate import (NativeLoopRecoveryConfig, reviewed_card_sha256, require_gate_context,
                       recovery_marked, install_new_registry_marker, runtime_build_pins)
import test_studio_native_loop_e2e as fixtures

pytestmark=pytest.mark.local_contract


def registry(home):
    home.mkdir(mode=0o700)
    s=SourceIntakeLedger.initialize(home/'source.db')
    c=CustodyLedger.initialize(home/'confirmation.db');f=CustodyLedger.initialize(home/'final.db')
    return AssessmentHostRegistry.initialize(home/'registry.db',intake_ledger=s,confirmation_ledger=c,final_ledger=f)


def guarded(tmp,*,family='synthetic:old',content=(),reviewed=(),deadline=2):
    reg=registry(tmp/'new')
    history=RecoveryEpochManifest('1'*32,('2'*32,),0,(HistoricalExclusion(
                family,'possibly_accessed',('OpenML:987654321','DOI:10.9999/xyz'),content,'invented previous edition'),))
    b=RecoveryEpochBinding(history.epoch_id,history.sha256,reg.store_id,*(x.store_id for x in reg._ledgers()),*runtime_build_pins())
    kwargs=dict(manifest=history,expected_manifest_sha256=history.sha256,binding=b,expected_binding_sha256=b.sha256)
    for ledger in reg._ledgers():
        install_new_epoch_exclusions(ledger,**kwargs)
    install_new_registry_marker(reg,**kwargs)
    j=RecoveryCheckpointJournal(b.epoch_id,history.sha256,b.sha256)
    conf=NativeLoopRecoveryConfig(**kwargs,expected_store_identity_sha256=b.sha256,initial_version=1,
                               initial_journal_bytes=j.bytes,expected_initial_checkpoint_sha256=j.sha256,
                               timeout_seconds=deadline,reviewed_cards=reviewed)
    folder=tmp/'native';folder.mkdir(mode=0o700)
    return reg,conf,folder


def wrapped(tmp,bundle):
    home=tmp/'builder';home.mkdir()
    return fixtures._host(home,bundle)[2]


def start(rt,w,storage):
    storage.mkdir()
    h=rt.cards()[0]['handle']
    return rt.begin(h,name='invented',message=w.base.accepted_goal,research_mode=w.base.research_mode,
                    consent=True,storage=storage)['id']


@pytest.mark.parametrize('bundle',(False,True))
def test_missing_external_ack_does_not_start_first_planning_role_or_ledger(tmp_path,bundle):
    w=wrapped(tmp_path,bundle)
    reg,c,home=guarded(tmp_path,reviewed=(reviewed_card_sha256(w),),deadline=.4)
    rt=NativeLoopAdmissionRuntime(home,reg,sources=(w,),recovery=c,initialize=True)
    assert rt.cards()[0]['available']
    pid=start(rt,w,tmp_path/'projects')
    t=monotonic()+10
    while monotonic()<t and rt.status(pid)['stage']!='failed':sleep(.04)
    st=rt.status(pid)
    assert st['stage']=='failed' and st['calls_consumed']==0 and st['checkpoint_blocked']
    assert st['checkpoint_phase'] is None and not (home/pid/'evaluator').exists()
    assert not list((home/pid/'mailbox').glob('*/request.json'))
    assert [fixtures._rows(reg._intake,'intakes'), fixtures._rows(reg._confirmation),fixtures._rows(reg._final)]==[0,0,0]
    assert not rt.cards()[0]['available']
    with pytest.raises(ValueError):NativeLoopAdmissionRuntime(home,reg,sources=(w,))
    archival=NativeLoopAdmissionRuntime(home,reg)
    with pytest.raises(ValueError):archival.require_published_checkpoint(pid,source=w.base.source,
                                                phase='final_committed',evidence_sha256='d'*64)


def test_previous_alias_and_denied_unreviewed_or_promised_member(tmp_path):
    w=wrapped(tmp_path,True)
    member=w.base.metadata.publisher.lookups[0].publisher_sha256
    m=w.base.metadata.model_dump(mode='json')
    digest='c'*64
    m['publisher']['lookups'][0]['publisher_sha256']=digest
    metadata=type(w.base.metadata).model_validate(m)
    s=replace(w.base.source,descriptor_sha256=metadata.publisher.descriptor_sha256)
    p=replace(w.base.planning,source_binding_sha256=s.binding_sha256,descriptor_sha256=metadata.descriptor_sha256)
    b=replace(w.base,metadata=metadata,source=s,planning=p,expected_planning_sha256=p.planning_sha256)
    p2=type(w.planning)(**asdict(p));alt=replace(w,base=b,planning=p2,expected_planning_sha256=p2.planning_sha256)
    reg,c,home=guarded(tmp_path,content=(digest,),reviewed=(reviewed_card_sha256(alt),))
    rt=NativeLoopAdmissionRuntime(home,reg,sources=(w,alt),initialize=True,recovery=c)
    assert [x['available'] for x in rt.cards()]==[False,False] and not list(home.iterdir())
    h=c.expected_manifest_sha256
    for v in ('https://openml.org/d/0987654321','https://api.openml.org/api/v1/json/data/987654321',
               'https://dx.doi.org/10.9999/XYZ'):
        with pytest.raises(ValueError):c.manifest.require_new_source(replace(s,locator=v),expected_manifest_sha256=h)
    with pytest.raises(ValueError):c.manifest.require_new_source(replace(s,edition='openml-987654321'),expected_manifest_sha256=h)
    c.manifest.require_new_source(replace(s,locator='https://openml.org/data/v1/download/987654321'),expected_manifest_sha256=h)


def test_pinned_journal_build_and_fresh_registry_and_old_native_rejected(tmp_path):
    w=wrapped(tmp_path,False)
    reg,c,home=guarded(tmp_path,reviewed=(reviewed_card_sha256(w),))
    assert recovery_marked(reg)
    with pytest.raises(ValueError):replace(c,expected_store_identity_sha256='a'*64)
    with pytest.raises(ValueError):replace(c,expected_initial_checkpoint_sha256='f'*64)
    with pytest.raises(ValueError):NativeLoopAdmissionRuntime(home,registry(tmp_path/'foreign'),recovery=c,initialize=True)
    from harness.equivalence_admission_runtime import EquivalenceAdmissionRuntime
    with pytest.raises(ValueError):EquivalenceAdmissionRuntime(home,reg,sources=(w.base,),initialize=True)
    rt=NativeLoopAdmissionRuntime(home,reg,recovery=c,sources=(w,),initialize=True)
    with reg._transaction(False) as db:
        old_select=db.execute('SELECT * FROM identity').fetchall()
        assert old_select!=[(1,*reg._identity())] # old binary's mandatory check
    altered=replace(c.binding,dependency_sha256='e'*64)
    with pytest.raises(ValueError):replace(c,binding=altered)
    with reg._confirmation._transaction(True) as db:db.execute('DROP TRIGGER recovery_block_alias_insert')
    with pytest.raises(ValueError):start(rt,w,tmp_path/'attempt')
    assert not list(home.iterdir())


def test_unresolved_and_unguarded_evaluator_cannot_use_valid_external_journal(tmp_path):
    w=wrapped(tmp_path,False)
    reg,c,home=guarded(tmp_path,reviewed=(reviewed_card_sha256(w),))
    s=replace(w.base.source,family='unrelated',aliases=(),locator='https://old.invalid/x')
    j=c.journal.next(manifest=c.manifest,source=s,phase='source',evidence_sha256='a'*64)
    c=replace(c,initial_journal_bytes=j.bytes,expected_initial_checkpoint_sha256=j.sha256)
    rt=NativeLoopAdmissionRuntime(home,reg,recovery=c,sources=(w,),initialize=True)
    assert not rt.cards()[0]['available']
    with pytest.raises(ValueError):require_gate_context(reg,None,source=w.base.source)
    unbound=c.open_mailbox(tmp_path/'not-a-worker',source=w.base.source,cancelled=None)
    with pytest.raises(ValueError,match='original approved'):
        require_gate_context(reg,unbound,source=w.base.source)


def test_durable_prebody_defer_and_publication_project_pin(tmp_path):
    import json
    from harness._artifact_io import json_bytes,write_atomic_bytes
    from harness.recovery_checkpoint_mailbox import service_checkpoint_request
    from harness.recovery_runtime_gate import reviewed_source_intent_sha256
    w=wrapped(tmp_path,False)
    reg,c,home=guarded(tmp_path,reviewed=(reviewed_card_sha256(w),),deadline=8)
    class Fake:
        v=1
        raw=c.journal.bytes
        def read(self):return self.v,self.raw
        def compare_and_swap(self,v,raw):
            assert v==self.v;self.v+=1;self.raw=raw
            return self.v
    external=Fake()
    rt=NativeLoopAdmissionRuntime(home,reg,sources=(w,),recovery=c,initialize=True)
    pid=start(rt,w,tmp_path/'projects')
    handled=set();phases=[];end=monotonic()+22
    while monotonic()<end:
        for p in sorted((home/pid/'checkpoint').glob('*.request.json')):
            if p in handled:continue
            req=json.loads(p.read_bytes())
            if req['phase']=='source':
                assert req['evidence_sha256']==reviewed_source_intent_sha256(pid,w)
                assert not list((home/pid/'mailbox').glob('*/request.json'))
            phases.append(req['phase']);handled.add(p)
            service_checkpoint_request(p,store=external,fixture_source=w.base.source,binding=c.binding,manifest=c.manifest,
                        expected_store_identity_sha256=c.binding.sha256,expected_binding_sha256=c.binding.sha256)
        for p in sorted((home/pid/'mailbox').glob('*/request.json')):
            if p in handled:continue
            req=json.loads(p.read_bytes())
            assert req['native_phase']=='outer' and phases==['source']
            write_atomic_bytes(p.with_name('response.json'),json_bytes(dict(request_id=req['request_id'],
               request_sha256=req['request_sha256'],raw_response=json.dumps(dict(action='defer',plan=None,
                                                  reason='Invented unresolved independence evidence.')))))
            handled.add(p)
        st=rt.status(pid)
        if st['stage'] in ('failed','deferred','cancelled'):break
        sleep(.03)
    assert st['stage']=='deferred' and st['checkpoint_phase']=='closed' and st['calls_consumed']==1
    assert phases==['source','closed'] and [fixtures._rows(reg._intake,'intakes'),fixtures._rows(reg._confirmation),
                  fixtures._rows(reg._final)]==[0,0,0]
    j=RecoveryCheckpointJournal.read(external.raw)
    c=replace(c,initial_version=external.v,initial_journal_bytes=j.bytes,expected_initial_checkpoint_sha256=j.sha256)
    reopened=NativeLoopAdmissionRuntime(home,reg,sources=(w,),recovery=c)
    assert reopened.status(pid)['checkpoint_phase']=='closed' and not reopened.cards()[0]['available']
    with pytest.raises(ValueError):
        reopened.require_published_checkpoint(pid,source=w.base.source,phase='final_committed',evidence_sha256='f'*64)


def test_reviewed_bundle_documentary_edition_and_promises_survive_early_close(tmp_path):
    """Only invented .test locators, zero network, never run even a role."""
    from types import SimpleNamespace
    from harness.recovery_runtime_gate import _require_documentary_aliases,_fresh,_declared_content
    w=wrapped(tmp_path,True)
    h='b'*64;e='a'*64
    p=SimpleNamespace(source_edition_sha256=e,fact=SimpleNamespace(publisher_sha256=None),
                         lookups=[SimpleNamespace(publisher_sha256=h)])
    s=replace(w.base.source,family='reviewed-test-bundle',edition='test-v1',aliases=('reviewed-test-member',),
                    locator='https://invented.test/facts')
    with pytest.raises(ValueError,match='explicitly'):_require_documentary_aliases(s,p)
    s=replace(s,aliases=(*s.aliases,'recovery-bundle-edition:'+e,'recovery-promised-content:'+h))
    _require_documentary_aliases(s,p)
    assert _declared_content(s,p)==frozenset({h})
    m=RecoveryEpochManifest('3'*32,('4'*32,),0,(
        HistoricalExclusion('old','possibly_accessed',('recovery-promised-content:'+'c'*64,),(),'invented catalogue'),))
    with pytest.raises(ValueError):m.require_new_content(('c'*64,),expected_manifest_sha256=m.sha256)
    j=RecoveryCheckpointJournal(m.epoch_id,m.sha256,'d'*64)
    j=j.next(manifest=m,source=s,phase='source',evidence_sha256='9'*64)
    j=j.next(manifest=m,source=s,phase='closed',evidence_sha256='9'*64)
    for alias in ('recovery-promised-content:'+h,'recovery-bundle-edition:'+e):
        replacement=replace(s,family='different',aliases=(alias,),locator='https://distinct.test/changed')
        with pytest.raises(ValueError):_fresh(j,replacement,_declared_content(replacement))


def test_live_flat_documented_raw_pin_checked_before_role_or_intent(tmp_path):
    w=wrapped(tmp_path,False);h='c'*64
    reg,c,home=guarded(tmp_path,content=(h,))
    def live(known,alias):
        norm=replace(w.base.normalization,expected_raw_sha256=known)
        s=replace(w.base.source,family='invented standalone',edition='v1',
                  aliases=(('recovery-promised-content:'+alias,) if alias else ()),
                  locator='https://data.test/not-fetched',normalization_sha256=norm.digest)
        doc=w.base.descriptor.model_copy(update={'source_binding_sha256':s.binding_sha256})
        plan=replace(w.base.planning,source_binding_sha256=s.binding_sha256,descriptor_sha256=doc.descriptor_sha256)
        base=replace(w.base,normalization=norm,descriptor=doc,source=s,planning=plan,fixture_bytes=None,
                     approved_publisher_host='data.test',expected_planning_sha256=plan.planning_sha256)
        scope=type(w.planning)(**asdict(plan))
        return replace(w,base=base,planning=scope,expected_planning_sha256=scope.planning_sha256)
    cards=(live(h,None),live(h,'d'*64),live(h,h),live('d'*64,'d'*64),live(None,None))
    c=replace(c,reviewed_cards=tuple(map(reviewed_card_sha256,cards)))
    rt=NativeLoopAdmissionRuntime(home,reg,recovery=c,sources=cards,initialize=True,enable_live_sources=True)
    entries=rt.cards()
    assert [a['available'] for a in entries]==[False,False,False,True,True]
    for entry,card in zip(entries[:3],cards[:3]):
        with pytest.raises(ValueError):
            rt.begin(entry['handle'],name='invented',consent=True,message=card.base.accepted_goal,
                     research_mode=card.base.research_mode,storage=tmp_path)
    assert not list(home.iterdir()) and fixtures._rows(reg._intake,'intakes')==0
