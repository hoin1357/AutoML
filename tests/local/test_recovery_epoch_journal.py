"""Invented checkpoint store, no actual Library or data calls."""
import json
import pytest
from harness.recovery_epoch_guard import RecoveryEpochManifest,HistoricalExclusion
from harness.recovery_epoch_journal import RecoveryCheckpointJournal,checkpoint_new_phase
from harness.source_intake_reservation import ApprovedSource
M=RecoveryEpochManifest('2'*32,('1'*32,),1,(HistoricalExclusion('old','completed_report',('old-alias',),(),'invented marker'),))
A=ApprovedSource('synthetic:new','synthetic:fixture',('synthetic:new-alias',),'https://fixture.invalid/new.csv','a'*64,'b'*64)
B=ApprovedSource('synthetic:other','synthetic:fixture',('synthetic:new-alias',),'https://fixture.invalid/other.csv','a'*64,'b'*64)
J=RecoveryCheckpointJournal(M.epoch_id,M.sha256,'c'*64)
class Store:
    def __init__(self):self.v=0;self.raw=J.bytes;self.fail=None
    def read(self):
        if self.fail=='readback' and self.v:return self.v,b'wrong'
        return self.v,self.raw
    def compare_and_swap(self,v,data):
        if v!=self.v:raise ValueError('version conflict')
        self.v+=1;self.raw=data
        if self.fail=='uncertain':raise OSError('uncertain write')
        return self.v

def check(s,p,source=A,expected=None,hashes=()):return checkpoint_new_phase(s,expected_version=s.v,expected_checkpoint_sha256=expected or RecoveryCheckpointJournal.read(s.raw).sha256,manifest=M,source=source,phase=p,evidence_sha256='e'*64,expected_store_identity_sha256=J.store_identity_sha256,observed_content_sha256=hashes)

def test_explicit_phase_one_shot_and_reopen():
    s=Store()
    with pytest.raises(ValueError):check(s,'final')
    assert check(s,'source').phase=='source';assert s.v==1
    for src in (A,B):
        with pytest.raises(ValueError):check(s,'source',src)
    with pytest.raises(ValueError):check(s,'confirmation')
    assert not check(s,'intake_committed',hashes=('1'*64,)).authorization_phase
    assert check(s,'confirmation').authorization_phase
    with pytest.raises(ValueError):check(s,'confirmation')
    with pytest.raises(ValueError):check(s,'final')
    assert not check(s,'confirmation_committed').authorization_phase
    assert check(s,'final').authorization_phase
    with pytest.raises(ValueError):check(s,'completed')
    assert not check(s,'final_committed').authorization_phase;assert not check(s,'completed').authorization_phase
    assert RecoveryCheckpointJournal.read(s.raw).events[-1].phase=='completed'
    with pytest.raises(ValueError):check(s,'final')
    assert s.v==7

@pytest.mark.parametrize('phase',['source','intake_committed','confirmation','confirmation_committed','final',
                                  'final_committed','completed','closed'])
def test_generic_journal_helper_cannot_authorize_actual_phase(phase):
    # Construct prior metadata entirely in memory, not by granting a source
    # reservation or score permit. Actual-style locator is a reserved example.
    from dataclasses import replace
    actual=replace(A,family='reviewed-new',edition='reviewed-edition',aliases=(),locator='https://example.test/no-body')
    chain=('source','intake_committed','confirmation','confirmation_committed','final','final_committed','completed')
    s=Store(); j=J
    for p in chain[:1 if phase=='closed' else chain.index(phase)]:
        j=j.next(manifest=M,source=actual,phase=p,evidence_sha256='8'*64,
                 observed_content_sha256=('7'*64,) if p=='intake_committed' else ())
    s.raw,s.v=j.bytes,len(j.events)
    old=(s.raw,s.v)
    with pytest.raises(ValueError,match='invented-fixture-only'):check(s,phase,actual,
        hashes=('7'*64,) if phase=='intake_committed' else ())
    assert (s.raw,s.v)==old

def test_uncertain_write_must_remain_spent():
    s=Store();s.fail='uncertain'
    with pytest.raises(OSError):check(s,'source')
    s.fail=None
    assert RecoveryCheckpointJournal.read(s.raw).events[0].phase=='source'
    with pytest.raises(ValueError):check(s,'source')
    assert check(s,'closed').phase=='closed'
    with pytest.raises(ValueError):check(s,'confirmation')

def test_bad_readback_and_tampered_history_never_permit():
    s=Store();s.fail='readback'
    with pytest.raises(ValueError,match='readback'):check(s,'source')
    s.fail=None
    with pytest.raises(ValueError):check(s,'source')
    with pytest.raises(ValueError):check(s,'confirmation')
    assert not check(s,'intake_committed',hashes=('1'*64,)).authorization_phase
    assert check(s,'confirmation').authorization_phase
    d=json.loads(s.raw);d['events'][0]['evidence_sha256']='f'*64
    with pytest.raises(ValueError,match='chain'):RecoveryCheckpointJournal.read(json.dumps(d,sort_keys=True,separators=(',',':')).encode())
    with pytest.raises(ValueError):check(s,'final',expected='0'*64)


def test_observed_content_per_epoch():
    s=Store();check(s,'source');check(s,'intake_committed',hashes=('9'*64,));check(s,'closed')
    c=ApprovedSource('synthetic:other-clean','synthetic:fixture',(),'https://fixture.invalid/clean.csv','a'*64,'b'*64)
    check(s,'source',c)
    with pytest.raises(ValueError,match='Content already checkpointed'):
        check(s,'intake_committed',c,hashes=('9'*64,))
    check(s,'closed',c)

def test_one_active_family_partial_content_and_prior_collision_on_close():
    # A terminal receipt can certify partial exposure and previously observed
    # content. It must burn all of it, not permit resuming a different attempt.
    m=RecoveryEpochManifest('2'*32,('1'*32,),1,(HistoricalExclusion('old','completed_report',(),('9'*64,),'invented'),))
    cur=RecoveryCheckpointJournal(m.epoch_id,m.sha256,'c'*64)
    c=ApprovedSource('synthetic:other-clean','synthetic:fixture',(),'https://fixture.invalid/clean.csv','a'*64,'b'*64)
    def add(j,source,phase,hashes=()):
        return j.next(manifest=m,source=source,phase=phase,evidence_sha256='4'*64,observed_content_sha256=hashes)
    active=add(cur,A,'source')
    with pytest.raises(ValueError,match='unresolved'):add(active,c,'source')
    active=add(active,A,'closed',('9'*64,'8'*64))
    active=add(active,c,'source')
    with pytest.raises(ValueError,match='already checkpointed'):add(active,c,'intake_committed',('8'*64,))
    active=add(active,c,'closed',('8'*64,'7'*64))
    assert RecoveryCheckpointJournal.read(active.bytes).events[-1].observed_content_sha256==('7'*64,'8'*64)


def test_guard_remains_between_each_protected_step_and_further_source():
    c=ApprovedSource('synthetic:other-clean','synthetic:fixture',(),'https://fixture.invalid/clean.csv','a'*64,'b'*64)
    s=Store()
    for p in ('source','intake_committed','confirmation','confirmation_committed','final','final_committed'):
        check(s,p,hashes=('0'*64,) if p=='intake_committed' else ())
        with pytest.raises(ValueError,match='unresolved'):check(s,'source',c)
    check(s,'completed')
    assert check(s,'source',c).phase=='source'


def test_legacy_six_step_journal_can_be_read_never_advanced_or_migrated():
    from dataclasses import asdict
    from harness.recovery_epoch_journal import CheckpointEvent
    s=Store()
    for p in ('source','intake_committed','confirmation','confirmation_committed','final'):
        check(s,p,hashes=('9'*64,) if p=='intake_committed' else ())
    j=RecoveryCheckpointJournal.read(s.raw)
    ev=CheckpointEvent(6,j.events[-1].sha256,A.family,A.binding_sha256,'completed','f'*64)
    old=RecoveryCheckpointJournal(M.epoch_id,M.sha256,'c'*64,(*j.events,ev),schema_version='recovery-checkpoint-journal.v1')
    assert RecoveryCheckpointJournal.read(old.bytes).bytes==old.bytes
    with pytest.raises(ValueError,match='archival'):old.next(manifest=M,source=A,phase='source',evidence_sha256='f'*64)
    with pytest.raises(ValueError,match='out of order'):RecoveryCheckpointJournal(M.epoch_id,M.sha256,'c'*64,(*j.events,ev))


def _bundle_alias(key,h,synthetic=False):
    return ('synthetic:' if synthetic else '') + 'recovery-' + key + ':' + h


def _family(family,*aliases):
    return ApprovedSource(family,'invented edition',tuple(aliases),'https://fixture.invalid/'+family+'.csv','a'*64,'b'*64)


def _add(j,source,phase='source',hashes=(),manifest=M):
    return j.next(manifest=manifest,source=source,phase=phase,evidence_sha256='4'*64,observed_content_sha256=hashes)


def test_reviewed_bundle_edition_and_promises_burn_on_early_close_no_body():
    first=_family('distinct-a',_bundle_alias('bundle-edition','3'*64),_bundle_alias('promised-content','8'*64))
    cur=_add(_add(J,first),first,'closed')
    # Even a new registry and new source alias/URL cannot omit or duplicate
    # documented edition/member promises that were externally journaled.
    for k,h in (('bundle-edition','3'*64),('promised-content','8'*64)):
        for synthetic in (False,True):
            other=_family('distinct-b',_bundle_alias(k,h,synthetic))
            with pytest.raises(ValueError,match='checkpointed'):_add(cur,other)
    restored=RecoveryCheckpointJournal.read(cur.bytes)
    new=_family('distinct-b')
    active=_add(restored,new)
    with pytest.raises(ValueError,match='promised to a prior family'):_add(active,new,'intake_committed',('8'*64,))
    # A certified terminal collision must still burn other newly seen bytes.
    closed=_add(active,new,'closed',('8'*64,'9'*64))
    fresh=_family('distinct-c',_bundle_alias('promised-content','9'*64))
    with pytest.raises(ValueError,match='already observed'):_add(closed,fresh)


@pytest.mark.parametrize('synthetic',[False,True])
def test_observed_before_new_promised_and_own_promise_allows_intake(synthetic):
    first=_family('own',_bundle_alias('promised-content','8'*64,synthetic))
    cur=_add(_add(J,first),first,'intake_committed',('8'*64,'7'*64))
    cur=_add(cur,first,'closed')
    new=_family('different',_bundle_alias('promised-content','7'*64,not synthetic))
    with pytest.raises(ValueError,match='already observed'):_add(cur,new)
    assert cur.events[-1].phase=='closed'


def test_malformed_reserved_ancillary_names_and_promised_prior_history():
    for malformed in ('recovery-promised-content:short','synthetic:recovery-bundle-edition:bad',
                      'Recovery-Promised-Content:'+'1'*64,'recovery-bundle-edition:'+'A'*64):
        with pytest.raises(ValueError):_add(J,_family('bad',malformed))
    m=RecoveryEpochManifest(M.epoch_id,M.previous_store_ids,1,(HistoricalExclusion('historic','completed_report',(),('7'*64,),'invented'),))
    j=RecoveryCheckpointJournal(m.epoch_id,m.sha256,J.store_identity_sha256)
    with pytest.raises(ValueError,match='Previously observed'):_add(j,_family('new',_bundle_alias('promised-content','7'*64)),manifest=m)


def test_direct_checkpoint_read_rejects_validly_chained_cross_family_promises():
    from harness.recovery_epoch_journal import CheckpointEvent
    first=_family('distinct-a',_bundle_alias('promised-content','8'*64))
    second=_family('distinct-b')
    cur=_add(_add(_add(J,first),first,'closed'),second)
    forged=CheckpointEvent(len(cur.events)+1,cur.events[-1].sha256,second.family,second.binding_sha256,
                           'intake_committed','5'*64,(),('8'*64,))
    body=json.loads(cur.bytes)
    from dataclasses import asdict
    body['events'].append(asdict(forged))
    with pytest.raises(ValueError,match='promised to a prior family'):
        RecoveryCheckpointJournal.read(json.dumps(body,sort_keys=True,separators=(',',':')).encode())
