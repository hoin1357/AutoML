"""Invented checkpoint store, no actual Library or data calls."""
import json
import pytest
from harness.recovery_epoch_guard import RecoveryEpochManifest,HistoricalExclusion
from harness.recovery_epoch_journal import RecoveryCheckpointJournal,checkpoint_new_phase
from harness.source_intake_reservation import ApprovedSource
M=RecoveryEpochManifest('2'*32,('1'*32,),1,(HistoricalExclusion('old','completed_report',('old-alias',),(),'invented marker'),))
A=ApprovedSource('new','fixture',('new-alias',),'https://fixture.invalid/new.csv','a'*64,'b'*64)
B=ApprovedSource('other','fixture',('new-alias',),'https://fixture.invalid/other.csv','a'*64,'b'*64)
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
    assert check(s,'final').authorization_phase;assert not check(s,'completed').authorization_phase
    assert RecoveryCheckpointJournal.read(s.raw).events[-1].phase=='completed'
    with pytest.raises(ValueError):check(s,'final')
    assert s.v==6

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
    c=ApprovedSource('other-clean','fixture',(),'https://fixture.invalid/clean.csv','a'*64,'b'*64)
    check(s,'source',c)
    with pytest.raises(ValueError,match='Content already checkpointed'):
        check(s,'intake_committed',c,hashes=('9'*64,))
    check(s,'closed',c)
