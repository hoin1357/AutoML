"""Invented-only checks, never operational history restoration."""
import sqlite3
import pytest
from harness.recovery_epoch_guard import HistoricalExclusion,RecoveryEpochManifest,RecoveryEpochBinding,install_new_epoch_exclusions,verify_epoch_exclusions
from harness.source_intake_reservation import SourceIntakeLedger,ApprovedSource
from harness.evaluator_reservation import CustodyLedger,FrozenEvaluation

H='a'*64
OLD='1'*32
M=RecoveryEpochManifest('2'*32,(OLD,),1,(
    HistoricalExclusion('uci:doi:10.1234/example','completed_report',('uci:123','https://fixture.invalid/prior.csv'),(H,),'synthetic signed report marker'),
    HistoricalExclusion('old-uncertain','possibly_accessed',('old-name',),(),'synthetic uncertain intake marker'),
))

def source(family='fresh',aliases=(),locator='https://fixture.invalid/new.csv'):
    return ApprovedSource(family,'fixture-edition',aliases,locator,'b'*64,'c'*64)

def frozen(family='fresh',aliases=(),digest='d'*64):
    return FrozenEvaluation(family,'fixture-edition',aliases,digest,'e'*64,'f'*64,'1'*64,'2'*64)

def bind(s,c=None,f=None,m=M):
    b=RecoveryEpochBinding(m.epoch_id,m.sha256,'3'*32,s.store_id,c.store_id if c else '4'*32,f.store_id if f else '5'*32,'d'*64,'e'*64)
    return dict(binding=b,expected_binding_sha256=b.sha256)

def test_historical_aliases_no_forged_attempts(tmp_path):
    s=SourceIntakeLedger.initialize(tmp_path/'intake.db');c=CustodyLedger.initialize(tmp_path/'c.db');f=CustodyLedger.initialize(tmp_path/'f.db')
    binding=bind(s,c,f)
    for l in (s,c,f):
        install_new_epoch_exclusions(l,M,expected_manifest_sha256=M.sha256,**binding)
        assert verify_epoch_exclusions(l,M,expected_manifest_sha256=M.sha256,**binding)==M.sha256
    for prior in [source('uci:123'),source('other',('DOI:10.1234/EXAMPLE',)),source('other',locator='https://fixture.invalid/prior.csv'),source('old-name')]:
        with pytest.raises(ValueError):M.require_new_source(prior,expected_manifest_sha256=M.sha256)
        with pytest.raises(sqlite3.IntegrityError):s.reserve(prior)
    for prior in [frozen('uci:123'),frozen('other',digest=H),frozen('old-uncertain')]:
        for l in (c,f):
            with pytest.raises(sqlite3.IntegrityError):l.reserve(prior)
    for l,table in ((s,'intakes'),(c,'attempts'),(f,'attempts')):
        with l._transaction(False) as db: assert db.execute('SELECT COUNT(*) FROM '+table).fetchone()==(0,)
    new=source();M.require_new_source(new,expected_manifest_sha256=M.sha256)
    a=s.reserve(new);assert s.state(new).status=='reserved'
    with pytest.raises(ValueError):M.require_new_content([H],expected_manifest_sha256=M.sha256)
    with pytest.raises(sqlite3.IntegrityError):s.commit(new,a,retrieved_locator=new.locator,raw_sha256=H,normalized_sha256='5'*64,custody_artifact_sha256='6'*64)
    assert s.state(new).status=='reserved'
    assert s.close_without_receipt(new,a).status=='closed_without_receipt'
    with pytest.raises(ValueError):s.reserve(new)
    a=f.reserve(frozen());f.finish(frozen(),a,result_sha256='a'*64);assert f.state(frozen()).status=='committed'
    with f._transaction(False) as db:assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='committed'").fetchone()==(1,)


def test_fresh_only_and_pin_tampering(tmp_path):
    s=SourceIntakeLedger.initialize(tmp_path/'s.db');s.reserve(source())
    with pytest.raises(ValueError,match='fresh empty'):install_new_epoch_exclusions(s,M,expected_manifest_sha256=M.sha256,**bind(s))
    t=SourceIntakeLedger.initialize(tmp_path/'t.db')
    with pytest.raises(ValueError,match='pin'):install_new_epoch_exclusions(t,M,expected_manifest_sha256='b'*64,**bind(t))
    old=RecoveryEpochManifest(M.epoch_id,(t.store_id,),1,M.records)
    with pytest.raises(ValueError,match='Never reopen'):install_new_epoch_exclusions(t,old,expected_manifest_sha256=old.sha256,**bind(t,m=old))
    install_new_epoch_exclusions(t,M,expected_manifest_sha256=M.sha256,**bind(t))
    with pytest.raises(sqlite3.OperationalError):install_new_epoch_exclusions(t,M,expected_manifest_sha256=M.sha256,**bind(t))
    with t._transaction(True) as db:db.execute('DROP TRIGGER recovery_block_content_insert')
    with pytest.raises(ValueError,match='definition differs'):verify_epoch_exclusions(t,M,expected_manifest_sha256=M.sha256,**bind(t))


def test_manifest_historical_count_is_report_evidence_not_score():
    with pytest.raises(ValueError):RecoveryEpochManifest(M.epoch_id,(OLD,),2,M.records)
    with pytest.raises(ValueError):HistoricalExclusion('prior','spent',('https://fixture.invalid/a?token=secret',),(),'invented')


def test_new_store_pin_and_alias_gate(tmp_path):
    s=SourceIntakeLedger.initialize(tmp_path/'s.db');binding=bind(s)
    install_new_epoch_exclusions(s,M,expected_manifest_sha256=M.sha256,**binding)
    other=SourceIntakeLedger.initialize(tmp_path/'other.db')
    with pytest.raises(ValueError):install_new_epoch_exclusions(other,M,expected_manifest_sha256=M.sha256,**binding)
    with pytest.raises(ValueError):verify_epoch_exclusions(other,M,expected_manifest_sha256=M.sha256,**binding)
    for prior in [source('UCI 123'),source('uci123'),source('fresh',locator='https://doi.org/10.1234/EXAMPLE'),source('fresh',locator='https://archive.ics.uci.edu/static/public/123/data.csv')]:
        with pytest.raises(ValueError):M.require_new_source(prior,expected_manifest_sha256=M.sha256)
    # An unauthorised SQL bypass is not a valid host action; verify detects its
    # prohibited row after restoring the trigger.
    with s._transaction(True) as db:
        sql=db.execute("SELECT sql FROM sqlite_master WHERE name='recovery_block_alias_insert'").fetchone()[0]
        db.execute('DROP TRIGGER recovery_block_alias_insert')
    s.reserve(source('uci:123'))
    with s._transaction(True) as db:db.execute(sql)
    with pytest.raises(ValueError,match='excluded alias'):verify_epoch_exclusions(s,M,expected_manifest_sha256=M.sha256,**binding)
