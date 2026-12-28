"""Invented temporary SQLite state only; no production stores, connector, data or model."""
import os
import sqlite3
from contextlib import closing
from pathlib import Path
import pytest
from harness.assessment_host import AssessmentHostRegistry
from harness.evaluator_reservation import CustodyLedger
from harness.source_intake_reservation import SourceIntakeLedger
from harness.recovery_epoch_guard import HistoricalExclusion,RecoveryEpochManifest,RecoveryEpochBinding,install_new_epoch_exclusions
from harness.recovery_epoch_journal import RecoveryCheckpointJournal,_hash
from harness.recovery_runtime_gate import install_new_registry_marker
from harness.recovery_metadata_snapshot import write_metadata_snapshot


def fixture(tmp_path):
    root=tmp_path/'stores'; root.mkdir(mode=0o700)
    i=SourceIntakeLedger.initialize(root/'i');c=CustodyLedger.initialize(root/'c');f=CustodyLedger.initialize(root/'f')
    r=AssessmentHostRegistry.initialize(root/'r',intake_ledger=i,confirmation_ledger=c,final_ledger=f)
    m=RecoveryEpochManifest('2'*32,('1'*32,),1,(HistoricalExclusion('past','completed_report',(),(),'invented marker'),))
    b=RecoveryEpochBinding(m.epoch_id,m.sha256,r.store_id,i.store_id,c.store_id,f.store_id,'e'*64,'d'*64)
    for s in (i,c,f):
        install_new_epoch_exclusions(s,m,expected_manifest_sha256=m.sha256,binding=b,expected_binding_sha256=b.sha256)
    install_new_registry_marker(r,binding=b,expected_binding_sha256=b.sha256,manifest=m,expected_manifest_sha256=m.sha256)
    # WAL commit plus intentionally non-exportable fixture content.
    conn=sqlite3.connect(i.path)
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute("insert into intakes values ('invented-private-family','DO_NOT_EXPORT_THIS_BINDING',"
                 "'fixture','reserved',NULL,NULL,NULL)")
    conn.execute("create table unrelated_fixture(contents TEXT)")
    conn.execute("insert into unrelated_fixture values ('NEVER_EXPORT_ANY_RAW_PAGE')")
    conn.commit()
    j=RecoveryCheckpointJournal(m.epoch_id,m.sha256,b.sha256)
    args=dict(destination=tmp_path/'evidence.sqlite3',binding=b,expected_binding_sha256=b.sha256,manifest=m,
              current_head=lambda:(0,j.bytes),expected_version=0,expected_checkpoint_sha256=j.sha256)
    return {k:s.path for k,s in [('registry',r),('intake',i),('confirmation',c),('final',f)]},args,conn


def test_allowlisted_wal_metadata_and_pin(tmp_path):
    paths,kw,conn=fixture(tmp_path)
    with closing(conn):
        digest=write_metadata_snapshot(paths,**kw)
        raw=kw['destination'].read_bytes()
        assert _hash(raw)==digest and b'reserved' in raw
        assert all(k not in raw for k in (b'invented-private-family',b'DO_NOT_EXPORT_THIS_BINDING',b'NEVER_EXPORT_ANY_RAW_PAGE',os.fsencode(tmp_path)))
        with sqlite3.connect(kw['destination'].as_uri()+'?mode=ro',uri=True) as db:
            assert db.execute("select name from sqlite_schema where type='table'").fetchall()==[('evidence',)]
        with pytest.raises(ValueError):write_metadata_snapshot(paths,**kw)


@pytest.mark.parametrize('error',['pin','role','missing','swapped','source_change','checkpoint_change'])
def test_bad_snapshot_pins_fail_without_emitting(tmp_path,error):
    paths,kw,conn=fixture(tmp_path)
    with closing(conn):
        if error=='pin':kw['expected_binding_sha256']='0'*64
        elif error=='role':
            conn.execute("update recovery_epoch_meta set role='final'");conn.commit()
        elif error=='missing':paths['confirmation']=tmp_path/'nonexistent'
        elif error=='swapped':paths['confirmation'],paths['final']=paths['final'],paths['confirmation']
        else:
            base=kw['current_head'];calls=[]
            def read():
                calls.append(1)
                if len(calls)>1:
                    if error=='checkpoint_change':return 1,base()[1]
                    conn.execute("update intakes set status='closed_without_receipt'");conn.commit()
                return base()
            kw['current_head']=read
        with pytest.raises((ValueError,OSError)):write_metadata_snapshot(paths,**kw)
        assert not os.path.lexists(kw['destination'])
