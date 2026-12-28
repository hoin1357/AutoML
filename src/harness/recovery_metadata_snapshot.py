"""Diagnostic snapshot, never a ledger, restore image, spend, or body/key backup.

Live stores are opened mode=ro (including WAL commits) and read transactions
select an allowlist of status metadata. SQLite's online backup API copies a
newly built *projection*, not original pages, free space, WAL or host handles.
The independent head must match before and after; concurrent writers abort.
"""
from __future__ import annotations

from contextlib import ExitStack, closing
import os
from pathlib import Path
import sqlite3
import stat
import tempfile

from .recovery_epoch_guard import RecoveryEpochBinding, RecoveryEpochManifest, _digest, _need
from .recovery_epoch_journal import _canonical, _hash
from .recovery_checkpoint_mailbox import _directory, _version


_ROLES=('registry','intake','confirmation','final')
_ALLOWED={'intake':('reserved','committed','closed_without_receipt'),
          'confirmation':('reserved','committed','closed_without_result'),
          'final':('reserved','committed','closed_without_result')}


def _plain(p):
    p=Path(p).absolute()
    st=p.lstat()
    _need(p==p.resolve() and stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_uid==os.geteuid()
          and not st.st_mode&0o077, 'Expected pre-existing owner-private plain store.')
    return p


def _ro(path):
    db=sqlite3.connect(_plain(path).as_uri()+'?mode=ro',uri=True,timeout=2)
    try:
        db.execute('PRAGMA trusted_schema=OFF'); db.execute('PRAGMA query_only=ON')
        _need(db.execute('PRAGMA query_only').fetchone()==(1,))
        return db
    except BaseException:
        db.close(); raise


def _require_table(db,name):
    _need(db.execute("SELECT type,rootpage FROM sqlite_schema WHERE name=?",(name,)).fetchall()
          and db.execute("SELECT count(*) FROM sqlite_schema WHERE name=? AND type='table' AND rootpage>0",(name,)).fetchone()==(1,),
          'Expected a pinned concrete metadata table, not a view.')


def _cohort(db,role,binding,paths):
    identity='source_intake_identity' if role=='intake' else 'identity'
    _require_table(db,identity)
    role_id=getattr(binding,role+'_id')
    if role=='registry':
        _need(db.execute('SELECT version,id,intake_id,confirmation_id,final_id,intake_path,confirmation_path,final_path,recovery_binding_sha256 '
                         'FROM identity').fetchall()==[(1,role_id,binding.intake_id,binding.confirmation_id,binding.final_id,
                                                       *(str(paths[r]) for r in _ROLES[1:]),binding.sha256)],
              'Registry pin, custody path, or recovery marker differs.')
        _require_table(db,'authorities')
        # No authority body, handle, role prompt or operational path in export.
        rows=db.execute('SELECT status,count(*) FROM authorities GROUP BY status ORDER BY status').fetchall()
        _need(all(s in ('registered','claimed') and type(n) is int and n>=0 for s,n in rows))
        return rows
    _need(db.execute('SELECT version,id FROM '+identity).fetchall()==[(2,role_id)],'Live guarded ledger pin differs.')
    _require_table(db,'recovery_seed_identity')
    _need(db.execute('SELECT version,id FROM recovery_seed_identity').fetchall()==[(1,role_id)],'Guarded seed identity differs.')
    _require_table(db,'recovery_epoch_meta')
    _need(db.execute('SELECT epoch_id,manifest_sha256,binding_sha256,store_id,role FROM recovery_epoch_meta').fetchall()
          ==[(binding.epoch_id,binding.manifest_sha256,binding.sha256,role_id,role)],'Live exclusion marker differs.')
    tab='intakes' if role=='intake' else 'attempts'
    _require_table(db,tab)
    hashes='raw,normalized,artifact' if role=='intake' else 'result'
    rows=[]
    for family,status,*receipts in db.execute('SELECT family,status,'+hashes+' FROM '+tab+' ORDER BY family LIMIT 10001'):
        _need(len(rows)<10000 and type(family) is str and len(family)<=2048 and status in _ALLOWED[role])
        if status=='committed':
            for h in receipts:_digest(h)
        else:_need(all(h is None for h in receipts))
        rows.append([_hash(family.encode('utf-8')),status,*receipts])
    return rows


def write_metadata_snapshot(paths,*,destination,binding,expected_binding_sha256,manifest,current_head,
                            expected_version,expected_checkpoint_sha256):
    """Write once, only after validation and exact read-only readback; returns SHA256.

    current_head() must *independently* verify the live private connector record
    and provide (version, canonical bytes). It cannot read mailbox/cache files.
    Cross-store coordinator still needs a quiescent host whenever lossless backup
    semantics are desired. This projection intentionally cannot be reinstated.
    """
    _need(type(binding) is RecoveryEpochBinding and type(manifest) is RecoveryEpochManifest
          and type(paths) is dict and set(paths)==set(_ROLES) and callable(current_head))
    binding.require_manifest(manifest,expected_binding_sha256=expected_binding_sha256)
    _version(expected_version);_digest(expected_checkpoint_sha256)
    from .recovery_epoch_journal import RecoveryCheckpointJournal
    def check():
        v,raw=current_head(); _need(_version(v)==expected_version and type(raw) is bytes
                                   and _hash(raw)==expected_checkpoint_sha256, 'Independent head changed during snapshot.')
        j=RecoveryCheckpointJournal.read(raw)
        _need((j.epoch_id,j.history_manifest_sha256,j.store_identity_sha256)==
              (binding.epoch_id,binding.manifest_sha256,binding.sha256))
    check()
    paths={k:_plain(v) for k,v in paths.items()}
    _need(len({(p.stat().st_dev,p.stat().st_ino) for p in paths.values()})==4)
    dest=Path(destination).absolute()
    _need(dest.name.endswith('.sqlite3') and not os.path.lexists(dest) and dest==dest.resolve())
    _directory(dest.parent,create=False)
    record=dict(schema='diagnostic-ledger-projection.v1',epoch_id=binding.epoch_id,binding_sha256=binding.sha256,
                history_manifest_sha256=manifest.sha256,checkpoint_sha256=expected_checkpoint_sha256,
                checkpoint_version=expected_version,roles={})
    with ExitStack() as stack:
        dbs={r:stack.enter_context(closing(_ro(paths[r]))) for r in _ROLES}
        versions={r:db.execute('PRAGMA data_version').fetchone() for r,db in dbs.items()}
        for db in dbs.values():db.execute('BEGIN')
        for r,db in dbs.items():
            record['roles'][r]={'store_id':getattr(binding,r+'_id'),'metadata':_cohort(db,r,binding,paths)}
        for db in dbs.values():db.rollback()
        check()
        for r,db in dbs.items():
            _need(db.execute('PRAGMA data_version').fetchone()==versions[r],'Concurrent store mutation; snapshot discarded.')
    canonical=_canonical(record)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.snapshot-') as d:
        temp=Path(d)/'projection.sqlite3'
        fd=os.open(temp,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600); os.close(fd)
        with closing(sqlite3.connect(':memory:')) as projection, closing(sqlite3.connect(temp)) as out:
            projection.execute('CREATE TABLE evidence (schema TEXT PRIMARY KEY,metadata BLOB NOT NULL)')
            projection.execute('INSERT INTO evidence VALUES (?,?)',(record['schema'],canonical)); projection.commit()
            projection.backup(out)
        with closing(_ro(temp)) as back:
            _need(back.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
                  and back.execute('SELECT schema,metadata FROM evidence').fetchall()==[(record['schema'],canonical)],
                  'Read-only snapshot verification failed.')
        with open(temp,'rb') as f:raw=f.read();os.fsync(f.fileno())
        os.link(temp,dest)
        dfd=os.open(dest.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(dfd)
        finally:os.close(dfd)
    return _hash(raw)
