"""Explicit *new epoch* exclusion guard after irrecoverable custody loss.

Not a recovery of old scores or receipts. Never use on an existing operational
store. Historical records are conservative administrative exclusions, not
invented source-intake or assessment attempts. Activation requires a separate,
trusted externally pinned manifest and fresh store IDs. The manifest cannot
prove unknown aliases or that a lost historical payload was never accessed.
A durable, independent checkpoint and reviewed source identity are still needed.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from urllib.parse import urlsplit

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"[0-9a-f]{32}\Z")
_DOI = re.compile(r"10\.\d{4,9}/\S+\Z", re.I)
_DISPOSITIONS = frozenset(('completed_report','spent','possibly_accessed','unverified_prior_use','other_excluded'))
_MAX_RECORDS=10000
# Historical keys never occupy a source's true attempts/aliases/content rows.
_TABLES=('recovery_epoch_meta','recovery_exclusion_keys','recovery_exclusion_content')
_ALIAS_TRIGGERS={
 'recovery_block_alias_insert': "CREATE TRIGGER recovery_block_alias_insert BEFORE INSERT ON aliases WHEN EXISTS (SELECT 1 FROM recovery_exclusion_keys WHERE key=NEW.key OR key=lower(NEW.key)) BEGIN SELECT RAISE(ABORT,'previous epoch source identity excluded'); END",
 'recovery_block_alias_update': "CREATE TRIGGER recovery_block_alias_update BEFORE UPDATE OF key ON aliases WHEN EXISTS (SELECT 1 FROM recovery_exclusion_keys WHERE key=NEW.key OR key=lower(NEW.key)) BEGIN SELECT RAISE(ABORT,'previous epoch source identity excluded'); END",
}
_CONTENT_TRIGGERS={
 'recovery_block_content_insert': "CREATE TRIGGER recovery_block_content_insert BEFORE INSERT ON content WHEN EXISTS (SELECT 1 FROM recovery_exclusion_content WHERE digest=NEW.digest) BEGIN SELECT RAISE(ABORT,'previous epoch content excluded'); END",
 'recovery_block_content_update': "CREATE TRIGGER recovery_block_content_update BEFORE UPDATE OF digest ON content WHEN EXISTS (SELECT 1 FROM recovery_exclusion_content WHERE digest=NEW.digest) BEGIN SELECT RAISE(ABORT,'previous epoch content excluded'); END",
}


def _need(ok,message='Invalid recovery epoch manifest.'):
    if not ok: raise ValueError(message)


def _digest(v):
    _need(type(v) is str and _HEX.fullmatch(v) is not None)
    return v


def _id(v):
    _need(type(v) is str and _ID.fullmatch(v) is not None)
    return v


def _identifier(v):
    _need(type(v) is str and 0<len(v)<=2048 and v==v.strip() and v.isprintable())
    # Exclusion metadata must not contain credentials, local paths or auth-bearing URLs.
    if '://' in v:
        u=urlsplit(v)
        _need(u.scheme=='https' and u.hostname and u.netloc==u.hostname and u.path.startswith('/') and not u.query and not u.fragment and not u.username and not u.password and '\\' not in v)
    else:
        _need(not v.startswith(('/','\\')) and not re.match(r'^[A-Za-z]:[\\/]',v))
    return v


def _identity_keys(v):
    v=_identifier(v); out={'id:'+v, 'id:'+v.casefold()}
    # Optional explicit documentary metadata, never mistaken for a
    # digest of a file the publisher did not actually identify. The synthetic
    # spelling is reserved for fixtures and maps to the same identity namespace.
    label=v.removeprefix('synthetic:')
    for prefix in ('recovery-bundle-edition:', 'recovery-promised-content:'):
        if label.casefold().startswith(prefix):
            _need(label.startswith(prefix),'Noncanonical recovery identity type.')
            out.add('id:'+prefix+_digest(label[len(prefix):]))
    # Match the source ledger's exact URL locator hash symmetrically.
    if v.startswith('https://'):
        out.add('locator:'+sha256(v.encode('utf-8')).hexdigest())
    d=v.casefold()
    # Mechanical normalization of documented standard identifiers only.
    m=re.fullmatch(r'(uci|openml)[\s:#-]*(\d+)',d)
    if m:out.add('id:'+m.group(1)+':'+str(int(m.group(2))))
    if v.startswith('https://'):
        from urllib.parse import unquote
        u=urlsplit(v)
        path=unquote(u.path)
        if u.hostname in ('archive.ics.uci.edu','www.archive.ics.uci.edu','archive-beta.ics.uci.edu'):
            m=re.match(r'/(?:dataset|static/public)/(\d+)(?:/|$)',path,re.I)
            if m:out.add('id:uci:'+str(int(m.group(1))))
        if u.hostname in ('openml.org','www.openml.org','api.openml.org'):
            # /data/v1/download/N is a *file* ID, not a dataset ID.
            m=re.fullmatch(r'/(?:d|dataset|api/v1/(?:json|xml)/data)/(\d+)/?',path,re.I)
            if m:out.add('id:openml:'+str(int(m.group(1))))
        if u.hostname in ('doi.org','www.doi.org','dx.doi.org'):
            d=path[1:].casefold()
    for p in ('uci:doi:','doi:'):
        if d.startswith(p):d=d[len(p):].strip();break
    if _DOI.fullmatch(d):
        out.update('id:'+p+d for p in ('','doi:','uci:doi:','https://doi.org/'))
        out.add('locator:'+sha256(('https://doi.org/'+d).encode()).hexdigest())
    return out


def _source_identity_keys(source):
    # Generic edition labels ("v1", a year, etc.) aren't global identities.
    # A standardized dataset ID or DOI in the edition field still identifies
    # the publisher family even when labels/locator differ.
    keys=set().union(*(_identity_keys(v) for v in (source.family,*source.aliases,source.locator)))
    edition_keys=_identity_keys(source.edition)
    if any(re.fullmatch(r'id:(?:uci|openml):\d+|id:doi:10\.\d{4,9}/\S+',v) for v in edition_keys):
        keys.update(edition_keys)
    return keys


@dataclass(frozen=True)
class HistoricalExclusion:
    family: str
    disposition: str
    aliases: tuple[str,...]
    source_content_sha256: tuple[str,...]=()
    evidence_ref: str=''
    def __post_init__(self):
        _identifier(self.family);_need(self.disposition in _DISPOSITIONS and type(self.aliases) is tuple and len(self.aliases)<=200)
        _need(len(set(self.aliases))==len(self.aliases) and self.family not in self.aliases)
        for a in self.aliases:_identifier(a)
        _need(type(self.source_content_sha256) is tuple and len(set(self.source_content_sha256))==len(self.source_content_sha256) and len(self.source_content_sha256)<=200)
        for h in self.source_content_sha256:_digest(h)
        _need(type(self.evidence_ref) is str and 0<len(self.evidence_ref)<=300 and self.evidence_ref.isprintable())
        object.__setattr__(self,'aliases',tuple(sorted(self.aliases)))
        object.__setattr__(self,'source_content_sha256',tuple(sorted(self.source_content_sha256)))


@dataclass(frozen=True)
class RecoveryEpochManifest:
    epoch_id: str
    previous_store_ids: tuple[str,...]
    historical_completed_reports: int
    records: tuple[HistoricalExclusion,...]
    schema_version: str='recovery-epoch-exclusion.v1'
    def __post_init__(self):
        _id(self.epoch_id)
        _need(self.schema_version=='recovery-epoch-exclusion.v1' and type(self.previous_store_ids) is tuple and len(self.previous_store_ids)>0 and len(set(self.previous_store_ids))==len(self.previous_store_ids))
        for x in self.previous_store_ids:_id(x)
        _need(type(self.records) is tuple and 0<len(self.records)<=_MAX_RECORDS and all(type(v) is HistoricalExclusion for v in self.records))
        _need(len({r.family.casefold() for r in self.records})==len(self.records))
        _need(type(self.historical_completed_reports) is int and self.historical_completed_reports>=0 and self.historical_completed_reports==sum(r.disposition=='completed_report' for r in self.records))
        object.__setattr__(self,'previous_store_ids',tuple(sorted(self.previous_store_ids)))
        object.__setattr__(self,'records',tuple(sorted(self.records,key=lambda x:x.family)))
    @property
    def bytes(self):
        from dataclasses import asdict
        return json.dumps(asdict(self),ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False).encode('utf-8')
    @property
    def sha256(self):return sha256(self.bytes).hexdigest()
    @classmethod
    def read(cls,raw):
        _need(type(raw) is bytes and 0<len(raw)<=64*1024*1024)
        def pairs(xs):
            d={}
            for k,v in xs:
                _need(k not in d,'Duplicate recovery manifest field.');d[k]=v
            return d
        d=json.loads(raw.decode('utf-8'),object_pairs_hook=pairs)
        _need(type(d) is dict and set(d)=={'epoch_id','previous_store_ids','historical_completed_reports','records','schema_version'} and type(d['previous_store_ids']) is list and type(d['records']) is list)
        rows=[]
        for r in d['records']:
            _need(type(r) is dict and set(r)=={'family','disposition','aliases','source_content_sha256','evidence_ref'} and type(r['aliases']) is list and type(r['source_content_sha256']) is list)
            rows.append(HistoricalExclusion(**(r|{'aliases':tuple(r['aliases']),'source_content_sha256':tuple(r['source_content_sha256'])})))
        m=cls(**(d|{'previous_store_ids':tuple(d['previous_store_ids']),'records':tuple(rows)}))
        _need(m.bytes==raw,'Recovery manifest canonical bytes differ.')
        return m
    @property
    def keys(self):
        keys=set()
        for r in self.records:
            for v in (r.family,*r.aliases):keys.update(_identity_keys(v))
        keys.update('content:'+h for h in self.hashes)
        return frozenset(keys)
    @property
    def hashes(self):
        # A known historical publisher promise is conservative exclusion
        # metadata, not proof the previous epoch opened that body.
        declared=set(h for r in self.records for h in r.source_content_sha256)
        prefix='id:recovery-promised-content:'
        for r in self.records:
            for v in (r.family,*r.aliases):
                declared.update(k[len(prefix):] for k in _identity_keys(v) if k.startswith(prefix))
        return frozenset(declared)
    def require_new_source(self,source,*,expected_manifest_sha256):
        _need(self.sha256==_digest(expected_manifest_sha256),'Recovery history pin differs.')
        keys=_source_identity_keys(source)
        promised='id:recovery-promised-content:'
        _need(not {k[len(promised):] for k in keys if k.startswith(promised)}.intersection(self.hashes),
              'Previously observed content excluded.')
        _need(not keys.intersection(self.keys),'Previously used or uncertain source identity excluded.')
    def require_new_content(self,hashes,*,expected_manifest_sha256):
        _need(self.sha256==_digest(expected_manifest_sha256),'Recovery history pin differs.')
        _need(not {_digest(h) for h in hashes}.intersection(self.hashes),'Previously observed content excluded.')


@dataclass(frozen=True)
class RecoveryEpochBinding:
    """Independently pinned exact IDs of a *new* approved store set and build."""
    epoch_id:str
    manifest_sha256:str
    registry_id:str
    intake_id:str
    confirmation_id:str
    final_id:str
    engine_sha256:str
    dependency_sha256:str
    def __post_init__(self):
        _id(self.epoch_id)
        for h in (self.manifest_sha256,self.engine_sha256,self.dependency_sha256):_digest(h)
        ids=(self.registry_id,self.intake_id,self.confirmation_id,self.final_id)
        for i in ids:_id(i)
        _need(len(set(ids))==len(ids),'Recovery stores must be distinct.')
    @property
    def sha256(self):
        from dataclasses import asdict
        return sha256(json.dumps(asdict(self),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    def require_manifest(self,manifest,*,expected_binding_sha256):
        _need(self.sha256==_digest(expected_binding_sha256) and manifest.epoch_id==self.epoch_id and manifest.sha256==self.manifest_sha256,'Recovery epoch binding differs.')
        _need(not set((self.registry_id,self.intake_id,self.confirmation_id,self.final_id)).intersection(manifest.previous_store_ids),'Never reopen or reset a previous epoch.')


def _role(store,binding):
    from .source_intake_reservation import SourceIntakeLedger
    from .evaluator_reservation import CustodyLedger
    if type(store) is SourceIntakeLedger and store.store_id==binding.intake_id:return 'intake','intakes',_ALIAS_TRIGGERS|_CONTENT_TRIGGERS
    if type(store) is CustodyLedger and store.store_id==binding.confirmation_id:return 'confirmation','attempts',_ALIAS_TRIGGERS
    if type(store) is CustodyLedger and store.store_id==binding.final_id:return 'final','attempts',_ALIAS_TRIGGERS
    raise ValueError('Unsupported recovery ledger type.')


def install_new_epoch_exclusions(store,manifest,*,expected_manifest_sha256,binding,expected_binding_sha256):
    """Install only into a fresh, empty *distinct* ledger, never the lost store.

    Deployment must already be authorized and independently checkpointed before
    creating real stores. This helper performs no I/O to data sources and
    installs *exclusions*, not forged attempts or old committed scores.
    """
    _need(type(manifest) is RecoveryEpochManifest and manifest.sha256==_digest(expected_manifest_sha256),'Recovery history pin differs.')
    _need(store.store_id not in manifest.previous_store_ids,'Never reopen or reset a previous epoch.')
    _need(type(binding) is RecoveryEpochBinding);binding.require_manifest(manifest,expected_binding_sha256=expected_binding_sha256)
    role,table,triggers=_role(store,binding)
    with store._transaction(True) as db:
        _need(db.execute('SELECT COUNT(*) FROM '+table).fetchone()==(0,) and db.execute('SELECT COUNT(*) FROM aliases').fetchone()==(0,),'Only a fresh empty ledger may receive recovery exclusions.')
        if role=='intake':_need(db.execute('SELECT COUNT(*) FROM content').fetchone()==(0,))
        db.execute('CREATE TABLE recovery_epoch_meta (epoch_id TEXT PRIMARY KEY, manifest_sha256 TEXT NOT NULL, binding_sha256 TEXT NOT NULL, store_id TEXT NOT NULL, role TEXT NOT NULL)')
        db.execute('CREATE TABLE recovery_exclusion_keys (key TEXT PRIMARY KEY NOT NULL)')
        db.execute('CREATE TABLE recovery_exclusion_content (digest TEXT PRIMARY KEY NOT NULL)')
        db.execute('INSERT INTO recovery_epoch_meta VALUES(?,?,?,?,?)',(manifest.epoch_id,manifest.sha256,binding.sha256,store.store_id,role))
        db.executemany('INSERT INTO recovery_exclusion_keys VALUES(?)',((k,) for k in sorted(manifest.keys)))
        db.executemany('INSERT INTO recovery_exclusion_content VALUES(?)',((h,) for h in sorted(manifest.hashes)))
        for sql in triggers.values():db.execute(sql)
    verify_epoch_exclusions(store,manifest,expected_manifest_sha256=expected_manifest_sha256,binding=binding,expected_binding_sha256=expected_binding_sha256)


def verify_epoch_exclusions(store,manifest,*,expected_manifest_sha256,binding,expected_binding_sha256):
    """Check separately pinned epoch and exact exclusion rows/trigger SQL only."""
    _need(type(manifest) is RecoveryEpochManifest and manifest.sha256==_digest(expected_manifest_sha256),'Recovery history pin differs.')
    _need(store.store_id not in manifest.previous_store_ids,'Previous store cannot be adopted as a new epoch.')
    _need(type(binding) is RecoveryEpochBinding);binding.require_manifest(manifest,expected_binding_sha256=expected_binding_sha256)
    role,_,triggers=_role(store,binding)
    with store._transaction(False) as db:
        _need(db.execute('SELECT epoch_id,manifest_sha256,binding_sha256,store_id,role FROM recovery_epoch_meta').fetchall()==[(manifest.epoch_id,manifest.sha256,binding.sha256,store.store_id,role)])
        _need({r[0] for r in db.execute('SELECT key FROM recovery_exclusion_keys')}==manifest.keys)
        _need({r[0] for r in db.execute('SELECT digest FROM recovery_exclusion_content')}==manifest.hashes)
        seen=dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger' AND name LIKE 'recovery_block_%'"))
        _need(seen==triggers,'Recovery guard definition differs.')
        _need(db.execute('SELECT 1 FROM aliases a JOIN recovery_exclusion_keys x ON x.key=a.key OR x.key=lower(a.key) LIMIT 1').fetchone() is None,'Previously excluded alias already present.')
        if role=='intake':_need(db.execute('SELECT 1 FROM content c JOIN recovery_exclusion_content x ON x.digest=c.digest LIMIT 1').fetchone() is None,'Previously excluded content already present.')
    return manifest.sha256
