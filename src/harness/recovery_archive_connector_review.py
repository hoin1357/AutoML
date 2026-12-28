"""Host-side, pure verification of a private Library archive readback.

No connector, path, archive parser, evaluator or score API is used here. The
trusted operator supplies intact native results, the original allowlisted
archive and *all* bytes from independently materializing its exact current
Library file. A ZIP text preview cannot establish complete binary readback.
Native location/ownership metadata does not establish current private ACLs.
The separately approved scope must be established by the trusted operator.
This receipt is residency evidence only, not approval to archive or to count
a completed evaluation. It never substitutes for the durable epoch journal,
app publication, or independent prediction/restart evidence.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from pathlib import PurePosixPath
import re
from threading import Lock

from .recovery_epoch_guard import _digest,_id,_need
from .recovery_epoch_journal import _canonical,_hash


class ArchiveEvidenceUnsupported(ValueError):
    """The intact native result lacks evidence needed for this verification."""


def _fields(doc,*keys):
    if type(doc) is not dict or any(key not in doc for key in keys):
        raise ArchiveEvidenceUnsupported("Native Library result lacks required archive identity or readback evidence.")
    return doc


def _structured(result):
    _need(type(result) is dict and result.get('isError',False) is False,
          'Library result failed or is ambiguous; no archive receipt.')
    return _fields(_fields(result,'structuredContent')['structuredContent'])


def _locator(value):
    _need(type(value) is str and re.fullmatch(r'[A-Za-z0-9_.:-]{1,256}',value))


def _exact_int(value,expected):
    return type(value) is int and value==expected


def _complete(doc,*,status=False):
    # Some native wrappers expose warning/continuation flags; a success-looking
    # item with known partial delivery or errors is not a complete readback.
    _need(('warnings' not in doc or doc['warnings']==[]) and ('has_more' not in doc or doc['has_more'] is False)
          and ('isError' not in doc or doc['isError'] is False) and ('truncated' not in doc or doc['truncated'] is False)
          and (not status or 'status' not in doc or doc['status']=='succeeded'),
          'Native Library result reports failed, partial or warned delivery.')


@dataclass(frozen=True,slots=True,repr=False)
class PrivateArchivePin:
    """Independently expected identity of a newly created personal-root ZIP.

    This pin is for a fresh, write-once version-zero backup, not a request to
    use an older, replaced, shared or moved file. Its review ID is the trusted
    host's distinct current review, not a value chosen from native metadata.
    """
    review_id:str
    source_binding_sha256:str
    witness_sha256:str
    archive_sha256:str
    archive_size_bytes:int
    library_file_id:str
    file_id:str
    basename:str
    directory_id:str='personal-root:v1'
    version:int=0

    def __post_init__(self):
        _id(self.review_id)
        for value in (self.source_binding_sha256,self.witness_sha256,self.archive_sha256): _digest(value)
        _need(type(self.archive_size_bytes) is int and self.archive_size_bytes>0)
        _locator(self.library_file_id); _locator(self.file_id)
        _need(type(self.basename) is str and re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,150}\.zip',self.basename)
              and type(self.directory_id) is str and self.directory_id=='personal-root:v1'
              and _exact_int(self.version,0))

    @property
    def sha256(self): return _hash(_canonical(dict(schema='private-archive-pin.v1',**asdict(self))))

    def materialize_item(self):
        # The native pinned-content request, not a "latest ID" fallback.
        return dict(library_file_id=self.library_file_id,file_id=self.file_id,file_name=self.basename)


@dataclass(frozen=True,slots=True,repr=False)
class PrivateArchiveScopeEvidence:
    """Separate owner authorization and independent *current* private review.

    Digests identify evidence retained by the trusted host. The host must
    authenticate this review separately, not invent evidence from the root
    name, `is_shared` metadata, or successful transfer alone.
    """
    review_id:str
    archive_pin_sha256:str
    authorization_sha256:str
    current_scope_sha256:str
    owner_private_only:bool
    approved_archive_only:bool

    def __post_init__(self):
        _id(self.review_id)
        for value in (self.archive_pin_sha256,self.authorization_sha256,self.current_scope_sha256): _digest(value)
        _need(type(self.owner_private_only) is bool and type(self.approved_archive_only) is bool)


@dataclass(frozen=True,slots=True,repr=False)
class PrivateArchiveReadback:
    """Minimal exact commitment, with no archive body, path or signed URL."""
    archive_pin_sha256:str
    archive_sha256:str
    archive_size_bytes:int
    current_scope_sha256:str
    authorization_sha256:str

    def __post_init__(self):
        for value in (self.archive_pin_sha256,self.archive_sha256,self.current_scope_sha256,self.authorization_sha256): _digest(value)
        _need(type(self.archive_size_bytes) is int and self.archive_size_bytes>0)

    @property
    def sha256(self): return _hash(_canonical(dict(schema='private-archive-readback.v1',**asdict(self))))


def _check_create(result,pin):
    d=_fields(_structured(result),'operation','status','library_file_id','file_id','file_name','directory_id',
              'current_version_number','file_size_bytes','external_connectors_accessed')
    _complete(d,status=True)
    _need(d['operation']=='create_library_file' and d['external_connectors_accessed'] is False
          and (d['library_file_id'],d['file_id'],d['file_name'],d['directory_id'])==
              (pin.library_file_id,pin.file_id,pin.basename,pin.directory_id)
          and _exact_int(d['current_version_number'],pin.version) and _exact_int(d['file_size_bytes'],pin.archive_size_bytes),
          'Native archive creation receipt differs from independently pinned identity.')


def _check_metadata(metadata,pin):
    # Intact current native list/search item, from the trusted operator AFTER
    # full pinned transfer. A historical read does not establish current head.
    d=_fields(metadata,'kind','surface','name','path','library_file_id','file_id','version_id','size_bytes','mime_type')
    _complete(d)
    _need(d['kind']=='file' and d['surface']=='library' and d['mime_type'] in ('application/zip','application/x-zip-compressed')
          and (d['name'],d['path'],d['library_file_id'],d['file_id'],d['version_id'])==
            (pin.basename,'/'+pin.basename,pin.library_file_id,pin.file_id,str(pin.version))
          and _exact_int(d['size_bytes'],pin.archive_size_bytes)
          and ('directory_id' not in d or d['directory_id']==pin.directory_id)
          and ('is_shared' not in d or d['is_shared'] is False),
          'Native current archive identity, location, size or version differs.')


def _xattrs(value):
    if type(value) is not list:
        raise ArchiveEvidenceUnsupported('Materialization lacks native version/identity attributes.')
    attrs={}
    for record in value:
        _fields(record,'name','value')
        k,v=record['name'],record['value']
        _need(type(k) is str and type(v) is str and k not in attrs)
        attrs[k]=v
    return attrs


def _check_materialize(result,pin,args,installed_xattrs,installed_path):
    # A trusted operator supplies the *actual* submitted native argument
    # object and intact one-file result, not fabricated metadata after a copy.
    a=_fields(args,'items','destination')
    _need(type(a['items']) is list and len(a['items'])==1 and type(a['items'][0]) is dict)
    item=a['items'][0]
    _need(all(item.get(k)==v for k,v in pin.materialize_item().items())
          and 'relative_directory' not in item and ('selector' not in item or item['selector']=={'kind':'whole_file'}),
          'Require exact pinned whole-file materialization with both native IDs.')
    destination=_fields(a['destination'],'directory')['directory']
    # Pure cloud-path comparison only; do not resolve, stat or open a path.
    # The trusted operator chose a fresh location and read all installed bytes.
    _need(type(destination) is str and type(installed_path) is str
          and PurePosixPath(destination).is_absolute() and '..' not in PurePosixPath(destination).parts
          and str(PurePosixPath(destination))==destination and destination!='/'
          and str(PurePosixPath(destination)/pin.basename)==installed_path,
          'Installed archive does not match the exact selected fresh destination.')
    d=_structured(result)
    _complete(d,status=True)
    # Both documented native result wrappers. Never collapse into a bare URL
    # or try to reconstruct missing identity from a local filename.
    if 'result' in d:
        _need('transfers' not in d)
        d=_fields(d['result'],'transfers')
        _complete(d,status=True)
    transfers=_fields(d,'transfers')['transfers']
    _need(type(transfers) is list and len(transfers)==1)
    t=_fields(transfers[0],'library_file_id','file_id','file_name')
    _complete(t,status=True)
    _need((t['library_file_id'],t['file_id'],t['file_name'])==(pin.library_file_id,pin.file_id,pin.basename))
    for k in ('size_bytes','file_size_bytes'):
        if k in t: _need(_exact_int(t[k],pin.archive_size_bytes))
    # Accepted result must represent a whole binary transfer, not a preview,
    # expired/failed transfer, or a merely successful metadata lookup.
    workspace=t.get('workspace_path'); signed=t.get('download_url')
    _need((type(workspace) is str and bool(workspace)) != (type(signed) is str and bool(signed)),
          'Require one native materialization transfer, not a preview or ambiguous result.')
    if workspace is not None:
        _need(workspace==installed_path,'Installed archive path disagrees with the native workspace transfer.')
    attrs=_xattrs(t.get('xattrs'))
    version=attrs.get('user.library-file-version')
    if version is None:
        raise ArchiveEvidenceUnsupported('Native materialization transfer lacks a pinned version attribute.')
    _need(version==str(pin.version))
    if 'version_id' in t: _need(t['version_id']==str(pin.version))
    if 'user.library-file-id' in attrs: _need(attrs['user.library-file-id']==pin.library_file_id)
    installed=_xattrs(installed_xattrs)
    # The trusted host reports attributes read *back* after the official
    # materializer completed the fresh transfer, not desired attributes alone.
    _need(installed.get('user.library-file-id')==pin.library_file_id
          and installed.get('user.library-file-version')==str(pin.version)
          and all(installed.get(k)==v for k,v in attrs.items()),
          'Installed materialization identity/version differs from native transfer.')


def verify_archive_connector_readback(pin,*,creation_result,current_metadata,materialize_args,materialize_result,
                                      materialized_bytes,original_bytes,installed_xattrs,installed_path,scope_evidence,current_private_scope):
    """Pure check over trusted native-result provenance and exact opaque bytes.

    No result can prove freshness or ACL by itself. The operator must obtain
    the current metadata after the exact transfer, supply all installed bytes
    from a fresh destination, and authenticate the separate owner-private
    authorization/current-scope evidence for this review. Unsupported native
    shapes (including text-only ZIP reads) fail closed; no substitute or retry.
    """
    _need(type(pin) is PrivateArchivePin and type(scope_evidence) is PrivateArchiveScopeEvidence)
    _need(type(original_bytes) is bytes and type(materialized_bytes) is bytes
          and len(original_bytes)==len(materialized_bytes)==pin.archive_size_bytes
          and _hash(original_bytes)==_hash(materialized_bytes)==pin.archive_sha256
          and original_bytes==materialized_bytes,'Original and independently materialized archive bytes differ.')
    _check_create(creation_result,pin)
    _check_materialize(materialize_result,pin,materialize_args,installed_xattrs,installed_path)
    _check_metadata(current_metadata,pin)
    _need(scope_evidence.review_id==pin.review_id and scope_evidence.archive_pin_sha256==pin.sha256
          and scope_evidence.owner_private_only is True and scope_evidence.approved_archive_only is True
          and callable(current_private_scope) and current_private_scope(pin,scope_evidence) is True,
          'Independent current owner-private and approved archive-only scope not established.')
    return PrivateArchiveReadback(pin.sha256,pin.archive_sha256,pin.archive_size_bytes,scope_evidence.current_scope_sha256,
                                  scope_evidence.authorization_sha256)


class ArchiveConnectorReview:
    """One-shot callable for `ArchivedPublication.reviewed_completion`.

    Trusted code supplies the current native evidence and invokes this once.
    Failure/ambiguous scope burns this in-memory review; even a successful
    receipt cannot be reused through this object. This is not a persistent
    replay ledger; independently recorded current approval and the original
    epoch journal's one-shot CAS remain necessary across host restarts.
    """
    __slots__=('_pin','_evidence','_lock','_used')

    def __init__(self,pin,**evidence):
        _need(type(pin) is PrivateArchivePin)
        self._pin=pin
        self._evidence=dict(evidence)
        self._lock=Lock()
        self._used=False

    def __call__(self,archive_sha256):
        with self._lock:
            _need(not self._used,'Archive connector review already consumed; no retry.')
            self._used=True
            # Drop the reference to opaque archive bodies, native transfer
            # URLs and metadata after one attempted review, even on failure.
            evidence,self._evidence=self._evidence,None
        _need(_digest(archive_sha256)==self._pin.archive_sha256)
        return verify_archive_connector_readback(self._pin,**evidence).sha256
