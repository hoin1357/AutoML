"""Trusted parent-side connector observation and checkpoint relay.

Only the supervisor-created original app supplies pending phase authority and
prepared checkpoint payload. This module consumes exact native-shaped current
read, metadata, replacement and readback results through explicit callbacks;
it has no connector client, generic dispatch, epoch creation or data access.

Current Library result metadata does not authenticate the owner-private ACL.
The present bridge accepts explicitly invented fixture scope evidence ONLY.
Real-source activation needs an authoritative live owner/private-scope
mechanism independently reviewed near dispatch, not a digest-shaped assertion,
personal-root path, connector success or a version compare-and-swap.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import re
import stat
from threading import Lock
from time import monotonic

from ._artifact_io import json_bytes
from .recovery_epoch_guard import _digest, _id, _need
from .recovery_epoch_journal import RecoveryCheckpointJournal, _fixture_only_source, _hash
from .recovery_host_relay import HostRequest, _native_json_value, _decode
from .recovery_library_operator import PrivateLibraryPin, LibraryReadback, checked_current_read, verify_write_scope
from .source_intake_reservation import ApprovedSource

_SAFE_INT = (1 << 53) - 1
_NATIVE_LIMIT = 16 * 1024 * 1024
_META_LIMIT = 512 * 1024
_JOURNAL_LIMIT = 4 * 1024 * 1024
_SCOPE = "owner_private_checkpoint_only"
_EVIDENCE = "invented_fixture"


def _locator(value):
    _need(type(value) is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,256}", value) is not None)
    return value


def _complete(doc):
    _need(type(doc) is dict and
          all(k not in doc or doc[k] is False for k in ("isError","has_more","truncated")) and
          ("warnings" not in doc or doc["warnings"]==[]) and
          ("status" not in doc or doc["status"]=="succeeded") and
          all(k not in doc or doc[k] in (None,"") for k in ("next_cursor","next_page_token")))
    return doc


def _native(value, *, limit=_NATIVE_LIMIT):
    # Freeze the complete JSON-native returned object, never rebuild a success
    # response from selected fields or discard error/continuation indications.
    _need(type(value) is dict)
    _native_json_value(value)
    raw = json_bytes(value)
    return _decode(raw, limit, canonical=True)


def _structured(result):
    _complete(result)
    return _complete(result.get("structuredContent"))


def checkpoint_pin_sha256(pin):
    _need(type(pin) is PrivateLibraryPin)
    pin.__post_init__()
    _need(pin.directory_id=="personal-root:v1" and pin.version<=_SAFE_INT)
    return _hash(json_bytes(dict(schema_version="private-checkpoint-pin.v1", **asdict(pin))))


def native_metadata_sha256(metadata):
    return _hash(json_bytes(_native(metadata, limit=_META_LIMIT)))


def _metadata(metadata,pin,prior):
    _need(type(pin) is PrivateLibraryPin and type(prior) is LibraryReadback
          and type(prior.version) is int and prior.version==pin.version
          and type(prior.content) is bytes and 0<len(prior.content)<=_JOURNAL_LIMIT
          and _hash(prior.content)==pin.checkpoint_sha256)
    d = _complete(metadata)
    _need(d.get("kind")=="file" and d.get("surface")=="library"
          and d.get("model_generated") is True and d.get("mime_type")=="application/json"
          and (d.get("name"),d.get("path"),d.get("library_file_id"),d.get("file_id"),d.get("version_id"))
              == (pin.basename,"/"+pin.basename,pin.library_file_id,prior.content_file_id,str(pin.version))
          and type(d.get("size_bytes")) is int and d["size_bytes"]==len(prior.content)
          and ("directory_id" not in d or d["directory_id"]==pin.directory_id))
    # Contradictory native sharing indications fail even for invented scope
    # evidence. An absence of sharing/visibility fields is NOT a private ACL.
    _need(all(k not in d or d[k] is False for k in ("is_shared","is_public","public","shared"))
          and all(k not in d or d[k] is True for k in ("is_private","owner_private"))
          and ("visibility" not in d or d["visibility"] in ("private","owner_private")))
    _locator(prior.content_file_id)
    native_metadata_sha256(d)
    return d


@dataclass(frozen=True, slots=True, repr=False)
class PrivateCheckpointScopeEvidence:
    """Exact fixture-only surrogate for a separately approved current review.

    It contains no credentials, URLs or ACL body. Digests identify trust-host
    evidence; they do not establish a real current private ACL. A native
    actual source must not use this surrogate, even if all hashes match.
    """
    review_id: str
    pin_sha256: str
    content_file_id: str
    native_metadata_sha256: str
    authorization_sha256: str
    current_scope_sha256: str
    evidence_kind: str
    scope: str = _SCOPE

    def __post_init__(self):
        _id(self.review_id)
        _locator(self.content_file_id)
        for d in (self.pin_sha256,self.native_metadata_sha256,self.authorization_sha256,self.current_scope_sha256):
            _digest(d)
        _need(type(self.scope) is str and self.scope==_SCOPE
              and type(self.evidence_kind) is str and self.evidence_kind==_EVIDENCE)

    @classmethod
    def read(cls,obj):
        _need(type(obj) is dict and set(obj)==set(cls.__dataclass_fields__))
        return cls(**obj)

    def verify(self,pin,prior,metadata,*,expected_authorization_sha256):
        self.__post_init__()
        _metadata(metadata,pin,prior)
        _need((self.pin_sha256,self.content_file_id,self.native_metadata_sha256,self.authorization_sha256)
              ==(checkpoint_pin_sha256(pin),prior.content_file_id,native_metadata_sha256(metadata),
                 _digest(expected_authorization_sha256)),
              "Current checkpoint fixture-scope observation or authorization differs.")
        return True


def checkpoint_metadata_args(pin,prior):
    checkpoint_pin_sha256(pin)
    _need(type(prior) is LibraryReadback and type(prior.version) is int
          and prior.version==pin.version and type(prior.content) is bytes
          and _hash(prior.content)==pin.checkpoint_sha256)
    # Library search's file_refs needs the exact content file ID as well as
    # the stable Library ID. Obtain it from the just verified *unversioned*
    # current read, not from a historical lookup or a guessed ID. This is not
    # an independent assertion that metadata itself proves the current head.
    return dict(search_query=[{"q":pin.basename,"search_title_only":True}],
                scope={"file_refs":[{"file_id":_locator(prior.content_file_id),
                                     "library_file_id":pin.library_file_id}]},
                surfaces=["library"],result_format="metadata_only",top_k=2)


def checked_current_metadata(result,pin,prior):
    d = _structured(_native(result,limit=_META_LIMIT))
    rows = d.get("results")
    _need(type(rows) is list and len(rows)==1, "Require one exact current native metadata item.")
    return _metadata(rows[0],pin,prior)


def _private_dir(path):
    p = Path(path)
    _need(p.is_absolute() and p.resolve(strict=True)==p)
    s = p.lstat()
    _need(stat.S_ISDIR(s.st_mode) and s.st_uid==os.geteuid() and not s.st_mode&0o077)
    return p


def _staged(req,pin,staging,prior,*,phase,source_binding_sha256):
    _need(type(req) is HostRequest and req.step=="replace"
          and req.library_file_id==pin.library_file_id and req.expected_current_version==pin.version)
    path = Path(req.file)
    _need(path.name==pin.basename and path.parent.parent==staging
          and path.parent.name.startswith("one-replacement-")
          and _private_dir(staging)==staging and _private_dir(path.parent)==path.parent
          and path.resolve(strict=True)==path)
    fd = os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as f:
        before=os.fstat(f.fileno())
        _need(stat.S_ISREG(before.st_mode) and before.st_uid==os.geteuid()
              and before.st_nlink==1 and not before.st_mode&0o077 and 0<before.st_size<=_JOURNAL_LIMIT)
        raw=f.read(_JOURNAL_LIMIT+1)
        after=os.fstat(f.fileno())
        _need(len(raw)==before.st_size==after.st_size and before.st_nlink==after.st_nlink==1
              and before.st_mtime_ns==after.st_mtime_ns and before.st_ctime_ns==after.st_ctime_ns)
    old,new=RecoveryCheckpointJournal.read(prior.content),RecoveryCheckpointJournal.read(raw)
    _need(old.schema_version==new.schema_version=="recovery-checkpoint-journal.v2"
          and (old.epoch_id,old.history_manifest_sha256,old.store_identity_sha256)
          ==(new.epoch_id,new.history_manifest_sha256,new.store_identity_sha256)
          and len(new.events)==len(old.events)+1 and new.events[:-1]==old.events
          and new.events[-1].phase==phase and new.events[-1].source_binding_sha256==source_binding_sha256)
    return raw


def _replacement(result,pin,raw):
    d=_structured(result)
    _need(d.get("operation")=="replace_library_file" and d.get("status")=="succeeded"
          and (d.get("library_file_id"),d.get("file_name"),d.get("directory_id"))
              ==(pin.library_file_id,pin.basename,pin.directory_id)
          and type(d.get("current_version_number")) is int and d["current_version_number"]==pin.version+1
          and type(d.get("file_size_bytes")) is int and d["file_size_bytes"]==len(raw)
          and d.get("external_connectors_accessed") is False)
    return _locator(d.get("file_id"))


class NativeCheckpointConnectorAdapter:
    """Live trusted parent; callback injection is for synthetic integration only.

    The exact configured original supervisor retains the child operation and
    independent app review. No metadata supplied here authorizes a phase. The
    parent forwards complete native result objects to its typed child relay,
    checks exact prepared payload/current readback independently, and updates
    the local pin only after the child confirms it. Loss/ambiguity is terminal.
    """
    def __init__(self,supervisor,*,pin,creation_result,staging_directory,expected_authorization_sha256,
                 fixture_source,read,replace,read_current_metadata,review_scope,timeout_seconds=60,cancelled=None):
        from .recovery_serving_process import TrustedServingSupervisor
        _need(type(supervisor) is TrustedServingSupervisor
              and type(fixture_source) is ApprovedSource and _fixture_only_source(fixture_source)==fixture_source
              and all(callable(fn) for fn in (read,replace,read_current_metadata,review_scope))
              and (cancelled is None or callable(cancelled))
              and type(timeout_seconds) in (int,float) and math.isfinite(timeout_seconds)
              and 0<timeout_seconds<=1800)
        checkpoint_pin_sha256(pin)
        _need(pin.version<_SAFE_INT)
        self._supervisor=supervisor
        self._pin=pin
        self._creation=_native(creation_result)
        self._staging=_private_dir(staging_directory)
        self._authorization=_digest(expected_authorization_sha256)
        self._fixture=fixture_source
        self._read,self._replace,self._meta,self._review=read,replace,read_current_metadata,review_scope
        self._timeout,self._cancelled=timeout_seconds,cancelled
        self._blocked=False
        self._seen_reviews=set()
        self._lock=Lock()
        self._verify_supervisor()

    def __reduce_ex__(self,protocol):
        raise TypeError("Live checkpoint connector adapter is not portable.")

    @property
    def pin(self):return self._pin

    @property
    def blocked(self):return self._blocked

    def _verify_supervisor(self):
        s=self._supervisor
        _need(s.checkpoint_pin==self._pin and s.checkpoint_authorization_sha256==self._authorization
              and s.checkpoint_staging_directory==self._staging)

    def _live(self,deadline):
        _need(monotonic()<deadline and (self._cancelled is None or self._cancelled() is False))

    def _current(self,req_args,pin):
        _need(req_args==pin.read_args())
        raw=_native(self._read(req_args))
        rows=_structured(raw).get("results")
        _need(type(rows) is list and len(rows)==1)
        _complete(rows[0])
        return raw,checked_current_read(raw,pin)

    def _scope(self,pin,prior):
        metadata=checked_current_metadata(self._meta(checkpoint_metadata_args(pin,prior)),pin,prior)
        # Only the explicit trusted fixture reviewer may issue this type.
        # It must review current exact metadata and pinned content identity,
        # not just return a default Boolean or a cached prior review object.
        evidence=self._review(pin,prior,_native(metadata,limit=_META_LIMIT))
        _need(type(evidence) is PrivateCheckpointScopeEvidence and evidence.review_id not in self._seen_reviews)
        evidence.verify(pin,prior,metadata,expected_authorization_sha256=self._authorization)
        self._seen_reviews.add(evidence.review_id)
        _need(len(self._seen_reviews)<=4096)
        verify_write_scope(pin,prior,creation_result=self._creation,metadata=metadata,
                           current_private_scope=lambda p,f:(p==pin and f==prior.content_file_id
                               and evidence.verify(p,prior,metadata,expected_authorization_sha256=self._authorization)))
        return metadata,evidence

    def service(self,project_id,phase,source_binding_sha256):
        from .recovery_host_runtime import PendingCheckpoint
        with self._lock:
            _need(not self._blocked,"Uncertain connector handoff; do not retry.")
            try:
                _id(project_id)
                _need(_digest(source_binding_sha256)==self._fixture.binding_sha256)
                deadline=monotonic()+self._timeout
                self._verify_supervisor()
                self._live(deadline)
                pending=self._supervisor.pending_checkpoint()
                _need(type(pending) is PendingCheckpoint and
                      (pending.project_id,pending.phase,pending.source_binding_sha256,pending.expected_version,pending.prior_checkpoint_sha256)
                      ==(project_id,phase,source_binding_sha256,self._pin.version,self._pin.checkpoint_sha256))
                pin=self._pin
                _need(pin.version<_SAFE_INT)
                prior_result,prior=self._current(pin.read_args(),pin)
                self._live(deadline)
                metadata,scope=self._scope(pin,prior)
                self._live(deadline)
                req=self._supervisor.begin_checkpoint(pending,prior_current_read=prior_result,
                    native_metadata=metadata,scope_evidence=scope)
                raw=_staged(req,pin,self._staging,prior,phase=phase,source_binding_sha256=source_binding_sha256)
                # Recheck current exact native metadata and a distinct fresh
                # scope observation immediately before remote dispatch, not
                # the same immutable proof object repeated by the child.
                self._live(deadline)
                _,fresh_prior=self._current(pin.read_args(),pin)
                _need(fresh_prior==prior)
                self._live(deadline)
                self._scope(pin,fresh_prior)
                _need(_staged(req,pin,self._staging,prior,phase=phase,source_binding_sha256=source_binding_sha256)==raw)
                self._live(deadline)
                result=_native(self._replace(req.args))   # exactly one CAS
                self._live(deadline)
                file_id=_replacement(result,pin,raw)
                _need(file_id!=prior.content_file_id,"Replacement did not return a distinct current content identity.")
                read_req=self._supervisor.accept_checkpoint_result(req,result)
                next_pin=PrivateLibraryPin(pin.library_file_id,pin.basename,pin.directory_id,pin.version+1,_hash(raw))
                _need(type(read_req) is HostRequest and read_req.step=="read" and read_req.nonce==req.nonce
                      and read_req.args==next_pin.read_args())
                self._live(deadline)
                read_result,back=self._current(read_req.args,next_pin)
                _need(back.content==raw and back.content_file_id==file_id)
                self._live(deadline)
                self._scope(next_pin,back)  # current head/private fixture scope after readback
                self._live(deadline)
                confirmed=self._supervisor.accept_checkpoint_result(read_req,read_result)
                _need(type(confirmed) is PrivateLibraryPin and confirmed==next_pin)
                self._pin=confirmed
                self._verify_supervisor()
                return confirmed
            except BaseException as exc:
                self._blocked=True
                try:self._supervisor.abort_checkpoint()
                except Exception:pass
                if isinstance(exc,Exception):
                    raise ValueError("Checkpoint connector handoff blocked; do not retry.") from None
                raise
