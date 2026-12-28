"""Metadata-only durable checkpoint protocol for an explicitly approved epoch.

This module is not a live transport or score authority. A trusted application
adapter must provide an independently persisted, compare-and-swap store and
check the returned phase permit *before* every irreversible acquisition or
assessment. The existing evaluator must still reserve its own ledger and verify
role/frozen evidence. The durable record deliberately burns uncertain attempts.
Never keep source rows, labels, passwords, or encryption keys here.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import Protocol
from .recovery_epoch_guard import RecoveryEpochManifest, _id, _digest, _identifier, _identity_keys, _need

_PHASES=('source','intake_committed','confirmation','confirmation_committed','final','completed','closed')
_AUTHORIZATION_PHASES=('source','confirmation','final')
_MAX_EVENTS=1200
_ZERO='0'*64


def _canonical(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def _hash(raw):return sha256(raw).hexdigest()


def _unique(pairs):
    result={}
    for k,v in pairs:
        if k in result:raise ValueError('Duplicate checkpoint field.')
        result[k]=v
    return result


@dataclass(frozen=True)
class CheckpointEvent:
    sequence:int
    previous_sha256:str
    family:str
    source_binding_sha256:str
    phase:str
    evidence_sha256:str
    source_identity_keys:tuple[str,...]=()
    observed_content_sha256:tuple[str,...]=()
    def __post_init__(self):
        _need(type(self.sequence) is int and 1<=self.sequence<=_MAX_EVENTS,'Invalid checkpoint index.')
        _digest(self.previous_sha256);_identifier(self.family);_digest(self.source_binding_sha256);_digest(self.evidence_sha256)
        _need(self.phase in _PHASES,'Invalid checkpoint phase.')
        _need(type(self.source_identity_keys) is tuple and len(set(self.source_identity_keys))==len(self.source_identity_keys) and len(self.source_identity_keys)<=800)
        for k in self.source_identity_keys:
            _need(type(k) is str and 0<len(k)<=2056 and k.isprintable())
            if k.startswith('id:'):_identifier(k[3:])
            elif k.startswith('locator:'):_digest(k[8:])
            else:raise ValueError('Unknown checkpoint identity key.')
        _need(bool(self.source_identity_keys)==(self.phase=='source'),'Only source reservation records identities.')
        _need(type(self.observed_content_sha256) is tuple and len(set(self.observed_content_sha256))==len(self.observed_content_sha256) and len(self.observed_content_sha256)<=100)
        for h in self.observed_content_sha256:_digest(h)
        _need(bool(self.observed_content_sha256)==(self.phase=='intake_committed'),'Only a verified intake outcome records content digests.')
        object.__setattr__(self,'source_identity_keys',tuple(sorted(self.source_identity_keys)))
        object.__setattr__(self,'observed_content_sha256',tuple(sorted(self.observed_content_sha256)))
    @property
    def sha256(self):return _hash(_canonical(asdict(self)))


@dataclass(frozen=True)
class RecoveryCheckpointJournal:
    epoch_id:str
    history_manifest_sha256:str
    store_identity_sha256:str
    events:tuple[CheckpointEvent,...]=()
    schema_version:str='recovery-checkpoint-journal.v1'
    def __post_init__(self):
        _id(self.epoch_id);_digest(self.history_manifest_sha256);_digest(self.store_identity_sha256)
        _need(self.schema_version=='recovery-checkpoint-journal.v1' and type(self.events) is tuple and len(self.events)<=_MAX_EVENTS)
        by_family={}; seen_keys=set(); seen_content=set(); previous=_ZERO
        for i,event in enumerate(self.events,1):
            _need(type(event) is CheckpointEvent and event.sequence==i and event.previous_sha256==previous,'Checkpoint chain differs.')
            prior=by_family.get(event.family)
            if event.phase=='source':
                _need(prior is None and not seen_keys.intersection(event.source_identity_keys),'Source already checkpointed; do not replay.')
                seen_keys.update(event.source_identity_keys)
            else:
                _need(prior is not None and prior.source_binding_sha256==event.source_binding_sha256,'Checkpoint source identity differs.')
                allowed={'source':('intake_committed','closed'),'intake_committed':('confirmation','closed'),'confirmation':('confirmation_committed','closed'),'confirmation_committed':('final','closed'),'final':('completed','closed'),'completed':(),'closed':()}
                _need(event.phase in allowed[prior.phase],'Checkpoint phase already spent or out of order.')
                if event.phase=='intake_committed':
                    _need(not seen_content.intersection(event.observed_content_sha256),'Content already checkpointed in this epoch.')
                    seen_content.update(event.observed_content_sha256)
            by_family[event.family]=event;previous=event.sha256
    @property
    def bytes(self):return _canonical(asdict(self))
    @property
    def sha256(self):return _hash(self.bytes)
    @classmethod
    def read(cls,raw):
        _need(type(raw) is bytes and 0<len(raw)<=4*1024*1024)
        d=json.loads(raw.decode('utf-8'),object_pairs_hook=_unique)
        _need(type(d) is dict and set(d)=={'schema_version','epoch_id','history_manifest_sha256','store_identity_sha256','events'} and type(d['events']) is list)
        events=[]
        for x in d['events']:
            _need(type(x) is dict and set(x)=={'sequence','previous_sha256','family','source_binding_sha256','phase','evidence_sha256','source_identity_keys','observed_content_sha256'} and type(x['source_identity_keys']) is list and type(x['observed_content_sha256']) is list)
            events.append(CheckpointEvent(**(x|{'source_identity_keys':tuple(x['source_identity_keys']),'observed_content_sha256':tuple(x['observed_content_sha256'])})))
        journal=cls(**(d|{'events':tuple(events)}))
        _need(journal.bytes==raw,'Checkpoint must use canonical encoding.')
        return journal
    def next(self,*,manifest,source,phase,evidence_sha256,observed_content_sha256=()):
        _need(type(manifest) is RecoveryEpochManifest and manifest.epoch_id==self.epoch_id and manifest.sha256==self.history_manifest_sha256)
        manifest.require_new_source(source,expected_manifest_sha256=self.history_manifest_sha256)
        keys=set()
        if phase=='source':
            for v in (source.family,*source.aliases,source.locator):keys.update(_identity_keys(v))
        if phase=='intake_committed':manifest.require_new_content(observed_content_sha256,expected_manifest_sha256=self.history_manifest_sha256)
        ev=CheckpointEvent(len(self.events)+1,self.events[-1].sha256 if self.events else _ZERO,source.family,source.binding_sha256,phase,evidence_sha256,tuple(keys),observed_content_sha256)
        return RecoveryCheckpointJournal(self.epoch_id,self.history_manifest_sha256,self.store_identity_sha256,(*self.events,ev))


class IndependentCheckpointStore(Protocol):
    def read(self)->tuple[int,bytes]:...
    def compare_and_swap(self,expected_version:int,data:bytes)->int:...


@dataclass(frozen=True)
class DurablePhasePermit:
    """Opaque trusted adapter marker, not a role decision or evaluator grant."""
    epoch_id:str
    store_version:int
    checkpoint_sha256:str
    event_sha256:str
    phase:str
    @property
    def authorization_phase(self):return self.phase in _AUTHORIZATION_PHASES


def checkpoint_new_phase(store:IndependentCheckpointStore,*,expected_version:int,expected_checkpoint_sha256:str,manifest,source,phase,evidence_sha256,expected_store_identity_sha256:str,observed_content_sha256=()):
    """Never auto-retry a conflicting, uncertain, or unreadable write.

    Host supplies the version and digest from the independent pinned location.
    A claimed save without exact readback never returns a permit. A duplicated
    source/phase burns the opportunity even when the original process was lost.
    Caller must verify the app's actual grant separately, then consume the permit
    once; this library cannot make two copied execution environments trustworthy.
    """
    _need(type(expected_version) is int and expected_version>=0)
    v,raw=store.read();_need(v==expected_version and _hash(raw)==_digest(expected_checkpoint_sha256),'Independent checkpoint changed or unavailable.')
    current=RecoveryCheckpointJournal.read(raw)
    _need(current.store_identity_sha256==_digest(expected_store_identity_sha256),'Independent checkpoint store pin differs.')
    updated=current.next(manifest=manifest,source=source,phase=phase,evidence_sha256=evidence_sha256,observed_content_sha256=observed_content_sha256)
    new_version=store.compare_and_swap(v,updated.bytes)
    _need(type(new_version) is int and new_version>v,'Independent save could not be confirmed.')
    vv,back=store.read();_need(vv==new_version and back==updated.bytes,'Independent checkpoint readback differs; no permit.')
    return DurablePhasePermit(updated.epoch_id,new_version,updated.sha256,updated.events[-1].sha256,phase)
