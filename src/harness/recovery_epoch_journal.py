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
from urllib.parse import urlsplit
from .recovery_epoch_guard import RecoveryEpochManifest, _id, _digest, _identifier, _source_identity_keys, _need

_PHASES=('source','intake_committed','confirmation','confirmation_committed','final','final_committed','completed','closed')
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


def _reviewed_bundle_keys(keys):
    """Only documented publisher fingerprints carried as explicit source aliases.

    Synthetic fixture aliases share the same digest namespace in a journal;
    the marker is not a way to manufacture or distinguish an observed hash.
    """
    editions=set();promises=set()
    for k in keys:
        for prefix,out in (('id:recovery-bundle-edition:',editions),
                           ('id:recovery-promised-content:',promises),
                           ('id:synthetic:recovery-bundle-edition:',editions),
                           ('id:synthetic:recovery-promised-content:',promises)):
            if k.casefold().startswith(prefix):
                _need(k.startswith(prefix),'Reserved source identity must be canonical.')
                out.add(_digest(k[len(prefix):]))
                break
    return editions,promises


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
        if self.phase=='intake_committed':
            _need(bool(self.observed_content_sha256),'A verified intake must record observed content.')
        elif self.phase!='closed':
            _need(not self.observed_content_sha256,'Only a verified intake or terminal close records observed content.')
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
    schema_version:str='recovery-checkpoint-journal.v2'
    def __post_init__(self):
        _id(self.epoch_id);_digest(self.history_manifest_sha256);_digest(self.store_identity_sha256)
        _need(self.schema_version in ('recovery-checkpoint-journal.v1','recovery-checkpoint-journal.v2') and type(self.events) is tuple and len(self.events)<=_MAX_EVENTS)
        legacy=self.schema_version=='recovery-checkpoint-journal.v1'
        by_family={}; seen_keys=set(); seen_content=set(); previous=_ZERO
        seen_editions=set(); seen_promises=set(); family_promises={}
        for i,event in enumerate(self.events,1):
            _need(type(event) is CheckpointEvent and event.sequence==i and event.previous_sha256==previous,'Checkpoint chain differs.')
            prior=by_family.get(event.family)
            if legacy:
                _need(event.phase!='final_committed' and not (event.phase=='closed' and event.observed_content_sha256),'Invalid legacy journal phase or metadata.')
            if event.phase=='source':
                if not legacy:
                    _need(all(x.phase in ('completed','closed') for x in by_family.values()),'Prior family unresolved; no new source.')
                _need(prior is None and not seen_keys.intersection(event.source_identity_keys),'Source already checkpointed; do not replay.')
                if not legacy:
                    editions,promises=_reviewed_bundle_keys(event.source_identity_keys)
                    _need(not seen_editions.intersection(editions),'Reviewed bundle edition already checkpointed.')
                    _need(not seen_promises.intersection(promises),'Promised content already checkpointed.')
                    _need(not seen_content.intersection(promises),'Promised content already observed in this epoch.')
                    seen_editions.update(editions);seen_promises.update(promises)
                    family_promises[event.family]=promises
                seen_keys.update(event.source_identity_keys)
            else:
                _need(prior is not None and prior.source_binding_sha256==event.source_binding_sha256,'Checkpoint source identity differs.')
                allowed={'source':('intake_committed','closed'),'intake_committed':('confirmation','closed'),'confirmation':('confirmation_committed','closed'),'confirmation_committed':('final','closed'),'final':(('completed','closed') if legacy else ('final_committed','closed')),'final_committed':('completed','closed'),'completed':(),'closed':()}
                _need(event.phase in allowed[prior.phase],'Checkpoint phase already spent or out of order.')
                if event.phase=='intake_committed':
                    _need(not seen_content.intersection(event.observed_content_sha256),'Content already checkpointed in this epoch.')
                    if not legacy:
                        other_promises=seen_promises-family_promises[event.family]
                        _need(not other_promises.intersection(event.observed_content_sha256),'Content promised to a prior family already checkpointed.')
                    seen_content.update(event.observed_content_sha256)
                elif event.phase=='closed':
                    # A certified terminal failure may itself have discovered a
                    # duplicate. Burn every known partial/raw/member digest; a
                    # collision is not a reason to lose evidence or issue a permit.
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
        _need(self.schema_version=='recovery-checkpoint-journal.v2','Legacy journals are archival only; never reopen or migrate a spent epoch.')
        _need(type(manifest) is RecoveryEpochManifest and manifest.epoch_id==self.epoch_id and manifest.sha256==self.history_manifest_sha256)
        manifest.require_new_source(source,expected_manifest_sha256=self.history_manifest_sha256)
        keys=_source_identity_keys(source) if phase=='source' else set()
        if phase=='source':
            _,promises=_reviewed_bundle_keys(keys)
            manifest.require_new_content(promises,expected_manifest_sha256=self.history_manifest_sha256)
        if phase=='intake_committed':manifest.require_new_content(observed_content_sha256,expected_manifest_sha256=self.history_manifest_sha256)
        ev=CheckpointEvent(len(self.events)+1,self.events[-1].sha256 if self.events else _ZERO,source.family,source.binding_sha256,phase,evidence_sha256,tuple(keys),observed_content_sha256)
        return RecoveryCheckpointJournal(self.epoch_id,self.history_manifest_sha256,self.store_identity_sha256,(*self.events,ev))


class IndependentCheckpointStore(Protocol):
    def read(self)->tuple[int,bytes]:...
    def compare_and_swap(self,expected_version:int,data:bytes)->int:...


def _fixture_only_source(source):
    """Only the evaluator's invented-test namespace may use generic CAS.

    This mirrors actual evaluator source-mode separation. A caller's True
    flag, a real source renamed in the mailbox, or a public host are not a
    fixture. The generic path is never a live score operator.
    """
    from .source_intake_reservation import ApprovedSource
    _need(type(source) is ApprovedSource,"Generic checkpoint CAS is invented-fixture-only.")
    source.__post_init__()
    _need(all(s.startswith('synthetic:') for s in (source.family,source.edition,*source.aliases))
          and urlsplit(source.locator).hostname.endswith('.invalid'),
          "Generic checkpoint CAS is invented-fixture-only; use verified native operator.")
    return source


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
    Invented fixture only for score reservations. Use the native operator for
    actual scoring; do not treat a generic store as app-attestation evidence.
    """
    _need(type(expected_version) is int and expected_version>=0)
    if phase in ('confirmation','final'):_fixture_only_source(source)
    v,raw=store.read();_need(v==expected_version and _hash(raw)==_digest(expected_checkpoint_sha256),'Independent checkpoint changed or unavailable.')
    current=RecoveryCheckpointJournal.read(raw)
    _need(current.store_identity_sha256==_digest(expected_store_identity_sha256),'Independent checkpoint store pin differs.')
    updated=current.next(manifest=manifest,source=source,phase=phase,evidence_sha256=evidence_sha256,observed_content_sha256=observed_content_sha256)
    new_version=store.compare_and_swap(v,updated.bytes)
    _need(type(new_version) is int and new_version>v,'Independent save could not be confirmed.')
    vv,back=store.read();_need(vv==new_version and back==updated.bytes,'Independent checkpoint readback differs; no permit.')
    return DurablePhasePermit(updated.epoch_id,new_version,updated.sha256,updated.events[-1].sha256,phase)
