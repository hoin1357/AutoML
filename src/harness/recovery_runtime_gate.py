"""Trusted host checks for a *new*, explicitly approved, native-only epoch.

No store creation, source fetching, external IO or role call. A digest does
not establish provenance: the operator must obtain pins and review each new
family/constituent independently. Read-only publication never renews authority.
"""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from weakref import WeakKeyDictionary
from importlib.metadata import distributions
import re
import sys

from ._artifact_io import json_bytes, sha256
from .assessment_host import AssessmentHostRegistry
from .recovery_epoch_guard import (RecoveryEpochBinding, RecoveryEpochManifest,
    _digest, _source_identity_keys, _need, verify_epoch_exclusions)
from .recovery_epoch_journal import RecoveryCheckpointJournal
from .source_intake_reservation import ApprovedSource


def runtime_build_pins():
    """Exact application engine and installed distribution/version inventory.

    This inventory is not an attestation of binary integrity or of the host.
    """
    from .model_lab.declarative_native_loop_frozen import engine_sha256
    inventory=sorted((re.sub(r'[-_.]+','-',d.metadata['Name']).lower(),d.version) for d in distributions())
    return engine_sha256(),sha256(json_bytes(dict(schema='recovery-installed-versions.v1',
                                      interpreter=sys.version,platform=sys.platform,packages=inventory)))


def _marker(db):
    # Presence is deliberate: a malformed/partly installed marker may not
    # turn a damaged store into an ordinary v1 store.
    return any(r[1]=='recovery_binding_sha256' for r in db.execute('PRAGMA table_info(identity)'))


def recovery_marked(registry):
    if registry is None:return False
    _need(type(registry) is AssessmentHostRegistry)
    with registry._transaction(False) as db:
        if _marker(db):return True
    for ledger in registry._ledgers():
        with ledger._transaction(False) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name GLOB 'recovery_*' LIMIT 1").fetchone():
                return True
    return False


def require_legacy_unmarked(registry):
    _need(not recovery_marked(registry),'Recovery epoch requires native checkpoint admission.')


def _local(registry,manifest,binding,manifest_pin,binding_pin,*,verify_marker=True):
    _need(type(registry) is AssessmentHostRegistry and type(binding) is RecoveryEpochBinding
          and type(manifest) is RecoveryEpochManifest and manifest.sha256==_digest(manifest_pin))
    binding.require_manifest(manifest,expected_binding_sha256=binding_pin)
    _need((registry.store_id,*(l.store_id for l in registry._ledgers()))==
          (binding.registry_id,binding.intake_id,binding.confirmation_id,binding.final_id),
          'Recovery registry or evaluator ID differs.')
    if verify_marker:
        with registry._transaction(False) as db:
            _need(_marker(db) and db.execute('SELECT recovery_binding_sha256 FROM identity').fetchall()==[(binding_pin,)],
                  'Recovery registry marker absent or changed.')
    for i,ledger in enumerate(registry._ledgers()):
        if verify_marker:
            table='source_intake_identity' if i==0 else 'identity'
            with ledger._transaction(False) as db:
                _need(db.execute('SELECT version,id FROM '+table).fetchall()==[(2,ledger.store_id)],
                      'Legacy ledger schema cannot join a marked recovery registry.')
        verify_epoch_exclusions(ledger,manifest,binding=binding,expected_manifest_sha256=manifest_pin,
                                expected_binding_sha256=binding_pin)


def install_new_registry_marker(registry,*,binding,expected_binding_sha256,manifest,expected_manifest_sha256):
    """One-time setup only into pristine, already guarded *fresh* store set.

    Historical binaries expect a different registry identity layout and v1
    intake/evaluator store versions. No historical journal may be migrated.
    Interruptions can leave a marked subset. Never retry by resetting stores.
    """
    _local(registry,manifest,binding,expected_manifest_sha256,expected_binding_sha256,verify_marker=False)
    with registry._transaction(True) as db:
        _need(set(r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'"))==
              {'identity','authorities'} and db.execute('SELECT COUNT(*) FROM authorities').fetchone()==(0,)
              and not _marker(db),'Only a pristine registry may be recovery marked.')
        targets=list(zip(registry._ledgers(),('intakes','attempts','attempts'),
                         ('source_intake_identity','identity','identity')))
        for l,table,identity in targets:
            with l._transaction(False) as s:
                _need(s.execute('SELECT COUNT(*) FROM '+table).fetchone()==(0,) and
                      s.execute('SELECT version,id FROM '+identity).fetchall()==[(1,l.store_id)] and
                      not s.execute("SELECT 1 FROM sqlite_master WHERE name='recovery_seed_identity'").fetchone(),
                      'Require pristine new guarded ledger; never reset or retry partial marking.')
        for l,table,identity in targets:
            with l._transaction(True) as s:
                _need(s.execute('SELECT COUNT(*) FROM '+table).fetchone()==(0,))
                # Keep original creation pin intact. Old binaries explicitly
                # select version,id and now see 2, so even ledger-only callers
                # cannot reserve under an old binary with the real store ID.
                s.execute('ALTER TABLE '+identity+' RENAME TO recovery_seed_identity')
                s.execute('CREATE TABLE '+identity+' (version INTEGER PRIMARY KEY CHECK(version=2), id TEXT NOT NULL)')
                s.execute('INSERT INTO '+identity+' SELECT 2,id FROM recovery_seed_identity')
        db.execute('ALTER TABLE identity ADD COLUMN recovery_binding_sha256 TEXT')
        db.execute('UPDATE identity SET recovery_binding_sha256=?',(expected_binding_sha256,))


def _source_keys(source):
    _need(type(source) is ApprovedSource)
    return _source_identity_keys(source)


def _promised(publisher):
    if publisher is None:return frozenset()
    return frozenset(_digest(m.publisher_sha256) for m in (publisher.fact,*publisher.lookups)
                                          if m.publisher_sha256 is not None)


def _declared_content(source,publisher=None):
    k='id:recovery-promised-content:'
    return _promised(publisher)|frozenset(v[len(k):] for v in _source_keys(source) if v.startswith(k))


def _require_flat_promise(source,normalization):
    # A published raw checksum lives on the normalization plan, not on the
    # flat dictionary. Its raw digest must be present in the durable source
    # event so old promised-vs-observed checks run before the first role.
    known=normalization.expected_raw_sha256
    if known is not None:
        _need('id:recovery-promised-content:'+_digest(known) in _source_keys(source),
              'Known flat publisher checksum missing from reviewed source aliases.')


def _require_documentary_aliases(source,publisher):
    # The durable source event has the exact ApprovedSource identity. Require
    # actual reviewed cards to carry declared bundle edition/member pins there,
    # not only in a hash of the opaque role card. Fixture paths use no live data.
    if publisher is None or source.family.startswith('synthetic:'):return
    keys=_source_keys(source)
    edition='id:recovery-bundle-edition:'
    _need({k for k in keys if k.startswith(edition)}=={edition+publisher.source_edition_sha256}
          and all('id:recovery-promised-content:'+h in keys for h in _promised(publisher)),
          'Bundle documentary edition/known member identity must appear explicitly in the reviewed source aliases.')


def _fresh(journal,source,promised):
    latest={e.family:e.phase for e in journal.events}
    _need(all(p in ('completed','closed') for p in latest.values()),'Previous recovery source is unresolved.')
    keys=_source_keys(source)
    for e in journal.events:
        promised_keys={'id:recovery-promised-content:'+h for h in promised}
        _need(not (keys|promised_keys).intersection(e.source_identity_keys)
              and not promised.intersection(e.observed_content_sha256),'Source or promised content previously checkpointed.')


def _journal(j,binding,expected_store_identity_sha256):
    _need(type(j) is RecoveryCheckpointJournal and j.schema_version=='recovery-checkpoint-journal.v2'
          and j.epoch_id==binding.epoch_id
          and j.history_manifest_sha256==binding.manifest_sha256
          and j.store_identity_sha256==expected_store_identity_sha256==binding.sha256,
          'Checkpoint epoch, history or store binding differs.')
    return j


def reviewed_card_sha256(wrapper):
    """Pin of the host-reviewed identity/role-scope and exact bundle roster;
    this documents the input to review, not proof any review took place."""
    from .native_loop_admission_runtime import _frozen_card,_kind
    wrapper=_frozen_card(wrapper)
    c=wrapper.base
    members=None
    if _kind(wrapper)=='bundle':
        members=dict(aliases={k:sorted(v) for k,v in c.member_aliases.items()},
                     edition=c.metadata.publisher.source_edition_sha256,ignored=c.ignored_members,
                     promised=sorted(_promised(c.metadata.publisher)))
    return sha256(json_bytes(dict(schema='recovery-reviewed-source-card.v1',kind=_kind(wrapper),
              fixture=c.fixture_only,source=c.source.binding_sha256,planning=wrapper.expected_planning_sha256,
              members=members)))


@dataclass(frozen=True,kw_only=True,repr=False)
class NativeLoopRecoveryConfig:
    binding:RecoveryEpochBinding
    expected_binding_sha256:str
    manifest:RecoveryEpochManifest
    expected_manifest_sha256:str
    expected_store_identity_sha256:str
    initial_version:int
    initial_journal_bytes:bytes
    expected_initial_checkpoint_sha256:str
    reviewed_cards:tuple[str,...]=()
    timeout_seconds:float=60
    def __post_init__(self):
        _need(type(self.manifest) is RecoveryEpochManifest and type(self.binding) is RecoveryEpochBinding
              and self.manifest.sha256==_digest(self.expected_manifest_sha256))
        self.binding.require_manifest(self.manifest,expected_binding_sha256=self.expected_binding_sha256)
        _need(type(self.initial_journal_bytes) is bytes and type(self.initial_version) is int
              and self.initial_version>=0 and sha256(self.initial_journal_bytes)==_digest(self.expected_initial_checkpoint_sha256))
        _journal(self.journal,self.binding,self.expected_store_identity_sha256)
        _need(type(self.reviewed_cards) is tuple and len(set(self.reviewed_cards))==len(self.reviewed_cards)
              and len(self.reviewed_cards)<=100 and all(_digest(p) for p in self.reviewed_cards))
        _need(type(self.timeout_seconds) in (float,int) and 0<self.timeout_seconds<=1800)
    @property
    def journal(self):
        return RecoveryCheckpointJournal.read(self.initial_journal_bytes)
    def verify_local(self,registry):
        _local(registry,self.manifest,self.binding,self.expected_manifest_sha256,self.expected_binding_sha256)
        _need(runtime_build_pins()==(self.binding.engine_sha256,self.binding.dependency_sha256),'Recovery build differs.')
    def check_card(self,wrapper):
        from .native_loop_admission_runtime import _kind
        c=wrapper.base
        _need(reviewed_card_sha256(wrapper) in self.reviewed_cards,'New family/constituents require documentary review.')
        self.manifest.require_new_source(c.source,expected_manifest_sha256=self.expected_manifest_sha256)
        publisher=c.metadata.publisher if _kind(wrapper)=='bundle' else None
        if publisher is None:_require_flat_promise(c.source,c.normalization)
        _require_documentary_aliases(c.source,publisher)
        declared=_declared_content(c.source,publisher)
        self.manifest.require_new_content(declared,expected_manifest_sha256=self.expected_manifest_sha256)
        _fresh(self.journal,c.source,declared)
    def open_mailbox(self,directory,*,source,cancelled):
        from .recovery_checkpoint_mailbox import RecoveryCheckpointMailbox
        return RecoveryCheckpointMailbox(directory,manifest=self.manifest,binding=self.binding,
                   expected_source_binding_sha256=source.binding_sha256,
                   expected_binding_sha256=self.expected_binding_sha256,initial_version=self.initial_version,
                   initial_journal_bytes=self.initial_journal_bytes,expected_initial_checkpoint_sha256=self.expected_initial_checkpoint_sha256,
                   expected_store_identity_sha256=self.expected_store_identity_sha256,
                   timeout_seconds=self.timeout_seconds,cancelled=cancelled)


def _check_context(registry,gate,*,source,bundle_publisher=None,fresh=False):
    if gate is None:
        require_legacy_unmarked(registry)
        return
    from .recovery_checkpoint_mailbox import RecoveryCheckpointMailbox
    _need(type(gate) is RecoveryCheckpointMailbox and type(source) is ApprovedSource)
    _need(gate.expected_source_binding_sha256==source.binding_sha256,
          "Checkpoint mailbox is not pinned to this reviewed source.")
    b,m=gate.binding,gate.manifest
    _local(registry,m,b,b.manifest_sha256,gate.expected_binding_sha256)
    _need(runtime_build_pins()==(b.engine_sha256,b.dependency_sha256),'Recovery build differs.')
    j=_journal(gate.journal,b,gate.expected_store_identity_sha256)
    m.require_new_source(source,expected_manifest_sha256=b.manifest_sha256)
    _require_documentary_aliases(source,bundle_publisher)
    promised=_declared_content(source,bundle_publisher)
    m.require_new_content(promised,expected_manifest_sha256=b.manifest_sha256)
    if fresh:_fresh(j,source,promised)

# Live, process-local association; a mailbox object/verifiable old journal is
# not itself a capability to open any source. A restarted process has no grant.
_SESSIONS=WeakKeyDictionary()
_LOCK=Lock()


@dataclass
class _Run:
    registry:object
    authority:object
    card:object
    intent:str
    event:str|None=None
    consumed:bool=False


def _intent_pin(project_id,source_sha,card_sha):
    from .recovery_epoch_guard import _id
    return sha256(json_bytes(dict(schema='native-recovery-prebody-intent.v1',project_id=_id(project_id),
                            source_binding_sha256=_digest(source_sha),reviewed_card_sha256=_digest(card_sha))))


def reviewed_source_intent_sha256(project_id,wrapper):
    return _intent_pin(project_id,wrapper.base.source.binding_sha256,reviewed_card_sha256(wrapper))


def arm_reviewed_source(registry,gate,*,config,wrapper,authority,project_id):
    from .native_loop_admission_runtime import _frozen_card,_kind,VERSION,_private
    from .native_admission_intent import native_intent_keys
    from .broker.dot_native_loop_transport import DotBundleLoopTransport,DotEquivalenceLoopTransport
    from .recovery_checkpoint_mailbox import RecoveryCheckpointMailbox
    _need(type(config) is NativeLoopRecoveryConfig and type(gate) is RecoveryCheckpointMailbox
          and gate.binding==config.binding and gate.manifest==config.manifest
          and gate.current_version==gate.initial_version==config.initial_version
          and gate.checkpoint_sha256==gate.expected_initial_checkpoint_sha256==config.expected_initial_checkpoint_sha256)
    wrapper=_frozen_card(wrapper);c=wrapper.base
    config.check_card(wrapper)
    bundle=_kind(wrapper)=='bundle'
    publisher=c.metadata.publisher if bundle else None
    _need(type(authority) is (DotBundleLoopTransport if bundle else DotEquivalenceLoopTransport)
          and authority.source==c.source and authority.scope==wrapper.planning and authority.calls_consumed==0)
    _check_context(registry,gate,source=c.source,bundle_publisher=publisher,fresh=True)
    intent=reviewed_source_intent_sha256(project_id,wrapper)
    with registry._transaction(False) as db:
        version,root=db.execute('SELECT version,private_root FROM loop16_location').fetchone()
        home=_private(_private(Path(root))/project_id)
        _need(version==VERSION and _private(gate._directory)==home/'checkpoint'
              and _private(authority._mailbox)==home/'mailbox' and
              db.execute('SELECT kind,source,authority,stage,cancelled FROM loop16_runs WHERE id=?',(project_id,)).fetchone()==
              (_kind(wrapper),c.source.binding_sha256,wrapper.expected_planning_sha256,'planning',0))
        _need(db.execute('SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?',(project_id,)).fetchone()==
              (reviewed_card_sha256(wrapper),))
        keys=(set(native_intent_keys(c.source,bundle_publisher=publisher))|_source_keys(c.source)|
              {'content:'+h for h in _declared_content(c.source,publisher)})
        _need(keys=={r[0] for r in db.execute('SELECT key FROM loop16_aliases WHERE id=?',(project_id,))})
    with _LOCK:
        _need(gate not in _SESSIONS)
        run=_SESSIONS[gate]=_Run(registry,authority,wrapper,intent)
    permit=gate.checkpoint(source=c.source,phase='source',evidence_sha256=intent)
    last=gate.journal.events[-1]
    _need(permit.phase==last.phase=='source' and permit.epoch_id==config.binding.epoch_id
          and last.source_binding_sha256==c.source.binding_sha256 and last.evidence_sha256==intent
          and last.sha256==permit.event_sha256 and permit.checkpoint_sha256==gate.journal.sha256
          and permit.store_version==gate.current_version>gate.initial_version)
    run.event=last.sha256


def require_gate_context(registry,gate,*,source,bundle_publisher=None,authority=None,fresh=False):
    _check_context(registry,gate,source=source,bundle_publisher=bundle_publisher,fresh=fresh)
    if gate is None:return
    run=_SESSIONS.get(gate)
    _need(run is not None and run.event is not None and run.registry is registry
          and run.authority is authority and run.card.base.source==source
          and any(e.sha256==run.event and e.evidence_sha256==run.intent and e.phase=='source'
                  and e.source_binding_sha256==source.binding_sha256 for e in gate.journal.events),
          'Missing original approved source, role session or durable intent.')


def claim_preplanned_source(registry,gate,*,authority,binding,member_aliases=None,ignored_members=()):
    require_gate_context(registry,gate,source=authority.source,authority=authority)
    if gate is None:return
    with _LOCK:
        run=_SESSIONS[gate]
        c=run.card.base
        _need(not run.consumed and not gate.blocked and gate.waiting_phase is None
              and gate.journal.events[-1].sha256==run.event and
              authority.require_verified_binding(binding.binding_sha256) is binding and
              binding.source_binding_sha256==c.source.binding_sha256 and
              member_aliases==getattr(c,'member_aliases',None) and ignored_members==getattr(c,'ignored_members',()),
              'Original preplanning source permit unavailable or roster changed.')
        run.consumed=True


def close_prebody_defer(registry,gate,*,authority,project_id):
    # Only a verified role defer prior to granting *any* body access. Unknown
    # timeouts, cancellations and partially observed bodies remain unresolved.
    require_gate_context(registry,gate,source=authority.source,authority=authority)
    run=_SESSIONS[gate]
    _need(not run.consumed and gate.journal.events[-1].sha256==run.event
          and reviewed_source_intent_sha256(project_id,run.card)==run.intent
          and 1<=authority.calls_consumed<=len(authority._planning_stages))
    stage=authority._planning_stages[authority.calls_consumed-1]
    turn=authority.stage_evidence(stage)
    _need(turn.answer.get('action')=='defer' and turn.answer.get('plan') is None,
          'No verified explicit prebody role defer.')
    from .recovery_host_closed_review import produce_native_closed_review
    change=produce_native_closed_review(registry,gate,wrapper=run.card,authority=authority,project_id=project_id,
                                       outcome='deferred',terminal_stage=stage)
    gate.checkpoint(source=authority.source,phase='closed',evidence_sha256=change.evidence_sha256,
                    observed_content_sha256=change.observed_content_sha256)


def preplanned_source_evidence(registry,gate,*,authority):
    require_gate_context(registry,gate,source=authority.source,authority=authority)
    _need(gate is not None)
    return _SESSIONS[gate].intent
