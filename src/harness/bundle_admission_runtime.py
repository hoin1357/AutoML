"""Explicit opt-in native Studio admission. No source file, role callback or authority in HTTP.

Metadata intent and private directory are pinned in the pre-existing host registry.
The sole worker owns one live mailbox budget and evaluator; no restart/replay.
Reopen with no source cards to serve only committed, receipt-verified publications.
"""
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Thread
from time import time
from urllib.parse import urlsplit
from uuid import uuid4
import os
import re
import secrets
import stat

import psutil

from ._artifact_io import require_plain
from .native_admission_intent import native_intent_available, native_intent_keys
from .assessment_host import AssessmentHostRegistry
from .contracts.common import canonical_sha256
from .source_intake_reservation import ApprovedSource
from .model_lab.declarative_bundle_custody import bundle_normalization_sha256
from .model_lab.declarative_bundle_zip import validate_bundle_zip_names
from .model_lab.declarative_limits import MAX_DATA_BYTES
from .model_lab.bundle_intake_diagnostics import public_intake_reason, validated_intake_reason, intake_reason_message


ACTIVE = ('planning','acquiring','consultation','ontology','search','freeze','confirmation','prefinal','final','publication')
_ID = re.compile(r'[0-9a-f]{32}\Z')


def _need(ok):
    if not ok:
        raise ValueError('Invalid approved bundle admission.')


def _private(path):
    info = require_plain(path)
    _need(stat.S_ISDIR(info.st_mode) and not info.st_mode & 0o077
          and info.st_uid == os.geteuid() and path.resolve() == path)
    return path


@dataclass(frozen=True, repr=False)
class BundleApprovedSource:
    display_name: str
    source: ApprovedSource
    metadata: object
    planning: object
    expected_planning_sha256: str
    accepted_goal: str
    research_mode: str
    approved_publisher_host: str
    member_aliases: dict
    ignored_members: tuple = ()
    fixture_bytes: bytes | None = None

    @property
    def fixture_only(self):
        return self.fixture_bytes is not None

    def __post_init__(self):
        from .broker.dot_bundle_native_transport import BundleNativePlanningScope, BundleNativeMetadata
        from .studio import assessment_scope_sha256
        s, p = self.source, self.planning
        _need(type(s) is ApprovedSource and type(p) is BundleNativePlanningScope and
              type(self.metadata) is BundleNativeMetadata and type(self.approved_publisher_host) is str
              and urlsplit(s.locator).hostname == self.approved_publisher_host and urlsplit(s.locator).scheme == 'https'
              and bundle_normalization_sha256(ignored_members=self.ignored_members) == s.normalization_sha256
              and self.metadata.publisher.descriptor_sha256 == s.descriptor_sha256 and self.metadata.descriptor_sha256 == p.descriptor_sha256 and s.binding_sha256 == p.source_binding_sha256
              and p.planning_sha256 == self.expected_planning_sha256 and canonical_sha256(self.accepted_goal) == p.accepted_goal_sha256
              and self.accepted_goal == self.accepted_goal.strip() and p.approved_scope_sha256 == assessment_scope_sha256(self.accepted_goal,self.research_mode)
              and type(self.display_name) is str and 0 < len(self.display_name.strip()) <= 80 and self.display_name.isprintable())
        # model_copy(update=...) must not bypass documentary validation.
        m=BundleNativeMetadata.model_validate(self.metadata.model_dump(mode='json'))
        s.__post_init__(); p.__post_init__()
        pub=m.publisher
        members=(pub.fact.member,*(x.member for x in pub.lookups))
        validate_bundle_zip_names(fact_member=members[0],lookup_members=members[1:],ignored_members=self.ignored_members)
        aliases=self.member_aliases
        _need(type(aliases) is dict and set(aliases)==set(members)
              and all(type(v) is tuple and v and all(type(a) is str and a in s.aliases for a in v)
                      for v in aliases.values()))
        used=[a for v in aliases.values() for a in v]
        _need(len(set(used))==len(used))
        synthetic = tuple(v.startswith('synthetic:') for v in (s.family,s.edition,*s.aliases))
        _need(all(v is self.fixture_only for v in synthetic)
              and self.approved_publisher_host.endswith('.invalid') is self.fixture_only)
        if self.fixture_only:
            _need(type(self.fixture_bytes) is bytes and 0 < len(self.fixture_bytes) <= MAX_DATA_BYTES)


class BundleAdmissionRuntime:
    def __init__(self, private_root, registry, *, sources=(), initialize=False, enable_live_sources=False):
        _need(type(registry) is AssessmentHostRegistry and type(sources) is tuple and
              type(initialize) is bool and type(enable_live_sources) is bool)
        from .recovery_runtime_gate import require_legacy_unmarked
        if sources or initialize:
            require_legacy_unmarked(registry)
        self.private_root = _private(Path(private_root).absolute())
        self.registry = registry
        registry._verify_store_identities()
        self._cards = {}
        for original in sources:
            _need(type(original) is BundleApprovedSource)
            card = replace(original, metadata=original.metadata.model_copy(deep=True),member_aliases=dict(original.member_aliases))
            if card.fixture_only or enable_live_sources:
                self._cards[secrets.token_hex(32)] = card
        with registry._transaction(initialize) as db:
            if initialize:
                _need(not any(self.private_root.iterdir()))
                # Deliberately no IF NOT EXISTS: even the same approved setup
                # cannot reset/reinitialize an existing intent journal.
                db.execute('CREATE TABLE bundle15_location (private_root TEXT PRIMARY KEY)')
                db.execute('INSERT INTO bundle15_location VALUES (?)', (str(self.private_root),))
                db.execute('''CREATE TABLE bundle15_runs (id TEXT PRIMARY KEY, source TEXT NOT NULL,
                    authority TEXT NOT NULL, stage TEXT NOT NULL, calls INTEGER NOT NULL,
                    cancelled INTEGER NOT NULL, pid INTEGER NOT NULL, born REAL NOT NULL)''')
                db.execute('CREATE TABLE bundle15_development (project_id TEXT PRIMARY KEY, receipt_sha256 TEXT NOT NULL)')
                db.execute('CREATE TABLE bundle15_aliases (key TEXT PRIMARY KEY, id TEXT NOT NULL)')
            self._check_location(db)

    def _check_location(self,db):
        _need(db.execute('SELECT private_root FROM bundle15_location').fetchall()==[(str(_private(self.private_root)),)])

    @staticmethod
    def _keys(card):
        return native_intent_keys(card.source,bundle_publisher=card.metadata.publisher)

    def _available(self, card, db):
        return native_intent_available(self.registry,db,self._keys(card))

    def cards(self):
        with self.registry._transaction(False) as db:
            self._check_location(db)
            return [dict(handle=handle,name=c.display_name,message=c.accepted_goal,research_mode=c.research_mode,
                        fixture_only=c.fixture_only,model=c.planning.model,effort=c.planning.effort,
                        max_calls=c.planning.max_calls,max_seconds=c.planning.max_seconds,available=self._available(c,db))
                    for handle,c in self._cards.items()]

    def _rows(self, db, ident=None):
        self._check_location(db)
        if ident is not None: _need(type(ident) is str and _ID.fullmatch(ident))
        rows = db.execute('SELECT id,stage,calls,cancelled,pid,born FROM bundle15_runs'+
                    (' WHERE id=?' if ident is not None else ''), (ident,) if ident is not None else ()).fetchall()
        for key,stage,calls,cancel,pid,born in rows:
            if stage in ACTIVE:
                try: alive = psutil.Process(pid).create_time() == born
                except psutil.NoSuchProcess: alive = False
                if not alive:
                    # Journal only. Never reissue a plan/intake/score.
                    stage='failed'
                    db.execute("UPDATE bundle15_runs SET stage='failed' WHERE id=?", (key,))
            yield (key,stage,calls,bool(cancel))

    def active(self):
        with self.registry._transaction(True) as db:
            return any(r[1] in ACTIVE for r in self._rows(db))

    def status(self, ident):
        with self.registry._transaction(True) as db:
            (key,stage,calls,cancel), = self._rows(db,ident)
            reason = None
            # Old journals have no diagnostics. Read-only inspection must not
            # create a table or guess a reason for a previously spent source.
            if stage == "failed" and db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bundle15_failures'"
            ).fetchone():
                row = db.execute("SELECT reason FROM bundle15_failures WHERE id=?", (key,)).fetchone()
                reason = validated_intake_reason(row[0]) if row else None
        public = ('staging' if stage in ACTIVE[2:] else 'started' if stage=='completed' else stage)
        return dict(id=key,status=public,stage=stage,reason=reason,**({"reason_message":intake_reason_message(reason)} if reason else {}),calls_consumed=calls,
                    cancel_requested=cancel,project_id=key if public in ('started','reported') else None,
                    official_evaluation_authorized=False,provider_verified=False,usage_available=False)

    def cancel(self, ident):
        with self.registry._transaction(True) as db:
            (_,stage,_,_), = self._rows(db,ident)
            if stage in ACTIVE:
                db.execute('UPDATE bundle15_runs SET cancelled=1 WHERE id=?',(ident,))
        return self.status(ident)

    def _stage(self,ident,stage,calls=0,*,reason=None):
        _need(stage in (*ACTIVE,'completed','deferred','reported','failed','cancelled') and type(calls) is int and 0<=calls<=24)
        with self.registry._transaction(True) as db:
            self._check_location(db)
            cur=db.execute('UPDATE bundle15_runs SET stage=?, calls=max(calls,?) WHERE id=? AND stage NOT IN (?,?,?,?,?)',
                        (stage,calls,ident,'completed','deferred','reported','failed','cancelled'))
            _need(cur.rowcount==1)
            if reason is not None:
                _need(stage == "failed" and validated_intake_reason(reason) is not None)
                db.execute("CREATE TABLE IF NOT EXISTS bundle15_failures (id TEXT PRIMARY KEY, reason TEXT NOT NULL)")
                db.execute("INSERT INTO bundle15_failures VALUES (?,?)", (ident,reason))

    def begin(self,handle,*,name,message,research_mode,consent,storage):
        from .recovery_runtime_gate import require_legacy_unmarked
        require_legacy_unmarked(self.registry)
        from . import studio_lifecycle as life
        _need(type(handle) is str and type(name) is str and 0<len(name.strip())<=80 and consent is True)
        card=self._cards.get(handle)
        _need(card is not None and message==card.accepted_goal and research_mode==card.research_mode)
        ident=uuid4().hex
        with self.registry._transaction(True) as db:
            _need(not any(r[1] in ACTIVE for r in self._rows(db)) and self._available(card,db))
            db.execute('INSERT INTO bundle15_runs VALUES (?,?,?,\'planning\',0,0,?,?)',
                (ident,card.source.binding_sha256,card.expected_planning_sha256,os.getpid(),psutil.Process().create_time()))
            db.executemany('INSERT INTO bundle15_aliases VALUES (?,?)',((k,ident) for k in self._keys(card)))
        try:
            folder=Path(storage)/ident
            (self.private_root/ident).mkdir(mode=0o700)
            folder.mkdir(mode=0o700)
            life.save(folder/'meta.json',dict(id=ident,name=name.strip(),filename=card.display_name,created=time(),
                profile=dict(id=ident,filename=card.display_name,columns=[c.name for c in card.metadata.publisher.fact.descriptor.columns],
                             dates=[],ids=[],warnings=[]),
                message=message,research_mode=research_mode,assessment_mode=True,bundle_assessment=True,
                provider='dot-bundle-native-mailbox',execution_kind='trusted_bundle_assessment',
                model=card.planning.model,effort=card.planning.effort,max_calls=card.planning.max_calls,
                max_seconds=card.planning.max_seconds,final_capable=True))
            life.save(folder/'state.json',dict(status='running',messages=[],tokens=0,turn=0,offer=False))
            Thread(target=self._run,args=(ident,card,folder),daemon=True).start()
        except Exception:
            self._stage(ident,'failed')
            raise
        return self.status(ident)

    def _run(self,ident,card,folder):
        from . import studio_lifecycle as life
        relay=evaluator=None
        directory=self.private_root/ident
        def cancelled():
            with self.registry._transaction(False) as db:
                self._check_location(db)
                row=db.execute('SELECT cancelled FROM bundle15_runs WHERE id=?',(ident,)).fetchone()
                return row!=(0,)
        def stage(value):
            self._stage(ident,value,relay.calls_consumed)
        last='failed'
        reason=None
        try:
            from .broker.dot_bundle_native_transport import DotBundleNativeTransport,BundleNativeDeferred
            from .model_lab.app_bundle_actual_process import ActualBundleEvaluator
            from .bundle_actual_controller import ActualBundleController
            from .model_lab.declarative_bundle_actual_registry import register_bundle, claim_bundle
            relay=DotBundleNativeTransport(directory/'mailbox', scope=card.planning,
                expected_planning_sha256=card.expected_planning_sha256,source=card.source,
                metadata=card.metadata,
                accepted_goal=card.accepted_goal,research_mode=card.research_mode,cancelled=cancelled)
            binding=relay.run_planning()
            relay.check_live()
            stage('acquiring')
            evaluator=ActualBundleEvaluator(registry=self.registry,state_dir=directory/'evaluator',
                authority=relay,approved_publisher_host=card.approved_publisher_host,
                member_aliases=card.member_aliases,ignored_members=card.ignored_members,enable_actual=not card.fixture_only,test_transport=card.fixture_bytes)
            release=evaluator.acquire(binding=binding)
            relay.check_live()
            registration=register_bundle(self.registry,draft_id=ident,project_id=ident,receipt=release.source_receipt,
                planning_session=relay,expected_binding_sha256=binding.binding_sha256)
            claim=claim_bundle(self.registry,registration['handle'],draft_id=ident,project_id=ident,
                search_sha256=release.search_view.search_sha256,approved_scope_sha256=card.planning.approved_scope_sha256)
            evaluator.bind_claim(claim)
            result=ActualBundleController(relay=relay,evaluator=evaluator,binding=binding,release=release,
                                                on_stage=stage).run()
            summary=result.public_summary()
            if summary['status']=='completed':
                stage('publication')
                from .studio_bundle_publication import BundlePublication
                saved=BundlePublication(self).read(ident)
                _need(saved['final']==result.final_receipt and saved['model_bytes']==result.artifact)
                last='completed'
            else:
                _need(summary['status'] in ('deferred','reported') and result.artifact is None and result.final_receipt is None)
                last=summary['status']
                if last=='reported':
                    from .studio_bundle_publication import BundlePublication
                    BundlePublication(self).read_development(ident)
        except Exception as exc:
            # Do not expose exception text, paths, data or source/binding pins.
            # Post-commit recovery uses only the typed readback, never this marker.
            reason=public_intake_reason(exc)
            with suppress(Exception):
                if cancelled(): last='cancelled'
                elif isinstance(exc,BundleNativeDeferred): last='deferred'
        finally:
            if evaluator is not None:
                with suppress(Exception): evaluator.close()
            try:
                self._stage(ident,last,relay.calls_consumed if relay is not None else 0, reason=reason if last=='failed' else None)
            finally:
                life.save(folder/'state.json',dict(status='development_report_completed' if last=='reported' else 'completed' if last=='completed' else 'cancelled' if last=='cancelled' else 'failed',
                    messages=[],turn=0,tokens=0,offer=False))
