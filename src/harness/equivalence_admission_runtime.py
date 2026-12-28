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
from .model_lab.declarative_source_intake import NormalizationPlan
from .model_lab.declarative_limits import MAX_DATA_BYTES
from .model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from .model_lab.declarative_equivalence_plan import EquivalenceDescriptor, validate_equivalence_descriptor

ACTIVE = ('planning','acquiring','consultation','ontology','search','freeze','confirmation','prefinal','final','publication')
_ID = re.compile(r'[0-9a-f]{32}\Z')


def _need(ok):
    if not ok:
        raise ValueError('Invalid approved equivalence admission.')


def _private(path):
    info = require_plain(path)
    _need(stat.S_ISDIR(info.st_mode) and not info.st_mode & 0o077
          and info.st_uid == os.geteuid() and path.resolve() == path)
    return path


@dataclass(frozen=True, repr=False)
class EquivalenceApprovedSource:
    display_name: str
    source: ApprovedSource
    normalization: NormalizationPlan
    publisher_descriptor: CombinedPublisherDescriptor
    descriptor: EquivalenceDescriptor
    planning: object
    expected_planning_sha256: str
    accepted_goal: str
    research_mode: str
    approved_publisher_host: str
    fixture_bytes: bytes | None = None

    @property
    def fixture_only(self):
        return self.fixture_bytes is not None

    def __post_init__(self):
        from .broker.dot_equivalence_transport import EquivalencePlanningScope
        from .studio import assessment_scope_sha256
        s, p = self.source, self.planning
        _need(type(s) is ApprovedSource and type(p) is EquivalencePlanningScope and
              type(self.normalization) is NormalizationPlan and type(self.publisher_descriptor) is CombinedPublisherDescriptor
              and type(self.descriptor) is EquivalenceDescriptor and type(self.approved_publisher_host) is str
              and urlsplit(s.locator).hostname == self.approved_publisher_host and urlsplit(s.locator).scheme == 'https'
              and self.normalization.digest == s.normalization_sha256
              and self.normalization.columns == tuple(c.name for c in self.publisher_descriptor.columns)
              and self.publisher_descriptor.descriptor_sha256 == s.descriptor_sha256 and s.binding_sha256 == p.source_binding_sha256
              and p.planning_sha256 == self.expected_planning_sha256 and canonical_sha256(self.accepted_goal) == p.accepted_goal_sha256
              and self.accepted_goal == self.accepted_goal.strip() and p.approved_scope_sha256 == assessment_scope_sha256(self.accepted_goal,self.research_mode)
              and type(self.display_name) is str and 0 < len(self.display_name.strip()) <= 80 and self.display_name.isprintable())
        validate_equivalence_descriptor(publisher_descriptor=self.publisher_descriptor, descriptor=self.descriptor,
            source_binding_sha256=s.binding_sha256, expected_descriptor_sha256=p.descriptor_sha256)
        synthetic = tuple(v.startswith('synthetic:') for v in (s.family,s.edition,*s.aliases))
        _need(all(v is self.fixture_only for v in synthetic)
              and self.approved_publisher_host.endswith('.invalid') is self.fixture_only)
        if self.fixture_only:
            _need(type(self.fixture_bytes) is bytes and 0 < len(self.fixture_bytes) <= MAX_DATA_BYTES)


class EquivalenceAdmissionRuntime:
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
            _need(type(original) is EquivalenceApprovedSource)
            card = replace(original, publisher_descriptor=original.publisher_descriptor.model_copy(deep=True),
                           descriptor=original.descriptor.model_copy(deep=True))
            if card.fixture_only or enable_live_sources:
                self._cards[secrets.token_hex(32)] = card
        with registry._transaction(initialize) as db:
            if initialize:
                _need(not any(self.private_root.iterdir()))
                # Deliberately no IF NOT EXISTS: even the same approved setup
                # cannot reset/reinitialize an existing intent journal.
                db.execute('CREATE TABLE eq13_location (private_root TEXT PRIMARY KEY)')
                db.execute('INSERT INTO eq13_location VALUES (?)', (str(self.private_root),))
                db.execute('''CREATE TABLE eq13_runs (id TEXT PRIMARY KEY, source TEXT NOT NULL,
                    authority TEXT NOT NULL, stage TEXT NOT NULL, calls INTEGER NOT NULL,
                    cancelled INTEGER NOT NULL, pid INTEGER NOT NULL, born REAL NOT NULL)''')
                db.execute('CREATE TABLE eq13_aliases (key TEXT PRIMARY KEY, id TEXT NOT NULL)')
            self._check_location(db)

    def _check_location(self,db):
        _need(db.execute('SELECT private_root FROM eq13_location').fetchall()==[(str(_private(self.private_root)),)])

    @staticmethod
    def _keys(card):
        return native_intent_keys(card.source)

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
        rows = db.execute('SELECT id,stage,calls,cancelled,pid,born FROM eq13_runs'+
                    (' WHERE id=?' if ident is not None else ''), (ident,) if ident is not None else ()).fetchall()
        for key,stage,calls,cancel,pid,born in rows:
            if stage in ACTIVE:
                try: alive = psutil.Process(pid).create_time() == born
                except psutil.NoSuchProcess: alive = False
                if not alive:
                    # Journal only. Never reissue a plan/intake/score.
                    stage='failed'
                    db.execute("UPDATE eq13_runs SET stage='failed' WHERE id=?", (key,))
            yield (key,stage,calls,bool(cancel))

    def active(self):
        with self.registry._transaction(True) as db:
            return any(r[1] in ACTIVE for r in self._rows(db))

    def status(self, ident):
        with self.registry._transaction(True) as db:
            (key,stage,calls,cancel), = self._rows(db,ident)
        public = ('staging' if stage in ACTIVE[2:] else 'started' if stage=='completed' else stage)
        return dict(id=key,status=public,stage=stage,reason=None,calls_consumed=calls,
                    cancel_requested=cancel,project_id=key if public=='started' else None,
                    official_evaluation_authorized=False,provider_verified=False,usage_available=False)

    def cancel(self, ident):
        with self.registry._transaction(True) as db:
            (_,stage,_,_), = self._rows(db,ident)
            if stage in ACTIVE:
                db.execute('UPDATE eq13_runs SET cancelled=1 WHERE id=?',(ident,))
        return self.status(ident)

    def _stage(self,ident,stage,calls=0):
        _need(stage in (*ACTIVE,'completed','deferred','reported','failed','cancelled') and type(calls) is int and 0<=calls<=24)
        with self.registry._transaction(True) as db:
            self._check_location(db)
            cur=db.execute('UPDATE eq13_runs SET stage=?, calls=max(calls,?) WHERE id=? AND stage NOT IN (?,?,?,?,?)',
                        (stage,calls,ident,'completed','deferred','reported','failed','cancelled'))
            _need(cur.rowcount==1)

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
            db.execute('INSERT INTO eq13_runs VALUES (?,?,?,\'planning\',0,0,?,?)',
                (ident,card.source.binding_sha256,card.expected_planning_sha256,os.getpid(),psutil.Process().create_time()))
            db.executemany('INSERT INTO eq13_aliases VALUES (?,?)',((k,ident) for k in self._keys(card)))
        try:
            folder=Path(storage)/ident
            (self.private_root/ident).mkdir(mode=0o700)
            folder.mkdir(mode=0o700)
            life.save(folder/'meta.json',dict(id=ident,name=name.strip(),filename=card.display_name,created=time(),
                profile=dict(id=ident,filename=card.display_name,columns=[c.name for c in card.publisher_descriptor.columns],
                             dates=[],ids=[],warnings=[]),
                message=message,research_mode=research_mode,assessment_mode=True,equivalence_assessment=True,
                provider='dot-equivalence-research-mailbox',execution_kind='trusted_equivalence_assessment',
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
                row=db.execute('SELECT cancelled FROM eq13_runs WHERE id=?',(ident,)).fetchone()
                return row!=(0,)
        def stage(value):
            self._stage(ident,value,relay.calls_consumed)
        last='failed'
        try:
            from .broker.dot_equivalence_transport import DotEquivalenceTransport
            from .model_lab.app_equivalence_actual_process import ActualEquivalenceEvaluator
            from .equivalence_actual_controller import ActualEquivalenceController
            from .model_lab.declarative_equivalence_registry import register_equivalence, claim_equivalence
            relay=DotEquivalenceTransport(directory/'mailbox', scope=card.planning,
                expected_planning_sha256=card.expected_planning_sha256,source=card.source,
                publisher_descriptor=card.publisher_descriptor,descriptor=card.descriptor,
                accepted_goal=card.accepted_goal,research_mode=card.research_mode,cancelled=cancelled)
            binding=relay.run_planning()
            relay.check_live()
            stage('acquiring')
            evaluator=ActualEquivalenceEvaluator(registry=self.registry,state_dir=directory/'evaluator',
                authority=relay,approved_publisher_host=card.approved_publisher_host,
                normalization=card.normalization,enable_actual=not card.fixture_only,test_transport=card.fixture_bytes)
            release=evaluator.acquire(binding=binding)
            relay.check_live()
            registration=register_equivalence(self.registry,draft_id=ident,project_id=ident,receipt=release.source_receipt,
                planning_session=relay,expected_binding_sha256=binding.binding_sha256)
            claim=claim_equivalence(self.registry,registration['handle'],draft_id=ident,project_id=ident,
                search_sha256=release.search_view.search_sha256,approved_scope_sha256=card.planning.approved_scope_sha256)
            evaluator.bind_claim(claim)
            result=ActualEquivalenceController(relay=relay,evaluator=evaluator,binding=binding,release=release,
                                                on_stage=stage).run()
            summary=result.public_summary()
            if summary['status']=='completed':
                stage('publication')
                from .studio_equivalence_publication import EquivalencePublication
                saved=EquivalencePublication(self).read(ident)
                _need(saved['final']==result.final_receipt and saved['model_bytes']==result.artifact)
                last='completed'
            else:
                _need(summary['status'] in ('deferred','reported') and result.artifact is None and result.final_receipt is None)
                last=summary['status']
        except Exception as exc:
            # Do not expose exception text, paths, data or source/binding pins.
            # Post-commit recovery uses only the typed readback, never this marker.
            with suppress(Exception):
                if cancelled(): last='cancelled'
                elif getattr(exc,'code',None)=='equivalence_native_deferred': last='deferred'
        finally:
            if evaluator is not None:
                with suppress(Exception): evaluator.close()
            try:
                self._stage(ident,last,relay.calls_consumed if relay is not None else 0)
            finally:
                life.save(folder/'state.json',dict(status='completed' if last=='completed' else 'cancelled' if last=='cancelled' else 'failed',
                    messages=[],turn=0,tokens=0,offer=False))
