"""Approved single-source retrospective archive admission and Studio launch.

Only an explicitly enabled trusted publisher source or invented fixture card
can be used. A source's body is read once inside the evaluator, not Studio,
and the Search-only worker receives no confirmation or final observations.
The metadata intent and original deadline remain spent across restarts.
"""
from __future__ import annotations

from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
from threading import Event,Lock,Thread
from time import monotonic,time
from uuid import uuid4
from urllib.parse import urlsplit

from ._artifact_io import json_bytes,read_artifact_bytes,require_plain,sha256
from .admission_progress import archive_acquisition_journal_reason,public_admission_reason
from .assessment_host import AssessmentHostRegistry
from .contracts.common import canonical_sha256
from .broker.dot_archive_planning_transport import DotArchivePlanningTransport,MIN_POST_PLANNING_CALLS
from .model_lab.declarative_archive_plan import ArchivePublisherDescriptor,build_archive_admission_role_context
from .model_lab.declarative_archive_contracts import (
    ArchivePlanningAuthority,ArchiveHostAuthority,ArchiveScopeLock,register_archive,claim_archive,
)
from .model_lab.declarative_limits import MAX_DATA_BYTES,validate_csv_bounds
from .model_lab.declarative_source_intake import NormalizationPlan
from .source_intake_reservation import ApprovedSource

_ACTIVE=("planning","acquiring","staging")
_ID=re.compile(r"[a-f0-9]{32}\Z")
_HANDLE=re.compile(r"[a-f0-9]{64}\Z")
_MAX_ROLE_FILE=2_000_000

def _private_dir(path):
    info=require_plain(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_mode&0o077:
        raise ValueError("Require private archive admission storage.")
    return path


@dataclass(frozen=True, repr=False)
class ArchiveApprovedSource:
    """Host-held approved source card; only its safe display view reaches UI."""
    display_name: str
    source: ApprovedSource
    normalization: NormalizationPlan
    descriptor: ArchivePublisherDescriptor
    planning: ArchivePlanningAuthority
    accepted_goal: str
    research_mode: str
    approved_publisher_host: str
    fixture_bytes: bytes | None = None

    def __post_init__(self):
        from .studio import assessment_scope_sha256

        if (type(self.display_name) is not str or not self.display_name.strip()
                or len(self.display_name) > 80 or any(ord(c) < 32 for c in self.display_name)
                or type(self.source) is not ApprovedSource or type(self.normalization) is not NormalizationPlan
                or type(self.descriptor) is not ArchivePublisherDescriptor
                or type(self.planning) is not ArchivePlanningAuthority
                or type(self.accepted_goal) is not str or self.accepted_goal != self.accepted_goal.strip()
                or self.normalization.digest != self.source.normalization_sha256
                or self.descriptor.descriptor_sha256 != self.source.descriptor_sha256
                or self.planning.source_binding_sha256 != self.source.binding_sha256
                or self.planning.descriptor_sha256 != self.descriptor.descriptor_sha256
                or self.planning.accepted_goal_sha256 != canonical_sha256(self.accepted_goal)
                or self.planning.approved_scope_sha256 != assessment_scope_sha256(self.accepted_goal, self.research_mode)
                or type(self.approved_publisher_host) is not str
                or urlsplit(self.source.locator).hostname != self.approved_publisher_host
                or tuple(column.name for column in self.descriptor.columns) != self.normalization.columns):
            raise ValueError("Require exact reviewed archive source, normalization and approved scope.")
        markers = [x.startswith("synthetic:") for x in
                   (self.source.family, self.source.edition, *self.source.aliases)]
        if any(markers) and not all(markers):
            raise ValueError("Mixed synthetic and actual archive source identities.")
        if all(markers):
            if type(self.fixture_bytes) is not bytes or not 0 < len(self.fixture_bytes) <= MAX_DATA_BYTES:
                raise ValueError("Synthetic source requires privately supplied bounded fixture bytes.")
        elif self.fixture_bytes is not None:
            raise ValueError("Actual source cannot use supplied fixture bytes.")
        if self.planning.fixture_only is not self.fixture_only:
            raise ValueError("Archive source mode differs from the approved planning authority.")
        if self.planning.max_calls <= MIN_POST_PLANNING_CALLS:
            raise ValueError("Archive planning must preserve downstream role budget.")
        # Validate app-authored role construction before publishing a source
        # card, without sending a request or opening any source body.
        build_archive_admission_role_context(descriptor=self.descriptor, accepted_goal=self.accepted_goal)

    @property
    def source_keys(self):
        return self.source._keys()

    @property
    def fixture_only(self):
        return self.fixture_bytes is not None


@dataclass(frozen=True,repr=False)
class _PreparedArchive:
    id:str
    name:str
    descriptor:ArchivePublisherDescriptor
    planning:ArchivePlanningAuthority
    goal:str
    research_mode:str
    admission:object
    result:object
    relay_files:tuple[bytes,bytes,bytes]
    deadline_monotonic:float
    evaluator:object
    fixture_only:bool

class ArchiveAdmissionRuntime:
    """One live archive pre-admission at a time, with durable no-replay claims."""

    def __init__(self, private_root: Path, registry: AssessmentHostRegistry, *,
                 sources: tuple[ArchiveApprovedSource, ...], root=None,
                 initialize: bool = False, enable_live_sources: bool = False):
        if (type(registry) is not AssessmentHostRegistry or type(sources) is not tuple
                or any(type(card) is not ArchiveApprovedSource for card in sources)
                or type(initialize) is not bool or type(enable_live_sources) is not bool):
            raise ValueError("Require a trusted host and explicitly approved archive source cards.")
        from .recovery_runtime_gate import require_legacy_unmarked
        if sources or initialize:
            require_legacy_unmarked(registry)
        self.private_root = _private_dir(Path(private_root).absolute())
        self.registry, self.root = registry, None if root is None else Path(root)
        self._cards = {}
        for supplied in sources:
            # Snapshot mutable Pydantic descriptor values; callers cannot alter
            # a card after its independently bound setup.
            from dataclasses import replace
            card = replace(supplied, descriptor=ArchivePublisherDescriptor.model_validate(
                supplied.descriptor.model_dump(mode="json")))
            if not card.fixture_only and not enable_live_sources:
                continue
            self._cards[secrets.token_hex(32)] = card
        self._lock, self._workers = Lock(), {}
        self._path = self.private_root / "archive_admissions.sqlite"
        # A separate immutable pin lives alongside the existing trusted host
        # registry so deleting even the entire admission root cannot silently
        # reset a previously consumed metadata-only intent.
        host_ids = (self.registry.store_id, *(item.store_id for item in self.registry._ledgers()))
        self.registry._verify_store_identities()
        pin = _private_dir(self.registry.path.parent) / f"archive-admission-{self.registry.store_id}.pin.json"
        scope = {"schema_version":"archive-admission-journal-pin.v1",
                 "host_store_ids":list(host_ids), "private_root":str(self.private_root.resolve())}
        if initialize:
            if any(self.private_root.iterdir()):
                raise ValueError("Explicit archive initialization requires an empty dedicated private root.")
            pinned = {**scope, "journal_id":uuid4().hex}
            # Exclusive write before opening any admission ledger. A crash
            # after pinning but before initializing is spent, not recoverable
            # by reinitializing or guessing a missing identity.
            fd = os.open(pin, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
            with os.fdopen(fd,"wb") as stream:
                stream.write(json_bytes(pinned))
                stream.flush()
                os.fsync(stream.fileno())
            directory_fd = os.open(pin.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try: os.fsync(directory_fd)
            finally: os.close(directory_fd)
        else:
            from ._llm_json import loads
            details = require_plain(pin)
            if not stat.S_ISREG(details.st_mode) or details.st_mode & 0o077:
                raise ValueError("Invalid existing archive journal pin.")
            pinned = loads(read_artifact_bytes(pin, limit=16_384))
            if (type(pinned) is not dict or set(pinned) != {*scope,"journal_id"}
                    or {k:pinned[k] for k in scope} != scope
                    or type(pinned["journal_id"]) is not str or not _ID.fullmatch(pinned["journal_id"])):
                raise ValueError("Archive admission journal pin differs from the existing scope.")
        self._identity = (*host_ids, pinned["journal_id"], scope["private_root"])
        if initialize:
            fd = os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
            os.close(fd)
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE identity(version INTEGER PRIMARY KEY CHECK(version=1),
                    registry_id TEXT NOT NULL,intake_id TEXT NOT NULL,confirmation_id TEXT NOT NULL,final_id TEXT NOT NULL,
                    journal_id TEXT NOT NULL,private_root TEXT NOT NULL)""")
                db.execute("INSERT INTO identity VALUES (1,?,?,?,?,?,?)", self._identity)
                db.execute("""CREATE TABLE admissions(id TEXT PRIMARY KEY, source_binding TEXT NOT NULL,
                    authority TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL, reason TEXT,
                    calls INTEGER NOT NULL, cancelled INTEGER NOT NULL DEFAULT 0, owner_pid INTEGER NOT NULL,
                    owner_born REAL NOT NULL, created REAL NOT NULL)""")
                db.execute("""CREATE TABLE aliases(key TEXT PRIMARY KEY, admission_id TEXT NOT NULL
                    REFERENCES admissions(id))""")
        # A missing, incomplete or mismatched ledger is never initialized
        # during reopen, even with a missing directory or a new source card.
        with self._transaction(False):
            pass

    def _connect(self):
        info = require_plain(self._path)
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError("Require a private existing archive admission journal.")
        db = sqlite3.connect(self._path.as_uri() + "?mode=rw", uri=True, timeout=10)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
        except BaseException:
            db.close()
            raise
        return db

    @contextmanager
    def _transaction(self, write):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if db.execute("SELECT * FROM identity").fetchall() != [(1, *self._identity)]:
                raise ValueError("Archive admission journal differs from its pinned host.")
            yield db

    @staticmethod
    def _recover_stale(db):
        # A dead owner consumes its already reserved admission; there is no
        # automatic restart, source retrieval or role replay.
        import psutil
        for ident, pid, born in db.execute(
                "SELECT id,owner_pid,owner_born FROM admissions WHERE status IN ('planning','acquiring','staging')"):
            try:
                alive = psutil.Process(pid).create_time() == born
            except psutil.NoSuchProcess:
                alive = False
            except psutil.Error:
                alive = True  # unknown owner remains active, never take over
            if not alive:
                db.execute("UPDATE admissions SET status='failed',reason='interrupted' WHERE id=?", (ident,))

    @staticmethod
    def _keys_used(db, card):
        keys = tuple(sorted(card.source_keys))
        return db.execute(f"SELECT 1 FROM aliases WHERE key IN ({','.join('?' for _ in keys)})", keys).fetchone() is not None

    def _unattempted_source(self, card):
        # Early metadata-only prior-use checks; the evaluator repeats the
        # authoritative checks and reserves before its actual body access.
        self.registry._verify_store_identities()
        for ledger in self.registry._ledgers():
            with ledger._transaction(False) as db:
                if self._keys_used(db, card):
                    raise ValueError("Archive source lineage was already used.")

    def active(self):
        with self._transaction(True) as db:
            self._recover_stale(db)
            return db.execute("SELECT 1 FROM admissions WHERE status IN ('planning','acquiring','staging')").fetchone() is not None

    def cards(self):
        with self._transaction(True) as db:
            self._recover_stale(db)
            return [{"handle": handle, "name": card.display_name, "message": card.accepted_goal,
                     "research_mode": card.research_mode, "fixture_only": card.fixture_only,
                     "model": card.planning.model, "effort": card.planning.effort,
                     "max_calls": card.planning.max_calls, "max_seconds": card.planning.max_seconds,
                     "available": not self._keys_used(db, card)}
                    for handle, card in self._cards.items()]

    @staticmethod
    def _public(row):
        ident, status, reason, calls, cancelled = row
        return {"id": ident, "status": status, **public_admission_reason(status,reason,archive=True), "calls_consumed": calls,
                "cancel_requested": bool(cancelled), "project_id": ident if status == "started" else None,
                "provider_verified": False, "usage_available": False, "total_provider_tokens": None,
                "provider_cost": None, "official_evaluation_authorized": False}

    def status(self, ident):
        if type(ident) is not str or not _ID.fullmatch(ident):
            raise ValueError("Invalid archive admission identity.")
        with self._transaction(True) as db:
            self._recover_stale(db)
            row = db.execute("SELECT id,status,reason,calls,cancelled FROM admissions WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("Unknown archive admission.")
            return self._public(row)

    def managed(self, ident):
        if type(ident) is not str or not _ID.fullmatch(ident):
            return False
        with self._transaction(False) as db:
            return db.execute("SELECT 1 FROM admissions WHERE id=?", (ident,)).fetchone() is not None

    def cancel(self, ident):
        if type(ident) is not str or not _ID.fullmatch(ident):
            raise ValueError("Invalid archive admission identity.")
        with self._transaction(True) as db:
            self._recover_stale(db)
            row = db.execute("SELECT status FROM admissions WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("Unknown archive admission.")
            if row[0] in _ACTIVE:
                db.execute("UPDATE admissions SET cancelled=1 WHERE id=?", (ident,))
        with self._lock:
            event = self._workers.get(ident)
            if event is not None:
                event.set()
        return self.status(ident)

    def _transition(self, ident, stage, *, reason=None, calls=None):
        with self._transaction(True) as db:
            row = db.execute("SELECT status,calls FROM admissions WHERE id=?", (ident,)).fetchone()
            if row is None or row[0] not in _ACTIVE:
                raise ValueError("Archive admission already ended.")
            count = row[1] if calls is None else calls
            if type(count) is not int or not row[1] <= count <= 3:
                raise ValueError("Invalid archive planning call count.")
            db.execute("UPDATE admissions SET status=?,reason=?,calls=? WHERE id=?",
                       (stage, reason, count, ident))

    def begin(self, handle, *, name, message, research_mode, consent, stage_and_start):
        from .recovery_runtime_gate import require_legacy_unmarked
        require_legacy_unmarked(self.registry)
        """Called by the already authenticated Studio route under its start lock."""
        import psutil
        from .studio import assessment_scope_sha256

        if (type(handle) is not str or not _HANDLE.fullmatch(handle)
                or type(name) is not str or not name.strip() or len(name) > 80
                or type(message) is not str or type(research_mode) is not str or consent is not True
                or not callable(stage_and_start)):
            raise ValueError("Require explicit accepted archive source scope.")
        card = self._cards.get(handle)
        if (card is None or message.strip() != card.accepted_goal or research_mode != card.research_mode
                or assessment_scope_sha256(message, research_mode) != card.planning.approved_scope_sha256):
            raise ValueError("Archive source or scope is not approved.")
        self._unattempted_source(card)
        ident = uuid4().hex
        with self._transaction(True) as db:
            self._recover_stale(db)
            if (db.execute("SELECT 1 FROM admissions WHERE status IN ('planning','acquiring','staging')").fetchone()
                    or self._keys_used(db, card)):
                raise ValueError("Archive source already reserved or another admission is active.")
            db.execute("INSERT INTO admissions VALUES (?,?,?,?, 'planning',NULL,0,0,?,?,?)",
                       (ident, card.source.binding_sha256, card.planning.planning_authority_sha256,
                        name.strip(), os.getpid(), psutil.Process().create_time(), time()))
            db.executemany("INSERT INTO aliases VALUES (?,?)", ((key, ident) for key in sorted(card.source_keys)))
        # Fresh directory only after the durable reservation. Any exception
        # leaves the source admission spent, never eligible for another plan.
        event = Event()
        try:
            folder = self.private_root / ident
            folder.mkdir(mode=0o700)
            with self._lock:
                self._workers[ident] = event
            Thread(target=self._run, args=(ident, name.strip(), card, event, stage_and_start), daemon=True).start()
        except BaseException:
            with self._lock:
                self._workers.pop(ident, None)
            self._transition(ident, "failed", reason="planning_start_failed")
            raise ValueError("Archive admission could not start.") from None
        return self.status(ident)

    @staticmethod
    def _elapsed(planning, deadline):
        remaining = deadline - monotonic()
        if not math.isfinite(remaining) or remaining < 60:
            raise ValueError("Insufficient remaining same-run assessment wall-clock budget.")
        return planning.max_seconds - remaining

    def _run(self,ident,name,card,event,stage_and_start):
        from .model_lab.app_archive_evaluator_process import ArchiveAppEvaluatorProcess
        evaluator=None
        started=False
        phase="planning"
        calls=0
        relay=None

        def cancelled():
            if event.is_set():return True
            with self._transaction(False) as db:
                row=db.execute("SELECT cancelled FROM admissions WHERE id=?",(ident,)).fetchone()
                return row is None or bool(row[0])

        try:
            planning=card.planning
            directory=self.private_root/ident
            relay=DotArchivePlanningTransport(directory/"planning-mailbox",descriptor=card.descriptor,
                accepted_goal=card.accepted_goal,archive_planning_authority_sha256=planning.planning_authority_sha256,
                model=planning.model,reasoning_effort=planning.effort,max_calls=planning.max_calls,
                max_seconds=planning.max_seconds,max_response_bytes=min(planning.max_response_bytes,65536),
                reserve_seconds=60.,cancelled=cancelled)
            design=relay.run()
            calls=design.calls_consumed
            if cancelled() or design.status=="cancelled":
                self._transition(ident,"cancelled",reason="cancelled",calls=calls);return
            if not design.ready_for_admission_review:
                self._transition(ident,"deferred" if design.status=="deferred" else "failed",
                    reason=design.reason or design.status,calls=calls);return
            plan=design.evidence.proposal.plan
            attempt=design.attempts[-1]
            packet=_private_dir(directory/"planning-mailbox"/attempt.request_id)
            files=(read_artifact_bytes(packet/"request.json",limit=_MAX_ROLE_FILE),
                   read_artifact_bytes(packet/"response.json",limit=6*65536+4096),
                   read_artifact_bytes(packet/"diagnostic.json",limit=16384))
            if tuple(map(sha256,files))!=(attempt.request_file_sha256,attempt.response_file_sha256,
                                          attempt.diagnostic_file_sha256):
                raise ValueError("Archive metadata role evidence changed.")
            self._elapsed(planning,relay.deadline_monotonic)
            if cancelled():
                self._transition(ident,"cancelled",reason="cancelled",calls=calls);return
            phase="acquiring";self._transition(ident,phase,calls=calls)
            evaluator=ArchiveAppEvaluatorProcess(directory/"evaluator",self.registry,fixture_only=card.fixture_only)
            if cancelled():
                self._transition(ident,"cancelled",reason="cancelled",calls=calls);return
            acquire=evaluator.acquire_fixture if card.fixture_only else evaluator.acquire
            fixture_args={"fixture_bytes":card.fixture_bytes} if card.fixture_only else {}
            admitted=acquire(
                source=card.source,normalization=card.normalization,descriptor=card.descriptor,planning=planning,
                expected_planning_authority_sha256=planning.planning_authority_sha256,
                accepted_goal=card.accepted_goal,expected_plan_sha256=plan.plan_sha256,
                expected_role_evidence_sha256=design.evidence.role_evidence_sha256,
                previous_validation_error=design.evidence.receipt["previous_validation_error"],
                request_json=files[0],response_json=files[1],diagnostic_json=files[2],
                observed_admission_calls=calls,
                observed_admission_elapsed_seconds=self._elapsed(planning,relay.deadline_monotonic),
                planning_deadline_monotonic=relay.deadline_monotonic,
                approved_publisher_host=card.approved_publisher_host,**fixture_args)
            if cancelled():
                self._transition(ident,"cancelled",reason="cancelled",calls=calls);return
            # No whole development body is returned to this coordinator.
            try:
                receipt=admitted.dev_receipt
                if (receipt.plan_sha256!=plan.plan_sha256
                        or receipt.role_evidence_sha256!=design.evidence.role_evidence_sha256
                        or admitted.source_receipt.source!=card.source
                        or sha256(admitted.frozen_search_csv)!=receipt.frozen_search.csv_sha256
                        or validate_csv_bounds(admitted.frozen_search_csv)!=receipt.frozen_search.rows):
                    raise ValueError("Archive evaluator admitted a different Search population.")
            except Exception:
                # A release can fail after the original source receipt has
                # committed. Recheck ONLY the exact source/plan/evidence
                # metadata against the pinned ledger; never fetch, open, or
                # infer a committed evaluation from the returned payload.
                from .evaluator_failure import EvaluatorProcessFailure
                from .model_lab.declarative_archive_receipt import verify_archive_source_receipt
                ledger_status="unknown"
                with suppress(Exception):
                    original=admitted.source_receipt
                    proof=original.partition_receipt
                    if (original.source==card.source and proof.plan_sha256==plan.plan_sha256
                            and proof.descriptor_sha256==card.descriptor.descriptor_sha256
                            and proof.role_evidence_sha256==design.evidence.role_evidence_sha256
                            and verify_archive_source_receipt(original,intake_ledger=self.registry._ledgers()[0],
                                expected_receipt_sha256=original.receipt_sha256)==original.receipt_sha256):
                        ledger_status="committed"
                raise EvaluatorProcessFailure("acquire","archive_acquire_release_failed",ledger_status,False) from None
            phase="staging";self._transition(ident,phase,calls=calls)
            prepared=_PreparedArchive(ident,name,card.descriptor,planning,card.accepted_goal,card.research_mode,
                admitted,design,files,relay.deadline_monotonic,evaluator,card.fixture_only)
            if cancelled():
                self._transition(ident,"cancelled",reason="cancelled",calls=calls);return
            stage_and_start(prepared)
            started=True
            self._transition(ident,"started",calls=calls)
        except Exception as error:
            if relay is not None:
                calls=relay.run_spec()["max_calls"]-relay.remaining_calls
            with suppress(Exception):
                # A typed acquire failure identifies only the evaluator's
                # observed custody state. No inferred failure/score and no
                # replay, even when the source ledger is still unattempted.
                reason=archive_acquisition_journal_reason(error) if phase=="acquiring" else phase+"_failed"
                was_cancelled=cancelled()
                self._transition(ident,"cancelled" if was_cancelled else "failed",
                    reason="cancelled" if was_cancelled else reason,calls=calls)
        finally:
            if evaluator is not None and not started:
                with suppress(Exception):evaluator.close()
            with self._lock:self._workers.pop(ident,None)

    def _claim(self,prepared):
        if type(prepared) is not _PreparedArchive or self.status(prepared.id)["status"]!="staging":
            raise ValueError("Require the active already admitted archive.")
        if self.status(prepared.id)["cancel_requested"]:
            raise ValueError("Archive admission was cancelled.")
        evidence,planning=prepared.result.evidence,prepared.planning
        dev,final=prepared.admission.dev_receipt,prepared.admission.final_source_binding
        elapsed=self._elapsed(planning,prepared.deadline_monotonic)
        authority=ArchiveHostAuthority(draft_id=prepared.id,project_id=prepared.id,
            development_sha256=dev.development_sha256,approved_scope_sha256=planning.approved_scope_sha256,
            receipt=final,intake_store_id=self.registry._intake.store_id,
            confirmation_store_id=self.registry._confirmation.store_id,final_store_id=self.registry._final.store_id,
            planning=planning,scope_lock=ArchiveScopeLock.from_plan_descriptor(plan=evidence.proposal.plan,
                descriptor=prepared.descriptor),admission_calls=prepared.result.calls_consumed,
            admission_elapsed_seconds=elapsed,final_capable=True,fixture_only=prepared.fixture_only)
        request,response,diagnostic=prepared.relay_files
        registration=register_archive(self.registry,authority,expected_authority_sha256=authority.authority_sha256,
            expected_planning_authority_sha256=planning.planning_authority_sha256,descriptor=prepared.descriptor,
            accepted_goal=prepared.goal,previous_validation_error=evidence.receipt["previous_validation_error"],
            request_json=request,response_json=response,diagnostic_json=diagnostic,
            observed_admission_calls=prepared.result.calls_consumed,observed_admission_elapsed_seconds=elapsed)
        return claim_archive(self.registry,registration["handle"],draft_id=prepared.id,project_id=prepared.id,
            development_sha256=authority.development_sha256,approved_scope_sha256=authority.approved_scope_sha256)

    def stage_and_launch(self,storage,prepared,supervisor):
        """Trusted Studio callback; project contains metadata, never complete DEV."""
        import multiprocessing as mp
        from . import studio_lifecycle as lifecycle
        from .archive_studio_worker import archive_worker_child

        claim=self._claim(prepared)
        release=prepared.admission.search_release
        authority=claim.authority
        folder=Path(storage)/prepared.id
        generation=uuid4().hex
        folder.mkdir(mode=0o700)
        # Profile from committed Search-only scope, not from C/Final or
        # materializing full DEV into a standard Studio draft.
        profile={"id":prepared.id,"filename":"회고적 시계열 Search 자료.csv",
            "columns":[c.name for c in prepared.descriptor.columns],"rows":authority.dev_receipt.frozen_search.rows,
            "dates":[],"ids":[],"warnings":["회고적 자료 · Search 범위만 표시하며 실시간 예측 가능성을 검증하지 않습니다."]}
        meta={"id":prepared.id,"name":prepared.name,"filename":profile["filename"],"profile":profile,
            "message":prepared.goal,"created":time(),"resume_contract":lifecycle.resume_contract(),
            "research_mode":prepared.research_mode,"assessment_mode":True,"archive_assessment":True,
            "provider":"dot-archive-research-mailbox","execution_kind":"trusted_archive_assessment",
            "model":authority.planning.model,"effort":authority.planning.effort,
            "max_calls":authority.planning.max_calls,"max_seconds":authority.planning.max_seconds,
            "max_response_bytes":authority.planning.max_response_bytes,"final_capable":True,
            "fixture_only":prepared.fixture_only,"provider_verified":False,"usage_available":False,"official_evaluation_authorized":False}
        lifecycle.save(folder/"meta.json",meta)
        lifecycle.save(folder/"state.json",{"status":"running","messages":[],"tokens":0,"turn":0,"offer":False,
            "generation":generation,"usage_missing":True,"assessment_stage":"search"})
        client=None;process=None
        try:
            if self.status(prepared.id)["cancel_requested"] or monotonic()>=prepared.deadline_monotonic:
                raise ValueError("Archive launch cancelled or expired.")
            client=prepared.evaluator.bind_worker(claim)
            ctx=mp.get_context("spawn");released=ctx.Event()
            process=ctx.Process(target=archive_worker_child,args=(folder,claim,generation,release,client,
                prepared.deadline_monotonic,released))
            process.start()
            lifecycle.register(folder,process.pid,generation,assessment=True)
            released.set()
            # Studio's supervisor expects a wait method, not multiprocessing.join.
            from .studio_worker import _AssessmentProcess
            supervisor.watch(folder,_AssessmentProcess(process,released))
        except BaseException:
            if process is not None and process.pid is not None:
                with suppress(Exception):process.terminate();process.join()
            lifecycle.save(folder/"state.json",{"status":"failed","messages":[],"tokens":0,"turn":0,
                "offer":False,"generation":generation,"usage_missing":True,"assessment_stage":"bootstrap"})
            raise
        finally:
            if client is not None:
                with suppress(Exception):client.close()

    def publication_directory(self,project_id):
        if type(project_id) is not str or not _ID.fullmatch(project_id) or not self.managed(project_id):
            raise ValueError("Unknown archive project.")
        return _private_dir(self.private_root/project_id/"evaluator")
