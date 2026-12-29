"""Explicit original Studio serving port for a trusted recovery supervisor.

No remote service, launch script, provider client, body or new store creation.
The launcher supplies the separately approved existing registry/card/epoch
and independent current head. The actual Studio ASGI app and exact native
runtime live in the serving process together; no fake publication runtime can
stand in for it. The HTTP surface is limited to native recovery operations.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import sqlite3
import stat
from threading import Lock
from urllib.parse import urlsplit

from .assessment_host import AssessmentHostRegistry
from .equivalence_admission_runtime import _private
from .native_loop_admission_runtime import ACTIVE,NativeLoopAdmissionRuntime,_frozen_card,_kind
from .recovery_epoch_guard import _digest,_id,_need
from .recovery_epoch_journal import RecoveryCheckpointJournal
from .recovery_checkpoint_mailbox import RecoveryCheckpointMailbox,_version
from .recovery_runtime_gate import NativeLoopRecoveryConfig,reviewed_card_sha256
from .studio_native_loop_publication import NativeLoopPublication

_MODES=("original","publication_only")
_ID_RE=r"[a-f0-9]{32}"
_HANDLE_RE=r"[a-f0-9]{64}"
_FACTORY=object()


def _canonical_private_dir(value):
    path=Path(value)
    _need(path.is_absolute() and path.resolve(strict=True)==path)
    return _private(path)


def _existing_registry(config,recovery,storage,arena):
    from .model_lab.app_evaluator_process import _open_registry
    _need(type(config) is dict and set(config)=={"registry_path","registry_id","ledgers"} and
          type(config["ledgers"]) is list and len(config["ledgers"])==3 and
          all(type(x) is dict and set(x)=={"path","store_id"} for x in config["ledgers"]))
    entries=[{"path":config["registry_path"],"store_id":config["registry_id"]},*config["ledgers"]]
    paths=[]; ids=[]
    for entry in entries:
        _need(type(entry["path"]) is str)
        p=Path(entry["path"])
        _need(p.is_absolute() and p.resolve(strict=True)==p and not p.is_relative_to(storage)
              and not p.is_relative_to(arena))
        _canonical_private_dir(p.parent)
        s=p.lstat()
        _need(stat.S_ISREG(s.st_mode) and s.st_uid==os.geteuid() and not (s.st_mode&0o077) and s.st_nlink==1)
        _need(not any(p.samefile(old) for old in paths))
        paths.append(p);ids.append(_id(entry["store_id"]))
    binding=recovery.binding
    _need(tuple(ids)==(binding.registry_id,binding.intake_id,binding.confirmation_id,binding.final_id))
    registry,*_=_open_registry(config,recovery_binding_sha256=recovery.expected_binding_sha256)
    _need(type(registry) is AssessmentHostRegistry)
    recovery.verify_local(registry)
    return registry


def _storage_projects(runtime,storage):
    """Prevent ordinary Studio recovery/reattachment or draft mutation.

    This host is dedicated to native marked assessments. A generic project or
    pending draft in the directory must be handled elsewhere, not silently
    reconciled by Studio's ordinary startup.
    """
    from .recovery_host_intake_review import _read_metadata
    from . import _llm_json
    with runtime.registry._transaction(False) as db:
        runtime._check_location(db)
        known={row[0] for row in db.execute("SELECT id FROM loop16_runs")}
        _need(not any(row[0] in ACTIVE for row in db.execute("SELECT stage FROM loop16_runs")),
              "Unresolved live/active native run. No implicit restart.")
    found=set()
    for child in storage.iterdir():
        if child.name==".drafts":
            _canonical_private_dir(child)
            _need(not any(child.iterdir()),"Dedicated recovery storage must not contain ordinary drafts.")
            continue
        _need(re.fullmatch(_ID_RE,child.name) is not None and child.name in known)
        folder=_canonical_private_dir(child)
        meta=_llm_json.loads(_read_metadata(folder,"meta.json",128*1024))
        _need(type(meta) is dict and meta.get("id")==child.name and meta.get("assessment_mode") is True
              and meta.get("native_loop_version")=="studio-native-research-loop.v2"
              and meta.get("execution_kind")=="trusted_native_loop_assessment"
              and meta.get("provider")=="dot-native-loop-mailbox")
        found.add(child.name)
    return found


class _RestrictedRecoverySurface:
    """Serve real Studio endpoints only; no generic provider/work/delete route."""
    def __init__(self,app,runtime,*,mode,project_id,source_pins):
        _need(mode=="original" and project_id is None)
        self._app=app;self._runtime=runtime
        self._source_pins=source_pins
        self._prediction_lock=Lock();self._prediction_dispatched=False

    def _original_project(self,ident):
        # Initial HTTP start returns before the native worker has opened its
        # private checkpoint mailbox. Match the already registered live run
        # and trusted card instead of accepting arbitrary stored project IDs.
        registry=self._runtime.registry
        try:
            with registry._transaction(False) as db:
                row=db.execute("SELECT source,authority,pid FROM loop16_runs WHERE id=?",(ident,)).fetchone()
                reviewed=db.execute("SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?",(ident,)).fetchone()
            return bool(self._runtime._used_pin and row is not None and reviewed is not None and
                        row[2]==os.getpid() and (row[0],row[1],reviewed[0]) in self._source_pins)
        except (OSError,ValueError,sqlite3.Error,TypeError):
            return False

    def _allow(self,method,path,query):
        if query:
            return False
        if method=="POST" and path=="/api/session":
            return True  # underlying Studio still checks origin/token/cookie
        match=re.fullmatch(fr"/api/projects/({_ID_RE})(?:/files/(report|markdown|template|development_report|development_markdown|{_ID_RE}))?",path)
        if method=="GET" and path=="/api/native-loop-sources":
            return True
        match_start=re.fullmatch(fr"/api/native-loop-sources/({_HANDLE_RE})/start",path)
        if method=="POST" and match_start:
            return match_start[1] in self._runtime._cards
        admission=re.fullmatch(fr"/api/native-loop-admissions/({_ID_RE})(/cancel)?",path)
        if admission:
            return ((method=="GET" and admission[2] is None) or
                    (method=="POST" and admission[2]=="/cancel")) and self._original_project(admission[1])
        if match and method=="GET":
            return self._original_project(match[1])
        predict=re.fullmatch(fr"/api/projects/({_ID_RE})/(predict|predict-bundle-fact)",path)
        if method=="POST" and predict and self._original_project(predict[1]):
            try:
                status=self._runtime.status(predict[1])
                _need(status["stage"]=="completed" and status["checkpoint_phase"]=="final_committed")
                endpoint="predict-bundle-fact" if status["source_kind"]=="bundle" else "predict"
                _need(predict[2]==endpoint)
                # Original host is only for the one verified new-input
                # observation. Lose an uncertain request rather than retry.
                with self._prediction_lock:
                    if self._prediction_dispatched:return False
                    self._prediction_dispatched=True
                return True
            except (ValueError,KeyError,OSError,sqlite3.Error):
                return False
        return False

    async def __call__(self,scope,receive,send):
        if scope["type"]=="lifespan":
            return await self._app(scope,receive,send)
        if scope["type"]=="http":
            method,path=scope.get("method"),scope.get("path")
            if type(path) is str and self._allow(method,path,scope.get("query_string")):
                return await self._app(scope,receive,send)
            from starlette.responses import JSONResponse
            return await JSONResponse({"detail":"This recovery host does not expose that operation."},status_code=403)(scope,receive,send)
        if scope["type"]=="websocket":
            await send({"type":"websocket.close","code":1008})


class RecoveryStudioHost:
    """Process-local actual Studio and its original admitted runtime."""
    __slots__=("app","runtime","publication","mode","project_id","storage","_pid","_owner","_app_pin")

    def __init__(self,app,runtime,*,mode,project_id,storage,_factory=None):
        from fastapi import FastAPI
        _need(type(self) is RecoveryStudioHost and _factory is _FACTORY and type(runtime) is NativeLoopAdmissionRuntime
              and ((mode=="original" and type(app) is _RestrictedRecoverySurface and app._runtime is runtime)
                   or (mode=="publication_only" and type(app) is FastAPI)))
        self.app,self.runtime,self.publication=app,runtime,NativeLoopPublication(runtime)
        self.mode,self.project_id,self.storage=mode,project_id,storage
        self._pid,self._owner,self._app_pin=os.getpid(),self,app

    def __reduce_ex__(self,protocol):
        raise TypeError("Live recovery serving host is not portable.")


def build_recovery_studio_host(*,registry_config,recovery,private_root,storage,sources,mode,origin,token,
                               project_id=None,enable_live_sources=False):
    """Construct the *original* ASGI Studio in this serving process.

    The trusted caller must provide a separately pinned current external head.
    This is deliberately not a CLI, HTTP admission service, connector client,
    epoch initializer, or restart attestation. No app starts without explicit
    existing marked identities and approved cards. Publication-only restarts
    expose only the original verified report, template and saved predictions.
    """
    try:
        _need(mode in _MODES and type(mode) is str and type(recovery) is NativeLoopRecoveryConfig and
              type(sources) is tuple and type(enable_live_sources) is bool and
              type(origin) is str and type(token) is str and re.fullmatch(r"[A-Za-z0-9_-]{32,128}",token) is not None)
        loc=urlsplit(origin)
        _need(loc.scheme=="http" and loc.hostname=="127.0.0.1" and loc.port is not None
              and 1<=loc.port<=65535 and origin==f"http://127.0.0.1:{loc.port}")
        # Use the exact checkout containing the immutable running source, not
        # another checkout picked by cwd or an injected HARNESS_PROJECT_ROOT.
        root=Path(__file__).resolve().parents[2]
        _need((root/"pyproject.toml").is_file() and (root/"web"/"public"/"index.html").is_file()
              and os.getenv("AUTOML_DESKTOP")!="1" and "OPENAI_API_KEY" not in os.environ and
              not os.path.lexists(root/".env.local") and not os.path.lexists(root/"var"/"studio"/"connection.json"),
              "Native-only serving requires a dedicated credential-free checkout.")
        arena=_canonical_private_dir(private_root)
        home=_canonical_private_dir(storage)
        _need(not arena.is_relative_to(home) and not home.is_relative_to(arena))
        registry=_existing_registry(registry_config,recovery,home,arena)
        cards=tuple(_frozen_card(c) for c in sources)
        pins=tuple(reviewed_card_sha256(c) for c in cards)
        if mode=="original":
            _need(project_id is None and cards and len(set(pins))==len(pins) and
                  set(pins)==set(recovery.reviewed_cards) and
                  all(c.base.fixture_only or enable_live_sources for c in cards))
            for card in cards:recovery.check_card(card)
        else:
            _id(project_id)
            _need(not cards and not recovery.reviewed_cards and not enable_live_sources and
                  recovery.journal.events and recovery.journal.events[-1].phase=="final_committed")
        # Never initialize, reset or create another epoch inside the serving
        # process. All original custody paths and IDs have been checked.
        runtime=NativeLoopAdmissionRuntime(arena,registry,sources=cards,initialize=False,
                               enable_live_sources=enable_live_sources,recovery=recovery)
        found=_storage_projects(runtime,home)
        if mode=="publication_only":_need(project_id in found)
        from .studio import create_app
        kwargs=dict(root=root,assessment_registry=registry,native_loop_admission=runtime)
        if mode=="original":
            # Only the original Studio needs an empty draft container.
            # Never do this in publication-only mode: its specialized app
            # registers no generic startup, provider or mutable operations.
            drafts=home/".drafts"
            if not os.path.lexists(drafts):drafts.mkdir(mode=0o700)
            _canonical_private_dir(drafts)
            _need(not any(drafts.iterdir()))
            app=create_app(home,origin,token,**kwargs)
            source_pins=frozenset((c.base.source.binding_sha256,c.expected_planning_sha256,p)
                                 for c,p in zip(cards,pins,strict=True))
            surface=_RestrictedRecoverySurface(app,runtime,mode=mode,project_id=project_id,source_pins=source_pins)
        else:
            surface=create_app(home,origin,token,recovery_publication_only_project=project_id,**kwargs)
        host=RecoveryStudioHost(surface,runtime,mode=mode,project_id=project_id,storage=home,_factory=_FACTORY)
        if mode=="publication_only":
            current_serving_snapshot(host,project_id=project_id,
                       source_binding_sha256=recovery.journal.events[-1].source_binding_sha256,
                       current_version=recovery.initial_version,current_journal=recovery.journal)
        return host
    except (ValueError,OSError,sqlite3.Error,TypeError,AttributeError,KeyError,IndexError,OverflowError,RecursionError):
        raise ValueError("recovery_studio_host_unverified") from None


@dataclass(frozen=True,slots=True,repr=False)
class ServingPublicationSnapshot:
    schema_version:str
    mode:str
    project_id:str
    source_binding_sha256:str
    current_version:int
    checkpoint_sha256:str
    epoch_binding_sha256:str
    registry_id:str
    intake_id:str
    confirmation_id:str
    final_id:str
    engine_sha256:str
    dependency_sha256:str
    final_receipt_sha256:str
    frozen_sha256:str
    synthetic:bool

    def __post_init__(self):
        _need(self.schema_version=="recovery-serving-publication.v1" and self.mode in _MODES and
              type(self.synthetic) is bool)
        _version(self.current_version)
        for key in ("project_id","registry_id","intake_id","confirmation_id","final_id"):
            _id(getattr(self,key))
        for key in self.__dataclass_fields__:
            if key.endswith("_sha256"):_digest(getattr(self,key))


def current_serving_snapshot(host,*,project_id,source_binding_sha256,current_version,current_journal):
    """Read the same original serving runtime's exact verified Final.

    A snapshot is not a restart proof: the separate process supervisor must
    observe actual old-process termination and new serving-process startup.
    Returns only identity/digest metadata; no model, rows, scores or outputs.
    """
    try:
        _need(type(host) is RecoveryStudioHost and host._owner is host and host._pid==os.getpid()
              and type(host.runtime) is NativeLoopAdmissionRuntime and type(host.publication) is NativeLoopPublication
              and host.publication.runtime is host.runtime and host.app is host._app_pin and
              _id(project_id)==project_id and type(current_journal) is RecoveryCheckpointJournal and
              _version(current_version)>=len(current_journal.events))
        source_pin=_digest(source_binding_sha256)
        rt=host.runtime;cfg=rt._recovery;registry=rt.registry
        _need(type(cfg) is NativeLoopRecoveryConfig)
        cfg.verify_local(registry)
        b=cfg.binding;j=current_journal
        _need(RecoveryCheckpointJournal.read(j.bytes)==j and j.schema_version=="recovery-checkpoint-journal.v2"
              and (j.epoch_id,j.history_manifest_sha256,j.store_identity_sha256)==(b.epoch_id,b.manifest_sha256,b.sha256)
              and (registry.store_id,*(ld.store_id for ld in registry._ledgers()))==
                    (b.registry_id,b.intake_id,b.confirmation_id,b.final_id))
        if host.mode=="original":
            gate=rt._gates.get(project_id)
            _need(type(gate) is RecoveryCheckpointMailbox and gate.expected_binding_sha256==b.sha256 and
                  gate.expected_source_binding_sha256==source_pin and gate.waiting_phase is None and not gate.blocked and
                  gate.current_version==current_version and gate.journal==j)
        else:
            _need(host.mode=="publication_only" and host.project_id==project_id and not rt._cards and not rt._gates and
                  not cfg.reviewed_cards and cfg.initial_version==current_version and cfg.journal==j and
                  cfg.expected_initial_checkpoint_sha256==j.sha256)
        with registry._transaction(False) as db:
            rt._check_location(db)
            row=db.execute("SELECT kind,source,stage,cancelled FROM loop16_runs WHERE id=?",(project_id,)).fetchone()
            _need(row is not None and row[1:]==(source_pin,"completed",0) and
                  not any(r[0] in ACTIVE for r in db.execute("SELECT stage FROM loop16_runs")))
        _need(project_id in _storage_projects(rt,host.storage))
        prior=j.events[-6:]
        _need(tuple(e.phase for e in prior)==("source","intake_committed","confirmation",
             "confirmation_committed","final","final_committed") and
             all(e.source_binding_sha256==source_pin for e in prior))
        saved=host.publication.read(project_id)
        from .model_lab import app_native_loop_process as proc
        _,plan,receipt,authority,mode=proc._claim_context(rt.private_root/project_id/"evaluator",registry,project_id,bundle=saved["bundle"])
        _need(saved["binding"]==plan and saved["source_receipt"]==receipt and
              receipt.source.binding_sha256==source_pin and prior[1].evidence_sha256==receipt.receipt_sha256 and
              prior[1].observed_content_sha256==tuple(sorted(receipt.content_digests)) and
              prior[3].evidence_sha256==saved["confirmation"].receipt_sha256 and
              prior[5].evidence_sha256==saved["final"].receipt_sha256==saved["receipt_sha256"] and
              saved["manifest"]["engine_sha256"]==b.engine_sha256)
        for phase,index in (("confirmation",2),("final",4)):
            measurement=saved[phase]
            grant={k:getattr(measurement,k) for k in proc.flat._GRANT_KEYS}
            _need(prior[index].evidence_sha256==proc.recovery_score_evidence(phase,receipt,saved["manifest"],grant,
                                                            authority,bundle=saved["bundle"]))
        return ServingPublicationSnapshot("recovery-serving-publication.v1",host.mode,project_id,source_pin,
                current_version,j.sha256,b.sha256,registry.store_id,b.intake_id,b.confirmation_id,b.final_id,
                b.engine_sha256,b.dependency_sha256,saved["final"].receipt_sha256,saved["final"].artifact_sha256,
                authority.fixture_only)
    except (ValueError,OSError,sqlite3.Error,TypeError,AttributeError,IndexError,KeyError,OverflowError,RecursionError):
        raise ValueError("recovery_serving_publication_unverified") from None


_CHECKPOINT_PHASES=("source","intake_committed","confirmation","confirmation_committed",
                    "final","final_committed","closed")


@dataclass(frozen=True,slots=True)
class PendingCheckpoint:
    """Only the original parked app phase; no path, evidence hash or grant."""
    project_id:str
    phase:str
    expected_version:int
    prior_checkpoint_sha256:str
    source_binding_sha256:str

    def __post_init__(self):
        _id(self.project_id)
        _need(type(self.phase) is str and self.phase in _CHECKPOINT_PHASES and
              0<=_version(self.expected_version)<(1<<53)-1)
        _digest(self.prior_checkpoint_sha256)
        _digest(self.source_binding_sha256)

    @classmethod
    def read(cls,obj):
        _need(type(obj) is dict and set(obj)==set(cls.__dataclass_fields__))
        return cls(**obj)


class RecoveryHostCheckpointPort:
    """Co-located, one-shot original-app checkpoint transaction driver.

    Bootstrap only from independently pinned, owner-approved checkpoint
    identity/current head and exact native creation result. Current private
    scope evidence is supplied by a separate trusted reviewer for *each*
    native current read. The caller can neither supply a path, role decision,
    spend hash, arbitrary request nor a permissive ACL callback.

    This object stays in the original serving process and transfers only the
    bounded relay's exact native operation/result frames. The port has no
    connector client, no completion/archive operation, no source/model body
    access, no retry or reconstruction of a lost transaction. An external
    scope digest must come from independently verified owner/ACL evidence;
    this class cannot establish such permission from a native Library result.
    """
    def __init__(self,host,*,pin,creation_result,staging_directory,expected_authorization_sha256,timeout_seconds=60):
        import math
        from ._artifact_io import json_bytes
        from .recovery_library_operator import PrivateLibraryPin,_success
        from .recovery_host_relay import _native_json_value,_NATIVE_LIMIT
        _need(type(host) is RecoveryStudioHost and host.mode=="original" and host._owner is host and
              host._pid==os.getpid() and host.app is host._app_pin and
              type(host.runtime) is NativeLoopAdmissionRuntime and type(pin) is PrivateLibraryPin)
        cfg=host.runtime._recovery
        _need(type(cfg) is NativeLoopRecoveryConfig and pin.directory_id=="personal-root:v1" and
              pin.version==cfg.initial_version and pin.checkpoint_sha256==cfg.expected_initial_checkpoint_sha256 and
              pin.version<(1<<53)-1 and not host.runtime._gates and not host.runtime._used_pin and
              type(timeout_seconds) in (int,float) and math.isfinite(timeout_seconds) and 0<timeout_seconds<=1800)
        cfg.verify_local(host.runtime.registry)
        # The current connector-scope proof is explicitly an invented fixture
        # review. An actual publisher/card cannot enter this bridge until a
        # separately authorized authoritative ACL route exists.
        from .recovery_epoch_journal import _fixture_only_source
        _need(host.runtime._cards and all(c.base.fixture_only is True for c in host.runtime._cards.values()))
        for card in host.runtime._cards.values():_fixture_only_source(card.base.source)
        stage=_canonical_private_dir(staging_directory)
        _need(stat.S_IMODE(stage.stat().st_mode)==0o700 and
              not any(stage.is_relative_to(path) or path.is_relative_to(stage)
                      for path in (host.storage,host.runtime.private_root)))
        details=_success(creation_result)
        _need(details.get("operation")=="create_library_file" and details.get("status")=="succeeded" and
              details.get("library_file_id")==pin.library_file_id and details.get("file_name")==pin.basename and
              details.get("directory_id")==pin.directory_id and type(details.get("current_version_number")) is int and
              details["current_version_number"]==0 and details.get("external_connectors_accessed") is False)
        _native_json_value(creation_result)
        creation=json_bytes(creation_result)
        _need(0<len(creation)<=_NATIVE_LIMIT)
        self._host=host
        self._staging=stage
        self._creation=creation
        self._authorization=_digest(expected_authorization_sha256)
        self._timeout=timeout_seconds
        self._pin=pin
        self._state="idle"
        self._relay=None
        self._active=None
        self._last=None
        self._review_ids=set()
        self._owner,self._pid=self,os.getpid()
        self._lock=Lock()

    def __reduce_ex__(self,protocol):
        raise TypeError("Original checkpoint transaction is not portable.")

    def _own(self):
        _need(type(self) is RecoveryHostCheckpointPort and self._owner is self and self._pid==os.getpid()
              and self._host._owner is self._host and self._host._pid==self._pid and
              self._host.app is self._host._app_pin and self._host.mode=="original")

    @property
    def pin(self):
        self._own()
        with self._lock:return self._pin

    @property
    def state(self):
        self._own()
        with self._lock:return self._state

    def _block(self):
        if self._relay is not None:self._relay.abort()
        self._relay=None
        self._active=None
        self._state="blocked"

    def abort(self):
        self._own()
        with self._lock:self._block()

    def _select(self):
        """Independently see the original live source and single parked gate."""
        from .recovery_checkpoint_mailbox import _path,_sibling
        rt=self._host.runtime
        cfg=rt._recovery
        gates=tuple(rt._gates.items())
        if not gates:
            _need(self._last is None and self._pin.version==cfg.initial_version and
                  self._pin.checkpoint_sha256==cfg.expected_initial_checkpoint_sha256)
            return None
        _need(len(gates)==1 and rt._used_pin)
        project_id,gate=gates[0]
        _id(project_id)
        project=_canonical_private_dir(rt.private_root/project_id)
        directory=_canonical_private_dir(project/"checkpoint")
        _need(type(gate) is RecoveryCheckpointMailbox and gate._directory==directory and
              gate.binding==cfg.binding and gate.manifest==cfg.manifest and
              gate.expected_binding_sha256==cfg.expected_binding_sha256 and
              gate.expected_store_identity_sha256==cfg.expected_store_identity_sha256 and not gate.blocked)
        phase=gate.waiting_phase
        version=gate.current_version
        # A successful external readback has been acknowledged, but the
        # original child may still be consuming that one ACK. Never redispatch
        # the prior phase or infer readiness while its cursor is advancing.
        if self._last is not None and phase==self._last.phase and project_id==self._last.project_id:
            _need(version in (self._last.expected_version,self._pin.version))
            return None
        _need(version==self._pin.version and gate.checkpoint_sha256==self._pin.checkpoint_sha256)
        if phase is None:return None
        _need(phase in _CHECKPOINT_PHASES)
        registry=rt.registry
        with registry._transaction(False) as db:
            rt._check_location(db)
            run=db.execute("SELECT kind,source,authority,stage,cancelled,pid FROM loop16_runs WHERE id=?",(project_id,)).fetchone()
            reviewed=db.execute("SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?",(project_id,)).fetchone()
            _need(run is not None and reviewed is not None and run[3] in ACTIVE and run[4:]==(0,os.getpid())
                  and run[1]==gate.expected_source_binding_sha256)
            (row,)=rt._rows(db,project_id,reconcile=False)
            _need(row[:3]==(project_id,run[0],run[3]) and row[4] is False)
            matches=[c for c in rt._cards.values() if (_kind(c),c.base.source.binding_sha256,c.expected_planning_sha256,
                      reviewed_card_sha256(c))==(*run[:3],reviewed[0])]
            _need(len(matches)==1)
            wrapper=_frozen_card(matches[0])
            _need(set(rt._keys(wrapper))=={r[0] for r in db.execute("SELECT key FROM loop16_aliases WHERE id=?",(project_id,))})
        # The pending operation derives only from original app owner/phase,
        # never from request contents. Waiting state appears a few instructions
        # before exclusive request publication; allow a harmless not-ready read.
        request=_path(directory,gate.binding.epoch_id,version)
        if not os.path.lexists(request):return None
        _need(request.is_file() and not request.is_symlink() and
              not any(os.path.lexists(_sibling(request,ext)) for ext in (".claim",".response.json",".abandoned")))
        pending=PendingCheckpoint(project_id,phase,version,gate.checkpoint_sha256,wrapper.base.source.binding_sha256)
        return pending,gate,wrapper,request

    def pending(self):
        """Read only. None means original app has not parked another phase."""
        self._own()
        with self._lock:
            _need(self._state=="idle")
            try:
                selected=self._select()
                return None if selected is None else selected[0]
            except BaseException as exc:
                self._block()
                if isinstance(exc,Exception):raise ValueError("native_host_checkpoint_port_blocked") from None
                raise

    def begin(self,pending,*,prior_current_read,native_metadata,scope_evidence):
        """Derive and dispatch one live-native CAS, or terminal refusal."""
        from ._llm_json import loads
        from ._artifact_io import json_bytes
        from .recovery_connector_adapter import PrivateCheckpointScopeEvidence
        from .recovery_host_relay import LibraryHostRelay,_native_json_value,_NATIVE_LIMIT
        from .recovery_library_operator import checked_current_read,prepare_library_checkpoint,ScoreReviewContext
        from .recovery_host_review import NativeHostReviewContext
        from .recovery_host_closed_review import NativeHostClosedReviewContext
        self._own()
        with self._lock:
            try:
                _need(self._state=="idle" and type(pending) is PendingCheckpoint
                      and type(scope_evidence) is PrivateCheckpointScopeEvidence)
                selected=self._select()
                _need(selected is not None and selected[0]==pending)
                _,gate,wrapper,request=selected
                rt=self._host.runtime;cfg=rt._recovery;source=wrapper.base.source
                from .recovery_epoch_journal import _fixture_only_source
                _need(wrapper.base.fixture_only is True and scope_evidence.evidence_kind=="invented_fixture")
                _fixture_only_source(source)
                _need(self._pin.version==pending.expected_version and
                      self._pin.checkpoint_sha256==pending.prior_checkpoint_sha256)
                # Store exact native JSON values, not selective field
                # reconstructions. Caller mutations cannot alter a review
                # between preparation and dispatch.
                def snapshot(value):
                    _need(type(value) is dict)
                    _native_json_value(value)
                    raw=json_bytes(value)
                    _need(0<len(raw)<=_NATIVE_LIMIT)
                    return loads(raw)
                native_read=snapshot(prior_current_read)
                metadata=snapshot(native_metadata)
                creation=loads(self._creation)
                prior=checked_current_read(native_read,self._pin)
                _need(RecoveryCheckpointJournal.read(prior.content)==gate.journal)
                _need(scope_evidence.review_id not in self._review_ids)
                _need(scope_evidence.verify(self._pin,prior,metadata,expected_authorization_sha256=self._authorization) is True)
                self._review_ids.add(scope_evidence.review_id)

                def current_scope(pin,content_file_id):
                    return (type(pin) is type(self._pin) and pin==self._pin and
                            content_file_id==prior.content_file_id and
                            scope_evidence.verify(pin,prior,metadata,expected_authorization_sha256=self._authorization) is True)

                score=None;native=None
                if pending.phase in ("confirmation","final"):
                    score=ScoreReviewContext(project_dir=request.parent.parent,registry=rt.registry,
                           project_id=pending.project_id,bundle=_kind(wrapper)=="bundle",source=source,phase=pending.phase)
                elif pending.phase=="closed":
                    native=NativeHostClosedReviewContext(rt,pending.project_id,wrapper)
                else:
                    native=NativeHostReviewContext(rt,pending.project_id,wrapper,pending.phase)

                def cancelled():
                    try:
                        return (rt._gates.get(pending.project_id) is not gate or gate.blocked or
                                gate.waiting_phase!=pending.phase or gate.current_version!=pending.expected_version or
                                gate.checkpoint_sha256!=pending.prior_checkpoint_sha256 or
                                (gate._cancel is not None and gate._cancel() is not False))
                    except (OSError,ValueError,TypeError,AttributeError,sqlite3.Error):
                        return True

                _need(cancelled() is False)
                op=prepare_library_checkpoint(request,staging_directory=self._staging,pin=self._pin,
                            prior_current_read=native_read,binding=cfg.binding,expected_binding_sha256=cfg.expected_binding_sha256,
                            manifest=cfg.manifest,reviewed_transition=None,creation_result=creation,
                            native_metadata=metadata,current_private_scope=current_scope,
                            score_review=score,native_host_review=native)
                self._active=(pending,request)
                self._relay=LibraryHostRelay(op,timeout_seconds=self._timeout,cancelled=cancelled)
                frame=self._relay.begin()
                self._state="replace"
                return frame
            except BaseException as exc:
                self._block()
                if isinstance(exc,Exception):raise ValueError("native_host_checkpoint_port_blocked") from None
                raise

    def accept_result(self,raw):
        """Return exact next frame or the verified next pin, never a bare ACK."""
        from .recovery_checkpoint_mailbox import _sibling
        from .recovery_library_operator import PrivateLibraryPin
        from .recovery_host_relay import HostRequest
        self._own()
        with self._lock:
            try:
                _need(self._state in ("replace","read") and self._relay is not None and self._active is not None)
                result=self._relay.accept_result(raw)
                if type(result) is bytes:
                    _need(self._state=="replace" and HostRequest.read(result).step=="read")
                    self._state="read"
                    return result
                pending,request=self._active
                path,pin=result
                old=self._pin
                _need(self._state=="read" and type(pin) is PrivateLibraryPin and path==_sibling(request,".response.json")
                      and pin.version==old.version+1 and
                      (pin.library_file_id,pin.basename,pin.directory_id)==
                          (old.library_file_id,old.basename,old.directory_id))
                # LibraryHostRelay.finish has checked the complete matching
                # current native bytes and published the exact durable ACK.
                # Only now may this process advance its retained head.
                self._pin,self._last=pin,pending
                self._active=self._relay=None
                self._state="idle"
                return pin
            except BaseException as exc:
                self._block()
                if isinstance(exc,Exception):raise ValueError("native_host_checkpoint_port_blocked") from None
                raise
