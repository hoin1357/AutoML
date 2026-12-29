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
