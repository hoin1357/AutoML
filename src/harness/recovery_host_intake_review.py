"""Trusted operator reconstruction of the native source and intake transitions.

Inputs are the independent launcher/card, original marked registry/project and
current external journal. Neither request contents nor proposed evidence is an
input. No role call, acquisition, source body read, population, score, reserve,
journal write or other external I/O is performed here.
"""
from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import stat

from . import _llm_json
from .assessment_host import AssessmentHostRegistry
from .equivalence_admission_runtime import _private
from .native_loop_admission_runtime import (
    VERSION, _frozen_card, _kind,
)
from .native_admission_intent import native_intent_keys
from .recovery_epoch_guard import RecoveryEpochBinding, RecoveryEpochManifest, _digest, _id, _need
from .recovery_epoch_journal import RecoveryCheckpointJournal
from .recovery_checkpoint_mailbox import _version
from .recovery_library_operator import ReviewedTransition
from .recovery_runtime_gate import (
    _local, _journal, _fresh, _source_keys, _declared_content,
    _require_documentary_aliases, _require_flat_promise,
    reviewed_card_sha256, reviewed_source_intent_sha256, runtime_build_pins,
)


def _read_metadata(directory, name, limit):
    from .equivalence_actual_audit import _fd
    from .model_lab.app_equivalence_fixture_process import _open_private_dir
    # Disallow symlink paths, substituted linked evidence and changing files.
    with _fd(_open_private_dir(str(directory))) as fd:
        with os.fdopen(os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd),"rb") as stream:
            before=os.fstat(stream.fileno())
            _need(stat.S_ISREG(before.st_mode) and before.st_uid==os.geteuid() and
                  stat.S_IMODE(before.st_mode) in (0o600,0o400) and before.st_nlink==1 and
                  0<before.st_size<=limit)
            raw=stream.read(limit+1)
            after=os.fstat(stream.fileno())
            _need(len(raw)==before.st_size==after.st_size and after.st_nlink==1 and
                  before.st_mtime_ns==after.st_mtime_ns and before.st_ctime_ns==after.st_ctime_ns)
    return raw


def _fresh_local_source(registry, project_id, keys):
    """Recheck alias/content freshness without making a local reservation."""
    slots=",".join("?" for _ in keys)
    with registry._transaction(False) as db:
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("eq13_aliases","bundle15_aliases"):
            if table in tables:
                _need(not db.execute(f"SELECT 1 FROM {table} WHERE key IN ({slots})",tuple(keys)).fetchone())
        _need(not db.execute(f"SELECT 1 FROM loop16_aliases WHERE id<>? AND key IN ({slots})",
                             (project_id,*keys)).fetchone())
        _need(not db.execute("SELECT 1 FROM authorities WHERE project_id=? OR draft_id=?",
                             (project_id,project_id)).fetchone())
    promised=tuple(k[len("content:"):] for k in keys if k.startswith("content:"))
    for ledger in registry._ledgers():
        with ledger._transaction(False) as db:
            _need(not db.execute(f"SELECT 1 FROM aliases WHERE key IN ({slots})",tuple(keys)).fetchone())
            if ledger is registry._intake and promised:
                where=",".join("?" for _ in promised)
                _need(not db.execute(f"SELECT 1 FROM content WHERE digest IN ({where})",promised).fetchone())


def _intake_review(root,registry,wrapper,*,bundle):
    from .broker import dot_native_loop_transport as relay
    from .equivalence_actual_audit import _turns
    from .model_lab import app_native_loop_process as proc
    from .model_lab.declarative_bundle_actual_custody import (
        BundleIntakeBinding, bundle_source_receipt_from_json,
        verify_bundle_planning_lineage, verify_bundle_receipt,
    )
    from .model_lab.declarative_equivalence_custody import (
        EquivalenceIntakeBinding, equivalence_source_receipt_from_json,
    )

    card=wrapper.base
    path=_private(root/"evaluator")
    # At this exact boundary the source is committed, but Search remains
    # sealed in its child. No claim, artifact or score exists yet.
    _need(not any(os.path.lexists(path/name) for name in
                  ("admission_claim.json","artifact.json","confirmation.json","final.json",
                   "score-confirmation.review.json","score-final.review.json")))
    raw=_read_metadata(path,"planning.json",proc.flat._CONFIG_LIMIT)
    # The binding pin is embedded in this app-owned canonical evidence, not
    # the checkpoint request; loader recomputes it from every original wire.
    plan=proc._loader(bundle)(raw,expected_binding_sha256=_llm_json.loads(raw)["binding_sha256"],
                              source=card.source)
    _need(plan.scope==wrapper.planning and plan.scope.planning_sha256==wrapper.expected_planning_sha256
          and plan.accepted_goal==card.accepted_goal and plan.research_mode==card.research_mode)
    stages=(("join",) if bundle else ())+("outer","inner")
    turn_type=relay.NativeBundleLoopTurn if bundle else relay.NativeEquivalenceLoopTurn
    turns=_turns(root/"mailbox",plan,turn_type=turn_type,stages=stages)
    _need(all(turns[s]==getattr(plan,s+"_wire") for s in stages))
    receipt_bytes=_read_metadata(path,"source_receipt.json",proc.flat._RECEIPT_LIMIT)
    if bundle:
        _need(plan.metadata==card.metadata)
        r=bundle_source_receipt_from_json(receipt_bytes)
        _need(r.source==card.source and r.binding==BundleIntakeBinding.from_planning(
              card.source,plan,member_aliases=card.member_aliases,ignored_members=card.ignored_members))
        verify_bundle_planning_lineage(r,card.source,plan)
        _need(verify_bundle_receipt(registry._intake,r)==r.receipt_sha256)
    else:
        _need(plan.publisher_descriptor==card.publisher_descriptor and plan.descriptor==card.descriptor)
        r=equivalence_source_receipt_from_json(receipt_bytes)
        _need(r.source==card.source and r.binding==EquivalenceIntakeBinding.from_planning(card.source,plan)
              and registry._intake.verify_equivalence_receipt(r)==r.receipt_sha256)
        promised=card.normalization.expected_raw_sha256
        _need(promised is None or r.raw_sha256==promised)
    return r.receipt_sha256,tuple(sorted(r.content_digests))


def read_native_host_intake_review(*,project_dir,registry,project_id,wrapper,phase,binding,
                                   expected_binding_sha256,manifest,expected_store_identity_sha256,
                                   current_version,current_journal):
    """Pure independent source/intake review for the exact currently parked app.

    The trusted host chooses the approved card, project and phase and obtains
    the current external head separately. It must recheck its live original
    app/phase again before dispatch. A stand-alone digest is not a permit.
    """
    try:
        root=_private(Path(project_dir).absolute())
        _need(root.name==_id(project_id) and type(registry) is AssessmentHostRegistry and
              type(phase) is str and phase in ("source","intake_committed") and
              type(binding) is RecoveryEpochBinding and type(manifest) is RecoveryEpochManifest and
              type(current_journal) is RecoveryCheckpointJournal and
              _version(current_version)>=len(current_journal.events) and
              binding.sha256==_digest(expected_binding_sha256)==_digest(expected_store_identity_sha256))
        _journal(current_journal,binding,expected_store_identity_sha256)
        _need(RecoveryCheckpointJournal.read(current_journal.bytes)==current_journal)
        _local(registry,manifest,binding,binding.manifest_sha256,expected_binding_sha256)
        _need(runtime_build_pins()==(binding.engine_sha256,binding.dependency_sha256))
        wrapper=_frozen_card(wrapper)
        card=wrapper.base
        bundle=_kind(wrapper)=="bundle"
        publisher=card.metadata.publisher if bundle else None
        source=card.source
        manifest.require_new_source(source,expected_manifest_sha256=binding.manifest_sha256)
        _require_documentary_aliases(source,publisher)
        if not bundle:_require_flat_promise(source,card.normalization)
        promised=_declared_content(source,publisher)
        manifest.require_new_content(promised,expected_manifest_sha256=binding.manifest_sha256)
        keys=tuple(sorted(set(native_intent_keys(source,bundle_publisher=publisher))|_source_keys(source)|
                          {"content:"+h for h in promised}))
        stage,calls=("planning",0) if phase=="source" else ("acquiring",3 if bundle else 2)
        _private(root/"checkpoint")
        mailbox=_private(root/"mailbox")
        with registry._transaction(False) as db:
            _need(db.execute("SELECT version,private_root FROM loop16_location").fetchall()==
                  [(VERSION,str(_private(root.parent)))] and
                  db.execute("SELECT recovery_binding_sha256 FROM identity").fetchall()==[(expected_binding_sha256,)] and
                  db.execute("SELECT kind,source,authority,stage,calls,cancelled FROM loop16_runs WHERE id=?",
                             (project_id,)).fetchone()==
                  (_kind(wrapper),source.binding_sha256,wrapper.expected_planning_sha256,stage,calls,0) and
                  db.execute("SELECT card_sha256 FROM loop17_reviewed WHERE project_id=?",(project_id,)).fetchone()==
                  (reviewed_card_sha256(wrapper),) and
                  keys==tuple(sorted(r[0] for r in db.execute("SELECT key FROM loop16_aliases WHERE id=?",(project_id,)))))
            _need(not db.execute("SELECT 1 FROM authorities WHERE project_id=? OR draft_id=?", (project_id,project_id)).fetchone())
        intent=reviewed_source_intent_sha256(project_id,wrapper)
        if phase=="source":
            _fresh(current_journal,source,promised)
            _need(not os.listdir(mailbox) and not os.path.lexists(root/"evaluator"))
            _fresh_local_source(registry,project_id,keys)
            evidence,observed=intent,()
        else:
            old=current_journal.events[-1]
            _need((old.family,old.source_binding_sha256,old.phase,old.evidence_sha256,old.source_identity_keys)==
                  (source.family,source.binding_sha256,"source",intent,tuple(sorted(_source_keys(source)))))
            evidence,observed=_intake_review(root,registry,wrapper,bundle=bundle)
        # Check exact allowable append against authoritative prior bytes and
        # exclusion manifest. Never read a proposed/requested transition here.
        next_journal=current_journal.next(manifest=manifest,source=source,phase=phase,
                                     evidence_sha256=evidence,observed_content_sha256=observed)
        reviewed=ReviewedTransition(source.binding_sha256,phase,evidence,observed)
        reviewed.verify(next_journal.events[-1])
        return reviewed
    except (ValueError,OSError,sqlite3.Error,TypeError,AttributeError,IndexError,KeyError,OverflowError,RecursionError):
        raise ValueError("native_host_intake_review_unverified") from None
