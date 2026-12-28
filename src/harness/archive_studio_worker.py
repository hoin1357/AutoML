"""Spawned single-source retrospective archive research worker.

Consumes only the evaluator-released Search folds and frozen Search union.
The isolated evaluator independently scores Confirmation and Final against
one numeric frozen artifact, never returning row-level held evidence.
"""
from __future__ import annotations

import math
from pathlib import Path
from time import monotonic,time

from ._artifact_io import read_json
from .broker.dot_archive_research_transport import DotArchiveResearchTransport
from .model_lab.declarative_archive_contracts import (
    ArchiveClaimedHost,ArchiveFrozenTrainingBinding,ArchiveFinalBinding,
    verify_archive_manifest,verify_archive_confirmation_receipt,verify_archive_final_receipt,
)
from .model_lab.declarative_archive_numeric import ArchiveSearchRelease
from .model_lab.declarative_archive_frozen import fit_archive_frozen,freeze_archive_baseline
from . import studio_lifecycle as lifecycle
from .archive_progress import archive_freeze_failure_reason


def _training_binding(measurement,research,kind):
    fields=("source_sha256","training_sha256","training_membership_sha256","training_rows","plan_sha256",
        "descriptor_sha256","role_evidence_sha256","dev_receipt_sha256","authority_sha256","method_sha256",
        "engine_sha256","experiment_sha256","measurement_sha256")
    return ArchiveFrozenTrainingBinding(**{name:getattr(measurement,name) for name in fields},
        search_evidence_sha256=research.search_evidence_sha256,
        freeze_choice_sha256=research.freeze_choice.choice_sha256,
        candidate_id=research.selected_model.selection_id,
        baseline_id=research.selected_baseline.selection_id if research.selected_baseline is not None else None,
        artifact_kind=kind,study_mode="retrospective_same_period_archive")


def run_archive_studio_worker(project,claim,generation,release,evaluator,deadline_monotonic):
    from .studio import assessment_scope_sha256
    from .model_lab.declarative_archive_research import run_archive_research,run_archive_prefinal_choice,MAX_ARCHIVE_SEARCH_TURNS
    from .model_lab.app_archive_evaluator_process import ArchiveEvaluatorWorkerClient

    project=Path(project)
    lifecycle.check_worker(project,generation)
    meta,state=read_json(project/"meta.json"),read_json(project/"state.json")
    transport=None
    stage="bootstrap"

    def cancelled():return (project/"cancel").exists()
    def publish(phase,status="running",reason=None,*,assessment_status=None):
        nonlocal stage
        stage=phase
        state.update(status=status,assessment_stage=stage,assessment_reason=reason,assessment_status=assessment_status if assessment_status is not None else status,
            usage_missing=True,total_tokens=None,provider_cost=None)
        if transport is not None:
            state.update(llm_calls=claim.authority.admission_calls+transport.calls_consumed,
                unknown_usage_calls=claim.authority.admission_calls+transport.calls_consumed)
        lifecycle.save(project/"state.json",state)

    def check():
        if cancelled():raise ValueError("Archive research cancelled.")
        if monotonic()>=deadline_monotonic:raise ValueError("Archive research deadline exhausted.")

    try:
        if (type(claim) is not ArchiveClaimedHost or type(release) is not ArchiveSearchRelease
                or type(evaluator) is not ArchiveEvaluatorWorkerClient
                or meta.get("fixture_only") is not claim.authority.fixture_only
                or claim.authority.project_id!=project.name or claim.authority.draft_id!=project.name
                or meta.get("id")!=project.name or meta.get("archive_assessment") is not True
                or meta.get("assessment_mode") is not True or state.get("generation")!=generation
                or state.get("status")!="running" or release.dev_receipt!=claim.authority.dev_receipt
                or type(deadline_monotonic) not in (int,float) or not math.isfinite(deadline_monotonic)
                or not 0<deadline_monotonic-monotonic()<=claim.authority.max_seconds
                or meta.get("provider")!="dot-archive-research-mailbox"
                or assessment_scope_sha256(meta["message"],meta["research_mode"])!=claim.authority.approved_scope_sha256
                or (project/"input.csv").exists() or (project/"dot-archive-research-mailbox").exists()):
            raise ValueError("Archive worker differs from exact admitted fixture and live deadline.")
        claim.verify_source()  # committed receipt metadata only
        authority=claim.authority
        plan,descriptor=authority.scope_lock.plan,authority.scope_lock.descriptor
        check()
        transport=DotArchiveResearchTransport(project/"dot-archive-research-mailbox",
            archive_research_authority_sha256=claim.authority_sha256,model=authority.model,reasoning_effort=authority.effort,
            max_calls=authority.max_calls,max_seconds=authority.max_seconds,
            max_response_bytes=min(authority.max_response_bytes,65536),deadline_monotonic=deadline_monotonic,
            cancelled=cancelled)
        state.update(started=time(),provider_verified=False,usage_missing=True,known_provider_tokens=0)
        publish("search")
        research=run_archive_research(transport,plan=plan,descriptor=descriptor,search_release=release,
            accepted_goal=meta["message"],expected_plan_sha256=plan.plan_sha256,
            expected_receipt_sha256=authority.dev_receipt.receipt_sha256,
            expected_research_authority_sha256=claim.authority_sha256,
            max_search_turns=min(authority.max_calls,MAX_ARCHIVE_SEARCH_TURNS),fixture_only=authority.fixture_only)
        check()
        if (research.status!="freeze_selected" or research.selected_model is None
                or research.freeze_choice is None
                or research.freeze_choice.decision["action"]!="freeze_for_confirmation"):
            if research.status in ("freeze_invalid","freeze_selected"):
                publish("freeze","failed",archive_freeze_failure_reason(research,transport),assessment_status="freeze_invalid")
            else:
                publish("search","failed",research.status)
            return 1
        publish("freeze")
        model_binding=_training_binding(research.selected_model,research,"candidate")
        model_bytes=fit_archive_frozen(release,plan,research.method,research.selected_model,model_binding)
        baseline_binding=baseline_bytes=None
        if research.selected_baseline is not None:
            baseline_binding=_training_binding(research.selected_baseline,research,"baseline")
            baseline_bytes=freeze_archive_baseline(release,plan,research.method,research.selected_baseline,baseline_binding)
        check()
        publish("confirmation")
        if research.consultation_evidence is None or research.ontology_evidence is None:
            raise ValueError("Archive scope confirmations absent.")
        consultation,ontology=research.consultation_evidence,research.ontology_evidence
        manifest,confirmation=evaluator.confirm(claim,method=research.method,model_bytes=model_bytes,
            consultation_relay=consultation.relay,ontology_relay=ontology.relay,
            consultation_attempt_ordinal=consultation.receipt["scope_lock_attempt_ordinal"],
            consultation_previous_validation_error=consultation.receipt["previous_validation_error"],
            ontology_attempt_ordinal=ontology.receipt["scope_lock_attempt_ordinal"],
            ontology_previous_validation_error=ontology.receipt["previous_validation_error"],
            model_binding=model_binding,baseline_bytes=baseline_bytes,baseline_binding=baseline_binding,
            baseline_rule_id=research.method.comparison_rule_id)
        verify_archive_manifest(manifest,authority=authority,method=research.method,
            expected_manifest_sha256=manifest.digest(),model_bytes=model_bytes,baseline_bytes=baseline_bytes)
        verify_archive_confirmation_receipt(confirmation,manifest=manifest,method=research.method,
            confirmation_ledger=claim.confirmation_ledger,expected_receipt_sha256=confirmation.receipt_sha256)
        check()
        publish("prefinal")
        choice=run_archive_prefinal_choice(transport,plan=plan,method=research.method,manifest=manifest,
            confirmation=confirmation,expected_manifest_sha256=manifest.digest(),
            expected_confirmation_receipt_sha256=confirmation.receipt_sha256,
            expected_research_authority_sha256=claim.authority_sha256)
        check()
        if choice is None or choice.decision["action"]!="evaluate_frozen" or not confirmation.passed:
            publish("prefinal","failed","final_not_selected")
            return 1
        final_binding=ArchiveFinalBinding(manifest_sha256=manifest.digest(),authority_sha256=claim.authority_sha256,
            source_receipt_sha256=manifest.source_receipt_sha256,dev_receipt_sha256=manifest.dev_receipt_sha256,
            plan_sha256=manifest.plan_sha256,method_sha256=manifest.method_sha256,
            confirmation_receipt_sha256=confirmation.receipt_sha256,prefinal_request_sha256=choice.request_sha256,
            prefinal_choice_sha256=choice.choice_sha256,prefinal_relay_evidence_sha256=choice.relay_evidence_sha256,
            candidate_id=manifest.candidate_id,baseline_id=manifest.baseline_id,requested_model=authority.model,
            requested_effort=authority.effort)
        publish("holdout")
        final=evaluator.final(claim,binding=final_binding,prefinal_relay=choice.relay)
        verify_archive_final_receipt(final,manifest=manifest,binding=final_binding,method=research.method,
            authority=authority,custody=claim.custody,confirmation_ledger=claim.confirmation_ledger,
            confirmation_receipt=confirmation,expected_receipt_sha256=final.receipt_sha256)
        # Verified committed score only, never infer from a worker flag.
        publish("publication","completed")
        return 0
    except Exception:
        # Never persist exception text, row diagnostics, held values or paths.
        publish(stage,"cancelled" if cancelled() else "failed","archive_assessment_stopped")
        return 1
    finally:
        state["ended"]=time()
        lifecycle.save(project/"state.json",state)
        evaluator.close()


def archive_worker_child(project,claim,generation,release,evaluator,deadline_monotonic,released):
    if not released.wait(timeout=30):
        evaluator.close();raise SystemExit(1)
    raise SystemExit(run_archive_studio_worker(project,claim,generation,release,evaluator,deadline_monotonic))
