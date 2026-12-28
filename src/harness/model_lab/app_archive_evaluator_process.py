"""Explicit opt-in retrospective archive evaluator; isolated one-shot source/judges.

A single publisher archive is admitted by a metadata-only app role, reserved
once on the existing v2 combined source ledger before body retrieval, and
partitioned by exact calendar observation dates. No historical information-
availability clocks are invented. Search-only data is released; private C and
held remain inside evaluator custody. The held envelope opens once after the
final reservation. Child-only key; no raw/full plaintext or re-fit on final.
This is application/process isolation, not a distinct adversarial OS account.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import csv
import multiprocessing
import os
from pathlib import Path
import secrets
from threading import Lock, Thread
from time import monotonic
from urllib.parse import urlsplit
from urllib.error import HTTPError, URLError

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import LedgerState, CustodyContext
from harness.evaluator_failure import (EvaluatorProcessFailure, ARCHIVE_ACQUIRE_ERROR_CODES, ARCHIVE_SOURCE_LEDGER_STATES)
from harness.source_intake_reservation import ApprovedSource
from .app_evaluator_process import (
    _encode, _decode, _private_dir, _write_once, _harden_child, _registry_config,
    _open_registry, _send, _receive,
)
from .declarative_source_intake import NormalizationPlan, _normalize, _store_sealed, _preflight_destination, _fetch_exact
from .declarative_source_vault import verify_vault_available, seal_combined_source, open_committed_combined_holdout
from .declarative_archive_plan import ArchivePublisherDescriptor, verify_archive_admission_evidence, MAX_ARCHIVE_PLAN_ATTEMPTS
from .declarative_temporal_partition import parse_temporal_numeric
from .declarative_archive_receipt import (
    ArchivePartitionReceipt,ArchiveSourceReceipt,ArchiveFoldMaterialization,
    archive_partition_receipt_json,archive_partition_receipt_from_json,
    archive_source_receipt_json,archive_source_receipt_from_json,verify_archive_source_receipt,
)
from .declarative_archive_source import (
    ArchiveSourceMetadata,ArchivePartitionRejected,validate_archive_source_metadata,materialize_archive_partitions,
    validate_archive_judge_population,
)
from .declarative_limits import MAX_DATA_BYTES
from .app_temporal_evaluator_process import _deadline_remaining,_source,_feature_view,_commit_result,_close_failed
from . import declarative_judge as judge

_MODEL_MAX = 16*1024*1024
_BASELINE_MAX = 1024*1024
_META_MAX = 4*1024*1024
_SEALED_MAX = 2*MAX_DATA_BYTES+8192
_LOCAL_TIMEOUT = 180


def _metadata_from_doc(doc):
    from .declarative_source_intake import normalization_plan_from_document
    return ArchiveSourceMetadata(_source(doc["source"]),normalization_plan_from_document(doc["normalization"]),
        doc["descriptor_sha256"],doc["plan_sha256"])


def _validate_source_mode(source,fixture_only):
    if type(source) is not ApprovedSource or type(fixture_only) is not bool:
        raise ValueError("Require an exact approved archive source and explicit evaluator mode.")
    markers=[value.startswith("synthetic:") for value in (source.family,source.edition,*source.aliases)]
    if (fixture_only and not all(markers)) or (not fixture_only and any(markers)):
        raise ValueError("Archive actual and fixture source identities cannot cross.")

class _ArchiveDeadlineRejected(ValueError):
    """Private marker distinguishing exhausted/unverifiable live deadline."""


def _metadata_options(command,fixture_only):
    from .declarative_archive_contracts import ArchivePlanningAuthority, ArchiveScopeLock
    planning=ArchivePlanningAuthority(**command["planning"])
    descriptor=ArchivePublisherDescriptor.model_validate(command["descriptor"])
    from .declarative_source_intake import normalization_plan_from_document
    source,normalization=_source(command["source"]),normalization_plan_from_document(command["normalization"])
    _validate_source_mode(source,fixture_only)
    if (planning.fixture_only is not fixture_only
            or planning.planning_authority_sha256!=command["expected_planning_authority_sha256"]
            or planning.source_binding_sha256!=source.binding_sha256
            or planning.descriptor_sha256!=descriptor.descriptor_sha256
            or urlsplit(source.locator).hostname!=command["approved_publisher_host"]
            or type(command["accepted_goal"]) is not str
            or canonical_sha256(command["accepted_goal"])!=planning.accepted_goal_sha256
            or type(command["observed_admission_calls"]) is not int
            or not 1<=command["observed_admission_calls"]<=MAX_ARCHIVE_PLAN_ATTEMPTS
            or planning.max_calls-command["observed_admission_calls"]<6
            or type(command["observed_admission_elapsed_seconds"]) not in (int,float)
            or not math.isfinite(command["observed_admission_elapsed_seconds"])
            or not 0<=command["observed_admission_elapsed_seconds"]<planning.max_seconds):
        raise ValueError("Archive authority or original research budget differs.")
    try:
        remaining=_deadline_remaining(command["planning_deadline_monotonic"],60.)
    except ValueError:
        raise _ArchiveDeadlineRejected("Archive live planning deadline unavailable.") from None
    if remaining>planning.max_seconds-command["observed_admission_elapsed_seconds"]:
        raise ValueError("Archive authority or original research budget differs.")
    wires={name:_decode(command[name],limit) for name,limit in (
        ("request_json",2_000_000),("response_json",6*planning.max_response_bytes+4096),("diagnostic_json",16_384))}
    evidence=verify_archive_admission_evidence(
        descriptor=descriptor,accepted_goal=command["accepted_goal"],
        attempt_ordinal=command["observed_admission_calls"],previous_validation_error=command["previous_validation_error"],
        expected_planning_authority_sha256=command["expected_planning_authority_sha256"],
        expected_model=planning.model,expected_effort=planning.effort,**wires)
    proposal=evidence.proposal
    if (proposal.action!="propose" or proposal.plan is None
            or proposal.plan.plan_sha256!=command["expected_plan_sha256"]
            or evidence.role_evidence_sha256!=command["expected_role_evidence_sha256"]
            or len(_llm_json.loads(wires["response_json"])["raw_response"].encode("utf-8"))>planning.max_response_bytes):
        raise ValueError("Archive acquisition differs from the exact explicit role proposal.")
    plan=proposal.plan
    # Consultation, ontology, one measured candidate, Search finish,
    # freeze and prefinal require six distinct subsequent role calls.
    # A named comparison additionally needs its own measured baseline
    # before Search may finish. Do not spend a unique body reservation
    # when the explicit admitted method cannot fit the remaining budget.
    needed_calls=6+int(plan.method.comparison_rule_id is not None)
    if planning.max_calls-command["observed_admission_calls"]<needed_calls:
        raise ValueError("Archive explicit method lacks remaining role-call budget.")
    metadata=validate_archive_source_metadata(descriptor,plan,source=source,normalization=normalization,
        expected_descriptor_sha256=planning.descriptor_sha256,expected_plan_sha256=command["expected_plan_sha256"],
        expected_source_binding_sha256=planning.source_binding_sha256)
    # Validate downstream scope representation before spending the body.
    ArchiveScopeLock.from_plan_descriptor(plan=plan,descriptor=descriptor)
    return planning,descriptor,plan,metadata,evidence,wires


@dataclass(frozen=True,repr=False)
class ArchiveAdmission:
    """Private trusted Search-only delivery; all other population bytes stay child-side."""
    metadata: ArchiveSourceMetadata
    source_receipt: ArchiveSourceReceipt
    folds: tuple[ArchiveFoldMaterialization,...]
    frozen_search_indices: tuple[int,...]
    frozen_search_csv: bytes

    @property
    def dev_receipt(self):
        return self.source_receipt.partition_receipt

    @property
    def final_source_binding(self):
        return self.source_receipt

    @property
    def search_release(self):
        from .declarative_archive_numeric import ArchiveSearchRelease
        return ArchiveSearchRelease(self.dev_receipt,self.folds,self.frozen_search_csv,self.frozen_search_indices)

    def __post_init__(self):
        receipt=self.dev_receipt
        if (type(self.source_receipt) is not ArchiveSourceReceipt
                or type(self.metadata) is not ArchiveSourceMetadata
                or self.source_receipt.source!=self.metadata.source
                or receipt.plan_sha256!=self.metadata.plan_sha256
                or receipt.descriptor_sha256!=self.metadata.descriptor_sha256
                or type(self.folds) is not tuple or len(self.folds)!=len(receipt.folds)
                or type(self.frozen_search_csv) is not bytes
                or sha256(self.frozen_search_csv)!=receipt.frozen_search.csv_sha256
                or type(self.frozen_search_indices) is not tuple
                or len(self.frozen_search_indices)!=receipt.frozen_search.rows
                or canonical_sha256(list(self.frozen_search_indices))!=receipt.frozen_search.membership_sha256):
            raise ValueError("Invalid committed archive Search delivery.")
        for fold,proof in zip(self.folds,receipt.folds,strict=True):
            if (type(fold) is not ArchiveFoldMaterialization or fold.fold_id!=proof.fold_id
                    or sha256(fold.training_csv)!=proof.training.csv_sha256
                    or sha256(fold.validation_csv)!=proof.validation.csv_sha256
                    or canonical_sha256(list(fold.training_indices))!=proof.training.membership_sha256
                    or canonical_sha256(list(fold.validation_indices))!=proof.validation.membership_sha256):
                raise ValueError("Archive Search fold differs from its private receipt.")


def _consume_fixture(pipe):
    frame=_receive(pipe)
    if type(frame) is not dict or set(frame)!={"kind","body"} or frame["kind"]!="archive_fixture":
        raise ValueError("Invalid bounded synthetic archive fixture frame.")
    return _decode(frame["body"],MAX_DATA_BYTES)


def _send_search(pipe,metadata,parts,receipt):
    # Single bounded frame per binary slice, after the one committed intake.
    _send(pipe,{"status":"ok","kind":"admission","metadata":metadata.document(),
        "archive_receipt":_encode(archive_source_receipt_json(receipt))})
    _send(pipe,{"status":"ok","kind":"frozen_search","indices":list(parts.frozen_search_indices),
        "body":_encode(parts.frozen_search_csv)})
    for fold in parts.folds:
        for side,indices,raw in (("training",fold.training_indices,fold.training_csv),
                                 ("validation",fold.validation_indices,fold.validation_csv)):
            _send(pipe,{"status":"ok","kind":"search_fold","fold_id":fold.fold_id,"side":side,
                "indices":list(indices),"body":_encode(raw)})


_ACQUISITION_FAILURE_SCHEMA="archive-source-acquisition-failure.v1"
_ACQUISITION_FAILURE_FILENAME="acquisition.failure.json"


def _source_ledger_status(intake,source,pins):
    """Read exact existing reservation metadata only; errors are unknown."""
    if intake is None or source is None or pins is None:
        return "unknown"
    try:
        state=intake.state_combined(source,**pins).status
        if type(state) is str and state in ARCHIVE_SOURCE_LEDGER_STATES:
            return state
    except Exception:
        pass
    return "unknown"


def _record_acquisition_failure(root,code,status,fixture_only,*,reserve_call_invoked=None):
    """Write an immutable fixed diagnostic. No row, locator, provider exception or score."""
    failure=EvaluatorProcessFailure("acquire",code,status)
    if (failure.error_code not in ARCHIVE_ACQUIRE_ERROR_CODES or type(fixture_only) is not bool
            or reserve_call_invoked is not None and type(reserve_call_invoked) is not bool):
        return EvaluatorProcessFailure("acquire","archive_acquire_ipc_failed")
    record={"schema_version":_ACQUISITION_FAILURE_SCHEMA,"phase":"acquire",
        "error_code":failure.error_code,"ledger_status":failure.ledger_status,"fixture_only":fixture_only,
        "reserve_call_invoked":reserve_call_invoked,"retry_permitted":False}
    recorded=False
    try:
        _write_once(root/_ACQUISITION_FAILURE_FILENAME,json_bytes(record))
        recorded=True
    except Exception:
        pass
    return EvaluatorProcessFailure("acquire",failure.error_code,failure.ledger_status,recorded)


def _read_acquisition_failure(root,fixture_only):
    """Recover only pre-defined diagnostic metadata after a lost child response."""
    try:
        doc=_llm_json.loads(judge._read_body(root/_ACQUISITION_FAILURE_FILENAME,4096))
        if (type(doc) is not dict or set(doc)!={"schema_version","phase","error_code","ledger_status",
                "fixture_only","reserve_call_invoked","retry_permitted"}
                or doc["schema_version"]!=_ACQUISITION_FAILURE_SCHEMA or doc["phase"]!="acquire"
                or type(doc["error_code"]) is not str or doc["error_code"] not in ARCHIVE_ACQUIRE_ERROR_CODES
                or type(doc["ledger_status"]) is not str or doc["ledger_status"] not in ARCHIVE_SOURCE_LEDGER_STATES
                or doc["fixture_only"] is not fixture_only or doc["retry_permitted"] is not False
                or doc["reserve_call_invoked"] is not None and type(doc["reserve_call_invoked"]) is not bool):
            return None
        return doc
    except Exception:
        return None


def _fetch_failure_code(error,deadline):
    # Classify by typed exceptions or controlled phase, never format exception text.
    if monotonic()>=deadline:
        return "archive_acquire_deadline_exhausted"
    if isinstance(error,HTTPError):
        return "archive_acquire_fetch_http"
    if isinstance(error,TimeoutError) or isinstance(error,URLError) and isinstance(error.reason,TimeoutError):
        return "archive_acquire_fetch_timeout"
    if isinstance(error,(URLError,OSError)):
        return "archive_acquire_fetch_transport"
    if isinstance(error,ValueError):
        return "archive_acquire_fetch_contract"
    return "archive_acquire_fetch_failed"


def _acquire_in_child(pipe,root,intake,key,command,fixture_only):
    source=pins=attempt=None
    reserve_call_invoked=False
    code="archive_acquire_metadata_rejected"
    try:
        try:
            planning,descriptor,plan,metadata,evidence,wires=_metadata_options(command,fixture_only)
        except _ArchiveDeadlineRejected:
            code="archive_acquire_deadline_exhausted"
            raise
        pins={"plan_sha256":plan.plan_sha256,"role_evidence_sha256":evidence.role_evidence_sha256}
        source=metadata.source
        code="archive_acquire_preflight_failed"
        verify_vault_available(key)
        _preflight_destination(root)
        deadline=command["planning_deadline_monotonic"]
        code="archive_acquire_deadline_exhausted"
        _deadline_remaining(deadline,60.)
        # One globally shared family/alias/content reservation BEFORE either
        # actual GET or receipt of a synthetic fixture-body frame.
        code="archive_acquire_reservation_failed"
        reserve_call_invoked=True
        attempt=intake.reserve_combined(source,**pins)
        code="archive_acquire_deadline_exhausted"
        _deadline_remaining(deadline,60.)
        if fixture_only:
            code="archive_acquire_body_protocol"
            _send(pipe,{"status":"fixture_body_ready"})
            raw=_consume_fixture(pipe)
            actual_locator=source.locator
        else:
            code="archive_acquire_fetch_failed"
            try:
                raw,actual_locator=_fetch_exact(source.locator,deadline_monotonic=deadline)
            except Exception as error:
                code=_fetch_failure_code(error,deadline)
                raise
        code="archive_acquire_deadline_exhausted"
        _deadline_remaining(deadline,60.)
        code="archive_acquire_fetch_contract"
        if actual_locator!=source.locator:
            raise ValueError("Archive retrieval locator differs.")
        code="archive_acquire_normalization_failed"
        try:
            normalized=_normalize(raw,metadata.normalization)
        except Exception as error:
            from .declarative_source_intake import SourceNormalizationRejected
            if isinstance(error,SourceNormalizationRejected):
                candidate="archive_acquire_normalization_"+error.error_code
                if candidate in ARCHIVE_ACQUIRE_ERROR_CODES:
                    code=candidate
            elif isinstance(error,UnicodeError):
                code="archive_acquire_normalization_encoding"
            elif isinstance(error,csv.Error):
                code="archive_acquire_normalization_format"
            raise
        code="archive_acquire_partition_failed"
        try:
            parts=materialize_archive_partitions(normalized,plan,descriptor,expected_source_sha256=sha256(normalized),
                expected_plan_sha256=plan.plan_sha256,descriptor_sha256=descriptor.descriptor_sha256,
                role_evidence_sha256=evidence.role_evidence_sha256)
        except ArchivePartitionRejected as error:
            candidate="archive_acquire_"+error.category
            if candidate in ARCHIVE_ACQUIRE_ERROR_CODES:
                code=candidate
            raise
        code="archive_acquire_deadline_exhausted"
        _deadline_remaining(deadline,60.)
        code="archive_acquire_seal_failed"
        sealed=seal_combined_source(raw_bytes=raw,holdout_bytes=parts.holdout_csv,derivation=parts.derivation,key=key,
            source_binding_sha256=source.binding_sha256,intake_attempt_id=attempt)
        code="archive_acquire_storage_failed"
        _store_sealed(root/"source.sealed",sealed.artifact)
        code="archive_acquire_commit_unconfirmed"
        low=intake.commit_combined(source,attempt,retrieved_locator=actual_locator,
            raw_sha256=sealed.raw_sha256,normalized_sha256=sealed.normalized_sha256,
            custody_artifact_sha256=sealed.custody_artifact_sha256,derivation=parts.derivation)
        aliases=tuple(sorted({low.raw_sha256,low.normalized_sha256}-{low.holdout_sha256}))
        receipt=ArchiveSourceReceipt(low,parts.receipt,aliases)
        verify_archive_source_receipt(receipt,intake_ledger=intake,expected_receipt_sha256=receipt.receipt_sha256)
        code="archive_acquire_storage_failed"
        _write_once(root/"source_receipt.json",archive_source_receipt_json(receipt))
        _write_once(root/"dev_receipt.json",archive_partition_receipt_json(parts.receipt))
        _write_once(root/"source_metadata.json",json_bytes(metadata.document()))
        for name,value in wires.items():
            _write_once(root/("admission_"+name),value)
        code="archive_acquire_deadline_exhausted"
        elapsed=planning.max_seconds-_deadline_remaining(deadline,60.)
        code="archive_acquire_storage_failed"
        details={"planning":asdict(planning),"descriptor":descriptor.model_dump(mode="json"),
            "plan":plan.model_dump(mode="json"),"accepted_goal":command["accepted_goal"],
            "previous_validation_error":command["previous_validation_error"],
            "observed_admission_calls":command["observed_admission_calls"],
            "prebody_elapsed_seconds":command["observed_admission_elapsed_seconds"],
            "admission_elapsed_floor":elapsed,"planning_deadline_monotonic":deadline,"fixture_only":fixture_only}
        _write_once(root/"archive_admission.json",json_bytes(details))
        code="archive_acquire_deadline_exhausted"
        _deadline_remaining(deadline,60.)
        code="archive_acquire_release_failed"
        _send_search(pipe,metadata,parts,receipt)
        # No full normalized/raw or final plaintext survives in child state.
        # Only private Confirmation bytes remain until its scoring reserve.
        return planning,descriptor,plan,metadata,parts.receipt,receipt,parts.confirmation_csv,details,wires
    except Exception:
        # Never close an attempt without this call's exact reservation ID.
        # reserve_combined may have committed before its own readback failed;
        # a missing returned ID is not evidence of an unattempted source.
        status=_source_ledger_status(intake,source,pins)
        if attempt is not None and status=="reserved":
            try:
                intake.close_combined_without_receipt(source,attempt,**pins)
            except Exception:
                pass
            status=_source_ledger_status(intake,source,pins)
        raise _record_acquisition_failure(root,code,status,fixture_only,
            reserve_call_invoked=reserve_call_invoked) from None


def _claim_ref(claim):
    from .declarative_archive_contracts import ArchiveClaimedHost
    if type(claim) is not ArchiveClaimedHost:
        raise ValueError("Require exact archive fixture launch claim.")
    return {"handle":claim.handle,"claim_id":claim.claim_id,"authority_sha256":claim.authority.authority_sha256}


def _verify_child_claim(registry, ref, admitted):
    from .declarative_archive_contracts import verify_archive_claim, ArchiveScopeLock
    authority=verify_archive_claim(registry,**ref)
    planning,descriptor,plan,metadata,receipt,binding,confirmation,details,wires=admitted
    if (authority.planning!=planning or authority.scope_lock!=ArchiveScopeLock.from_plan_descriptor(plan=plan,descriptor=descriptor)
            or authority.dev_receipt!=receipt or authority.receipt!=binding
            or authority.admission_calls!=details["observed_admission_calls"]
            or not details["prebody_elapsed_seconds"]<=details["admission_elapsed_floor"]<=authority.admission_elapsed_seconds
            or authority.fixture_only is not details['fixture_only'] or not authority.final_capable):
        raise ValueError("Archive claim differs from the independently admitted child source.")
    _deadline_remaining(details["planning_deadline_monotonic"])
    return authority


def _score(raw, plan, method, manifest, model_bytes, baseline_bytes):
    from .declarative_temporal_numeric import score_temporal_metric
    from .declarative_archive_frozen import predict_archive_frozen,predict_archive_baseline,read_archive_frozen_manifest
    selected=read_archive_frozen_manifest(model_bytes,manifest.model_sha256,manifest.model_binding)["feature_cols"]
    features,targets=_feature_view(raw,plan,selected)
    predictions=predict_archive_frozen(model_bytes,manifest.model_sha256,manifest.model_binding,features)
    score=float(score_temporal_metric(method.metric_id,targets,predictions))
    baseline_score=None
    if baseline_bytes is not None:
        baseline=predict_archive_baseline(baseline_bytes,manifest.baseline_sha256,manifest.baseline_binding,len(targets))
        baseline_score=float(score_temporal_metric(method.metric_id,targets,baseline))
    return len(targets),score,baseline_score


def _final_failure(root,ledger,frozen,attempt,binding,code,*,fixture_only):
    status=_close_failed(ledger,frozen,attempt)
    record={"schema_version":"archive-sealed-final-failure.v4","phase":"holdout",
        "error_code":code,"ledger_status":status,"fixture_only":fixture_only,
        "retry_permitted":False,"score_committed":False if status=="closed_without_result" else None,
        "final_binding_sha256":binding.digest()}
    recorded=False
    try:
        _write_once(root/"final.failure.json",json_bytes(record))
        recorded=True
    except Exception:
        pass
    return EvaluatorProcessFailure("final",code,status,recorded)


def _validate_training_binding(binding, authority, method, *, kind):
    from .declarative_archive_contracts import ArchiveFrozenTrainingBinding
    receipt=authority.dev_receipt
    if (type(binding) is not ArchiveFrozenTrainingBinding or binding.artifact_kind!=kind
            or binding.source_sha256!=receipt.full_source.csv_sha256
            or binding.training_sha256!=receipt.frozen_search.csv_sha256
            or binding.training_membership_sha256!=receipt.frozen_search.membership_sha256
            or binding.training_rows!=receipt.frozen_search.rows
            or binding.plan_sha256!=receipt.plan_sha256 or binding.descriptor_sha256!=receipt.descriptor_sha256
            or binding.role_evidence_sha256!=receipt.role_evidence_sha256
            or binding.dev_receipt_sha256!=receipt.receipt_sha256
            or binding.authority_sha256!=authority.authority_sha256 or binding.method_sha256!=method.method_sha256):
        raise ValueError("Frozen archive training differs from the exact Search and method commitment.")


def _scope_relays(command,authority):
    from .declarative_archive_research import ArchiveRelayEvidence
    out={}
    for phase in ("consultation","ontology"):
        item=command["scope"][phase]
        if set(item)!={"attempt_ordinal","previous_validation_error","request_json","response_json","diagnostic_json"}:
            raise ValueError("Invalid archive scope relay envelope.")
        relay=ArchiveRelayEvidence(*(_decode(item[name],limit) for name,limit in (
            ("request_json",2_000_000),("response_json",6*authority.max_response_bytes+4096),("diagnostic_json",16_384))))
        out[phase]=(item["attempt_ordinal"],item["previous_validation_error"],relay)
    return out


def _verify_scope_relays(scope,authority,descriptor,plan,accepted_goal):
    from .declarative_archive_research import build_archive_scope_packet,verify_archive_scope_evidence
    evidence={}
    for phase in ("consultation","ontology"):
        ordinal,error,relay=scope[phase]
        packet=build_archive_scope_packet(phase=phase,plan=plan,descriptor=descriptor,accepted_goal=accepted_goal,
            expected_plan_sha256=authority.plan_sha256,expected_research_authority_sha256=authority.authority_sha256,
            attempt_ordinal=ordinal,previous_validation_error=error,
            consultation_evidence_sha256=None if phase=="consultation" else evidence["consultation"].role_evidence_sha256)
        observed=verify_archive_scope_evidence(packet,relay,expected_model=authority.model,expected_effort=authority.effort)
        if observed.response.get("action")!="confirm":
            raise ValueError("Archive scope requires both consultation and ontology confirmation.")
        evidence[phase]=observed
    return evidence


def _scope_evidence_sha256(evidence):
    """Domain-separated commitment to the exact independently verified scope locks."""
    return canonical_sha256({"schema_version":"archive-scope-evidence.v1",
        "consultation_evidence_sha256":evidence["consultation"].role_evidence_sha256,
        "ontology_evidence_sha256":evidence["ontology"].role_evidence_sha256})


def _save_scope_relays(root,scope,evidence):
    details={}
    for phase,(ordinal,error,relay) in scope.items():
        details[phase]={"attempt_ordinal":ordinal,"previous_validation_error":error,
                        "role_evidence_sha256":evidence[phase].role_evidence_sha256}
        for name in ("request_json","response_json","diagnostic_json"):
            _write_once(root/(phase+"_"+name),getattr(relay,name))
    _write_once(root/"scope_evidence.json",json_bytes(details))


def _read_scope_relays(read,authority,descriptor,plan,accepted_goal):
    from .declarative_archive_research import ArchiveRelayEvidence
    details=_llm_json.loads(read("scope_evidence.json"))
    scope={}
    for phase in ("consultation","ontology"):
        info=details[phase]
        scope[phase]=(info["attempt_ordinal"],info["previous_validation_error"],ArchiveRelayEvidence(
            read(phase+"_request_json",2_000_000),read(phase+"_response_json",6*authority.max_response_bytes+4096),
            read(phase+"_diagnostic_json",16_384)))
    evidence=_verify_scope_relays(scope,authority,descriptor,plan,accepted_goal)
    if any(evidence[p].role_evidence_sha256!=details[p]["role_evidence_sha256"] for p in evidence):
        raise ValueError("Archive committed scope evidence differs.")
    return evidence


def _confirmation_in_child(root, registry, intake, confirmation_ledger, final_ledger, admitted, command):
    from .declarative_archive_contracts import (
        ArchiveFrozenTrainingBinding,ArchiveJudgeManifest,
        archive_manifest_json,verify_archive_manifest,build_archive_confirmation_receipt,archive_confirmation_receipt_json,
    )
    from .declarative_temporal_method import TemporalResearchMethod,validate_temporal_method
    from .declarative_archive_frozen import read_archive_frozen_manifest,read_archive_baseline_manifest
    ref=command["claim"]
    authority=_verify_child_claim(registry,ref,admitted)
    _,descriptor,plan,metadata,dev_receipt,source_binding,confirmation,details,_=admitted
    scope=_scope_relays(command,authority)
    scope_evidence=_verify_scope_relays(scope,authority,descriptor,plan,details["accepted_goal"])
    method=validate_temporal_method(TemporalResearchMethod.model_validate(command["method"]))
    if method!=plan.method:
        raise ValueError("Archive method differs from the exact original admitted plan.")
    candidate=ArchiveFrozenTrainingBinding(**command["model_binding"])
    model_bytes=_decode(command["model"],_MODEL_MAX)
    baseline_binding=None if command["baseline_binding"] is None else ArchiveFrozenTrainingBinding(**command["baseline_binding"])
    baseline_bytes=None if command["baseline"] is None else _decode(command["baseline"],_BASELINE_MAX)
    if (baseline_binding is None)!=(baseline_bytes is None) or (baseline_bytes is None)!=(method.comparison_rule_id is None):
        raise ValueError("Exact registered archive comparator required.")
    _validate_training_binding(candidate,authority,method,kind="candidate")
    info=read_archive_frozen_manifest(model_bytes,sha256(model_bytes),candidate)
    if (not info["feature_cols"] or not set(info["feature_cols"])<=set(plan.feature_cols)
            or info["target_col"]!=plan.target_col
            or info["metric_id"]!=method.metric_id or info["seed"]!=method.seed
            or info["training_rows"]!=dev_receipt.frozen_search.rows):
        raise ValueError("Archive frozen model manifest differs from the exact role method and plan.")
    if baseline_binding is not None:
        _validate_training_binding(baseline_binding,authority,method,kind="baseline")
        baseline_info=read_archive_baseline_manifest(baseline_bytes,sha256(baseline_bytes),baseline_binding)
        if (baseline_info["rule_id"]!=method.comparison_rule_id or baseline_info["metric_id"]!=method.metric_id
                or baseline_info["training_rows"]!=dev_receipt.frozen_search.rows
                or baseline_info["seed"]!=method.seed):
            raise ValueError("Archive frozen comparator differs from the exact named method.")
    source=source_binding.source
    manifest=ArchiveJudgeManifest(authority_sha256=authority.authority_sha256,
        scope_evidence_sha256=_scope_evidence_sha256(scope_evidence),
        source_receipt_sha256=source_binding.receipt_sha256,dev_receipt_sha256=dev_receipt.receipt_sha256,
        plan_sha256=plan.plan_sha256,method_sha256=method.method_sha256,
        model_binding=candidate,model_sha256=sha256(model_bytes),
        baseline_binding=baseline_binding,baseline_sha256=None if baseline_bytes is None else sha256(baseline_bytes),
        baseline_rule_id=method.comparison_rule_id,confirmation_sha256=dev_receipt.confirmation.csv_sha256,
        confirmation_rows=dev_receipt.confirmation.rows,holdout_sha256=source_binding.holdout_sha256,
        holdout_alias_digests=source_binding.holdout_alias_digests,family=source.family,edition=source.edition,
        aliases=source.aliases,intake_store_id=intake.store_id,
        confirmation_store_id=confirmation_ledger.store_id,final_store_id=final_ledger.store_id,
        fixture_only=authority.fixture_only)
    verify_archive_manifest(manifest,authority=authority,method=method,expected_manifest_sha256=manifest.digest(),
        model_bytes=model_bytes,baseline_bytes=baseline_bytes)
    if sha256(confirmation)!=manifest.confirmation_sha256:
        raise ValueError("Private Confirmation bytes differ from the frozen manifest.")
    verify_archive_source_receipt(source_binding,intake_ledger=intake,expected_receipt_sha256=source_binding.receipt_sha256)
    _preflight_destination(root)
    _save_scope_relays(root,scope,scope_evidence)
    for name,value in (("admission_claim.json",json_bytes({**ref,"project_id":authority.project_id})),
        ("manifest.json",archive_manifest_json(manifest)),("method.json",json_bytes(method.model_dump(mode="json"))),
        ("model.json",model_bytes)):
        _write_once(root/name,value)
    if baseline_bytes is not None:
        _write_once(root/"baseline.json",baseline_bytes)
    frozen=manifest.frozen("confirmation",manifest.digest())
    attempt=confirmation_ledger.reserve(frozen)
    try:
        # First numeric inspection/inference of Confirmation happens here,
        # after its durable reservation. No fitting in the judge.
        validate_archive_judge_population(confirmation,plan,descriptor,dev_receipt.confirmation,phase="confirmation")
        rows,score,baseline_score=_score(confirmation,plan,method,manifest,model_bytes,baseline_bytes)
        result=build_archive_confirmation_receipt(manifest,method,confirmation_ledger=confirmation_ledger,
            score=score,rows=rows,baseline_score=baseline_score)
        raw=archive_confirmation_receipt_json(result)
    except Exception:
        status=_close_failed(confirmation_ledger,frozen,attempt)
        raise EvaluatorProcessFailure("confirm","evaluator_confirm_failed",
            status) from None
    # Storage/commit uncertainty remains spent, not a retry instruction.
    proof=_commit_result(confirmation_ledger,frozen,attempt,root/"confirmation.json",raw)
    return ref,manifest,method,model_bytes,baseline_bytes,result,proof


def _final_in_child(root,registry,intake,confirmation_ledger,final_ledger,key,admitted,confirmed,command):
    from .declarative_archive_contracts import (
        archive_final_binding_from_json,archive_final_binding_json,build_archive_final_receipt,archive_final_receipt_json,
        archive_confirmation_receipt_json,verify_archive_confirmation_receipt,verify_archive_manifest,
    )
    from .declarative_archive_research import (
        ArchiveRelayEvidence,build_archive_prefinal_packet,verify_archive_choice_evidence,
    )
    ref,manifest,method,model_bytes,baseline_bytes,confirmation,proof=confirmed
    if command["claim"]!=ref:
        raise ValueError("Exact previously confirmed archive claim required.")
    authority=_verify_child_claim(registry,ref,admitted)
    _,descriptor,plan,metadata,dev_receipt,source_binding,_,_,_=admitted
    binding=archive_final_binding_from_json(_decode(command["binding"],_META_MAX))
    if (binding.digest()!=command["binding_sha256"] or binding.manifest_sha256!=manifest.digest()
            or binding.authority_sha256!=authority.authority_sha256
            or binding.source_receipt_sha256!=source_binding.receipt_sha256
            or binding.confirmation_receipt_sha256!=proof
            or binding.requested_model!=authority.model or binding.requested_effort!=authority.effort
            or binding.candidate_id!=manifest.candidate_id or binding.baseline_id!=manifest.baseline_id
            or not confirmation.confirmation_passed):
        raise ValueError("Archive final binding differs from the exact eligible frozen candidate.")
    verify_archive_manifest(manifest,authority=authority,method=method,expected_manifest_sha256=manifest.digest(),
        model_bytes=model_bytes,baseline_bytes=baseline_bytes)
    verify_archive_confirmation_receipt(confirmation,manifest=manifest,method=method,
        confirmation_ledger=confirmation_ledger,expected_receipt_sha256=proof)
    conf_frozen=manifest.frozen("confirmation",manifest.digest())
    if (confirmation_ledger.state(conf_frozen)!=LedgerState("committed",proof)
            or sha256(judge._read_body(root/"confirmation.json",_META_MAX))!=proof
            or sha256(archive_confirmation_receipt_json(confirmation))!=proof):
        raise ValueError("Archive Confirmation aggregate is not its exact committed receipt.")
    relay=ArchiveRelayEvidence(*(_decode(command["relay"][name],limit) for name,limit in (
        ("request_json",2_000_000),("response_json",6*authority.max_response_bytes+4096),("diagnostic_json",16_384))))
    packet=build_archive_prefinal_packet(plan=plan,method=method,manifest=manifest,confirmation=confirmation,
        expected_manifest_sha256=manifest.digest(),expected_confirmation_receipt_sha256=proof,
        expected_research_authority_sha256=authority.authority_sha256)
    evidence=verify_archive_choice_evidence(packet,relay,expected_model=authority.model,expected_effort=authority.effort)
    if (packet.digest()!=binding.prefinal_request_sha256 or evidence.choice_sha256!=binding.prefinal_choice_sha256
            or evidence.relay_evidence_sha256!=binding.prefinal_relay_evidence_sha256
            or evidence.decision.get("action")!="evaluate_frozen"):
        raise ValueError("Exact app archive prefinal evaluation choice required.")
    verify_archive_source_receipt(source_binding,intake_ledger=intake,expected_receipt_sha256=source_binding.receipt_sha256)
    _preflight_destination(root)
    _write_once(root/"final_binding.json",archive_final_binding_json(binding))
    for name in ("request_json","response_json","diagnostic_json"):
        _write_once(root/("prefinal_"+name),getattr(relay,name))
    source=source_binding.source
    custody=CustodyContext(final_ledger,source.family,source.edition,source.aliases,source_binding.holdout_alias_digests)
    frozen=binding.frozen(manifest)
    attempt=final_ledger.reserve(frozen)
    try:
        # First actual held plaintext since the original sealed custody.
        # Only the derived-held section of the combined vault opens.
        ciphertext=judge._read_body(root/"source.sealed",_SEALED_MAX)
    except Exception:
        raise _final_failure(root,final_ledger,frozen,attempt,binding,"final_sealed_read_failed",fixture_only=authority.fixture_only) from None
    try:
        held=open_committed_combined_holdout(artifact=ciphertext,key=key,intake_ledger=intake,
            intake_receipt=source_binding.intake_receipt,final_custody=custody,frozen_binding=frozen,final_attempt_id=attempt)
    except Exception:
        raise _final_failure(root,final_ledger,frozen,attempt,binding,"final_vault_open_failed",fixture_only=authority.fixture_only) from None
    try:
        validate_archive_judge_population(held,plan,descriptor,dev_receipt.final,phase="final")
    except Exception:
        raise _final_failure(root,final_ledger,frozen,attempt,binding,"final_source_schema_invalid",
            fixture_only=authority.fixture_only) from None
    try:
        rows,score,baseline_score=_score(held,plan,method,manifest,model_bytes,baseline_bytes)
        result=build_archive_final_receipt(manifest,binding,method,authority=authority,
            custody=custody,confirmation_ledger=confirmation_ledger,confirmation_receipt=confirmation,
            score=score,rows=rows,baseline_score=baseline_score)
        raw=archive_final_receipt_json(result)
    except Exception:
        raise _final_failure(root,final_ledger,frozen,attempt,binding,"final_scoring_failed",fixture_only=authority.fixture_only) from None
    try:
        _commit_result(final_ledger,frozen,attempt,root/"final.json",raw)
    except Exception:
        raise EvaluatorProcessFailure("final","final_result_commit_unconfirmed") from None
    return result


def _child(pipe,config,state_dir,fixture_only):
    phase="startup"
    try:
        root=Path(state_dir)
        _private_dir(root)
        _harden_child()
        registry,intake,confirmation,final=_open_registry(config)
        os.environ["HARNESS_ISOLATED_EVALUATOR_STORE_ID"]=final.store_id
        key=secrets.token_bytes(32)
        admitted=None
        confirmed=None
        _send(pipe,{"status":"ready","non_dumpable":True,"core_dumps_disabled":True,
            "fixture_only":fixture_only,"custody_mode":"archive_app_owned_process"})
        while True:
            command=_receive(pipe)
            phase=command["command"]
            if phase=="close":
                return
            if phase=="acquire":
                if admitted is not None:
                    raise ValueError("Archive evaluator source already admitted.")
                admitted=_acquire_in_child(pipe,root,intake,key,command,fixture_only)
                del command
            elif phase=="confirm":
                if admitted is None or confirmed is not None:
                    raise ValueError("Require fresh archive fixture source.")
                confirmed=_confirmation_in_child(root,registry,intake,confirmation,final,admitted,command)
                from .declarative_archive_contracts import archive_manifest_json,archive_confirmation_receipt_json
                _send(pipe,{"status":"ok","manifest":_encode(archive_manifest_json(confirmed[1])),
                    "confirmation":_encode(archive_confirmation_receipt_json(confirmed[5]))})
            elif phase=="final":
                if confirmed is None:
                    raise ValueError("Require previous committed archive Confirmation.")
                result=_final_in_child(root,registry,intake,confirmation,final,key,admitted,confirmed,command)
                from .declarative_archive_contracts import archive_final_receipt_json
                _send(pipe,{"status":"ok","final":_encode(archive_final_receipt_json(result))})
                return  # one source process, key destroyed, no evaluation retry
            else:
                raise ValueError("Unknown archive evaluator command.")
    except EvaluatorProcessFailure as error:
        try:_send(pipe,error.envelope())
        except Exception:pass
    except Exception:
        # No raw exception, values, paths, held row counts or private labels.
        code={"startup":"evaluator_startup_failed","acquire":"evaluator_acquire_failed",
              "confirm":"evaluator_confirm_failed","final":"evaluator_final_pre_reservation_failed"}
        try:
            _send(pipe,EvaluatorProcessFailure(phase,code.get(phase,"evaluator_protocol_failed")).envelope())
        except Exception:
            pass
    finally:
        pipe.close()


def _await_response(pipe,phase,*,ready=False):
    if not pipe.poll(_LOCAL_TIMEOUT):
        raise EvaluatorProcessFailure(phase,"evaluator_response_timeout")
    doc=_receive(pipe)
    if type(doc) is not dict:
        raise EvaluatorProcessFailure(phase,"evaluator_protocol_failed")
    if ready and doc.get("status")=="fixture_body_ready":
        return doc
    if doc.get("status")!="ok":
        raise EvaluatorProcessFailure.from_envelope(doc,phase)
    return doc


def _confirm_command(claim, *, method, model_bytes, model_binding,
                     consultation_relay,ontology_relay,consultation_attempt_ordinal=1,
                     consultation_previous_validation_error=None,ontology_attempt_ordinal=1,
                     ontology_previous_validation_error=None,baseline_bytes=None,baseline_binding=None,baseline_rule_id=None):
    from .declarative_temporal_method import TemporalResearchMethod
    from .declarative_archive_contracts import ArchiveFrozenTrainingBinding
    from .declarative_archive_research import ArchiveRelayEvidence
    if (type(consultation_relay) is not ArchiveRelayEvidence or type(ontology_relay) is not ArchiveRelayEvidence
            or type(method) is not TemporalResearchMethod or type(model_binding) is not ArchiveFrozenTrainingBinding
            or (baseline_binding is not None and type(baseline_binding) is not ArchiveFrozenTrainingBinding)
            or (baseline_rule_id is not None and baseline_rule_id!=method.comparison_rule_id)):
        raise ValueError("Require exact archive frozen method and training bindings.")
    scope={}
    for phase,ordinal,error,relay in (("consultation",consultation_attempt_ordinal,consultation_previous_validation_error,consultation_relay),
            ("ontology",ontology_attempt_ordinal,ontology_previous_validation_error,ontology_relay)):
        scope[phase]={"attempt_ordinal":ordinal,"previous_validation_error":error,
            **{name:_encode(getattr(relay,name)) for name in ("request_json","response_json","diagnostic_json")}}
    return {"command":"confirm","claim":_claim_ref(claim),"method":method.model_dump(mode="json"),"scope":scope,
        "model_binding":asdict(model_binding),"model":_encode(model_bytes),
        "baseline_binding":None if baseline_binding is None else asdict(baseline_binding),
        "baseline":None if baseline_bytes is None else _encode(baseline_bytes)}


def _final_command(claim, *, binding,prefinal_relay):
    from .declarative_archive_contracts import ArchiveFinalBinding,archive_final_binding_json
    from .declarative_archive_research import ArchiveRelayEvidence
    if type(binding) is not ArchiveFinalBinding or type(prefinal_relay) is not ArchiveRelayEvidence:
        raise ValueError("Require exact archive final binding and app role relay.")
    return {"command":"final","claim":_claim_ref(claim),"binding":_encode(archive_final_binding_json(binding)),
        "binding_sha256":binding.digest(),"relay":{name:_encode(getattr(prefinal_relay,name)) for name in
            ("request_json","response_json","diagnostic_json")}}


def _confirmation_reply(reply):
    from .declarative_archive_contracts import archive_manifest_from_json,archive_confirmation_receipt_from_json
    return (archive_manifest_from_json(_decode(reply["manifest"],_META_MAX)),
            archive_confirmation_receipt_from_json(_decode(reply["confirmation"],_META_MAX)))


def _final_reply(reply):
    from .declarative_archive_contracts import archive_final_receipt_from_json
    return archive_final_receipt_from_json(_decode(reply["final"],_META_MAX))


class ArchiveEvaluatorWorkerClient:
    """Spawn-safe private one-claim endpoint. No acquisition/held/body access."""
    def __init__(self,pipe,ref):
        self._pipe=pipe
        self._ref=ref

    def _call(self,command):
        if command["claim"]!=self._ref or command["command"] not in {"confirm","final"}:
            raise ValueError("Archive worker endpoint bound to one exact claim.")
        try:
            _send(self._pipe,command)
            return _await_response(self._pipe,command["command"])
        except Exception:
            self.close()
            raise

    def confirm(self,claim,**kwargs):
        return _confirmation_reply(self._call(_confirm_command(claim,**kwargs)))

    def final(self,claim,**kwargs):
        return _final_reply(self._call(_final_command(claim,**kwargs)))

    def close(self):
        self._pipe.close()


class ArchiveAppEvaluatorProcess:
    """One-use private judge. Actual mode requires explicit trusted-host opt-in."""
    def __init__(self,state_dir,registry,*,fixture_only=True):
        if type(fixture_only) is not bool:
            raise ValueError("Archive evaluator requires exact fixture or actual mode.")
        root=Path(state_dir).absolute()
        _private_dir(root.parent)
        config=_registry_config(registry)
        root.mkdir(mode=0o700,exist_ok=False)
        self.state_dir=root
        self.fixture_only=fixture_only
        self._registry=registry
        self._lock=Lock()
        self._worker_bound=False
        self._acquired=False
        ctx=multiprocessing.get_context("spawn")
        self._pipe,child_pipe=ctx.Pipe(duplex=True)
        self._process=ctx.Process(target=_child,args=(child_pipe,config,str(root),fixture_only))
        try:
            self._process.start()
            child_pipe.close()
            if not self._pipe.poll(30):
                raise ValueError("Archive fixture evaluator startup unavailable.")
            ready=_receive(self._pipe)
            expected={"status":"ready","non_dumpable":True,"core_dumps_disabled":True,
                "fixture_only":fixture_only,"custody_mode":"archive_app_owned_process"}
            if ready!=expected:
                raise ValueError("Archive evaluator process hardening not verified.")
            self.boundary=ready
        except BaseException as error:
            try:
                child_pipe.close()
                self.close()
            except Exception:
                pass
            if not isinstance(error,Exception):
                raise
            raise _record_acquisition_failure(root,"archive_acquire_preflight_failed","unknown",
                fixture_only,reserve_call_invoked=False) from None

    def acquire_fixture(self,*,fixture_bytes,**kwargs):
        if not self.fixture_only or type(fixture_bytes) is not bytes or not 0<len(fixture_bytes)<=MAX_DATA_BYTES:
            raise ValueError("Require bounded invented fixture bytes in fixture-only archive mode.")
        return self._acquire(fixture_bytes=fixture_bytes,**kwargs)

    def acquire(self,**kwargs):
        if self.fixture_only:
            raise ValueError("Actual archive acquisition requires explicit actual-mode evaluator.")
        return self._acquire(fixture_bytes=None,**kwargs)

    def _acquire(self, *, source,normalization,descriptor,planning,expected_planning_authority_sha256,
            expected_plan_sha256,expected_role_evidence_sha256,accepted_goal,previous_validation_error,
            request_json,response_json,diagnostic_json,observed_admission_calls,observed_admission_elapsed_seconds,
            planning_deadline_monotonic,approved_publisher_host,fixture_bytes):
        from .declarative_archive_contracts import ArchivePlanningAuthority
        from .declarative_source_intake import normalization_plan_document
        _validate_source_mode(source,self.fixture_only)
        if (type(planning) is not ArchivePlanningAuthority or planning.fixture_only is not self.fixture_only
                or type(descriptor) is not ArchivePublisherDescriptor or type(normalization) is not NormalizationPlan
                or self.fixture_only!=(fixture_bytes is not None)):
            raise ValueError("Require exact archive source, authority, metadata and evaluator mode.")
        with self._lock:
            if self._worker_bound or self._acquired:
                raise ValueError("Archive evaluator acquisition unavailable.")
            if not self._process.is_alive():
                raise self._acquisition_failure(source,expected_plan_sha256,expected_role_evidence_sha256,
                    EvaluatorProcessFailure("acquire","archive_acquire_ipc_failed"))
            try:
                _send(self._pipe,{"command":"acquire","source":asdict(source),"normalization":normalization_plan_document(normalization),
                    "descriptor":descriptor.model_dump(mode="json"),"planning":asdict(planning),
                    "expected_planning_authority_sha256":expected_planning_authority_sha256,
                    "expected_plan_sha256":expected_plan_sha256,"expected_role_evidence_sha256":expected_role_evidence_sha256,
                    "accepted_goal":accepted_goal,"previous_validation_error":previous_validation_error,
                    "request_json":_encode(request_json),"response_json":_encode(response_json),
                    "diagnostic_json":_encode(diagnostic_json),"observed_admission_calls":observed_admission_calls,
                    "observed_admission_elapsed_seconds":observed_admission_elapsed_seconds,
                    "planning_deadline_monotonic":planning_deadline_monotonic,"approved_publisher_host":approved_publisher_host})
                if self.fixture_only:
                    if _await_response(self._pipe,"acquire",ready=True)!={"status":"fixture_body_ready"}:
                        raise ValueError("Archive fixture reservation acknowledgement differs.")
                    _send(self._pipe,{"kind":"archive_fixture","body":_encode(fixture_bytes)})
                response=_await_response(self._pipe,"acquire")
                if set(response)!={"status","kind","metadata","archive_receipt"} or response["kind"]!="admission":
                    raise ValueError("Invalid archive Search admission envelope.")
                metadata=_metadata_from_doc(response["metadata"])
                receipt=archive_source_receipt_from_json(_decode(response["archive_receipt"],_META_MAX))
                proof=receipt.partition_receipt
                if (metadata.source!=source or metadata.normalization!=normalization
                        or metadata.plan_sha256!=expected_plan_sha256 or metadata.descriptor_sha256!=descriptor.descriptor_sha256
                        or proof.role_evidence_sha256!=expected_role_evidence_sha256
                        or verify_archive_source_receipt(receipt,intake_ledger=self._registry._ledgers()[0],
                            expected_receipt_sha256=receipt.receipt_sha256)!=receipt.receipt_sha256):
                    raise ValueError("Archive Search release differs from exact committed source authority.")
                frame=_await_response(self._pipe,"acquire")
                if set(frame)!={"status","kind","indices","body"} or frame["kind"]!="frozen_search":
                    raise ValueError("Invalid archive frozen Search frame.")
                frozen_indices,frozen_csv=tuple(frame["indices"]),_decode(frame["body"],MAX_DATA_BYTES)
                folds=[]
                for fold in proof.folds:
                    slices=[]
                    for side in ("training","validation"):
                        item=_await_response(self._pipe,"acquire")
                        if (set(item)!={"status","kind","fold_id","side","indices","body"} or item["kind"]!="search_fold"
                                or item["fold_id"]!=fold.fold_id or item["side"]!=side):
                            raise ValueError("Invalid archive Search fold.")
                        slices.append((tuple(item["indices"]),_decode(item["body"],MAX_DATA_BYTES)))
                    folds.append(ArchiveFoldMaterialization(fold.fold_id,slices[0][0],slices[1][0],slices[0][1],slices[1][1]))
                try:
                    _deadline_remaining(planning_deadline_monotonic,60.)
                except ValueError:
                    raise EvaluatorProcessFailure("acquire","archive_acquire_deadline_exhausted") from None
                result=ArchiveAdmission(metadata,receipt,tuple(folds),frozen_indices,frozen_csv)
                self._acquired=True
                return result
            except BaseException as error:
                # Kill/join the private child first. Never release partial
                # Search frames or close/reacquire an unowned source attempt.
                try:
                    self._stop_child()
                except Exception:
                    pass
                if not isinstance(error,Exception):
                    raise
                raise self._acquisition_failure(source,expected_plan_sha256,expected_role_evidence_sha256,error) from None

    def _acquisition_failure(self,source,plan_sha256,role_evidence_sha256,error):
        # Reconcile only exact durable metadata after a child exit. A pipe
        # timeout/loss after commit is not a failed body fetch or unattempted
        # source. A conflicting identity, unverifiable store or live process
        # is conservatively unknown.
        status="unknown"
        try:
            if not self._process.is_alive():
                status=_source_ledger_status(self._registry._ledgers()[0],source,
                    {"plan_sha256":plan_sha256,"role_evidence_sha256":role_evidence_sha256})
        except Exception:
            pass
        record=_read_acquisition_failure(self.state_dir,self.fixture_only)
        if record is not None:
            return EvaluatorProcessFailure("acquire",record["error_code"],status,True)
        code=error.error_code if (isinstance(error,EvaluatorProcessFailure) and error.stage=="acquire"
            and error.error_code in ARCHIVE_ACQUIRE_ERROR_CODES) else "archive_acquire_ipc_failed"
        return _record_acquisition_failure(self.state_dir,code,status,self.fixture_only)

    def _call(self,command):
        with self._lock:
            if not self._acquired or not self._process.is_alive():
                raise EvaluatorProcessFailure(command["command"],"evaluator_unavailable")
            try:
                _send(self._pipe,command)
                return _await_response(self._pipe,command["command"])
            except BaseException:
                self._stop_child()
                raise

    def confirm(self,claim,**kwargs):
        return _confirmation_reply(self._call(_confirm_command(claim,**kwargs)))

    def final(self,claim,**kwargs):
        result=_final_reply(self._call(_final_command(claim,**kwargs)))
        self._process.join(10)
        return result

    def bind_worker(self,claim):
        from .declarative_archive_contracts import verify_archive_claim
        ref=_claim_ref(claim)
        verify_archive_claim(self._registry,**ref)
        with self._lock:
            if not self._acquired or self._worker_bound or not self._process.is_alive():
                raise ValueError("Archive evaluator worker endpoint unavailable.")
            self._worker_bound=True
            host,worker=multiprocessing.get_context("spawn").Pipe(duplex=True)
            self._bridge_pipe=host
            self._bridge_thread=Thread(target=self._bridge,args=(host,ref),daemon=True)
            self._bridge_thread.start()
        return ArchiveEvaluatorWorkerClient(worker,ref)

    def _bridge(self,host,ref):
        phase="unknown"
        try:
            while True:
                command=_receive(host)
                phase=command.get("command")
                if phase not in {"confirm","final"} or command.get("claim")!=ref:
                    raise EvaluatorProcessFailure(phase,"evaluator_protocol_failed")
                _send(host,self._call(command))
                if phase=="final":
                    return
        except EvaluatorProcessFailure as error:
            try:_send(host,error.envelope())
            except Exception:pass
        except Exception:
            try:_send(host,EvaluatorProcessFailure(phase,"evaluator_protocol_failed").envelope())
            except Exception:pass
        finally:
            host.close()
            self.close()

    def _stop_child(self):
        if hasattr(self,"_pipe"):
            self._pipe.close()
        if hasattr(self,"_process") and self._process.pid is not None:
            self._process.join(1)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(5)

    def close(self):
        if hasattr(self,"_bridge_pipe"):
            self._bridge_pipe.close()
        self._stop_child()

    def __enter__(self):
        return self

    def __exit__(self,*unused):
        self.close()


def load_committed_archive_evaluation(state_dir,registry,project_id):
    """Keyless metadata/aggregate recovery, never reads a protected body."""
    from .declarative_archive_contracts import (
        ArchivePlanningAuthority,ArchiveScopeLock,verify_archive_claim,archive_claimed_for_publication,
        archive_manifest_from_json,archive_final_binding_from_json,
        archive_confirmation_receipt_from_json,archive_final_receipt_from_json,
        verify_archive_manifest,verify_archive_confirmation_receipt,verify_archive_final_receipt,
    )
    from .declarative_temporal_method import TemporalResearchMethod
    from .declarative_archive_frozen import read_archive_frozen_manifest,read_archive_baseline_manifest
    from .declarative_archive_research import (
        ArchiveRelayEvidence,build_archive_prefinal_packet,verify_archive_choice_evidence,
    )
    root=Path(state_dir).absolute()
    _private_dir(root)
    intake,confirmation_ledger,final_ledger=registry._ledgers()
    def read(name,limit=_META_MAX):
        return judge._read_body(root/name,limit)
    ref=_llm_json.loads(read("admission_claim.json"))
    if ref.get("project_id")!=project_id:
        raise ValueError("Archive committed project identity differs.")
    authority=verify_archive_claim(registry,handle=ref["handle"],claim_id=ref["claim_id"],
                                   authority_sha256=ref["authority_sha256"])
    publication=archive_claimed_for_publication(registry,project_id)
    if publication.authority!=authority or publication.claim_id!=ref["claim_id"]:
        raise ValueError("Archive committed publication claim differs.")
    proof=archive_partition_receipt_from_json(read("dev_receipt.json"))
    source_binding=archive_source_receipt_from_json(read("source_receipt.json"))
    if (proof!=authority.dev_receipt or source_binding!=authority.receipt
            or verify_archive_source_receipt(source_binding,intake_ledger=intake,
                expected_receipt_sha256=authority.receipt.receipt_sha256)!=source_binding.receipt_sha256):
        raise ValueError("Archive committed source and partition receipts differ.")
    details=_llm_json.loads(read("archive_admission.json"))
    planning=ArchivePlanningAuthority(**details["planning"])
    descriptor=ArchivePublisherDescriptor.model_validate(details["descriptor"])
    evidence=verify_archive_admission_evidence(descriptor=descriptor,accepted_goal=details["accepted_goal"],
        attempt_ordinal=details["observed_admission_calls"],previous_validation_error=details["previous_validation_error"],
        expected_planning_authority_sha256=planning.planning_authority_sha256,
        expected_model=planning.model,expected_effort=planning.effort,
        request_json=read("admission_request_json",2_000_000),
        response_json=read("admission_response_json",6*planning.max_response_bytes+4096),
        diagnostic_json=read("admission_diagnostic_json",16_384))
    if (planning!=authority.planning or descriptor!=authority.scope_lock.descriptor
            or evidence.proposal.plan!=authority.scope_lock.plan
            or evidence.role_evidence_sha256!=authority.role_evidence_sha256
            or authority.scope_lock!=ArchiveScopeLock.from_plan_descriptor(plan=evidence.proposal.plan,descriptor=descriptor)
            or details["observed_admission_calls"]!=authority.admission_calls):
        raise ValueError("Archive committed planning evidence differs.")
    metadata=_metadata_from_doc(_llm_json.loads(read("source_metadata.json")))
    if (metadata.source!=source_binding.source or metadata.plan_sha256!=authority.plan_sha256
            or metadata.descriptor_sha256!=authority.planning.descriptor_sha256
            or details["fixture_only"] is not authority.fixture_only):
        raise ValueError("Archive committed source metadata differs.")
    checked=validate_archive_source_metadata(descriptor,authority.scope_lock.plan,source=metadata.source,
        normalization=metadata.normalization,expected_descriptor_sha256=authority.planning.descriptor_sha256,
        expected_plan_sha256=authority.plan_sha256,expected_source_binding_sha256=authority.planning.source_binding_sha256)
    if checked!=metadata:
        raise ValueError("Archive committed normalization differs.")
    scope_evidence=_read_scope_relays(read,authority,descriptor,authority.scope_lock.plan,details["accepted_goal"])
    manifest=archive_manifest_from_json(read("manifest.json"))
    if manifest.scope_evidence_sha256!=_scope_evidence_sha256(scope_evidence):
        raise ValueError("Archive committed scope evidence differs from its frozen manifest.")
    binding=archive_final_binding_from_json(read("final_binding.json"))
    method=TemporalResearchMethod.model_validate(_llm_json.loads(read("method.json")))
    if method!=authority.scope_lock.plan.method:
        raise ValueError("Archive committed method differs from plan.")
    model_bytes=read("model.json",_MODEL_MAX)
    baseline_bytes=None if manifest.baseline_sha256 is None else read("baseline.json",_BASELINE_MAX)
    verify_archive_manifest(manifest,authority=authority,method=method,expected_manifest_sha256=manifest.digest(),
        model_bytes=model_bytes,baseline_bytes=baseline_bytes)
    read_archive_frozen_manifest(model_bytes,manifest.model_sha256,manifest.model_binding)
    if baseline_bytes is not None:
        read_archive_baseline_manifest(baseline_bytes,manifest.baseline_sha256,manifest.baseline_binding)
    confirmation=archive_confirmation_receipt_from_json(read("confirmation.json"))
    result=archive_final_receipt_from_json(read("final.json"))
    source=source_binding.source
    custody=CustodyContext(final_ledger,source.family,source.edition,source.aliases,source_binding.holdout_alias_digests)
    verify_archive_confirmation_receipt(confirmation,manifest=manifest,method=method,
        confirmation_ledger=confirmation_ledger,expected_receipt_sha256=binding.confirmation_receipt_sha256)
    verify_archive_final_receipt(result,manifest=manifest,binding=binding,method=method,authority=authority,
        custody=custody,confirmation_ledger=confirmation_ledger,confirmation_receipt=confirmation,
        expected_receipt_sha256=result.receipt_sha256)
    relay=ArchiveRelayEvidence(read("prefinal_request_json",2_000_000),
        read("prefinal_response_json",6*authority.max_response_bytes+4096),read("prefinal_diagnostic_json",16_384))
    packet=build_archive_prefinal_packet(plan=authority.scope_lock.plan,method=method,manifest=manifest,
        confirmation=confirmation,expected_manifest_sha256=manifest.digest(),
        expected_confirmation_receipt_sha256=confirmation.receipt_sha256,
        expected_research_authority_sha256=authority.authority_sha256)
    choice=verify_archive_choice_evidence(packet,relay,expected_model=authority.model,expected_effort=authority.effort)
    if (choice.choice_sha256!=binding.prefinal_choice_sha256 or choice.request_sha256!=binding.prefinal_request_sha256
            or choice.relay_evidence_sha256!=binding.prefinal_relay_evidence_sha256
            or choice.decision.get("action")!="evaluate_frozen"):
        raise ValueError("Archive committed prefinal choice differs.")
    return {"manifest":manifest,"binding":binding,"method":method,"dev_receipt":proof,
        "source_receipt":source_binding,"final_source_binding":source_binding,"model_bytes":model_bytes,"baseline_bytes":baseline_bytes,
        "confirmation":confirmation,"final":result,"confirmation_receipt_sha256":confirmation.receipt_sha256,
        "receipt_sha256":result.receipt_sha256}
