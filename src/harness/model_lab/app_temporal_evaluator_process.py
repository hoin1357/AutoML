"""Inactive fixture-only chronological evaluator process.

Only the private app host may create this child with two explicitly synthetic
publisher-separated bodies, an independently approved planning authority and
the exact app relay evidence. No network acquisition, real-source mode, or
legacy evaluator route is added. The child validates metadata before taking
the existing one-shot v1 final-source reservation; only then accepts invented
bodies. Full development and Confirmation stay inside the hardened child;
held bytes are sealed under a child-only key. Only exact Search snapshots and
their private Search membership commitments cross to the app worker.

The child's evaluator verifies the exact typed claim, method and frozen
numeric model. Confirmation and Final consume their separate existing
durable evaluation reservations, with Final opening the sealed held source
only after its reservation. There is no re-fit, source retry or key recovery.
Same-UID process separation is not an adversarial OS/account boundary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import csv
import io
import math
import multiprocessing
import os
from pathlib import Path
import secrets
from threading import Lock, Thread
from time import monotonic
from urllib.parse import urlsplit

import numpy as np

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import LedgerState, CustodyContext
from harness.evaluator_failure import EvaluatorProcessFailure
from harness.source_intake_reservation import ApprovedSource, SourceIntakeReceipt
from .app_evaluator_process import (
    _encode, _decode, _private_dir, _write_once, _harden_child, _registry_config,
    _open_registry, _send, _receive, _receipt,
)
from .declarative_source_intake import NormalizationPlan, _normalize, _store_sealed, _preflight_destination
from .declarative_source_vault import verify_vault_available, seal_source, open_committed_source
from .declarative_temporal_plan import TemporalPublisherDescriptor, verify_temporal_admission_evidence, MAX_TEMPORAL_PLAN_ATTEMPTS
from .declarative_temporal_partition import materialize_temporal_dev_partitions, parse_temporal_numeric
from .declarative_temporal_receipt import (
    TemporalDevReceipt, TemporalFinalSourceBinding, temporal_dev_receipt_json,
    temporal_dev_receipt_from_json, temporal_final_source_binding_json, temporal_final_source_binding_from_json,
    bind_temporal_final_source,
)
from .declarative_temporal_source import (
    TemporalSourceMetadata, TemporalSourceGateRejected, validate_temporal_source_metadata, validate_temporal_development_body,
    validate_temporal_final_body,
)
from .declarative_limits import MAX_DATA_BYTES
from . import declarative_judge as judge
from .declarative_sealed_receiver import PrefinalRelayEvidence
from .declarative_final_choice import build_final_choice

_MODEL_MAX = 16*1024*1024
_BASELINE_MAX = 1024*1024
_META_MAX = 4*1024*1024
_SEALED_MAX = 2*MAX_DATA_BYTES+8192
_LOCAL_TIMEOUT = 180


def _deadline_remaining(deadline, minimum=0.):
    if type(deadline) not in (int,float) or not math.isfinite(deadline):
        raise ValueError("Require original admitted temporal research deadline.")
    remaining = deadline-monotonic()
    if remaining <= 0 or remaining < minimum:
        raise ValueError("Temporal research deadline lacks remaining time.")
    return remaining


def _source(doc):
    values = dict(doc)
    if type(values.get("aliases")) is not list:
        raise ValueError("Invalid fixture source aliases.")
    values["aliases"] = tuple(values["aliases"])
    return ApprovedSource(**values)


def _normalizer(doc):
    values = dict(doc)
    if type(values.get("columns")) is not list:
        raise ValueError("Invalid fixture schema.")
    values["columns"] = tuple(values["columns"])
    return NormalizationPlan(**values)


def _metadata_from_doc(doc):
    return TemporalSourceMetadata(
        _source(doc["development_source"]),_source(doc["final_source"]),
        _normalizer(doc["development_normalization"]),_normalizer(doc["final_normalization"]),
        doc["descriptor_sha256"],doc["plan_sha256"])


def _synthetic_pair(development_source,final_source):
    return all(type(source) is ApprovedSource and all(value.startswith("synthetic:")
        for value in (source.family,source.edition,*source.aliases))
        for source in (development_source,final_source))


def _metadata_options(command):
    from .declarative_temporal_contracts import TemporalPlanningAuthority
    planning = TemporalPlanningAuthority(**command["planning"])
    descriptor = TemporalPublisherDescriptor.model_validate(command["descriptor"])
    ds,hs = _source(command["development_source"]),_source(command["final_source"])
    dn,hn = _normalizer(command["development_normalization"]),_normalizer(command["final_normalization"])
    if (not _synthetic_pair(ds,hs)
            or planning.planning_authority_sha256 != command["expected_planning_authority_sha256"]
            or planning.development_source_binding_sha256 != ds.binding_sha256
            or planning.final_source_binding_sha256 != hs.binding_sha256
            or planning.descriptor_sha256 != descriptor.descriptor_sha256
            or urlsplit(ds.locator).hostname != command["approved_development_host"]
            or urlsplit(hs.locator).hostname != command["approved_final_host"]
            or canonical_sha256(command["accepted_goal"]) != planning.accepted_goal_sha256
            or type(command["observed_admission_calls"]) is not int
            or not 1 <= command["observed_admission_calls"] <= MAX_TEMPORAL_PLAN_ATTEMPTS
            or planning.max_calls-command["observed_admission_calls"] < 6
            or type(command["observed_admission_elapsed_seconds"]) not in (int,float)
            or not math.isfinite(command["observed_admission_elapsed_seconds"])
            or not 0 <= command["observed_admission_elapsed_seconds"] < planning.max_seconds
            or _deadline_remaining(command["planning_deadline_monotonic"],60.) >
                planning.max_seconds-command["observed_admission_elapsed_seconds"]):
        raise ValueError("Temporal fixture authority or original research budget differs.")
    wires = {name:_decode(command[name],limit) for name,limit in (
        ("request_json",2_000_000),("response_json",6*planning.max_response_bytes+4096),("diagnostic_json",16_384))}
    evidence = verify_temporal_admission_evidence(
        descriptor=descriptor,accepted_goal=command["accepted_goal"],
        attempt_ordinal=command["observed_admission_calls"],previous_validation_error=command["previous_validation_error"],
        expected_planning_authority_sha256=command["expected_planning_authority_sha256"],
        expected_model=planning.model,expected_effort=planning.effort,**wires)
    proposal = evidence.proposal
    if (proposal.action != "propose" or proposal.plan is None
            or proposal.plan.plan_sha256 != command["expected_plan_sha256"]
            or evidence.role_evidence_sha256 != command["expected_role_evidence_sha256"]
            or len(_llm_json.loads(wires["response_json"])["raw_response"].encode("utf-8")) > planning.max_response_bytes):
        raise ValueError("Temporal fixture differs from its exact explicit role proposal.")
    plan = proposal.plan
    metadata = validate_temporal_source_metadata(descriptor,plan,
        development_source=ds,final_source=hs,development_normalization=dn,final_normalization=hn,
        expected_descriptor_sha256=planning.descriptor_sha256,expected_plan_sha256=command["expected_plan_sha256"],
        expected_development_source_binding_sha256=planning.development_source_binding_sha256,
        expected_final_source_binding_sha256=planning.final_source_binding_sha256)
    return planning,descriptor,plan,metadata,evidence,wires


@dataclass(frozen=True,repr=False)
class TemporalSearchFold:
    fold_id: str
    training_indices: tuple[int,...]
    validation_indices: tuple[int,...]
    training_csv: bytes
    validation_csv: bytes


@dataclass(frozen=True,repr=False)
class TemporalFixtureAdmission:
    """Private trusted host delivery, with exact admitted Search data only."""
    metadata: TemporalSourceMetadata
    dev_receipt: TemporalDevReceipt
    final_source_binding: TemporalFinalSourceBinding
    folds: tuple[TemporalSearchFold,...]
    frozen_search_indices: tuple[int,...]
    frozen_search_csv: bytes

    @property
    def search_release(self):
        from .declarative_temporal_numeric import TemporalSearchRelease
        from .declarative_temporal_receipt import TemporalFoldMaterialization
        folds=tuple(TemporalFoldMaterialization(f.fold_id,f.training_indices,f.validation_indices,
            f.training_csv,f.validation_csv) for f in self.folds)
        return TemporalSearchRelease(self.dev_receipt,folds,self.frozen_search_csv,self.frozen_search_indices)

    def __post_init__(self):
        receipt = self.dev_receipt
        if (type(receipt) is not TemporalDevReceipt or type(self.final_source_binding) is not TemporalFinalSourceBinding
                or type(self.metadata) is not TemporalSourceMetadata
                or self.final_source_binding.dev_receipt_sha256 != receipt.receipt_sha256
                or self.final_source_binding.development_source != self.metadata.development_source
                or self.final_source_binding.final_receipt.source != self.metadata.final_source
                or self.final_source_binding.plan_sha256 != self.metadata.plan_sha256
                or type(self.folds) is not tuple or len(self.folds) != len(receipt.folds)
                or type(self.frozen_search_csv) is not bytes
                or sha256(self.frozen_search_csv) != receipt.frozen_search.csv_sha256
                or type(self.frozen_search_indices) is not tuple
                or canonical_sha256(list(self.frozen_search_indices)) != receipt.frozen_search.membership_sha256):
            raise ValueError("Invalid temporal fixture Search delivery.")
        for fold,proof in zip(self.folds,receipt.folds,strict=True):
            if (type(fold) is not TemporalSearchFold or fold.fold_id != proof.fold_id
                    or sha256(fold.training_csv) != proof.training.csv_sha256
                    or sha256(fold.validation_csv) != proof.validation.csv_sha256
                    or canonical_sha256(list(fold.training_indices)) != proof.training.membership_sha256
                    or canonical_sha256(list(fold.validation_indices)) != proof.validation.membership_sha256):
                raise ValueError("Temporal Search fold delivery differs from its private receipt.")


def _consume_fixture(pipe, kind):
    frame = _receive(pipe)
    if type(frame) is not dict or set(frame) != {"kind","body"} or frame["kind"] != kind:
        raise ValueError("Invalid bounded synthetic source body frame.")
    return _decode(frame["body"],MAX_DATA_BYTES)


def _send_search(pipe, metadata, parts, binding):
    # One bounded frame per binary slice; do not encode repeated fold bytes
    # into one unbounded JSON message. Receipt committed before any release.
    _send(pipe,{"status":"ok","kind":"admission","metadata":asdict(metadata),
        "dev_receipt":_encode(temporal_dev_receipt_json(parts.receipt)),
        "final_binding":_encode(temporal_final_source_binding_json(binding))})
    _send(pipe,{"status":"ok","kind":"frozen_search","indices":list(parts.frozen_search_indices),
        "body":_encode(parts.frozen_search_csv)})
    for fold in parts.folds:
        for side,indices,raw in (("training",fold.training_indices,fold.training_csv),
                                 ("validation",fold.validation_indices,fold.validation_csv)):
            _send(pipe,{"status":"ok","kind":"search_fold","fold_id":fold.fold_id,"side":side,
                "indices":list(indices),"body":_encode(raw)})


def _acquire_in_child(pipe, root, intake, key, command):
    planning,descriptor,plan,metadata,evidence,wires = _metadata_options(command)
    verify_vault_available(key)
    _preflight_destination(root)
    deadline = command["planning_deadline_monotonic"]
    _deadline_remaining(deadline,60.)
    # Reserve original v1 final publisher identity before accepting/reading
    # either fixture body. This is the only source custody reservation; no
    # DEV family duplicate or alternate ledger is created.
    attempt = intake.reserve(metadata.final_source)
    try:
        _send(pipe,{"status":"fixture_body_ready"})
        dev_raw = _consume_fixture(pipe,"development_fixture")
        held_raw = _consume_fixture(pipe,"final_fixture")
        _deadline_remaining(deadline,60.)
        dev_raw_sha = sha256(dev_raw)
        dev = _normalize(dev_raw,metadata.development_normalization)
        parts = materialize_temporal_dev_partitions(dev,plan,
            expected_development_sha256=sha256(dev),expected_plan_sha256=plan.plan_sha256,
            descriptor_sha256=descriptor.descriptor_sha256,role_evidence_sha256=evidence.role_evidence_sha256)
        validate_temporal_development_body(dev,plan,descriptor,metadata,parts.receipt,
            expected_metadata_sha256=metadata.metadata_sha256,
            expected_dev_receipt_sha256=parts.receipt.receipt_sha256)
        held = _normalize(held_raw,metadata.final_normalization)
        # This is mechanical publisher normalization only, not final body
        # temporal validation or score. The actual held plaintext is not
        # inspected by planning, DEV checks, worker or model roles.
        sealed = seal_source(raw_bytes=held_raw,normalized_bytes=held,key=key,
            source_binding_sha256=metadata.final_source.binding_sha256,intake_attempt_id=attempt)
        _store_sealed(root/"source.sealed",sealed.artifact)
        receipt = intake.commit(metadata.final_source,attempt,retrieved_locator=metadata.final_source.locator,
            raw_sha256=sealed.raw_sha256,normalized_sha256=sealed.normalized_sha256,
            custody_artifact_sha256=sealed.custody_artifact_sha256)
        if intake.verify_receipt(receipt)!=receipt.receipt_sha256:
            raise ValueError("Temporal source commit readback differs.")
        aliases=() if receipt.raw_sha256==receipt.normalized_sha256 else (receipt.raw_sha256,)
        binding=bind_temporal_final_source(parts.receipt,plan,
            expected_dev_receipt_sha256=parts.receipt.receipt_sha256,expected_plan_sha256=plan.plan_sha256,
            development_source=metadata.development_source,development_raw_sha256=dev_raw_sha,
            final_receipt=receipt,holdout_alias_digests=aliases)
        _write_once(root/"dev_receipt.json",temporal_dev_receipt_json(parts.receipt))
        _write_once(root/"final_source_binding.json",temporal_final_source_binding_json(binding))
        _write_once(root/"source_receipt.json",json_bytes(asdict(receipt)))
        _write_once(root/"source_metadata.json",json_bytes(asdict(metadata)))
        for name,raw in wires.items():
            _write_once(root/("admission_"+name),raw)
        elapsed=planning.max_seconds-_deadline_remaining(deadline,60.)
        details={"planning":asdict(planning),"descriptor":descriptor.model_dump(mode="json"),
            "plan":plan.model_dump(mode="json"),"accepted_goal":command["accepted_goal"],
            "previous_validation_error":command["previous_validation_error"],
            "observed_admission_calls":command["observed_admission_calls"],
            "prebody_elapsed_seconds":command["observed_admission_elapsed_seconds"],
            "admission_elapsed_floor":elapsed,"planning_deadline_monotonic":deadline}
        _write_once(root/"temporal_admission.json",json_bytes(details))
        _deadline_remaining(deadline,60.)
        _send_search(pipe,metadata,parts,binding)
        # Retain full normalized DEV and private C only in the judge; no
        # held/raw plaintext travels into the returned child state.
        return planning,descriptor,plan,metadata,parts.receipt,binding,dev,parts.confirmation_csv,details,wires
    except Exception:
        try:
            if intake.state(metadata.final_source).status=="reserved":
                intake.close_without_receipt(metadata.final_source,attempt)
        except Exception:
            pass
        raise ValueError("Temporal fixture source attempt failed; no retry.") from None


def _claim_ref(claim):
    from .declarative_temporal_contracts import TemporalClaimedHost
    if type(claim) is not TemporalClaimedHost:
        raise ValueError("Require exact temporal fixture launch claim.")
    return {"handle":claim.handle,"claim_id":claim.claim_id,"authority_sha256":claim.authority.authority_sha256}


def _verify_child_claim(registry, ref, admitted):
    from .declarative_temporal_contracts import verify_temporal_claim, TemporalScopeLock
    authority=verify_temporal_claim(registry,**ref)
    planning,descriptor,plan,metadata,receipt,binding,dev,confirmation,details,wires=admitted
    if (authority.planning!=planning or authority.scope_lock!=TemporalScopeLock.from_plan_descriptor(plan=plan,descriptor=descriptor)
            or authority.dev_receipt!=receipt or authority.final_binding!=binding
            or authority.admission_calls!=details["observed_admission_calls"]
            or not details["prebody_elapsed_seconds"]<=details["admission_elapsed_floor"]<=authority.admission_elapsed_seconds
            or not authority.fixture_only or not authority.final_capable):
        raise ValueError("Temporal claim differs from the independently admitted child source.")
    _deadline_remaining(details["planning_deadline_monotonic"])
    return authority


def _feature_view(raw, plan, selected_features):
    """Judge-only label-free predictor input and separate observed outcomes."""
    rows=[]
    targets=[]
    with io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8-sig",newline="") as stream:
        reader=csv.reader(stream,strict=True)
        header=next(reader)
        positions=[header.index(name) for name in selected_features]
        target=header.index(plan.target_col)
        for row in reader:
            features=[row[pos] for pos in positions]
            for value in features:
                parse_temporal_numeric(value)
            rows.append(features)
            targets.append(parse_temporal_numeric(row[target]))
    out=io.StringIO(newline="")
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow(selected_features)
    writer.writerows(rows)
    return out.getvalue().encode(),np.asarray(targets,dtype=float)


def _score(raw, plan, method, manifest, model_bytes, baseline_bytes):
    from .declarative_temporal_numeric import score_temporal_metric
    from .declarative_temporal_frozen import predict_temporal_frozen,predict_temporal_baseline,read_temporal_frozen_manifest
    selected=read_temporal_frozen_manifest(model_bytes,manifest.model_sha256,manifest.model_binding)["feature_cols"]
    features,targets=_feature_view(raw,plan,selected)
    predictions=predict_temporal_frozen(model_bytes,manifest.model_sha256,manifest.model_binding,features)
    score=float(score_temporal_metric(method.metric_id,targets,predictions))
    baseline_score=None
    if baseline_bytes is not None:
        baseline=predict_temporal_baseline(baseline_bytes,manifest.baseline_sha256,manifest.baseline_binding,len(targets))
        baseline_score=float(score_temporal_metric(method.metric_id,targets,baseline))
    return len(targets),score,baseline_score


def _commit_result(ledger,frozen,attempt,path,raw):
    _write_once(path,raw)
    digest=sha256(raw)
    if ledger.finish(frozen,attempt,result_sha256=digest)!=LedgerState("committed",digest):
        raise ValueError("Temporal result commit not verified.")
    return digest


def _close_failed(ledger,frozen,attempt):
    try:
        if ledger.state(frozen).status=="reserved":
            ledger.finish(frozen,attempt)
    except Exception:
        pass
    try:
        return ledger.state(frozen).status
    except Exception:
        return "unknown"


def _final_failure(root,ledger,frozen,attempt,binding,code,*,temporal_reason=None):
    status=_close_failed(ledger,frozen,attempt)
    record={"schema_version":"temporal-sealed-final-failure.v3","phase":"holdout",
        "error_code":code,"ledger_status":status,"fixture_only":True,
        "retry_permitted":False,"score_committed":False if status=="closed_without_result" else None,
        "final_binding_sha256":binding.digest()}
    if temporal_reason is not None:
        # Private fixed technical category only. No row/clock value, count,
        # identifier, target, source path or protected exception text.
        record["temporal_reason"]=temporal_reason
    recorded=False
    try:
        _write_once(root/"final.failure.json",json_bytes(record))
        recorded=True
    except Exception:
        pass
    return EvaluatorProcessFailure("final",code,status,recorded)


def _validate_training_binding(binding, authority, method, *, kind):
    from .declarative_temporal_contracts import TemporalFrozenTrainingBinding
    receipt=authority.dev_receipt
    if (type(binding) is not TemporalFrozenTrainingBinding or binding.artifact_kind!=kind
            or binding.source_sha256!=receipt.development_sha256
            or binding.training_sha256!=receipt.frozen_search.csv_sha256
            or binding.training_membership_sha256!=receipt.frozen_search.membership_sha256
            or binding.training_rows!=receipt.frozen_search.rows
            or binding.plan_sha256!=receipt.plan_sha256 or binding.descriptor_sha256!=receipt.descriptor_sha256
            or binding.role_evidence_sha256!=receipt.role_evidence_sha256
            or binding.dev_receipt_sha256!=receipt.receipt_sha256
            or binding.authority_sha256!=authority.authority_sha256 or binding.method_sha256!=method.method_sha256):
        raise ValueError("Frozen temporal training differs from the exact Search and method commitment.")


def _confirmation_in_child(root, registry, intake, confirmation_ledger, final_ledger, admitted, command):
    from .declarative_temporal_contracts import (
        TemporalFrozenTrainingBinding,TemporalJudgeManifest,
        temporal_manifest_json,verify_temporal_manifest,build_temporal_confirmation_receipt,temporal_confirmation_receipt_json,
    )
    from .declarative_temporal_method import TemporalResearchMethod,validate_temporal_method
    from .declarative_temporal_frozen import read_temporal_frozen_manifest,read_temporal_baseline_manifest
    ref=command["claim"]
    authority=_verify_child_claim(registry,ref,admitted)
    _,descriptor,plan,metadata,dev_receipt,source_binding,dev,confirmation,_,_=admitted
    method=validate_temporal_method(TemporalResearchMethod.model_validate(command["method"]))
    candidate=TemporalFrozenTrainingBinding(**command["model_binding"])
    model_bytes=_decode(command["model"],_MODEL_MAX)
    baseline_binding=None if command["baseline_binding"] is None else TemporalFrozenTrainingBinding(**command["baseline_binding"])
    baseline_bytes=None if command["baseline"] is None else _decode(command["baseline"],_BASELINE_MAX)
    if (baseline_binding is None)!=(baseline_bytes is None) or (baseline_bytes is None)!=(method.comparison_rule_id is None):
        raise ValueError("Exact registered temporal comparator required.")
    _validate_training_binding(candidate,authority,method,kind="candidate")
    info=read_temporal_frozen_manifest(model_bytes,sha256(model_bytes),candidate)
    if (not info["feature_cols"] or not set(info["feature_cols"])<=set(plan.feature_cols)
            or info["target_col"]!=plan.target_col
            or info["metric_id"]!=method.metric_id or info["seed"]!=method.seed
            or info["training_rows"]!=dev_receipt.frozen_search.rows):
        raise ValueError("Temporal frozen model manifest differs from the exact role method and plan.")
    if baseline_binding is not None:
        _validate_training_binding(baseline_binding,authority,method,kind="baseline")
        baseline_info=read_temporal_baseline_manifest(baseline_bytes,sha256(baseline_bytes),baseline_binding)
        if (baseline_info["rule_id"]!=method.comparison_rule_id or baseline_info["metric_id"]!=method.metric_id
                or baseline_info["training_rows"]!=dev_receipt.frozen_search.rows
                or baseline_info["seed"]!=method.seed):
            raise ValueError("Temporal frozen comparator differs from the exact named method.")
    source=source_binding.final_receipt.source
    manifest=TemporalJudgeManifest(authority_sha256=authority.authority_sha256,
        final_source_binding_sha256=source_binding.binding_sha256,dev_receipt_sha256=dev_receipt.receipt_sha256,
        plan_sha256=plan.plan_sha256,method_sha256=method.method_sha256,
        model_binding=candidate,model_sha256=sha256(model_bytes),
        baseline_binding=baseline_binding,baseline_sha256=None if baseline_bytes is None else sha256(baseline_bytes),
        baseline_rule_id=method.comparison_rule_id,confirmation_sha256=dev_receipt.confirmation.csv_sha256,
        confirmation_rows=dev_receipt.confirmation.rows,holdout_sha256=source_binding.holdout_sha256,
        holdout_alias_digests=source_binding.holdout_alias_digests,family=source.family,edition=source.edition,
        aliases=source.aliases,intake_store_id=intake.store_id,
        confirmation_store_id=confirmation_ledger.store_id,final_store_id=final_ledger.store_id)
    verify_temporal_manifest(manifest,authority=authority,method=method,expected_manifest_sha256=manifest.digest(),
        model_bytes=model_bytes,baseline_bytes=baseline_bytes)
    if sha256(confirmation)!=manifest.confirmation_sha256:
        raise ValueError("Private Confirmation bytes differ from the frozen manifest.")
    intake.verify_receipt(source_binding.final_receipt)
    _preflight_destination(root)
    for name,value in (("admission_claim.json",json_bytes({**ref,"project_id":authority.project_id})),
        ("manifest.json",temporal_manifest_json(manifest)),("method.json",json_bytes(method.model_dump(mode="json"))),
        ("model.json",model_bytes)):
        _write_once(root/name,value)
    if baseline_bytes is not None:
        _write_once(root/"baseline.json",baseline_bytes)
    frozen=manifest.frozen("confirmation",manifest.digest())
    attempt=confirmation_ledger.reserve(frozen)
    try:
        # First numeric inspection/inference of Confirmation happens here,
        # after its durable reservation. No fitting in the judge.
        rows,score,baseline_score=_score(confirmation,plan,method,manifest,model_bytes,baseline_bytes)
        result=build_temporal_confirmation_receipt(manifest,method,confirmation_ledger=confirmation_ledger,
            score=score,rows=rows,baseline_score=baseline_score)
        raw=temporal_confirmation_receipt_json(result)
    except Exception:
        status=_close_failed(confirmation_ledger,frozen,attempt)
        raise EvaluatorProcessFailure("confirm","evaluator_confirm_failed",
            status) from None
    # Storage/commit uncertainty remains spent, not a retry instruction.
    proof=_commit_result(confirmation_ledger,frozen,attempt,root/"confirmation.json",raw)
    return ref,manifest,method,model_bytes,baseline_bytes,result,proof


def _final_in_child(root,registry,intake,confirmation_ledger,final_ledger,key,admitted,confirmed,command):
    from .declarative_temporal_contracts import (
        temporal_final_binding_from_json,temporal_final_binding_json,build_temporal_final_receipt,temporal_final_receipt_json,
        temporal_confirmation_receipt_json,verify_temporal_confirmation_receipt,verify_temporal_manifest,
    )
    from .declarative_temporal_research import (
        TemporalRelayEvidence,build_temporal_prefinal_packet,verify_temporal_choice_evidence,
    )
    ref,manifest,method,model_bytes,baseline_bytes,confirmation,proof=confirmed
    if command["claim"]!=ref:
        raise ValueError("Exact previously confirmed temporal claim required.")
    authority=_verify_child_claim(registry,ref,admitted)
    _,descriptor,plan,metadata,dev_receipt,source_binding,dev,_,_,_=admitted
    binding=temporal_final_binding_from_json(_decode(command["binding"],_META_MAX))
    if (binding.digest()!=command["binding_sha256"] or binding.manifest_sha256!=manifest.digest()
            or binding.authority_sha256!=authority.authority_sha256
            or binding.final_source_binding_sha256!=source_binding.binding_sha256
            or binding.confirmation_receipt_sha256!=proof
            or binding.requested_model!=authority.model or binding.requested_effort!=authority.effort
            or binding.candidate_id!=manifest.candidate_id or binding.baseline_id!=manifest.baseline_id
            or not confirmation.confirmation_passed):
        raise ValueError("Temporal final binding differs from the exact eligible frozen candidate.")
    verify_temporal_manifest(manifest,authority=authority,method=method,expected_manifest_sha256=manifest.digest(),
        model_bytes=model_bytes,baseline_bytes=baseline_bytes)
    verify_temporal_confirmation_receipt(confirmation,manifest=manifest,method=method,
        confirmation_ledger=confirmation_ledger,expected_receipt_sha256=proof)
    conf_frozen=manifest.frozen("confirmation",manifest.digest())
    if (confirmation_ledger.state(conf_frozen)!=LedgerState("committed",proof)
            or sha256(judge._read_body(root/"confirmation.json",_META_MAX))!=proof
            or sha256(temporal_confirmation_receipt_json(confirmation))!=proof):
        raise ValueError("Temporal Confirmation aggregate is not its exact committed receipt.")
    relay=TemporalRelayEvidence(*(_decode(command["relay"][name],limit) for name,limit in (
        ("request_json",2_000_000),("response_json",6*authority.max_response_bytes+4096),("diagnostic_json",16_384))))
    packet=build_temporal_prefinal_packet(plan=plan,method=method,manifest=manifest,confirmation=confirmation,
        expected_manifest_sha256=manifest.digest(),expected_confirmation_receipt_sha256=proof,
        expected_research_authority_sha256=authority.authority_sha256)
    evidence=verify_temporal_choice_evidence(packet,relay,expected_model=authority.model,expected_effort=authority.effort)
    if (packet.digest()!=binding.prefinal_request_sha256 or evidence.choice_sha256!=binding.prefinal_choice_sha256
            or evidence.relay_evidence_sha256!=binding.prefinal_relay_evidence_sha256
            or evidence.decision.get("action")!="evaluate_frozen"):
        raise ValueError("Exact app temporal prefinal evaluation choice required.")
    intake.verify_receipt(source_binding.final_receipt)
    _preflight_destination(root)
    _write_once(root/"final_binding.json",temporal_final_binding_json(binding))
    for name in ("request_json","response_json","diagnostic_json"):
        _write_once(root/("prefinal_"+name),getattr(relay,name))
    source=source_binding.final_receipt.source
    custody=CustodyContext(final_ledger,source.family,source.edition,source.aliases,source_binding.holdout_alias_digests)
    frozen=binding.frozen(manifest)
    attempt=final_ledger.reserve(frozen)
    try:
        # First actual held plaintext since the original sealed custody.
        # Existing v1 vault / source receipt paths are unchanged.
        ciphertext=judge._read_body(root/"source.sealed",_SEALED_MAX)
    except Exception:
        raise _final_failure(root,final_ledger,frozen,attempt,binding,"final_sealed_read_failed") from None
    try:
        held=open_committed_source(artifact=ciphertext,key=key,intake_ledger=intake,intake_receipt=source_binding.final_receipt)
    except Exception:
        raise _final_failure(root,final_ledger,frozen,attempt,binding,"final_vault_open_failed") from None
    try:
        validate_temporal_final_body(dev,held,plan,descriptor,metadata,dev_receipt,source_binding,
            expected_metadata_sha256=metadata.metadata_sha256,
            expected_dev_receipt_sha256=dev_receipt.receipt_sha256,
            expected_final_binding_sha256=source_binding.binding_sha256)
    except TemporalSourceGateRejected as error:
        code="final_source_overlap" if error.code=="temporal_source_population_overlap" else "final_source_schema_invalid"
        raise _final_failure(root,final_ledger,frozen,attempt,binding,code,temporal_reason=error.code) from None
    except Exception:
        raise _final_failure(root,final_ledger,frozen,attempt,binding,"final_source_schema_invalid") from None
    try:
        rows,score,baseline_score=_score(held,plan,method,manifest,model_bytes,baseline_bytes)
        result=build_temporal_final_receipt(manifest,binding,method,authority=authority,
            custody=custody,confirmation_ledger=confirmation_ledger,confirmation_receipt=confirmation,
            score=score,rows=rows,baseline_score=baseline_score)
        raw=temporal_final_receipt_json(result)
    except Exception:
        raise _final_failure(root,final_ledger,frozen,attempt,binding,"final_scoring_failed") from None
    try:
        _commit_result(final_ledger,frozen,attempt,root/"final.json",raw)
    except Exception:
        raise EvaluatorProcessFailure("final","final_result_commit_unconfirmed") from None
    return result


def _child(pipe,config,state_dir):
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
            "fixture_only":True,"custody_mode":"temporal_app_owned_process"})
        while True:
            command=_receive(pipe)
            phase=command["command"]
            if phase=="close":
                return
            if phase=="acquire":
                if admitted is not None:
                    raise ValueError("Temporal evaluator source already admitted.")
                admitted=_acquire_in_child(pipe,root,intake,key,command)
                del command
            elif phase=="confirm":
                if admitted is None or confirmed is not None:
                    raise ValueError("Require fresh temporal fixture source.")
                confirmed=_confirmation_in_child(root,registry,intake,confirmation,final,admitted,command)
                from .declarative_temporal_contracts import temporal_manifest_json,temporal_confirmation_receipt_json
                _send(pipe,{"status":"ok","manifest":_encode(temporal_manifest_json(confirmed[1])),
                    "confirmation":_encode(temporal_confirmation_receipt_json(confirmed[5]))})
            elif phase=="final":
                if confirmed is None:
                    raise ValueError("Require previous committed temporal Confirmation.")
                result=_final_in_child(root,registry,intake,confirmation,final,key,admitted,confirmed,command)
                from .declarative_temporal_contracts import temporal_final_receipt_json
                _send(pipe,{"status":"ok","final":_encode(temporal_final_receipt_json(result))})
                return  # one source process, key destroyed, no evaluation retry
            else:
                raise ValueError("Unknown temporal evaluator command.")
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
                     baseline_bytes=None,baseline_binding=None,baseline_rule_id=None):
    from .declarative_temporal_method import TemporalResearchMethod
    from .declarative_temporal_contracts import TemporalFrozenTrainingBinding
    if (type(method) is not TemporalResearchMethod or type(model_binding) is not TemporalFrozenTrainingBinding
            or (baseline_binding is not None and type(baseline_binding) is not TemporalFrozenTrainingBinding)
            or (baseline_rule_id is not None and baseline_rule_id!=method.comparison_rule_id)):
        raise ValueError("Require exact temporal frozen method and training bindings.")
    return {"command":"confirm","claim":_claim_ref(claim),"method":method.model_dump(mode="json"),
        "model_binding":asdict(model_binding),"model":_encode(model_bytes),
        "baseline_binding":None if baseline_binding is None else asdict(baseline_binding),
        "baseline":None if baseline_bytes is None else _encode(baseline_bytes)}


def _final_command(claim, *, binding,prefinal_relay):
    from .declarative_temporal_contracts import TemporalFinalBinding,temporal_final_binding_json
    from .declarative_temporal_research import TemporalRelayEvidence
    if type(binding) is not TemporalFinalBinding or type(prefinal_relay) is not TemporalRelayEvidence:
        raise ValueError("Require exact temporal final binding and app role relay.")
    return {"command":"final","claim":_claim_ref(claim),"binding":_encode(temporal_final_binding_json(binding)),
        "binding_sha256":binding.digest(),"relay":{name:_encode(getattr(prefinal_relay,name)) for name in
            ("request_json","response_json","diagnostic_json")}}


def _confirmation_reply(reply):
    from .declarative_temporal_contracts import temporal_manifest_from_json,temporal_confirmation_receipt_from_json
    return (temporal_manifest_from_json(_decode(reply["manifest"],_META_MAX)),
            temporal_confirmation_receipt_from_json(_decode(reply["confirmation"],_META_MAX)))


def _final_reply(reply):
    from .declarative_temporal_contracts import temporal_final_receipt_from_json
    return temporal_final_receipt_from_json(_decode(reply["final"],_META_MAX))


class TemporalEvaluatorWorkerClient:
    """Spawn-safe private one-claim endpoint. No acquisition/held/body access."""
    def __init__(self,pipe,ref):
        self._pipe=pipe
        self._ref=ref

    def _call(self,command):
        if command["claim"]!=self._ref or command["command"] not in {"confirm","final"}:
            raise ValueError("Temporal worker endpoint bound to one exact claim.")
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


class TemporalAppEvaluatorProcess:
    """Inactive one-use synthetic evaluator process. No actual source mode."""
    def __init__(self,state_dir,registry,*,fixture_only=True):
        if fixture_only is not True:
            raise ValueError("Temporal Stage2 evaluator is synthetic fixture-only.")
        root=Path(state_dir).absolute()
        _private_dir(root.parent)
        config=_registry_config(registry)
        root.mkdir(mode=0o700,exist_ok=False)
        self.state_dir=root
        self.fixture_only=True
        self._registry=registry
        self._lock=Lock()
        self._worker_bound=False
        self._acquired=False
        ctx=multiprocessing.get_context("spawn")
        self._pipe,child_pipe=ctx.Pipe(duplex=True)
        self._process=ctx.Process(target=_child,args=(child_pipe,config,str(root)))
        self._process.start()
        child_pipe.close()
        try:
            if not self._pipe.poll(30):
                raise ValueError("Temporal fixture evaluator startup unavailable.")
            ready=_receive(self._pipe)
            expected={"status":"ready","non_dumpable":True,"core_dumps_disabled":True,
                "fixture_only":True,"custody_mode":"temporal_app_owned_process"}
            if ready!=expected:
                raise ValueError("Temporal evaluator process hardening not verified.")
            self.boundary=ready
        except BaseException:
            self.close()
            raise

    def acquire_fixture(self, *, development_source,final_source,development_normalization,final_normalization,
            descriptor,planning,expected_planning_authority_sha256,expected_plan_sha256,
            expected_role_evidence_sha256,accepted_goal,previous_validation_error,
            request_json,response_json,diagnostic_json,observed_admission_calls,
            observed_admission_elapsed_seconds,planning_deadline_monotonic,
            approved_development_host,approved_final_host,development_fixture_bytes,final_fixture_bytes):
        from .declarative_temporal_contracts import TemporalPlanningAuthority
        if (not _synthetic_pair(development_source,final_source)
                or type(planning) is not TemporalPlanningAuthority or type(descriptor) is not TemporalPublisherDescriptor
                or type(development_normalization) is not NormalizationPlan or type(final_normalization) is not NormalizationPlan
                or any(type(raw) is not bytes or not 0<len(raw)<=MAX_DATA_BYTES
                       for raw in (development_fixture_bytes,final_fixture_bytes))):
            raise ValueError("Require distinctly approved temporal synthetic fixture sources and exact metadata.")
        with self._lock:
            if self._worker_bound or self._acquired or not self._process.is_alive():
                raise ValueError("Temporal fixture evaluator acquisition unavailable.")
            try:
                _send(self._pipe,{"command":"acquire","development_source":asdict(development_source),
                    "final_source":asdict(final_source),"development_normalization":asdict(development_normalization),
                    "final_normalization":asdict(final_normalization),"descriptor":descriptor.model_dump(mode="json"),
                    "planning":asdict(planning),"expected_planning_authority_sha256":expected_planning_authority_sha256,
                    "expected_plan_sha256":expected_plan_sha256,"expected_role_evidence_sha256":expected_role_evidence_sha256,
                    "accepted_goal":accepted_goal,"previous_validation_error":previous_validation_error,
                    "request_json":_encode(request_json),"response_json":_encode(response_json),
                    "diagnostic_json":_encode(diagnostic_json),"observed_admission_calls":observed_admission_calls,
                    "observed_admission_elapsed_seconds":observed_admission_elapsed_seconds,
                    "planning_deadline_monotonic":planning_deadline_monotonic,"approved_development_host":approved_development_host,
                    "approved_final_host":approved_final_host})
                if _await_response(self._pipe,"acquire",ready=True)!={"status":"fixture_body_ready"}:
                    raise ValueError("Temporal fixture reservation acknowledgement differs.")
                _send(self._pipe,{"kind":"development_fixture","body":_encode(development_fixture_bytes)})
                _send(self._pipe,{"kind":"final_fixture","body":_encode(final_fixture_bytes)})
                response=_await_response(self._pipe,"acquire")
                if set(response)!={"status","kind","metadata","dev_receipt","final_binding"} or response["kind"]!="admission":
                    raise ValueError("Invalid private temporal Search admission envelope.")
                metadata=_metadata_from_doc(response["metadata"])
                receipt=temporal_dev_receipt_from_json(_decode(response["dev_receipt"],_META_MAX))
                binding=temporal_final_source_binding_from_json(_decode(response["final_binding"],_META_MAX))
                if (metadata.development_source!=development_source or metadata.final_source!=final_source
                        or metadata.development_normalization!=development_normalization
                        or metadata.final_normalization!=final_normalization
                        or metadata.plan_sha256!=expected_plan_sha256 or metadata.descriptor_sha256!=descriptor.descriptor_sha256
                        or receipt.role_evidence_sha256!=expected_role_evidence_sha256
                        or self._registry._ledgers()[0].verify_receipt(binding.final_receipt)!=binding.final_receipt.receipt_sha256):
                    raise ValueError("Temporal Search release differs from exact committed source authority.")
                frame=_await_response(self._pipe,"acquire")
                if set(frame)!={"status","kind","indices","body"} or frame["kind"]!="frozen_search":
                    raise ValueError("Invalid private frozen Search frame.")
                frozen_indices,frozen_csv=tuple(frame["indices"]),_decode(frame["body"],MAX_DATA_BYTES)
                folds=[]
                for fold in receipt.folds:
                    slices=[]
                    for side in ("training","validation"):
                        item=_await_response(self._pipe,"acquire")
                        if (set(item)!={"status","kind","fold_id","side","indices","body"} or item["kind"]!="search_fold"
                                or item["fold_id"]!=fold.fold_id or item["side"]!=side):
                            raise ValueError("Invalid private temporal Search fold.")
                        slices.append((tuple(item["indices"]),_decode(item["body"],MAX_DATA_BYTES)))
                    folds.append(TemporalSearchFold(fold.fold_id,slices[0][0],slices[1][0],slices[0][1],slices[1][1]))
                _deadline_remaining(planning_deadline_monotonic,60.)
                result=TemporalFixtureAdmission(metadata,receipt,binding,tuple(folds),frozen_indices,frozen_csv)
                self._acquired=True
                return result
            except BaseException:
                self._stop_child()
                raise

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
        from .declarative_temporal_contracts import verify_temporal_claim
        ref=_claim_ref(claim)
        verify_temporal_claim(self._registry,**ref)
        with self._lock:
            if not self._acquired or self._worker_bound or not self._process.is_alive():
                raise ValueError("Temporal evaluator worker endpoint unavailable.")
            self._worker_bound=True
            host,worker=multiprocessing.get_context("spawn").Pipe(duplex=True)
            self._bridge_pipe=host
            self._bridge_thread=Thread(target=self._bridge,args=(host,ref),daemon=True)
            self._bridge_thread.start()
        return TemporalEvaluatorWorkerClient(worker,ref)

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


def load_committed_temporal_evaluation(state_dir,registry,project_id):
    """Keyless metadata/aggregate recovery, never reads a protected body."""
    from .declarative_temporal_contracts import (
        TemporalPlanningAuthority,TemporalScopeLock,verify_temporal_claim,temporal_claimed_for_publication,
        temporal_manifest_from_json,temporal_final_binding_from_json,
        temporal_confirmation_receipt_from_json,temporal_final_receipt_from_json,
        verify_temporal_manifest,verify_temporal_confirmation_receipt,verify_temporal_final_receipt,
    )
    from .declarative_temporal_method import TemporalResearchMethod
    from .declarative_temporal_frozen import read_temporal_frozen_manifest,read_temporal_baseline_manifest
    from .declarative_temporal_research import (
        TemporalRelayEvidence,build_temporal_prefinal_packet,verify_temporal_choice_evidence,
    )
    root=Path(state_dir).absolute()
    _private_dir(root)
    intake,confirmation_ledger,final_ledger=registry._ledgers()
    def read(name,limit=_META_MAX):
        return judge._read_body(root/name,limit)
    ref=_llm_json.loads(read("admission_claim.json"))
    if ref.get("project_id")!=project_id:
        raise ValueError("Temporal committed project identity differs.")
    authority=verify_temporal_claim(registry,handle=ref["handle"],claim_id=ref["claim_id"],
                                   authority_sha256=ref["authority_sha256"])
    publication=temporal_claimed_for_publication(registry,project_id)
    if publication.authority!=authority or publication.claim_id!=ref["claim_id"]:
        raise ValueError("Temporal committed publication claim differs.")
    proof=temporal_dev_receipt_from_json(read("dev_receipt.json"))
    source_binding=temporal_final_source_binding_from_json(read("final_source_binding.json"))
    receipt=_receipt(_llm_json.loads(read("source_receipt.json")))
    if (proof!=authority.dev_receipt or source_binding!=authority.final_binding
            or receipt!=authority.receipt or intake.verify_receipt(receipt)!=receipt.receipt_sha256):
        raise ValueError("Temporal committed source/DEV receipt differs.")
    details=_llm_json.loads(read("temporal_admission.json"))
    planning=TemporalPlanningAuthority(**details["planning"])
    descriptor=TemporalPublisherDescriptor.model_validate(details["descriptor"])
    evidence=verify_temporal_admission_evidence(descriptor=descriptor,accepted_goal=details["accepted_goal"],
        attempt_ordinal=details["observed_admission_calls"],previous_validation_error=details["previous_validation_error"],
        expected_planning_authority_sha256=planning.planning_authority_sha256,
        expected_model=planning.model,expected_effort=planning.effort,
        request_json=read("admission_request_json",2_000_000),
        response_json=read("admission_response_json",6*planning.max_response_bytes+4096),
        diagnostic_json=read("admission_diagnostic_json",16_384))
    if (planning!=authority.planning or descriptor!=authority.scope_lock.descriptor
            or evidence.proposal.plan!=authority.scope_lock.plan
            or evidence.role_evidence_sha256!=authority.role_evidence_sha256
            or authority.scope_lock!=TemporalScopeLock.from_plan_descriptor(plan=evidence.proposal.plan,descriptor=descriptor)
            or details["observed_admission_calls"]!=authority.admission_calls):
        raise ValueError("Temporal committed planning evidence differs.")
    metadata=_metadata_from_doc(_llm_json.loads(read("source_metadata.json")))
    if (metadata.development_source!=source_binding.development_source or metadata.final_source!=receipt.source
            or metadata.plan_sha256!=authority.plan_sha256 or metadata.descriptor_sha256!=authority.planning.descriptor_sha256):
        raise ValueError("Temporal committed source metadata differs.")
    checked=validate_temporal_source_metadata(descriptor,authority.scope_lock.plan,
        development_source=metadata.development_source,final_source=metadata.final_source,
        development_normalization=metadata.development_normalization,final_normalization=metadata.final_normalization,
        expected_descriptor_sha256=authority.planning.descriptor_sha256,expected_plan_sha256=authority.plan_sha256,
        expected_development_source_binding_sha256=authority.planning.development_source_binding_sha256,
        expected_final_source_binding_sha256=authority.planning.final_source_binding_sha256)
    if checked!=metadata:
        raise ValueError("Temporal committed normalization metadata differs.")
    manifest=temporal_manifest_from_json(read("manifest.json"))
    binding=temporal_final_binding_from_json(read("final_binding.json"))
    method=TemporalResearchMethod.model_validate(_llm_json.loads(read("method.json")))
    model_bytes=read("model.json",_MODEL_MAX)
    baseline_bytes=None if manifest.baseline_sha256 is None else read("baseline.json",_BASELINE_MAX)
    verify_temporal_manifest(manifest,authority=authority,method=method,expected_manifest_sha256=manifest.digest(),
        model_bytes=model_bytes,baseline_bytes=baseline_bytes)
    read_temporal_frozen_manifest(model_bytes,manifest.model_sha256,manifest.model_binding)
    if baseline_bytes is not None:
        read_temporal_baseline_manifest(baseline_bytes,manifest.baseline_sha256,manifest.baseline_binding)
    confirmation=temporal_confirmation_receipt_from_json(read("confirmation.json"))
    result=temporal_final_receipt_from_json(read("final.json"))
    source=receipt.source
    custody=CustodyContext(final_ledger,source.family,source.edition,source.aliases,source_binding.holdout_alias_digests)
    verify_temporal_confirmation_receipt(confirmation,manifest=manifest,method=method,
        confirmation_ledger=confirmation_ledger,expected_receipt_sha256=binding.confirmation_receipt_sha256)
    verify_temporal_final_receipt(result,manifest=manifest,binding=binding,method=method,authority=authority,
        custody=custody,confirmation_ledger=confirmation_ledger,confirmation_receipt=confirmation,
        expected_receipt_sha256=result.receipt_sha256)
    relay=TemporalRelayEvidence(read("prefinal_request_json",2_000_000),
        read("prefinal_response_json",6*authority.max_response_bytes+4096),read("prefinal_diagnostic_json",16_384))
    packet=build_temporal_prefinal_packet(plan=authority.scope_lock.plan,method=method,manifest=manifest,
        confirmation=confirmation,expected_manifest_sha256=manifest.digest(),
        expected_confirmation_receipt_sha256=confirmation.receipt_sha256,
        expected_research_authority_sha256=authority.authority_sha256)
    choice=verify_temporal_choice_evidence(packet,relay,expected_model=authority.model,expected_effort=authority.effort)
    if (choice.choice_sha256!=binding.prefinal_choice_sha256 or choice.request_sha256!=binding.prefinal_request_sha256
            or choice.relay_evidence_sha256!=binding.prefinal_relay_evidence_sha256
            or choice.decision.get("action")!="evaluate_frozen"):
        raise ValueError("Temporal committed prefinal choice differs.")
    return {"manifest":manifest,"binding":binding,"method":method,"dev_receipt":proof,
        "final_source_binding":source_binding,"model_bytes":model_bytes,"baseline_bytes":baseline_bytes,
        "confirmation":confirmation,"final":result,"confirmation_receipt_sha256":confirmation.receipt_sha256,
        "receipt_sha256":result.receipt_sha256}
