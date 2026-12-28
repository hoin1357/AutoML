"""App-controlled evaluator child, with a memory-only key and sealed source.

The trusted application owns this private one-source process and its JSON-only
pipe; research agents receive only app-authored role text/schema, not this
handle, source path, key, storage or protected bytes. No key is supplied to the
child in argv/env or stored on disk. Linux non-dumpable and no-core settings
are verified before key creation. Same-UID deployment is app protocol isolation,
not an adversarial OS/account boundary or external independent custodian.

A lost child loses its key; existing source/final reservations remain spent.
Only already ledger-committed aggregate publication can be recovered without
the key. Existing stores must be provisioned/pinned before launch.
"""
from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import asdict
import ctypes
import math
import multiprocessing
import os
from pathlib import Path
import secrets
import stat
import sys
from threading import Lock, Thread
from time import monotonic

from harness import _llm_json
from harness._artifact_io import json_bytes, require_plain, sha256
from harness.assessment_host import AssessmentHostRegistry, ClaimedAssessmentHost
from harness.combined_assessment_authority import CombinedAssessmentHostAuthority, CombinedPlanningAuthority, CombinedScopeLock
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.evaluator_failure import COMBINED_ACQUIRE_ERROR_CODES, EvaluatorProcessFailure, FinalEvaluationFailure, EVALUATOR_STAGES
from harness.source_intake_reservation import (
    ApprovedSource, CombinedDerivation, CombinedSourceIntakeReceipt, SourceIntakeLedger, SourceIntakeReceipt,
)
from . import declarative_judge as judge, declarative_sealed_receiver as receiver
from .declarative_combined_plan import (
    CombinedPublisherDescriptor, CombinedSourceAdmissionProposal, verify_combined_admission_evidence,
)
from .declarative_frozen import FrozenTrainingBinding
from .declarative_partition import materialize_static_dev_partitions
from .declarative_source_intake import (
    CombinedAcquisitionRejected, CombinedDeadlineRejected, CombinedFixtureIntake, CombinedSourceIntake, NormalizationPlan, acquire_approved_combined_source,
    acquire_approved_source, acquire_combined_fixture, acquire_combined_verified_fixture, acquire_synthetic_source_fixture,
    validate_development_csv_against_source_plan, normalization_plan_document, normalization_plan_from_document,
)
from .declarative_dev import MAX_DATA_BYTES, MAX_ROWS
from .declarative_frozen import MAX_RECIPE_BYTES
from ._referee_data import parse_recipe
from ._referee_metrics import lower_is_better, objective_for

_MAX_RPC = 72 * 1024 * 1024
_MAX_MODEL = 16 * 1024 * 1024
_MAX_BASELINE = 1024 * 1024
_MAX_META = 128 * 1024


def _encode(raw):
    if type(raw) is not bytes:
        raise ValueError("Require immutable admitted bytes.")
    return b64encode(raw).decode("ascii")


def _decode(value, limit):
    if type(value) is not str or not 0 < len(value) <= 4 * ((limit + 2) // 3):
        raise ValueError("Invalid bounded evaluator request bytes.")
    raw = b64decode(value, validate=True)
    if not 0 < len(raw) <= limit:
        raise ValueError("Invalid bounded evaluator request bytes.")
    return raw


def _receipt(doc):
    value = dict(doc)
    source = dict(value.pop("source"))
    source["aliases"] = tuple(source["aliases"])
    return SourceIntakeReceipt(ApprovedSource(**source), **value)


def _combined_receipt(doc):
    value = dict(doc)
    source = dict(value.pop("source"))
    source["aliases"] = tuple(source["aliases"])
    value["derivation"] = CombinedDerivation(**value["derivation"])
    return CombinedSourceIntakeReceipt(ApprovedSource(**source), **value)


def _manifest(doc):
    value = dict(doc)
    value["aliases"] = tuple(value["aliases"])
    value["holdout_alias_digests"] = tuple(value["holdout_alias_digests"])
    value["binding"] = FrozenTrainingBinding(**value["binding"])
    if value.get("schema_version") == "app-owned-combined-frozen-manifest.v2":
        value["combined_derivation"] = CombinedDerivation(**value["combined_derivation"])
        return receiver.CombinedAppOwnedJudgeManifest(**value)
    if "schema_version" in value:
        raise ValueError("Unknown evaluator manifest schema.")
    return receiver.AppOwnedJudgeManifest(**value)


def _final_binding(doc):
    if type(doc) is not dict:
        raise ValueError("Require exact evaluator final binding.")
    if doc.get("schema_version") == "app-owned-combined-sealed-final-binding.v2":
        return receiver.CombinedAppOwnedFinalBinding(**doc)
    if "schema_version" in doc:
        raise ValueError("Unknown evaluator final binding schema.")
    return receiver.AppOwnedFinalBinding(**doc)


_COMBINED_ACQUIRE_COMMANDS = {"acquire_combined", "acquire_combined_verified_fixture"}
_COMBINED_WIRE_LIMITS = {"request_json": 2_000_000, "diagnostic_json": 16_384}


def _verify_combined_claim_context(authority, context, wires, *, live=False):
    """Read-only metadata binding for child Confirmation and keyless publication."""
    if (type(authority) is not CombinedAssessmentHostAuthority or type(context) is not dict
            or set(context) != {"schema_version", "planning", "descriptor", "accepted_goal",
                "previous_validation_error", "admission_calls", "prebody_elapsed_seconds",
                "admission_elapsed_floor", "planning_deadline_monotonic", "plan_sha256", "role_evidence_sha256"}
            or context["schema_version"] != "combined-child-admission.v1"):
        raise ValueError("Require the exact independently verified combined admission context.")
    planning = CombinedPlanningAuthority(**context["planning"])
    descriptor = CombinedPublisherDescriptor.model_validate(context["descriptor"])
    if (planning != authority.planning or type(context["admission_calls"]) is not int
            or context["admission_calls"] != authority.admission_calls
            or context["plan_sha256"] != authority.plan_sha256
            or context["role_evidence_sha256"] != authority.role_evidence_sha256
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in (
                context["prebody_elapsed_seconds"], context["admission_elapsed_floor"],
                context["planning_deadline_monotonic"]))
            or not 0 <= context["prebody_elapsed_seconds"] <= context["admission_elapsed_floor"]
                <= authority.admission_elapsed_seconds <= planning.max_seconds
            or (live and monotonic() >= context["planning_deadline_monotonic"])
            or len(wires["response_json"]) > 6*planning.max_response_bytes + 4096):
        raise ValueError("Combined authority differs from the original planning and elapsed budget.")
    evidence = verify_combined_admission_evidence(
        descriptor=descriptor, accepted_goal=context["accepted_goal"], attempt_ordinal=authority.admission_calls,
        previous_validation_error=context["previous_validation_error"],
        expected_planning_authority_sha256=planning.planning_authority_sha256,
        expected_model=planning.model, expected_effort=planning.effort,
        feature_transform_version=planning.feature_transform_version, **wires)
    proposal = evidence.proposal
    if (proposal.action != "propose" or proposal.plan is None
            or evidence.role_evidence_sha256 != authority.role_evidence_sha256
            or evidence.receipt["accepted_goal_sha256"] != planning.accepted_goal_sha256
            or len(_llm_json.loads(wires["response_json"])["raw_response"].encode("utf-8")) > planning.max_response_bytes
            or authority.scope_lock != CombinedScopeLock.from_plan_descriptor(plan=proposal.plan, descriptor=descriptor)):
        raise ValueError("Combined scope differs from its independently verified role settlement.")


def _verify_combined_recipe(authority, recipe_doc):
    """Independently check physical recipe fields against the pre-body lock."""
    from .declarative_combined_scope import validate_combined_outer_lock, _protected, _temporal
    plan, descriptor = authority.scope_lock.plan, authority.scope_lock.descriptor
    validate_combined_outer_lock(plan, descriptor, expected_plan_sha256=authority.plan_sha256,
                                 expected_descriptor_sha256=authority.planning.descriptor_sha256)
    recipe = parse_recipe(recipe_doc)
    group = recipe.group_col
    identity = plan.grain_columns[0] if plan.grain_columns else None
    if (recipe.task != plan.task or recipe.target_col != plan.target_col
            or recipe.row_id_col != identity or recipe.duplicate_unit_col is not None
            or recipe.holdout_sha256 != authority.holdout_sha256
            or recipe.auxiliary_target_cols or _temporal(recipe_doc)
            or recipe.split_mode not in {"kfold", "stratified_kfold", "group_kfold"}
            or not recipe.feature_cols or set(recipe.feature_cols) & _protected(plan, descriptor)
            or not set(recipe.feature_cols) <= {column.name for column in descriptor.columns}
            or (plan.strategy == "group_hash" and (recipe.split_mode != "group_kfold" or group != plan.group_cols[0]))
            or (recipe.split_mode == "group_kfold" and (
                group == identity or frozenset({group}) not in
                    {frozenset(key) for key in descriptor.documented_group_keys}))
            or (recipe.split_mode != "group_kfold" and group is not None)):
        raise ValueError("Inner recipe physical fields differ from the exact combined pre-body scope.")


def _private_dir(path):
    details = require_plain(path)
    if not stat.S_ISDIR(details.st_mode) or details.st_mode & 0o077:
        raise ValueError("Require existing private evaluator state directory.")


def _write_once(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if judge._read_body(path, len(raw)) != raw:
        raise ValueError("Evaluator artifact readback failed.")


def _harden_child():
    # No OS reconfiguration or escalation. If Linux cannot enforce these
    # settings, no key is created and no source reservation is attempted.
    if sys.platform != "linux":
        raise RuntimeError("Evaluator requires Linux process hardening.")
    import resource
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0 or libc.prctl(3, 0, 0, 0, 0) != 0:
        raise RuntimeError("Could not establish non-dumpable evaluator process.")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if resource.getrlimit(resource.RLIMIT_CORE) != (0, 0):
        raise RuntimeError("Could not disable evaluator core dumps.")


def _registry_config(registry):
    if type(registry) is not AssessmentHostRegistry:
        raise ValueError("Require trusted existing host registry.")
    registry._verify_store_identities()
    return {"registry_path": str(registry.path), "registry_id": registry.store_id,
        "ledgers": [{"path": str(ledger.path), "store_id": ledger.store_id} for ledger in registry._ledgers()]}


def _open_registry(config, *, recovery_binding_sha256=None):
    intake = SourceIntakeLedger(**config["ledgers"][0])
    confirmation = CustodyLedger(**config["ledgers"][1])
    final = CustodyLedger(**config["ledgers"][2])
    registry = AssessmentHostRegistry(config["registry_path"], config["registry_id"],
        intake_ledger=intake, confirmation_ledger=confirmation, final_ledger=final)
    registry._verify_store_identities()
    # A marked store is never a destination for the v1/source-separated,
    # combined, archive or temporal child protocols. The v2 child receives
    # the independently pinned binding from its native owner, not HTTP input.
    from harness.recovery_runtime_gate import recovery_marked
    if recovery_marked(registry):
        if (type(recovery_binding_sha256) is not str or len(recovery_binding_sha256)!=64):
            raise ValueError("Recovery store requires a bound native evaluator.")
        with registry._transaction(False) as db:
            if db.execute("SELECT recovery_binding_sha256 FROM identity").fetchall()!=[(recovery_binding_sha256,)]:
                raise ValueError("Recovery store binding mismatch.")
    elif recovery_binding_sha256 is not None:
        raise ValueError("Recovery marker missing.")
    return registry, intake, confirmation, final


def _claim_ref(claim):
    if type(claim) is not ClaimedAssessmentHost:
        raise ValueError("Require trusted app host launch claim.")
    return {"handle": claim.handle, "claim_id": claim.claim_id, "authority_sha256": claim.authority_sha256}


def _send(pipe, value):
    encoded = json_bytes(value)
    if len(encoded) > _MAX_RPC:
        raise ValueError("Evaluator request exceeds its admitted size.")
    pipe.send_bytes(encoded)


def _receive(pipe):
    return _llm_json.loads(pipe.recv_bytes(maxlength=_MAX_RPC))


def _exchange(pipe, command, timeout):
    phase = command.get("command", "unknown")
    if phase == "acquire_combined_fixture" or phase in _COMBINED_ACQUIRE_COMMANDS:
        phase = "acquire"  # same bounded failure vocabulary, no new score path
    try:
        _send(pipe, command)
        if not pipe.poll(timeout):
            raise EvaluatorProcessFailure(phase, "evaluator_response_timeout")
        result = _receive(pipe)
    except EvaluatorProcessFailure:
        raise
    except (EOFError, OSError, BrokenPipeError):
        # May be post-commit response loss. Never claim no score, and never
        # open a source or retry; durable aggregate recovery is separate.
        raise EvaluatorProcessFailure(phase, "evaluator_response_lost") from None
    except Exception:
        raise EvaluatorProcessFailure(phase, "evaluator_protocol_failed") from None
    if type(result) is not dict:
        raise EvaluatorProcessFailure(phase, "evaluator_protocol_failed")
    if result.get("status") != "ok":
        raise EvaluatorProcessFailure.from_envelope(result, phase)
    return result


def _child(pipe, config, state_dir, fixture_only):
    phase = "startup"
    combined_failure_code = None
    try:
        root = Path(state_dir)
        _private_dir(root)
        _harden_child()
        registry, intake, confirmation_ledger, final_ledger = _open_registry(config)
        os.environ["HARNESS_ISOLATED_EVALUATOR_STORE_ID"] = final_ledger.store_id
        key = secrets.token_bytes(32)  # created ONLY inside hardened process
        receipt = None
        source_plan = None
        combined_context = None
        combined_wires = None
        confirmed = None
        _send(pipe, {"status": "ready", "non_dumpable": True, "core_dumps_disabled": True,
                     "fixture_only": fixture_only, "custody_mode": "app_owned_process"})
        while True:
            combined_failure_code = None
            command = _receive(pipe)
            phase = command["command"]
            if phase == "close":
                _send(pipe, {"status": "closed"})
                return
            if phase == "acquire":
                if receipt is not None:
                    raise ValueError("Evaluator source is already admitted.")
                doc = dict(command["source"]); doc["aliases"] = tuple(doc["aliases"])
                source = ApprovedSource(**doc)
                synthetic = [v.startswith("synthetic:") for v in (source.family, source.edition, *source.aliases)]
                if (fixture_only and not all(synthetic)) or (not fixture_only and any(synthetic)):
                    raise ValueError("Fixture and actual source identities cannot be mixed.")
                source_plan = normalization_plan_from_document(command["normalization"])
                kwargs = dict(source=source, normalization=source_plan, intake_ledger=intake,
                    pinned_source_binding_sha256=command["source_binding_sha256"], pinned_store_id=intake.store_id,
                    approved_publisher_host=command["approved_publisher_host"], evaluator_key=key,
                    sealed_destination=root / "source.sealed")
                if fixture_only:
                    receipt = acquire_synthetic_source_fixture(**kwargs, fixture_bytes=_decode(command["fixture"], MAX_DATA_BYTES))
                else:
                    if command["fixture"] is not None:
                        raise ValueError("Actual acquisition cannot use fixture bytes.")
                    receipt = acquire_approved_source(**kwargs)
                _write_once(root / "source_receipt.json", json_bytes(asdict(receipt)))
                _send(pipe, {"status": "ok", "receipt": asdict(receipt)})
            elif phase == "acquire_combined_fixture":
                phase = "acquire"
                if not fixture_only or receipt is not None:
                    raise ValueError("Combined source intake is available to a fresh synthetic fixture only.")
                if set(command) != {"command", "source", "source_binding_sha256", "normalization",
                                    "descriptor", "proposal", "plan_sha256", "role_evidence_sha256",
                                    "approved_publisher_host", "fixture"}:
                    raise ValueError("Invalid combined fixture acquisition command.")
                doc = dict(command["source"]); doc["aliases"] = tuple(doc["aliases"])
                source = ApprovedSource(**doc)
                if not all(value.startswith("synthetic:") for value in (source.family, source.edition, *source.aliases)):
                    raise ValueError("Require synthetic combined fixture identities.")
                admitted = acquire_combined_fixture(source=source,
                    normalization=normalization_plan_from_document(command["normalization"]),
                    descriptor=CombinedPublisherDescriptor.model_validate(command["descriptor"]),
                    proposal=CombinedSourceAdmissionProposal.model_validate(command["proposal"]),
                    pinned_plan_sha256=command["plan_sha256"], role_evidence_sha256=command["role_evidence_sha256"],
                    pinned_source_binding_sha256=command["source_binding_sha256"],
                    approved_publisher_host=command["approved_publisher_host"],
                    fixture_bytes=_decode(command["fixture"], MAX_DATA_BYTES),
                    intake_ledger=intake, pinned_store_id=intake.store_id, evaluator_key=key,
                    sealed_destination=root / "source.sealed")
                receipt = admitted.receipt
                _write_once(root / "source_receipt.json", json_bytes(asdict(receipt)))
                _send(pipe, {"status": "ok", "receipt": asdict(receipt),
                             "development": _encode(admitted.development_csv)})
                # This stage does not enable a combined Confirmation or Final.
                # No raw/held plaintext or derived snapshots persist here.
                del admitted, command
            elif phase in _COMBINED_ACQUIRE_COMMANDS:
                combined_failure_code = "combined_acquire_metadata_rejected"
                verified_fixture = phase == "acquire_combined_verified_fixture"
                phase = "acquire"
                if fixture_only != verified_fixture or receipt is not None:
                    raise ValueError("Verified combined source acquisition cannot mix modes or reuse an evaluator.")
                fields = {"command", "source", "normalization", "descriptor", "planning",
                    "expected_planning_authority_sha256", "expected_plan_sha256", "expected_role_evidence_sha256",
                    "accepted_goal", "previous_validation_error", "request_json", "response_json", "diagnostic_json",
                    "observed_admission_calls", "observed_admission_elapsed_seconds", "planning_deadline_monotonic",
                    "approved_publisher_host"}
                if set(command) != fields | ({"fixture"} if verified_fixture else set()):
                    raise ValueError("Invalid verified combined acquisition command.")
                doc = dict(command["source"]); doc["aliases"] = tuple(doc["aliases"])
                source = ApprovedSource(**doc)
                source_plan = normalization_plan_from_document(command["normalization"])
                planning = CombinedPlanningAuthority(**command["planning"])
                descriptor = CombinedPublisherDescriptor.model_validate(command["descriptor"])
                combined_wires = {name:_decode(command[name], limit) for name,limit in (
                    *_COMBINED_WIRE_LIMITS.items(), ("response_json", 6*planning.max_response_bytes + 4096))}
                options = {name:command[name] for name in (
                    "expected_planning_authority_sha256","expected_plan_sha256","expected_role_evidence_sha256",
                    "accepted_goal","previous_validation_error","observed_admission_calls",
                    "observed_admission_elapsed_seconds","planning_deadline_monotonic","approved_publisher_host")}
                kwargs = dict(source=source, normalization=source_plan, descriptor=descriptor,planning=planning,
                    intake_ledger=intake,pinned_store_id=intake.store_id,evaluator_key=key,
                    sealed_destination=root/"source.sealed", **combined_wires, **options)
                if verified_fixture:
                    admitted, evidence = acquire_combined_verified_fixture(
                        fixture_bytes=_decode(command["fixture"], MAX_DATA_BYTES), **kwargs)
                else:
                    admitted, evidence = acquire_approved_combined_source(**kwargs)
                receipt = admitted.receipt
                combined_failure_code = "combined_acquire_storage_failed"
                # Durable exact metadata, only after source custody commit.
                # No raw or held plaintext is persisted or returned.
                _write_once(root/"source_receipt.json", json_bytes(asdict(receipt)))
                for name, raw in combined_wires.items():
                    _write_once(root/("combined_"+name), raw)
                elapsed = planning.max_seconds - (command["planning_deadline_monotonic"] - monotonic())
                if not 0 <= elapsed <= planning.max_seconds - 60.:
                    raise CombinedDeadlineRejected("Combined planning deadline lacks remaining research time.")
                combined_context = {"schema_version":"combined-child-admission.v1","planning":asdict(planning),
                    "descriptor":descriptor.model_dump(mode="json"), "accepted_goal":command["accepted_goal"],
                    "previous_validation_error":command["previous_validation_error"],
                    "admission_calls":command["observed_admission_calls"],
                    "prebody_elapsed_seconds":command["observed_admission_elapsed_seconds"],
                    "admission_elapsed_floor":elapsed,"planning_deadline_monotonic":command["planning_deadline_monotonic"],
                    "plan_sha256":evidence.proposal.plan.plan_sha256,"role_evidence_sha256":evidence.role_evidence_sha256}
                _write_once(root/"combined_admission.json", json_bytes(combined_context))
                if command["planning_deadline_monotonic"] - monotonic() < 60:
                    raise CombinedDeadlineRejected("Combined planning deadline lacks remaining research time.")
                combined_failure_code = "combined_acquire_release_failed"
                _send(pipe, {"status":"ok","receipt":asdict(receipt),"development":_encode(admitted.development_csv)})
                del admitted, command
            elif phase == "confirm":
                combined = type(receipt) is CombinedSourceIntakeReceipt
                if (type(receipt) not in (SourceIntakeReceipt, CombinedSourceIntakeReceipt)
                        or (combined and combined_context is None) or confirmed is not None):
                    raise ValueError("A fresh admitted evaluator source is required.")
                ref = command["claim"]
                authority = registry.verify_claim(**ref)
                if (authority.receipt != receipt or not authority.final_capable
                        or combined != (type(authority) is CombinedAssessmentHostAuthority)):
                    raise ValueError("App claim does not bind this evaluator source.")
                if combined:
                    _verify_combined_claim_context(authority, combined_context, combined_wires, live=True)
                development = _decode(command["development"], MAX_DATA_BYTES)
                # For an explicitly registered numeric padding convention,
                # fail closed on differently formatted DEV instead of missing
                # a lexical duplicate at Final. Never rewrite admitted bytes.
                validate_development_csv_against_source_plan(development, source_plan)
                recipe = _decode(command["recipe"], MAX_RECIPE_BYTES)
                if combined:
                    if sha256(development) != receipt.derivation.development_sha256:
                        raise ValueError("Combined DEV differs from the exact committed derived bytes.")
                    _verify_combined_recipe(authority, _llm_json.loads(recipe))
                model = _decode(command["model"], _MAX_MODEL)
                baseline = None if command["baseline"] is None else _decode(command["baseline"], _MAX_BASELINE)
                training = FrozenTrainingBinding(**command["training_binding"])
                from .static_feature_profile import feature_kwargs
                parts = materialize_static_dev_partitions(development, recipe,
                    **feature_kwargs(getattr(authority, "feature_transform_version", None)),
                    expected_development_sha256=authority.development_sha256,
                    expected_recipe_sha256=training.recipe_sha256)
                part = parts.receipt
                if canonical_sha256(part) != command["partition_receipt_sha256"]:
                    raise ValueError("App model training partition differs from evaluator's registered membership.")
                if combined and part["training_rows"] + part["confirmation_rows"] != receipt.derivation.development_rows:
                    raise ValueError("Combined inner populations differ from the committed DEV row count.")
                custody = CustodyContext(final_ledger, receipt.source.family, receipt.source.edition,
                    receipt.source.aliases, authority.holdout_alias_digests)
                manifest_type = receiver.CombinedAppOwnedJudgeManifest if combined else receiver.AppOwnedJudgeManifest
                combined_fields = ({"combined_derivation":receipt.derivation,"source_full_raw_sha256":receipt.raw_sha256}
                                   if combined else {})
                manifest = manifest_type(custody.family, custody.edition, custody.aliases,
                    part["confirmation_sha256"], receipt.holdout_sha256 if combined else receipt.normalized_sha256, custody.holdout_alias_digests,
                    sha256(recipe), sha256(model), training, confirmation_ledger.store_id, final_ledger.store_id,
                    baseline_rule_id=command["baseline_rule_id"], baseline_sha256=sha256(baseline) if baseline else None,
                    baseline_decision_sha256=command["baseline_decision_sha256"],
                    authority_sha256=authority.authority_sha256, source_intake_receipt_sha256=receipt.receipt_sha256,
                    candidate_id=command["candidate_id"], baseline_id=command["baseline_id"], fixture_only=fixture_only,
                    **combined_fields)
                # Verify exact recipe/model and source before persisting inert artifacts.
                receiver._verify_app_authority(manifest, authority, receipt)
                judge._validate_frozen_host(manifest, manifest.digest(), custody, confirmation_ledger, recipe,
                    model, baseline, manifest_type=manifest_type)
                for name, value in (("admission.json", json_bytes({**ref, "project_id": authority.project_id})),
                    ("manifest.json", json_bytes(asdict(manifest))), ("partition.json", json_bytes(part)),
                    ("recipe.json", recipe), ("model.json", model)):
                    _write_once(root / name, value)
                if baseline is not None:
                    _write_once(root / "baseline.json", baseline)
                result = receiver._evaluate_app_owned_confirmation(manifest=manifest,
                    approved_manifest_sha256=manifest.digest(), authority=authority, intake_receipt=receipt,
                    custody=custody, confirmation_ledger=confirmation_ledger, development_csv=development,
                    recipe_bytes=recipe, model_bytes=model, baseline_bytes=baseline,
                    partition_receipt_sha256=command["partition_receipt_sha256"], result_path=root / "confirmation.json",
                    **({"intake_ledger":intake} if combined else {}))
                # Confirmation bytes never written or returned; only aggregate.
                confirmed = (ref, manifest, custody, development, recipe, model, baseline)
                del parts
                _send(pipe, {"status": "ok", "manifest": asdict(manifest), "confirmation": result})
            elif phase == "final":
                if confirmed is None or command["claim"] != confirmed[0]:
                    raise ValueError("Exact previously confirmed app claim required.")
                ref, manifest, custody, development, recipe, model, baseline = confirmed
                authority = registry.verify_claim(**ref)
                combined = type(manifest) is receiver.CombinedAppOwnedJudgeManifest
                if combined:
                    _verify_combined_claim_context(authority, combined_context, combined_wires, live=True)
                binding = _final_binding(command["binding"])
                if combined != (type(binding) is receiver.CombinedAppOwnedFinalBinding):
                    raise ValueError("Combined and separated final bindings cannot be substituted.")
                relay = receiver.PrefinalRelayEvidence(
                    *(_decode(command["relay"][name], limit) for name, limit in
                      (("request_json", 2_000_000), ("response_json", 32768), ("diagnostic_json", 16384))))
                if binding.digest() != command["approved_binding_sha256"]:
                    raise ValueError("App final binding pin differs.")
                _write_once(root / "final_binding.json", json_bytes(asdict(binding)))
                # Private exact relay evidence permits publication/diagnosis;
                # it contains only app-authored aggregate context, no raw held data.
                for name in ("request_json", "response_json", "diagnostic_json"):
                    _write_once(root / ("prefinal_" + name), getattr(relay, name))
                result = receiver._evaluate_app_owned_sealed_final(authority=authority, manifest=manifest, binding=binding,
                    approved_final_binding_sha256=binding.digest(), custody=custody, confirmation_ledger=confirmation_ledger,
                    intake_ledger=intake, intake_receipt=receipt, sealed_path=root / "source.sealed", evaluator_key=key,
                    development_csv=development, recipe_bytes=recipe, model_bytes=model, baseline_bytes=baseline,
                    confirmation_receipt_path=root / "confirmation.json", prefinal_relay=relay, result_path=root / "final.json")
                _send(pipe, {"status": "ok", "final": result})
                # Terminate after final: key cannot be used for another evaluation.
                return
            else:
                raise ValueError("Unknown evaluator command.")
    except Exception as error:
        # No raw error text, payload, paths, keys or protected rows. A typed
        # post-reservation failure has its own one-shot diagnostic; otherwise
        # do not guess the ledger state or the original cause.
        if combined_failure_code is not None and phase == "acquire":
            if type(error) is CombinedAcquisitionRejected:
                combined_failure_code = error.error_code
            elif type(error) is CombinedDeadlineRejected:
                combined_failure_code = "combined_acquire_deadline_exhausted"
            failure = EvaluatorProcessFailure("acquire", combined_failure_code)
        elif type(error) is FinalEvaluationFailure and phase == "final":
            failure = EvaluatorProcessFailure("final", error.error_code, error.ledger_status,
                                              error.failure_receipt_recorded)
        else:
            code = {"startup":"evaluator_startup_failed", "acquire":"evaluator_acquire_failed",
                    "confirm":"evaluator_confirm_failed", "final":"evaluator_final_pre_reservation_failed"}
            failure = EvaluatorProcessFailure(phase, code.get(phase, "evaluator_protocol_failed"))
        try:
            _send(pipe, failure.envelope())
        except Exception:
            pass
    finally:
        pipe.close()


def _confirm_command(claim, *, development_csv, recipe_bytes, model_bytes, training_binding,
                     partition_receipt_sha256, candidate_id, baseline_id=None, baseline_rule_id=None,
                     baseline_decision_sha256=None, baseline_bytes=None):
    if type(training_binding) is not FrozenTrainingBinding:
        raise ValueError("Require exact frozen candidate training binding.")
    return {"command": "confirm", "claim": _claim_ref(claim),
        "development": _encode(development_csv), "recipe": _encode(recipe_bytes), "model": _encode(model_bytes),
        "training_binding": asdict(training_binding), "partition_receipt_sha256": partition_receipt_sha256,
        "candidate_id": candidate_id, "baseline_id": baseline_id, "baseline_rule_id": baseline_rule_id,
        "baseline_decision_sha256": baseline_decision_sha256,
        "baseline": _encode(baseline_bytes) if baseline_bytes is not None else None}


def _final_command(claim, *, binding, prefinal_relay):
    if (type(binding) not in (receiver.AppOwnedFinalBinding, receiver.CombinedAppOwnedFinalBinding)
            or type(prefinal_relay) is not receiver.PrefinalRelayEvidence):
        raise ValueError("Require exact app-owned prefinal decision evidence.")
    return {"command": "final", "claim": _claim_ref(claim), "binding": asdict(binding),
        "approved_binding_sha256": binding.digest(), "relay": {name: _encode(getattr(prefinal_relay, name))
            for name in ("request_json", "response_json", "diagnostic_json")}}


class AppEvaluatorWorkerClient:
    """Spawn-safe private app-worker endpoint, one bound host claim.

    No acquisition, key, evaluator path, registry, arbitrary command or tool
    is exposed to a research role. Only the trusted worker receives this pipe.
    """
    def __init__(self, pipe, ref):
        self._pipe = pipe
        self._ref = ref

    def _call(self, command):
        if command["claim"] != self._ref or command["command"] not in {"confirm", "final"}:
            raise ValueError("Evaluator endpoint is bound to a different app claim.")
        try:
            return _exchange(self._pipe, command, 200)
        except BaseException:
            self.close()
            raise

    def confirm(self, claim, **kwargs):
        result = self._call(_confirm_command(claim, **kwargs))
        return _manifest(result["manifest"]), result["confirmation"]

    def final(self, claim, **kwargs):
        return self._call(_final_command(claim, **kwargs))["final"]

    def close(self):
        self._pipe.close()


class AppEvaluatorProcess:
    """One trusted app-owned child; never exposed as a research tool or API."""

    def __init__(self, state_dir, registry: AssessmentHostRegistry, *, fixture_only: bool):
        if type(fixture_only) is not bool:
            raise ValueError("Explicit evaluator fixture/actual mode required.")
        root = Path(state_dir).absolute()
        _private_dir(root.parent)
        config = _registry_config(registry)
        root.mkdir(mode=0o700, exist_ok=False)
        self.state_dir = root
        self.fixture_only = fixture_only
        self._registry = registry
        self._lock = Lock()
        self._worker_bound = False
        self._combined_fixture_admitted = False
        ctx = multiprocessing.get_context("spawn")
        self._pipe, child_pipe = ctx.Pipe(duplex=True)
        self._process = ctx.Process(target=_child, args=(child_pipe, config, str(root), fixture_only))
        self._process.start()
        child_pipe.close()
        try:
            ready = self._await(30)
            if ready != {"status": "ready", "non_dumpable": True, "core_dumps_disabled": True,
                         "fixture_only": fixture_only, "custody_mode": "app_owned_process"}:
                raise RuntimeError("Evaluator process hardening could not be verified.")
            self.boundary = ready
        except BaseException:
            self.close()
            raise

    def _await(self, timeout):
        if not self._pipe.poll(timeout):
            raise RuntimeError("Evaluator process response unavailable; do not reuse source reservation.")
        return _receive(self._pipe)

    def _call(self, command):
        with self._lock:
            phase = command.get("command")
            combined = phase == "acquire_combined_fixture" or phase in _COMBINED_ACQUIRE_COMMANDS
            if combined and self._worker_bound:
                raise ValueError("Combined fixture acquisition is not a worker operation.")
            if not self._process.is_alive():
                raise EvaluatorProcessFailure("acquire" if combined else phase, "evaluator_unavailable")
            try:
                result = _exchange(self._pipe, command, 180)
                if phase == "acquire_combined_fixture":
                    self._combined_fixture_admitted = True
                return result
            except BaseException:
                # Stop ONLY the key-owning child here. The bridge must still
                # have its open host→worker endpoint to deliver typed failure.
                self._stop_child()
                raise

    def acquire(self, source, normalization, *, pinned_source_binding_sha256, approved_publisher_host, fixture_bytes=None):
        if type(source) is not ApprovedSource or type(normalization) is not NormalizationPlan:
            raise ValueError("Require exact approved publisher source metadata.")
        if self.fixture_only != (fixture_bytes is not None):
            raise ValueError("Synthetic and actual source acquisition cannot be mixed.")
        result = self._call({"command": "acquire", "source": asdict(source), "normalization": normalization_plan_document(normalization),
            "source_binding_sha256": pinned_source_binding_sha256, "approved_publisher_host": approved_publisher_host,
            "fixture": _encode(fixture_bytes) if fixture_bytes is not None else None})
        return _receipt(result["receipt"])

    def acquire_combined_fixture(self, source, normalization, descriptor, proposal, *,
                                 pinned_source_binding_sha256, pinned_plan_sha256, role_evidence_sha256,
                                 approved_publisher_host, fixture_bytes):
        """Synthetic-only custody foundation, never a real app acquisition route."""
        if (not self.fixture_only or type(source) is not ApprovedSource
                or not all(value.startswith("synthetic:") for value in (source.family, source.edition, *source.aliases))
                or type(normalization) is not NormalizationPlan or type(descriptor) is not CombinedPublisherDescriptor
                or type(proposal) is not CombinedSourceAdmissionProposal or type(fixture_bytes) is not bytes
                or not 0 < len(fixture_bytes) <= MAX_DATA_BYTES):
            raise ValueError("Require an explicitly synthetic combined fixture and exact planning metadata.")
        result = self._call({"command": "acquire_combined_fixture", "source": asdict(source),
            "source_binding_sha256": pinned_source_binding_sha256, "normalization": normalization_plan_document(normalization),
            "descriptor": descriptor.model_dump(mode="json"), "proposal": proposal.model_dump(mode="json"),
            "plan_sha256": pinned_plan_sha256, "role_evidence_sha256": role_evidence_sha256,
            "approved_publisher_host": approved_publisher_host, "fixture": _encode(fixture_bytes)})
        if set(result) != {"status", "receipt", "development"}:
            self._stop_child()
            raise ValueError("Combined fixture reply differs from the allowed DEV-only envelope.")
        try:
            receipt = _combined_receipt(result["receipt"])
            if (receipt.source != source or receipt.derivation.plan_sha256 != pinned_plan_sha256
                    or receipt.derivation.role_evidence_sha256 != role_evidence_sha256):
                raise ValueError("Combined fixture reply differs from the exact pinned request.")
            if self._registry._ledgers()[0].verify_combined_receipt(receipt) != receipt.receipt_sha256:
                raise ValueError("Combined fixture reply lacks an exact committed ledger receipt.")
            return CombinedFixtureIntake(receipt, _decode(result["development"], MAX_DATA_BYTES))
        except Exception:
            self._stop_child()
            raise ValueError("Combined fixture reply failed validation; no retry.") from None

    def _combined_acquisition_failure(self, source, plan, evidence, code):
        # Post-attempt exact metadata only, including loss of IPC after a
        # commit. Never infer "unattempted" from an error or reopen a source.
        status = "unknown"
        try:
            self._registry._verify_store_identities()
            status = self._registry._ledgers()[0].state_combined(
                source, plan_sha256=plan, role_evidence_sha256=evidence).status
        except Exception:
            pass
        failure = EvaluatorProcessFailure("acquire", code, status)
        recorded = False
        try:
            _write_once(self.state_dir / "combined_acquisition.failure.json", json_bytes({
                "schema_version": "combined-source-acquisition-failure.v1", "phase": "acquire",
                "error_code": failure.error_code, "ledger_status": failure.ledger_status,
                "fixture_only": self.fixture_only, "retry_permitted": False}))
            recorded = True
        except Exception:
            pass  # No overwrite, no alternate write/retrieval on a lost result.
        return EvaluatorProcessFailure("acquire", failure.error_code, failure.ledger_status, recorded)

    def _acquire_combined_verified_rpc(self, source, normalization, descriptor, planning, *,
            fixture_only, fixture_bytes, expected_planning_authority_sha256, expected_plan_sha256,
            expected_role_evidence_sha256, accepted_goal, previous_validation_error,
            request_json, response_json, diagnostic_json, observed_admission_calls,
            observed_admission_elapsed_seconds, planning_deadline_monotonic, approved_publisher_host):
        if (self.fixture_only != fixture_only or type(source) is not ApprovedSource
                or type(normalization) is not NormalizationPlan or type(descriptor) is not CombinedPublisherDescriptor
                or type(planning) is not CombinedPlanningAuthority):
            raise ValueError("Require exact combined planning authority and evaluator mode.")
        markers = [value.startswith("synthetic:") for value in (source.family,source.edition,*source.aliases)]
        if ((fixture_only and (not all(markers) or type(fixture_bytes) is not bytes
                or not 0 < len(fixture_bytes) <= MAX_DATA_BYTES))
                or (not fixture_only and (any(markers) or fixture_bytes is not None))):
            raise ValueError("Verified synthetic fixture and actual combined source modes cannot be mixed.")
        command = {"command":"acquire_combined_verified_fixture" if fixture_only else "acquire_combined",
            "source":asdict(source), "normalization":normalization_plan_document(normalization),
            "descriptor":descriptor.model_dump(mode="json"), "planning":asdict(planning),
            "expected_planning_authority_sha256":expected_planning_authority_sha256,
            "expected_plan_sha256":expected_plan_sha256,"expected_role_evidence_sha256":expected_role_evidence_sha256,
            "accepted_goal":accepted_goal,"previous_validation_error":previous_validation_error,
            "request_json":_encode(request_json),"response_json":_encode(response_json),
            "diagnostic_json":_encode(diagnostic_json),"observed_admission_calls":observed_admission_calls,
            "observed_admission_elapsed_seconds":observed_admission_elapsed_seconds,
            "planning_deadline_monotonic":planning_deadline_monotonic,
            "approved_publisher_host":approved_publisher_host}
        if fixture_only:
            command["fixture"] = _encode(fixture_bytes)
        try:
            result = self._call(command)
        except EvaluatorProcessFailure as error:
            code = (error.error_code if error.stage == "acquire" and error.error_code in COMBINED_ACQUIRE_ERROR_CODES
                    else "combined_acquire_ipc_failed")
            raise self._combined_acquisition_failure(
                source, expected_plan_sha256, expected_role_evidence_sha256, code) from None
        code = "combined_acquire_release_failed"
        try:
            if set(result) != {"status","receipt","development"}:
                raise ValueError
            receipt = _combined_receipt(result["receipt"])
            if (receipt.source != source or receipt.derivation.plan_sha256 != expected_plan_sha256
                    or receipt.derivation.role_evidence_sha256 != expected_role_evidence_sha256
                    or self._registry._ledgers()[0].verify_combined_receipt(receipt) != receipt.receipt_sha256):
                raise ValueError
            if planning_deadline_monotonic - monotonic() < 60:
                code = "combined_acquire_deadline_exhausted"
                raise ValueError
            result_type = CombinedFixtureIntake if fixture_only else CombinedSourceIntake
            return result_type(receipt, _decode(result["development"], MAX_DATA_BYTES))
        except Exception:
            self._stop_child()
            raise self._combined_acquisition_failure(
                source, expected_plan_sha256, expected_role_evidence_sha256, code) from None

    def acquire_combined(self, source, normalization, descriptor, planning, **kwargs):
        """Actual combined publisher intake on the trusted evaluator only."""
        return self._acquire_combined_verified_rpc(source, normalization, descriptor, planning,
            fixture_only=False, fixture_bytes=None, **kwargs)

    def acquire_combined_verified_fixture(self, source, normalization, descriptor, planning, *, fixture_bytes, **kwargs):
        """Invented-data equivalent with independently checked pre-body evidence."""
        return self._acquire_combined_verified_rpc(source, normalization, descriptor, planning,
            fixture_only=True, fixture_bytes=fixture_bytes, **kwargs)

    def confirm(self, claim, **kwargs):
        result = self._call(_confirm_command(claim, **kwargs))
        return _manifest(result["manifest"]), result["confirmation"]

    def final(self, claim, **kwargs):
        result = self._call(_final_command(claim, **kwargs))
        self._process.join(10)
        return result["final"]

    def bind_worker(self, claim):
        """Hand the trusted app worker a one-claim spawn-safe endpoint.

        Parent retains the service; after spawn it should close its local copy
        of the client endpoint. On worker EOF, memory-only evaluator key dies.
        """
        ref = _claim_ref(claim)
        self._registry.verify_claim(**ref)
        with self._lock:
            if self._combined_fixture_admitted:
                raise ValueError("Combined fixture scoring/worker binding is unavailable in this stage.")
            if self._worker_bound or not self._process.is_alive():
                raise ValueError("Evaluator already bound or unavailable.")
            self._worker_bound = True
            host, worker = multiprocessing.get_context("spawn").Pipe(duplex=True)
            self._bridge_pipe = host
            self._bridge_thread = Thread(target=self._bridge, args=(host, ref), daemon=True)
            self._bridge_thread.start()
        return AppEvaluatorWorkerClient(worker, ref)

    def _bridge(self, host, ref):
        phase = "unknown"
        try:
            while True:
                command = _receive(host)
                if type(command) is dict and type(command.get("command")) is str and command["command"] in EVALUATOR_STAGES:
                    phase = command["command"]
                if (type(command) is not dict or command.get("command") not in {"confirm", "final"}
                        or command.get("claim") != ref):
                    raise EvaluatorProcessFailure(phase, "evaluator_protocol_failed")
                _send(host, self._call(command))
                if phase == "final":
                    return
        except EvaluatorProcessFailure as error:
            try:
                _send(host, error.envelope())
            except Exception:
                pass
        except (EOFError, OSError):
            # Worker disconnected. Key is lost on shutdown; no retry.
            pass
        except Exception:
            try:
                _send(host, EvaluatorProcessFailure(phase, "evaluator_protocol_failed").envelope())
            except Exception:
                pass
        finally:
            host.close()
            self.close()

    def close(self):
        if hasattr(self, "_bridge_pipe"):
            self._bridge_pipe.close()
        self._stop_child()

    def _stop_child(self):
        if hasattr(self, "_pipe"):
            self._pipe.close()
        if hasattr(self, "_process") and self._process.pid is not None:
            self._process.join(1)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(5)

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()


def load_committed_app_evaluation(state_dir, registry, project_id):
    """Host-only publication recovery; no memory key or sealed-source access."""
    root = Path(state_dir).absolute()
    _private_dir(root)
    registry._verify_store_identities()
    intake, conf, final = registry._ledgers()

    def read(name, limit=_MAX_META):
        return judge._read_body(root / name, limit)

    admission = _llm_json.loads(read("admission.json"))
    if admission.get("project_id") != project_id:
        raise ValueError("App evaluation project identity differs.")
    authority = registry.verify_claim(handle=admission["handle"], claim_id=admission["claim_id"],
                                     authority_sha256=admission["authority_sha256"])
    combined = type(authority) is CombinedAssessmentHostAuthority
    receipt = (_combined_receipt(_llm_json.loads(read("source_receipt.json", 512*1024))) if combined
               else _receipt(_llm_json.loads(read("source_receipt.json"))))
    manifest = _manifest(_llm_json.loads(read("manifest.json")))
    binding = _final_binding(_llm_json.loads(read("final_binding.json")))
    if combined:
        context = _llm_json.loads(read("combined_admission.json", 2_000_000))
        wires = {name:read("combined_"+name,limit) for name,limit in (
            *_COMBINED_WIRE_LIMITS.items(), ("response_json", 6*authority.planning.max_response_bytes + 4096))}
        _verify_combined_claim_context(authority, context, wires)
    if (combined != (type(manifest) is receiver.CombinedAppOwnedJudgeManifest)
            or combined != (type(binding) is receiver.CombinedAppOwnedFinalBinding)):
        raise ValueError("Committed combined and separated manifest schemas differ from the authority.")
    receiver._verify_app_authority(manifest, authority, receipt, binding=binding)
    custody = CustodyContext(final, manifest.family, manifest.edition, manifest.aliases, manifest.holdout_alias_digests)
    receiver._verify_intake(manifest, binding, custody, conf, intake, receipt)
    frozen = binding.frozen(manifest)
    state = final.state(frozen)
    if state.status != "committed" or not state.result_sha256:
        raise ValueError("No ledger-committed official/fixture final aggregate.")
    result_bytes = read("final.json")
    confirmation_bytes = read("confirmation.json")
    if (sha256(result_bytes) != state.result_sha256 or sha256(confirmation_bytes) != binding.confirmation_receipt_sha256
            or conf.state(manifest._frozen("confirmation", manifest.digest())) != LedgerState("committed", sha256(confirmation_bytes))):
        raise ValueError("Committed aggregate receipt digest differs.")
    result, confirmation = _llm_json.loads(result_bytes), _llm_json.loads(confirmation_bytes)
    fixed = {"schema_version": "app-owned-sealed-final-receipt.v1", "phase": "holdout", "fixture_only": manifest.fixture_only,
        "synthetic": manifest.fixture_only, "official_evaluation": not manifest.fixture_only, "provider_verified": False,
        "authority_sha256": authority.authority_sha256, "final_binding_sha256": binding.digest(),
        "frozen_manifest_sha256": manifest.digest(), "model_sha256": manifest.model_sha256,
        "confirmation_receipt_sha256": binding.confirmation_receipt_sha256,
        "source_intake_receipt_sha256": receipt.receipt_sha256, "prefinal_choice_sha256": binding.prefinal_choice_sha256,
        "custody_mode": "app_owned_process", "custody_binding_sha256": custody.binding_sha256(frozen)}
    if combined:
        fixed.update(receiver._combined_receipt_fields(manifest))
        fixed["schema_version"] = "app-owned-combined-final-receipt.v2"
    if any(result.get(k) != v or type(result.get(k)) is not type(v) for k, v in fixed.items()):
        raise ValueError("Committed app aggregate differs from exact authority.")
    recipe, model = read("recipe.json", MAX_RECIPE_BYTES), read("model.json", _MAX_MODEL)
    part = _llm_json.loads(read("partition.json"))
    baseline = read("baseline.json", _MAX_BASELINE) if manifest.baseline_sha256 else None
    if (sha256(recipe) != manifest.recipe_file_sha256 or sha256(model) != manifest.model_sha256
            or canonical_sha256(part) != binding.partition_receipt_sha256
            or (sha256(baseline) if baseline else None) != manifest.baseline_sha256):
        raise ValueError("Saved app model or partition artifact changed.")
    relay = receiver.PrefinalRelayEvidence(*(read("prefinal_" + name, limit) for name, limit in
        (("request_json", 2_000_000), ("response_json", 32768), ("diagnostic_json", 16384))))
    if relay.digest() != binding.prefinal_relay_evidence_sha256:
        raise ValueError("Saved prefinal relay evidence changed.")
    recipe_spec = parse_recipe(_llm_json.loads(recipe))
    if combined:
        _verify_combined_recipe(authority, _llm_json.loads(recipe))
        if part["training_rows"] + part["confirmation_rows"] != receipt.derivation.development_rows:
            raise ValueError("Committed combined DEV population differs from the derivation.")
    objective = objective_for(recipe_spec)
    minimize = lower_is_better(objective)
    proof = judge._valid_confirmation_record(root / "confirmation.json", manifest, recipe_spec, objective, minimize,
        conf, base_receipt=receiver._app_confirmation_base)
    if proof != binding.confirmation_receipt_sha256 or confirmation["rows"] != part["confirmation_rows"]:
        raise ValueError("Committed Confirmation population or proof changed.")
    packet = receiver.build_sealed_fixture_final_packet(manifest=manifest, confirmation=confirmation,
        confirmation_receipt_sha256=proof, authority_sha256=authority.authority_sha256,
        candidate_id=manifest.candidate_id, baseline_id=manifest.baseline_id)
    receiver._verified_prefinal(binding, relay, packet)
    extras = {"metric_id", "rows", "score", "absolute_gate_passed", "final_gate_passed"}
    if manifest.baseline_rule_id is not None:
        extras.update({"baseline_rule_id","baseline_sha256","baseline_decision_sha256","baseline_score",
            "baseline_gain","baseline_gain_passed","strict_baseline_improvement","comparative_passed"})
    if (set(result) != set(fixed) | extras or result["metric_id"] != objective.metric_id
            or type(result["rows"]) is not int or not 1 <= result["rows"] <= MAX_ROWS
            or (combined and result["rows"] != receipt.derivation.holdout_rows)
            or type(result["score"]) not in (int, float) or not math.isfinite(result["score"])):
        raise ValueError("Committed final aggregate has an invalid metric/population schema.")
    abs_pass = judge._passes(recipe_spec, result["score"], minimize)
    gates = {"absolute_gate_passed": abs_pass, "final_gate_passed": abs_pass}
    if manifest.baseline_rule_id is not None:
        if (result["baseline_rule_id"] != manifest.baseline_rule_id or result["baseline_sha256"] != manifest.baseline_sha256
                or result["baseline_decision_sha256"] != manifest.baseline_decision_sha256
                or type(result["baseline_score"]) not in (int,float) or not math.isfinite(result["baseline_score"])):
            raise ValueError("Committed baseline differs from the selected frozen baseline.")
        gain, gain_pass = judge._gain_and_gate(recipe_spec, objective, result["score"], result["baseline_score"])
        if result["baseline_gain"] != gain:
            raise ValueError("Committed comparative gain differs from the registered metric.")
        gates.update(baseline_gain_passed=gain_pass, strict_baseline_improvement=gain > 0,
            comparative_passed=gain_pass and gain > 0, final_gate_passed=abs_pass and gain_pass and gain > 0)
    if any(result[k] is not v for k,v in gates.items()):
        raise ValueError("Committed final gate differs from the registered criteria.")
    return {"manifest": manifest, "binding": binding, "partition": part, "recipe_bytes": recipe,
        "model_bytes": model, "baseline_bytes": baseline, "confirmation": confirmation, "final": result,
        "confirmation_receipt_sha256": sha256(confirmation_bytes), "receipt_sha256": state.result_sha256}
