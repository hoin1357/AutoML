"""Host-owned fixture-only sealed final receiver; not a production route.

The trusted host independently authenticates the prospective study, exact
frozen candidate and actual prefinal relay files, and pins the binding before
calling. Hash matching cannot establish provider authentication or operator
authority. Keys and the sealed artifact belong to an evaluator, not a role or
research workspace. Never copy/reset the pinned stores. Only this receiver's
final reservation permits its one decryption; no plaintext Holdout file exists
on this path. Physical isolation and durable remote custody remain prerequisites.
"""
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import re
import stat
from tempfile import mkstemp

import pandas as pd

from harness import _llm_json
from harness.assessment_host import AssessmentHostAuthority
from harness.combined_assessment_authority import CombinedAssessmentHostAuthority
from harness._artifact_io import json_bytes, require_plain, sha256
from harness.broker.codex_transport import CODEX_EFFORTS, _prompt_message
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json
from harness.broker.transport import wire_schema_json
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, FrozenEvaluation, LedgerState
from harness.legacy_recovery_deny import require_legacy_unmarked_ledgers
from harness.source_intake_reservation import (
    CombinedDerivation, CombinedSourceIntakeReceipt, SourceIntakeLedger, SourceIntakeReceipt,
)
from harness._pipeline_partition import PartitionOverlapError, _validate_deferred_external
from harness.evaluator_failure import FinalStageFailure, FinalEvaluationFailure, safe_overlap_kind
from . import declarative_judge as judge, declarative_source_vault as vault
from .declarative_dev import MAX_DATA_BYTES, _numeric
from .declarative_feature_transform import TRANSFORM_VERSION
from .declarative_final_choice import build_final_choice, decode_assessment_choice
from .declarative_frozen import TRANSFORMED_MODEL_SCHEMA, FrozenTrainingBinding, _read_csv, predict_frozen
from .declarative_partition import materialize_static_dev_partitions
from .declarative_baseline import predict_target_baseline
from ._referee_data import prepare_frame
from ._referee_metrics import score_objective

_SCHEMA = "sealed-synthetic-final-binding.v1"
_RESULT_SCHEMA = "sealed-synthetic-final-receipt.v1"
_MAX_SEALED_BYTES = 2 * MAX_DATA_BYTES + 8192


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Require an exact pinned SHA-256 digest.")
    return value


@dataclass(frozen=True)
class PrefinalRelayEvidence:
    """Exact immutable app relay files, previously authenticated by the host."""
    request_json: bytes
    response_json: bytes
    diagnostic_json: bytes

    def __post_init__(self):
        for raw, limit in ((self.request_json, 2_000_000), (self.response_json, 32768), (self.diagnostic_json, 16384)):
            if type(raw) is not bytes or not 0 < len(raw) <= limit:
                raise ValueError("Require bounded immutable prefinal relay evidence.")

    def digest(self):
        return canonical_sha256({"request_file_sha256": sha256(self.request_json),
            "response_file_sha256": sha256(self.response_json), "diagnostic_file_sha256": sha256(self.diagnostic_json)})


@dataclass(frozen=True)
class SealedFixtureFinalBinding:
    """Separate host pin that includes the actual post-Confirmation choice."""
    manifest_sha256: str
    intake_receipt_sha256: str
    intake_store_id: str
    partition_receipt_sha256: str
    confirmation_receipt_sha256: str
    authority_sha256: str
    candidate_id: str
    baseline_id: str | None
    prefinal_request_sha256: str
    prefinal_choice_sha256: str
    prefinal_relay_evidence_sha256: str
    requested_model: str
    requested_effort: str

    def __post_init__(self):
        for name in ("manifest_sha256", "intake_receipt_sha256", "partition_receipt_sha256",
                     "confirmation_receipt_sha256", "authority_sha256", "prefinal_request_sha256",
                     "prefinal_choice_sha256", "prefinal_relay_evidence_sha256"):
            _digest(getattr(self, name))
        judge._store_pin(self.intake_store_id)
        if (type(self.candidate_id) is not str or not re.fullmatch(r"decl-[0-9a-f]{24}", self.candidate_id)
                or (self.baseline_id is not None and (type(self.baseline_id) is not str
                    or not re.fullmatch(r"decl-[0-9a-f]{24}", self.baseline_id) or self.baseline_id == self.candidate_id))
                or type(self.requested_model) is not str or self.requested_model.lower().startswith("sk-")
                or self.requested_model.lower() == "codex-default"
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", self.requested_model)
                or type(self.requested_effort) is not str or self.requested_effort not in CODEX_EFFORTS):
            raise ValueError("Require the exact prefinal role identity and selected research configuration.")

    def digest(self):
        return canonical_sha256({"schema_version": _SCHEMA, "fixture_only": True, **asdict(self)})

    def frozen(self, manifest):
        if type(manifest) is not judge.SyntheticJudgeManifest or manifest.digest() != self.manifest_sha256:
            raise ValueError("Sealed final binding requires the exact synthetic frozen model manifest.")
        return FrozenEvaluation(manifest.family, manifest.edition, manifest.aliases, manifest.holdout_sha256,
            self.digest(), manifest.recipe_file_sha256, manifest.binding.experiment_sha256,
            manifest.model_sha256, manifest.holdout_alias_digests)


@dataclass(frozen=True)
class AppOwnedJudgeManifest(judge.SyntheticJudgeManifest):
    """Exact app-process authority, distinct from the old fixture manifest."""
    authority_sha256: str | None = None
    source_intake_receipt_sha256: str | None = None
    candidate_id: str | None = None
    baseline_id: str | None = None
    fixture_only: bool | None = None

    def __post_init__(self):
        if (type(self.binding) is not FrozenTrainingBinding or type(self.aliases) is not tuple
                or type(self.holdout_alias_digests) is not tuple or type(self.fixture_only) is not bool
                or any(type(value) is not str for value in (self.family, self.edition, *self.aliases))
                or type(self.candidate_id) is not str or not re.fullmatch(r"decl-[0-9a-f]{24}", self.candidate_id)
                or (self.baseline_id is not None and (type(self.baseline_id) is not str
                    or not re.fullmatch(r"decl-[0-9a-f]{24}", self.baseline_id) or self.baseline_id == self.candidate_id))
                or (self.baseline_id is None) != (self.baseline_rule_id is None)):
            raise ValueError("Require an exact app-owned frozen manifest.")
        markers = [value.startswith("synthetic:") for value in (self.family, self.edition, *self.aliases)]
        if (self.fixture_only and not all(markers)) or (not self.fixture_only and any(markers)):
            raise ValueError("Synthetic fixture source identities cannot become official.")
        _digest(self.authority_sha256)
        _digest(self.source_intake_receipt_sha256)
        self._validate_fields()

    def digest(self):
        return canonical_sha256({"schema_version": "app-owned-frozen-manifest.v1", **asdict(self)})


@dataclass(frozen=True)
class AppOwnedFinalBinding(SealedFixtureFinalBinding):
    def digest(self):
        return canonical_sha256({"schema_version": "app-owned-sealed-final-binding.v1", **asdict(self)})

    def frozen(self, manifest):
        if type(manifest) is not AppOwnedJudgeManifest or manifest.digest() != self.manifest_sha256:
            raise ValueError("Require exact app-owned frozen model manifest.")
        return FrozenEvaluation(manifest.family, manifest.edition, manifest.aliases, manifest.holdout_sha256,
            self.digest(), manifest.recipe_file_sha256, manifest.binding.experiment_sha256,
            manifest.model_sha256, manifest.holdout_alias_digests)


@dataclass(frozen=True)
class CombinedAppOwnedJudgeManifest(AppOwnedJudgeManifest):
    """Distinct combined-source frozen manifest; no v1 receipt substitution."""

    combined_derivation: CombinedDerivation | None = None
    source_full_raw_sha256: str | None = None
    schema_version: str = "app-owned-combined-frozen-manifest.v2"

    def __post_init__(self):
        super().__post_init__()
        derivation = self.combined_derivation
        if (type(derivation) is not CombinedDerivation
                or type(self.schema_version) is not str or self.schema_version != "app-owned-combined-frozen-manifest.v2"
                or self.binding.source_sha256 != derivation.development_sha256
                or self.holdout_sha256 != derivation.holdout_sha256
                or not {_digest(self.source_full_raw_sha256), derivation.full_normalized_sha256}
                    <= set(self.holdout_alias_digests)):
            raise ValueError("Combined frozen manifest differs from the exact outer partition.")

    def digest(self):
        return canonical_sha256(asdict(self))


@dataclass(frozen=True)
class CombinedAppOwnedFinalBinding(AppOwnedFinalBinding):
    """Combined-source prefinal role commitment and exact derivation identity."""

    derivation_sha256: str | None = None
    schema_version: str = "app-owned-combined-sealed-final-binding.v2"

    def __post_init__(self):
        super().__post_init__()
        _digest(self.derivation_sha256)
        if type(self.schema_version) is not str or self.schema_version != "app-owned-combined-sealed-final-binding.v2":
            raise ValueError("Require the exact combined final-binding schema.")

    def digest(self):
        return canonical_sha256(asdict(self))

    def frozen(self, manifest):
        if (type(manifest) is not CombinedAppOwnedJudgeManifest
                or manifest.digest() != self.manifest_sha256
                or manifest.combined_derivation.derivation_sha256 != self.derivation_sha256):
            raise ValueError("Require exact combined frozen model and derivation.")
        return FrozenEvaluation(manifest.family, manifest.edition, manifest.aliases, manifest.holdout_sha256,
            self.digest(), manifest.recipe_file_sha256, manifest.binding.experiment_sha256,
            manifest.model_sha256, manifest.holdout_alias_digests)


def _combined_receipt_fields(manifest):
    """Receipt-only provenance facts, no source body or row memberships."""
    if type(manifest) is not CombinedAppOwnedJudgeManifest:
        raise ValueError("Require the exact combined frozen manifest.")
    derivation = manifest.combined_derivation
    return {"assessment_source_kind": "combined-source-derived",
            "derivation_sha256": derivation.derivation_sha256,
            "full_source_rows": derivation.full_rows,
            "development_source_rows": derivation.development_rows,
            "outer_holdout_rows": derivation.holdout_rows}


def _verify_combined_app_authority(manifest, authority, intake_receipt, *, binding=None):
    if (type(manifest) is not CombinedAppOwnedJudgeManifest
            or type(authority) is not CombinedAssessmentHostAuthority
            or type(intake_receipt) is not CombinedSourceIntakeReceipt
            or authority.final_capable is not True
            or manifest.authority_sha256 != authority.authority_sha256
            or intake_receipt != authority.receipt
            or manifest.source_intake_receipt_sha256 != intake_receipt.receipt_sha256
            or manifest.combined_derivation != intake_receipt.derivation
            or manifest.source_full_raw_sha256 != intake_receipt.raw_sha256
            or authority.plan_sha256 != intake_receipt.derivation.plan_sha256
            or authority.role_evidence_sha256 != intake_receipt.derivation.role_evidence_sha256
            or authority.development_sha256 != manifest.binding.source_sha256
            or authority.confirmation_store_id != manifest.confirmation_store_id
            or authority.final_store_id != manifest.final_store_id
            or authority.holdout_alias_digests != manifest.holdout_alias_digests
            or (manifest.family, manifest.edition, manifest.aliases, manifest.holdout_sha256) != (
                intake_receipt.source.family, intake_receipt.source.edition, intake_receipt.source.aliases,
                intake_receipt.holdout_sha256)):
        raise ValueError("Combined evaluator authority differs from the committed source and frozen model.")
    if binding is not None and (
            type(binding) is not CombinedAppOwnedFinalBinding
            or binding.authority_sha256 != authority.authority_sha256
            or binding.intake_store_id != authority.intake_store_id
            or binding.intake_receipt_sha256 != intake_receipt.receipt_sha256
            or binding.derivation_sha256 != intake_receipt.derivation.derivation_sha256
            or binding.manifest_sha256 != manifest.digest()
            or binding.requested_model != authority.model or binding.requested_effort != authority.effort
            or binding.candidate_id != manifest.candidate_id or binding.baseline_id != manifest.baseline_id):
        raise ValueError("Combined prefinal role differs from the confirmed assessment.")


def _verify_app_authority(manifest, authority, intake_receipt, *, binding=None):
    # The evaluator process must re-read the exact durable registry claim
    # before supplying this private authority. Neither this record nor a
    # researcher response grants the evaluator's cryptographic capability.
    if (type(manifest) is CombinedAppOwnedJudgeManifest or type(authority) is CombinedAssessmentHostAuthority
            or type(intake_receipt) is CombinedSourceIntakeReceipt or type(binding) is CombinedAppOwnedFinalBinding):
        return _verify_combined_app_authority(manifest, authority, intake_receipt, binding=binding)
    if (type(manifest) is not AppOwnedJudgeManifest or type(authority) is not AssessmentHostAuthority
            or authority.final_capable is not True or authority.authority_sha256 != manifest.authority_sha256
            or authority.receipt != intake_receipt or intake_receipt.receipt_sha256 != manifest.source_intake_receipt_sha256
            or authority.development_sha256 != manifest.binding.source_sha256
            or authority.confirmation_store_id != manifest.confirmation_store_id
            or authority.final_store_id != manifest.final_store_id
            or authority.holdout_alias_digests != manifest.holdout_alias_digests
            or (manifest.family, manifest.edition, manifest.aliases, manifest.holdout_sha256) !=
                (intake_receipt.source.family, intake_receipt.source.edition, intake_receipt.source.aliases,
                 intake_receipt.normalized_sha256)):
        raise ValueError("App evaluator authority differs from the exact admitted source and frozen model.")
    if binding is not None and (type(binding) is not AppOwnedFinalBinding
            or binding.authority_sha256 != authority.authority_sha256
            or binding.intake_store_id != authority.intake_store_id
            or binding.requested_model != authority.model or binding.requested_effort != authority.effort
            or binding.candidate_id != manifest.candidate_id or binding.baseline_id != manifest.baseline_id):
        raise ValueError("Prefinal role choice differs from the app-owned confirmed assessment.")


def _app_confirmation_base(manifest, phase, frozen, ledger, objective):
    record = judge._base_receipt(manifest, phase, frozen, ledger, objective)
    record.update(schema_version="app-owned-confirmation-receipt.v1", synthetic=manifest.fixture_only,
        fixture_only=manifest.fixture_only, provider_verified=False,
        authority_sha256=manifest.authority_sha256, custody_mode="app_owned_process")
    if type(manifest) is CombinedAppOwnedJudgeManifest:
        record.update(_combined_receipt_fields(manifest))
        record["schema_version"] = "app-owned-combined-confirmation-receipt.v2"
    return record


def _require_native_model_profile(info, authority):
    """An authenticated artifact is still unusable under a different host profile."""
    pinned = getattr(authority, "feature_transform_version", None)
    transformed = info["schema_version"] == TRANSFORMED_MODEL_SCHEMA
    if (pinned not in (None, TRANSFORM_VERSION) or transformed != (pinned is not None)
            or info.get("transform_version") != pinned):
        raise ValueError("Frozen model does not match the admitted feature transform profile.")


def _evaluate_app_owned_confirmation(*, manifest, approved_manifest_sha256, authority, intake_receipt,
        custody, confirmation_ledger, development_csv, recipe_bytes, model_bytes, baseline_bytes,
        partition_receipt_sha256, result_path, intake_ledger=None):
    """Private evaluator-process call; no plaintext Confirmation file or role access."""
    if intake_ledger is not None:
        require_legacy_unmarked_ledgers(intake_ledger)
    if type(custody) is CustodyContext:
        require_legacy_unmarked_ledgers(custody.ledger, confirmation_ledger)
    _verify_app_authority(manifest, authority, intake_receipt)
    combined = type(manifest) is CombinedAppOwnedJudgeManifest
    if combined:
        _verify_combined_intake(manifest, None, custody, confirmation_ledger, intake_ledger, intake_receipt)
    recipe, info, objective, minimize = judge._validate_frozen_host(manifest, approved_manifest_sha256,
        custody, confirmation_ledger, recipe_bytes, model_bytes, baseline_bytes,
        manifest_type=CombinedAppOwnedJudgeManifest if combined else AppOwnedJudgeManifest)
    _require_native_model_profile(info, authority)
    parts = materialize_static_dev_partitions(development_csv, recipe_bytes,
        expected_development_sha256=manifest.binding.source_sha256, expected_recipe_sha256=manifest.binding.recipe_sha256,
        **({"feature_transform_version": info["transform_version"]} if info.get("transform_version") is not None else {}))
    part = parts.receipt
    if (canonical_sha256(part) != _digest(partition_receipt_sha256)
            or part["training_sha256"] != manifest.binding.training_sha256
            or part["confirmation_sha256"] != manifest.confirmation_sha256
            or part["class_order_sha256"] != manifest.binding.class_order_sha256
            or part["training_rows"] != info["training_rows"]
            or (combined and part["training_rows"] + part["confirmation_rows"] != manifest.combined_derivation.development_rows)):
        raise ValueError("Frozen model and Confirmation differ from admitted DEV membership.")
    if custody.ledger.state(manifest._frozen("holdout", manifest.digest())).status != "unattempted":
        raise ValueError("A previous final reservation prevents this Confirmation.")
    path = judge._output_path(result_path)
    _probe_result_storage(path)
    frozen = manifest._frozen("confirmation", manifest.digest())
    attempt = confirmation_ledger.reserve(frozen)
    try:
        rows, score, baseline_score = judge._score_bytes(parts.confirmation_csv, manifest.confirmation_sha256,
            recipe, info, objective, model_bytes, manifest, baseline_bytes)
        if combined and rows != part["confirmation_rows"]:
            raise ValueError("Measured Confirmation population differs from committed derived DEV.")
        passed = judge._passes(recipe, score, minimize)
        result = {**_app_confirmation_base(manifest, "confirmation", frozen, confirmation_ledger, objective),
                  "rows": rows, "score": score, "confirmation_passed": passed}
        if baseline_score is not None:
            gain, gain_passed = judge._gain_and_gate(recipe, objective, score, baseline_score)
            result.update(baseline_score=baseline_score, baseline_gain=gain, baseline_gain_passed=gain_passed,
                          confirmation_passed=passed and gain_passed)
    except Exception:
        confirmation_ledger.finish(frozen, attempt)
        raise ValueError("App-owned Confirmation could not be scored; reservation consumed.") from None
    digest = judge._durable_result(path, result)
    if confirmation_ledger.finish(frozen, attempt, result_sha256=digest) != LedgerState("committed", digest):
        raise ValueError("App-owned Confirmation aggregate commit could not be verified.")
    return result


def build_sealed_fixture_final_packet(*, manifest, confirmation, confirmation_receipt_sha256,
                                     authority_sha256, candidate_id, baseline_id):
    """Build the same aggregate-only choice packet; host verifies Confirmation first."""
    packet = build_final_choice(authority_sha256=authority_sha256, frozen_manifest_sha256=manifest.digest(),
        confirmation_receipt_sha256=confirmation_receipt_sha256, candidate_id=candidate_id,
        confirmation_passed=confirmation["confirmation_passed"], baseline_id=baseline_id)
    payload = json.loads(packet.role_context.messages[1][1])
    payload["confirmation_measurement"] = {name: confirmation[name] for name in
        ("metric_id", "rows", "score", "baseline_rule_id", "baseline_score", "baseline_gain",
         "baseline_gain_passed") if name in confirmation}
    if type(manifest) is CombinedAppOwnedJudgeManifest:
        # A factual scope distinction, not protected population or score
        # information. Do not project the derivation or its outer row counts.
        payload["assessment_source_kind"] = "combined-source-derived"
    validate_output(payload, packet.role_context.messages[0][1])
    context = replace(packet.role_context,
        messages=(packet.role_context.messages[0], ("user", canonical_json(payload))))
    return replace(packet, role_context=context)


def _verified_prefinal(binding, relay, packet):
    if (type(relay) is not PrefinalRelayEvidence or relay.digest() != binding.prefinal_relay_evidence_sha256
            or packet.digest() != binding.prefinal_request_sha256):
        raise ValueError("Require exact approved prefinal packet and actual host relay evidence.")
    request, response, diagnostic = map(_llm_json.loads,
        (relay.request_json, relay.response_json, relay.diagnostic_json))
    if type(request) is not dict or type(response) is not dict or type(diagnostic) is not dict:
        raise ValueError("Invalid prefinal relay evidence.")
    request_id = request.get("request_id")
    if type(request_id) is not str or not re.fullmatch(r"[0-9a-f]{32}", request_id):
        raise ValueError("Require an actual admitted relay request identity.")
    context = packet.role_context
    prompt = "\n\n".join(_prompt_message(role, text, context.schema_name) for role, text in context.messages)
    schema = wire_schema_json(context, prompt)
    body = {"request_id": request_id, "role": context.role, "schema_name": context.schema_name,
            "requested_model": binding.requested_model, "requested_effort": binding.requested_effort,
            "messages": [list(item) for item in context.messages], "schema_json": schema,
            "agent_message": prompt + "\n\n<output_schema>\n" + schema + "\n</output_schema>",
            "relay_scope": "assessment_research_only", "assessment_authority_sha256": binding.authority_sha256}
    request_hash = sha256(json_bytes(body))
    raw = response.get("raw_response")
    if (request != {**body, "request_sha256": request_hash} or type(raw) is not str
            or response != {"request_id": request_id, "request_sha256": request_hash, "raw_response": raw}):
        raise ValueError("Prefinal response does not bind the exact app-authored relay request.")
    expected_diagnostic = {"request_sha256": request_hash, "assessment_authority_sha256": binding.authority_sha256,
        "relay_status": "raw_response_received", "relay_scope": "assessment_research_only",
        "provider_verified": False, "provider_request_id": None, "actual_model": None,
        "input_tokens": None, "output_tokens": None, "cost": None, "official_action_authorized": False,
        "source_access_authorized": False, "provider_authenticated_authority": False,
        "research_action_authorized": False, "research_response_eligible": True,
        "response_sha256": sha256(raw.encode("utf-8")), "schema_status": "schema_valid"}
    if (diagnostic != expected_diagnostic
            or any(type(diagnostic[k]) is not type(v) for k, v in expected_diagnostic.items())):
        raise ValueError("Prefinal relay is not an admitted research-only response.")
    choice = decode_assessment_choice(packet, raw)
    if (canonical_sha256(choice) != binding.prefinal_choice_sha256
            or choice["decision"]["action"] != "evaluate_frozen"):
        raise ValueError("Accepted prefinal choice does not request this exact frozen evaluation.")


def _verify_intake(manifest, binding, custody, confirmation_ledger, intake_ledger, intake_receipt):
    if (type(manifest) is CombinedAppOwnedJudgeManifest or type(binding) is CombinedAppOwnedFinalBinding
            or type(intake_receipt) is CombinedSourceIntakeReceipt):
        return _verify_combined_intake(manifest, binding, custody, confirmation_ledger, intake_ledger, intake_receipt)
    if (type(intake_ledger) is not SourceIntakeLedger or type(intake_receipt) is not SourceIntakeReceipt
            or intake_ledger.store_id != binding.intake_store_id
            or intake_receipt.store_id != binding.intake_store_id
            or intake_receipt.receipt_sha256 != binding.intake_receipt_sha256
            or intake_receipt.source.family != manifest.family
            or intake_receipt.source.edition != manifest.edition
            or intake_receipt.source.aliases != manifest.aliases
            or intake_receipt.normalized_sha256 != manifest.holdout_sha256
            or (intake_receipt.raw_sha256 != intake_receipt.normalized_sha256
                and intake_receipt.raw_sha256 not in manifest.holdout_alias_digests)):
        raise ValueError("Committed source identity/aliases/digests differ from the frozen final manifest.")
    details = require_plain(intake_ledger.path)
    if (not stat.S_ISREG(details.st_mode)
            or intake_ledger.store_id in (custody.ledger.store_id, confirmation_ledger.store_id)
            or any(intake_ledger.path.samefile(other.path) for other in (custody.ledger, confirmation_ledger))):
        raise ValueError("Source intake requires its own existing pinned store.")
    if intake_ledger.verify_receipt(intake_receipt) != binding.intake_receipt_sha256:
        raise ValueError("Could not verify committed source intake custody.")


def _verify_combined_intake(manifest, binding, custody, confirmation_ledger, intake_ledger, intake_receipt):
    if (type(manifest) is not CombinedAppOwnedJudgeManifest
            or type(intake_ledger) is not SourceIntakeLedger
            or type(intake_receipt) is not CombinedSourceIntakeReceipt
            or intake_ledger.store_id != intake_receipt.store_id
            or intake_receipt.receipt_sha256 != manifest.source_intake_receipt_sha256
            or intake_receipt.derivation != manifest.combined_derivation
            or intake_receipt.raw_sha256 != manifest.source_full_raw_sha256
            or (intake_receipt.source.family, intake_receipt.source.edition, intake_receipt.source.aliases,
                intake_receipt.holdout_sha256) != (manifest.family, manifest.edition, manifest.aliases,
                                                 manifest.holdout_sha256)
            or not {intake_receipt.raw_sha256, intake_receipt.normalized_sha256} <= set(manifest.holdout_alias_digests)
            or (binding is not None and (
                type(binding) is not CombinedAppOwnedFinalBinding
                or binding.intake_store_id != intake_ledger.store_id
                or binding.intake_receipt_sha256 != intake_receipt.receipt_sha256
                or binding.derivation_sha256 != intake_receipt.derivation.derivation_sha256))):
        raise ValueError("Committed combined-source custody differs from the outer partition manifest.")
    details = require_plain(intake_ledger.path)
    if (not stat.S_ISREG(details.st_mode)
            or intake_ledger.store_id in (custody.ledger.store_id, confirmation_ledger.store_id)
            or any(intake_ledger.path.samefile(other.path) for other in (custody.ledger, confirmation_ledger))):
        raise ValueError("Combined source intake requires its own existing pinned store.")
    if intake_ledger.verify_combined_receipt(intake_receipt) != intake_receipt.receipt_sha256:
        raise ValueError("Could not verify committed combined-source intake custody.")


def _stage(code, function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception:
        # No third-party exception text escapes an evaluator stage.
        raise FinalStageFailure(code) from None


def _checked_metric(function, *args, **kwargs):
    score = function(*args, **kwargs)
    if score is None or not math.isfinite(float(score)):
        raise ValueError("Registered evaluation metric is undefined.")
    return float(score)


def _score(raw, *, development_csv, recipe, info, objective, model_bytes, manifest, baseline_bytes):
    if type(raw) is not bytes or sha256(raw) != manifest.holdout_sha256:
        raise FinalStageFailure("final_source_binding_mismatch")
    header, records = _stage("final_source_schema_invalid", _read_csv, raw)
    if type(manifest) is CombinedAppOwnedJudgeManifest and len(records) != manifest.combined_derivation.holdout_rows:
        raise FinalStageFailure("final_source_binding_mismatch")
    # Compare ALL admitted TRAIN rows (including Confirmation). Preserve the
    # exact stock gates; the optional allowlisted kind identifies only the
    # first failed existing check, for the private post-reservation diagnostic.
    try:
        _validate_deferred_external(development_csv, raw, recipe)
    except PartitionOverlapError as error:
        raise FinalStageFailure("final_source_overlap", overlap_kind=getattr(error, "overlap_kind", None)) from None
    except Exception:
        raise FinalStageFailure("final_source_schema_invalid") from None
    frame = _stage("final_source_schema_invalid", prepare_frame, raw, recipe, holdout=True)
    if len(frame) != len(records):
        raise FinalStageFailure("final_source_schema_invalid")
    labels = _stage("final_source_schema_invalid", lambda: frame[recipe.target_col])
    if info["schema_version"] == TRANSFORMED_MODEL_SCHEMA:
        feature_csv = _stage("final_feature_preparation_failed",
            judge._lexical_feature_csv, header, records, info["feature_cols"])
    else:
        numeric = _stage("final_feature_preparation_failed", _numeric, frame, info["feature_cols"])
        feature_csv = _stage("final_feature_preparation_failed",
            lambda: pd.DataFrame(numeric, columns=info["feature_cols"]).to_csv(index=False).encode())
    prediction = _stage("final_candidate_inference_failed", predict_frozen,
        model_bytes, manifest.model_sha256, manifest.binding, feature_csv)
    score = _stage("final_metric_failed", _checked_metric, score_objective,
        recipe.task, objective, labels, prediction, classes=recipe.classes)
    baseline_score = None
    if baseline_bytes is not None:
        rule = _stage("final_baseline_inference_failed", predict_target_baseline,
            baseline_bytes, manifest.baseline_sha256, manifest.binding,
            manifest.baseline_rule_id, manifest.baseline_decision_sha256, len(frame))
        baseline_score = _stage("final_metric_failed", _checked_metric, score_objective,
            recipe.task, objective, labels, rule, classes=recipe.classes)
    return len(frame), score, baseline_score


def _record_final_failure(code, *, result_path, binding, manifest, custody, frozen, attempt,
                          close_without_result, overlap_kind=None):
    """One private readback/fsync diagnostic, never a score or retry ticket.

    Old v1 receipts without the optional overlap_kind remain valid. The
    bounded category is deliberately not propagated through evaluator IPC.
    """
    if close_without_result:
        try:
            custody.ledger.finish(frozen, attempt)
        except Exception:
            # The reserve is still spent; do not pretend close was verified.
            pass
    try:
        state = custody.ledger.state(frozen)
        status = state.status
    except Exception:
        status = "unknown"
    result = {"schema_version": "sealed-final-failure.v1", "phase": "holdout",
        "error_code": code, "ledger_status": status, "retry_permitted": False,
        "fixture_only": manifest.fixture_only if type(manifest) in (AppOwnedJudgeManifest, CombinedAppOwnedJudgeManifest) else True,
        "score_committed": status == "committed" if status != "unknown" else None,
        "final_binding_sha256": binding.digest(), "custody_binding_sha256": custody.binding_sha256(frozen)}
    kind = safe_overlap_kind(overlap_kind)
    if code == "final_source_overlap" and close_without_result and kind is not None:
        result["overlap_kind"] = kind
    recorded = False
    try:
        # Do not overwrite a prior diagnostic or a possible successful score.
        judge._durable_result(result_path.with_name(result_path.stem + ".failure.json"), result)
        recorded = True
    except Exception:
        pass    # the typed code survives even if diagnostic storage failed
    raise FinalEvaluationFailure(code, status, recorded) from None



def _probe_result_storage(result_path):
    """Check disposable write/readback and file/directory fsync BEFORE spending."""
    marker = b"sealed-fixture-result-storage-probe-v1"
    fd, name = mkstemp(prefix=".sealed-result-preflight-", dir=result_path.parent)
    probe = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(marker)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(result_path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        if judge._read_body(probe, len(marker)) != marker:
            raise OSError("Could not verify disposable aggregate result storage.")
    finally:
        probe.unlink()
        directory = os.open(result_path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def evaluate_sealed_fixture_final(**kwargs):
    """Consume one sealed synthetic final attempt, return committed aggregates only."""
    return _evaluate_sealed_final(**kwargs, app_authority=None)


def _evaluate_app_owned_sealed_final(*, authority, **kwargs):
    """Private evaluator-process call; reverified registry authority required."""
    _verify_app_authority(kwargs["manifest"], authority, kwargs["intake_receipt"], binding=kwargs["binding"])
    return _evaluate_sealed_final(**kwargs, app_authority=authority)


def _assemble_final_result(*, native, manifest, binding, custody, frozen, proof, objective,
                           rows, score, baseline_score, absolute_passed, gain, gain_passed):
    fixture_only = manifest.fixture_only if native else True
    result = {"schema_version": "app-owned-sealed-final-receipt.v1" if native else _RESULT_SCHEMA,
        "phase": "holdout", "fixture_only": fixture_only,
        "synthetic": fixture_only, "official_evaluation": native and not fixture_only, "provider_verified": False,
        "final_binding_sha256": binding.digest(), "frozen_manifest_sha256": manifest.digest(),
        "model_sha256": manifest.model_sha256, "custody_binding_sha256": custody.binding_sha256(frozen),
        "source_intake_receipt_sha256": binding.intake_receipt_sha256,
        "confirmation_receipt_sha256": proof, "prefinal_choice_sha256": binding.prefinal_choice_sha256,
        "metric_id": objective.metric_id, "rows": rows, "score": score,
        "absolute_gate_passed": absolute_passed, "final_gate_passed": absolute_passed}
    if native:
        result.update(authority_sha256=manifest.authority_sha256, custody_mode="app_owned_process")
    if type(manifest) is CombinedAppOwnedJudgeManifest:
        if rows != manifest.combined_derivation.holdout_rows:
            raise ValueError("Measured final population differs from the committed outer partition.")
        result.update(_combined_receipt_fields(manifest))
        result["schema_version"] = "app-owned-combined-final-receipt.v2"
    if baseline_score is not None:
        result.update(baseline_rule_id=manifest.baseline_rule_id, baseline_sha256=manifest.baseline_sha256,
            baseline_decision_sha256=manifest.baseline_decision_sha256, baseline_score=baseline_score,
            baseline_gain=gain, baseline_gain_passed=gain_passed, strict_baseline_improvement=gain > 0,
            comparative_passed=gain_passed and gain > 0,
            final_gate_passed=absolute_passed and gain_passed and gain > 0)
    return result


def _evaluate_sealed_final(*, manifest, binding, approved_final_binding_sha256,
        custody, confirmation_ledger, intake_ledger, intake_receipt, sealed_path, evaluator_key,
        development_csv, recipe_bytes, model_bytes, baseline_bytes, confirmation_receipt_path,
        prefinal_relay, result_path, app_authority):
    require_legacy_unmarked_ledgers(intake_ledger)
    if type(custody) is CustodyContext:
        require_legacy_unmarked_ledgers(custody.ledger, confirmation_ledger)
    native = app_authority is not None
    combined = type(app_authority) is CombinedAssessmentHostAuthority
    binding_type = CombinedAppOwnedFinalBinding if combined else AppOwnedFinalBinding if native else SealedFixtureFinalBinding
    manifest_type = CombinedAppOwnedJudgeManifest if combined else AppOwnedJudgeManifest if native else judge.SyntheticJudgeManifest
    if (os.name != "posix" or type(binding) is not binding_type
            or binding.digest() != _digest(approved_final_binding_sha256)
            or type(evaluator_key) is not bytes or len(evaluator_key) != 32):
        raise ValueError("Require approved sealed fixture final receiver binding and private evaluator key.")
    recipe, info, objective, minimize = judge._validate_frozen_host(manifest, binding.manifest_sha256,
        custody, confirmation_ledger, recipe_bytes, model_bytes, baseline_bytes, manifest_type=manifest_type)
    if native:
        _require_native_model_profile(info, app_authority)
    _verify_intake(manifest, binding, custody, confirmation_ledger, intake_ledger, intake_receipt)
    if (recipe.duplicate_unit_col or recipe.holdout_identity_sha256 not in (None, recipe.holdout_sha256)
            or (binding.baseline_id is None) != (manifest.baseline_rule_id is None)):
        raise ValueError("Transformed Holdout or unbound baseline is unsupported by the sealed fixture receiver.")
    parts = materialize_static_dev_partitions(development_csv, recipe_bytes,
        expected_development_sha256=manifest.binding.source_sha256,
        expected_recipe_sha256=manifest.binding.recipe_sha256,
        **({"feature_transform_version": info["transform_version"]} if info.get("transform_version") is not None else {}))
    part = parts.receipt
    if (canonical_sha256(part) != binding.partition_receipt_sha256
            or part["training_sha256"] != manifest.binding.training_sha256
            or part["confirmation_sha256"] != manifest.confirmation_sha256
            or part["class_order_sha256"] != manifest.binding.class_order_sha256
            or part["training_rows"] != info["training_rows"]
            or (combined and part["training_rows"] + part["confirmation_rows"] != manifest.combined_derivation.development_rows)):
        raise ValueError("Frozen model/Confirmation do not match the exact admitted DEV split.")

    sealed = Path(sealed_path).absolute()
    details, parent = require_plain(sealed), require_plain(sealed.parent)
    if (not stat.S_ISREG(details.st_mode) or details.st_mode & 0o077
            or not stat.S_ISDIR(parent.st_mode) or parent.st_mode & 0o077
            or any(sealed.samefile(ledger.path) for ledger in (custody.ledger, confirmation_ledger, intake_ledger))):
        raise ValueError("Require a private evaluator-owned sealed artifact, not a research or ledger path.")
    confirmation_path = Path(confirmation_receipt_path).absolute()
    if confirmation_path.samefile(sealed):
        raise ValueError("Confirmation receipt aliases the sealed artifact.")
    result_path = judge._output_path(result_path)

    proof = judge._valid_confirmation_record(confirmation_path, manifest, recipe, objective, minimize,
        confirmation_ledger, base_receipt=_app_confirmation_base if native else judge._base_receipt)
    if proof != binding.confirmation_receipt_sha256:
        raise ValueError("Committed Confirmation differs from approved prefinal proof.")
    confirmation_bytes = judge._read_body(confirmation_path, judge._MAX_RECEIPT)
    if sha256(confirmation_bytes) != proof:
        raise ValueError("Committed Confirmation receipt changed.")
    confirmation = _llm_json.loads(confirmation_bytes)
    if confirmation["rows"] != part["confirmation_rows"]:
        raise ValueError("Committed Confirmation population differs from the admitted partition.")
    packet = build_sealed_fixture_final_packet(manifest=manifest, confirmation=confirmation,
        confirmation_receipt_sha256=proof, authority_sha256=binding.authority_sha256,
        candidate_id=binding.candidate_id, baseline_id=binding.baseline_id)
    _verified_prefinal(binding, prefinal_relay, packet)

    # A missing crypto backend or unsupported result filesystem is a
    # reversible deployment failure: detect it before spending a final attempt.
    # These probes use only fixed invented bytes, never the sealed artifact.
    vault.verify_vault_available(evaluator_key)
    _probe_result_storage(result_path)
    frozen = binding.frozen(manifest)
    attempt = custody.ledger.reserve(frozen)
    try:
        # This is the first sealed artifact-body read and the only decryption.
        # The source ledger is revalidated inside the authenticated vault.
        encrypted = _stage("final_sealed_read_failed", judge._read_body, sealed,
            vault._MAX_COMBINED_ARTIFACT_BYTES if combined else _MAX_SEALED_BYTES)
        if combined:
            raw = _stage("final_vault_open_failed", vault.open_committed_combined_holdout,
                artifact=encrypted, key=evaluator_key, intake_ledger=intake_ledger, intake_receipt=intake_receipt,
                final_custody=custody, frozen_binding=frozen, final_attempt_id=attempt)
        else:
            raw = _stage("final_vault_open_failed", vault.open_committed_source,
                artifact=encrypted, key=evaluator_key, intake_ledger=intake_ledger, intake_receipt=intake_receipt)
        rows, score, baseline_score = _score(raw, development_csv=development_csv, recipe=recipe,
            info=info, objective=objective, model_bytes=model_bytes, manifest=manifest, baseline_bytes=baseline_bytes)
        absolute_passed = _stage("final_metric_failed", judge._passes, recipe, score, minimize)
        if baseline_score is not None:
            gain, gain_passed = _stage("final_metric_failed", judge._gain_and_gate, recipe, objective, score, baseline_score)
    except Exception as error:
        code = error.error_code if type(error) is FinalStageFailure else "final_scoring_failed"
        _record_final_failure(code, result_path=result_path, binding=binding, manifest=manifest,
            custody=custody, frozen=frozen, attempt=attempt, close_without_result=True,
            overlap_kind=error.overlap_kind if type(error) is FinalStageFailure else None)

    try:
        result = _assemble_final_result(native=native, manifest=manifest, binding=binding, custody=custody,
            frozen=frozen, proof=proof, objective=objective, rows=rows, score=score, baseline_score=baseline_score,
            absolute_passed=absolute_passed, gain=gain if baseline_score is not None else None,
            gain_passed=gain_passed if baseline_score is not None else None)
    except Exception:
        _record_final_failure("final_result_assembly_failed", result_path=result_path, binding=binding,
            manifest=manifest, custody=custody, frozen=frozen, attempt=attempt, close_without_result=True)
    try:
        digest = judge._durable_result(result_path, result)
    except Exception:
        # Possible partial or fully fsynced result, but never a confirmed
        # ledger score. Keep reservation consumed/unconfirmed, not closed.
        _record_final_failure("final_result_storage_failed", result_path=result_path, binding=binding,
            manifest=manifest, custody=custody, frozen=frozen, attempt=attempt, close_without_result=False)
    try:
        if custody.ledger.finish(frozen, attempt, result_sha256=digest) != LedgerState("committed", digest):
            raise ValueError("Final aggregate commit could not be verified.")
    except Exception:
        # State may prove it already committed; only keyless publication
        # recovery is allowed, never a repeat evaluation.
        _record_final_failure("final_result_commit_unconfirmed", result_path=result_path, binding=binding,
            manifest=manifest, custody=custody, frozen=frozen, attempt=attempt, close_without_result=False)
    return result
