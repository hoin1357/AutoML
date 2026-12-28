"""App-owned final-assessment choice packets, not an evaluation authority.

A future explicitly enabled final-capable host must create the authority
binding *before* Search, record the actual LLM answer and verify independent
Confirmation custody before using these packets. An ordinary DEV-only run
cannot use them; this module opens no files and performs no fit or score.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
import re

from harness import _llm_json
from harness.broker.context import RoleContext
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json
from harness.contracts.common import canonical_sha256
from .declarative_dev_evidence import measured_dev_rows

_POLICY = "trusted_declarative_assessment"
_ID = re.compile(r"decl-[0-9a-f]{24}\Z")
_FREEZE_ROLES = ("freeze_for_confirmation", "hold", "report", "separate_study")
_FINAL_ROLES = ("evaluate_frozen", "hold", "report", "separate_study")
_FREEZE = """You are the app's model-design role deciding the next action on a freshly authorized prospective assessment. The app has measured the listed Search experiments only. Choose freeze_for_confirmation for ONE exact measured model only if the evidence warrants it, or hold, report, or propose a separate study. Do not choose a different feature set or parameter map here. If an agreed comparison rule is required, the exact baseline measurement must be present and named. The app, not you, freezes its model and judges Confirmation. A Search score is not independent evaluation. You have no held data or official score. Do not add files, code, paths or claims of external provider authorization. """
_FINAL = """You are the app's research role deciding whether to request one independent final evaluation of the exact model already frozen and measured on Confirmation. Choose evaluate_frozen only if the given Confirmation passed and the agreed assessment remains appropriate; otherwise hold, report, or propose a separate study. Never change the model, threshold, baseline, classes or split. The app owns the judge and decides whether the one-use reservation is available. No final labels or result have been shown. This reply is a research decision, not storage access or provider authorization."""


def _digest(v):
    if type(v) is not str or not re.fullmatch(r"[a-f0-9]{64}", v):
        raise ValueError("A pinned SHA-256 binding is required.")
    return v


@dataclass(frozen=True)
class AssessmentChoicePacket:
    phase: str
    role_context: RoleContext
    authority_sha256: str
    choice_binding_sha256: str
    candidate_ids: tuple[str, ...]
    baseline_ids: tuple[str, ...]
    comparison_required: bool
    available_actions: tuple[str, ...]

    def digest(self):
        return canonical_sha256({"phase": self.phase, "authority_sha256": self.authority_sha256,
            "choice_binding_sha256": self.choice_binding_sha256,
            "messages": self.role_context.messages, "schema": self.role_context.schema_json,
            "role": self.role_context.role, "schema_name": self.role_context.schema_name})


def _schema(actions, candidates, baselines, *, final=False):
    return {"type": "object", "additionalProperties": False,
            "required": ["action", "candidate_id", "baseline_id", "reason"],
            "properties": {"action": {"type": "string", "enum": list(actions)},
                "candidate_id": {"type": ["string", "null"], "enum": [*candidates, None]},
                "baseline_id": {"type": ["string", "null"], "enum": [*baselines, None]},
                "reason": {"type": "string", "minLength": 1, "maxLength": 500}}}


def _new_packet(phase, payload, authority, binding, candidates, baselines, actions, comparison_required):
    instruction = _FREEZE if phase == "freeze" else _FINAL
    validate_output(payload, instruction)
    context = RoleContext((("system", instruction), ("user", canonical_json(payload))),
        "model_design" if phase == "freeze" else "pre_holdout_decision",
        "DeclarativeFreezeChoice" if phase == "freeze" else "DeclarativeFinalChoice",
        canonical_json(_schema(actions, candidates, baselines, final=phase == "final")))
    return AssessmentChoicePacket(phase, context, authority, binding, tuple(candidates),
                                  tuple(baselines), comparison_required, tuple(actions))


def build_freeze_choice(state: dict, *, authority_sha256: str, recipe_sha256: str,
                        comparison_rule_id: str | None) -> AssessmentChoicePacket:
    """Offer the measured models only, on an explicitly prospective run."""
    _digest(authority_sha256); _digest(recipe_sha256)
    binding = state.get("binding") or {}
    if (state.get("status") != "search_completed_for_assessment" or binding.get("decision_policy") != _POLICY
            or binding.get("assessment_authority") != authority_sha256 or binding.get("recipe") != recipe_sha256):
        raise ValueError("This is not a fresh explicitly authorized assessment Search run.")
    rows = measured_dev_rows(state, include_transform_spec=True)
    models = [row for row in rows if row["measurement_kind"] == "model"]
    baselines = [row for row in rows if row["measurement_kind"] == "baseline" and row["rule_id"] == comparison_rule_id]
    if comparison_rule_id is not None and comparison_rule_id not in {"majority_class", "class_prior", "constant_mean", "constant_median"}:
        raise ValueError("Agreed comparison rule is not supported by the frozen evaluator.")
    choices = tuple(_FREEZE_ROLES if models and (comparison_rule_id is None or baselines) else _FREEZE_ROLES[1:])
    content = {"phase": "after_registered_search", "models": models, "comparison_rule_id": comparison_rule_id,
               "measured_comparison": baselines, "confirmation_performed": False, "official_evaluation": False,
               "choices": choices}
    data_binding = canonical_sha256({"source_binding": binding, "measurements": rows, "comparison_rule": comparison_rule_id})
    return _new_packet("freeze", content, authority_sha256, data_binding,
        [row["experiment_id"] for row in models], [row["experiment_id"] for row in baselines],
        choices, comparison_rule_id is not None)


def build_final_choice(*, authority_sha256: str, frozen_manifest_sha256: str,
                       confirmation_receipt_sha256: str, candidate_id: str, confirmation_passed: bool,
                       baseline_id: str | None = None) -> AssessmentChoicePacket:
    """Only a host-verified committed Confirmation receipt may supply these facts."""
    for value in (authority_sha256, frozen_manifest_sha256, confirmation_receipt_sha256): _digest(value)
    if (type(candidate_id) is not str or not _ID.fullmatch(candidate_id) or type(confirmation_passed) is not bool
            or (baseline_id is not None and (type(baseline_id) is not str or not _ID.fullmatch(baseline_id)))):
        raise ValueError("Invalid frozen-model choice identity.")
    actions = _FINAL_ROLES if confirmation_passed else _FINAL_ROLES[1:]
    content = {"phase": "after_confirmation", "candidate_id": candidate_id,
               "baseline_id": baseline_id, "confirmation_passed": confirmation_passed,
               "official_evaluation_performed": False, "choices": actions}
    binding = canonical_sha256({"manifest": frozen_manifest_sha256, "confirmation": confirmation_receipt_sha256,
                                 "candidate": candidate_id, "baseline": baseline_id})
    return _new_packet("final", content, authority_sha256, binding, [candidate_id],
        [baseline_id] if baseline_id else [], actions, baseline_id is not None)


# Only these two inconsistencies can come from a schema-valid freeze reply
# and receive one bounded new role decision. Never retry injection, unbound
# IDs, malformed responses, transport failures or any prefinal answer.
_FREEZE_ERRORS = {
    "freeze_missing_measurement": "Freezing requires a named measured candidate and any required measured comparison.",
    "stop_named_candidate": "A stop cannot select a candidate. The comparison may be cited as evidence or left null.",
}


class FreezeSelectionMismatch(ValueError):
    """App-owned semantic rejection, never an admitted research decision."""

    def __init__(self, code):
        self.code = code
        super().__init__(_FREEZE_ERRORS[code])


def build_freeze_recovery(packet, *, rejection_sha256, code):
    """New request bound to exactly one verified rejection; no new authority."""
    if (type(packet) is not AssessmentChoicePacket or packet.phase != "freeze"
            or packet.role_context.is_recovery or code not in _FREEZE_ERRORS):
        raise ValueError("Recovery requires a first freeze request and an admitted semantic rejection.")
    binding = canonical_sha256({"first_packet_sha256": packet.digest(),
                                "rejection_sha256": _digest(rejection_sha256), "reason": code})
    actions = packet.available_actions
    if code == "stop_named_candidate":
        # Do not promote a prior explicit stop into a possible freeze.
        actions = tuple(a for a in actions if a != "freeze_for_confirmation")
    payload = _llm_json.loads(packet.role_context.messages[1][1])
    payload.update(choices=actions, previous_validation_error={
        "reason": code, "guidance": _FREEZE_ERRORS[code], "attempt_ordinal": 2,
        "last_attempt": True, "evidence_binding_sha256": binding})
    result = _new_packet("freeze", payload, packet.authority_sha256, binding,
        packet.candidate_ids, packet.baseline_ids, actions, packet.comparison_required)
    return replace(result, role_context=replace(result.role_context, is_recovery=True))


def decode_assessment_choice(packet: AssessmentChoicePacket, raw_response: str) -> dict:
    """Validate exact app-role response; return evidence, never a permission to read data."""
    if type(packet) is not AssessmentChoicePacket or type(raw_response) is not str or not 0 < len(raw_response.encode()) <= 4096:
        raise ValueError("Invalid assessment choice response.")
    decoded = _llm_json.loads(raw_response)
    if type(decoded) is not dict or set(decoded) != {"action", "candidate_id", "baseline_id", "reason"}:
        raise ValueError("Expected one exact assessment choice.")
    action, candidate, baseline, reason = (decoded[k] for k in ("action", "candidate_id", "baseline_id", "reason"))
    if (action not in packet.available_actions or type(reason) is not str or not 0 < len(reason.strip()) <= 500
            or len(reason) > 500 or (candidate is not None and candidate not in packet.candidate_ids)
            or (baseline is not None and baseline not in packet.baseline_ids)):
        raise ValueError("Choice differs from the admitted measured evidence.")
    if packet.phase == "freeze":
        # Check all fields before allowing any recovery for a mismatched pair.
        validate_output(decoded, packet.role_context.messages[0][1])
        if action == "freeze_for_confirmation":
            if candidate not in packet.candidate_ids or (packet.comparison_required and baseline not in packet.baseline_ids):
                raise FreezeSelectionMismatch("freeze_missing_measurement")
        elif candidate is not None:
            raise FreezeSelectionMismatch("stop_named_candidate")
        # For a stop, an exact measured comparator is evidence ONLY. Do not
        # clear its ID or fill in a missing one: preserve the actual LLM wire.
    elif packet.phase == "final":
        if candidate != packet.candidate_ids[0] or baseline != (packet.baseline_ids[0] if packet.baseline_ids else None):
            raise ValueError("Final decision must preserve the frozen candidate and comparison.")
        validate_output(decoded, packet.role_context.messages[0][1])
    else:
        raise ValueError("Invalid assessment phase.")
    return {"schema_version": "declarative-assessment-choice.v1", "phase": packet.phase,
            "authority_sha256": packet.authority_sha256, "choice_binding_sha256": packet.choice_binding_sha256,
            "request_sha256": packet.digest(), "raw_response_sha256": sha256(raw_response.encode()).hexdigest(),
            "decision": decoded, "provider_verified": False, "official_access_authorized": False}
