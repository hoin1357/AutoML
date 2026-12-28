"""Authorize, validate and commit independent role calls."""

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import RLock
from uuid import uuid4

from pydantic import ValidationError

from harness import _llm_json
from harness.contracts.consultation import _scope_keys, explicit_acceptance, render_consultation_offer, validate_consultation_scope

from . import consultation_intent, injection_guard
from .capabilities import DATA_KINDS
from .column_eligibility import column_input_exclusion
from .context import ContextBuilder, RoleArtifact, RoleContext, RoleScope
from .dto import ROLE_DTOS
from .release import UNTRUSTED_DATA_CONTEXT_VERSION, PromptRelease, canonical_json, digest
from .transport import APITransport, TransportResult, TransportStatus, is_dot_dev_runtime, normalize_transport_result, send_attempt


STATUS_ERRORS = {
    "refusal": "LLM_REFUSAL",
    "incomplete": "LLM_INCOMPLETE",
    "missing_output": "LLM_MISSING_OUTPUT",
    "unsupported": "LLM_CONFIG_UNSUPPORTED",
    "not_configured": "LLM_NOT_CONFIGURED",
    "timeout": "LLM_TIMEOUT",
    "rate_limited": "LLM_RATE_LIMITED",
    "quota_exceeded": "LLM_QUOTA_EXCEEDED",
    "unavailable": "LLM_UNAVAILABLE",
    "rejected": "LLM_PROVIDER_REJECTED",
}


class BrokerError(RuntimeError):
    def __init__(self, code: str, *, reason: str | None = None, detail_code: str | None = None,
                 transport_status: TransportStatus | None = None):
        self.code = code
        self.reason = reason
        self.detail_code = detail_code
        self.transport_status = transport_status
        super().__init__(code)


@dataclass(frozen=True)
class BrokerRequest:
    request_id: str
    logical_request_id: str
    llm_attempt_id: str
    role_session_id: str
    scope: RoleScope
    artifact_scope: str
    parent_state_hash: str
    prompt_release_id: str
    input_artifact_hashes: tuple[tuple[str, str], ...]
    rendered_context_hash: str
    context: RoleContext
    validation_context: RoleContext


@dataclass(frozen=True)
class Receipt:
    response_json: str
    duplicate: bool

    @property
    def envelope(self) -> dict:
        return json.loads(self.response_json)


_SCOPE_SELECTION_FIELDS = ("accepted_terms", "rejected_terms", "rejected_external_tables", "excluded_inputs")
_SCOPE_DETAIL_FIELDS = (*_SCOPE_SELECTION_FIELDS, "open_hypotheses", "data_limitations")
_SCOPE_FIELDS = (
    "recommended_track", "proposed_direction", "proposed_grain", "enrichment_suggestions",
    "infeasible_requests", "required_additional_data", "data_evidence_ids",
    "adjustment_reason", "unobserved_signals", "decision_terms", *_SCOPE_DETAIL_FIELDS,
)
_LEGACY_CONSULTATION_FIELDS = {"questions", "customer_brief", "ready_for_ontology", "ready_for_training", "open_questions"}

_REVISION_CONTEXTS = {"5": "5", "6": "6", UNTRUSTED_DATA_CONTEXT_VERSION: "6"}


def _semantic_consultation(state) -> bool:
    return state.get("awaiting_offer") is True and state.get("semantic_consultation") is True


def _scope_signature(payload: dict) -> str:
    return canonical_json({key: payload.get(key) for key in _SCOPE_FIELDS})


def _decision_terms_dump(terms) -> dict:
    result = terms.model_dump(mode="json", exclude_none=True)
    # Unknown cost and capacity have been explicit terms since v2.4.0.
    result.update(capacity=terms.capacity, miss_cost=terms.miss_cost, false_alarm_cost=terms.false_alarm_cost)
    return result


def _payload_dump(payload) -> dict:
    result = payload.model_dump(mode="json", exclude_none=True)
    if getattr(payload, "decision_terms", None) is not None:
        result["decision_terms"] = _decision_terms_dump(payload.decision_terms)
    return result


def _changed_terms(payload, previous_scope: dict) -> list[tuple[object, object]]:
    previous = previous_scope["decision_terms"]
    current = _decision_terms_dump(payload.decision_terms)
    changes = [(previous.get(key), current.get(key)) for key in sorted(previous.keys() | current.keys())
               if previous.get(key) != current.get(key)]
    changes.extend((previous_scope.get(key), getattr(payload, key)) for key in (*_SCOPE_SELECTION_FIELDS, "data_limitations")
                   if previous_scope.get(key) != getattr(payload, key))
    return changes


@dataclass(frozen=True)
class _ScopeAdjustment:
    track: str
    direction: str
    last_customer_turn: str
    questions: tuple[str, ...]
    grain: str | None
    enrichment: tuple[str, ...]
    scope_signature: str | None
    prefix_size: int
    prefix_hash: str
    clarification: tuple[int, str, tuple[str, ...]] | None = None
    request_id: str | None = None

    @classmethod
    def from_offer(cls, payload: dict, turns: list[dict]) -> "_ScopeAdjustment":
        return cls(
            payload["recommended_track"], payload["proposed_direction"].strip(),
            next(turn["turn_id"] for turn in reversed(turns) if turn["role"] == "customer"),
            tuple(payload["questions"]), payload.get("proposed_grain"),
            tuple(payload.get("enrichment_suggestions") or []),
            _scope_signature(payload) if "decision_terms" in payload else None, len(turns), digest(turns),
        )

    def displayed_reply(self, turns: list[dict], *, latest=True):
        if (len(turns) < self.prefix_size + 2 or (latest and len(turns) != self.prefix_size + 2)
                or digest(turns[:self.prefix_size]) != self.prefix_hash):
            return None
        offered, reply = turns[self.prefix_size:self.prefix_size + 2]
        if (offered["role"] != "consultation" or self.direction not in offered["text"]
                or any(question not in offered["text"] for question in self.questions)
                or reply["role"] != "customer"):
            return None
        response = reply.get("scope_response")
        if response is not None:
            if response["proposal_turn_id"] != offered["turn_id"]:
                return None
            choice = response["choice"]
            if choice == "accept" and _explicit_decline(reply["text"]):
                return None
        else:
            choice = "accept" if _plain_acceptance(reply["text"], offered["text"]) else None
        return reply["turn_id"], choice

    def latest_revision_reply(self, turns, *, semantic_proposals=False):
        immediate = self.displayed_reply(turns)
        if immediate is not None or self.clarification is None:
            if immediate and semantic_proposals and not turns[-1].get("scope_response"):
                return immediate[0], None
            return immediate
        size, prefix_hash, questions = self.clarification
        if len(turns) != size + 2 or digest(turns[:size]) != prefix_hash:
            return None
        question, customer = turns[-2:]
        if question["role"] != "consultation" or not all(q in question["text"] for q in questions):
            return None
        response = customer.get("scope_response")
        if customer["role"] != "customer" or (response is not None
                and response["proposal_turn_id"] != turns[self.prefix_size]["turn_id"]):
            return None
        if response is not None:
            return customer["turn_id"], response["choice"]
        # A reply to a linked clarification continues the customer's explicit
        # edit. It cannot accept a proposal or override an intervening refusal.
        original = self.displayed_reply(turns, latest=False)
        stopped = consultation_intent.stop_command if semantic_proposals else _stops_work
        if (original and original[1] == "revise" and all(
                not turn.get("scope_response") and not stopped(turn["text"])
                and (semantic_proposals or not _explicit_decline(turn["text"]))
                for turn in turns[self.prefix_size + 3::2])):
            return customer["turn_id"], "revise"
        return customer["turn_id"], None

    def has_legacy_reply(self, turns, refs):
        # A reference to the original request (or an earlier yes) cannot
        # confirm an alternative which the customer had not yet seen.
        after_request = False
        presented = False
        for turn in turns:
            if turn["role"] == "customer" and turn["turn_id"] == self.last_customer_turn:
                after_request = True
            elif after_request and turn["role"] == "consultation":
                if self.direction in turn["text"] or any(q in turn["text"] for q in self.questions):
                    presented = True
            elif presented and turn["role"] == "customer" and turn["turn_id"] in refs:
                return True
        return False


class AutoMessageBroker:
    def __init__(
        self, release: PromptRelease, transport: APITransport,
        *,
        authorize_attempt: Callable[[BrokerRequest], None] | None = None,
        record_attempt_result: Callable[[BrokerRequest, TransportResult], None] | None = None,
        require_decision_terms: bool | None = None,
        combined_scope=None,
    ):
        self.release = release
        self.transport = transport
        self._authorize_attempt = authorize_attempt
        self._record_attempt_result = record_attempt_result
        self._require_decision_terms = transport.live or require_decision_terms is True
        self._builder = ContextBuilder(release)
        if combined_scope is not None:
            from harness.model_lab.declarative_combined_scope import CombinedRoleScopeProjection
            from .dot_assessment_transport import DotAssessmentResearchTransport

            candidate = transport if type(transport) is DotAssessmentResearchTransport else getattr(transport, "transport", None)
            if type(combined_scope) is not CombinedRoleScopeProjection or type(candidate) is not DotAssessmentResearchTransport:
                raise ValueError("Require an app-owned combined assessment scope projection.")
            combined_scope.checked()
        self._combined_scope = combined_scope
        self._requests: dict[str, BrokerRequest] = {}
        self._attempts: set[str] = set()
        self._receipts: dict[str, tuple[TransportResult, str | None, BrokerError | None]] = {}
        self._committed: dict[tuple[RoleScope, str], str] = {}
        self._logical_requests: dict[tuple[RoleScope, str], tuple[str, RoleContext]] = {}
        self._pending_directions: dict[RoleScope, _ScopeAdjustment] = {}
        self._lock = RLock()

    def prepare(
        self, scope: RoleScope, state: dict, artifacts: tuple[RoleArtifact, ...],
        *, request_id: str | None = None, logical_request_id: str | None = None,
        role_session_id: str | None = None, artifact_scope: str = "test_only",
    ) -> BrokerRequest:
        if (
            state.get("case_id") != scope.case_id or state.get("episode_id") != scope.episode_id
            or state.get("workflow_state") != scope.stage
        ):
            raise PermissionError("Role scope does not match parent state")
        if artifact_scope not in {"test_only", "service"}:
            raise ValueError("Unknown broker artifact scope")
        context = self._builder.build(scope, artifacts)
        if retry_error := state.get("previous_validation_error"):
            context = context.with_previous_validation_error(
                retry_error, repeated=state.get("repeated_validation_error", False),
            )
        if self.transport.live:
            if artifact_scope != "service":
                raise BrokerError("LLM_LIVE_FIXTURE_DENIED")
            if any(json.loads(ref.content_json).get("artifact_scope") == "test_only" for ref in artifacts):
                raise BrokerError("LLM_LIVE_FIXTURE_DENIED")
            if any(item["content"].get("artifact_scope") == "test_only"
                   for item in json.loads(context.messages[1][1])["artifacts"]):
                raise BrokerError("LLM_LIVE_FIXTURE_DENIED")
            if self._authorize_attempt is None or self._record_attempt_result is None:
                raise BrokerError("LLM_LIVE_BUDGET_REQUIRED")
            config = self.transport.run_spec()
            if canonical_json(config) != self.release.model_config_json:
                raise BrokerError("LLM_RUN_SPEC_MISMATCH")
        request_id = request_id or uuid4().hex
        with self._lock:
            pending = self._pending_directions.get(scope)
            if pending is not None and pending.scope_signature is not None:
                fields = json.loads(context.schema_json)["$defs"]["ConsultationPayload"]["properties"]
                if "accepted_terms" in fields:
                    inputs = json.loads(context.messages[1][1])["artifacts"]
                    reply = pending.displayed_reply(_consultation_turns(inputs))
                    tainted = {turn_id for risk in json.loads(context.input_risks_json)
                               for turn_id in risk["customer_turn_ids"]}
                    if reply is not None and reply[1] == "accept" and reply[0] not in tainted:
                        context = context.with_confirmed_scope(reply[0], json.loads(pending.scope_signature))
            validation_context = context
            if scope.actor == "customer_simulator" and "proposal_turn_id" in state:
                context = context.for_consultation(proposal_turn_id=state["proposal_turn_id"])
            if scope.actor == "consultation" and state.get("awaiting_offer"):
                turns = _consultation_turns(json.loads(context.messages[1][1])["artifacts"])
                semantic = _semantic_consultation(state)
                reply = pending.latest_revision_reply(turns, semantic_proposals=semantic) if pending else None
                context = context.for_consultation(
                    revision=bool(reply and reply[1] in {"revise", "keep_original"}),
                    proposal_turn_id=turns[pending.prefix_size]["turn_id"] if pending and reply else None,
                    revision_scope=json.loads(pending.scope_signature) if pending and reply and pending.scope_signature else None,
                    visuals=json.loads(self.release.model_config_json).get("consultation_visuals", False),
                    public_research=state.get("public_research"),
                    semantic_proposals=semantic,
                )
            if scope.actor == "ontology" and "public_research" in state:
                context = context.for_research(state["public_research"])
            if (scope.actor in {"consultation", "ontology"} and is_dot_dev_runtime(self.transport)
                    and self.transport.run_spec().get("execution_kind") == "trusted_declarative_dev"):
                from harness.model_lab.declarative_dev import PRE_DESIGN_CAPABILITY_NOTE, pre_design_capabilities

                facts = json.loads(context.messages[1][1])
                facts["app_tool_capabilities"] = pre_design_capabilities()
                context = replace(context, messages=(("system", context.messages[0][1] + PRE_DESIGN_CAPABILITY_NOTE),
                                                     ("user", canonical_json(facts))))
            elif scope.actor in {"consultation", "ontology"}:
                # Informational fact from the actual selected transport (including
                # Studio's wrapper), never a role or caller's run_spec assertion.
                # This is deliberately before rendered_context_hash; no scope
                # or research choice changes, and no evaluation authority.
                from .dot_assessment_transport import DotAssessmentResearchTransport

                candidate = self.transport if type(self.transport) is DotAssessmentResearchTransport else getattr(self.transport, "transport", None)
                if type(candidate) is DotAssessmentResearchTransport:
                    from harness.model_lab.declarative_dev import PRE_DESIGN_CAPABILITY_NOTE, pre_design_capabilities
                    facts = json.loads(context.messages[1][1])
                    from harness.model_lab.static_feature_profile import with_profile_capabilities
                    capabilities = with_profile_capabilities(pre_design_capabilities(),
                                                             candidate.run_spec().get("feature_transform_version"))
                    facts["app_tool_capabilities"] = {**capabilities,
                        "execution_kind": "trusted_declarative_assessment",
                        "assessment_planning": {"final_fit_scope": ["development_excluding_confirmation"],
                            "criterion_modes": ["absolute", "named_baseline_gain"],
                            "criterion_and_scope_require_explicit_pre_search_choice": True,
                            "actual_evaluator_authority": False},
                        "observation_unit": {"physical_key_or_explicit_row_grain": True,
                            "row_grain_requires_single_local_profiled_table": True,
                            "no_fabricated_identity": True}}
                    context = replace(context, messages=(("system", context.messages[0][1] + PRE_DESIGN_CAPABILITY_NOTE
                        + "\n이번 전달 경로는 별도 사전 평가 계획을 명시적으로 정하는 평가 연구용입니다. "
                          "지금은 연구 선택만 가능하며 실제 평가 승인·점수·배포 권한은 없습니다. "
                          "원천 내부에서만 유일한 행 번호·순번과 원천 간에도 같은 관측을 가리키는 식별자를 구분하세요. "
                          "원천 간 고유성은 근거가 있을 때만 주장하세요. 정적 단일 표의 행 하나가 관측 한 건이고 검증된 식별자가 없다면 "
                          "grain_columns=[]와 row_grain_table의 실제 표 ID를 쓰거나 근거 있는 다른 관측 키를 제안하세요. 없는 식별 열을 만들지 마세요. "
                          "온톨로지는 해당 합의에서만 key_columns=[] 및 source_status=documented인 실제 표의 직접 속성을 제시할 수 있습니다. "
                          "근거 있는 물리 관측 키를 선택한 경우 row_grain_table=null. 행 단위나 물리 키를 모두 비워 두지 마세요."),
                        ("user", canonical_json(facts))))
            if self._combined_scope is not None and scope.actor in {"consultation", "ontology"}:
                from harness.model_lab.declarative_combined_scope import COMBINED_SCOPE_CONTEXT_NOTE

                facts = json.loads(context.messages[1][1])
                projected = self._combined_scope.role_facts()
                injection_guard.validate_output(projected, COMBINED_SCOPE_CONTEXT_NOTE)
                facts["combined_outer_scope"] = projected
                context = replace(context, messages=(("system", context.messages[0][1] + COMBINED_SCOPE_CONTEXT_NOTE),
                                                     ("user", canonical_json(facts))))
            request = BrokerRequest(
                request_id=request_id,
                logical_request_id=logical_request_id or request_id,
                llm_attempt_id=uuid4().hex,
                role_session_id=role_session_id or uuid4().hex,
                scope=scope,
                artifact_scope=artifact_scope,
                parent_state_hash=digest(state),
                prompt_release_id=self.release.release_id,
                input_artifact_hashes=tuple((ref.artifact_id, ref.sha256) for ref in artifacts),
                rendered_context_hash=digest([context.messages, context.schema_json]) if context != validation_context
                else digest(context.messages),
                context=context,
                validation_context=validation_context,
            )
            if request_id in self._requests:
                raise BrokerError("LLM_REQUEST_ID_CONFLICT")
            logical_key = (scope, request.logical_request_id)
            if logical_key in self._committed:
                raise BrokerError("LLM_LOGICAL_REQUEST_COMMITTED")
            lineage = (request.parent_state_hash, context)
            prior = self._logical_requests.setdefault(logical_key, lineage)
            if prior != lineage:
                raise BrokerError("LLM_LOGICAL_REQUEST_CONFLICT")
            self._requests[request_id] = request
        return request

    def send(self, request: BrokerRequest) -> TransportResult:
        with self._lock:
            self._assert_issued(request)
            if request.request_id in self._attempts:
                raise BrokerError("LLM_ATTEMPT_ALREADY_SENT")
            if (request.scope, request.logical_request_id) in self._committed:
                raise BrokerError("LLM_LOGICAL_REQUEST_COMMITTED")
            self._attempts.add(request.request_id)
        if self._authorize_attempt is not None:
            self._authorize_attempt(request)
        result = send_attempt(self.transport, request.context)
        if self._record_attempt_result is not None:
            self._record_attempt_result(request, result)
        return result

    def dispatch(self, scope: RoleScope, state: dict, artifacts: tuple[RoleArtifact, ...], **request_options) -> Receipt:
        request = self.prepare(scope, state, artifacts, **request_options)
        return self.accept(request, self.send(request), current_state=state)

    def finalize_consultation(self, scope: RoleScope, artifacts: tuple[RoleArtifact, ...], offer: dict | None) -> dict:
        """Close a displayed offer locally without asking either party to repeat it."""
        context = self._builder.build(scope, artifacts, structural_only=True)
        turns = _consultation_turns(json.loads(context.messages[1][1])["artifacts"])
        with self._lock:
            pending = self._pending_directions.get(scope)
            if (pending is None or offer is None or offer.get("action") != "propose_scope_adjustment"
                    or not pending.request_id or pending.request_id != offer.get("request_id")
                    or self._receipts[pending.request_id][1] != canonical_json(offer)
                    or len(turns) < 2 or turns[-1].get("scope_response") != {
                        "proposal_turn_id": turns[-2]["turn_id"], "choice": "accept"
                    } or pending.displayed_reply(turns) != (turns[-1]["turn_id"], "accept")
                    or turns[-2]["text"] != render_consultation_offer(offer["payload"])):
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="handoff_not_accepted")
            payload = dict(offer["payload"])
            payload.pop("questions")
            payload.update(source_turn_ids=[*payload["source_turn_ids"], turns[-1]["turn_id"]],
                           customer_brief=payload["proposed_direction"], ready_for_training=False,
                           ready_for_ontology=pending.track in {"predictive_modeling", "reframed_prediction"})
            handoff = ROLE_DTOS["consultation"].model_validate({
                "action": "submit_consultation_handoff", "payload": payload,
            })
            _validate_meaning(handoff, context, pending, require_terms=True, extended_consultation=True,
                              strict_question_fields=True, injection_risks=json.loads(context.input_risks_json),
                              semantic_proposals=offer.get("consultation_policy") == consultation_intent.POLICY)
            del self._pending_directions[scope]
            return {"actor": scope.actor, "episode_id": scope.episode_id, "artifact_scope": offer["artifact_scope"],
                    "source": "accepted_offer", "offer_request_id": pending.request_id,
                    "action": handoff.action, "payload": payload}

    def accept(self, request: BrokerRequest, result: TransportResult, *, current_state: dict) -> Receipt:
        result = normalize_transport_result(result)
        with self._lock:
            self._assert_issued(request)
            if request.request_id not in self._attempts:
                raise BrokerError("LLM_ATTEMPT_NOT_SENT")
            previous = self._receipts.get(request.request_id)
            if previous is not None:
                prior_result, response, failure = previous
                if prior_result != result:
                    raise BrokerError("LLM_RESPONSE_CONFLICT")
                if failure is not None:
                    raise BrokerError(failure.code, reason=failure.reason, detail_code=failure.detail_code,
                                      transport_status=failure.transport_status)
                return Receipt(response, duplicate=True)
            try:
                envelope = self._validate_result(request, result, current_state)
            except BrokerError as error:
                self._receipts[request.request_id] = (result, None, BrokerError(
                    error.code, reason=error.reason, detail_code=error.detail_code,
                    transport_status=error.transport_status,
                ))
                raise
            response = canonical_json(envelope)
            if request.scope.actor == "consultation":
                payload = envelope["payload"]
                if envelope["action"] == "propose_scope_adjustment":
                    turns = _consultation_turns(json.loads(request.validation_context.messages[1][1])["artifacts"])
                    self._pending_directions[request.scope] = replace(
                        _ScopeAdjustment.from_offer(payload, turns), request_id=request.request_id,
                    )
                elif envelope["action"] == "ask_questions" and self.release.context_builder_version in _REVISION_CONTEXTS:
                    pending = self._pending_directions.get(request.scope)
                    if pending is not None and pending.scope_signature:
                        turns = _consultation_turns(json.loads(request.validation_context.messages[1][1])["artifacts"])
                        if pending.latest_revision_reply(
                            turns, semantic_proposals=_semantic_consultation(current_state)
                        ) is not None:
                            self._pending_directions[request.scope] = replace(
                                pending, clarification=(len(turns), digest(turns), tuple(payload["questions"])),
                            )
                elif envelope["action"] == "submit_consultation_handoff":
                    self._pending_directions.pop(request.scope, None)
            self._receipts[request.request_id] = (result, response, None)
            self._committed[(request.scope, request.logical_request_id)] = request.request_id
            return Receipt(response, duplicate=False)

    def _assert_issued(self, request: BrokerRequest) -> None:
        if self._requests.get(request.request_id) != request:
            raise BrokerError("LLM_UNKNOWN_REQUEST")

    def _redisplay_offer(self, request, data, current_state, risks):
        """A role may request a new display, never change or accept the signed offer."""
        pending = self._pending_directions.get(request.scope)
        turns = _consultation_turns(json.loads(request.validation_context.messages[1][1])["artifacts"])
        actions = json.loads(request.context.schema_json)["properties"]["action"]["enum"]
        latest = turns[-1]["turn_id"] if turns and turns[-1]["role"] == "customer" else None
        tainted = {turn_id for risk in risks for turn_id in risk["customer_turn_ids"]}
        if (not pending or not pending.request_id or not pending.scope_signature or not latest
                or "redisplay_offer" not in actions
                or set(data) != {"action", "payload"} or data["payload"] != {"source_turn_ids": [latest]}
                or pending.latest_revision_reply(turns, semantic_proposals=True) != (latest, "revise")
                or latest in tainted or consultation_intent.stop_command(turns[-1]["text"])):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_redisplay")

        original_request = self._requests[pending.request_id]

        def data_binding(item):
            ids = {record["artifact_id"] for record in
                   json.loads(item.validation_context.messages[1][1])["artifacts"] if record["kind"] in DATA_KINDS}
            return {name: sha for name, sha in item.input_artifact_hashes if name in ids}

        if data_binding(original_request) != data_binding(request):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_redisplay")
        payload = json.loads(self._receipts[pending.request_id][1])["payload"]
        if "public_research" in current_state:
            _bind_public_permission(payload, current_state["public_research"])
        if _scope_signature(payload) != pending.scope_signature:
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_redisplay")

        # Keep every previously validated field and question verbatim. The newly
        # displayed offer gets its own receipt and must receive its own explicit acceptance.
        payload["source_turn_ids"] = list(dict.fromkeys([*payload["source_turn_ids"], latest]))
        return {
            "consultation_policy": consultation_intent.POLICY,
            "redisplayed_offer_request_id": pending.request_id,
            "schema_version": "2.2", "artifact_scope": request.artifact_scope,
            "request_id": request.request_id, "episode_id": request.scope.episode_id,
            "role_session_id": request.role_session_id, "actor": request.scope.actor,
            "parent_state_hash": request.parent_state_hash,
            "action": "propose_scope_adjustment", "payload": payload,
        }

    def _validate_result(self, request: BrokerRequest, result: TransportResult, current_state: dict) -> dict:
        if digest(current_state) != request.parent_state_hash:
            raise BrokerError("LLM_STALE_RESPONSE")
        if (request.scope, request.logical_request_id) in self._committed:
            raise BrokerError("LLM_LOGICAL_REQUEST_COMMITTED")
        if result.status != "completed":
            raise BrokerError(STATUS_ERRORS[result.status], transport_status=result.status)
        actor = request.scope.actor
        semantic = actor == "consultation" and _semantic_consultation(current_state)
        intent = None
        guard_enabled = (self.release.context_builder_version == UNTRUSTED_DATA_CONTEXT_VERSION
                         and actor in {"consultation", "ontology"})
        risks = json.loads(request.context.input_risks_json)
        try:
            data = _llm_json.loads(result.output)
        except (ValueError, TypeError):
            raise BrokerError("LLM_SCHEMA_INVALID", reason="invalid_json") from None
        try:
            if guard_enabled:
                injection_guard.validate_output(data, request.context.messages[0][1], risk_present=bool(risks))
            if semantic and isinstance(data, dict) and data.get("action") == "end_consultation":
                return _validated_end(request, data, risks)
            if semantic and isinstance(data, dict) and data.get("action") == "redisplay_offer":
                return self._redisplay_offer(request, data, current_state, risks)
            if (actor == "consultation" and isinstance(data, dict) and isinstance(data.get("payload"), dict)
                    and ("changes" in data["payload"] or (current_state.get("awaiting_offer")
                         and data.get("action") == "propose_scope_adjustment"
                         and "ConsultationPayload" not in json.loads(request.context.schema_json)["$defs"]))):
                pending = self._pending_directions.get(request.scope)
                if not pending or not pending.request_id or not current_state.get("awaiting_offer"):
                    raise ValueError("A change requires a pending consultation offer.")
                previous = json.loads(self._receipts[pending.request_id][1])["payload"]
                if semantic:
                    if data.get("action") == "propose_scope_adjustment" and data["payload"].get("changes") == []:
                        raise BrokerError("LLM_SCHEMA_INVALID", reason="empty_scope_revision")
                    intent = data["payload"].get("intent")
                    consultation_intent.RevisionEvidence.model_validate(intent)
                data = _merge_revision(data, previous, pending, request, semantic_proposals=semantic)
            if (actor == "consultation" and "public_research" in current_state and isinstance(data, dict)
                    and data.get("action") == "propose_scope_adjustment" and isinstance(data.get("payload"), dict)):
                _bind_public_permission(data["payload"], current_state["public_research"])
            # A simulator may attach a selection to an ordinary reply. Keep its words,
            # but never record a decision when the program displayed no offer.
            if (actor == "customer_simulator" and "proposal_turn_id" in current_state
                    and current_state["proposal_turn_id"] is None and isinstance(data, dict)
                    and isinstance(data.get("payload"), dict)):
                data["payload"].pop("scope_response", None)
            proposal = ROLE_DTOS[actor].model_validate(data)
        except injection_guard.InjectionBlocked:
            raise BrokerError("LLM_PROMPT_INJECTION_BLOCKED") from None
        except ValidationError as error:
            # Send only an allowlisted field name back, never a raw value or validation message.
            fields = {part for issue in error.errors(include_input=False, include_context=False)
                      for part in issue["loc"] if isinstance(part, str)}
            for field in ("objective_spec", "signal_columns", "preserve_class_ratio"):
                if actor == "consultation" and field in fields:
                    raise BrokerError("LLM_SCHEMA_INVALID", reason=f"invalid_{field}") from None
            raise BrokerError("LLM_SCHEMA_INVALID", reason="invalid_response_shape") from None
        except (ValueError, TypeError):
            raise BrokerError("LLM_SCHEMA_INVALID", reason="invalid_response_shape") from None
        try:
            schema = json.loads(request.validation_context.schema_json)
            payload_type = ("ConsultationPayload" if actor == "consultation"
                            else schema["properties"]["payload"]["$ref"].rsplit("/", 1)[1])
            allowed_payload_fields = schema["$defs"][payload_type]["properties"]
            _check_pinned_fields(data, schema, schema["$defs"])
            extended_consultation = actor == "consultation" and "accepted_terms" in allowed_payload_fields
            if (actor == "consultation" and not extended_consultation
                    and not _LEGACY_CONSULTATION_FIELDS <= data["payload"].keys()):
                raise ValueError("Missing fields in the pinned consultation contract.")
        except (ValueError, TypeError):
            raise BrokerError("LLM_SCHEMA_INVALID", reason="invalid_pinned_contract") from None
        if (actor == "consultation" and current_state.get("awaiting_offer")
                and proposal.action == "submit_consultation_handoff"):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="handoff_not_accepted")
        if actor == "consultation" and "public_research" in current_state and current_state.get("awaiting_offer"):
            payload = proposal.payload
            # Repeating a reference or returning [] for an unused question field
            # adds no information. Unknown IDs and substantive values still need validation.
            for field in ("source_turn_ids", "data_evidence_ids", "enrichment_suggestions"):
                if values := getattr(payload, field):
                    setattr(payload, field, list(dict.fromkeys(values)))
            if proposal.action == "ask_questions":
                for field in _SCOPE_FIELDS:
                    if getattr(payload, field) == []:
                        setattr(payload, field, None)
            elif proposal.action == "propose_scope_adjustment" and not semantic:
                _defer_input_selection(payload, request.validation_context)
        if actor == "consultation" and proposal.action == "propose_scope_adjustment":
            terms = proposal.payload.decision_terms
            facts = json.loads(request.context.messages[1][1]).get("app_tool_capabilities", {})
            row_capability = facts.get("observation_unit", {}).get("physical_key_or_explicit_row_grain") is True
            if terms is not None and proposal.payload.recommended_track in {"predictive_modeling", "reframed_prediction"}:
                if (terms.row_grain_table is not None and not row_capability) or (
                        row_capability and not terms.grain_columns and terms.row_grain_table is None):
                    raise BrokerError("LLM_SEMANTIC_INVALID", reason="missing_observation_unit")
        _validate_meaning(
            proposal, request.validation_context, self._pending_directions.get(request.scope),
            require_terms=self._require_decision_terms and "decision_terms" in allowed_payload_fields,
            revision_version=_REVISION_CONTEXTS.get(self.release.context_builder_version),
            extended_ontology="decision_grain" in allowed_payload_fields,
            extended_consultation=extended_consultation,
            strict_question_fields=guard_enabled,
            injection_risks=risks if guard_enabled else [], semantic_proposals=semantic, intent=intent,
        )
        if actor == "customer_simulator" and current_state.get("proposal_turn_id") is not None:
            response = proposal.payload.scope_response
            if response is None or response.proposal_turn_id != current_state["proposal_turn_id"]:
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_customer_scope_response")
        return {
            **({"consultation_policy": consultation_intent.POLICY} if semantic else {}),
            **({"revision_intent": intent} if intent is not None else {}),
            "schema_version": "2.2",
            "artifact_scope": request.artifact_scope,
            "request_id": request.request_id,
            "episode_id": request.scope.episode_id,
            "role_session_id": request.role_session_id,
            "actor": request.scope.actor,
            "parent_state_hash": request.parent_state_hash,
            "action": proposal.action,
            "payload": _payload_dump(proposal.payload),
        }


def _check_pinned_fields(value, schema, definitions):
    """Reject fields or enum values added after this release, including nested ones."""
    if "$ref" in schema:
        schema = definitions[schema["$ref"].rsplit("/", 1)[1]]
    if "anyOf" in schema:
        options = [option for option in schema["anyOf"] if option.get("type") != "null"]
        if options and (isinstance(value, (dict, list)) or value is not None and len(options) == 1):
            _check_pinned_fields(value, options[0], definitions)
    elif "enum" in schema and value not in schema["enum"]:
        raise ValueError("Value outside the pinned role contract.")
    elif isinstance(value, dict) and "properties" in schema:
        properties = schema["properties"]
        if not value.keys() <= properties.keys():
            raise ValueError("Fields outside the pinned role contract.")
        for key, item in value.items():
            _check_pinned_fields(item, properties[key], definitions)
    elif isinstance(value, list) and "items" in schema:
        for item in value:
            _check_pinned_fields(item, schema["items"], definitions)


def _consultation_turns(inputs):
    return [turn for item in inputs if item["kind"] == "transcript" for turn in item["content"]["turns"]]


def _validated_end(request, data, risks):
    turns = _consultation_turns(json.loads(request.validation_context.messages[1][1])["artifacts"])
    tainted = {turn_id for risk in risks for turn_id in risk["customer_turn_ids"]}
    if (set(data) != {"action", "payload"} or not consultation_intent.authored_stop(data["payload"], turns)
            or turns[-1]["turn_id"] in tainted):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_consultation_intent")
    return {"actor": "consultation", "episode_id": request.scope.episode_id, "request_id": request.request_id,
            "artifact_scope": request.artifact_scope, "consultation_policy": consultation_intent.POLICY,
            "action": "end_consultation", "payload": {"source_turn_ids": [turns[-1]["turn_id"]]}}


def _merge_revision(data, previous, pending, request, *, semantic_proposals=False):
    turns = _consultation_turns(json.loads(request.validation_context.messages[1][1])["artifacts"])
    reply = pending.latest_revision_reply(turns, semantic_proposals=semantic_proposals)
    edit = data["payload"]
    options = json.loads(request.context.schema_json)["properties"]["payload"].get("anyOf", [])
    if not options:
        raise ValueError("A clarification cannot revise the displayed scope.")
    schema = options[0]
    if (set(data) != {"action", "payload"} or not reply or reply[1] not in {"revise", "keep_original"}
            or "properties" not in schema
            or data.get("action") != "propose_scope_adjustment" or set(edit) != set(schema["required"])
            or not isinstance(edit["changes"], list) or not edit["changes"]):
        raise ValueError("Expected changes to the displayed offer.")
    allowed = schema["properties"]["changes"]["items"]["properties"]["field"]["enum"]
    seen = set()
    for change in edit["changes"]:
        if not isinstance(change, dict) or set(change) != {"field", "value"}:
            raise ValueError("Invalid change.")
        name = change["field"]
        if name not in allowed or name in seen:
            raise ValueError("Unknown or duplicate change.")
        seen.add(name)
        target = previous["decision_terms"] if name.startswith("decision_terms.") else previous
        target[name.split(".")[-1]] = change["value"]
    previous.update(proposed_direction=edit["proposed_direction"], questions=edit["questions"],
                    adjustment_reason="customer_revision", source_turn_ids=[*previous["source_turn_ids"], reply[0]])
    return {**data, "payload": previous}


def _question_parts(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [" ".join(part.split()) for part in re.split(r"[?\n]+", normalized) if part.strip()]


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


_PUBLIC_SOURCES = {
    "public_holidays": {"공휴일", "휴일", "holidays"},
    "weather_forecast": {"날씨", "기상", "기상예보", "날씨 예보", "weather"},
    "macro_indicator": {"경제 지표", "환율", "ecb"},
    "crossref": {"문헌", "논문", "논문 검색", "문헌 검색"},
}


def _bind_public_permission(payload, allowed):
    """Bind the host choice before validation, display and receipt hashing, including revisions."""
    terms = payload.get("decision_terms")
    if not isinstance(terms, dict):
        return
    denied = {_normalize(name) for group in (
        terms.get("rejected_external_tables"), payload.get("rejected_external_tables"),
        payload.get("rejected_terms"), payload.get("open_hypotheses"),
    ) if isinstance(group, list) for name in group if isinstance(name, str)}
    allow_lookup = allowed is True and not denied.intersection({"추가 조사", "외부 자료", "공개 자료", "외부 조회"})
    authorized = [
        key for key, aliases in _PUBLIC_SOURCES.items() if allow_lookup and key not in denied and not aliases & denied
    ]
    if authorized:
        terms["approved_public_sources"] = authorized
    else:
        # Preserve the canonical shape of a scope with no public permission.
        terms.pop("approved_public_sources", None)


def _defer_input_selection(payload, context):
    """Before the first human offer, leave internal feature selection to ontology."""
    terms = payload.decision_terms
    if terms is None or payload.recommended_track not in {"predictive_modeling", "reframed_prediction"}:
        return
    if (not terms.grain_columns and terms.row_grain_table is None) or not terms.outcome_columns:
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="missing_decision_columns")
    inputs = json.loads(context.messages[1][1])["artifacts"]
    turns = _consultation_turns(inputs)
    # An explicit revision edits a previously displayed contract. Never rewrite it here.
    if any(turn.get("scope_response") for turn in turns):
        return
    clauses = [clause for turn in turns if turn["role"] == "customer"
               for clause in _input_clauses(turn["text"])]
    internal = {(table["table_id"], column["name"]): column
                for item in inputs if item["kind"] in DATA_KINDS for table in item["content"]["tables"]
                if table["source_status"] == "profiled" and table["table_id"] not in terms.accepted_external_tables
                for column in table["columns"]}

    def requested(ref):
        if (ref.table_id, ref.column) not in internal:
            return True
        label = _input_mentions(_input_labels(ref.column, ref.table_id))
        return any(re.search(label, clause) and _requests_named_input(label, clause) for clause in clauses)

    payload.decision_terms = terms.model_copy(update={"signal_columns": [r for r in terms.signal_columns if requested(r)]})
    fields = ("excluded_inputs", "rejected_terms", "open_hypotheses")
    closed = {_normalize(item) for field in fields for item in getattr(payload, field) or ()}
    if not closed:
        return
    # An unmapped business-language veto must remain binding even if its wording
    # differs from the physical column. Defer only unrequested, known fields.
    unmatched = {clause for clause in clauses if _INPUT_EXCLUSION_PREFIX.search(clause)
                 or re.search(_INPUT_EXCLUSION_SUFFIX, clause) or _INPUT_NEGATION.search(clause) or "금지" in clause}
    fixed = {(ref.table_id, ref.column) for ref in (*terms.grain_columns, *terms.outcome_columns)}
    deferred = set()
    for (table, name), column in internal.items():
        full = f"{table}.{name}"
        keys = closed.intersection((_normalize(name), _normalize(full)))
        if not keys:
            continue
        label = _input_mentions(_input_labels(name, table))
        vetoes = {clause for clause in clauses if _customer_excluded_input(label, [clause])}
        unmatched.difference_update(vetoes)
        if not vetoes and (table, name) not in fixed and not column_input_exclusion(name, column):
            deferred.update(keys)
    if deferred and not unmatched:
        cautions = [name for name in payload.excluded_inputs or () if _normalize(name) in deferred]
        if cautions:
            payload.data_limitations = [*(payload.data_limitations or []),
                                        "결정 시점의 가용성을 연구에서 확인할 항목 — " + ", ".join(cautions)]
        for field in fields:
            if values := getattr(payload, field):
                setattr(payload, field, [v for v in values if _normalize(v) not in deferred])


def _explicit_decline(text):
    return re.search(r"^(?:아니요|아니오|거절합니다|동의하지 않|수락하지 않|no\b|i (?:decline|reject)\b)",
                     _normalize(text))


def _plain_acceptance(text: str, offer: str) -> bool:
    """Accept closed assent and affirmative restatements using the offer's own words."""
    words = _normalize(text).rstrip(".! ")
    if explicit_acceptance(text) or re.fullmatch(
        r"(?:네|예|좋습니다|동의합니다|수락합니다|yes|agreed|i (?:agree|accept))"
        r"(?:[, ]+ *(?:그렇게 (?:해 ?주세요|하겠습니다)|제안(?:하신)? ?대로 (?:진행해 ?주세요|하겠습니다)"
        r"|(?:please )?proceed (?:as proposed|with the proposal)|i (?:agree|accept)(?: the proposal)?))?",
        words,
    ):
        return True

    # Free prose may contain a condition, a change of scope, or agreement only
    # with part of an offer. An unknown addition needs a fresh explicit choice.
    match = re.fullmatch(
        r"(?:네|예)[, ]+ *(?:(.+?) 대신 )?(?:말씀하신|제안하신) 대로 (.+?)\s*주(?:세요|십시오)",
        words,
    )
    if not match or re.search(r"[?;,.!]|(?:다면|라면|으면|지만|경우|다만|빼고|일단|먼저라면|말고|없이)", words[3:]):
        return False
    def stems(value):
        return {re.sub(r"(?:합니다|해|할|으로|에서|에|은|는|을|를)$", "", word)
                for word in re.findall(r"[^\W_]+", value)}
    stated = stems(" ".join(group for group in match.groups() if group))
    return bool(stated) and stated <= stems(_normalize(offer)) | {"볼", "보도록"}


# These patterns address explicit assertions about the entire supplied source.
# A missing *decision-time* value and an observed historical column can coexist.
def _claims_missing_observed_column(gaps, visible):
    labels = set()
    for content in visible:
        aliases = {}
        if "supported_grains" in content or "joinable_keys" not in content:
            from ._capabilities_v1 import SIGNAL_LABELS

            aliases = SIGNAL_LABELS
        for table in content["tables"]:
            if table["source_status"] == "profiled":
                labels.update(c["name"] for c in table["columns"] if c.get("missing_rate") != 1)
        for key, signal in content["signals"].items():
            if signal["status"] == "observed_column":
                labels.update(aliases.get(key, ()))
                labels.add(key.replace("_", " "))
                labels.update(ref["column"] for ref in signal["columns"])
    for gap in gaps:
        claim = _normalize(gap)
        for label in labels:
            name = re.escape(_normalize(label))
            if re.search(
                rf"(?:자료|데이터|파일|원장)(?:에(?:는|도)?|상에?)\s*{name}\s*(?:열|컬럼|항목)?[이가]?\s*"
                rf"(?:없|누락|존재하지 않)|(?:\bno\s+{name}\s+(?:field|column)\b|"
                rf"\b(?:dataset|data|file|ledger)\s+(?:contains? no|(?:has|have) no|lacks?)\s+{name}\b)",
                claim,
            ):
                return True
    return False


def _check_scope_columns(terms, selected, *, check_input_eligibility):
    by_column = {}
    grain_refs = {(ref.table_id, ref.column) for ref in terms.grain_columns}
    signal_refs = {(ref.table_id, ref.column) for ref in terms.signal_columns}
    outcome_refs = {(ref.table_id, ref.column) for ref in terms.outcome_columns}
    verified_tables = set()
    historic_publications = set()
    for content in selected:
        windows = [entry for entry in content.get("publication_windows", []) if entry.get("conservative_usable_at")]
        published = {entry["table_id"] for entry in windows}
        historic_publications.update(entry["table_id"] for entry in windows
                                     if entry["publication_relation"] == "after_period")
        for table in content["tables"]:
            # Documented fields can support a conditional, unfitted design.
            # Empty, all-missing and unlinked records cannot supply its values.
            if table["source_status"] not in {"profiled", "documented"}:
                continue
            name = table["table_id"]
            for column in table["columns"]:
                if column["missing_rate"] != 1:
                    by_column.setdefault((name, column["name"]), []).append(column)
            used_external = [c for c in table["columns"] if (name, c["name"]) in signal_refs]
            if table["source_status"] == "profiled" and (name in published or used_external and all(
                    c["availability"] in {"static", "known_in_advance"} and c["missing_rate"] != 1
                    for c in used_external)):
                verified_tables.add(name)
    if terms.row_grain_table is not None:
        row_tables = [table for content in selected for table in content["tables"]]
        if (len(row_tables) != 1 or row_tables[0]["table_id"] != terms.row_grain_table
                or row_tables[0]["source_status"] != "profiled" or row_tables[0].get("external") is True):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="missing_observation_unit")
    accept, reject = set(terms.accepted_external_tables), set(terms.rejected_external_tables)
    if (len(accept) != len(terms.accepted_external_tables) or len(reject) != len(terms.rejected_external_tables)
            or any(not value.strip() for value in accept | reject)
            or accept & reject or not accept <= verified_tables):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_columns")
    for role in ("grain_columns", "signal_columns", "outcome_columns"):
        refs = [(ref.table_id, ref.column) for ref in getattr(terms, role)]
        if len(set(refs)) != len(refs):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_columns")
        for ref in refs:
            # This admits a *historical* version as a candidate. The design
            # must resolve its vintage and lag at each decision origin.
            historical = role == "signal_columns" and ref in outcome_refs and ref[0] in historic_publications
            records = by_column.get(ref)
            if not records or ref[0] in reject:
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_columns")
            if check_input_eligibility and role == "signal_columns":
                invalid_input = ref in grain_refs or (ref in outcome_refs and not historical) or any(
                    not (historical and exclusion == "after_outcome")
                    for record in records if (exclusion := column_input_exclusion(ref[1], record))
                )
            else:
                invalid_input = role != "outcome_columns" and not historical and any(
                    record["availability"] == "after_outcome" for record in records
                )
            if invalid_input:
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_columns")


# A digit followed by 만 denotes ten thousand, not a request to keep only one option.
_ORIGINAL_CHOICE = re.compile(
    r"\b(?:only|just|keep|retain)\b[^.!?]{0,45}\boriginal\b|\boriginal\b[^.!?]{0,25}\b(?:alone|only)\b"
    r"|(?:원안|원래|처음|기존)[^.!?]{0,35}(?:(?<!\d)만|그대로|유지)"
)
_EDIT = re.compile(r"\b(?:instead|change|switch|replace|remove|drop|only|omit|skip|rather)\b|"
                   r"변경|바꿔|바꾸|빼|제외|말고|대신|만(?:\s|요|$)")
_REQUEST = re.compile(r"\b(?:please|send|use|show|keep|remove|drop|replace|change|want|prefer|i.d like)\b|"
                      r"주세요|주십시오|부탁|바랍니다|원합니다|원해요|싶어요|해요|할게요")
_CONDITIONAL = re.compile(r"\b(?:if|unless|maybe|perhaps|provided|might)\b|만약|경우|(?:라면|다면|으면|되면|하면)")
_REMOVAL = re.compile(r"\b(?:drop|remove|omit|exclude|skip|without)\b|빼|제외|생략|없애|쓰지 않")
# In Korean, 취소 can also name the outcome a customer wants to predict.
_STOP = re.compile(r"\b(?:stop|cancel|no thanks|end (?:it|this|here))\b|그만|멈춰|중단"
                   r"|취소(?=\s*(?:$|[.!?,;]|해|하(?:세|십|겠|자|고|기로)|할(?:게|래|까요)|합니"
                   r"|(?:를\s*)?(?:부탁|바랍니다)))"
                   r"|진행하지\s*않|(?<!제외)(?<!생략)하지\s*마")
_REVISION_HOLD = re.compile(r"보류(?=\s*(?:$|하|해|할|합|로|상태로))")
_HOLD_TOPIC = re.compile(r"(.+?)[은는을를](?:\s+(?:일단|우선|계속|그대로))*")
_WHOLE_SCOPE = re.compile(
    r"(?:(?:그럼|다만|일단|우선|이|이번|그|해당|현재|전체|모든)\s+)*"
    r"(?:건|것|일|상담|논의|요청|제안|수정안|범위|진행|작업|시험|테스트|분석|프로젝트|전체|전부|모두|다)"
    r"(?:\s+(?:전체|전부|모두|자체))?"
)
_ADDITIONAL_CHANGE = re.compile(r"\b(?:except|but|also|plus|change|replace)\b|다만|변경|추가|바꿔|바꾸")
_REQUEST_FILLER = frozenset("""
    i we you me us the a an and for of to it that this our your then just only please send use show keep instead
    change switch remove drop replace omit exclude skip would like want prefer original no yes proposal revise revision
    네 예 아니요 아니오 저는 저희 이번 이번에 원래 기존 처음 원안 그거 이것 그렇게 제안 대신 말고
    주세요 주십시오 부탁합니다 부탁해요 바랍니다 원해요 원합니다 싶어요 해요 할게요 봐 방향 내용 수정
""".split())


def _request_words(value):
    words = set(re.findall(r"\d+", value))
    for word in re.findall(r"[^\W_]+", _normalize(value)):
        if re.search(r"[가-힣]$", word):
            word = re.sub(r"(?:으로만|로만|에서|으로|만|을|를|은|는|에|로)$", "", word) or word
        if word not in _REQUEST_FILLER and (word.isdigit() or len(word) > 1):
            words.add(word)
    return words


def _revision_sentences(message):
    return [clause for part in re.split(r"[!?;\n]+|\.(?=\s|\.|$)", message)
            if (clause := _normalize(part))]


def _revision_clauses(message):
    """Find active clauses in a native revision, or None for a stop."""
    if _stops_work(message):
        return None
    active, held = [], False
    for sentence in _revision_sentences(message):
        if not _REVISION_HOLD.search(sentence):
            active.append(sentence)
            continue
        # A hold needs a named task. Only other clauses can supply an active edit.
        for clause in re.split(r",(?!\d)\s*|(?<=보류하[고되])\s+", sentence):
            hold = _REVISION_HOLD.search(clause)
            if hold:
                topic = _HOLD_TOPIC.fullmatch(clause[:hold.start()].rstrip())
                if topic is None or _WHOLE_SCOPE.fullmatch(topic[1]):
                    return None
                held = True
            else:
                active.append(clause)
    return None if held and not _revision_focus(active) else active


_KEEP_INPUTS = re.compile(r"(?:기존\s*)?입력(?:\s*(?:조건|항목|열))?(?:은|는|을|를)?\s*그대로(?:\s*유지)?(?:해|해\s*주세요|합니다)?$")


def _revision_focus(clauses):
    # An explicit request takes precedence over edit vocabulary in an explanation.
    for pattern in (_REQUEST, _EDIT):
        for clause in reversed(clauses):
            if pattern.search(clause) and not _KEEP_INPUTS.fullmatch(clause):
                return clause
    return ""


_MULTIPLIER_WORDS = dict(zip("한 두 세 네 다섯 여섯 일곱 여덟 아홉 열".split(), map(str, range(1, 11))))
_KOREAN_MULTIPLIER = re.compile(
    rf"(?<!\w)({'|'.join(_MULTIPLIER_WORDS)})\s*(?=배(?:로|가|를|는|의|라고|라는|보다)?(?!\w))"
)
_SOURCE_ROW_COUNT = re.compile(
    # A description of the complete collection to split. A subset, a requested
    # window or a separate operational limit must still match the counteroffer.
    r"(?:지금|현재)\s*가진\s+(?:\d+\s*년치\s+)?(?:약\s*)?\d[\d,]*\s*(?:천|만)?\s*건"
    r"(?=\s*(?:을|안에서)\s+(?:공정하게\s+)?(?:나눠|나누|분할))|"
    r"(?:(?:지금|현재)\s+있는|기존|원본|제공된)\s+\d[\d,]*\s*행(?:짜리)?(?=\s*(?:csv(?![a-z0-9_])|파일|데이터))"
)
_NUMERIC_CAVEAT = re.compile(
    r"(?:아직\s*(?:모르겠어요|모르겠습니다|미정입니다)|(?:뜻|의미)(?:은|는|이|가)\s*(?:아니에요|아닙니다|아니라고요))$"
)


def _revision_numbers(value):
    return set(re.findall(r"\d+", _KOREAN_MULTIPLIER.sub(lambda match: _MULTIPLIER_WORDS[match[1]], value)))


# Discard only limits explicitly withdrawn in this clause. Keep replacement
# quantities, comparison costs and dates elsewhere in the same request.
_WITHDRAWN_LIMIT = re.compile(
    r"(?<![\d.])\d[\d,]*\s*(?:개|건|명|줄|열|회|일|주|개월|시간|분|장)"
    r"(?:으로|로)?\s*(?:(?:한정|제한|고정)하지\s*(?:말고|마세요|말아)|말고|대신|(?:이\s*)?아니라)"
)


_REPLACED_CAPACITY = re.compile(
    r"(?<![\d.])(\d[\d,]*)\s*(건|명|줄)(?:이?라고\s*했(?:지만|는데)|이?었(?:지만|는데)|에서)"
    r"[^.!?\n]{0,42}?(?<!\d)(\d[\d,]*)\s*\2(?:까지만|만|으로|로|까지)"
)


# A reported prevalence explains the request. A threshold ("at least", "target")
# or a requested proportion still has to appear in the agreed terms.
_DESCRIPTIVE_PERCENT = re.compile(
    r"(?<![\d.])\d+(?:\.\d+)?\s*%\s*(?:정도라|수준이라|가량이라|정도여서)(?=\s|$)"
)


def _requested_numbers(message):
    return _revision_numbers(" ".join(
        _WITHDRAWN_LIMIT.sub("", _SOURCE_ROW_COUNT.sub("", _DESCRIPTIVE_PERCENT.sub("", clause)))
        for sentence in _revision_sentences(message)
        for clause in re.split(r",\s+", sentence)
        if _REQUEST.search(clause) or not _NUMERIC_CAVEAT.search(clause)
    ))


_INPUT_COMMAND = (
    r"(?:^|,\s*)(?:(?:please|also|instead|and)\s+)*"
    r"(?:(?:revise|change|update)\s+(?:the\s+)?(?:proposal|scope)(?:\s+and\s+|:\s*))?"
    r"(?:(?:i|we)\s+(?:want|would like)\s+to\s+|(?:could|can|would) you\s+(?:please\s+)?)?"
)
_KOREAN_REQUEST_AUXILIARY = r"(?:주(?:세|십|셔|셨|시|실|길|면|고|기|어|었|겠)|줘|부탁)"
# Require a terminal predicate or a continuation that carries the request.
_KOREAN_PREDICATE_END = (
    rf"[가-힣]*(?=\s*(?:$|,|(?:{_KOREAN_REQUEST_AUXILIARY}|싶|보고|예측|비교|검증|진행|사용|활용)\w*\b))"
)
_KOREAN_INPUT_COMMAND = (
    r"(?:(?:도|다|함께|같이|다시|그대로|바로|폭넓게|입력으로|입력에|모델에)\s+)*"
    r"(?:써|쓰(?:세|십|겠|고|며)|쓸게|씁|쓴다|넣(?:어|으세|으십|겠|습)"
    r"|(?:사용|포함|활용|반영|검증)(?:\s*(?:해|하(?:세|십|여|고|겠|며|는\s+(?:걸|것으)로\s+해)|할게|합|한다)|(?=\s*(?:$|,|부탁))))"
    rf"{_KOREAN_PREDICATE_END}"
)
_KOREAN_CHANGE_COMMAND = (
    rf"(?:바꿔|바꾸(?:세|십|고|겠)|바꿉|(?:변경|수정)(?:해|하(?:세|십|여|겠)|합)){_KOREAN_PREDICATE_END}"
)
_KOREAN_NEGATED_EXCLUSION = r"(?:제외|생략)하지\s*(?:않|말|마)"
_KOREAN_EXCLUSION_REVOCATION = (
    rf"(?:(?:제외|생략)하지\s*(?:않(?:아|고|습|겠)|말(?:고|아)|마){_KOREAN_PREDICATE_END}"
    r"|(?:빼는|(?:제외|생략)(?:하는|한)?)\s*(?:조건|제한|방침|규칙|범위)(?:은|는|을|를)?\s*"
    rf"(?:{_KOREAN_CHANGE_COMMAND}|(?:없애|풀어){_KOREAN_PREDICATE_END}))"
)
_INPUT_ATTRIBUTES = r"(?:변수|특성|속성|정보|항목|입력(?:값| 열)?|열|컬럼)"
_LIFT_INPUT_LIMIT = re.compile(
    rf"(?<!\w){_INPUT_ATTRIBUTES}\s*(?:수\s*)?(?:제한|금지|제외)(?:을|를)?\s*"
    r"(?:취소|철회|해제)(?:하고|하며|합니다|할게요|해\s*주세요)(?!\w)"
)
_KOREAN_COUNT = r"\d+\s*개"
_KOREAN_INPUT_OBJECT = rf"{_INPUT_ATTRIBUTES}(?:\s*{_KOREAN_COUNT})?(?:을|를|이|가|은|는|도|과|와|으로|로)?(?!\w)"
_KOREAN_INPUT_MODIFIER = r"(?![\w·/-]+(?:을|를)\s)[\w·/-]+\s+"
_KOREAN_ALL_INPUT_SCOPE = (
    rf"(?<!\w)(?:(?:모든|전체|전부|모두|나머지)\s+(?:{_KOREAN_INPUT_MODIFIER}){{0,3}}{_KOREAN_INPUT_OBJECT}"
    rf"|{_KOREAN_INPUT_OBJECT}\s+(?:최대한\s+)?(?:모두|전부|전체|다)(?:을|를|도|로)?(?!\w))"
)
_ALL_INPUTS = re.compile(
    rf"{_INPUT_COMMAND}(?:use|include)\s+(?:(?:all|every)(?:\s+of)?(?:\s+the)?|the(?=\s+remaining\b))"
    r"(?:(?:\s+(?P<english_count>\d+))?(?:\s+(?:remaining|eligible|available|pre[- ]decision))*"
    r"\s+(?:inputs?|features?|columns?|attributes?|fields?|variables?|information)|\s+remaining)?"
    r"(?=\s*(?:$|[,.)]|except\b|excluding\b|without\b|as inputs?\b|please\b))"
    rf"|(?P<korean_scope>{_KOREAN_ALL_INPUT_SCOPE})\s+"
    rf"(?:{_KOREAN_INPUT_COMMAND}|{_KOREAN_EXCLUSION_REVOCATION}|(?<=로 ){_KOREAN_CHANGE_COMMAND})"
    rf"|(?P<korean_remaining>(?<!\w)나머지(?:\s*{_KOREAN_COUNT})?(?:을|를|는|은)?\s+(?:모두|전부|다)?)"
    rf"\s*{_KOREAN_INPUT_COMMAND}"
    rf"|(?:^|(?:제외하고|빼고|말고)[,\s]+)(?:모두|전부|다)(?:를)?\s*{_KOREAN_INPUT_COMMAND}"
)
_KOREAN_ALL_INPUT_AVAILABILITY = re.compile(
    rf"(?P<scope>{_KOREAN_ALL_INPUT_SCOPE})\s+(?:볼|확인할|조회할|쓸|사용할|활용할)\s+수\s+있(?:어요|습니다|다|죠|고)?$"
)
_KOREAN_SCOPED_INPUT_COMMAND = re.compile(
    r"(?:(?P<exception>[\w.-]+(?:[\s,·]+[\w.-]+){0,3})\s+(?:제외하고|빼고|말고)[,\s]+)?"
    rf"{_KOREAN_INPUT_COMMAND}(?:\s+{_KOREAN_REQUEST_AUXILIARY}\w*(?:\s+(?:해\w*|합\w*))?)?"
)
_KOREAN_POLITE_WISH = re.compile(r"(?:주셨|주었|줬)으면\s+(?:해|합|좋)")
_ENGLISH_EXCLUSION_REVOCATION = re.compile(
    r"\b(?:(?:do not|don't|never)\s+(?:exclude|omit|drop|remove)"
    r"|(?:lift|remove|drop|revoke)\s+(?:the\s+)?exclusion\s+(?:of|on))\b"
)
_INPUT_EXCLUSION_PREFIX = re.compile(
    r"\b(?:except(?: for)?|excluding|without|exclude|omit|drop|remove|skip|"
    r"(?:do not|don't|never)\s+(?:include|use|add|train (?:on|with)))\s+"
)
_INPUT_EXCLUSION_SUFFIX = (
    rf"(?!{_KOREAN_NEGATED_EXCLUSION}|{_KOREAN_EXCLUSION_REVOCATION})"
    r"(?:제외|생략|빼(?:고|줘| 주세요|기|세요)|말고|없이"
    r"|(?:쓰지|넣지|(?:사용|포함|활용|반영|검증)하지)\s*(?:않|말|마)"
    r"|(?:must be|should be|is|stays?)\s+(?:excluded|omitted)\b)"
)
_INPUT_NEGATION = re.compile(
    r"\b(?:do not|don't|not|never|cannot|can't|avoid)\b"
    r"|(?:쓰지|넣지|(?:사용|포함|활용|반영|검증)하지)\s*(?:않|말|마)"
    r"|(?:포함|사용|활용|반영|검증|쓰|넣)[^.!?]{0,6}지\s*마"
)
_COLUMN_LIST = r"(?:[\w.-]+\s*(?:,\s*|and\s+))*"
_KOREAN_INPUT_LIST = r"(?:\s*(?:[,·]|와|과|랑|및|and)\s*(?:[가-힣]+\s+)?[\w.-]+)*"
_QUALIFIED_LIST = re.compile(r"\b([가-힣]+)\s+([가-힣]+)((?:\s*·\s*[가-힣]+)+)")


def _input_labels(column, table=None):
    # Periods may belong to the physical name. Never infer a column by
    # splitting on punctuation, which can yield a match for the empty string.
    name = f"{table}.{column}" if table else column
    spaced = re.sub(r"(?<=[a-z\d])(?=[A-Z])", " ", column).replace("_", " ")
    labels = {_normalize(name), _normalize(column), _normalize(spaced)}
    if "id" in labels:
        labels.update(("식별자", "식별 번호", "ids", "identifier", "identifiers", "record id"))
    return labels - {""}


def _displayed_input_labels(scope, refs):
    """Use a displayed qualifier and a unique structural role, never a dataset's column list."""
    roles = {"mo": ("월", "연월"), "month": ("월", "연월"), "yr": ("연도", "연월"),
             "year": ("연도", "연월"), "type": ("유형",), "condition": ("조건",)}
    direction = _normalize(scope.get("proposed_direction") or "")
    qualifiers = set(re.findall(r"(?<!\w)([가-힣]+)\s+(?:연월|연도|월|유형|조건)", direction))
    if len(qualifiers) != 1:
        return {}
    qualifier, = qualifiers
    aliases = {}
    by_role = {}
    # Count competing columns that were left out of the proposed edit as
    # well. A model cannot disambiguate a request by omitting a candidate.
    names = {(ref["table_id"], ref["column"]) for ref in refs}
    for value in scope.get("excluded_inputs") or ():
        table, _, name = value.rpartition(".")
        if not any(_normalize(name) == _normalize(column) and (not table or table == source)
                   for source, column in names):
            names.add((table, name))
    for table, name in names:
        words = re.sub(r"(?<=[a-z\d])(?=[A-Z])", " ", name).replace("_", " ").casefold().split()
        if len(words) != 2:
            continue
        for index, word in enumerate(words):
            if word in roles:
                family = (table, words[1 - index])
                for suffix in roles[word]:
                    by_role.setdefault(suffix, {}).setdefault(family, []).append(name)
    for suffix, families in by_role.items():
        if len(families) == 1:
            for name in next(iter(families.values())):
                aliases.setdefault(name, set()).add(f"{qualifier} {suffix}")
    return aliases


def _input_mentions(labels):
    labels = {label for label in labels if label}
    if not labels:
        return r"(?!)"
    alternatives = "|".join(re.escape(value) for value in sorted(labels, key=lambda value: (-len(value), value)))
    # Korean particles can attach directly to a physical column name.
    return rf"(?<![^\W가-힣])(?<!\.)(?:{alternatives})(?![^\W가-힣]|\.\w)"


def _input_clauses(text):
    def expand_list(match):
        prefix, first, rest = match.groups()
        return "·".join(f"{prefix} {term.strip()}" for term in (first, *rest.split("·")[1:]))

    # Keep question marks as boundaries when linking an availability statement to a request.
    parts = re.split(r"(\?)|[!;\n]+|\.(?=\s|$)|(?:으니|으니까|지만|다만)\s+", text)
    clauses = [re.sub(r"""[`'"“‘]([\w.-]+)[`'"”’]""", r"\1", _normalize(part))
               for part in parts if part and part.strip()]
    return [_QUALIFIED_LIST.sub(expand_list, clause) for clause in clauses]


def _korean_input_count(scope):
    count = re.search(_KOREAN_COUNT, scope)
    return count[0].removesuffix("개").strip() if count else None


def _all_input_counts(clauses):
    counts = []
    for clause in clauses:
        if _INPUT_NEGATION.search(clause):
            continue
        for match in _ALL_INPUTS.finditer(clause):
            scope = match["korean_scope"] or match["korean_remaining"] or ""
            counts.append(match["english_count"] or _korean_input_count(scope))
    # An availability statement supplies the object of the next standalone request.
    # Check any named exception against individual inputs, just as for a single clause.
    for statement, request in zip(clauses, clauses[1:]):
        available = _KOREAN_ALL_INPUT_AVAILABILITY.search(statement)
        if available is None or _INPUT_NEGATION.search(statement) or _INPUT_NEGATION.search(request):
            continue
        command = _KOREAN_SCOPED_INPUT_COMMAND.fullmatch(request)
        if command is None:
            continue
        exception = command["exception"] or ""
        if not (re.search(_KOREAN_ALL_INPUT_SCOPE, exception)
                or re.match(r"(?:모든|모두|전부|전체|나머지|다(?:\s|$))", exception)):
            counts.append(_korean_input_count(available["scope"]))
    return counts


def _customer_excluded_input(label, clauses):
    for clause in clauses:
        if re.search(
            rf"{label}(?:은|는|을|를|도|만)?{_KOREAN_INPUT_LIST}"
            rf"\s*(?:(?:열|컬럼|변수)(?:은|는|을|를)?\s+)?(?:(?:계속|여전히|그대로)\s+)?"
            rf"(?:(?:(?:어떤|모든)\s+)?모델(?:에도|에서도|에서)\s+)?"
            rf"(?:(?:입력|변수|모델)(?:에(?:는|도)?|에서|으로)\s+)?{_INPUT_EXCLUSION_SUFFIX}", clause
        ) or re.search(
            rf"\bleave\s+(?:the\s+)?{label}(?:\s+(?:column|feature|input))?\s+out\b", clause
        ):
            return True
        # Revoking one exclusion ends the target list of any preceding exclusion.
        exclusions = _ENGLISH_EXCLUSION_REVOCATION.sub(";", clause)
        for match in _INPUT_EXCLUSION_PREFIX.finditer(exclusions):
            if re.search(r"\b(?:do not|don't|never|not)\s+$", exclusions[:match.start()]):
                continue
            targets = re.split(
                r";|\s+\b(?:from|as|for|but|when|instead)\b|[,\s]+\b(?:and\s+)?(?:use|include|keep|add)\b",
                exclusions[match.end():], maxsplit=1,
            )[0]
            if re.search(label, targets):
                return True
    return False


def _requests_named_input(label, clause):
    return bool(re.search(
        rf"{_INPUT_COMMAND}(?:use|include|add|restore|{_ENGLISH_EXCLUSION_REVOCATION.pattern})"
        rf"\s+(?:the\s+)?{_COLUMN_LIST}{label}"
        r"(?=\s*(?:$|,|\b(?:and|but|back)\b|\b(?:as|in|among) (?:an? |the )?(?:model|inputs?|features?)\b|please\b))"
        rf"|{label}(?:은|는|을|를|도)?{_KOREAN_INPUT_LIST}\s*"
        rf"(?:{_KOREAN_INPUT_COMMAND}|{_KOREAN_EXCLUSION_REVOCATION})",
        clause,
    ))


def _scope_column_keys(ref):
    return {_normalize(ref["column"]), _normalize(f'{ref["table_id"]}.{ref["column"]}')}


def _removed_scope_values(previous, current, group):
    before = previous.get(group) or []
    after = current.get(group) or []
    if group == "rejected_external_tables":
        before = [*before, *previous["decision_terms"][group]]
        after = [*after, *current["decision_terms"][group]]
    return {_normalize(value) for value in before} - {_normalize(value) for value in after}


_INPUT_TOTAL = re.compile(rf"(?:총|합계|모두)\s*(\d+)\s*개(?:\s*{_INPUT_ATTRIBUTES})?")
_INPUT_BINDING = re.compile(r'''[“"‘']([^“”"'‘’()\n]{2,60})[”"’']\s*\(([^()\n]+)\)''')
_INPUT_EXCLUSION_RELEASE = re.compile(
    r"(?<!\w)(?:제외(?:해\s*달라는)?|빼\s*달라는)\s*(?:조건|제한)(?:을|를|은|는)?\s+"
    r"(?:철회|해제|취소)(?:합니다|할게요|하겠습니다|해\s*주세요)$"
)
_SMALL_KOREAN_COUNTS = dict(zip("한 두 세 네 다섯 여섯 일곱 여덟 아홉 열".split(), range(1, 11), strict=True))
_CONFIRM_WHOLE_INPUT_SET = re.compile(
    r"(?:(\d{1,6}|" + "|".join(_SMALL_KOREAN_COUNTS) + r")\s*(?:가지|개)(?:을|를)?\s+)?"
    r"(?:모두|전부|다)\s+(.+)"
)


def _stops_work(message):
    # A cancellation with an explicit exclusion as its object is not a
    # cancellation of the study. This alone never authorizes a particular input.
    return any(_STOP.search(_INPUT_EXCLUSION_RELEASE.sub("", _LIFT_INPUT_LIMIT.sub("", clause)))
               for clause in _revision_sentences(message))


def _confirmed_input_set(previous, current, latest_clauses):
    """Bind a scoped withdrawal to a separately confirmed, exact set of inputs."""
    before, after = previous["decision_terms"], current["decision_terms"]
    if any(after.get(field) != value for field, value in before.items() if field != "signal_columns"):
        return False  # This evidence concerns inputs only.
    signals = after["signal_columns"]
    if not all(ref in signals for ref in before["signal_columns"]):
        return False
    statements = [clause for index, clause in enumerate(latest_clauses)
                  if latest_clauses[index + 1:index + 2] != ["?"]]
    if not any(_INPUT_EXCLUSION_RELEASE.search(clause) for clause in statements):
        return False
    confirmations = [match[1] for clause in statements
                     if (match := _CONFIRM_WHOLE_INPUT_SET.fullmatch(clause))
                     and _KOREAN_SCOPED_INPUT_COMMAND.fullmatch(match[2])]
    if not confirmations or any(count is not None and (_SMALL_KOREAN_COUNTS.get(count) or int(count)) != len(signals)
                                for count in confirmations):
        return False
    labels = [_scope_column_keys(ref) for ref in signals]
    excluded = _scope_keys([*(previous.get("excluded_inputs") or ()), *(current.get("excluded_inputs") or ())])
    qualified = {_normalize(f'{ref["table_id"]}.{ref["column"]}') for ref in signals}
    competing = {value.rsplit(".", 1)[-1] for value in excluded - qualified if "." in value}
    for clause in statements:
        prefix = re.split(r"\s+(?:모두|전부|다)\s+", clause, maxsplit=1)
        if len(prefix) != 2 or _INPUT_NEGATION.search(prefix[1]):
            continue
        names = re.split(r"\s*[,·]\s*|\s+(?:및|와|과|and)\s+", prefix[0])
        # A natural label can carry the exact physical name in parentheses.
        # Do not harvest a best-effort match from quoted or nested prose.
        names = [binding[1].strip() if (binding := re.fullmatch(
            r"""[^()'"“”‘’<>:]+\(([^()'"“”‘’<>:]+)\)(?:은|는|을|를|도)?""", name
        )) else name for name in names]
        # Ambiguous names do not stand in for a qualified column reference.
        if len(names) == len(labels) and len(set(names)) == len(names) and not competing.intersection(names) and (
                all(sum(name in keys for name in names) == 1 for keys in labels)
                and all(sum(name in keys for keys in labels) == 1 for name in names)):
            return True
    return False


def _quoted_input_requests(bindings, additions, requests, clauses):
    """Check a one-to-one, customer-visible mapping before permitting a new offer."""
    if not bindings:
        return False
    labels = {label for label, _ in bindings}
    if (len(labels) != len(bindings) or len(bindings) != len(additions)
            or {name for _, name in bindings} != additions):
        return False
    for label in labels:
        if (not re.search(r"[가-힣]", label) or re.fullmatch(
                rf"(?:(?:이|그|저|해당|나머지|빠진|제외한|모든|전체)\s*)?(?:(?:한|두|세|네|\d+개?)\s*)?"
                rf"(?:것|거|내용|자료|{_INPUT_ATTRIBUTES})", label)
                or _customer_excluded_input(_input_mentions({label}), clauses)):
            return False
    # Only names in the object list of an affirmative input request count.
    # A unit description may intervene, but a different assertion may not.
    names = "|".join(map(re.escape, sorted(labels, key=len, reverse=True)))
    item = rf"(?:{names})"
    group = rf"{item}(?:\s*(?:과|와|및|[,·])\s*{item})*"
    request = re.compile(
        rf"(?<!\w)({group})(?:을|를|도|은|는)?\s*"
        r"(?:(?![^,]*(?:제외|빼|말고|없이|않|아니))[\w ]{1,40}단위로\s+)?"
        rf"(?:(?:포함|추가)(?:해서|해|하여)\s+{_INPUT_TOTAL.pattern}(?:을|를)?\s*)?"
        rf"(?:(?:둘\s*다|모두|전부)\s+)?(?:{_KOREAN_INPUT_COMMAND}|추가해{_KOREAN_PREDICATE_END})"
    )
    requested = {name for clause in requests for match in request.finditer(clause)
                 for name in re.findall(names, match[1])}
    return requested == labels


def _conditional_input_request(message):
    """A subsequent deployment criterion is separate from consent to test inputs."""
    for index, sentence in enumerate(_revision_sentences(message)):
        text = _KOREAN_POLITE_WISH.sub("", sentence)
        condition = _CONDITIONAL.search(text) or re.search(r"(?<=[가-힣])면(?=\s|$)", text)
        if not condition:
            continue
        if (index and re.search(r"검증|성능|정확도|오차|손실|기준보다", sentence[:condition.start()])
                and re.search(r"도입|현장에 적용|운영에 (?:적용|참고)|현장에서 참고", sentence[condition.end():])
                and not re.search(r"활용|입력|허용|추가|제외|포함|사용|철회|동의", sentence)):
            continue
        return True
    return False


def _explicit_input_release(bindings, restored, requests, latest_clauses, dropped):
    """Bind a withdrawn input restriction to each named column in the new offer."""
    names = {_normalize(f'{ref["table_id"]}.{ref["column"]}') for ref in restored}
    bindings = [(label, name) for label, name in bindings if name in names]
    if not names or not _quoted_input_requests(bindings, names, requests, latest_clauses):
        return False
    # Free-text vetoes can also cover unrelated work. Only an entire list of
    # the explicitly reopened input names may be withdrawn with the columns.
    label = "(?:" + "|".join(re.escape(key) for key, _ in bindings) + ")"
    restriction = rf"{label}(?:\s*(?:과|와|및|[,·])\s*{label})*(?:의)?\s*(?:사용|입력|활용|포함)(?:\s*(?:금지|제외))?"
    return all(re.fullmatch(restriction, term) for term in dropped)


def _valid_exclusion_revision(previous, current, turns):
    """Authorize only customer-directed restoration of explicitly listed inputs."""
    removed = _removed_scope_values(previous, current, "excluded_inputs")
    signals = current["decision_terms"]["signal_columns"]
    outcomes = {key for scope in (previous, current) for ref in scope["decision_terms"]["outcome_columns"]
                for key in _scope_column_keys(ref)}
    previous_signals = previous["decision_terms"]["signal_columns"]
    prior_signals = {key for ref in previous_signals for key in _scope_column_keys(ref)}
    if removed & (outcomes | prior_signals):
        return False
    clauses = [clause for turn in turns if turn["role"] == "customer" for clause in _input_clauses(turn["text"])]
    latest = _normalize(turns[-1]["text"])
    if _stops_work(latest) or _conditional_input_request(latest):
        return False
    latest_clauses = _input_clauses(turns[-1]["text"])
    requests = [clause for clause in latest_clauses
                if not _INPUT_NEGATION.search(_ENGLISH_EXCLUSION_REVOCATION.sub("", clause))]
    all_inputs = _all_input_counts(latest_clauses)
    counts = [*all_inputs, *_INPUT_TOTAL.findall(latest)]
    if any(count is not None and count.lstrip("0") != str(len(signals)) for count in counts):
        return False
    additions = {_normalize(f'{ref["table_id"]}.{ref["column"]}') for ref in signals if ref not in previous_signals}
    direction = _normalize(current.get("proposed_direction") or "")
    bindings = [(label.strip(), name.strip()) for label, name in _INPUT_BINDING.findall(direction)]
    quoted = (all(ref in signals for ref in previous_signals)
              and _quoted_input_requests(bindings, additions, requests, clauses))
    added_refs = [ref for ref in signals if ref not in previous_signals]
    restored = [ref for ref in added_refs if _scope_column_keys(ref) & removed]
    dropped = _removed_scope_values(previous, current, "rejected_terms")
    release = bool(_LIFT_INPUT_LIMIT.search(latest)) and _explicit_input_release(
        bindings, restored, requests, latest_clauses, dropped)
    if dropped and not release:
        return False
    exact = not dropped and _confirmed_input_set(previous, current, latest_clauses)
    aliases = _displayed_input_labels(previous, added_refs)

    def mention(ref):
        return _input_mentions(_input_labels(ref["column"]) | _scope_column_keys(ref)
                               | aliases.get(ref["column"], set()))

    for ref in added_refs:
        label = mention(ref)
        if _customer_excluded_input(label, latest_clauses if (release or exact) and ref in restored else clauses):
            return False
    for value in removed:
        matches = [ref for ref in signals if value in _scope_column_keys(ref)]
        if len(matches) != 1:
            return False
        label = mention(matches[0])
        if not (release or quoted or exact or all_inputs or any(_requests_named_input(label, clause) for clause in requests)):
            return False
    return True


def _recorded_revision(payload, pending, turns, old, restored_inputs):
    """A customer-owned edit permits a counteroffer. Its terms still need a separate acceptance."""
    proposal_id = turns[pending.prefix_size]["turn_id"]
    following = turns[pending.prefix_size + 1::2]
    for index in range(len(following) - 1, -1, -1):
        turn = following[index]
        response = turn.get("scope_response")
        if response:
            if response["choice"] != "revise" or response["proposal_turn_id"] != proposal_id:
                return None
            break
        if _stops_work(turn["text"]):
            return False
        if _explicit_decline(turn["text"]):
            return None
    else:
        return None
    messages = [turn["text"] for turn in following[index:]]
    clauses = [_revision_clauses(message) for message in messages]
    if any(parts is None for parts in clauses):
        return False
    keep_original = any(_ORIGINAL_CHOICE.search(_normalize(message)) for message in messages)
    terms = _decision_terms_dump(payload.decision_terms)
    if (any(_KEEP_INPUTS.fullmatch(clause) for parts in clauses for clause in parts)
            and (restored_inputs or terms.get("signal_columns") != old["decision_terms"].get("signal_columns")
                 or _scope_keys(payload.excluded_inputs or ()) != _scope_keys(old.get("excluded_inputs") or ()))):
        return False
    changed = [after for _, after in _changed_terms(payload, old)]
    direction = _normalize(payload.proposed_direction or "")
    if not changed or direction == _normalize(pending.direction):
        return False
    change_words = _request_words(canonical_json(changed))
    # The customer names the public sources in everyday language. The signed
    # offer stores provider IDs. Only match a permission actually withdrawn.
    withdrawn = set(old["decision_terms"].get("approved_public_sources") or ()) - set(terms.get("approved_public_sources") or ())
    for source in withdrawn:
        change_words.update(_request_words(" ".join(_PUBLIC_SOURCES.get(source, ()))))
    if withdrawn and not terms.get("approved_public_sources"):
        change_words.update(_request_words("공개 자료 외부 자료 추가 조사 외부 조회"))
    offer_words = _request_words(direction)
    numeric_scope = [terms.get(key) for key in (
        "action", "decision_time", "comparison", "capacity", "miss_cost", "false_alarm_cost", "under_cost", "over_cost",
        "prediction_target", "prediction_horizon", "error_importance", "error_asymmetry", "critical_slices",
    )]
    numeric_scope.extend((payload.accepted_terms, payload.data_limitations))
    numbers = _revision_numbers(canonical_json(numeric_scope))
    all_inputs = []
    if restored_inputs or terms["signal_columns"] != old["decision_terms"]["signal_columns"]:
        # Newly named inputs can also have been deferred rather than excluded.
        # A number elsewhere in the offer cannot stand in for their count.
        all_inputs = _all_input_counts(_input_clauses(messages[-1]))
        requested_counts = {count for count in [*all_inputs, *_INPUT_TOTAL.findall(messages[-1])]
                            if count is not None}
        if any((count.lstrip("0") or "0") != str(len(terms["signal_columns"])) for count in requested_counts):
            return False
        numbers.update(requested_counts)
        change_words.update(requested_counts)

    def focus(parts):
        return _request_words(_revision_focus(parts) or " ".join(parts))

    # The last request can concern how to display the edit. A newly excluded
    # column explicitly named by the customer binds the edit to the earlier
    # removal request, even when the explanation and request span sentences.
    current_scope = _payload_dump(payload)
    exclusions = _removed_scope_values(current_scope, old, "excluded_inputs")
    table_names = {_normalize(ref["table_id"]) for role in ("grain_columns", "outcome_columns", "signal_columns")
                   for ref in old["decision_terms"][role]}
    removed_labels = []
    for name in exclusions:
        table, _, column = name.partition(".")
        labels = _input_labels(column, table) if table in table_names and column else _input_labels(name)
        removed_labels.append(_input_mentions(labels))
    explicit_veto = bool(removed_labels and any(
        all(_customer_excluded_input(label, parts) for label in removed_labels)
        for parts in map(_input_clauses, messages)
    ))
    # Keeping the other terms is compatible with withdrawing a named input.
    # It does not authorize changes to the target, cost or comparison rule.
    confirmed_inputs = bool(restored_inputs and _confirmed_input_set(old, current_scope, _input_clauses(messages[-1])))
    if keep_original and (not (explicit_veto or confirmed_inputs) or any(
            terms.get(key) != value for key, value in old["decision_terms"].items() if key != "signal_columns"
    )):
        return None
    named_removal = bool(removed_labels and _REMOVAL.search(direction) and (
        explicit_veto or any(_REMOVAL.search(message) and all(
            re.search(label, _normalize(message)) for label in removed_labels
        ) for message in messages)
    ))
    # A translation of the displayed terms is still an offer, never consent.
    # No new objective, permissions, inputs, capacity or numeric cost can ride
    # along with a display-only request.
    restatement = (
        len(messages) == 1 and re.search(r"번역|[가-힣]+어로|다시\s*(?:표현|설명)|\b(?:translate|rephrase)\b", messages[0], re.I)
        and payload.accepted_terms != old.get("accepted_terms")
        and all(current_scope.get(key) == old.get(key) for key in _SCOPE_FIELDS
                if key not in {"proposed_direction", "adjustment_reason", "accepted_terms"})
        and _revision_numbers(canonical_json(payload.accepted_terms)) == _revision_numbers(canonical_json(old.get("accepted_terms")))
    )

    if (terms.get("capacity") is not None and terms.get("capacity") == old["decision_terms"].get("capacity")
            and any(str(terms["capacity"]) in _revision_numbers(match[0])
                    for message in messages for match in _WITHDRAWN_LIMIT.finditer(message)
                    if re.search(r"건|명|줄", match[0]))):
        return False
    if not (restored_inputs or named_removal or restatement) and not any(
        words & change_words and len(words & (change_words | offer_words)) >= min(2, len(words))
        for words in (focus(clauses[0]), focus(clauses[-1]))
    ):
        return False
    restored_refs = [ref for ref in terms["signal_columns"] if _scope_column_keys(ref) & restored_inputs]
    aliases = _displayed_input_labels(current_scope, restored_refs)
    restored_labels = [_input_mentions(_input_labels(ref["column"]) | _scope_column_keys(ref)
                                        | aliases.get(ref["column"], set())) for ref in restored_refs]
    offer_clauses = _input_clauses(direction)
    restored_in_offer = restored_labels and (
        all(any(re.search(label, clause) for clause in offer_clauses) for label in restored_labels)
        or all_inputs and _all_input_counts(offer_clauses)
    )
    if not (restored_in_offer or restatement) and not any(
        len(words & offer_words) >= min(2, len(words)) for words in map(_request_words, messages)
        if words
    ):
        return False
    for message in (messages[0], messages[-1]):
        numeric_message = _normalize(message) if restored_labels else message
        for label in restored_labels:
            numeric_message = re.sub(label, "", numeric_message)
        # A reference to the existing inputs is already recorded by their actual count.
        count = len(terms.get("signal_columns") or ())
        if count and terms["signal_columns"] == old["decision_terms"].get("signal_columns"):
            numeric_message = re.sub(
                rf"(?:제안하신|합의한|기존(?:의)?)\s*{count}\s*개\s*{_INPUT_ATTRIBUTES}(?![가-힣]*[만])",
                "", numeric_message,
            )
        # A customer may reject the old input count before requesting the remaining
        # inputs. Only drop that exact count when the proposal actually expands it.
        prior_count = len(old["decision_terms"].get("signal_columns") or ())
        if all_inputs and restored_labels and 0 < prior_count < count:
            numeric_message = re.sub(
                rf"(?<![\d.]){prior_count}\s*개만\s*(?:쓰|사용하|활용하|넣)"
                r"(?:겠다는|는다는|다는|는)\s*(?:건|것은|게)\s*(?:제\s*)?"
                r"(?:요청|말|뜻|의도)(?:과|와|이랑|랑)\s*(?:다르|달라)", "", numeric_message,
            )
        requested = _requested_numbers(numeric_message)
        for prior, _, revised in _REPLACED_CAPACITY.findall(numeric_message):
            if (int(prior.replace(",", "")) != old["decision_terms"].get("capacity")
                    or int(revised.replace(",", "")) != terms.get("capacity")):
                return False
            requested.difference_update(_revision_numbers(prior))
        if not requested <= numbers:
            return False
        # A separately stated prerequisite must survive the counteroffer. A
        # native edit does not turn it into unconditional permission.
        for marker in re.finditer(r"\b(?:if|unless|provided(?: that)?)\b|만약", _normalize(message)):
            clause = re.split(r"[.!?,;\n]", _normalize(message)[marker.end():], maxsplit=1)[0]
            condition = _request_words(clause)
            if condition and len(condition & change_words) < min(2, len(condition)):
                return False
    if len(messages) > 1 and not confirmed_inputs and not _plain_acceptance(messages[-1], turns[-2]["text"]):
        current = focus(clauses[-1])
        answer = _normalize(messages[-1]).rstrip(".!? ")
        if (not current or (not _REQUEST.search(answer) and answer not in direction
                            and answer not in _normalize(canonical_json(changed)))
                or len(current & (change_words | offer_words)) < min(2, len(current))):
            return False
    return True


def _requested_revision(payload, pending, turns, revision_version, restored_inputs):
    reply = pending.latest_revision_reply(turns) if pending is not None and pending.scope_signature else None
    if reply is None or reply[1] == "accept":
        return False
    latest = turns[-1]
    text = _normalize(latest["text"])
    native = latest.get("scope_response")
    old = json.loads(pending.scope_signature)
    if revision_version == "6":
        result = _recorded_revision(payload, pending, turns, old, restored_inputs)
        if result is not None:
            return result
    if reply[1] == "revise":
        revision_clauses = _revision_clauses(latest["text"])
        if revision_clauses is None:
            return False
    if _CONDITIONAL.search(text) or (native is None and not (
            _EDIT.search(text) or _ORIGINAL_CHOICE.search(text) or _explicit_decline(text))):
        return False
    proposed = _normalize(payload.proposed_direction or "")
    terms = payload.decision_terms
    changes = _changed_terms(payload, old)
    if not changes or proposed == _normalize(pending.direction):
        return False
    if reply[1] == "keep_original" or (_ORIGINAL_CHOICE.search(text) and not _ADDITIONAL_CHANGE.search(text)):
        if _ADDITIONAL_CHANGE.search(text) or _STOP.search(text):
            return False
        return terms.keep_original and (
            bool(_ORIGINAL_CHOICE.search(proposed)) or _normalize(terms.original_option) in proposed)
    # A bare refusal, a requested change with no subject, or a new adviser idea
    # cannot identify the replacement. Ask the customer to specify it.
    if reply[1] == "revise":
        focus = _revision_focus(revision_clauses)
    else:
        clauses = [s.strip() for s in re.split(r"[.,;!?\n]+|(?:말고|대신)\s+", text) if s.strip()]
        focus = clauses[-1] if clauses and not _STOP.search(clauses[-1]) else ""
    if not focus or not (_REQUEST.search(focus) or reply[1] == "revise" and _EDIT.search(focus)):
        return False
    wanted = _request_words(focus)
    offered = _request_words(proposed)
    stated_numbers = set(re.findall(r"\d+", focus))
    changed_content = [after for _, after in changes]
    structured_numbers = _revision_numbers(canonical_json(changed_content))
    if (not wanted or not stated_numbers <= set(re.findall(r"\d+", proposed)) & structured_numbers
            or reply[1] == "revise" and not _revision_numbers(focus) <= structured_numbers
            or _REMOVAL.search(focus) and not _REMOVAL.search(proposed)):
        return False
    if _REMOVAL.search(focus):
        changed_content.extend(before for before, _ in changes)
    return bool(wanted & _request_words(canonical_json(changed_content))) and len(wanted & offered) >= min(2, len(wanted))


def _validate_scope_terms(payload, inputs, turns, pending, action, revision_version, *, extended_consultation,
                          check_input_eligibility, semantic_proposals=False, intent=None, tainted=()):
    terms, reason, missing = payload.decision_terms, payload.adjustment_reason, payload.unobserved_signals
    if (terms is None or not payload.data_evidence_ids
            or not extended_consultation and (reason is None or missing is None)):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="incomplete_scope_terms")
    if (not all(value and value.strip() for value in (terms.original_option, terms.action, terms.decision_time,
                                                       terms.comparison, payload.proposed_grain))
            or not any(_normalize(terms.original_option) in _normalize(turn["text"])
                       for turn in turns if turn["role"] == "customer")
            or any(value is not None and value < 0 for value in (terms.capacity, terms.miss_cost, terms.false_alarm_cost))):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_terms")
    # The first consultation must record whether a timing proof was agreed at
    # all. Absence of this field continues to identify older saved offers.
    if semantic_proposals and action == "propose_scope_adjustment" and terms.input_timing is None:
        terms.input_timing = []
    if terms.input_timing and (not semantic_proposals or not consultation_intent.authored_input_timing(
        terms, turns, payload.source_turn_ids, tainted=tainted,
    )):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_consultation_input_timing")
    evidence = set(payload.data_evidence_ids)
    metadata = [item for item in inputs if item["kind"] in DATA_KINDS]
    visible = [item["content"] for item in metadata]
    selected = [item["content"] for item in metadata if item["artifact_id"] in evidence]
    missing = missing or []
    if len(missing) != len(set(missing)):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_unobserved_signals")
    for signal in missing:
        if (not any(signal in source["signals"] for source in selected)
                or any(col["name"] == signal and col.get("missing_rate") != 1
                       for source in visible for table in source["tables"]
                       if table["source_status"] in {"profiled", "documented"} for col in table["columns"])
                or any(source["signals"][signal].get("status") not in {"not_identified", "all_missing"}
                       for source in visible if signal in source["signals"])):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_unobserved_signals")
    gaps = payload.infeasible_requests or []
    # The extended contract can note optional data without changing the original scope.
    if (reason is None and (
                not terms.keep_original or gaps
                or payload.recommended_track in {"reframed_prediction", "blocked_needs_data"})
            or reason == "added_value" and (
                not terms.keep_original or gaps or payload.recommended_track == "blocked_needs_data"
                or (not terms.grain_columns and terms.row_grain_table is None) or not (terms.signal_columns or terms.outcome_columns))
            or reason == "feasibility_limit" and (not gaps or not (missing or payload.required_additional_data))
            or (not semantic_proposals and
                _claims_missing_observed_column([*gaps, *(payload.data_limitations or [])], visible))):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="inconsistent_scope_reason")
    if extended_consultation:
        try:
            validate_consultation_scope(
                terms, **{field: getattr(payload, field) for field in (*_SCOPE_SELECTION_FIELDS, "open_hypotheses")},
            )
        except ValueError:
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_terms") from None
    restored_inputs = set()
    if (semantic_proposals and action == "propose_scope_adjustment" and reason == "customer_revision"
            and (pending is None or intent is None)):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_consultation_intent")
    if action == "propose_scope_adjustment" and pending is not None and pending.scope_signature:
        reply = (pending.latest_revision_reply(turns, semantic_proposals=semantic_proposals)
                 if revision_version and reason == "customer_revision" else pending.displayed_reply(turns, latest=False))
        original = json.loads(pending.scope_signature)
        if (reply is not None
                and _normalize(terms.original_option) != _normalize(original["decision_terms"]["original_option"])):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_revision",
                              detail_code="invalid_scope_revision_original_option")
        if (reply is None or (reply[1] in {"revise", "keep_original", "decline"} and
                    (not _changed_terms(payload, original) or (payload.proposed_direction or "").strip() == pending.direction
                     or extended_consultation and reason is None))
                or (reply[1] == "keep_original" and not terms.keep_original)):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_revision",
                              detail_code="invalid_scope_revision_displayed_reply")
        if semantic_proposals:
            current = _payload_dump(payload)
            if (reason != "customer_revision" or reply[1] not in {"revise", "keep_original"}
                    or any(item["turn_id"] in tainted for item in intent["evidence"])):
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_consultation_intent")
            try:
                consultation_intent.validate_edit(original, current, intent, turns[pending.prefix_size + 1:])
            except consultation_intent.UnconfirmedRetiredOutcome:
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="unconfirmed_retired_outcome_input") from None
            except ValueError:
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_consultation_intent") from None
            if reply[1] == "keep_original" and intent["restored_inputs"]:
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_consultation_intent")
        elif extended_consultation:
            current = _payload_dump(payload)
            restored_inputs = _removed_scope_values(original, current, "excluded_inputs")
            if (_removed_scope_values(original, current, "rejected_external_tables")
                    or (_removed_scope_values(original, current, "rejected_terms")
                        and not (restored_inputs and _LIFT_INPUT_LIMIT.search(_normalize(turns[-1]["text"]))))):
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_revision",
                                  detail_code="invalid_scope_revision_rejected_drop")
            if restored_inputs and (reason != "customer_revision" or reply[1] != "revise"
                                    or not _valid_exclusion_revision(original, current, turns)):
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_revision",
                                  detail_code="invalid_scope_revision_excluded_restore")
    if (not semantic_proposals and revision_version and action == "propose_scope_adjustment" and reason == "customer_revision"
            and not _requested_revision(payload, pending, turns, revision_version, restored_inputs)):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_revision",
                          detail_code="invalid_scope_revision_unmatched")
    _check_scope_columns(terms, selected, check_input_eligibility=check_input_eligibility)


def _validate_consultation(action, payload, inputs, pending, require_terms, revision_version, *,
                           extended_consultation=False, strict_question_fields=False, semantic_proposals=False,
                           intent=None, tainted=()):
    turns = _consultation_turns(inputs)
    customers = {turn["turn_id"] for turn in turns if turn["role"] == "customer"}
    refs = set(payload.source_turn_ids)
    if not refs or len(refs) != len(payload.source_turn_ids) or not refs <= customers:
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_source_turn_ids")
    uses_terms = any(getattr(payload, key, None) is not None for key in (
        "decision_terms", "adjustment_reason", "unobserved_signals", *_SCOPE_DETAIL_FIELDS,
    ))
    structured = (require_terms or uses_terms or (pending is not None and pending.scope_signature is not None)
                  or any(turn.get("scope_response") is not None for turn in turns))
    if structured:
        if (not turns or len(turns) % 2 != 1 or len({turn["turn_id"] for turn in turns}) != len(turns)
                or any(turn["role"] != ("consultation" if i % 2 else "customer") for i, turn in enumerate(turns))):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_consultation_transcript")
        if turns[-1]["turn_id"] not in refs:
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_source_turn_ids")
        if action == "ask_questions":
            if uses_terms:
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="question_contains_scope")
        else:
            _validate_scope_terms(payload, inputs, turns, pending, action, revision_version,
                                  extended_consultation=extended_consultation,
                                  check_input_eligibility=strict_question_fields, semantic_proposals=semantic_proposals,
                                  intent=intent, tainted=tainted)
    track = payload.recommended_track
    direction = (payload.proposed_direction or "").strip()
    suggestions = payload.enrichment_suggestions
    if payload.proposed_grain is not None and not payload.proposed_grain.strip():
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_terms")
    if suggestions is not None:
        normalized = [" ".join(unicodedata.normalize("NFKC", value).casefold().split()) for value in suggestions]
        if any(not value for value in normalized) or len(normalized) != len(set(normalized)):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_terms")
    data_ids = {item["artifact_id"] for item in inputs if item["kind"] in DATA_KINDS}
    evidence = payload.data_evidence_ids or []
    if len(evidence) != len(set(evidence)) or not set(evidence) <= data_ids:
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_data_evidence_ids")
    if any(not value.strip() for group in (payload.infeasible_requests, payload.required_additional_data,
                                           *(getattr(payload, field) for field in _SCOPE_DETAIL_FIELDS))
           for value in (group or [])):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_scope_terms")
    if action in {"ask_questions", "propose_scope_adjustment"}:
        questions = payload.questions or []
        # Reflow wrapped explanations. Never truncate a real question or change its words.
        for i, question in enumerate(questions):
            if re.fullmatch(r"[^?？]*[?？]\s*", question):
                questions[i] = " ".join(line.strip() for line in question.splitlines() if line.strip())
        parts = [part for question in questions for part in _question_parts(question)]
        previous = {part for turn in turns if turn["role"] == "consultation" for part in _question_parts(turn["text"])}
        if (not 1 <= len(questions) <= 2 or any(not _question_parts(q) for q in questions)
                or not 1 <= len(parts) <= 2):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_questions")
        if action == "propose_scope_adjustment" and pending and payload.adjustment_reason == "customer_revision":
            # A revised, validated offer still needs acceptance, often in the very same words.
            previous.difference_update(part for question in pending.questions for part in _question_parts(question))
        if len(set(parts)) != len(parts) or previous.intersection(parts):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="repeated_questions")
        if any(value is not None for value in (payload.customer_brief, payload.ready_for_ontology, payload.ready_for_training)):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="premature_handoff_fields")
        if action == "propose_scope_adjustment" and (
            not track or not direction or (not structured and not payload.infeasible_requests) or not evidence
            or (track == "blocked_needs_data" and not payload.required_additional_data)
        ):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="incomplete_scope_proposal")
        if action == "ask_questions" and (
            any(value is not None for value in (
                track, payload.infeasible_requests, payload.proposed_direction, payload.required_additional_data,
            )) or (strict_question_fields and (payload.proposed_grain is not None or suggestions is not None))
        ):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="question_contains_scope")
        return

    if payload.questions is not None or not (payload.customer_brief or "").strip() or payload.ready_for_training is not False:
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_handoff")
    if structured:
        if pending is None or pending.scope_signature != _scope_signature(_payload_dump(payload)):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="handoff_scope_mismatch")
        approved = pending.displayed_reply(turns)
        if approved is None or approved[0] not in refs or approved[1] != "accept":
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="handoff_not_accepted")
    elif pending is not None:
        if (track != pending.track or direction != pending.direction or not pending.has_legacy_reply(turns, refs)
                or payload.proposed_grain != pending.grain or tuple(suggestions or []) != pending.enrichment):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="handoff_scope_mismatch")
    if track == "blocked_needs_data":
        valid = payload.ready_for_ontology is False and bool(payload.required_additional_data)
    elif track == "rule_first":
        valid = payload.ready_for_ontology is not None and bool(direction)
    elif track in {"predictive_modeling", "reframed_prediction"}:
        valid = payload.ready_for_ontology is True and bool(direction)
    else:
        valid = payload.ready_for_ontology is True and all(value is None for value in (
            payload.infeasible_requests, payload.proposed_direction, payload.required_additional_data,
        ))
    if not valid:
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_handoff")


def _validate_meaning(proposal, context: RoleContext, pending=None, *, require_terms=False, revision_version=None,
                      extended_ontology=False, extended_consultation=False, strict_question_fields=False,
                      injection_risks=(), semantic_proposals=False, intent=None) -> None:
    inputs = json.loads(context.messages[1][1])["artifacts"]
    input_ids = {item["artifact_id"] for item in inputs}
    actor = context.role
    payload = proposal.payload
    if actor == "consultation":
        if injection_risks:
            reply = pending.displayed_reply(_consultation_turns(inputs)) if pending is not None else None
            accepted_turn_id = reply[0] if reply is not None and reply[1] == "accept" else None
            try:
                injection_guard.validate_consultation(proposal, inputs, risks=injection_risks,
                                                      accepted_turn_id=accepted_turn_id)
            except injection_guard.InjectionBlocked:
                raise BrokerError("LLM_PROMPT_INJECTION_BLOCKED") from None
        _validate_consultation(proposal.action, payload, inputs, pending, require_terms, revision_version,
                               extended_consultation=extended_consultation, strict_question_fields=strict_question_fields,
                               semantic_proposals=semantic_proposals, intent=intent,
                               tainted={turn_id for risk in injection_risks for turn_id in risk["customer_turn_ids"]})
    elif actor == "customer_simulator":
        if not payload.utterance.strip():
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="empty_customer_utterance")
        response = getattr(payload, "scope_response", None)
        if response is not None:
            turns = _consultation_turns(inputs)
            adviser_turns = turns if revision_version and response.choice != "accept" else turns[-1:]
            if (not turns or turns[-1]["role"] != "consultation"
                    or not any(t["role"] == "consultation" and t["turn_id"] == response.proposal_turn_id
                               for t in adviser_turns)
                    or (response.choice == "accept" and _explicit_decline(payload.utterance))):
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_customer_scope_response")
    elif actor == "ontology":
        from .ontology_validation import OntologyValidationError, validate_ontology

        try:
            validate_ontology(proposal.action, payload, inputs, extended=extended_ontology)
        except OntologyValidationError as error:
            raise BrokerError("LLM_SEMANTIC_INVALID", reason=error.reason, detail_code=error.detail_code) from None
        except (ValueError, TypeError, KeyError):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_ontology") from None
    elif actor == "model_design":
        _validate_model_design(proposal.action, payload, inputs, input_ids)
        from harness.model_lab.design_agreement import validate_broker_agreement
        try:
            validate_broker_agreement(proposal.action, payload, inputs)
        except (ValueError, TypeError, KeyError):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="model_design_agreement_mismatch") from None
    elif actor == "evaluator":
        if not payload.criteria or len({item.criterion_id for item in payload.criteria}) != len(payload.criteria):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_evaluation_criteria")
        if any(not set(item.evidence_ids) <= input_ids for item in payload.criteria):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_evaluation_evidence")


def _validate_model_design(action: str, payload, inputs: list[dict], input_ids: set[str]) -> None:
    if not set(payload.evidence_ids) <= input_ids:
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_model_design_evidence")
    if action != "propose_plan":
        if payload.blocks:
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="unexpected_model_design_blocks")
        return
    if not (payload.target and payload.grain and payload.horizon and payload.blocks):
        raise BrokerError("LLM_SEMANTIC_INVALID", reason="incomplete_model_design_plan")
    registry = {
        item["block_id"]: set(item["allowed_setting_names"])
        for source in inputs if source["kind"] == "core_registry"
        for item in source["content"].get("blocks", ())
    }
    available: set[str] = set()
    for block in payload.blocks:
        settings = {setting.name for setting in block.settings}
        if (
            block.block_id not in registry or block.block_id in available
            or len(settings) != len(block.settings)
            or not settings <= registry[block.block_id]
            or not set(block.input_block_ids) <= available
        ):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason="invalid_model_design_blocks")
        available.add(block.block_id)
