"""Authorize, validate and commit independent role calls."""

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import RLock
from uuid import uuid4

from pydantic import ValidationError

from . import injection_guard
from .capabilities import DATA_KINDS
from .context import ContextBuilder, RoleArtifact, RoleContext, RoleScope
from .dto import ROLE_DTOS
from .release import UNTRUSTED_DATA_CONTEXT_VERSION, PromptRelease, canonical_json, digest
from .transport import APITransport, TransportResult


STATUS_ERRORS = {
    "refusal": "LLM_REFUSAL",
    "incomplete": "LLM_INCOMPLETE",
    "missing_output": "LLM_MISSING_OUTPUT",
    "unsupported": "LLM_CONFIG_UNSUPPORTED",
    "not_configured": "LLM_NOT_CONFIGURED",
    "timeout": "LLM_TIMEOUT",
    "rate_limited": "LLM_RATE_LIMITED",
    "unavailable": "LLM_UNAVAILABLE",
    "rejected": "LLM_PROVIDER_REJECTED",
}


class BrokerError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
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


@dataclass(frozen=True)
class Receipt:
    response_json: str
    duplicate: bool

    @property
    def envelope(self) -> dict:
        return json.loads(self.response_json)


_SCOPE_FIELDS = (
    "recommended_track", "proposed_direction", "proposed_grain", "enrichment_suggestions",
    "infeasible_requests", "required_additional_data", "data_evidence_ids",
    "adjustment_reason", "unobserved_signals", "decision_terms",
)

_REVISION_CONTEXTS = {"5": "5", "6": "6", UNTRUSTED_DATA_CONTEXT_VERSION: "6"}


def _scope_signature(payload: dict) -> str:
    return canonical_json({key: payload.get(key) for key in _SCOPE_FIELDS})


def _payload_dump(payload) -> dict:
    result = payload.model_dump(mode="json", exclude_none=True)
    if getattr(payload, "decision_terms", None) is not None:
        # An unknown cost/capacity is an explicit part of the signed decision.
        result["decision_terms"] = payload.decision_terms.model_dump(mode="json")
    return result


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

    def latest_revision_reply(self, turns):
        immediate = self.displayed_reply(turns)
        if immediate is not None or self.clarification is None:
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
        return customer["turn_id"], response["choice"] if response is not None else None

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
    ):
        self.release = release
        self.transport = transport
        self._authorize_attempt = authorize_attempt
        self._record_attempt_result = record_attempt_result
        self._require_decision_terms = transport.live or require_decision_terms is True
        self._builder = ContextBuilder(release)
        self._requests: dict[str, BrokerRequest] = {}
        self._attempts: set[str] = set()
        self._receipts: dict[str, tuple[TransportResult, str | None, str | None]] = {}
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
            rendered_context_hash=digest(context.messages),
            context=context,
        )
        with self._lock:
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
        result = self.transport.send(request.context)
        if self._record_attempt_result is not None:
            self._record_attempt_result(request, result)
        return result

    def dispatch(self, scope: RoleScope, state: dict, artifacts: tuple[RoleArtifact, ...], **request_options) -> Receipt:
        request = self.prepare(scope, state, artifacts, **request_options)
        return self.accept(request, self.send(request), current_state=state)

    def accept(self, request: BrokerRequest, result: TransportResult, *, current_state: dict) -> Receipt:
        with self._lock:
            self._assert_issued(request)
            if request.request_id not in self._attempts:
                raise BrokerError("LLM_ATTEMPT_NOT_SENT")
            previous = self._receipts.get(request.request_id)
            if previous is not None:
                prior_result, response, reason = previous
                if prior_result != result:
                    raise BrokerError("LLM_RESPONSE_CONFLICT")
                if reason is not None:
                    raise BrokerError(reason)
                return Receipt(response, duplicate=True)
            try:
                envelope = self._validate_result(request, result, current_state)
            except BrokerError as error:
                self._receipts[request.request_id] = (result, None, error.code)
                raise
            response = canonical_json(envelope)
            if request.scope.actor == "consultation":
                payload = envelope["payload"]
                if envelope["action"] == "propose_scope_adjustment":
                    turns = _consultation_turns(json.loads(request.context.messages[1][1])["artifacts"])
                    self._pending_directions[request.scope] = _ScopeAdjustment.from_offer(payload, turns)
                elif envelope["action"] == "ask_questions" and self.release.context_builder_version in _REVISION_CONTEXTS:
                    pending = self._pending_directions.get(request.scope)
                    if pending is not None and pending.scope_signature:
                        turns = _consultation_turns(json.loads(request.context.messages[1][1])["artifacts"])
                        if pending.latest_revision_reply(turns) is not None:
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

    def _validate_result(self, request: BrokerRequest, result: TransportResult, current_state: dict) -> dict:
        if digest(current_state) != request.parent_state_hash:
            raise BrokerError("LLM_STALE_RESPONSE")
        if (request.scope, request.logical_request_id) in self._committed:
            raise BrokerError("LLM_LOGICAL_REQUEST_COMMITTED")
        if result.status != "completed":
            raise BrokerError(STATUS_ERRORS.get(result.status, "LLM_PROVIDER_REJECTED"))
        if not result.output:
            raise BrokerError("LLM_MISSING_OUTPUT")
        actor = request.scope.actor
        guard_enabled = (self.release.context_builder_version == UNTRUSTED_DATA_CONTEXT_VERSION
                         and actor in {"consultation", "ontology"})
        risks = json.loads(request.context.input_risks_json)
        try:
            data = json.loads(result.output, object_pairs_hook=_unique_json_object, parse_constant=_reject_constant)
            if guard_enabled:
                injection_guard.validate_output(data, request.context.messages[0][1], risk_present=bool(risks))
            proposal = ROLE_DTOS[actor].model_validate(data)
            schema = json.loads(request.context.schema_json)
            payload_type = schema["properties"]["payload"]["$ref"].rsplit("/", 1)[1]
            allowed_payload_fields = schema["$defs"][payload_type]["properties"]
            _check_pinned_fields(data, schema, schema["$defs"])
        except injection_guard.InjectionBlocked:
            raise BrokerError("LLM_PROMPT_INJECTION_BLOCKED") from None
        except (ValidationError, ValueError, TypeError):
            raise BrokerError("LLM_SCHEMA_INVALID") from None
        _validate_meaning(
            proposal, request.context, self._pending_directions.get(request.scope),
            require_terms=self._require_decision_terms and "decision_terms" in allowed_payload_fields,
            revision_version=_REVISION_CONTEXTS.get(self.release.context_builder_version),
            extended_ontology="decision_grain" in allowed_payload_fields,
            strict_question_fields=guard_enabled,
            injection_risks=risks if guard_enabled else [],
        )
        return {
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


def _unique_json_object(entries: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in entries:
        if key in result:
            raise ValueError("Duplicate JSON property")
        result[key] = value
    return result


def _reject_constant(_: str) -> None:
    raise ValueError("Unsupported JSON number")


def _check_pinned_fields(value, schema, definitions):
    """Reject fields added after this release, including nested proposal fields."""
    if "$ref" in schema:
        schema = definitions[schema["$ref"].rsplit("/", 1)[1]]
    if "anyOf" in schema and isinstance(value, (dict, list)):
        schema = next((option for option in schema["anyOf"] if option.get("type") != "null"), {})
        _check_pinned_fields(value, schema, definitions)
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


def _question_parts(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [" ".join(part.split()) for part in re.split(r"[?\n]+", normalized) if part.strip()]


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _explicit_decline(text):
    return re.search(r"^(?:아니요|아니오|거절합니다|동의하지 않|수락하지 않|no\b|i (?:decline|reject)\b)",
                     _normalize(text))


def _plain_acceptance(text: str, offer: str) -> bool:
    """Accept closed assent and affirmative restatements using the offer's own words."""
    words = _normalize(text).rstrip(".! ")
    if re.fullmatch(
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
_SIGNAL_LABELS = {
    "sales": ("판매량", "판매수량", "매출액", "판매기록", "매출", "sales"),
    "inventory_quantity": ("가용재고", "재고수량", "재고량", "on-hand quantity"),
    "confirmed_inbound": ("확정 입고 수량", "확정 입고량", "confirmed inbound"),
    "stock_status": ("품절 기록", "품절 시간", "품절 여부", "stock status"),
    "returns": ("반품 기록", "반품량", "returns"),
}


def _claims_missing_observed_column(gaps, visible):
    labels = set()
    for content in visible:
        for key, signal in content["signals"].items():
            if signal["status"] == "observed_column":
                labels.update(_SIGNAL_LABELS.get(key, ()))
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


def _check_scope_columns(terms, selected):
    by_column = {}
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
                    by_column.setdefault((name, column["name"]), set()).add(column["availability"])
            used_external = [c for c in table["columns"] if (name, c["name"]) in signal_refs]
            if table["source_status"] == "profiled" and (name in published or used_external and all(
                    c["availability"] in {"static", "known_in_advance"} and c["missing_rate"] != 1
                    for c in used_external)):
                verified_tables.add(name)
    accept, reject = set(terms.accepted_external_tables), set(terms.rejected_external_tables)
    if (len(accept) != len(terms.accepted_external_tables) or len(reject) != len(terms.rejected_external_tables)
            or any(not value.strip() for value in accept | reject)
            or accept & reject or not accept <= verified_tables):
        raise BrokerError("LLM_SEMANTIC_INVALID")
    for role in ("grain_columns", "signal_columns", "outcome_columns"):
        refs = [(ref.table_id, ref.column) for ref in getattr(terms, role)]
        if len(set(refs)) != len(refs):
            raise BrokerError("LLM_SEMANTIC_INVALID")
        for ref in refs:
            # This admits a *historical* version as a candidate. The design
            # must resolve its vintage and lag at each decision origin.
            historical = role == "signal_columns" and ref in outcome_refs and ref[0] in historic_publications
            if (ref not in by_column or ref[0] in reject
                    or (role != "outcome_columns" and not historical and "after_outcome" in by_column[ref])):
                raise BrokerError("LLM_SEMANTIC_INVALID")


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
_STOP = re.compile(r"\b(?:stop|cancel|no thanks|end (?:it|this|here))\b|그만|취소|멈춰|중단|하지 마")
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
        if re.fullmatch(r"[가-힣]+", word):
            word = re.sub(r"(?:으로만|로만|에서|으로|만|을|를|은|는|에|로)$", "", word) or word
        if word not in _REQUEST_FILLER and (word.isdigit() or len(word) > 1):
            words.add(word)
    return words


def _recorded_revision(payload, pending, turns, old):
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
        if _explicit_decline(turn["text"]) or _STOP.search(_normalize(turn["text"])):
            return None
    else:
        return None
    messages = [turn["text"] for turn in following[index:]]
    if any(_STOP.search(_normalize(s)) or _ORIGINAL_CHOICE.search(_normalize(s)) for s in messages):
        return None
    terms = payload.decision_terms.model_dump(mode="json")
    changed = [value for key, value in terms.items() if value != old[key]]
    direction = _normalize(payload.proposed_direction or "")
    if not changed or direction == _normalize(pending.direction):
        return False
    change_words = _request_words(canonical_json(changed))
    offer_words = _request_words(direction)
    numbers = set(re.findall(r"\d+", canonical_json([
        terms[key] for key in ("action", "decision_time", "comparison", "capacity", "miss_cost", "false_alarm_cost")
    ])))
    def focus(message):
        clauses = [part for part in re.split(r"[.!?;\n]+", message) if _REQUEST.search(_normalize(part))]
        return _request_words(clauses[-1] if clauses else message)

    if not any(
        words & change_words and len(words & (change_words | offer_words)) >= min(2, len(words))
        for words in (focus(messages[0]), focus(messages[-1]))
    ):
        return False
    if not any(
        len(words & offer_words) >= min(2, len(words)) for words in map(_request_words, messages)
        if words
    ):
        return False
    for message in (messages[0], messages[-1]):
        if not set(re.findall(r"\d+", message)) <= numbers:
            return False
        # A separately stated prerequisite must survive the counteroffer. A
        # native edit does not turn it into unconditional permission.
        for marker in re.finditer(r"\b(?:if|unless|provided(?: that)?)\b|만약", _normalize(message)):
            clause = re.split(r"[.!?,;\n]", _normalize(message)[marker.end():], maxsplit=1)[0]
            condition = _request_words(clause)
            if condition and len(condition & change_words) < min(2, len(condition)):
                return False
    if len(messages) > 1 and not _plain_acceptance(messages[-1], turns[-2]["text"]):
        current = focus(messages[-1])
        answer = _normalize(messages[-1]).rstrip(".!? ")
        if (not current or (not _REQUEST.search(answer) and answer not in direction
                            and answer not in _normalize(canonical_json(changed)))
                or len(current & (change_words | offer_words)) < min(2, len(current))):
            return False
    return True


def _requested_revision(payload, pending, turns, revision_version):
    reply = pending.latest_revision_reply(turns) if pending is not None and pending.scope_signature else None
    if reply is None or reply[1] == "accept":
        return False
    latest = turns[-1]
    text = _normalize(latest["text"])
    native = latest.get("scope_response")
    old = json.loads(pending.scope_signature)["decision_terms"]
    if revision_version == "6":
        result = _recorded_revision(payload, pending, turns, old)
        if result is not None:
            return result
    if _CONDITIONAL.search(text) or (native is None and not (
            _EDIT.search(text) or _ORIGINAL_CHOICE.search(text) or _explicit_decline(text))):
        return False
    proposed = _normalize(payload.proposed_direction or "")
    terms = payload.decision_terms
    if terms.model_dump(mode="json") == old or proposed == _normalize(pending.direction):
        return False
    if reply[1] == "keep_original" or (_ORIGINAL_CHOICE.search(text) and not _ADDITIONAL_CHANGE.search(text)):
        if _ADDITIONAL_CHANGE.search(text) or _STOP.search(text):
            return False
        return terms.keep_original and (
            bool(_ORIGINAL_CHOICE.search(proposed)) or _normalize(terms.original_option) in proposed)
    # A bare refusal, a requested change with no subject, or a new adviser idea
    # cannot identify the replacement. Ask the customer to specify it.
    clauses = [s.strip() for s in re.split(r"[.,;!?\n]+|(?:말고|대신)\s+", text) if s.strip()]
    if not clauses or _STOP.search(clauses[-1]):
        return False
    focus = clauses[-1]
    if not _REQUEST.search(focus) and not (reply[1] == "revise" and _EDIT.search(focus)):
        return False
    wanted = _request_words(focus)
    offered = _request_words(proposed)
    stated_numbers = set(re.findall(r"\d+", focus))
    changed_terms = {k: v for k, v in terms.model_dump(mode="json").items() if v != old[k]}
    structured_numbers = set(re.findall(r"\d+", canonical_json(changed_terms)))
    if (not wanted or not stated_numbers <= set(re.findall(r"\d+", proposed)) & structured_numbers
            or _REMOVAL.search(focus) and not _REMOVAL.search(proposed)):
        return False
    changed_content = list(changed_terms.values())
    if _REMOVAL.search(focus):
        changed_content.extend(old[k] for k in changed_terms)
    return bool(wanted & _request_words(canonical_json(changed_content))) and len(wanted & offered) >= min(2, len(wanted))


def _validate_scope_terms(payload, inputs, turns, pending, action, revision_version):
    terms, reason, missing = payload.decision_terms, payload.adjustment_reason, payload.unobserved_signals
    if terms is None or reason is None or missing is None or not payload.data_evidence_ids:
        raise BrokerError("LLM_SEMANTIC_INVALID")
    if (not all(value and value.strip() for value in (terms.original_option, terms.action, terms.decision_time,
                                                       terms.comparison, payload.proposed_grain))
            or not any(_normalize(terms.original_option) in _normalize(turn["text"])
                       for turn in turns if turn["role"] == "customer")
            or any(value is not None and value < 0 for value in (terms.capacity, terms.miss_cost, terms.false_alarm_cost))):
        raise BrokerError("LLM_SEMANTIC_INVALID")
    evidence = set(payload.data_evidence_ids)
    metadata = [item for item in inputs if item["kind"] in DATA_KINDS]
    visible = [item["content"] for item in metadata]
    selected = [item["content"] for item in metadata if item["artifact_id"] in evidence]
    if len(missing) != len(set(missing)):
        raise BrokerError("LLM_SEMANTIC_INVALID")
    for signal in missing:
        if (not any(signal in source["signals"] for source in selected)
                or any(source["signals"][signal].get("status") not in {"not_identified", "all_missing"}
                       for source in visible if signal in source["signals"])):
            raise BrokerError("LLM_SEMANTIC_INVALID")
    gaps = payload.infeasible_requests or []
    if (reason == "added_value" and (
                not terms.keep_original or gaps or payload.recommended_track == "blocked_needs_data"
                or not terms.grain_columns or not (terms.signal_columns or terms.outcome_columns))
            or reason == "feasibility_limit" and (not gaps or not (missing or payload.required_additional_data))
            or _claims_missing_observed_column(gaps, visible)):
        raise BrokerError("LLM_SEMANTIC_INVALID")
    _check_scope_columns(terms, selected)
    if (revision_version and action == "propose_scope_adjustment" and reason == "customer_revision"
            and not _requested_revision(payload, pending, turns, revision_version)):
        raise BrokerError("LLM_SEMANTIC_INVALID")
    if action == "propose_scope_adjustment" and pending is not None and pending.scope_signature:
        reply = (pending.latest_revision_reply(turns) if revision_version and reason == "customer_revision"
                 else pending.displayed_reply(turns, latest=False))
        original = json.loads(pending.scope_signature)["decision_terms"]
        if (reply is None or _normalize(terms.original_option) != _normalize(original["original_option"])
                or (reply[1] in {"revise", "keep_original", "decline"} and
                    (terms.model_dump(mode="json") == original or (payload.proposed_direction or "").strip() == pending.direction))
                or (reply[1] == "keep_original" and not terms.keep_original)):
            raise BrokerError("LLM_SEMANTIC_INVALID")


def _validate_consultation(action, payload, inputs, pending, require_terms, revision_version, *,
                           strict_question_fields=False):
    turns = _consultation_turns(inputs)
    customers = {turn["turn_id"] for turn in turns if turn["role"] == "customer"}
    refs = set(payload.source_turn_ids)
    if not refs or len(refs) != len(payload.source_turn_ids) or not refs <= customers:
        raise BrokerError("LLM_SEMANTIC_INVALID")
    uses_terms = any(getattr(payload, key, None) is not None for key in (
        "decision_terms", "adjustment_reason", "unobserved_signals",
    ))
    structured = (require_terms or uses_terms or (pending is not None and pending.scope_signature is not None)
                  or any(turn.get("scope_response") is not None for turn in turns))
    if structured:
        if (not turns or len(turns) % 2 != 1 or len({turn["turn_id"] for turn in turns}) != len(turns)
                or any(turn["role"] != ("consultation" if i % 2 else "customer") for i, turn in enumerate(turns))
                or turns[-1]["turn_id"] not in refs):
            raise BrokerError("LLM_SEMANTIC_INVALID")
        if action == "ask_questions":
            if uses_terms:
                raise BrokerError("LLM_SEMANTIC_INVALID")
        else:
            _validate_scope_terms(payload, inputs, turns, pending, action, revision_version)
    track = payload.recommended_track
    direction = (payload.proposed_direction or "").strip()
    suggestions = payload.enrichment_suggestions
    if payload.proposed_grain is not None and not payload.proposed_grain.strip():
        raise BrokerError("LLM_SEMANTIC_INVALID")
    if suggestions is not None:
        normalized = [" ".join(unicodedata.normalize("NFKC", value).casefold().split()) for value in suggestions]
        if any(not value for value in normalized) or len(normalized) != len(set(normalized)):
            raise BrokerError("LLM_SEMANTIC_INVALID")
    data_ids = {item["artifact_id"] for item in inputs if item["kind"] in DATA_KINDS}
    evidence = payload.data_evidence_ids or []
    if len(evidence) != len(set(evidence)) or not set(evidence) <= data_ids:
        raise BrokerError("LLM_SEMANTIC_INVALID")
    if any(not value.strip() for group in (payload.infeasible_requests, payload.required_additional_data)
           for value in (group or [])):
        raise BrokerError("LLM_SEMANTIC_INVALID")
    if action in {"ask_questions", "propose_scope_adjustment"}:
        questions = payload.questions or []
        parts = [part for question in questions for part in _question_parts(question)]
        previous = {part for turn in turns if turn["role"] == "consultation" for part in _question_parts(turn["text"])}
        if (not 1 <= len(questions) <= 2 or any(not _question_parts(q) for q in questions)
                or not 1 <= len(parts) <= 2 or len(set(parts)) != len(parts) or previous.intersection(parts)
                or payload.customer_brief is not None or payload.ready_for_ontology is not None
                or payload.ready_for_training is not None):
            raise BrokerError("LLM_SEMANTIC_INVALID")
        if action == "propose_scope_adjustment" and (
            not track or not direction or (not structured and not payload.infeasible_requests) or not evidence
            or (track == "blocked_needs_data" and not payload.required_additional_data)
        ):
            raise BrokerError("LLM_SEMANTIC_INVALID")
        if action == "ask_questions" and (
            any(value is not None for value in (
                track, payload.infeasible_requests, payload.proposed_direction, payload.required_additional_data,
            )) or (strict_question_fields and (payload.proposed_grain is not None or suggestions is not None))
        ):
            raise BrokerError("LLM_SEMANTIC_INVALID")
        return

    if payload.questions is not None or not (payload.customer_brief or "").strip() or payload.ready_for_training is not False:
        raise BrokerError("LLM_SEMANTIC_INVALID")
    if structured:
        if pending is None or pending.scope_signature != _scope_signature(_payload_dump(payload)):
            raise BrokerError("LLM_SEMANTIC_INVALID")
        approved = pending.displayed_reply(turns)
        if approved is None or approved[0] not in refs or approved[1] != "accept":
            raise BrokerError("LLM_SEMANTIC_INVALID")
    elif pending is not None:
        if (track != pending.track or direction != pending.direction or not pending.has_legacy_reply(turns, refs)
                or payload.proposed_grain != pending.grain or tuple(suggestions or []) != pending.enrichment):
            raise BrokerError("LLM_SEMANTIC_INVALID")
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
        raise BrokerError("LLM_SEMANTIC_INVALID")


def _validate_meaning(proposal, context: RoleContext, pending=None, *, require_terms=False, revision_version=None,
                      extended_ontology=False, strict_question_fields=False, injection_risks=()) -> None:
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
                               strict_question_fields=strict_question_fields)
    elif actor == "customer_simulator":
        if not payload.utterance.strip():
            raise BrokerError("LLM_SEMANTIC_INVALID")
        response = getattr(payload, "scope_response", None)
        if response is not None:
            turns = _consultation_turns(inputs)
            adviser_turns = turns if revision_version else turns[-1:]
            if (not turns or turns[-1]["role"] != "consultation"
                    or not any(t["role"] == "consultation" and t["turn_id"] == response.proposal_turn_id
                               for t in adviser_turns)
                    or (response.choice == "accept" and _explicit_decline(payload.utterance))):
                raise BrokerError("LLM_SEMANTIC_INVALID")
    elif actor == "ontology":
        from .ontology_validation import validate_ontology

        try:
            validate_ontology(proposal.action, payload, inputs, extended=extended_ontology)
        except (ValueError, TypeError, KeyError):
            raise BrokerError("LLM_SEMANTIC_INVALID") from None
    elif actor == "model_design":
        _validate_model_design(proposal.action, payload, inputs, input_ids)
        from harness.model_lab.design_agreement import validate_broker_agreement
        try:
            validate_broker_agreement(proposal.action, payload, inputs)
        except (ValueError, TypeError, KeyError):
            raise BrokerError("LLM_SEMANTIC_INVALID") from None
    elif actor == "evaluator":
        if not payload.criteria or len({item.criterion_id for item in payload.criteria}) != len(payload.criteria):
            raise BrokerError("LLM_SEMANTIC_INVALID")
        if any(not set(item.evidence_ids) <= input_ids for item in payload.criteria):
            raise BrokerError("LLM_SEMANTIC_INVALID")


def _validate_model_design(action: str, payload, inputs: list[dict], input_ids: set[str]) -> None:
    if not set(payload.evidence_ids) <= input_ids:
        raise BrokerError("LLM_SEMANTIC_INVALID")
    if action != "propose_plan":
        if payload.blocks:
            raise BrokerError("LLM_SEMANTIC_INVALID")
        return
    if not (payload.target and payload.grain and payload.horizon and payload.blocks):
        raise BrokerError("LLM_SEMANTIC_INVALID")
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
            raise BrokerError("LLM_SEMANTIC_INVALID")
        available.add(block.block_id)
