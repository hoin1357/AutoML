"""App-authored pre-body equivalence planning. Synthetic in-process exchange only.

Two strictly separated documentary roles, a single live call/time budget, and
replay-verifiable private intent evidence. No external relay, credentials,
source body, fallback partition, provider attestation, or score authority.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from os import getpid
import re
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4
from weakref import ReferenceType, ref

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.combined_assessment_authority import _settings
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_combined_plan import (
    CombinedPublisherDescriptor, _checked_descriptor, _checked_goal, _metadata_text,
)
from harness.model_lab.declarative_equivalence_nested import EquivalenceInnerPlan
from harness.model_lab.declarative_equivalence_plan import (
    EquivalenceDescriptor, EquivalencePlan, validate_equivalence_descriptor, validate_equivalence_plan,
)
from harness.model_lab.declarative_equivalence_search_view import build_equivalence_documentary_view
from harness.source_intake_reservation import ApprovedSource
from .codex_transport import _prompt_message
from .dot_transport import _schema_status
from .injection_guard import validate_output


class EquivalenceFixturePlanningError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _need(condition, reason):
    if not condition:
        raise EquivalenceFixturePlanningError("equivalence_fixture_" + reason)


def _is_pin(v):
    return type(v) is str and re.fullmatch(r"[a-f0-9]{64}", v) is not None


@dataclass(frozen=True, slots=True, repr=False)
class EquivalenceFixturePlanningScope:
    source_binding_sha256: str
    descriptor_sha256: str  # extension; in turn binds original publisher and source
    accepted_goal_sha256: str
    approved_scope_sha256: str
    model: str
    effort: str
    max_calls: int
    max_seconds: int | float
    max_response_bytes: int

    def __post_init__(self):
        _need(all(_is_pin(p) for p in (self.source_binding_sha256, self.descriptor_sha256,
                  self.accepted_goal_sha256, self.approved_scope_sha256)), "scope")
        _settings(self.model, self.effort, self.max_calls, self.max_seconds, self.max_response_bytes)
        _need(self.max_calls >= 3 and self.max_response_bytes <= 65536, "call_budget")

    @property
    def planning_sha256(self):
        return canonical_sha256({"kind": "synthetic-equivalence-planning-scope.v1", **asdict(self)})


_COMMON = """Use only the accepted goal and reviewed documentary metadata. Field names and types are not evidence of statistical independence. No body, sampled values, observed counts, labels, scores, or evaluations are available.
Choose propose with a complete explicit plan, or defer with plan=null when the goal or evidence does not support it. Preserve every observation including conflicts. The only split claim is exclusion of previously seen full decoded predictor tuples. It is not entity, temporal or statistical independence, or disjoint encoded model vectors. The app will not select a default or alternative."""
_OUTER = _COMMON + """
Choose an approved static task, documentary outcome column, and every approved predictor exactly once in your chosen order. Fields are compared as exact decoded CSV strings, before transformations. Choose a Final fraction (of distinct tuples, not rows) between 1/10 and 2/5 inclusive and an explicit seed."""
_INNER = _COMMON + """
The outer plan is already fixed. Select an explicit fraction of distinct development tuples for Confirmation, strictly between zero and one. Choose its seed, two to five Search folds, and a Search ranking seed. Search validation groups are assigned round-robin after ranking and are disjoint from training in each fold. A technical minimum failure stops the fixture; it does not authorize regrouping or reseeding."""

def _closed(props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _int(lo, hi):
    return {"type": "integer", "minimum": lo, "maximum": hi}


def _proposal_schema(plan):
    return _closed({"action": {"enum": ["propose", "defer"]}, "plan": {"anyOf": [plan, {"type": "null"}]},
                    "reason": {"type": "string", "minLength": 1, "maxLength": 1000}}) | {
        "oneOf": [{"properties": {"action": {"const": "propose"}, "plan": {"type": "object"}}},
                  {"properties": {"action": {"const": "defer"}, "plan": {"type": "null"}}}]}


def _json(value):
    return json_bytes(value).decode("utf-8")


@dataclass(frozen=True, slots=True, repr=False)
class _Document:
    scope: EquivalenceFixturePlanningScope
    accepted_goal: str
    research_mode: str
    publisher_json: bytes
    descriptor_json: bytes

    @property
    def publisher(self):
        return CombinedPublisherDescriptor.model_validate(_llm_json.loads(self.publisher_json))

    @property
    def descriptor(self):
        return EquivalenceDescriptor.model_validate(_llm_json.loads(self.descriptor_json))


def _document(scope, expected_pin, source, publisher, descriptor, goal, mode):
    from harness.studio import assessment_scope_sha256
    _need(type(scope) is EquivalenceFixturePlanningScope and type(source) is ApprovedSource
          and type(publisher) is CombinedPublisherDescriptor and type(descriptor) is EquivalenceDescriptor,
          "settings")
    scope.__post_init__()
    source.__post_init__()
    _need(all(v.startswith("synthetic:") for v in (source.family, source.edition, *source.aliases))
          and (urlsplit(source.locator).hostname or "").endswith(".invalid"), "synthetic_only")
    _need(_is_pin(expected_pin) and scope.planning_sha256 == expected_pin
          and source.binding_sha256 == scope.source_binding_sha256
          and publisher.descriptor_sha256 == source.descriptor_sha256
          and _checked_goal(goal) == goal.strip() and scope.accepted_goal_sha256 == canonical_sha256(goal)
          and scope.approved_scope_sha256 == assessment_scope_sha256(goal, mode), "scope")
    pub = _checked_descriptor(publisher)
    validate_output({"accepted_goal": goal}, _COMMON)
    d = validate_equivalence_descriptor(publisher_descriptor=pub, descriptor=descriptor,
        source_binding_sha256=source.binding_sha256, expected_descriptor_sha256=scope.descriptor_sha256)
    publisher_json = json_bytes(pub.model_dump(mode="json"))
    _need(len(publisher_json) <= 2_000_000, "request_bounds")
    return _Document(EquivalenceFixturePlanningScope(**asdict(scope)), goal, mode, publisher_json,
                     json_bytes(d.model_dump(mode="json")))


def _request(doc, rid, outer=None, parent=None):
    _need(type(rid) is str and re.fullmatch("[0-9a-f]{32}", rid) is not None, "invalid_request")
    d, pub, scope = doc.descriptor, doc.publisher, doc.scope
    # Stage 10's narrow documentary projection strips publisher prose, units,
    # keys and unapproved columns. Only the DTO pin(s) needed to name the
    # selected typed plan are sent; no locator/source/planning/evidence pins.
    view = build_equivalence_documentary_view(publisher_descriptor=pub, descriptor=d,
        source_binding_sha256=scope.source_binding_sha256, expected_descriptor_sha256=scope.descriptor_sha256)
    payload = dict(accepted_goal=doc.accepted_goal, documentary_view=view, descriptor_sha256=d.descriptor_sha256)
    if outer is None:
        name, role, instruction = "EquivalenceOuterProposal", "equivalence_outer_planner", _OUTER
        plan = EquivalencePlan.model_json_schema()
        props = plan["properties"]
        props["descriptor_sha256"]["const"] = d.descriptor_sha256
        outcomes = [c.name for c in pub.columns if c.role == "outcome"]
        if outcomes:
            props["target_col"]["enum"] = outcomes
        else:
            props["target_col"] = False  # no valid proposal, but defer remains possible
        props["tuple_cols"].update(minItems=len(d.approved_predictor_cols), maxItems=len(d.approved_predictor_cols),
                                   uniqueItems=True)
        props["tuple_cols"]["items"]["enum"] = list(d.approved_predictor_cols)
    else:
        name, role, instruction = "EquivalenceInnerProposal", "equivalence_inner_planner", _INNER
        payload.update(outer_plan_sha256=outer.plan_sha256, outer_plan=outer.model_dump(mode="json"))
        plan = _closed({"schema_version": {"const": "equivalence-inner-plan.v1"},
            "outer_plan_sha256": {"const": outer.plan_sha256}, "confirmation_numerator": _int(1, 1_000_000),
            "confirmation_denominator": _int(2, 1_000_000), "confirmation_seed": _int(0, 2**32-1),
            "n_splits": _int(2, 5), "search_seed": _int(0, 2**32-1)})
    schema = _json(_proposal_schema(plan))
    messages = [["system", instruction], ["user", _json(payload)]]
    prompt = "\n\n".join(_prompt_message(k, v, name) for k, v in messages)
    data = dict(request_id=rid, role=role, schema_name=name, requested_model=scope.model, requested_effort=scope.effort,
                messages=messages, schema_json=schema, agent_message=prompt+"\n\n<output_schema>\n"+schema+"\n</output_schema>",
                relay_scope="equivalence_fixture_planning_only", planning_sha256=scope.planning_sha256,
                parent_role_evidence_sha256=parent)
    return data | {"request_sha256": sha256(json_bytes(data))}


@dataclass(frozen=True, slots=True, repr=False)
class _Exchange:
    request_json: bytes
    response_json: bytes


def _checked_exchange(doc, exchange, *, rid, outer=None, parent=None):
    # Regenerate from app-owned templates, originally approved documentary pins and
    # the previous exact exchange. Matching a self-asserted request digest isn't enough.
    request = _request(doc, rid, outer, parent)
    _need(type(exchange) is _Exchange and type(exchange.request_json) is bytes and
          exchange.request_json == json_bytes(request), "invalid_request")
    limit = doc.scope.max_response_bytes
    _need(type(exchange.response_json) is bytes and 0 < len(exchange.response_json) <= 6*limit+4096,
          "invalid_response")
    try:
        reply = _llm_json.loads(exchange.response_json.decode("utf-8"))
        _need(type(reply) is dict and set(reply) == {"request_id", "request_sha256", "raw_response"}
              and reply["request_id"] == rid and reply["request_sha256"] == request["request_sha256"]
              and type(reply["raw_response"]) is str and 0 < len(reply["raw_response"].encode()) <= limit,
              "invalid_response")
    except (ValueError, KeyError, TypeError, UnicodeError):
        reply = None
    _need(reply is not None, "invalid_response")
    raw = reply["raw_response"]
    try:
        _need(_schema_status(raw, request["schema_json"]) == "schema_valid", "plan_rejected")
        answer = _llm_json.loads(raw)
        _metadata_text(answer["reason"], multiline=True)
        validate_output(answer, _INNER if outer is not None else _OUTER)
        if answer["action"] == "defer":
            raise EquivalenceFixturePlanningError("equivalence_fixture_deferred")
        choice = answer["plan"]
        if outer is None:
            plan = validate_equivalence_plan(publisher_descriptor=doc.publisher, descriptor=doc.descriptor,
                source_binding_sha256=doc.scope.source_binding_sha256, expected_descriptor_sha256=doc.scope.descriptor_sha256,
                plan=choice, expected_plan_sha256=canonical_sha256(choice))
        else:
            plan = EquivalenceInnerPlan(**choice)
            _need(plan.outer_plan_sha256 == outer.plan_sha256 and plan.plan_sha256 == canonical_sha256(choice),
                  "plan_rejected")
    except EquivalenceFixturePlanningError:
        raise
    except (ValueError, KeyError, TypeError, RecursionError, UnicodeError, OverflowError):
        plan = None
    _need(plan is not None, "plan_rejected")
    evidence = canonical_sha256(dict(kind="equivalence-fixture-role-evidence.v1",
        request=sha256(exchange.request_json), response=sha256(exchange.response_json), raw=sha256(raw.encode()),
        typed_plan=plan.plan_sha256, provider_verified=False, input_tokens=None, output_tokens=None, cost=None))
    return plan, evidence


@dataclass(frozen=True, slots=True, repr=False)
class EquivalenceFixtureBinding:
    """Private intent transcript, not permission. Accessors build fresh typed plans."""
    _doc: _Document
    outer_wire: _Exchange
    inner_wire: _Exchange
    outer_plan_json: bytes
    inner_plan_json: bytes
    outer_role_evidence_sha256: str
    inner_role_evidence_sha256: str

    scope = property(lambda self: self._doc.scope)
    source_binding_sha256 = property(lambda self: self.scope.source_binding_sha256)
    publisher_descriptor = property(lambda self: self._doc.publisher)
    descriptor = property(lambda self: self._doc.descriptor)
    outer_plan = property(lambda self: EquivalencePlan.model_validate(_llm_json.loads(self.outer_plan_json)))
    plan = outer_plan
    inner_plan = property(lambda self: EquivalenceInnerPlan(**_llm_json.loads(self.inner_plan_json)))

    @property
    def binding_sha256(self):
        return canonical_sha256(dict(kind="equivalence-fixture-binding.v1", planning=self.scope.planning_sha256,
            outer_evidence=self.outer_role_evidence_sha256, inner_evidence=self.inner_role_evidence_sha256,
            outer_plan=sha256(self.outer_plan_json), inner_plan=sha256(self.inner_plan_json)))

    def to_bytes(self):
        doc = self._doc
        _need(type(doc) is _Document and type(doc.scope) is EquivalenceFixturePlanningScope
              and type(doc.accepted_goal) is str and len(doc.accepted_goal) <= 4000
              and type(doc.research_mode) is str and doc.research_mode in {"team","guided","legacy"}
              and _is_pin(self.outer_role_evidence_sha256) and _is_pin(self.inner_role_evidence_sha256),
              "binding_mismatch")
        for field, limit in ((doc.publisher_json, 2_000_000), (doc.descriptor_json, 65536),
                             (self.outer_plan_json, 65536), (self.inner_plan_json, 65536)):
            _need(type(field) is bytes and 0 < len(field) <= limit, "binding_mismatch")
        for wire in (self.outer_wire, self.inner_wire):
            _need(type(wire) is _Exchange and type(wire.request_json) is bytes
                  and 0 < len(wire.request_json) <= 2_000_000 and type(wire.response_json) is bytes
                  and 0 < len(wire.response_json) <= 6*65536+4096, "binding_mismatch")
        return json_bytes(dict(version="equivalence-fixture-binding.v1", scope=asdict(doc.scope),
            accepted_goal=doc.accepted_goal, research_mode=doc.research_mode,
            publisher=_llm_json.loads(doc.publisher_json), descriptor=_llm_json.loads(doc.descriptor_json),
            wires=[[w.request_json.decode(), w.response_json.decode()] for w in (self.outer_wire, self.inner_wire)],
            binding_sha256=self.binding_sha256))


def _bind(doc, first, second, rids):
    _need(len(rids) == 2 and rids[0] != rids[1], "duplicate_request")
    outer, a = _checked_exchange(doc, first, rid=rids[0])
    inner, b = _checked_exchange(doc, second, rid=rids[1], outer=outer, parent=a)
    return EquivalenceFixtureBinding(doc, first, second, json_bytes(outer.model_dump(mode="json")),
                                     json_bytes(asdict(inner)), a, b)


def load_equivalence_fixture_binding(raw, *, expected_binding_sha256, source):
    """Replay private bytes against the trusted external source AND original live binding pin."""
    _need(type(raw) is bytes and 0 < len(raw) <= 12_000_000 and _is_pin(expected_binding_sha256), "binding_mismatch")
    try:
        item = _llm_json.loads(raw)
        _need(item["binding_sha256"] == expected_binding_sha256 and type(item["wires"]) is list
              and len(item["wires"]) == 2, "binding_mismatch")
        scope = EquivalenceFixturePlanningScope(**item["scope"])
        doc = _document(scope, scope.planning_sha256, source, CombinedPublisherDescriptor.model_validate(item["publisher"]),
                        EquivalenceDescriptor.model_validate(item["descriptor"]), item["accepted_goal"], item["research_mode"])
        wires = [_Exchange(req.encode(), resp.encode()) for req, resp in item["wires"]]
        rids = [_llm_json.loads(w.request_json)["request_id"] for w in wires]
        binding = _bind(doc, *wires, rids)
        _need(binding.binding_sha256 == expected_binding_sha256 and binding.to_bytes() == raw, "binding_mismatch")
        return binding
    except (ValueError, TypeError, KeyError, RecursionError, UnicodeError, AttributeError, OverflowError):
        pass
    raise EquivalenceFixturePlanningError("equivalence_fixture_binding_mismatch")


def verify_equivalence_fixture_binding(binding, *, expected_binding_sha256, source):
    _need(type(binding) is EquivalenceFixtureBinding, "binding_mismatch")
    try:
        checked = load_equivalence_fixture_binding(binding.to_bytes(), expected_binding_sha256=expected_binding_sha256,
                                                   source=source)
        _need(checked == binding, "binding_mismatch")
        return checked
    except (ValueError, TypeError, KeyError, RecursionError, UnicodeError, AttributeError, OverflowError):
        pass
    raise EquivalenceFixturePlanningError("equivalence_fixture_binding_mismatch")


class EquivalenceFixturePlanningSession:
    """The original in-process owner charges dispatch before handing bytes to the driver.

    A pre-bound fixture host independently authenticates this instance. A
    portable transcript cannot restore this ledger, start a new clock, or
    issue a source permit. An unbound dry run cannot subsequently bind a host.
    """
    provider_verified = source_access_authorized = official_evaluation_authorized = False

    def __init__(self, *, scope, expected_planning_sha256, source, publisher_descriptor, descriptor, accepted_goal,
                 research_mode, cancelled=None):
        _need(type(self) is EquivalenceFixturePlanningSession and not hasattr(self, "_owner"), "session_owner")
        start = monotonic()
        _need(cancelled is None or callable(cancelled), "settings")
        try:
            self._doc = _document(scope, expected_planning_sha256, source, publisher_descriptor,
                                  descriptor, accepted_goal, research_mode)
        except EquivalenceFixturePlanningError:
            raise
        except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError, AttributeError):
            self._doc = None
        _need(self._doc is not None, "scope")
        self._source = ApprovedSource(**asdict(source))
        self._planning_pin = expected_planning_sha256
        self._cancelled = cancelled
        self._stopped, self._lock = Event(), Lock()
        self._started = self._host_bound = self._worker_charged = False
        self._lifecycle_host = None
        self._lifecycle_calls = 0
        self._calls = 0
        self._binding = None
        self._deadline = start + scope.max_seconds
        self._owner, self._owner_pid = ref(self), getpid()

    def _guard(self):
        owner = getattr(self, "_owner", None)
        _need(type(self) is EquivalenceFixturePlanningSession and type(owner) is ReferenceType
              and owner() is self and getattr(self, "_owner_pid", None) == getpid(), "session_owner")

    def _no_copy(self, *args):
        raise EquivalenceFixturePlanningError("equivalence_fixture_session_owner")

    __copy__ = __deepcopy__ = __reduce__ = __reduce_ex__ = __setstate__ = _no_copy

    def _read(self, key):
        self._guard()
        return getattr(self, key)

    scope = property(lambda self: self._read("_doc").scope)
    publisher_descriptor = property(lambda self: self._read("_doc").publisher)
    descriptor = property(lambda self: self._read("_doc").descriptor)
    source = property(lambda self: self._read("_source"))
    deadline_monotonic = property(lambda self: self._read("_deadline"))
    remaining_seconds = property(lambda self: max(0., self.deadline_monotonic-monotonic()))
    remaining_calls = property(lambda self: self.scope.max_calls-self.calls_consumed)

    @property
    def started(self):
        self._guard()
        with self._lock:
            return self._started

    @property
    def planning_calls_consumed(self):
        self._guard()
        with self._lock:
            return self._calls

    @property
    def calls_consumed(self):
        self._guard()
        with self._lock:
            return self._calls + int(self._worker_charged) + self._lifecycle_calls

    def _is_cancelled(self):
        self._guard()
        if not self._stopped.is_set() and self._cancelled is not None:
            try:
                if self._cancelled() is not False:
                    self._stopped.set()
            except Exception:
                self._stopped.set()
        return self._stopped.is_set()

    def check_live(self):
        self._guard()
        _need(self._doc.scope.planning_sha256 == self._planning_pin
              and self._doc.scope.source_binding_sha256 == self._source.binding_sha256, "scope")
        _need(not self._is_cancelled(), "cancelled")
        _need(self.remaining_seconds > 0, "deadline")

    def bind_fixture_host_once(self):
        self.check_live()
        with self._lock:
            _need(not self._host_bound and not self._started, "host_spent")
            self._host_bound = True

    def bind_lifecycle_host_once(self, host_session):
        """Distinct synthetic lifecycle. Cannot adopt or extend a Stage 11 session."""
        from harness.equivalence_fixture_lifecycle_authority import LifecycleHostSession
        self.check_live()
        with self._lock:
            _need(type(host_session) is LifecycleHostSession and self.scope.max_calls >= 5,
                  "lifecycle_budget")
            _need(not self._host_bound and not self._started, "host_spent")
            self._lifecycle_host = ref(host_session)
            self._host_bound = True

    def _dispatch(self, exchange, request, ordinal):
        self.check_live()
        outgoing = json_bytes(request)
        _need(len(outgoing) <= 2_000_000, "request_bounds")
        limit = self.scope.max_response_bytes
        with self._lock:
            _need(self._calls == ordinal-1 and self._calls < self.scope.max_calls-1, "call_budget")
            self._calls += 1
        done, results = Event(), []

        def invoke():
            try:
                self.check_live()
                raw = exchange(outgoing, timeout=self.remaining_seconds, max_response_bytes=limit,
                               cancelled=self._is_cancelled)
                if type(raw) is bytes and 0 < len(raw) <= 6*limit+4096:
                    results.append(raw)
            except Exception:
                pass  # driver exceptions are not research evidence or safe messages
            finally:
                done.set()

        Thread(target=invoke, name="equivalence-fixture-planner", daemon=True).start()
        while not done.wait(min(.05, self.remaining_seconds)):
            self.check_live()
        self.check_live()
        _need(len(results) == 1, "transport_failed")
        return _Exchange(outgoing, results[0])

    def run(self, exchange):
        self._guard()
        with self._lock:
            _need(not self._started, "session_spent")
            self._started = True
        _need(callable(exchange), "transport_failed")
        rids = (uuid4().hex, uuid4().hex)
        _need(rids[0] != rids[1], "duplicate_request")
        first = self._dispatch(exchange, _request(self._doc, rids[0]), 1)
        outer, evidence = _checked_exchange(self._doc, first, rid=rids[0])
        second = self._dispatch(exchange, _request(self._doc, rids[1], outer, evidence), 2)
        result = _bind(self._doc, first, second, rids)
        self.check_live()
        with self._lock:
            self._binding = result
        return result

    def require_verified_binding(self, expected_binding_sha256):
        self.check_live()
        with self._lock:
            result = self._binding
        _need(type(result) is EquivalenceFixtureBinding and _is_pin(expected_binding_sha256)
              and result.binding_sha256 == expected_binding_sha256, "binding_mismatch")
        verify_equivalence_fixture_binding(result, expected_binding_sha256=expected_binding_sha256, source=self.source)
        self.check_live()
        return result

    def charge_worker_call(self, expected_binding_sha256):
        self.require_verified_binding(expected_binding_sha256)
        with self._lock:
            _need(self._calls == 2 and self.scope.max_calls > self._calls and not self._worker_charged,
                  "worker_call_spent")
            self._worker_charged = True
        self.check_live()
        return self.remaining_seconds

    def charge_lifecycle_call(self, expected_binding_sha256, stage, *, host_session):
        """Debit the next explicit fixture role BEFORE dispatch under the original clock."""
        self.require_verified_binding(expected_binding_sha256)
        with self._lock:
            _need(self._lifecycle_host is not None and host_session is not None
                  and self._lifecycle_host() is host_session and self._calls == 2 and self._worker_charged
                  and self._lifecycle_calls < 2
                  and stage == ("freeze", "prefinal")[self._lifecycle_calls]
                  and 3 + self._lifecycle_calls < self.scope.max_calls, "lifecycle_call_spent")
            self._lifecycle_calls += 1
        self.check_live()
        return self.remaining_seconds
