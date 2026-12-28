"""Native app-owned exact-tuple role protocol. No source, fit, score or provider authority.

The same nonportable mailbox owner debits every dispatch before publication.
Portable planning evidence can be rechecked by an evaluator but cannot restore
a live session. Only bounded documentary inputs or validated research summaries
are passed to roles, never source locators, rows, app handles or ledger paths.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import stat
from threading import Lock
from time import monotonic

from harness import _llm_json
from harness._artifact_io import (ArtifactIntegrityError, json_bytes, read_artifact_bytes, require_plain,
                                  sha256, write_atomic_bytes)
from harness.combined_assessment_authority import _settings
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor, _checked_descriptor, _checked_goal, _metadata_text
from harness.model_lab.declarative_equivalence_nested import EquivalenceInnerPlan
from harness.model_lab.declarative_equivalence_plan import EquivalenceDescriptor, EquivalencePlan, validate_equivalence_plan, validate_equivalence_descriptor
from harness.source_intake_reservation import ApprovedSource
from .codex_transport import _prompt_message
from .context import RoleContext
from .dot_transport import DotAgentMailboxTransport, _schema_status
from .injection_guard import validate_output
from .transport import wire_schema_json


class EquivalenceRelayError(ValueError):
    """Closed technical category. No rejected text, row, result or path."""
    def __init__(self, code):
        self.code = "equivalence_native_" + code
        super().__init__(self.code)


class EquivalenceDeferred(EquivalenceRelayError):
    def __init__(self):
        super().__init__("deferred")


def _need(ok, code):
    if not ok:
        raise EquivalenceRelayError(code)


def _pin(v):
    return type(v) is str and re.fullmatch(r"[a-f0-9]{64}", v) is not None


_VERSION = "equivalence-native-binding.v1"
_SCOPE = "equivalence_native_research_only"
_COMMON = ("Use only the accepted goal and documented metadata. Choose propose with a complete explicit plan, "
           "or defer with plan=null. The claim is exclusion of previously seen full decoded predictor tuples, "
           "not entity, temporal, or statistical independence, nor disjoint encoded vectors. All observations, "
           "including conflicting outcomes, must be retained. No sampled data are available. ")
_ROLES = {
    "outer": ("split_designer", "EquivalenceNativeOuterProposal", _COMMON +
              "Choose the documentary outcome, task, every approved input in an explicit order, "
              "the Final fraction of distinct full tuples between 1/10 and 2/5 inclusive, and a seed."),
    "inner": ("split_designer", "EquivalenceNativeInnerProposal", _COMMON +
              "Respect the locked outer plan. Choose the Confirmation fraction of distinct development tuples, "
              "its seed, two to five Search folds and a Search ranking seed. "
              "Each fold validates on ranked groups assigned round-robin and trains on their complement."),
    "consultation": ("consultation", "EquivalenceNativeConsultationChoice",
                     "Check whether the approved goal and the proposed observation, target, task and limits agree. "
                     "Confirm the exact documented scope or defer; no new task, input, or independence claim."),
    "ontology": ("ontology", "EquivalenceNativeOntologyChoice",
                 "Check the exact observation unit, outcome, documentary input roles, timing limits and evaluation "
                 "claim against the accepted goal. Confirm only if justified; otherwise defer. Do not invent evidence."),
    "search": ("model_design", "EquivalenceNativeSearchTurn",
               "Choose the metric, baseline, candidate, explicit preprocessing and Confirmation decision policy "
               "for this Search experiment, or defer. Only the stated Search evidence is available. "
               "Neither numerical gain nor any app default may authorize Final."),
    "freeze": ("model_design", "EquivalenceNativeFreezeChoice",
               "Inspect the measured Search comparison and explicit policy. Freeze the exact named candidate and "
               "its paired baseline if supported. Otherwise hold or report; do not replace the candidate or recipe."),
    "prefinal": ("pre_holdout_decision", "EquivalenceNativePrefinalChoice",
                 "Inspect the measured Confirmation summary and the previously chosen policy. Choose whether to "
                 "request one Final evaluation of the named frozen candidate, hold, or report. No redesign or second attempt."),
}


@dataclass(frozen=True, slots=True, repr=False)
class EquivalencePlanningScope:
    source_binding_sha256: str
    descriptor_sha256: str
    accepted_goal_sha256: str
    approved_scope_sha256: str
    model: str
    effort: str
    max_calls: int
    max_seconds: int | float
    max_response_bytes: int

    def __post_init__(self):
        _need(all(_pin(v) for v in (self.source_binding_sha256, self.descriptor_sha256,
                                    self.accepted_goal_sha256, self.approved_scope_sha256)), "scope")
        _settings(self.model, self.effort, self.max_calls, self.max_seconds, self.max_response_bytes)
        _need(self.max_calls >= len(_ROLES) and self.max_response_bytes <= 65536, "budget")

    @property
    def planning_sha256(self):
        return canonical_sha256({"kind": "equivalence-native-planning.v1", **asdict(self)})


@dataclass(frozen=True, slots=True, repr=False)
class _Document:
    scope: EquivalencePlanningScope
    accepted_goal: str
    research_mode: str
    publisher_json: bytes
    descriptor_json: bytes

    publisher_descriptor = property(lambda self: CombinedPublisherDescriptor.model_validate(_llm_json.loads(self.publisher_json)))
    descriptor = property(lambda self: EquivalenceDescriptor.model_validate(_llm_json.loads(self.descriptor_json)))


def _document(scope, pin, source, publisher, descriptor, goal, mode):
    from harness.studio import assessment_scope_sha256
    _need(type(scope) is EquivalencePlanningScope and type(source) is ApprovedSource
          and type(publisher) is CombinedPublisherDescriptor and type(descriptor) is EquivalenceDescriptor
          and type(mode) is str and mode in ("team", "guided", "legacy"), "scope")
    scope = EquivalencePlanningScope(**asdict(scope))
    source.__post_init__()
    pub = _checked_descriptor(publisher)
    _need(_pin(pin) and pin == scope.planning_sha256 and source.binding_sha256 == scope.source_binding_sha256
          and source.descriptor_sha256 == pub.descriptor_sha256 and _checked_goal(goal) == goal.strip()
          and canonical_sha256(goal) == scope.accepted_goal_sha256 and assessment_scope_sha256(goal,mode)
          == scope.approved_scope_sha256, "scope")
    validate_output({"accepted_goal": goal}, _COMMON)
    d = validate_equivalence_descriptor(publisher_descriptor=pub, descriptor=descriptor,
            source_binding_sha256=source.binding_sha256, expected_descriptor_sha256=scope.descriptor_sha256)
    raw = json_bytes(pub.model_dump(mode="json"))
    _need(len(raw) <= 2_000_000, "metadata_bounds")
    return _Document(scope, goal, mode, raw, json_bytes(d.model_dump(mode="json")))


def _obj(properties):
    return {"type":"object","properties":properties,"required":list(properties),"additionalProperties":False}


def _integer(lo, hi):
    return {"type":"integer","minimum":lo,"maximum":hi}


def _choice_schema(key, action, schema):
    reason = {"type":"string","minLength":1,"maxLength":1000}
    return {"oneOf":[_obj({"action":{"const":act},key:value,"reason":reason})
              for act,value in ((action,schema),("defer",{"type":"null"}))]}


def _context(stage, payload, schema):
    role, name, instruction = _ROLES[stage]
    return RoleContext((("system", instruction), ("user", json_bytes(payload).decode())),
                       role, name, json_bytes(schema).decode())


def _plan_context(doc, stage, outer=None):
    d, pub = doc.descriptor, doc.publisher_descriptor
    by_name = {col.name: col for col in pub.columns}
    outcomes = [c.name for c in pub.columns if c.role=="outcome"]
    def facts(names):
        return [{"name":name,"documented_type":by_name[name].data_type} for name in names]
    payload = {"accepted_goal": doc.accepted_goal, "descriptor_sha256": d.descriptor_sha256,
               "documentary_view":{"table_id":pub.table_id,"comparison":d.comparison,"split_claim":d.scope,
                     "approved_inputs":facts(d.approved_predictor_cols),"documented_outcomes":facts(outcomes)}}
    if stage == "outer":
        schema = EquivalencePlan.model_json_schema()
        props = schema["properties"]
        props["descriptor_sha256"]["const"] = d.descriptor_sha256
        props["target_col"] = {"enum": outcomes} if outcomes else False
        n = len(d.approved_predictor_cols)
        props["tuple_cols"].update(minItems=n, maxItems=n, uniqueItems=True,items={"enum":list(d.approved_predictor_cols)})
    else:
        payload.update(outer_plan=outer.model_dump(mode="json"), outer_plan_sha256=outer.plan_sha256)
        schema = _obj({"schema_version":{"const":"equivalence-inner-plan.v1"},"outer_plan_sha256":{"const":outer.plan_sha256},
                    "confirmation_numerator":_integer(1,1_000_000),"confirmation_denominator":_integer(2,1_000_000),
                    "confirmation_seed":_integer(0,2**32-1),"n_splits":_integer(2,5),"search_seed":_integer(0,2**32-1)})
    return _context(stage, payload, _choice_schema("plan", "propose", schema))


def _locked_context(doc, binding, stage):
    outer, inner = binding.outer_plan, binding.inner_plan
    locked = dict(task=outer.task,target_col=outer.target_col,tuple_cols=list(outer.tuple_cols),
                  observation_unit="one_original_record",split_claim=doc.descriptor.scope,
                  outer_plan_sha256=outer.plan_sha256,inner_plan_sha256=inner.plan_sha256)
    context = _plan_context(doc, "outer")
    payload = _llm_json.loads(context.messages[1][1])
    payload.update(locked_scope=locked,inner_plan=asdict(inner),outer_plan=outer.model_dump(mode="json"),
        scope_limits="No entity identity, feature-availability time, causal or deployment interpretation is established.")
    return _context(stage,payload,_choice_schema("scope","confirm",{"const":locked}))


def _fields(scope, stage, parent):
    return dict(relay_scope=_SCOPE, native_phase=stage, planning_authority_sha256=scope.planning_sha256,
                parent_role_evidence_sha256=parent)


def _diagnostic(fields, request_hash, status, **observed):
    return dict(**fields,request_sha256=request_hash,relay_status=status,provider_verified=False,
                provider_request_id=None,actual_model=None,input_tokens=None,output_tokens=None,cost=None,
                source_access_authorized=False,official_action_authorized=False,provider_authenticated_authority=False,
                research_action_authorized=False,research_response_eligible=False) | observed


@dataclass(frozen=True, slots=True, repr=False)
class NativeEquivalenceTurn:
    request_json: bytes
    response_json: bytes
    diagnostic_json: bytes

    @property
    def answer(self):
        return _llm_json.loads(_llm_json.loads(self.response_json)["raw_response"])

    @property
    def evidence_sha256(self):
        return canonical_sha256(dict(kind="native-equivalence-role-settlement.v1",
            request=sha256(self.request_json),response=sha256(self.response_json),diagnostic=sha256(self.diagnostic_json)))


def _replay(turn, scope, context, stage, parent):
    return _replay_native_wire(turn, scope, context, NativeEquivalenceTurn, _fields(scope,stage,parent))


def _replay_native_wire(turn, scope, context, turn_type, fields):
    """Exact bytes replay shared by two explicitly typed, separately domain-bound protocols."""
    _need(type(turn) is turn_type and all(type(raw) is bytes and 0<len(raw)<=limit
          for raw,limit in zip((turn.request_json,turn.response_json,turn.diagnostic_json),
          (2_000_000,6*scope.max_response_bytes+4096,16384),strict=True)), "wire")
    req,resp = map(_llm_json.loads,(turn.request_json,turn.response_json))
    rid = req["request_id"]
    _need(type(rid) is str and re.fullmatch(r"[a-f0-9]{32}",rid) is not None, "wire")
    prompt = "\n\n".join(_prompt_message(k,v,context.schema_name) for k,v in context.messages)
    schema = wire_schema_json(context,prompt)
    body = dict(request_id=rid, role=context.role,schema_name=context.schema_name,requested_model=scope.model,
             requested_effort=scope.effort,messages=context.messages,schema_json=schema,
             agent_message=prompt+"\n\n<output_schema>\n"+schema+"\n</output_schema>",**fields)
    digest = sha256(json_bytes(body))
    _need(turn.request_json==json_bytes({**body,"request_sha256":digest}) and type(resp) is dict
          and set(resp)=={"request_id","request_sha256","raw_response"} and resp["request_id"]==rid
          and resp["request_sha256"]==digest, "wire")
    raw = resp["raw_response"]
    _need(type(raw) is str and 0<len(raw.encode())<=scope.max_response_bytes
          and _schema_status(raw,schema)=="schema_valid", "invalid_response")
    diag = _diagnostic(fields,digest,"raw_response_received",response_sha256=sha256(raw.encode()),
                       schema_status="schema_valid",research_response_eligible=True)
    _need(turn.diagnostic_json == json_bytes(diag), "diagnostic")
    answer = _llm_json.loads(raw)
    validate_output(answer, context.messages[0][1])
    _need(not re.search(r"(?i)\b(?:https?://|ftp://|file:|www\.)",json_bytes(answer).decode()), "response_boundary")
    if "reason" in answer: _metadata_text(answer["reason"],multiline=True)
    return answer


def _selected(answer):
    if answer["action"] == "defer":
        raise EquivalenceDeferred()
    return answer["plan"]


def _outer_choice(doc, answer):
    plan = _selected(answer)
    return validate_equivalence_plan(publisher_descriptor=doc.publisher_descriptor,descriptor=doc.descriptor,
             source_binding_sha256=doc.scope.source_binding_sha256,expected_descriptor_sha256=doc.scope.descriptor_sha256,
             plan=plan,expected_plan_sha256=canonical_sha256(plan))


@dataclass(frozen=True, slots=True, repr=False)
class EquivalenceBinding:
    _doc: _Document
    outer_wire: NativeEquivalenceTurn
    inner_wire: NativeEquivalenceTurn
    outer_plan_json: bytes
    inner_plan_json: bytes

    scope = property(lambda self: self._doc.scope)
    accepted_goal = property(lambda self: self._doc.accepted_goal)
    research_mode = property(lambda self: self._doc.research_mode)
    publisher_descriptor = property(lambda self: self._doc.publisher_descriptor)
    descriptor = property(lambda self: self._doc.descriptor)
    source_binding_sha256 = property(lambda self: self.scope.source_binding_sha256)
    outer_role_evidence_sha256 = property(lambda self: self.outer_wire.evidence_sha256)
    inner_role_evidence_sha256 = property(lambda self: self.inner_wire.evidence_sha256)
    outer_plan = property(lambda self: EquivalencePlan.model_validate(_llm_json.loads(self.outer_plan_json)))
    inner_plan = property(lambda self: EquivalenceInnerPlan(**_llm_json.loads(self.inner_plan_json)))

    @property
    def binding_sha256(self):
        return canonical_sha256(dict(kind=_VERSION, planning=self.scope.planning_sha256,
            outer=self.outer_role_evidence_sha256,inner=self.inner_role_evidence_sha256,
            outer_plan=sha256(self.outer_plan_json),inner_plan=sha256(self.inner_plan_json)))

    def to_bytes(self):
        return json_bytes(dict(version=_VERSION,scope=asdict(self.scope),accepted_goal=self.accepted_goal,
                research_mode=self.research_mode,publisher=_llm_json.loads(self._doc.publisher_json),
                descriptor=_llm_json.loads(self._doc.descriptor_json),binding_sha256=self.binding_sha256,
                wires=[[getattr(w,key).decode() for key in ("request_json","response_json","diagnostic_json")]
                       for w in (self.outer_wire,self.inner_wire)]))


def _bind(doc, first, second):
    outer = _outer_choice(doc, _replay(first,doc.scope,_plan_context(doc,"outer"),"outer",None))
    answer = _replay(second,doc.scope,_plan_context(doc,"inner",outer),"inner",first.evidence_sha256)
    inner = EquivalenceInnerPlan(**_selected(answer))
    _need(_llm_json.loads(first.request_json)["request_id"] != _llm_json.loads(second.request_json)["request_id"]
          and inner.outer_plan_sha256 == outer.plan_sha256, "plan_chain")
    return EquivalenceBinding(doc,first,second,json_bytes(outer.model_dump(mode="json")),json_bytes(asdict(inner)))


def load_equivalence_binding(raw, *, expected_binding_sha256, source):
    """Reconstruct from the exact native documents, not a fixture wire relabeled as live."""
    try:
        _need(type(raw) is bytes and 0<len(raw)<=12_000_000 and _pin(expected_binding_sha256), "binding")
        obj = _llm_json.loads(raw)
        _need(obj["version"]==_VERSION and obj["binding_sha256"]==expected_binding_sha256, "binding")
        s = EquivalencePlanningScope(**obj["scope"])
        doc = _document(s,s.planning_sha256,source,CombinedPublisherDescriptor.model_validate(obj["publisher"]),
              EquivalenceDescriptor.model_validate(obj["descriptor"]),obj["accepted_goal"],obj["research_mode"])
        first,second = (NativeEquivalenceTurn(*(v.encode() for v in w)) for w in obj["wires"])
        binding = _bind(doc,first,second)
        _need(binding.binding_sha256==expected_binding_sha256 and binding.to_bytes()==raw, "binding")
        return binding
    except (ValueError,KeyError,TypeError,AttributeError,RecursionError,OverflowError):
        raise EquivalenceRelayError("binding") from None


class _NativeMailboxSession:
    """Shared nonportable lifecycle mechanics, not a transport or dispatch capability.

    Only the two concrete protocols pass the independent exact-type exchange gate.
    Each supplies its own role builders, portable binding and evidence domains.
    """
    live = True
    provider_verified = source_access_authorized = official_evaluation_authorized = False

    def _start_session(self, mailbox, source, expected_planning_sha256, scope, start, cancelled):
        _need(not hasattr(self,"_owner"), "session_owner")
        self._source = ApprovedSource(**asdict(source))
        self._pin = expected_planning_sha256
        self._deadline = start + scope.max_seconds
        self._model, self._effort = scope.model, scope.effort
        self._cancelled_callback,self._stopped = cancelled,False
        self._calls,self._started,self._terminal = 0,False,False
        self._active,self._native_fields,self._binding = None,None,None
        self._turns = {}
        self._mailbox = Path(mailbox)
        self._mailbox.mkdir(mode=0o700,exist_ok=False)
        info = require_plain(self._mailbox)
        _need(stat.S_ISDIR(info.st_mode) and (os.name=="nt" or not info.st_mode & 0o077), "mailbox")
        self._owner,self._pid,self._lock = self,os.getpid(),Lock()

    def _no_copy(self,*args):
        raise EquivalenceRelayError("session_owner")

    __reduce__ = __reduce_ex__ = __copy__ = __deepcopy__ = __setstate__ = _no_copy

    scope = property(lambda self: self._doc.scope)
    source = property(lambda self: self._source)
    publisher_descriptor = property(lambda self: self._doc.publisher_descriptor)
    descriptor = property(lambda self: self._doc.descriptor)
    calls_consumed = property(lambda self: self._calls)
    planning_calls_consumed = property(lambda self: min(self._calls,len(self._planning_stages)))
    remaining_calls = property(lambda self: self.scope.max_calls-self._calls)
    deadline_monotonic = property(lambda self: self._deadline)
    remaining_seconds = property(lambda self: max(0.,self._deadline-monotonic()))

    def run_spec(self):
        self._guard()
        return dict(provider=self._provider,relay_scope=self._scope_name,model=self._model,
                    reasoning_effort=self._effort,max_calls=self.scope.max_calls,max_seconds=self.scope.max_seconds,
                    max_response_bytes=self.scope.max_response_bytes,provider_verified=False,usage_available=False,
                    usage_accounting="unknown",provider_request_id=None,actual_model=None,input_tokens=None,
                    output_tokens=None,cost=None,source_access_authorized=False,official_action_authorized=False)

    def _cancelled(self):
        if not self._stopped and self._cancelled_callback is not None:
            try:
                self._stopped = self._cancelled_callback() is not False
            except Exception:
                self._stopped = True
        return self._stopped

    def check_live(self):
        self._guard()
        _need(not self._cancelled(), "cancelled")
        _need(self.remaining_seconds > 0, "deadline")
        _need(self.scope.planning_sha256==self._pin and self.source.binding_sha256==self.scope.source_binding_sha256,
              "scope")

    def _is_native_dispatch(self, context, settlement):
        self._guard()
        return self._active is not None and self._active[0] is context and self._active[1] is settlement

    def _record(self, folder, request_hash, relay_status, **observed):
        raw = json_bytes(_diagnostic(self._native_fields,request_hash,relay_status,**observed))
        write_atomic_bytes(folder/"diagnostic.json",raw)
        return sha256(raw)

    def _files(self,rid):
        _need(type(rid) is str and re.fullmatch(r"[a-f0-9]{32}",rid) is not None, "request_id")
        path = self._mailbox/rid
        _need(stat.S_ISDIR(require_plain(self._mailbox).st_mode) and stat.S_ISDIR(require_plain(path).st_mode), "mailbox")
        return self._turn_type(*(read_artifact_bytes(path/name,limit=limit) for name,limit in (
               ("request.json",2_000_000),("response.json",6*self.scope.max_response_bytes+4096),("diagnostic.json",16384))))

    def _dispatch(self, stage, context):
        self.check_live()
        stages = self._stages
        position = stages.index(stage)
        _need(not self._terminal and self._calls==position and len(self._turns)==position
              and self.remaining_calls >= len(stages)-position, "phase")
        # Independently reconstruct the role context: even private exchange
        # machinery is not a caller-supplied system prompt or schema endpoint.
        expected = self._expected_context(stage, context)
        _need(type(context) is RoleContext and context==expected and self._started, "app_context")
        for previous in stages[:position]:
            self.stage_evidence(previous)
        parent = self._turns[stages[position-1]][0].evidence_sha256 if position else None
        fields = self._wire_fields(self.scope,stage,parent)
        captured = []
        def capture(*values):
            captured.append(values)
        self._calls += 1
        self._active,self._native_fields = (context,capture),fields
        try:
            ans = DotAgentMailboxTransport._exchange(self,context,timeout=self.remaining_seconds,
                    max_response_bytes=self.scope.max_response_bytes,dev_action=True,cancelled=self._cancelled,
                    **{self._settlement_key:capture})
            self.check_live()
            _need(ans.status=="completed" and len(captured)==1, "unsettled")
            rid,status,*pins = captured[0]
            _need(status=="schema_valid" and len(pins)==3, "invalid_response")
            turn = self._files(rid)
            _need([sha256(getattr(turn,k)) for k in ("request_json","response_json","diagnostic_json")]==pins
                  and _llm_json.loads(turn.request_json)["request_id"]==rid
                  and _llm_json.loads(turn.response_json)["raw_response"]==ans.output, "settlement")
            self._replay_wire(turn,self.scope,context,stage,parent)
            self.check_live()
            self._turns[stage] = (turn,rid,context,parent,turn.evidence_sha256)
            return turn
        except EquivalenceRelayError:
            self._terminal = True
            raise
        except (ArtifactIntegrityError,ValueError,TypeError,OSError,KeyError,AttributeError,RecursionError,OverflowError):
            self._terminal = True
            raise EquivalenceRelayError("settlement") from None
        finally:
            self._active,self._native_fields = None,None

    def run_planning(self):
        with self._lock:
            self.check_live()
            _need(not self._started, "session_spent")
            self._started = True
            try:
                turns = [self._dispatch(stage,self._expected_context(stage,None)) for stage in self._planning_stages]
                self._binding = self._bind_wires(self._doc,*turns)
                return self.require_verified_binding(self._binding.binding_sha256)
            except EquivalenceRelayError:
                self._terminal = True
                raise
            except (ValueError,TypeError,KeyError,AttributeError,RecursionError,OverflowError):
                self._terminal = True
                raise EquivalenceRelayError("plan_invalid") from None

    def stage_evidence(self, stage):
        self._guard()
        _need(stage in self._turns, "missing_turn")
        turn,rid,ctx,parent,pin = self._turns[stage]
        try:
            current = self._files(rid)
            _need(current==turn and current.evidence_sha256==pin,"settlement")
            self._replay_wire(current,self.scope,ctx,stage,parent)
        except (ArtifactIntegrityError,ValueError,TypeError,OSError,KeyError,AttributeError,RecursionError,OverflowError):
            self._terminal = True
            raise EquivalenceRelayError("settlement") from None
        return turn

    def turn_evidence(self, turn, stage):
        _need(turn is self.stage_evidence(stage), "turn_origin")
        return turn

    def require_verified_binding(self, expected_binding_sha256):
        self.check_live()
        binding = self._binding
        _need(not self._terminal and type(binding) is self._binding_type and _pin(expected_binding_sha256)
              and binding.binding_sha256==expected_binding_sha256, "binding")
        turns = [self.turn_evidence(getattr(binding,stage+"_wire"),stage) for stage in self._planning_stages]
        _need(self._bind_wires(self._doc,*turns)==binding,"binding")
        self.check_live()
        return binding

    def _locked_turn(self, stage):
        with self._lock:
            binding = self.require_verified_binding(self._binding.binding_sha256 if self._binding else None)
            turn = self._dispatch(stage,self._expected_context(stage,None))
            if turn.answer["action"]!="confirm":
                self._terminal = True
                raise EquivalenceDeferred()
            return turn

    def consult(self):
        return self._locked_turn("consultation")

    def ontology(self):
        return self._locked_turn("ontology")

    def research_turn(self, stage, *, payload, schema):
        """No caller-supplied instruction, model, scope, deadlines, evidence or role labels."""
        with self._lock:
            _need(stage in ("search","freeze","prefinal"), "research_phase")
            self.require_verified_binding(self._binding.binding_sha256 if self._binding else None)
            # Snapshot first; a post-validation mutation cannot change the outgoing message.
            try:
                raw = json_bytes([payload,schema])
                _need(len(raw)<=1_000_000, "request_bounds")
                payload,schema = _llm_json.loads(raw)
                turn = self._dispatch(stage,self._research_context(stage,payload,schema))
            except EquivalenceRelayError:
                raise
            except (ValueError,TypeError,KeyError,AttributeError,RecursionError,OverflowError):
                raise EquivalenceRelayError("research_packet") from None
            if turn.answer["action"] in {"defer","hold","report"}:
                self._terminal = True
            return turn


class DotEquivalenceTransport(_NativeMailboxSession):
    """One live origin for all seven explicit decisions. No generic send/driver interface."""
    _stages = tuple(_ROLES)
    _planning_stages = ("outer","inner")
    _provider, _scope_name = "dot-equivalence-native-mailbox", _SCOPE
    _turn_type, _binding_type = NativeEquivalenceTurn, EquivalenceBinding
    _wire_fields, _replay_wire, _bind_wires = staticmethod(_fields), staticmethod(_replay), staticmethod(_bind)
    _research_context = staticmethod(_context)
    _settlement_key = "on_equivalence_settlement"

    def __init__(self, mailbox, *, scope, expected_planning_sha256, source, publisher_descriptor, descriptor,
                 accepted_goal, research_mode, cancelled=None):
        _need(type(self) is DotEquivalenceTransport and not hasattr(self,"_owner")
              and (cancelled is None or callable(cancelled)), "settings")
        start = monotonic()
        self._doc = _document(scope,expected_planning_sha256,source,publisher_descriptor,descriptor,accepted_goal,research_mode)
        self._start_session(mailbox,source,expected_planning_sha256,scope,start,cancelled)

    def _guard(self):
        _need(type(self) is DotEquivalenceTransport and getattr(self,"_owner",None) is self and self._pid==os.getpid(),
              "session_owner")

    def _expected_context(self, stage, context):
        if stage=="outer":
            expected = _plan_context(self._doc,"outer")
        elif stage=="inner":
            prior = self.stage_evidence("outer")
            expected = _plan_context(self._doc,"inner",_outer_choice(self._doc,prior.answer))
        elif stage in ("consultation","ontology"):
            expected = _locked_context(self._doc,self._binding,stage)
        else:
            from harness.equivalence_actual_controller import verify_equivalence_research_packet
            payload = _llm_json.loads(context.messages[1][1])
            schema = _llm_json.loads(context.schema_json)
            _need(verify_equivalence_research_packet(stage,payload,schema,self._binding) is True, "research_packet")
            expected = _context(stage,payload,schema)
        return expected
