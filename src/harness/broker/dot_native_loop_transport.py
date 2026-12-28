"""Versioned native mailbox for role-directed, bounded iterative Search.

Reuses documentary validators and mailbox mechanics, never a v1 settlement.
Roles own every new trial, freeze and prefinal action. Portable evidence can
be verified offline but cannot create a session or issue a scoring grant.
"""
from dataclasses import asdict, dataclass, replace
import os
from threading import Lock
from time import monotonic

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from . import dot_equivalence_transport as eq, dot_bundle_native_transport as bu
from .context import RoleContext

_need = eq._need
_EQ = "equivalence"
_BU = "bundle"
_MAX = 8
_DECISIONS = tuple(f"decision_{i}" for i in range(1, _MAX + 1))


@dataclass(frozen=True, slots=True, repr=False)
class EquivalenceLoopPlanningScope(eq.EquivalencePlanningScope):
    @property
    def planning_sha256(self):
        return canonical_sha256({"kind":"equivalence-native-loop-planning.v2", **asdict(self)})


@dataclass(frozen=True, slots=True, repr=False)
class BundleLoopPlanningScope(bu.BundleNativePlanningScope):
    @property
    def planning_sha256(self):
        return canonical_sha256({"kind":"bundle-native-loop-planning.v2", **asdict(self)})


def _family(scope):
    if type(scope) is EquivalenceLoopPlanningScope:
        return _EQ
    _need(type(scope) is BundleLoopPlanningScope, "loop_scope")
    return _BU


def _document(scope, pin, source, *docs, accepted_goal, research_mode):
    # Only validate the original reviewed dictionaries. No old mailbox or v1
    # wire, authority or plan is loaded, manufactured or converted.
    family = _family(scope)
    _need(eq._pin(pin) and pin == scope.planning_sha256, "loop_scope")
    klass, prepare = ((eq.EquivalencePlanningScope, eq._document) if family == _EQ else
                      (bu.BundleNativePlanningScope, bu._document))
    s = klass(**asdict(scope))
    doc = prepare(s, s.planning_sha256, source, *docs, accepted_goal, research_mode)
    return replace(doc, scope=type(scope)(**asdict(scope)))


def _version(scope):
    return _family(scope) + "-native-loop-binding.v2"


def _evidence(turn, family):
    return canonical_sha256(dict(kind=family+"-native-loop-role-settlement.v2",
        request=sha256(turn.request_json), response=sha256(turn.response_json), diagnostic=sha256(turn.diagnostic_json)))


@dataclass(frozen=True, slots=True, repr=False)
class NativeEquivalenceLoopTurn(eq.NativeEquivalenceTurn):
    evidence_sha256 = property(lambda self: _evidence(self, _EQ))


@dataclass(frozen=True, slots=True, repr=False)
class NativeBundleLoopTurn(bu.NativeBundleTurn):
    evidence_sha256 = property(lambda self: _evidence(self, _BU))


def _fields(scope, stage, parent):
    return dict(relay_scope=_family(scope)+"_native_loop_research_only",
                native_wire_version="native-loop-wire.v2", native_phase=stage,
                decision_index=int(stage[9:]) if stage in _DECISIONS else None,
                planning_authority_sha256=scope.planning_sha256, parent_role_evidence_sha256=parent)


def _replay(turn, scope, context, stage, parent):
    bundle = _family(scope) == _BU
    ty = NativeBundleLoopTurn if bundle else NativeEquivalenceLoopTurn
    answer = eq._replay_native_wire(turn, scope, context, ty, _fields(scope,stage,parent))
    if bundle:
        _need(not bu._LOCATOR.search(json_bytes(answer).decode()), "response_boundary")
    return answer


def _planning_stages(scope):
    return ("outer","inner") if _family(scope)==_EQ else ("join","outer","inner")


def _prefix(scope):
    return _planning_stages(scope) + ("consultation","ontology","search")


def _name(scope):
    return "EquivalenceLoopV2" if _family(scope)==_EQ else "BundleLoopV2"


def _planning_context(doc, stage, prior, binding=None):
    bundle = _family(doc.scope)==_BU
    if stage in ("consultation","ontology"):
        ctx = (bu if bundle else eq)._locked_context(doc, binding, stage)
    elif stage=="join" and bundle:
        ctx = bu._join_context(doc)
    elif stage in ("outer","inner"):
        if bundle:
            projection = bu._project(doc, prior["join"].answer)
            outer = bu._outer_choice(doc,projection,prior["outer"].answer) if stage=="inner" else None
            ctx = bu._flat_context(doc,projection,stage,outer)
        else:
            outer = eq._outer_choice(doc,prior["outer"].answer) if stage=="inner" else None
            ctx = eq._plan_context(doc,stage,outer)
    else:
        raise eq.EquivalenceRelayError("loop_phase")
    original = "BundleNative" if bundle else "EquivalenceNative"
    _need(ctx.schema_name.startswith(original), "loop_schema")
    return replace(ctx, schema_name=_name(doc.scope)+ctx.schema_name[len(original):])


def _research_context(scope, stage, payload, schema):
    if stage=="search":
        role, name = "model_design", "Search"
        instruction = ("Use only the approved scope and aggregated Search evidence. Choose an explicit "
                       "comparison contract and first trial or stop. No Confirmation or Final data are available.")
    elif stage in _DECISIONS:
        role, name = "model_design", "Decision"+stage[9:]
        instruction = ("Review the ordered attempted trials and their measured Search evidence or technical "
                       "failure. Choose an allowed next action: specify another trial if offered, freeze an "
                       "explicit measured candidate, defer or report. The app does not rank or choose for you.")
    elif stage=="prefinal":
        role, name = "pre_holdout_decision", "Prefinal"
        instruction = ("Review the frozen candidate's Confirmation evidence and the unchanged explicit policy. "
                       "Choose one Final evaluation of that exact candidate, defer or report. No further tuning.")
    else:
        raise eq.EquivalenceRelayError("loop_phase")
    return RoleContext((("system",instruction),("user",json_bytes(payload).decode())),role,
                       _name(scope)+name,json_bytes(schema).decode())


def _binding_pin(b):
    s = b.scope
    pins = {stage:getattr(b,stage+"_wire").evidence_sha256 for stage in _planning_stages(s)}
    if type(b) is BundleLoopBinding:
        pins.update(prebody=b.prebody_sha256, descriptor=b.descriptor.descriptor_sha256,
                    feature_lineage=[asdict(x) for x in b.feature_lineage])
    return canonical_sha256(dict(kind=_version(s),planning=s.planning_sha256,**pins,
            outer_plan=sha256(b.outer_plan_json),inner_plan=sha256(b.inner_plan_json)))


def _binding_bytes(b):
    body = dict(version=_version(b.scope),binding_sha256=b.binding_sha256,scope=asdict(b.scope),
                accepted_goal=b.accepted_goal,research_mode=b.research_mode)
    if type(b) is EquivalenceLoopBinding:
        body.update(publisher=_llm_json.loads(b._doc.publisher_json),descriptor=_llm_json.loads(b._doc.descriptor_json))
    else:
        body.update(metadata=_llm_json.loads(b._doc.metadata_json))
    body["wires"] = [[getattr(getattr(b,stage+"_wire"),k).decode() for k in
                      ("request_json","response_json","diagnostic_json")] for stage in _planning_stages(b.scope)]
    return json_bytes(body)


@dataclass(frozen=True, slots=True, repr=False)
class EquivalenceLoopBinding(eq.EquivalenceBinding):
    binding_sha256 = property(_binding_pin)
    to_bytes = _binding_bytes


@dataclass(frozen=True, slots=True, repr=False)
class BundleLoopBinding(bu.BundleNativeBinding):
    binding_sha256 = property(_binding_pin)
    to_bytes = _binding_bytes


def _bind(doc, *wires):
    stages = _planning_stages(doc.scope)
    prior, parent = {}, None
    _need(len(wires)==len(stages), "plan_chain")
    for stage,turn in zip(stages,wires,strict=True):
        ctx = _planning_context(doc,stage,prior)
        _replay(turn,doc.scope,ctx,stage,parent)
        prior[stage], parent = turn, turn.evidence_sha256
    _need(len({_llm_json.loads(w.request_json)["request_id"] for w in wires})==len(stages), "plan_chain")
    bundle = _family(doc.scope)==_BU
    if bundle:
        projection = bu._project(doc,prior["join"].answer)
        outer = bu._outer_choice(doc,projection,prior["outer"].answer)
    else:
        outer = eq._outer_choice(doc,prior["outer"].answer)
    inner = eq.EquivalenceInnerPlan(**eq._selected(prior["inner"].answer))
    _need(inner.outer_plan_sha256==outer.plan_sha256, "plan_chain")
    plans = json_bytes(outer.model_dump(mode="json")), json_bytes(asdict(inner))
    if bundle:
        return BundleLoopBinding(doc,projection,*wires,*plans)
    return EquivalenceLoopBinding(doc,*wires,*plans)


def _load(raw, expected, source, klass):
    try:
        _need(type(raw) is bytes and 0<len(raw)<=16_000_000 and eq._pin(expected), "binding")
        obj = _llm_json.loads(raw)
        s = klass(**obj["scope"])
        _need(obj["version"]==_version(s) and obj["binding_sha256"]==expected, "binding")
        if klass is EquivalenceLoopPlanningScope:
            docs = (eq.CombinedPublisherDescriptor.model_validate(obj["publisher"]),
                    eq.EquivalenceDescriptor.model_validate(obj["descriptor"]))
            turn_type = NativeEquivalenceLoopTurn
        else:
            docs = (bu.BundleNativeMetadata.model_validate(obj["metadata"]),)
            turn_type = NativeBundleLoopTurn
        doc = _document(s,s.planning_sha256,source,*docs,accepted_goal=obj["accepted_goal"],research_mode=obj["research_mode"])
        wires = tuple(turn_type(*(v.encode() for v in parts)) for parts in obj["wires"])
        b = _bind(doc,*wires)
        _need(b.binding_sha256==expected and b.to_bytes()==raw, "binding")
        return b
    except (ValueError,KeyError,TypeError,AttributeError,IndexError,RecursionError,OverflowError):
        raise eq.EquivalenceRelayError("loop_binding") from None


def load_equivalence_loop_binding(raw, *, expected_binding_sha256, source):
    return _load(raw,expected_binding_sha256,source,EquivalenceLoopPlanningScope)


def load_bundle_loop_binding(raw, *, expected_binding_sha256, source):
    return _load(raw,expected_binding_sha256,source,BundleLoopPlanningScope)


def _path(scope, prior):
    """Minimum remaining route after the original settled choices. A slot for
    prefinal is reserved, never an instruction to run it."""
    stages = []
    for stage in _prefix(scope):
        stages.append(stage)
        if stage in prior and prior[stage].answer["action"] in ("defer","report"):
            return tuple(stages)
    for stage in _DECISIONS:
        stages.append(stage)
        if stage not in prior:
            return (*stages,"prefinal")
        action = prior[stage].answer["action"]
        if action=="freeze":
            return (*stages,"prefinal")
        if action!="measure":
            return tuple(stages)
    return tuple(stages)


def _check_next(scope, prior, stage):
    path = _path(scope,prior)
    n = len(prior)
    _need(tuple(prior)==path[:n] and n<len(path) and stage==path[n] and
          scope.max_calls >= len(path), "loop_phase")


def _history(prior):
    return tuple((stage,_llm_json.loads(_llm_json.loads(w.request_json)["messages"][1][1]),w.answer)
                 for stage,w in prior.items() if stage=="search" or stage in _DECISIONS)


def _research_packet(binding, stage, payload, schema, previous, remaining):
    from harness.native_loop_packets import verify_native_loop_packet
    _need(verify_native_loop_packet(stage,payload,schema,binding,remaining_calls=remaining,
                                    previous=previous) is True, "loop_packet")
    return _research_context(binding.scope,stage,payload,schema)


class _LoopSession(eq._NativeMailboxSession):
    _native_loop_owner = True
    _wire_fields, _replay_wire, _bind_wires = staticmethod(_fields), staticmethod(_replay), staticmethod(_bind)

    def _init_loop(self,family,mailbox,scope,pin,source,docs,accepted_goal,research_mode,cancelled):
        start = monotonic()
        cls = DotEquivalenceLoopTransport if family==_EQ else DotBundleLoopTransport
        _need(type(self) is cls and not hasattr(self,"_owner") and _family(scope)==family and
              (cancelled is None or callable(cancelled)), "settings")
        self._doc = _document(scope,pin,source,*docs,accepted_goal=accepted_goal,research_mode=research_mode)
        self._last_capture, self._capture_lock = None, Lock()
        self._start_session(mailbox,source,pin,scope,start,cancelled)

    def _is_native_dispatch(self, context, settlement):
        # A second attempt to exchange with the same in-flight context and
        # settlement cannot publish another mailbox request on one budget debit.
        with self._capture_lock:
            if self._last_capture is settlement or not super()._is_native_dispatch(context,settlement):
                return False
            self._last_capture = settlement
            return True

    def _guard(self):
        cls = DotEquivalenceLoopTransport if _family(self.scope)==_EQ else DotBundleLoopTransport
        _need(type(self) is cls and getattr(self,"_owner",None) is self and self._pid==os.getpid(), "session_owner")

    @property
    def _stages(self):
        return _path(self.scope,{k:v[0] for k,v in self._turns.items()})

    def _expected_context(self, stage, context):
        prior = {k:self.stage_evidence(k) for k in self._turns}
        _check_next(self.scope,prior,stage)
        if stage in self._planning_stages or stage in ("consultation","ontology"):
            return _planning_context(self._doc,stage,prior,self._binding)
        _need(type(context) is RoleContext, "app_context")
        payload,schema = _llm_json.loads(context.messages[1][1]),_llm_json.loads(context.schema_json)
        return _research_packet(self._binding,stage,payload,schema,_history(prior),self.remaining_calls)

    def research_turn(self, stage, *, payload, schema):
        with self._lock:
            _need(stage in ("search",*_DECISIONS,"prefinal"), "loop_phase")
            self.require_verified_binding(self._binding.binding_sha256 if self._binding else None)
            try:
                raw = json_bytes([payload,schema])
                _need(len(raw)<=1_000_000, "request_bounds")
                packet,template = _llm_json.loads(raw)
                ctx = _research_context(self.scope,stage,packet,template)
                turn = self._dispatch(stage,ctx)
            except eq.EquivalenceRelayError:
                raise
            except (ValueError,TypeError,KeyError,AttributeError,RecursionError,OverflowError):
                raise eq.EquivalenceRelayError("loop_packet") from None
            # evaluate_final is not a grant. The controller still needs this
            # live binding to request its one permit; no further phase exists.
            if turn.answer["action"] in ("defer","report"):
                self._terminal = True
            return turn


class DotEquivalenceLoopTransport(_LoopSession):
    _planning_stages = ("outer","inner")
    _provider, _scope_name = "dot-equivalence-native-loop-mailbox", "equivalence_native_loop_research_only"
    _turn_type, _binding_type = NativeEquivalenceLoopTurn, EquivalenceLoopBinding
    _settlement_key = "on_equivalence_loop_settlement"

    def __init__(self,mailbox,*,scope,expected_planning_sha256,source,publisher_descriptor,descriptor,
                 accepted_goal,research_mode,cancelled=None):
        self._init_loop(_EQ,mailbox,scope,expected_planning_sha256,source,(publisher_descriptor,descriptor),
                        accepted_goal,research_mode,cancelled)


class DotBundleLoopTransport(_LoopSession):
    _planning_stages = ("join","outer","inner")
    _provider, _scope_name = "dot-bundle-native-loop-mailbox", "bundle_native_loop_research_only"
    _turn_type, _binding_type = NativeBundleLoopTurn, BundleLoopBinding
    _settlement_key = "on_bundle_loop_settlement"
    metadata = property(lambda self:self._doc.metadata)
    publisher_descriptor = property(lambda self:self._binding.publisher_descriptor if self._binding else None)
    descriptor = property(lambda self:self._binding.descriptor if self._binding else None)

    def __init__(self,mailbox,*,scope,expected_planning_sha256,source,metadata,accepted_goal,research_mode,cancelled=None):
        self._init_loop(_BU,mailbox,scope,expected_planning_sha256,source,(metadata,),
                        accepted_goal,research_mode,cancelled)


def replay_loop_trace(binding, ordered_pairs):
    """Verify a bounded ordered prefix of original settlements, without live
    authority. Caller separately binds measured observations to evaluator and
    artifact receipts; this is not a scorer or proof of their provenance."""
    try:
        return _replay_trace(binding,ordered_pairs)
    except (ValueError,KeyError,TypeError,AttributeError,IndexError,RecursionError,OverflowError):
        raise eq.EquivalenceRelayError("loop_trace") from None


def _replay_trace(binding,ordered_pairs):
    _need(type(binding) in (EquivalenceLoopBinding,BundleLoopBinding) and
          type(ordered_pairs) in (tuple,list) and len(ordered_pairs)<=binding.scope.max_calls, "loop_trace")
    scope, prior, answers, inputs, seen, parent = binding.scope, {}, {}, {}, set(), None
    turn_type = NativeEquivalenceLoopTurn if type(binding) is EquivalenceLoopBinding else NativeBundleLoopTurn
    for stage,w in ordered_pairs:
        _need(type(w) is turn_type and type(w.request_json) is bytes and
              0<len(w.request_json)<=2_000_000, "loop_trace")
        _check_next(scope,prior,stage)
        if stage in _planning_stages(scope) or stage in ("consultation","ontology"):
            ctx = _planning_context(binding._doc,stage,prior,binding)
            if stage in _planning_stages(scope):
                _need(getattr(binding, stage+"_wire")==w, "binding")
        else:
            from harness.native_loop_packets import native_loop_schema
            p = _llm_json.loads(_llm_json.loads(w.request_json)["messages"][1][1])
            remaining = scope.max_calls-len(prior)
            schema = native_loop_schema(stage,p,binding,remaining_calls=remaining)
            ctx = _research_packet(binding,stage,p,schema,_history(prior),remaining)
            inputs[stage] = p
        answers[stage] = _replay(w,scope,ctx,stage,parent)
        rid = _llm_json.loads(w.request_json)["request_id"]
        _need(rid not in seen, "loop_trace")
        seen.add(rid)
        prior[stage], parent = w,w.evidence_sha256
        if stage=="inner":
            _need(_bind(binding._doc,*prior.values())==binding, "binding")
    return answers,inputs


def replay_loop_turn(binding,stage,turn,previous_turns):
    """Convenience verifier; each supplied predecessor is replayed, not trusted."""
    _need(type(previous_turns) in (tuple,list), "loop_trace")
    return replay_loop_trace(binding, [*previous_turns,(stage,turn)])[0][stage]
