"""App-authored eight-decision static-bundle role protocol. No raw source access.

The original ZIP identity remains pinned through all roles. The join planner
sees reviewed dictionaries; outer and inner planners see only the derived
dictionary, original feature provenance and the preceding explicit choices.
All three planning wires must settle before returning a binding. No fixture
callback, fabricated provider metadata, source capability or claim on replay.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from time import monotonic

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.combined_assessment_authority import _settings
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_bundle_plan import (
    BundleJoinPlan, _LOCATOR, build_bundle_admission_role_context, decode_bundle_admission_proposal,
)
from harness.model_lab.declarative_bundle_native_metadata import (
    BundleNativeMetadata, BundleNumericOrigin, BundleFeatureOrigin, project_bundle_origins,
)
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from harness.model_lab.declarative_equivalence_nested import EquivalenceInnerPlan
from harness.model_lab.declarative_equivalence_plan import EquivalenceDescriptor, EquivalencePlan, validate_equivalence_plan
from harness.source_intake_reservation import ApprovedSource
from .context import RoleContext
from . import dot_equivalence_transport as equiv
from .dot_equivalence_transport import _NativeMailboxSession, _pin, _choice_schema

BundleNativeDeferred = equiv.EquivalenceDeferred
_VERSION = "bundle-native-binding.v1"
_SCOPE = "bundle_native_research_only"

# Instructions for numeric research are the same. Wire schemas, scope, parent
# settlements and evidence hashes are deliberately a different protocol.
_ROLES = {"join":("bundle_join_planner","BundleNativeJoinProposal",
          "Use only the accepted goal and reviewed original member dictionaries. Propose a static join or defer "
          "with plan=null. Keep the original fact population and all its observations. Name the original fact, "
          "one documented fact outcome, each required lookup exactly once, its exact documentary key pair, "
          "N:1 or 1:1 cardinality and reject/keep on misses. Match literal nonblank fields without type inference. "
          "Use distinct explicit aliases. Every approved numeric lookup origin must become one input and no "
          "other lookup field may be promoted. Other eligible attributes can be metadata. No temporal, inferred, "
          "fuzzy, chained or many-to-many join. No raw samples or authorization to retrieve data. "
          "Membership later excludes repeated full predictor tuples, not repeated entities. "
          "Do not infer deployment-time availability or independence from the join.")}
_ROLES.update({k:(role,name.replace("EquivalenceNative","BundleNative"),instruction)
               for k,(role,name,instruction) in equiv._ROLES.items()})


def _need(ok, code):
    if not ok: raise ValueError("bundle_native_"+code)


@dataclass(frozen=True,slots=True,repr=False)
class BundleNativePlanningScope:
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
        _need(all(_pin(v) for v in (self.source_binding_sha256,self.descriptor_sha256,
                self.accepted_goal_sha256,self.approved_scope_sha256)), "scope")
        _settings(self.model,self.effort,self.max_calls,self.max_seconds,self.max_response_bytes)
        _need(self.max_calls>=len(_ROLES) and self.max_response_bytes<=65536,"budget")

    @property
    def planning_sha256(self):
        return canonical_sha256({"kind":"bundle-native-planning.v1",**asdict(self)})


@dataclass(frozen=True,slots=True,repr=False)
class _Document:
    scope: BundleNativePlanningScope
    accepted_goal: str
    research_mode: str
    metadata_json: bytes

    metadata = property(lambda self: BundleNativeMetadata.model_validate(_llm_json.loads(self.metadata_json)))


def _document(scope,pin,source,metadata,goal,mode):
    from harness.studio import assessment_scope_sha256
    _need(type(scope) is BundleNativePlanningScope and type(source) is ApprovedSource and type(metadata) is BundleNativeMetadata
          and type(mode) is str and mode in ("team","guided","legacy") and type(goal) is str and goal==goal.strip(),
          "scope")
    scope = BundleNativePlanningScope(**asdict(scope))
    source.__post_init__()
    # Recheck nested mutable Pydantic documents; subsequently hold only immutable snapshots.
    metadata = BundleNativeMetadata.model_validate(metadata.model_dump(mode="json"))
    _need(_pin(pin) and scope.planning_sha256==pin and source.binding_sha256==scope.source_binding_sha256
          and source.descriptor_sha256==metadata.publisher.descriptor_sha256 and scope.descriptor_sha256==metadata.descriptor_sha256
          and canonical_sha256(goal)==scope.accepted_goal_sha256 and assessment_scope_sha256(goal,mode)==scope.approved_scope_sha256,
          "scope")
    raw = json_bytes(metadata.model_dump(mode="json"))
    _need(len(raw)<=240_000,"metadata_bounds")
    doc = _Document(scope,goal,mode,raw)
    _join_context(doc)  # validate bounded documentary text, origins, goal before creating a live session
    return doc


def _context(stage,payload,schema):
    role,name,instruction = _ROLES[stage]
    return RoleContext((("system",instruction),("user",json_bytes(payload).decode())),role,name,json_bytes(schema).decode())


def _join_context(doc):
    m = doc.metadata
    ctx = build_bundle_admission_role_context(descriptor=m.publisher,accepted_goal=doc.accepted_goal)
    p = _llm_json.loads(ctx.messages[1][1])
    p.update(schema_version="bundle-native-join-context.v1",approved_numeric_origins=[o.model_dump(mode="json") for o in m.numeric_origins])
    return _context("join",p,_llm_json.loads(ctx.schema_json))


@dataclass(frozen=True,slots=True,repr=False)
class _Projection:
    join_plan_json: bytes
    prebody_sha256: str
    flat_json: bytes
    split_descriptor_json: bytes
    feature_lineage: tuple[BundleFeatureOrigin,...]

    join_plan = property(lambda self: BundleJoinPlan.model_validate(_llm_json.loads(self.join_plan_json)))
    publisher_descriptor = property(lambda self: CombinedPublisherDescriptor.model_validate(_llm_json.loads(self.flat_json)))
    descriptor = property(lambda self: EquivalenceDescriptor.model_validate(_llm_json.loads(self.split_descriptor_json)))


def _project(doc,answer):
    m = doc.metadata
    choice = decode_bundle_admission_proposal(answer,m.publisher)
    if choice.action=="defer": raise BundleNativeDeferred()
    plan = choice.plan
    prepared,origins,d = project_bundle_origins(m,plan,doc.scope.source_binding_sha256)
    return _Projection(json_bytes(plan.model_dump(mode="json")),prepared.prebody_sha256,
               json_bytes(prepared.derived_descriptor.model_dump(mode="json")),json_bytes(d.model_dump(mode="json")),origins)


@dataclass(frozen=True,slots=True)
class _FlatPlanDocument:
    """Documentary adapter only; cannot satisfy either native admission authority."""
    accepted_goal: str
    publisher_descriptor: CombinedPublisherDescriptor
    descriptor: EquivalenceDescriptor


def _flat_context(doc,projection,stage,outer=None):
    # Exact tuple engine is intentionally reused for its actual semantics, never by relabeling a wire.
    # Only the *schema and public dictionary builder* are shared, before an actual new app dispatch.
    flat = _FlatPlanDocument(doc.accepted_goal,projection.publisher_descriptor,projection.descriptor)
    c = equiv._plan_context(flat,stage,outer)
    p = _llm_json.loads(c.messages[1][1])
    p.update(fact_member=projection.join_plan.fact_member,documented_observation=flat.publisher_descriptor.observation_description,
        feature_lineage=[asdict(o) for o in projection.feature_lineage],locked_join_target=projection.join_plan.target_col,
        join_plan_sha256=projection.join_plan.plan_sha256,prebody_sha256=projection.prebody_sha256)
    p["documentary_view"]["documented_outcomes"]=[v for v in p["documentary_view"]["documented_outcomes"]
                                                  if v["name"]==p["locked_join_target"]]
    schema = _llm_json.loads(c.schema_json)
    if stage=="outer":
        schema["oneOf"][0]["properties"]["plan"]["properties"]["target_col"]={"const":p["locked_join_target"]}
    return _context(stage,p,schema)


def _outer_choice(doc,projection,answer):
    plan = equiv._selected(answer)
    p = validate_equivalence_plan(publisher_descriptor=projection.publisher_descriptor,descriptor=projection.descriptor,
            plan=plan,source_binding_sha256=doc.scope.source_binding_sha256,expected_descriptor_sha256=projection.descriptor.descriptor_sha256,
            expected_plan_sha256=canonical_sha256(plan))
    _need(p.target_col==projection.join_plan.target_col,"target_changed")
    return p


def _locked_context(doc,binding,stage):
    outer,inner = binding.outer_plan,binding.inner_plan
    payload = _llm_json.loads(_flat_context(doc,binding._projection,"outer").messages[1][1])
    locked = dict(task=outer.task,target_col=outer.target_col,tuple_cols=list(outer.tuple_cols),
                  observation_unit="one_original_fact_record",split_claim=binding.descriptor.scope,
                  join_plan_sha256=binding.join_plan.plan_sha256,outer_plan_sha256=outer.plan_sha256,
                  inner_plan_sha256=inner.plan_sha256,feature_lineage_sha256=canonical_sha256(payload["feature_lineage"]))
    payload.update(locked_scope=locked,outer_plan=outer.model_dump(mode="json"),inner_plan=asdict(inner),
                   join_plan=binding.join_plan.model_dump(mode="json"),
                   scope_limits="No entity, temporal, causal or deployment independence is established.")
    return _context(stage,payload,_choice_schema("scope","confirm",{"const":locked}))


@dataclass(frozen=True,slots=True,repr=False)
class NativeBundleTurn:
    request_json: bytes
    response_json: bytes
    diagnostic_json: bytes

    @property
    def answer(self):
        return _llm_json.loads(_llm_json.loads(self.response_json)["raw_response"])

    @property
    def evidence_sha256(self):
        return canonical_sha256(dict(kind="bundle-native-role-settlement.v1",request=sha256(self.request_json),
                    response=sha256(self.response_json),diagnostic=sha256(self.diagnostic_json)))


def _fields(scope,stage,parent):
    return dict(relay_scope=_SCOPE,native_phase=stage,planning_authority_sha256=scope.planning_sha256,
                parent_role_evidence_sha256=parent)


def _replay(turn,scope,context,stage,parent):
    answer = equiv._replay_native_wire(turn,scope,context,NativeBundleTurn,_fields(scope,stage,parent))
    _need(not _LOCATOR.search(json_bytes(answer).decode()),"response_boundary")
    return answer


@dataclass(frozen=True,slots=True,repr=False)
class BundleNativeBinding:
    _doc: _Document
    _projection: _Projection
    join_wire: NativeBundleTurn
    outer_wire: NativeBundleTurn
    inner_wire: NativeBundleTurn
    outer_plan_json: bytes
    inner_plan_json: bytes

    scope = property(lambda self:self._doc.scope)
    accepted_goal = property(lambda self:self._doc.accepted_goal)
    research_mode = property(lambda self:self._doc.research_mode)
    metadata = property(lambda self:self._doc.metadata)
    bundle_descriptor = property(lambda self:self.metadata.publisher)
    source_binding_sha256 = property(lambda self:self.scope.source_binding_sha256)
    join_role_evidence_sha256 = property(lambda self:self.join_wire.evidence_sha256)
    outer_role_evidence_sha256 = property(lambda self:self.outer_wire.evidence_sha256)
    inner_role_evidence_sha256 = property(lambda self:self.inner_wire.evidence_sha256)
    prebody_sha256 = property(lambda self:self._projection.prebody_sha256)
    feature_lineage = property(lambda self:self._projection.feature_lineage)
    publisher_descriptor = property(lambda self:self._projection.publisher_descriptor)
    descriptor = property(lambda self:self._projection.descriptor)
    join_plan = property(lambda self:self._projection.join_plan)
    outer_plan = property(lambda self:EquivalencePlan.model_validate(_llm_json.loads(self.outer_plan_json)))
    inner_plan = property(lambda self:EquivalenceInnerPlan(**_llm_json.loads(self.inner_plan_json)))

    @property
    def binding_sha256(self):
        return canonical_sha256(dict(kind=_VERSION,planning=self.scope.planning_sha256,
                join=self.join_role_evidence_sha256,outer=self.outer_role_evidence_sha256,inner=self.inner_role_evidence_sha256,
                prebody=self.prebody_sha256,descriptor=self.descriptor.descriptor_sha256,
                feature_lineage=[asdict(v) for v in self.feature_lineage],
                outer_plan=sha256(self.outer_plan_json),inner_plan=sha256(self.inner_plan_json)))

    def to_bytes(self):
        return json_bytes(dict(version=_VERSION,binding_sha256=self.binding_sha256,scope=asdict(self.scope),
                accepted_goal=self.accepted_goal,research_mode=self.research_mode,metadata=_llm_json.loads(self._doc.metadata_json),
                wires=[[x.request_json.decode(),x.response_json.decode(),x.diagnostic_json.decode()]
                       for x in (self.join_wire,self.outer_wire,self.inner_wire)]))


def _bind(doc,join,outer,inner):
    projection = _project(doc,_replay(join,doc.scope,_join_context(doc),"join",None))
    p = _outer_choice(doc,projection,_replay(outer,doc.scope,_flat_context(doc,projection,"outer"),"outer",join.evidence_sha256))
    ip = EquivalenceInnerPlan(**equiv._selected(_replay(inner,doc.scope,_flat_context(doc,projection,"inner",p),"inner",outer.evidence_sha256)))
    _need(len({_llm_json.loads(w.request_json)["request_id"] for w in (join,outer,inner)})==3
          and ip.outer_plan_sha256==p.plan_sha256,"plan_chain")
    return BundleNativeBinding(doc,projection,join,outer,inner,json_bytes(p.model_dump(mode="json")),json_bytes(asdict(ip)))


def load_bundle_native_binding(raw,*,expected_binding_sha256,source):
    """Replay portable evidence; does not issue a session, source or scoring authority."""
    try:
        _need(type(raw) is bytes and 0<len(raw)<=16_000_000 and _pin(expected_binding_sha256),"binding")
        obj = _llm_json.loads(raw)
        _need(obj["version"]==_VERSION and obj["binding_sha256"]==expected_binding_sha256,"binding")
        scope = BundleNativePlanningScope(**obj["scope"])
        doc = _document(scope,scope.planning_sha256,source,BundleNativeMetadata.model_validate(obj["metadata"]),
                        obj["accepted_goal"],obj["research_mode"])
        wires = tuple(NativeBundleTurn(*(v.encode() for v in a)) for a in obj["wires"])
        binding = _bind(doc,*wires)
        _need(binding.binding_sha256==expected_binding_sha256 and binding.to_bytes()==raw,"binding")
        return binding
    except (ValueError,KeyError,TypeError,AttributeError,IndexError,RecursionError,OverflowError):
        raise ValueError("bundle_native_binding_invalid") from None


class DotBundleNativeTransport(_NativeMailboxSession):
    """One nonportable owner, budget and deadline from join through prefinal."""
    _stages, _planning_stages = tuple(_ROLES), ("join","outer","inner")
    _provider, _scope_name = "dot-bundle-native-mailbox", _SCOPE
    _turn_type, _binding_type = NativeBundleTurn, BundleNativeBinding
    _wire_fields, _replay_wire, _bind_wires = staticmethod(_fields), staticmethod(_replay), staticmethod(_bind)
    _research_context = staticmethod(_context)
    _settlement_key = "on_bundle_native_settlement"

    def __init__(self,mailbox,*,scope,expected_planning_sha256,source,metadata,accepted_goal,research_mode,cancelled=None):
        _need(type(self) is DotBundleNativeTransport and not hasattr(self,"_owner") and
              (cancelled is None or callable(cancelled)),"settings")
        start = monotonic()
        self._doc = _document(scope,expected_planning_sha256,source,metadata,accepted_goal,research_mode)
        self._start_session(mailbox,source,expected_planning_sha256,scope,start,cancelled)

    metadata = property(lambda self:self._doc.metadata)
    publisher_descriptor = property(lambda self:self._binding.publisher_descriptor if self._binding else None)
    descriptor = property(lambda self:self._binding.descriptor if self._binding else None)

    def _guard(self):
        _need(type(self) is DotBundleNativeTransport and getattr(self,"_owner",None) is self and self._pid==os.getpid(),"session_owner")

    def _expected_context(self,stage,context):
        if stage=="join": return _join_context(self._doc)
        if stage in ("outer","inner"):
            p = _project(self._doc,self.stage_evidence("join").answer)
            o = _outer_choice(self._doc,p,self.stage_evidence("outer").answer) if stage=="inner" else None
            return _flat_context(self._doc,p,stage,o)
        if stage in ("consultation","ontology"): return _locked_context(self._doc,self._binding,stage)
        from harness.equivalence_actual_controller import verify_equivalence_research_packet
        payload,schema = _llm_json.loads(context.messages[1][1]),_llm_json.loads(context.schema_json)
        _need(type(self._binding) is BundleNativeBinding and
              verify_equivalence_research_packet(stage,payload,schema,self._binding) is True,"research_packet")
        return _context(stage,payload,schema)
