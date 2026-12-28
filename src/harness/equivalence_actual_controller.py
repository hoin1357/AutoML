"""Native app-owned exact-tuple study: no host ranking, fallback or held row access.

The live relay owns all seven original transmissions. The original evaluator owns
its Search projection, both one-shot scores and durable phase transitions. The
numeric subprocesses receive Search only. Capability objects are nonportable;
a matching digest, copied fixture binding, or serialized request is not a grant.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import multiprocessing
from os import getpid
import re
from threading import Lock
from uuid import uuid4

from . import _llm_json
from . import equivalence_fixture_worker as numeric
from ._artifact_io import json_bytes, sha256
from .model_lab import declarative_equivalence_actual_frozen as frozen
from .model_lab.declarative_equivalence_plan import describe_equivalence_feature_scope
from .model_lab.declarative_equivalence_search_view import build_equivalence_search_profile
from .model_lab.declarative_limits import MAX_ROWS


def _need(ok, reason="scope"):
    if not ok:
        raise ValueError("equivalence_actual_controller_"+reason)


def _int(v, low, high):
    return type(v) is int and low <= v <= high


def _obj(props):
    return dict(type="object",properties=props,required=list(props),additionalProperties=False)


def _search_schema(task):
    schema = numeric._schema(task, numeric_only=True)
    measure, stop = schema["oneOf"]
    measure["properties"]["confirmation_policy"] = _obj(dict(
        direction={"enum":["minimize","maximize"]},pass_rule={"const":"gain_at_least"},
        minimum_gain={"type":"number","minimum":0}))
    stop["properties"]["confirmation_policy"] = {"type":"null"}
    for branch in (measure,stop):
        branch["required"].append("confirmation_policy")
    return schema


def _decision_schema(stage, cid):
    accept = "freeze" if stage=="freeze" else "evaluate_final"
    return {"oneOf":[_obj(dict(action={"const":accept},candidate_id={"const":cid})),
                     _obj(dict(action={"enum":["hold","report"]},candidate_id={"type":"null"}))]}


def _profile(binding, view, projection):
    # Reuse only the verified Search aggregation primitive. Select every
    # outbound field explicitly; do not forward fixture flags or schema tags.
    p = build_equivalence_search_profile(publisher_descriptor=binding.publisher_descriptor,
        descriptor=binding.descriptor,plan=binding.outer_plan,search_view=view,
        source_binding_sha256=binding.source_binding_sha256,expected_descriptor_sha256=binding.descriptor.descriptor_sha256,
        expected_plan_sha256=binding.outer_plan.plan_sha256,expected_inner_plan_sha256=binding.inner_plan.plan_sha256,
        expected_projection_sha256=projection)
    return {k:p[k] for k in ("task","target_col","row_count","approved_inputs","split_claim","population")}


def _search_payload(profile, nfold):
    return {"search_profile":profile,"fold_count":nfold,"comparison":"equal_weight_mean_of_exact_group_folds",
            "capability":"one_explicit_numeric_candidate_and_selected_target_baseline",
            "constraint":"unseen_full_tuples_not_entity_or_encoded_vector_independence"}


def _decision_payload(stage, candidate_id, names, scores, policy):
    key = "search" if stage=="freeze" else "confirmation"
    return dict(candidate_id=candidate_id,**names,**{key:scores},confirmation_policy=policy)


def verify_equivalence_research_packet(stage,payload,schema,binding):
    """Called BEFORE relay writes a request. Strict safe projections, no free prose.

    This is wire-shape validation, not measurement authentication: the controller
    additionally regenerates the exact submitted payload from original results.
    """
    plan = binding.outer_plan
    _need(type(payload) is dict and type(schema) is dict, "packet")
    task = plan.task
    if stage=="search":
        p = payload.get("search_profile")
        _need(type(p) is dict and set(p)=={"task","target_col","row_count","approved_inputs","split_claim","population"}
              and p["task"]==task and p["target_col"]==plan.target_col
              and p["split_claim"]=="unseen_full_predictor_tuples_only" and p["population"]=="search_only"
              and _int(p["row_count"],1,MAX_ROWS) and type(p["approved_inputs"]) is list
              and len(p["approved_inputs"])==len(plan.tuple_cols),"packet")
        column = {c.name:c.data_type for c in binding.publisher_descriptor.columns}
        for item,name in zip(p["approved_inputs"],plan.tuple_cols,strict=True):
            _need(type(item) is dict and set(item)=={"name","documented_type","empty_string_rows","distinct_nonempty_strings"}
                  and item["name"]==name and item["documented_type"]==column[name]
                  and _int(item["empty_string_rows"],0,p["row_count"])
                  and _int(item["distinct_nonempty_strings"],0,p["row_count"]-item["empty_string_rows"]),"packet")
        expected = _search_payload(p,binding.inner_plan.n_splits)
        template = _search_schema(task)
    else:
        _need(stage in ("freeze","prefinal"),"stage")
        key = "search" if stage=="freeze" else "confirmation"
        _need(set(payload)=={"candidate_id","rule_id","metric_id","estimator_id","training_objective","confirmation_policy",key}
              and type(payload["candidate_id"]) is str and re.fullmatch("[0-9a-f]{32}",payload["candidate_id"])
              and payload["estimator_id"] in numeric._IDS and payload["rule_id"] in numeric.dev.baseline_rule_ids(task)
              and payload["training_objective"] in numeric.dev.training_objectives(task,payload["estimator_id"])
              and payload["metric_id"] in numeric.dev._SUPPORTED_METRICS[task],"packet")
        frozen.check_policy(payload["confirmation_policy"],payload["metric_id"])
        scores = payload[key]
        keys = (("baseline_mean_score","candidate_mean_score") if stage=="freeze" else ("baseline_score","candidate_score"))
        _need(type(scores) is dict and set(scores)==(set(keys)|({"fold_count","search_rows"} if stage=="freeze" else {"row_count"}))
              and all(type(scores[k]) in (int,float) and math.isfinite(scores[k]) for k in keys)
              and (_int(scores["search_rows"],1,MAX_ROWS) and type(scores["fold_count"]) is int
                   and scores["fold_count"]==binding.inner_plan.n_splits if stage=="freeze"
                   else _int(scores["row_count"],1,MAX_ROWS)), "packet")
        expected,template = payload,_decision_schema(stage,payload["candidate_id"])
    _need(json_bytes(schema)==json_bytes(template) and json_bytes(payload)==json_bytes(expected),"packet")
    return True


def _accept(answer, stage, cid):
    _need(type(answer) is dict and set(answer)=={"action","candidate_id"},"decision")
    if answer["action"] in ("report","hold"):
        _need(answer["candidate_id"] is None,"decision")
    else:
        _need(answer["action"]==("freeze" if stage=="freeze" else "evaluate_final") and answer["candidate_id"]==cid,"decision")
    return answer["action"]


def _held(value, stage, metric):
    _need(value.phase==stage and value.metric==metric and _int(value.rows,1,MAX_ROWS)
          and all(type(s) is float and math.isfinite(s) for s in (value.model_score,value.baseline_score)),"measurement")
    return dict(row_count=value.rows,candidate_score=value.model_score,baseline_score=value.baseline_score)


def _eligible(policy, score):
    gain = score["candidate_score"]-score["baseline_score"]
    if policy["direction"]=="minimize":
        gain=-gain
    return math.isfinite(gain) and gain>=policy["minimum_gain"]


def _fit_child(pipe,args,*,bundle=False):
    try:
        from .model_lab.app_evaluator_process import _harden_child
        _harden_child()
        if bundle:
            from .model_lab import declarative_bundle_actual_frozen as codec
        else:
            codec=frozen
        pipe.send_bytes(codec.fit_actual_frozen(**args))
    except Exception:
        pipe.send_bytes(b"")
    finally:
        pipe.close()


def _fit(relay, *, bundle=False, **args):
    ctx=multiprocessing.get_context("spawn")
    r,w=ctx.Pipe(False)
    proc=ctx.Process(target=_fit_child,args=(w,args),kwargs={"bundle":bundle},daemon=True)
    try:
        relay.check_live()
        proc.start()
        w.close()
        while not r.poll(min(.05,relay.remaining_seconds)):
            relay.check_live()
            _need(proc.is_alive() or r.poll(0),"fit_failed")
        blob=r.recv_bytes(frozen.MAX_ARTIFACT_BYTES)
        relay.check_live()
        _need(bool(blob),"fit_failed")
        return blob
    except (EOFError,OSError,RuntimeError):
        raise ValueError("equivalence_actual_controller_fit_failed") from None
    finally:
        r.close()
        w.close()
        if proc.pid is not None:
            proc.join(.05)
            if proc.is_alive():
                proc.kill()
                proc.join()
            proc.close()


@dataclass(frozen=True, slots=True, repr=False)
class ActualEquivalenceResult:
    _summary: bytes
    artifact: bytes | None = None
    artifact_sha256: str | None = None
    final_receipt: object = None

    def public_summary(self):
        return _llm_json.loads(self._summary)


class _NativeNumericStudy:
    """Execution policy common to exact-tuple Search views of trusted native intakes.

    Concrete controllers must authenticate all live owners before initializing;
    evaluator interfaces check the exact concrete controller type, never the base.
    """
    _codec=frozen
    _namespace="equivalence"
    _bundle=False
    _result_type=ActualEquivalenceResult

    def _validate_features(self, b, spec, view):
        describe_equivalence_feature_scope(b.outer_plan,spec.features,expected_plan_sha256=view.outer_plan_sha256)

    def _deferral(self):
        from .broker.dot_equivalence_transport import EquivalenceDeferred
        return EquivalenceDeferred

    def _init_state(self,relay,evaluator,binding,release,on_stage):
        _need(not hasattr(self,"_owner"),"already_initialized")
        self._relay,self._evaluator,self._release,self._binding=relay,evaluator,release,binding
        self._commit=evaluator.verify_returned_release(release)
        self._turns,self._payloads={},{}
        self._lock,self._spent,self._armed=Lock(),False,None
        self._confirmation,self._on_stage=None,on_stage
        self._owner,self._pid=self,getpid()

    @property
    def relay(self):
        return self._relay

    def __reduce_ex__(self,protocol):
        raise TypeError("equivalence_actual_controller_nonportable")

    def _guard(self):
        _need(self._owner is self and self._pid==getpid() and self._evaluator.authority is self._relay
              and self._evaluator.binding is self._binding,"owner")
        self._relay.check_live()

    def _emit(self,stage):
        self._guard()
        if self._on_stage is not None:
            self._on_stage(stage)
        self._guard()

    def _turn(self,stage,payload,schema):
        verify_equivalence_research_packet(stage,payload,schema,self._binding)
        _need(stage not in self._turns,"spent")
        self._payloads[stage]=json_bytes(payload),json_bytes(schema)
        turn=self._relay.research_turn(stage,payload=payload,schema=schema)
        self._turns[stage]=turn
        return self._verify_turn(stage,payload,schema).answer

    def _verify_turn(self,stage,payload,schema):
        t=self._turns[stage]
        _need(self._relay.turn_evidence(t,stage) is t and self._payloads[stage]==(json_bytes(payload),json_bytes(schema)),
              "transcript")
        req=_llm_json.loads(t.request_json)
        _need(_llm_json.loads(req["messages"][-1][1])==payload and _llm_json.loads(req["schema_json"])==schema,
              "transcript")
        return t

    def _source(self):
        b,e=self._binding,self._evaluator
        _need(self._relay.require_verified_binding(b.binding_sha256) is b and
              e.verify_returned_release(self._release)==self._commit,"scope")
        r=self._release.source_receipt
        return dict(binding_sha256=b.binding_sha256,source_receipt_sha256=r.receipt_sha256,
            normalized_body_sha256=self._commit.body_sha256,nested_receipt_sha256=self._commit.nested_receipt_sha256,
            source_binding_sha256=b.source_binding_sha256,descriptor_sha256=b.descriptor.descriptor_sha256,
            outer_plan_sha256=b.outer_plan.plan_sha256,inner_plan_sha256=b.inner_plan.plan_sha256,
            outer_role_evidence_sha256=b.outer_role_evidence_sha256,inner_role_evidence_sha256=b.inner_role_evidence_sha256,
            outer_derivation_sha256=self._commit.outer_derivation_sha256,search_sha256=self._release.search_view.search_sha256,
            search_projection_sha256=self._commit.search_projection_sha256,
            consultation_sha256=self._relay.turn_evidence(self._turns["consultation"],"consultation").evidence_sha256,
            ontology_sha256=self._relay.turn_evidence(self._turns["ontology"],"ontology").evidence_sha256)

    def _measurement(self):
        packet=_search_payload(self._profile,self._binding.inner_plan.n_splits)
        turn=self._verify_turn("search",packet,_search_schema(self._binding.outer_plan.task))
        answer=dict(turn.answer)
        _need(json_bytes(answer.pop("confirmation_policy"))==self._policy and json_bytes(answer)==self._choice,"choice")
        return sha256(json_bytes(dict(kind=self._namespace+"-paired-search-measurement.v1",source=self._source(),
            engine=self._engine,turn=turn.evidence_sha256,comparison=sha256(self._scores),
            choice=sha256(self._choice),policy=sha256(self._policy),candidate_id=self._cid)))

    def _decision(self,stage):
        if stage=="freeze":
            scores=_llm_json.loads(self._scores)
        else:
            self._evaluator.verify_measurement(self._confirmation)
            scores=_held(self._confirmation,"confirmation",self._names["metric_id"])
            _need(self._confirmation.artifact_sha256==self._artifact_pin,"confirmation")
        packet=_decision_payload(stage,self._cid,self._names,scores,_llm_json.loads(self._policy))
        turn=self._verify_turn(stage,packet,_decision_schema(stage,self._cid))
        action=_accept(turn.answer,stage,self._cid)
        expected="freeze" if stage=="freeze" else "evaluate_final"
        _need(action==expected,"unapproved")
        chain=dict(kind=self._namespace+"-decision.v1",stage=stage,measurement=self._measurement_pin,
                   candidate_id=self._cid,turn=turn.evidence_sha256,action=action)
        if stage=="prefinal":
            chain.update(freeze=self._freeze_pin,artifact=self._artifact_pin,confirmation=self._confirmation.receipt_sha256)
            _need(_eligible(_llm_json.loads(self._policy),scores),"confirmation_gate")
        return sha256(json_bytes(chain))

    def verify_live(self,phase,*,evaluator_session,release):
        """Live nonportable grant verified synchronously by the original evaluator."""
        self._guard()
        _need(self._spent and phase in ("confirmation","final") and self._armed==phase
              and evaluator_session is self._evaluator and release is self._release,"unarmed")
        _need(self._measurement()==self._measurement_pin and self._decision("freeze")==self._freeze_pin
              and sha256(self._artifact)==self._artifact_pin,"chain")
        manifest=self._codec.read_actual_frozen_manifest(self._artifact,self._artifact_pin)
        _need(all(manifest[k]==v for k,v in self._pins().items()) and manifest["confirmation_policy"]==_llm_json.loads(self._policy),
              "artifact")
        decision=self._freeze_pin
        previous=None
        if phase=="final":
            decision=self._decision("prefinal")
            previous=self._confirmation.receipt_sha256
            _need(decision==self._final_pin,"chain")
        grant=dict(phase=phase,metric=self._names["metric_id"],artifact_sha256=self._artifact_pin,
              search_projection_sha256=self._commit.search_projection_sha256,previous_receipt_sha256=previous,
              selection_sha256=self._freeze_pin,measurement_sha256=self._measurement_pin)
        grant["grant_sha256"]=sha256(json_bytes(dict(kind=self._namespace+"-native-score-permit.v1",grant=grant,decision=decision)))
        return grant

    def _pins(self):
        return self._source() | dict(measurement_sha256=self._measurement_pin,selection_sha256=self._freeze_pin,
                                     choice_sha256=sha256(self._choice),engine_sha256=self._engine)

    def _terminal(self,stage,action="hold",**facts):
        return self._result_type(json_bytes(dict(status="reported" if action=="report" else "deferred",
                                                       stage=stage,**facts)))

    def run(self):
        self._guard()
        with self._lock:
            _need(not self._spent,"spent")
            self._spent=True
        try:
            return self._run()
        finally:
            self._armed=None

    def _run(self):
        deferred=self._deferral()
        relay,e,b=self._relay,self._evaluator,self._binding
        for stage,dispatch in (("consultation",relay.consult),("ontology",relay.ontology)):
            self._emit(stage)
            try:
                turn=dispatch()
            except deferred:
                return self._terminal(stage)
            self._turns[stage]=relay.turn_evidence(turn,stage)
        self._emit("search")
        view=self._release.search_view
        self._profile=_profile(b,view,self._commit.search_projection_sha256)
        self._engine=self._codec.engine_sha256()
        policy_answer=self._turn("search",_search_payload(self._profile,len(view.folds)),_search_schema(b.outer_plan.task))
        answer=dict(policy_answer)
        _need("confirmation_policy" in answer,"policy")
        policy=answer.pop("confirmation_policy")
        if answer.get("action")=="defer":
            _need(numeric._choice(answer,self._profile) is None and policy is None,"decision")
            return self._terminal("search")
        scope,spec,obj,rule=frozen.require_numeric(answer,self._profile)
        frozen.check_policy(policy,obj.metric_id)
        self._validate_features(b,spec,view)
        self._policy,self._choice=json_bytes(policy),json_bytes(answer)
        measured=numeric._measure(relay,view,self._commit.search_projection_sha256,scope,spec,obj,rule)
        _need(measured["fold_count"]==len(view.folds) and measured["search_rows"]==self._profile["row_count"],"measurement")
        self._scores,self._cid=json_bytes(measured),uuid4().hex
        names=self._names=dict(metric_id=obj.metric_id,rule_id=rule,estimator_id=spec.estimator_id,training_objective=spec.objective)
        self._measurement_pin=self._measurement()
        facts=dict(**names,search=measured,confirmation_policy=policy)
        self._emit("freeze")
        action=_accept(self._turn("freeze",_decision_payload("freeze",self._cid,names,measured,policy),
                                  _decision_schema("freeze",self._cid)),"freeze",self._cid)
        if action!="freeze":
            return self._terminal("freeze",action,**facts)
        self._freeze_pin=self._decision("freeze")
        self._artifact=_fit(relay,bundle=self._bundle,search_view=view,pins=self._pins(),header=[c.name for c in b.publisher_descriptor.columns],
                            profile=self._profile,measure_choice=self._choice,policy=policy)
        self._artifact_pin=sha256(self._artifact)
        self._emit("confirmation")
        self._armed="confirmation"
        self._confirmation=e.confirm(artifact=self._artifact,permit=self)
        self._armed=None
        e.verify_measurement(self._confirmation)
        c=_held(self._confirmation,"confirmation",obj.metric_id)
        self._emit("prefinal")
        action=_accept(self._turn("prefinal",_decision_payload("prefinal",self._cid,names,c,policy),
                                  _decision_schema("prefinal",self._cid)),"prefinal",self._cid)
        if action!="evaluate_final":
            return self._terminal("prefinal",action,**facts,confirmation=c)
        if not _eligible(policy,c):
            return self._terminal("prefinal","hold",**facts,confirmation=c,reason="confirmation_threshold_not_met")
        self._final_pin=self._decision("prefinal")
        self._emit("final")
        self._armed="final"
        result=e.finalize(artifact=self._artifact,permit=self)
        self._armed=None
        e.verify_measurement(result)
        _need(result.artifact_sha256==self._artifact_pin and result.previous_receipt_sha256==self._confirmation.receipt_sha256,
              "final")
        return self._result_type(json_bytes(dict(status="completed",stage="final",**facts,confirmation=c,
              final=_held(result,"final",obj.metric_id))),self._artifact,self._artifact_pin,result)


class ActualEquivalenceController(_NativeNumericStudy):
    def __init__(self,*,relay,evaluator,binding,release,on_stage=None):
        from .broker.dot_equivalence_transport import DotEquivalenceTransport, EquivalenceBinding
        from .model_lab.app_equivalence_actual_process import ActualEquivalenceEvaluator, ActualEquivalenceSearchRelease
        _need(type(self) is ActualEquivalenceController and not hasattr(self,"_owner")
              and type(relay) is DotEquivalenceTransport and type(evaluator) is ActualEquivalenceEvaluator
              and type(binding) is EquivalenceBinding and type(release) is ActualEquivalenceSearchRelease
              and (on_stage is None or callable(on_stage)) and evaluator.authority is relay
              and evaluator.binding is binding and relay.require_verified_binding(binding.binding_sha256) is binding)
        self._init_state(relay,evaluator,binding,release,on_stage)
