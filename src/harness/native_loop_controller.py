"""Role-owned, ordered Search trials. The host never ranks or chooses a winner.

Only an original v2 controller holding the original relay, evaluator and Search
release can briefly arm a score. A fresh frozen pair is fitted on Search alone.
"""
import multiprocessing
from . import _llm_json
from ._artifact_io import json_bytes,sha256
from . import equivalence_actual_controller as common
from . import native_loop_packets as packets
from .native_loop_trials import NativeLoopTrials
from .model_lab import app_native_loop_process as evaluator
from .model_lab import declarative_native_loop_frozen as codec
from .broker import dot_native_loop_transport as transport

def _need(x):
    if not x: raise ValueError("native_loop_controller_scope")


def source_pins(b,r,turns,bundle):
    c=evaluator.flat._commit(r)
    pins=dict(binding_sha256=b.binding_sha256,source_receipt_sha256=r.receipt_sha256,
        normalized_body_sha256=c.body_sha256,nested_receipt_sha256=c.nested_receipt_sha256,
        source_binding_sha256=b.source_binding_sha256,descriptor_sha256=b.descriptor.descriptor_sha256,
        outer_plan_sha256=b.outer_plan.plan_sha256,inner_plan_sha256=b.inner_plan.plan_sha256,
        outer_role_evidence_sha256=b.outer_role_evidence_sha256,inner_role_evidence_sha256=b.inner_role_evidence_sha256,
        outer_derivation_sha256=c.outer_derivation_sha256,search_sha256=r.search_sha256,
        search_projection_sha256=c.search_projection_sha256,
        consultation_sha256=turns["consultation"].evidence_sha256,ontology_sha256=turns["ontology"].evidence_sha256)
    return pins | (evaluator.relational._bundle_pins(b,r) if bundle else {})


def _measurement(chain,cid,choice,scores):
    return sha256(json_bytes(dict(kind="native-loop-selection-measurement.v2",trial_chain=chain,candidate_id=cid,
                                  choice=sha256(json_bytes(choice)),comparison=scores)))


def _decision(stage,cid,turn,measured,**extra):
    return sha256(json_bytes(dict(kind="native-loop-role-decision.v2",stage=stage,candidate_id=cid,
                original_turn=turn.evidence_sha256,measurement=measured,**extra)))


def _grant(phase,metric,artifact,projection,previous,selection,measured,decision):
    g=dict(phase=phase,metric=metric,artifact_sha256=artifact,search_projection_sha256=projection,
           previous_receipt_sha256=previous,selection_sha256=selection,measurement_sha256=measured)
    return g | {"grant_sha256":sha256(json_bytes(dict(kind="native-loop-score-permit.v2",grant=g,decision=decision)))}


def _fit_child(w,bundle,args):
    from .model_lab.app_evaluator_process import _harden_child
    try:
        _harden_child()
        w.send_bytes(codec.fit_actual_frozen(**args,bundle=bundle))
    except Exception:
        w.send_bytes(b"")
    finally: w.close()


def _fit(relay,bundle,**args):
    ctx=multiprocessing.get_context("spawn")
    r,w=ctx.Pipe(False)
    p=ctx.Process(target=_fit_child,args=(w,bundle,args),daemon=True)
    try:
        relay.check_live(); p.start(); w.close()
        while not r.poll(min(.05,relay.remaining_seconds)):
            relay.check_live()
            _need(p.is_alive() or r.poll(0))
        raw=r.recv_bytes(codec.MAX_ARTIFACT_BYTES)
        relay.check_live(); _need(raw)
        return raw
    finally:
        r.close();w.close()
        if p.pid is not None:
            p.join(.05)
            if p.is_alive(): p.kill(); p.join()
            p.close()


class _LoopController(common._NativeNumericStudy):
    def __init__(self,*,relay,evaluator:object,binding,release,on_stage=None):
        bundle=type(self) is ActualBundleLoopController
        _need(type(self) in (ActualBundleLoopController,ActualEquivalenceLoopController) and not hasattr(self,"_owner")
              and type(relay) is (transport.DotBundleLoopTransport if bundle else transport.DotEquivalenceLoopTransport)
              and type(evaluator) is self._evaluator_type and type(release) is evaluator._release_type
              and type(binding) is (transport.BundleLoopBinding if bundle else transport.EquivalenceLoopBinding)
              and (on_stage is None or callable(on_stage)) and evaluator.authority is relay
              and evaluator.binding is binding and relay.require_verified_binding(binding.binding_sha256) is binding)
        self._init_state(relay,evaluator,binding,release,on_stage)

    def _ask(self,stage,packet):
        self._emit(stage)
        p,s=packet
        _need(stage not in self._turns)
        self._payloads[stage]=json_bytes(p),json_bytes(s)
        self._turns[stage]=self._relay.research_turn(stage,payload=p,schema=s)
        return self._verify_turn(stage,p,s)

    def _verify_scope(self):
        self._guard()
        _need(self._evaluator.verify_returned_release(self._release)==self._commit
              and self._relay.require_verified_binding(self._binding.binding_sha256) is self._binding)
        for stage,t in self._turns.items():
            _need(self._relay.turn_evidence(t,stage) is t)
        return source_pins(self._binding,self._release.source_receipt,self._turns,self._bundle)

    def _check_selected(self):
        src=self._verify_scope()
        book=self._book
        _need(self._turns[self._freeze_stage].answer==dict(action="freeze",candidate_id=self._cid))
        # Match each original proposal to the immutable measurement journal and
        # to the exact history presented at the named role-selected freeze.
        for stage,role,answer,_ in book.entries:
            t=self._turns[stage]
            _need(t.evidence_sha256==role and json_bytes(t.answer)==json_bytes(answer))
        payload=_llm_json.loads(self._payloads[self._freeze_stage][0])
        req=_llm_json.loads(self._turns[self._freeze_stage].request_json)
        _need(_llm_json.loads(req["messages"][-1][1])==payload and json_bytes(payload["history"])==json_bytes(book.history)
              and json_bytes(payload["comparison_lock"])==json_bytes(book.lock))
        ch,names,scores=book.select(self._cid)
        _need(json_bytes(ch)==self._choice and json_bytes(scores)==self._scores and names==self._names)
        chain=book.chain_sha256(src,self._engine)
        measured=_measurement(chain,self._cid,ch,scores)
        select=_decision(self._freeze_stage,self._cid,self._turns[self._freeze_stage],measured)
        return src|dict(trial_chain_sha256=chain,measurement_sha256=measured,selection_sha256=select,
                        engine_sha256=self._engine,choice_sha256=sha256(self._choice))

    def verify_live(self,phase,*,evaluator_session,release):
        _need(phase in ("confirmation","final") and self._spent and self._armed==phase and
              evaluator_session is self._evaluator and release is self._release)
        pins=self._check_selected()
        manifest=codec.read_actual_frozen_manifest(self._artifact,self._artifact_pin,bundle=self._bundle)
        _need(all(manifest[k]==v for k,v in pins.items()) and all(manifest[k]==v for k,v in self._names.items())
              and manifest["confirmation_policy"]==self._book.lock["confirmation_policy"])
        previous=None
        measured,selection=pins["measurement_sha256"],pins["selection_sha256"]
        decision=selection
        if phase=="final":
            conf=self._evaluator.verify_measurement(self._confirmation)
            c=common._held(conf,"confirmation",self._names["metric_id"])
            p,s=packets.prefinal_packet(self._cid,self._names,c,self._book.lock["confirmation_policy"])
            turn=self._verify_turn("prefinal",p,s)
            _need(turn.answer==dict(action="evaluate_final",candidate_id=self._cid) and conf.artifact_sha256==self._artifact_pin
                  and conf.selection_sha256==selection and conf.measurement_sha256==measured
                  and common._eligible(self._book.lock["confirmation_policy"],c))
            previous=conf.receipt_sha256
            decision=_decision("prefinal",self._cid,turn,measured,selection=selection,artifact=self._artifact_pin,confirmation=previous)
        return _grant(phase,self._names["metric_id"],self._artifact_pin,self._commit.search_projection_sha256,
                      previous,selection,measured,decision)

    def _end(self,stage,action):
        if action=="report":
            from .native_loop_audit import commit_native_loop_development_report
            saved=commit_native_loop_development_report(self,stage)
            return self._result_type(json_bytes(dict(status="reported",stage=stage,action="report_dev_results",
                                candidates=saved["candidates"],candidate_id=saved["candidate_id"])))
        return self._terminal(stage)

    def _run(self):
        from .broker.dot_equivalence_transport import EquivalenceDeferred
        relay,e,b=self._relay,self._evaluator,self._binding
        for stage,fn in (("consultation",relay.consult),("ontology",relay.ontology)):
            self._emit(stage)
            try: self._turns[stage]=relay.turn_evidence(fn(),stage)
            except EquivalenceDeferred: return self._terminal(stage)
        v=self._release.search_view
        profile=common._profile(b,v,self._commit.search_projection_sha256)
        self._engine=codec.engine_sha256()
        book=self._book=NativeLoopTrials(profile=profile,binding=b,view=v,projection_sha256=self._commit.search_projection_sha256,relay=relay)
        stage="search"; turn=self._ask(stage,packets.search_packet(profile,len(v.folds)))
        while turn.answer.get("action")=="measure":
            book.record(stage,turn.answer,turn.evidence_sha256)
            stage="decision_"+str(len(book.history))
            turn=self._ask(stage,packets.decision_packet(profile,len(v.folds),book.lock,book.history,
                                                         remaining_calls=relay.remaining_calls))
        if turn.answer["action"] in ("defer","report"): return self._end(stage,turn.answer["action"])
        _need(turn.answer["action"]=="freeze")
        self._cid,self._freeze_stage=turn.answer["candidate_id"],stage
        choice,self._names,scores=book.select(self._cid)
        self._choice,self._scores=json_bytes(choice),json_bytes(scores)
        policy=book.lock["confirmation_policy"]
        self._emit("freeze")
        self._artifact=_fit(relay,self._bundle,search_view=v,pins=self._check_selected(),header=[c.name for c in b.publisher_descriptor.columns],
                            profile=profile,measure_choice=self._choice,policy=policy)
        self._artifact_pin=sha256(self._artifact)
        self._emit("confirmation"); self._armed="confirmation"
        self._confirmation=e.confirm(artifact=self._artifact,permit=self)
        self._armed=None
        c=common._held(e.verify_measurement(self._confirmation),"confirmation",self._names["metric_id"])
        turn=self._ask("prefinal",packets.prefinal_packet(self._cid,self._names,c,policy))
        if turn.answer.get("action") in ("defer","report"): return self._end("prefinal",turn.answer["action"])
        _need(turn.answer==dict(action="evaluate_final",candidate_id=self._cid))
        if not common._eligible(policy,c): return self._terminal("prefinal",reason="confirmation_threshold_not_met")
        self._emit("final"); self._armed="final"
        result=e.finalize(artifact=self._artifact,permit=self)
        self._armed=None
        e.verify_measurement(result)
        _need(result.artifact_sha256==self._artifact_pin and result.previous_receipt_sha256==self._confirmation.receipt_sha256)
        return self._result_type(json_bytes(dict(status="completed",stage="final",candidate_id=self._cid,candidates=book.history,
                 **self._names,search=scores,confirmation_policy=policy,confirmation=c,final=common._held(result,"final",self._names["metric_id"]))),
                 self._artifact,self._artifact_pin,result)


class ActualEquivalenceLoopController(_LoopController):
    _bundle=False
    _evaluator_type=evaluator.ActualEquivalenceLoopEvaluator


class ActualBundleLoopController(_LoopController):
    _bundle=True
    _evaluator_type=evaluator.ActualBundleLoopEvaluator
