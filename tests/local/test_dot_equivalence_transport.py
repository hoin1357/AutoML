"""Native file-mailbox tests with invented metadata and temporary synthetic responders only."""
from dataclasses import asdict, replace
from threading import Event, Thread

import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes, write_atomic_bytes
from harness.broker import dot_equivalence_transport as eq
from harness.broker.dot_transport import DotAgentMailboxTransport
from test_equivalence_fixture_planning_transport import arrange as synthetic


def arrange(path, *, cancelled=None):
    args, outer, inner = synthetic()
    fields = asdict(args["scope"]) | {"max_calls":7}
    scope = eq.EquivalencePlanningScope(**fields)
    args.update(scope=scope,expected_planning_sha256=scope.planning_sha256)
    return eq.DotEquivalenceTransport(path,**args,cancelled=cancelled), args, outer, inner


class MailboxProbe:
    """Test-only writer. There is no callback seam in the real transport."""
    def __init__(self, path, outer, inner, edit=None):
        self.path,self.plans,self.edit = path,{"outer":outer,"inner":inner},edit
        self.requests,self.error = [],None
        self.stop = Event()
    def __enter__(self):
        self.thread = Thread(target=self.serve,daemon=True)
        self.thread.start()
        return self
    def __exit__(self,*_):
        self.stop.set()
        self.thread.join(2)
        assert not self.thread.is_alive()
        if self.error: raise self.error
    def serve(self):
        seen = set()
        while not self.stop.wait(.005):
            try:
                for f in self.path.glob("*/request.json"):
                    if f in seen: continue
                    seen.add(f)
                    req = _llm_json.loads(f.read_bytes())
                    self.requests.append(req)
                    stage = req["native_phase"]
                    payload = _llm_json.loads(req["messages"][1][1])
                    answer = self.plans[stage] if stage in self.plans else {
                        "action":"confirm","scope":payload["locked_scope"],"reason":"The stated record and target are admissible."}
                    resp = dict(request_id=req["request_id"],request_sha256=req["request_sha256"],
                                raw_response=json_bytes(answer).decode())
                    if self.edit: self.edit(stage,resp)
                    write_atomic_bytes(f.parent/"response.json",json_bytes(resp))
            except Exception as e:
                self.error = e
                return


def test_prebody_paired_plans_role_and_scope_locks(tmp_path):
    f = tmp_path/"mail"
    native,args,a,b = arrange(f)
    with MailboxProbe(f,a,b) as probe:
        deadline = native.deadline_monotonic
        lock = native.run_planning()
        assert lock.outer_plan.model_dump(mode="json")==a["plan"] and asdict(lock.inner_plan)==b["plan"]
        assert eq.load_equivalence_binding(lock.to_bytes(),expected_binding_sha256=lock.binding_sha256,
                                           source=args["source"])==lock
        assert native.require_verified_binding(lock.binding_sha256) is lock
        assert native.calls_consumed==2 and native.remaining_calls==5
        consult,ontology = native.consult(),native.ontology()
        assert native.calls_consumed==4 and native.remaining_calls==3 and native.deadline_monotonic==deadline
    assert all(q["requested_model"]==args["scope"].model and q["requested_effort"]==args["scope"].effort
               for q in probe.requests)
    for i,(stage,w) in enumerate(zip(("outer","inner","consultation","ontology"),(lock.outer_wire,lock.inner_wire,consult,ontology))):
        req,diag = _llm_json.loads(w.request_json),_llm_json.loads(w.diagnostic_json)
        assert req == probe.requests[i] and req["native_phase"]==stage and native.stage_evidence(stage) is w
        assert req["parent_role_evidence_sha256"]==(None if i==0 else previous)
        previous = w.evidence_sha256
        assert not diag["provider_verified"] and not diag["official_action_authorized"]
        assert not diag["source_access_authorized"] and diag["actual_model"] is diag["cost"] is diag["input_tokens"] is None
        assert all(v not in req["agent_message"] for v in (args["source"].locator,args["source"].family,
          args["source"].binding_sha256,args["publisher_descriptor"].observation_description,"synthetic:","fixture"))
    with pytest.raises(eq.EquivalenceRelayError): native.consult()
    with pytest.raises(eq.EquivalenceRelayError): native.run_planning()
    assert native.calls_consumed==4


@pytest.mark.parametrize("fault",["defer","bad_envelope","bad_inner_pin","fraction","unknown_field","locator","duplicate_js"])
def test_no_fallback_on_role_or_transport_errors(tmp_path,fault):
    f = tmp_path/"mail"
    native,args,a,b = arrange(f)
    def edit(stage,resp):
        if stage!="inner": return
        if fault=="bad_envelope": resp["request_sha256"]="1"*64;return
        if fault=="duplicate_js": resp["raw_response"]=resp["raw_response"][:-1]+',"action":"defer"}';return
        val = _llm_json.loads(resp["raw_response"])
        if fault=="defer": val.update(action="defer",plan=None)
        if fault=="bad_inner_pin": val["plan"]["outer_plan_sha256"]="2"*64
        if fault=="fraction": val["plan"]["confirmation_numerator"]=val["plan"]["confirmation_denominator"]
        if fault=="unknown_field": val["token_count"]=37
        if fault=="locator": val["reason"]="Open file:///private/original."
        resp["raw_response"]=json_bytes(val).decode()
    with MailboxProbe(f,a,b,edit) as probe:
        with pytest.raises(eq.EquivalenceDeferred if fault=="defer" else eq.EquivalenceRelayError):
            native.run_planning()
        assert len(probe.requests)==native.calls_consumed==2
    with pytest.raises(eq.EquivalenceRelayError): native.require_verified_binding("a"*64)
    with pytest.raises(eq.EquivalenceRelayError): native.run_planning()


@pytest.mark.parametrize("bad",["request","response","diagnostic","source","pin","turn","changed_original"])
def test_binding_replay_needs_original_three_files_and_scope(tmp_path,bad):
    f = tmp_path/"mail"
    native,args,a,b = arrange(f)
    with MailboxProbe(f,a,b): lock = native.run_planning()
    obj = _llm_json.loads(lock.to_bytes())
    key,source = lock.binding_sha256,args["source"]
    if bad in ("request","response","diagnostic"):
        obj["wires"][0][("request","response","diagnostic").index(bad)] += " "
    if bad=="source": source=replace(source,edition="synthetic:another")
    if bad=="pin": key="0"*64
    if bad=="turn": obj["wires"].reverse()
    if bad=="changed_original":
        rid=_llm_json.loads(lock.inner_wire.request_json)["request_id"]
        path=f/rid/"response.json"
        write_atomic_bytes(path,path.read_bytes()+b" ")
        with pytest.raises(eq.EquivalenceRelayError): native.require_verified_binding(key)
    else:
        with pytest.raises(eq.EquivalenceRelayError):
            eq.load_equivalence_binding(json_bytes(obj),expected_binding_sha256=key,source=source)


def test_budget_cancel_deadline_no_replay_or_impersonation(tmp_path,monkeypatch):
    f=tmp_path/"mail"
    flag=Event()
    native,args,a,b=arrange(f,cancelled=flag.is_set)
    with pytest.raises(eq.EquivalenceRelayError): replace(args["scope"],max_calls=6)
    with pytest.raises(FileExistsError): eq.DotEquivalenceTransport(f,**args)
    with pytest.raises(eq.EquivalenceRelayError): native.consult()
    ctx=eq._plan_context(native._doc,"outer")
    ordinary=DotAgentMailboxTransport(tmp_path/"other",model="invented",reasoning_effort="high",dev_only=True)
    assert ordinary._exchange(ctx,timeout=.01,max_response_bytes=1024,dev_action=True).status=="unsupported"
    assert not (tmp_path/"other").exists()
    assert DotAgentMailboxTransport._exchange(native,ctx,timeout=.01,max_response_bytes=1024,
                     dev_action=True,on_equivalence_settlement=lambda *x:None).status=="unsupported"
    native2,*_=arrange(tmp_path/"cancelled",cancelled=flag.is_set)
    flag.set()
    with pytest.raises(eq.EquivalenceRelayError,match="cancelled"):native2.run_planning()
    assert not list((tmp_path/"cancelled").iterdir())
    flag.clear()
    with pytest.raises(eq.EquivalenceRelayError,match="cancelled"):native2.run_planning()
    monkeypatch.setattr(eq,"monotonic",lambda:native.deadline_monotonic+1)
    with pytest.raises(eq.EquivalenceRelayError,match="deadline"):native.run_planning()
    assert not list(f.iterdir())


def test_cancel_after_publish_consumes_one_reservation_and_no_late_response(tmp_path):
    flag=Event()
    f=tmp_path/"mail"
    native,args,a,b=arrange(f,cancelled=flag.is_set)
    def edit(stage,resp):
        flag.set()
    with MailboxProbe(f,a,b,edit) as probe:
        with pytest.raises(eq.EquivalenceRelayError,match="cancelled"):native.run_planning()
    assert native.calls_consumed==len(probe.requests)==1
    with pytest.raises(eq.EquivalenceRelayError): native.run_planning()


@pytest.mark.parametrize("last",["evaluate_final","hold","report"])
@pytest.mark.parametrize("objective",["mse","mae"])
def test_exact_seven_phases_and_explicit_stop(tmp_path,last,objective):
    from harness import equivalence_actual_controller as c
    f=tmp_path/"mail"
    relay,args,a,b=arrange(f)
    cid="0"*32
    policy=dict(direction="minimize",pass_rule="gain_at_least",minimum_gain=.125)
    model=dict(estimator_id="linear_regularized",objective=objective,feature_cols=["sensor"],params={},
               preprocessing={"version":c.numeric.TRANSFORM_VERSION,"features":{
                   "sensor":dict(kind="numeric",missing_tokens=[],impute="reject",constant=None)}})
    probe=MailboxProbe(f,a,b)
    probe.plans.update(search=dict(action="measure",metric_id="mae",rule_id="constant_mean",seed=1,
                  experiment=model,confirmation_policy=policy),freeze=dict(action="freeze",candidate_id=cid),
                  prefinal=dict(action=last,candidate_id=cid if last=="evaluate_final" else None))
    with probe:
        binding=relay.run_planning()
        relay.consult(); relay.ontology()
        profile=dict(task="regression",target_col="result",row_count=48,population="search_only",
                     split_claim="unseen_full_predictor_tuples_only",
                     approved_inputs=[dict(name=n,documented_type=t,empty_string_rows=0,distinct_nonempty_strings=4)
                                      for n,t in [("switch","integer"),("sensor","number")]])
        search,schema=c._search_payload(profile,3),c._search_schema("regression")
        with pytest.raises(eq.EquivalenceRelayError):
            relay.research_turn("search",payload=search|{"leaked_extra":"forbidden"},schema=schema)
        with pytest.raises(eq.EquivalenceRelayError):
            relay.research_turn("search",payload=search,schema={"type":"object"})
        assert relay.calls_consumed==4
        measured_choice=relay.research_turn("search",payload=search,schema=schema).answer
        assert measured_choice==probe.plans["search"]
        names=dict(estimator_id=measured_choice["experiment"]["estimator_id"],
                   rule_id=measured_choice["rule_id"],metric_id=measured_choice["metric_id"],
                   training_objective=measured_choice["experiment"]["objective"])
        for stage,scores in (("freeze",dict(baseline_mean_score=2.,candidate_mean_score=1.,search_rows=48,fold_count=3)),
                             ("prefinal",dict(baseline_score=2.,candidate_score=1.,row_count=10))):
            payload=c._decision_payload(stage,cid,names,scores,policy)
            decision_schema=c._decision_schema(stage,cid)
            before=relay.calls_consumed
            # The relay validates the closed wire: a role cannot omit the loss
            # or change it to one unsupported by the registered task.
            missing={k:v for k,v in payload.items() if k!="training_objective"}
            for malformed in (missing,payload|{"training_objective":"logloss"},
                              payload|{"training_objective":None}):
                with pytest.raises(eq.EquivalenceRelayError):
                    relay.research_turn(stage,payload=malformed,schema=decision_schema)
                assert relay.calls_consumed==before==len(probe.requests)
            # Exact identity with the measured choice is additionally checked
            # by the native controller and its committed-publication audit.
            turn=relay.research_turn(stage,payload=payload,schema=decision_schema)
            assert relay.turn_evidence(turn,stage) is turn and turn.answer==probe.plans[stage]
        assert [x["native_phase"] for x in probe.requests]==list(eq._ROLES)
        assert relay.calls_consumed==7 and relay.remaining_calls==0
        with pytest.raises(eq.EquivalenceRelayError):
            relay.research_turn("prefinal",payload=c._decision_payload(stage,cid,names,scores,policy),
                                schema=c._decision_schema(stage,cid))
        assert relay.run_spec()["usage_accounting"]=="unknown"
