"""Invented public dictionaries and bounded role doubles. No external transport or source."""
import copy
from dataclasses import asdict, replace
import pickle
from threading import Event, Thread

import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.broker import equivalence_fixture_planning_transport as t
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from harness.model_lab.declarative_equivalence_plan import EquivalenceDescriptor, EquivalencePlan
from harness.source_intake_reservation import ApprovedSource
from harness.studio import assessment_scope_sha256


def arrange():
    pub = CombinedPublisherDescriptor.model_validate({
        "schema_version":"combined-publisher-descriptor.v2", "table_id":"input",
        "columns":[dict(name=k, data_type=t, role=r, unit=None) for k,t,r in
                   [("sensor","number","input"),("switch","integer","input"),("result","number","outcome")]],
        "documented_grain_keys":[], "documented_group_keys":[],
        "observation_description":"One invented device reading.",
        "documented_independence_basis":{"kind":"unknown","description":None}})
    src = ApprovedSource("synthetic:example","synthetic:edition",(),"https://publisher.invalid/invented.csv",
                         pub.descriptor_sha256,"1"*64)
    d = EquivalenceDescriptor(schema_version="equivalence-descriptor.v1",
        publisher_descriptor_sha256=pub.descriptor_sha256,source_binding_sha256=src.binding_sha256,
        approved_predictor_cols=["sensor","switch"],comparison="exact_csv_lexical",scope="unseen_full_predictor_tuples_only")
    goal = "Estimate the measured result of an unseen full predictor tuple."
    scope = t.EquivalenceFixturePlanningScope(src.binding_sha256,d.descriptor_sha256,canonical_sha256(goal),
        assessment_scope_sha256(goal,"team"),"fixture-planner","high",3,600,65536)
    outer = EquivalencePlan(schema_version="equivalence-plan.v1",descriptor_sha256=d.descriptor_sha256,
        task="regression",target_col="result",tuple_cols=["switch","sensor"],fraction_numerator=1,
        fraction_denominator=5,seed=9321,conflict_policy="retain_all_rows")
    inner = dict(schema_version="equivalence-inner-plan.v1",outer_plan_sha256=outer.plan_sha256,
        confirmation_numerator=3,confirmation_denominator=16,confirmation_seed=42,n_splits=3,search_seed=774)
    return (dict(scope=scope,expected_planning_sha256=scope.planning_sha256,source=src,publisher_descriptor=pub,
                 descriptor=d,accepted_goal=goal,research_mode="team"),
            dict(action="propose",plan=outer.model_dump(mode="json"),reason="Limit the test to unseen tuples."),
            dict(action="propose",plan=inner,reason="Compare within the fixed development scope."))


class RoleDriver:
    def __init__(self, outer, inner):
        self.proposals = {"EquivalenceOuterProposal":outer, "EquivalenceInnerProposal":inner}
        self.requests, self.timeouts = [], []

    def __call__(self, incoming, *, timeout, max_response_bytes, cancelled):
        assert timeout > 0 and max_response_bytes >= 1024 and not cancelled()
        request = _llm_json.loads(incoming)
        self.requests.append(request)
        self.timeouts.append(timeout)
        return json_bytes(dict(request_id=request["request_id"],request_sha256=request["request_sha256"],
                               raw_response=json_bytes(self.proposals[request["schema_name"]]).decode()))


def test_exact_documentary_dispatch_and_portable_verified_plan_pins():
    args,a,b = arrange()
    session = t.EquivalenceFixturePlanningSession(**args)
    driver = RoleDriver(a,b)
    session.bind_fixture_host_once()
    lock = session.run(driver)
    assert len(driver.requests) == session.planning_calls_consumed == 2
    r1,r2 = driver.requests
    assert (r1["schema_name"],r2["schema_name"]) == ("EquivalenceOuterProposal","EquivalenceInnerProposal")
    assert r1["request_id"] != r2["request_id"]
    assert r2["parent_role_evidence_sha256"] == lock.outer_role_evidence_sha256
    assert not r1["parent_role_evidence_sha256"]
    for req in driver.requests:
        payload = _llm_json.loads(req["messages"][-1][1])
        assert set(payload) == ({"accepted_goal","documentary_view","descriptor_sha256"} | ({"outer_plan","outer_plan_sha256"} if req is r2 else set()))
        assert payload["documentary_view"]["approved_inputs"] == [
            {"name":"sensor","documented_type":"number"}, {"name":"switch","documented_type":"integer"}]
        assert args["publisher_descriptor"].observation_description not in req["agent_message"]
        assert payload["documentary_view"]["documented_outcomes"] == [{"name":"result","documented_type":"number"}]
        for private in (args["source"].locator,args["source"].family,args["source"].binding_sha256,args["scope"].planning_sha256):
            assert private not in req["agent_message"]
        assert req["request_sha256"] == sha256(json_bytes({k:v for k,v in req.items() if k!="request_sha256"}))
    assert lock.outer_plan.model_dump(mode="json") == a["plan"]
    assert asdict(lock.inner_plan) == b["plan"] and lock.inner_plan.outer_plan_sha256 == lock.outer_plan.plan_sha256
    assert t.load_equivalence_fixture_binding(lock.to_bytes(),expected_binding_sha256=lock.binding_sha256,
                                               source=args["source"]) == lock
    assert session.require_verified_binding(lock.binding_sha256) is lock
    with pytest.raises(t.EquivalenceFixturePlanningError, match="binding_mismatch"):
        session.charge_worker_call("a"*64)
    assert session.charge_worker_call(lock.binding_sha256) > 0 and session.remaining_calls == 0
    with pytest.raises(t.EquivalenceFixturePlanningError, match="worker_call_spent"):
        session.charge_worker_call(lock.binding_sha256)
    with pytest.raises(t.EquivalenceFixturePlanningError, match="host_spent"): session.bind_fixture_host_once()
    with pytest.raises(t.EquivalenceFixturePlanningError, match="session_spent"): session.run(driver)


@pytest.mark.parametrize("when,mod,deferred", [
    (0,lambda a: a.update(action="defer",plan=None),True),
    (1,lambda a: a.update(action="defer",plan=None),True),
    (0,lambda a: a.update(action="defer"),False),
    (0,lambda a: a.update(reason="Open file:///private/fixture."),False),
    (0,lambda a: a["plan"].update(tuple_cols=["sensor"]),False),
    (0,lambda a: a["plan"].update(target_col="sensor"),False),
    (0,lambda a: a["plan"].update(conflict_policy="remove_duplicates"),False),
    (0,lambda a: a["plan"].update(fraction_denominator=11),False),
    (0,lambda a: a["plan"].update(fraction_denominator=5.0),False),
    (0,lambda a: a["plan"].update(fraction_numerator=True),False),
    (1,lambda a: a["plan"].update(confirmation_numerator=16),False),
    (1,lambda a: a["plan"].update(n_splits=3.0),False),
    (1,lambda a: a["plan"].update(outer_plan_sha256="f"*64),False),
    (1,lambda a: a.update(extra="approved"),False),
])
def test_explicit_defer_only_or_fail_closed_without_replacement(when,mod,deferred):
    args,a,b = arrange()
    session = t.EquivalenceFixturePlanningSession(**args)
    mod((a,b)[when])
    driver = RoleDriver(a,b)
    code = "deferred" if deferred else "plan_rejected"
    with pytest.raises(t.EquivalenceFixturePlanningError, match=code): session.run(driver)
    assert session.planning_calls_consumed == when+1 == len(driver.requests)
    with pytest.raises(t.EquivalenceFixturePlanningError, match="binding_mismatch"):
        session.require_verified_binding("a"*64)
    with pytest.raises(t.EquivalenceFixturePlanningError, match="session_spent"): session.run(driver)


@pytest.mark.parametrize("which",["id","digest","extra","previous","duplicate","oversize","nonbytes","duplicate_raw"])
def test_untrusted_role_envelope_never_substituted(which):
    args,a,b = arrange()
    session = t.EquivalenceFixturePlanningSession(**args)
    driver = RoleDriver(a,b)
    results = []
    def corrupt(req,**kwargs):
        good = driver(req,**kwargs)
        results.append(good)
        if len(results)==1: return good
        obj = _llm_json.loads(good)
        if which=="id": obj["request_id"]="0"*32
        if which=="digest": obj["request_sha256"]="0"*64
        if which=="extra": obj["official_action_authorized"]=True
        if which=="previous": return results[0]
        if which=="duplicate": return good[:-1]+b',"request_id":"fake"}'
        if which=="oversize": obj["raw_response"]="x"*65537
        if which=="nonbytes": return good.decode()
        if which=="duplicate_raw": obj["raw_response"]=obj["raw_response"][:-1]+',"action":"defer"}'
        return json_bytes(obj)
    with pytest.raises(t.EquivalenceFixturePlanningError): session.run(corrupt)
    assert session.calls_consumed == 2
    with pytest.raises(t.EquivalenceFixturePlanningError, match="binding_mismatch"):
        session.charge_worker_call("a"*64)


@pytest.mark.parametrize("which",["prompt","schema","role","parent_pin","wrong_source","swapped_roles",
                                  "raw_whitespace","altered_typed_plan","copied_evidence","unknown_field"])
def test_portable_binding_must_replay_exact_context_response_and_typed_plan_even_after_rehash(which):
    args,a,b = arrange()
    s = t.EquivalenceFixturePlanningSession(**args)
    lock = s.run(RoleDriver(a,b))
    item = _llm_json.loads(lock.to_bytes())
    pin, source = lock.binding_sha256, args["source"]
    if which in {"prompt","schema","role","parent_pin"}:
        req = _llm_json.loads(item["wires"][1][0])
        field={"prompt":"agent_message","schema":"schema_json","role":"role","parent_pin":"parent_role_evidence_sha256"}[which]
        req[field]="altered"
        req["request_sha256"]=sha256(json_bytes({k:v for k,v in req.items() if k!="request_sha256"}))
        item["wires"][1][0]=json_bytes(req).decode()
        res=_llm_json.loads(item["wires"][1][1]);res["request_sha256"]=req["request_sha256"]
        item["wires"][1][1]=json_bytes(res).decode()
    if which=="wrong_source": source=replace(source,edition="synthetic:different")
    if which=="swapped_roles": item["wires"].reverse()
    if which=="raw_whitespace": item["wires"][0][1]+=" "
    if which=="unknown_field": item["extra"]=True
    if which in {"altered_typed_plan","copied_evidence"}:
        lock = (replace(lock,outer_plan_json=json_bytes({**a["plan"],"seed":457})) if which=="altered_typed_plan"
                else replace(lock,inner_role_evidence_sha256=lock.outer_role_evidence_sha256))
        # Even passing the tampered candidate's freshly recomputed pin will not authenticate it.
        with pytest.raises(t.EquivalenceFixturePlanningError,match="binding_mismatch"):
            t.verify_equivalence_fixture_binding(lock,expected_binding_sha256=lock.binding_sha256,source=source)
    else:
        with pytest.raises(t.EquivalenceFixturePlanningError,match="binding_mismatch"):
            t.load_equivalence_fixture_binding(json_bytes(item),expected_binding_sha256=pin,source=source)


def test_no_real_or_wrong_source_substitution_even_if_source_and_scope_are_rehashed():
    args,*_ = arrange()
    for src in [replace(args["source"], locator="https://publisher.example/real.csv"),
                replace(args["source"], family="published:source"), replace(args["source"], aliases=("real:alias",))]:
        d=args["descriptor"].model_copy(update={"source_binding_sha256":src.binding_sha256})
        scope=replace(args["scope"],source_binding_sha256=src.binding_sha256,descriptor_sha256=d.descriptor_sha256)
        with pytest.raises(t.EquivalenceFixturePlanningError,match="synthetic_only"):
            t.EquivalenceFixturePlanningSession(**(args|dict(source=src,descriptor=d,scope=scope,
                                                            expected_planning_sha256=scope.planning_sha256)))
    for change in [dict(accepted_goal="New goal"), dict(expected_planning_sha256="0"*64), dict(research_mode="guided")]:
        with pytest.raises(t.EquivalenceFixturePlanningError): t.EquivalenceFixturePlanningSession(**(args|change))
    with pytest.raises(ValueError): replace(args["scope"],max_calls=2)


def test_documentary_snapshot_and_single_deadline(monkeypatch):
    args,a,b = arrange()
    clock=[10.]
    monkeypatch.setattr(t,"monotonic",lambda:clock[0])
    s=t.EquivalenceFixturePlanningSession(**args)
    args["publisher_descriptor"].columns.clear()
    s.publisher_descriptor.columns.clear()
    driver=RoleDriver(a,b)
    def advance(req,**kwargs):
        res=driver(req,**kwargs); clock[0]+=10; return res
    binding=s.run(advance)
    assert driver.timeouts == [600.,590.]
    assert s.charge_worker_call(binding.binding_sha256)==580.
    clock[0]=s.deadline_monotonic
    with pytest.raises(t.EquivalenceFixturePlanningError,match="deadline"): s.check_live()


@pytest.mark.parametrize("when",["before","between","during","broken"])
def test_latched_cancel_and_noncooperative_driver(when):
    args,a,b=arrange()
    stop, entered, release=Event(), Event(), Event()
    def cancelled():
        if when=="broken": raise RuntimeError("PRIVATE")
        return stop.is_set()
    s=t.EquivalenceFixturePlanningSession(**args,cancelled=cancelled)
    driver=RoleDriver(a,b)
    if when=="before": stop.set()
    def respond(req,**kw):
        value=driver(req,**kw)
        if when=="between": stop.set()
        if when=="during": entered.set(); release.wait(5)
        return value
    errors=[]
    def run():
        try: s.run(respond)
        except t.EquivalenceFixturePlanningError as exc: errors.append(exc.code)
    th=Thread(target=run,daemon=True);th.start()
    try:
        if when=="during": assert entered.wait(3);stop.set()
        th.join(2)
        assert not th.is_alive() and errors==["equivalence_fixture_cancelled"]
        assert s.calls_consumed == (0 if when in {"before","broken"} else 1)
        stop.clear()
        with pytest.raises(t.EquivalenceFixturePlanningError,match="cancelled"): s.check_live()
    finally: release.set()


def test_original_owner_only_before_touching_locks(monkeypatch):
    args,a,b=arrange()
    s=t.EquivalenceFixturePlanningSession(**args)
    for op in (copy.copy,copy.deepcopy,pickle.dumps):
        with pytest.raises(t.EquivalenceFixturePlanningError,match="session_owner"): op(s)
    with pytest.raises(t.EquivalenceFixturePlanningError,match="session_owner"): s.__init__(**args)
    clone=object.__new__(type(s)); clone.__dict__.update(s.__dict__)
    for fake in (clone,s):
        if fake is s: monkeypatch.setattr(t,"getpid",lambda:s._owner_pid+1)
        for access in (fake.check_live, fake.bind_fixture_host_once, lambda:fake.source, lambda:fake.calls_consumed,
                       lambda:fake.require_verified_binding("a"*64),lambda:fake.run(RoleDriver(a,b))):
            with pytest.raises(t.EquivalenceFixturePlanningError,match="session_owner"): access()


def test_only_documentary_names_never_arbitrary_publisher_text_units_or_unapproved_columns():
    args,a,b=arrange()
    pub=args["publisher_descriptor"].model_dump(mode="json")
    pub["columns"][0]["unit"]="invented-private-unit"
    pub["columns"].append(dict(name="fixture_internal_flag",role="group",data_type="integer",unit=None))
    pub["documented_group_keys"]=[["fixture_internal_flag"]]
    pub["documented_independence_basis"]=dict(kind="group_dependence_documented",description="Internal marker for QA")
    pub=CombinedPublisherDescriptor.model_validate(pub)
    src=replace(args["source"],descriptor_sha256=pub.descriptor_sha256)
    d=EquivalenceDescriptor.model_validate(args["descriptor"].model_dump(mode="json")|{
        "publisher_descriptor_sha256":pub.descriptor_sha256,"source_binding_sha256":src.binding_sha256})
    scope=replace(args["scope"],source_binding_sha256=src.binding_sha256,descriptor_sha256=d.descriptor_sha256)
    a["plan"]["descriptor_sha256"]=d.descriptor_sha256
    b["plan"]["outer_plan_sha256"]=canonical_sha256(a["plan"])
    driver=RoleDriver(a,b)
    t.EquivalenceFixturePlanningSession(**(args|dict(source=src,publisher_descriptor=pub,descriptor=d,
        scope=scope,expected_planning_sha256=scope.planning_sha256))).run(driver)
    for req in driver.requests:
        for secret in ("invented-private-unit","fixture_internal_flag","Internal marker for QA","source_binding_sha256"):
            assert secret not in json_bytes(req).decode()


def test_driver_that_never_returns_cannot_extend_original_deadline(monkeypatch):
    args,a,b=arrange()
    clock=[20.]
    monkeypatch.setattr(t,"monotonic",lambda:clock[0])
    s=t.EquivalenceFixturePlanningSession(**args)
    entered,release=Event(),Event()
    calls=RoleDriver(a,b)
    def slow(req,**kw):
        out=calls(req,**kw); entered.set();release.wait(4);return out
    errors=[]
    def run():
        try: s.run(slow)
        except t.EquivalenceFixturePlanningError as e: errors.append(e.code)
    task=Thread(target=run,daemon=True);task.start()
    try:
        assert entered.wait(2)
        clock[0]=s.deadline_monotonic
        task.join(1)
        assert not task.is_alive() and errors==["equivalence_fixture_deadline"] and s.calls_consumed==1
    finally: release.set()


def test_concurrent_workers_can_only_charge_original_once():
    args,a,b=arrange()
    s=t.EquivalenceFixturePlanningSession(**args)
    pin=s.run(RoleDriver(a,b)).binding_sha256
    start=Event();outcomes=[]
    def claim():
        start.wait()
        try:
            s.charge_worker_call(pin);outcomes.append("one")
        except t.EquivalenceFixturePlanningError as e: outcomes.append(e.code)
    threads=[Thread(target=claim) for _ in range(4)]
    for thread in threads: thread.start()
    start.set()
    for thread in threads: thread.join(2)
    assert sorted(outcomes)==["equivalence_fixture_worker_call_spent"]*3+["one"]
    assert s.calls_consumed==3 and s.remaining_calls==0
