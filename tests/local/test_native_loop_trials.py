"""Synthetic Search only. Neither a provider receipt nor an official case."""
from copy import deepcopy
import csv
from io import StringIO
from types import SimpleNamespace

from jsonschema import Draft202012Validator
import pytest

from harness import equivalence_fixture_worker as worker, native_loop_packets as p, native_loop_trials as t
from harness._artifact_io import json_bytes
from harness.model_lab.declarative_equivalence_plan import EquivalencePlan
from harness.model_lab.declarative_equivalence_nested import EquivalenceInnerPlan
from test_equivalence_fixture_worker import fixture, choice


def setup(task="regression"):
    view, pin, profile = fixture(task)
    prof = {k: profile[k] for k in ("task", "target_col", "row_count", "approved_inputs", "split_claim", "population")}
    outer = EquivalencePlan(schema_version="equivalence-plan.v1", descriptor_sha256=view.descriptor_sha256,
        task=task, target_col="y", tuple_cols=["x","shade"], fraction_numerator=1, fraction_denominator=5,
        seed=47, conflict_policy="retain_all_rows")
    inner = EquivalenceInnerPlan("equivalence-inner-plan.v1", outer.plan_sha256, 1,4,10,3,21)
    b = SimpleNamespace(outer_plan=outer, inner_plan=inner, publisher_descriptor=SimpleNamespace(columns=[
        SimpleNamespace(name=v["name"], data_type=v["documented_type"]) for v in prof["approved_inputs"]]))
    relay = SimpleNamespace(check_live=lambda: None, remaining_seconds=60)
    book=t.NativeLoopTrials(profile=prof,binding=b,view=view,projection_sha256=pin,relay=relay)
    raw=choice(task)
    del raw["experiment"]["preprocessing"]["features"]["shade"]
    raw["experiment"]["feature_cols"]=["x"]
    raw["confirmation_policy"]=dict(direction="minimize",pass_rule="gain_at_least",minimum_gain=0)
    return prof,b,book,raw


def revision(raw):
    return deepcopy({k:raw[k] for k in ("action","seed","experiment")})


def dispatch(book, b, prof, previous, stage, remaining, answer):
    packet,schema = (p.search_packet(prof,b.inner_plan.n_splits) if stage=="search" else
        p.decision_packet(prof,b.inner_plan.n_splits,book.lock,book.history,remaining_calls=remaining))
    assert p.verify_native_loop_packet(stage,packet,schema,b,remaining_calls=remaining,previous=tuple(previous))
    Draft202012Validator(schema).validate(answer)
    previous.append((stage,packet,answer))
    if answer["action"]=="measure":
        return book.record(stage,answer,format(len(previous),"064x"))


def test_real_search_explicit_reject_revision_duplicate_select_earlier(monkeypatch):
    prof,b,book,first=setup()
    previous=[]
    firstrow=dispatch(book,b,prof,previous,"search",8,first)
    assert firstrow["status"]=="measured" and firstrow["recipe"]["params"]["alpha"]==1.0
    seen=[]
    real=worker._measure
    def run(relay,view,pin,*args,**kwargs):
        seen.append((id(view),pin,view.folds))
        return real(relay,view,pin,*args,**kwargs)
    monkeypatch.setattr(worker,"_measure",run)
    dup=revision(first)
    dup["experiment"]["params"]={"alpha":1.0}
    row2=dispatch(book,b,prof,previous,"decision_1",7,dup)
    assert row2["reused_from"]==1 and not seen and row2["candidate_id"]==firstrow["candidate_id"]
    bad=revision(first)
    val=next(csv.DictReader(StringIO(book._view.search_csv.decode())))["x"]
    bad["experiment"]["preprocessing"]["features"]["x"]["missing_tokens"]=[val,"DO_NOT_REFLECT"]
    row3=dispatch(book,b,prof,previous,"decision_2",6,bad)
    assert row3["status"]=="rejected" and row3["reason_code"]=="candidate_fit_or_transform_failed"
    assert row3["search"] is row3["candidate_id"] is None and b"DO_NOT_REFLECT" not in json_bytes(row3)
    duplicate_bad=deepcopy(bad)
    duplicate_bad["experiment"]["preprocessing"]["features"]["x"]["missing_tokens"].reverse()
    row4=dispatch(book,b,prof,previous,"decision_3",5,duplicate_bad)
    assert row4["reused_from"]==3 and row4["status"]=="rejected" and len(seen)==1
    second=revision(first)
    second["experiment"]["params"]={"alpha":1000}
    row5=dispatch(book,b,prof,previous,"decision_4",4,second)
    assert row5["candidate_id"]!=firstrow["candidate_id"] and row5["status"]=="measured"
    assert len(seen)==2 and seen[0]==seen[1]
    cid=firstrow["candidate_id"]
    dispatch(book,b,prof,previous,"decision_5",3,dict(action="freeze",candidate_id=cid))
    raw,names,scores=book.select(cid)
    assert raw["experiment"]==first["experiment"] and scores==firstrow["search"]
    compare = dict(row_count=3, baseline_score=2.0, candidate_score=1.0)
    packet,schema=p.prefinal_packet(cid,names,compare,book.lock["confirmation_policy"])
    assert p.verify_native_loop_packet("prefinal",packet,schema,b,remaining_calls=2,previous=previous)
    # A freeze is exact, not permission to silently use a different measured entry.
    packet["candidate_id"]=row5["candidate_id"]
    with pytest.raises(ValueError): p.verify_native_loop_packet("prefinal",packet,
        p.native_loop_schema("prefinal",packet,b,remaining_calls=2),b,remaining_calls=2,previous=previous)
    entries=book.entries
    pin=book.chain_sha256({"source_binding_sha256":"2"*64},"3"*64)
    entries[2][3]["reason_code"]="candidate_metric_failed"
    assert t.trial_chain_sha256({"source_binding_sha256":"2"*64},"3"*64,entries)!=pin
    assert book.chain_sha256({"source_binding_sha256":"2"*64},"3"*64)==pin


def test_ordered_attempt_limit_reserve_internal_errors_cannot_be_revisions(monkeypatch):
    prof,b,book,first=setup()
    previous=[]
    def internal(*args,**kwargs):
        raise ValueError("test-only-terminal-failure")
    monkeypatch.setattr(worker,"_measure",internal)
    with pytest.raises(ValueError,match="test-only-terminal-failure"):
        book.record("search",first,"2"*64)
    assert not book.entries and book.lock is None
    bad=deepcopy(first)
    bad["experiment"]["feature_cols"]=["hidden"]
    for i in range(8):
        stage="decision_"+str(i) if i else "search"
        row=dispatch(book,b,prof,previous,stage,15-i,(revision(bad) if i else bad))
        assert row["reason_code"]=="invalid_numeric_recipe" and row["recipe"] is None
    packet,schema=p.decision_packet(prof,3,book.lock,book.history,remaining_calls=7)
    assert p.verify_native_loop_packet("decision_8",packet,schema,b,remaining_calls=7,previous=previous)
    validator=Draft202012Validator(schema)
    assert validator.is_valid({"action":"report"}) and not validator.is_valid(revision(first))
    assert not validator.is_valid({"action":"freeze","candidate_id":"1"*32})
    with pytest.raises(ValueError): book.record("decision_8",revision(first),"9"*64)
    with pytest.raises(ValueError): book.select("1"*32)
    packet,schema=p.decision_packet(prof,3,book.lock,book.history[:1],remaining_calls=2)
    assert not packet["can_measure"] and not Draft202012Validator(schema).is_valid(revision(first))
    assert p.verify_native_loop_packet("decision_1",packet,schema,b,remaining_calls=2,previous=previous[:1])
    for field,val in (("recipe",{"raw":"no"}),("search",{"incorrect":"score"}),("trial",True)):
        bad_packet=deepcopy(packet)
        bad_packet["history"][0][field]=val
        with pytest.raises(ValueError):
            p.verify_native_loop_packet("decision_1",bad_packet,schema,b,remaining_calls=2,previous=previous[:1])
    with pytest.raises(ValueError): p.verify_native_loop_packet("decision_1",packet,schema,b,remaining_calls=2)
    with pytest.raises(ValueError): p.verify_native_loop_packet("decision_1",packet,schema,b,remaining_calls=8,previous=previous[:1])


def test_append_only_policy_and_missing_token_order(monkeypatch):
    prof,b,book,first=setup()
    # Deterministic synthetic-only stub for wire rejection tests; real workers above.
    monkeypatch.setattr(worker, "_measure", lambda *a,**k:dict(
        search_rows=prof["row_count"], fold_count=3, baseline_mean_score=2.,candidate_mean_score=3.))
    previous=[]
    dispatch(book,b,prof,previous,"search",7,first)
    rev=revision(first)
    rev["seed"]+=1
    dispatch(book,b,prof,previous,"decision_1",6,rev)
    packet,schema=p.decision_packet(prof,3,book.lock,book.history,remaining_calls=5)
    with pytest.raises(ValueError): p.verify_native_loop_packet("decision_2",packet,schema,b,remaining_calls=5,previous=previous[::-1])
    for edit in (lambda p:p["history"][0]["search"].update(candidate_mean_score=0.),
                 lambda p:p["history"][1].update(recipe=p["history"][0]["recipe"]),
                 lambda p:p["history"][1].update(candidate_id=p["history"][0]["candidate_id"]),
                 lambda p:p["comparison_lock"]["confirmation_policy"].update(minimum_gain=3),
                 lambda p:p["history"][1]["search"].update(search_rows=12)):
        mod=deepcopy(packet); edit(mod)
        with pytest.raises(ValueError):
            p.verify_native_loop_packet("decision_2",mod,p.native_loop_schema("decision_2",mod,b,remaining_calls=5),
                                        b,remaining_calls=5,previous=previous)
