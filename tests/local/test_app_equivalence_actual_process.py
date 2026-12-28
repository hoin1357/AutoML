"""Invented inputs only. All receipts and reservations use NEW temporary stores."""
from dataclasses import asdict, replace
import json
from threading import Thread
from time import sleep, monotonic
from types import SimpleNamespace

import pytest

from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness.broker.dot_equivalence_transport import DotEquivalenceTransport, EquivalencePlanningScope
from harness.evaluator_reservation import LedgerState
from harness.model_lab import app_equivalence_actual_process as e
from harness.model_lab.declarative_equivalence_plan import EquivalencePlan
from harness.model_lab.declarative_equivalence_registry import register_equivalence, claim_equivalence
from harness.model_lab.declarative_source_intake import NormalizationPlan
from test_app_evaluator_process import provision
from test_equivalence_fixture_planning_transport import arrange


def study(tmp):
    args,outer,inner = arrange()
    norm = NormalizationPlan("csv_headerless",("sensor","switch","result"),expected_rows=150)
    src = replace(args["source"],normalization_sha256=norm.digest)
    d = args["descriptor"].model_copy(update={"source_binding_sha256":src.binding_sha256})
    scope = EquivalencePlanningScope(**(asdict(args["scope"])|{"descriptor_sha256":d.descriptor_sha256,
                  "source_binding_sha256":src.binding_sha256,"max_calls":7}))
    outer["plan"]["descriptor_sha256"] = d.descriptor_sha256
    inner["plan"]["outer_plan_sha256"] = EquivalencePlan.model_validate(outer["plan"]).plan_sha256
    args.update(source=src,scope=scope,expected_planning_sha256=scope.planning_sha256,descriptor=d)
    mail = tmp/"mail"
    transport = DotEquivalenceTransport(mail,**args)
    result = []
    def do():
        try: result.append(transport.run_planning())
        except Exception as exc: result.append(exc)
    t = Thread(target=do,daemon=True)
    t.start(); seen = set(); end = monotonic()+12
    while t.is_alive() and monotonic() < end:
        for path in mail.glob("*/request.json"):
            if path not in seen:
                req = json.loads(path.read_bytes())
                raw = (outer,inner)[len(seen)]
                seen.add(path)
                write_atomic_bytes(path.parent/"response.json",json_bytes(dict(request_id=req["request_id"],
                    request_sha256=req["request_sha256"],raw_response=json_bytes(raw).decode())))
        sleep(.01)
    assert len(result) == 1 and not isinstance(result[0],Exception), result
    raw = "".join(f"{i},{i%2},{3*i+rep}\n" for i in range(75) for rep in (0,1)).encode()
    return norm,src,transport,result[0],raw


def test_process_search_only_bound_claim_and_no_reacquisition(tmp_path):
    norm,src,relay,b,raw = study(tmp_path)
    parent,reg,low,cl,fl = provision(tmp_path)
    kw = dict(registry=reg,authority=relay,approved_publisher_host="publisher.invalid",normalization=norm,test_transport=raw)
    ev = e.ActualEquivalenceEvaluator(state_dir=parent/"one",**kw)
    try:
        r = ev.acquire(binding=b)
        assert type(r) is e.ActualEquivalenceSearchRelease
        assert r.source_receipt.raw_sha256 == sha256(raw)
        assert r.commitment.body_sha256 == r.source_receipt.normalized_sha256 != sha256(raw)
        assert r.search_view.search_sha256 == r.source_receipt.nested.search_sha256
        assert low.verify_equivalence_receipt(r.source_receipt) == r.source_receipt.receipt_sha256
        assert all(len(f.train_indices)+len(f.validation_indices)==r.source_receipt.nested.search_rows for f in r.search_view.folds)
        assert {p.name for p in ev.state_dir.iterdir()} == {"source_receipt.json","source.sealed","planning.json"}
        assert raw not in (ev.state_dir/"source.sealed").read_bytes()
        assert ev.verify_returned_release(r) == r.commitment
        with pytest.raises(ValueError): ev.verify_returned_release(replace(r))
        with pytest.raises(ValueError): ev.acquire(binding=b)
        h = register_equivalence(reg,draft_id="1"*32,project_id="2"*32,receipt=r.source_receipt,
                    planning_session=relay,expected_binding_sha256=b.binding_sha256)
        claim = claim_equivalence(reg,h["handle"],draft_id="1"*32,project_id="2"*32,
                         search_sha256=r.search_view.search_sha256,approved_scope_sha256=b.scope.approved_scope_sha256)
        ev.bind_claim(claim)
        with pytest.raises(ValueError): ev.bind_claim(claim)
        with pytest.raises(ValueError): ev.confirm(artifact=b"not a model",permit=object())
        with cl._transaction(False) as db: assert not db.execute("SELECT * FROM attempts").fetchall()
        assert low.state_equivalence(r.source_receipt.binding).status == "committed"
    finally:
        ev.close()
    other = e.ActualEquivalenceEvaluator(state_dir=parent/"two",**kw)
    with pytest.raises(ValueError): other.acquire(binding=b)
    assert not (other.state_dir/"source.sealed").exists()
    with pytest.raises(ValueError): e.load_committed_equivalence_evaluation(ev.state_dir,reg,project_id="2"*32)


def test_mode_clocks_and_body_contract_failure_are_fail_closed(tmp_path):
    norm,src,relay,b,raw = study(tmp_path)
    parent,reg,low,cl,fl = provision(tmp_path)
    kw = dict(registry=reg,authority=relay,normalization=norm)
    for extra in ({},{"enable_actual":True},{"enable_actual":True,"test_transport":raw}):
        with pytest.raises(ValueError):
            e.ActualEquivalenceEvaluator(state_dir=parent/"never",approved_publisher_host="publisher.invalid",**kw,**extra)
    with pytest.raises(ValueError):
        e.ActualEquivalenceEvaluator(state_dir=parent/"never",approved_publisher_host="wrong.invalid",test_transport=raw,**kw)
    assert not (parent/"never").exists()
    ev = e.ActualEquivalenceEvaluator(state_dir=parent/"bad",approved_publisher_host="publisher.invalid",
                                     test_transport=raw.splitlines()[0],**kw)
    with pytest.raises(ValueError): ev.acquire(binding=b)
    lo = e.EquivalenceIntakeBinding.from_planning(src,b)
    assert low.state_equivalence(lo).status == "closed_without_receipt"
    assert not (ev.state_dir/"source_receipt.json").exists()
    with pytest.raises(ValueError): ev.acquire(binding=b)


class Wire:
    """App child protocol test adapter: no URLs, OS pipe, mailbox, or outside data access."""
    def __init__(self,*incoming):
        self.incoming = list(incoming)
        self.sent = []
    def send_bytes(self,data): self.sent.append(data)
    def poll(self,timeout): return bool(self.incoming)
    def recv_bytes(self,limit):
        raw = self.incoming.pop(0)
        assert len(raw) <= limit
        return raw


def test_exact_fetch_reserved_before_any_transport_and_commit_before_search(tmp_path,monkeypatch):
    norm,src,relay,b,raw = study(tmp_path)
    parent,reg,low,_,_ = provision(tmp_path)
    # Exercise the real adapter control flow with a local double only. No URL
    # connection. A fabricated, authentication-bound test body is sufficient.
    binding = e.EquivalenceIntakeBinding.from_planning(src,b)
    calls = []
    def bounded_fetch(locator,*,deadline_monotonic):
        assert low.state_equivalence(binding).status == "reserved" and locator == src.locator
        calls.append(locator)
        return raw,locator
    monkeypatch.setattr(e,"_fetch_exact",bounded_fetch)
    r,view,held = e._acquire(Wire(b"fetch"),monotonic()+30,e._ACTUAL,src,norm,b,reg,low,parent)
    assert low.verify_equivalence_receipt(r) == r.receipt_sha256
    assert sha256(held[0]) == r.nested.confirmation_sha256 and sha256(held[1]) == r.outer.holdout_sha256
    assert view.search_sha256 == r.nested.search_sha256 and calls == [src.locator]
    with pytest.raises(ValueError):
        e._acquire(Wire(b"fetch"),monotonic()+30,e._ACTUAL,src,norm,b,reg,low,parent)
    assert calls == [src.locator]


def test_reserved_before_score_committed_after_exact_verified_receipt(tmp_path,monkeypatch):
    norm,src,relay,b,raw = study(tmp_path)
    parent,reg,low,cl,fl = provision(tmp_path)
    r,_,held = e._acquire(Wire(b"fetch",raw),monotonic()+30,e._TEST,src,norm,b,reg,low,parent)
    a = SimpleNamespace(authority_sha256="a"*64)
    artifact = b"invented arithmetic fixture"
    g = dict(phase="confirmation",metric="mae",artifact_sha256=sha256(artifact),
            search_projection_sha256=r.nested.search_projection_sha256,grant_sha256="a"*64,
            previous_receipt_sha256=None,selection_sha256="b"*64,measurement_sha256="c"*64)
    manifest = dict(choice_sha256="4"*64,candidate_sha256="5"*64,
                    confirmation_policy={"direction":"minimize","minimum_gain":0})
    monkeypatch.setattr(e,"_check_manifest",lambda *args:manifest)
    from harness.model_lab import declarative_equivalence_actual_frozen as pair
    count = []
    def score(art,pin,pop):
        ledger = (cl,fl)[len(count)]
        frozen = e._frozen(g["phase"],r,manifest,g,a)
        assert ledger.state(frozen) == LedgerState("reserved") and sha256(pop) == frozen.holdout_sha256
        count.append(g["phase"])
        return dict(rows=(r.nested.confirmation_rows if len(count)==1 else r.outer.holdout_rows),
                    candidate_score=.3,baseline_score=.4)
    monkeypatch.setattr(pair,"score_actual_frozen",score)
    wire = Wire(json_bytes(g),artifact,b"score")
    m,_ = e._phase(wire,monotonic()+30,e._TEST,"confirmation",held[0],None,r,b,a,cl,parent,None)
    assert wire.sent[0] == b"score-reserved" and m.receipt_sha256 == cl.state(e._frozen(g["phase"],r,manifest,g,a)).result_sha256
    g.update(phase="final",grant_sha256="d"*64,previous_receipt_sha256=m.receipt_sha256)
    real_write = e._write_once
    def failed_readback(path,raw):
        real_write(path,raw)
        if path.name == "final.json":
            path.write_bytes(b"{}")
    monkeypatch.setattr(e,"_write_once",failed_readback)
    wire = Wire(json_bytes(g),b"score")
    with pytest.raises((TypeError,ValueError)):
        e._phase(wire,monotonic()+30,e._TEST,"final",held[1],artifact,r,b,a,fl,parent,m)
    assert wire.sent == [b"score-reserved"] and count == ["confirmation","final"]
    assert fl.state(e._frozen("final",r,manifest,g,a)) == LedgerState("closed_without_result")
    with pytest.raises(ValueError):
        e._phase(Wire(json_bytes(g),b"score"),monotonic()+30,e._TEST,"final",held[1],artifact,r,b,a,fl,parent,m)
    assert count == ["confirmation","final"]


def test_postcommit_digest_collision_in_older_final_never_releases_search(tmp_path):
    norm,src,relay,b,raw = study(tmp_path)
    parent,reg,low,cl,fl = provision(tmp_path)
    # Different (not yet reconciled) source names. Exact bytes only become known
    # after intake, and must be checked before even a single Search frame exits.
    prior = e.FrozenEvaluation("prior-family","prior-edition",(),sha256(raw),"3"*64,"4"*64,"5"*64,"6"*64)
    fl.reserve(prior)
    ev = e.ActualEquivalenceEvaluator(registry=reg,authority=relay,approved_publisher_host="publisher.invalid",
                            normalization=norm,test_transport=raw,state_dir=parent/"collision")
    with pytest.raises(ValueError): ev.acquire(binding=b)
    assert ev._release is None
    assert low.state_equivalence(e.EquivalenceIntakeBinding.from_planning(src,b)).status=="committed"
    assert fl.state(prior)==LedgerState("reserved")
