"""Invented Linux ASGI fixture; independent numeric oracle, never an official result."""
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import multiprocessing
import os
import stat
import sys
from threading import Event
from uuid import uuid4

from fastapi.testclient import TestClient
import numpy as np
import pytest

from harness._artifact_io import json_bytes
from harness.broker.equivalence_fixture_planning_transport import (
    EquivalenceFixturePlanningScope, EquivalenceFixturePlanningSession,
)
from harness.contracts.common import canonical_json, canonical_sha256
from harness.equivalence_fixture_authority import EquivalenceFixtureHostPins
from harness.studio import assessment_scope_sha256
from harness.studio_equivalence_lifecycle_fixture import (
    PATH, _BUNDLE, _summary, create_synthetic_equivalence_lifecycle_fixture_app,
    create_synthetic_equivalence_lifecycle_readback_app,
)
from test_studio_equivalence_fixture_e2e import _catalog, _design, GOAL, HEADER, PRIVATE

pytestmark = [pytest.mark.local_contract, pytest.mark.skipif(sys.platform != "linux", reason="Linux fixture child")]
_NAMES = ["EquivalenceOuterProposal", "EquivalenceInnerProposal", "EquivalenceFixtureSearchTurn",
          "EquivalenceFixtureFreezeTurn", "EquivalenceFixturePrefinalTurn"]
_SOURCE = ".equivalence-fixture-spent-v1"
_C, _F = (".equivalence-lifecycle-"+p+"-spent-v1" for p in ("confirmation","final"))


def _invented(binding, final_shift, *, objective="mse"):
    # Test-generator oracle: partition invented tuples independently, never
    # calling the app partitioner, retained model predictor or held scorer.
    def rank(groups, seed, domain):
        prefix = canonical_json(dict(schema_version="equivalence-unit-rank.v1", domain=domain,
                                     source_binding_sha256=binding, seed=seed)) + b"\0"
        def order(group):
            token = sha256(canonical_json(list(group))).digest()
            return sha256(prefix + token).digest(), token
        return sorted(groups, key=order)
    groups = [(str(g), str(g % 7)) for g in range(80)]
    outer = rank(groups,31,"outer_holdout")
    final = set(outer[:20])
    inner = rank(outer[20:],37,"inner_confirmation")
    confirmation = set(inner[:15])
    search = rank(inner[15:],57,"search_folds")
    tables = {}
    for group in groups:
        h,w = map(int,group)
        tables[group] = [(h,w,3*h+2*w+1+(i if objective=="mse" else 0)+(final_shift if group in final else 0)) for i in range(2)]
    def array(which):
        return np.array([row for g in which for row in tables[g]], dtype=float)
    def fit(which):
        # Separate analytic centered ridge solution rather than reusing the
        # implementation's fitter, transform, evaluator or baseline calculator.
        a = array(which)
        x,y = a[:,:2],a[:,2]
        if objective=="mae":
            # This alternative generator uses an exact plane, role alpha=0.
            # There is a unique loss-zero solution on each full-rank Search design.
            assert np.linalg.matrix_rank(np.c_[x, np.ones(len(x))])==3
            return np.array([3.,2.]), 1., y.mean()
        assert objective=="mse"
        z,v = x-x.mean(axis=0), y-y.mean()
        coef = np.linalg.solve(z.T@z+0.1*np.eye(2), z.T@v)
        return coef, y.mean()-x.mean(axis=0)@coef, y.mean()
    def scores(fitted, which):
        coef,offset,constant = fitted
        a = array(which)
        return dict(candidate_score=float(np.mean(np.abs(a[:,:2]@coef+offset-a[:,2]))),
                    baseline_score=float(np.mean(np.abs(constant-a[:,2]))), row_count=len(a))
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(HEADER)
    for i in range(2):
        for g in groups:
            writer.writerow([*tables[g][i], "RAW_OBSERVATION_CANARY_"+g[0]+"_"+str(i)])
    cv = [scores(fit(set(search)-set(search[k::3])),search[k::3]) for k in range(3)]
    fitted = fit(search)
    return buffer.getvalue().encode(), dict(search=dict(fold_count=3,search_rows=90,
                baseline_mean_score=sum(x["baseline_score"] for x in cv)/3,
                candidate_mean_score=sum(x["candidate_score"] for x in cv)/3),
            confirmation=scores(fitted, confirmation), final=scores(fitted, final),
            predictions=(np.array([[81,4],[82,5]])@fitted[0]+fitted[1]).tolist())


@dataclass
class Fixture:
    app: object
    images: list
    seen: list
    planner: object
    pins: object
    oracle: dict


def _arrange(d, *, mode="", final_shift=0, reuse=False):
    pub, source, desc = _catalog()
    raw, oracle = _invented(source.binding_sha256,final_shift)
    if not reuse:
        d.mkdir(mode=0o700)
        if mode not in ("defer-outer","cancel-inner"):
            f = d / "source.fixture.csv"
            f.write_bytes(raw)
            f.chmod(0o600)
    stop = Event()
    scope = EquivalenceFixturePlanningScope(source.binding_sha256, desc.descriptor_sha256, canonical_sha256(GOAL),
        assessment_scope_sha256(GOAL,"team"), "fixture-planner", "high", 5, 180, 16384)
    planner = EquivalenceFixturePlanningSession(scope=scope, expected_planning_sha256=scope.planning_sha256,
        source=source, publisher_descriptor=pub, descriptor=desc, accepted_goal=GOAL, research_mode="team",
        cancelled=stop.is_set)
    pins = EquivalenceFixtureHostPins(uuid4().hex,uuid4().hex,scope.planning_sha256,sha256(raw).hexdigest())
    seen, images = [], []
    def exchange(packet, **limits):
        req = json.loads(packet)
        seen.append(req)
        name = req["schema_name"]
        if name in _NAMES[:2]:
            if mode=="defer-outer":
                answer = {"action":"defer","plan":None,"reason":PRIVATE}
            else:
                plan = (dict(schema_version="equivalence-plan.v1", descriptor_sha256=desc.descriptor_sha256,
                    task="regression", target_col="result", tuple_cols=HEADER[:2], fraction_numerator=1,
                    fraction_denominator=4,seed=31,conflict_policy="retain_all_rows") if name==_NAMES[0]
                    else dict(schema_version="equivalence-inner-plan.v1",
                        outer_plan_sha256=json.loads(req["messages"][-1][1])["outer_plan_sha256"],
                        confirmation_numerator=1,confirmation_denominator=4,confirmation_seed=37,n_splits=3,search_seed=57))
                answer = dict(action="propose",plan=plan,reason="Explicit fixture decision.")
            if name==_NAMES[1] and mode=="cancel-inner":
                stop.set()
        elif name==_NAMES[2]:
            answer = (_design() if mode!="defer-search" else
                      dict(action="defer",metric_id=None,rule_id=None,seed=None,experiment=None))
            answer["confirmation_policy"] = (None if mode=="defer-search" else
                dict(direction="minimize", pass_rule="gain_at_least", minimum_gain=10000 if mode=="miss-gate" else 0))
        else:
            assert name in _NAMES[3:]
            cid = req["context"]["candidate_id"]
            if name==_NAMES[3]:
                answer = dict(action="defer",candidate_id=None) if mode=="defer-freeze" else dict(action="freeze",candidate_id=cid)
            else:
                answer = dict(action="hold", candidate_id=None) if mode=="hold" else dict(action="evaluate_final",candidate_id=cid)
                if mode=="wrong-candidate":
                    answer["candidate_id"] = PRIVATE
                if mode=="cancel-prefinal":
                    stop.set()
        return json_bytes(dict(request_id=req["request_id"],request_sha256=req["request_sha256"],raw_response=json.dumps(answer)))
    def keep(pin):
        if mode=="pin-store-failure":
            raise ValueError(PRIVATE)
        images.append(pin)
    app = create_synthetic_equivalence_lifecycle_fixture_app(planning_session=planner,pins=pins,
        expected_pins_sha256=pins.pins_sha256,private_fixture_dir=d,planning_exchange=exchange,search_exchange=exchange,
        freeze_exchange=exchange,prefinal_exchange=exchange,retain_completion_pin=keep)
    return Fixture(app,images,seen,planner,pins,oracle)


def _public(response, d):
    assert response.headers["cache-control"] == "no-store"
    for token in (PRIVATE,"RAW_OBSERVATION_CANARY_","sha256","candidate_id","height","private_note",str(d)):
        assert token not in response.text
    body = response.json()
    assert body["fixture_only"] is body["synthetic_only"] is True
    assert body["official_evaluation"] is body["counts_toward_100"] is body["provider_verified"] is False
    assert body["usage_accounting"] == "unknown" and body["split_claim"] == "unseen_full_predictor_tuples_only"
    return body


def _predict(client, raw=b"height,width\n81,4\n82,5\n"):
    return client.post(PATH+"/predict", headers={"content-type":"text/csv"},content=raw)


def _restore(d, f, **override):
    config = dict(private_fixture_dir=d,pins=f.pins,expected_pins_sha256=f.pins.pins_sha256,
                  expected_completion_sha256=f.images[0])
    return create_synthetic_equivalence_lifecycle_readback_app(**(config|override))


def _readback_in_new_process(writer, directory, pins, completion_pin):
    """No writable factory, planner, evaluator, source file, or fitted model argument."""
    try:
        app = create_synthetic_equivalence_lifecycle_readback_app(private_fixture_dir=directory,
            pins=pins, expected_pins_sha256=pins.pins_sha256, expected_completion_sha256=completion_pin)
        with TestClient(app) as c:
            writer.send_bytes(json_bytes([os.getpid(), c.post(PATH).status_code,
                                          c.get(PATH+"/report").json(), _predict(c).json()]))
    finally:
        writer.close()


def _role_semantics(requests):
    # The only values allowed to differ in role *content* across runs are the
    # fresh opaque candidate name later roles must return verbatim. Transport
    # UUIDs/transcript pins intentionally cannot be byte-equal across sessions.
    views = []
    for req in requests:
        if "messages" in req:
            views.append((req["role"], req["messages"],req["schema_json"]))
        else:
            packet = {k:v for k,v in req.items() if k not in ("request_id","request_sha256")}
            serial = json.dumps(packet,sort_keys=True)
            if "candidate_id" in req["context"]:
                serial = serial.replace(req["context"]["candidate_id"], "FIXTURE_OPAQUE_CANDIDATE")
            views.append(serial)
    return views


def test_http_independent_oracle_readonly_restart_exact_prediction_and_final_label_noninterference(tmp_path,monkeypatch):
    results,views,predictions = [],[],[]
    for shift in (0,500000):
        d = tmp_path/str(shift)
        f = _arrange(d, final_shift=shift)
        with TestClient(f.app) as c:
            assert {route.path for route in f.app.routes} == {PATH,PATH+"/report",PATH+"/predict"}
            assert _public(c.get(PATH),d)["status"] == "ready"
            assert c.get(PATH+"/report").status_code == _predict(c).status_code == 409
            for r in (c.post(PATH+"?plan=x"),c.post(PATH,headers={"origin":"https://else.invalid"}),c.post(PATH,json={"run":"final"})):
                assert r.status_code == 400
            assert not f.seen
            response = c.post(PATH)
            out = _public(response,d)
            assert (response.status_code,out["status"],out["stage"]) == (200,"completed","final"),out
            assert out["model_storage_scope"] == "private_fixture_runtime_only"
            assert out["confirmation_policy"] == dict(direction="minimize",pass_rule="gain_at_least",minimum_gain=0)
            assert out["fixture_model_available"] and [r["schema_name"] for r in f.seen] == _NAMES
            assert f.planner.calls_consumed == 5
            assert all((d/n).is_file() for n in (_SOURCE,_C,_F))
            assert stat.S_IMODE((d/_BUNDLE).stat().st_mode)==0o600 and len(f.images)==1
            assert (out["estimator_id"],out["metric_id"],out["rule_id"]) == ("linear_regularized","mae","constant_mean")
            for phase in ("search","confirmation","final"):
                assert out[phase] == pytest.approx(f.oracle[phase],abs=1e-5)
            assert _public(c.get(PATH+"/report"),d) == out and c.post(PATH).status_code == 409
            new = _public(_predict(c),d)
            assert new["predictions"] == pytest.approx(f.oracle["predictions"],abs=1e-5)
            for bad in (b"height,width,result\n81,4,0\n",b"height,height\n1,2\n",b"width,height\n2,1\n",
                        b"height,width\n1,INJECTED_CANARY\n",b"h,w\n"+b"1,2\n"*65,bytes(64*1024+1)):
                resp = _predict(c,bad)
                assert (resp.status_code, _public(resp,d)["status"]) == (400,"invalid")
                assert "INJECTED_CANARY" not in resp.text
            assert c.post(PATH+"/final").status_code == 404
        for bad in ("RAW_OBSERVATION_CANARY_","private_note",str(d),f.pins.source_sha256,f.pins.project_id,
                    f.pins.draft_id,"train_indices","validation_indices"):
            assert bad not in json.dumps(f.seen)
        results.append(out)
        views.append(_role_semantics(f.seen))
        predictions.append(new)

        # No private body exists during recovery. Forbid even constructing an
        # evaluator or running a controller. Same persisted byte-bound predictor.
        (d/"source.fixture.csv").unlink()
        with monkeypatch.context() as m:
            def forbidden(*a, **k):
                pytest.fail("readback attempted evaluation or refit")
            m.setattr("harness.studio_equivalence_lifecycle_fixture.SyntheticEquivalenceLifecycleSession",forbidden)
            m.setattr("harness.studio_equivalence_lifecycle_fixture.run_equivalence_fixture_lifecycle",forbidden)
            m.setattr("harness.model_lab.declarative_equivalence_fixture_frozen.fit_fixture_frozen",forbidden)
            with TestClient(_restore(d,f)) as r:
                assert r.post(PATH).status_code == 405
                assert _public(r.get(PATH+"/report"),d) == out and _public(_predict(r),d) == new
            assert len(f.seen)==5
        if shift == 0:
            ctx = multiprocessing.get_context("spawn")
            reader,writer = ctx.Pipe(duplex=False)
            child = ctx.Process(target=_readback_in_new_process,args=(writer,d,f.pins,f.images[0]))
            try:
                child.start()
                writer.close()
                assert reader.poll(60)
                pid,code,restored,pred = json.loads(reader.recv_bytes(16384))
                child.join(10)
                assert child.exitcode == 0 and pid != os.getpid() and code == 405
                assert restored == out and pred == new
            finally:
                writer.close()
                reader.close()
                if child.pid is not None and child.is_alive():
                    child.kill()
                    child.join()
                child.close()
        # A fresh writable factory cannot re-arm the directory.
        other = _arrange(d,reuse=True)
        with TestClient(other.app) as c:
            blocked = c.post(PATH)
            assert (blocked.status_code,blocked.json()["stage"],other.seen) == (409,"admission",[])
        with pytest.raises(ValueError):
            _restore(d,f,expected_completion_sha256="e"*64)
        with pytest.raises(ValueError):
            _restore(d,f,pins=other.pins,expected_pins_sha256=other.pins.pins_sha256)
        # A changed/over-permissive artifact never enables prediction/recovery.
        (d/_BUNDLE).chmod(0o644)
        with pytest.raises(ValueError):
            _restore(d,f)
        (d/_BUNDLE).chmod(0o600)
        with (d/_BUNDLE).open("ab") as file:
            file.write(b"x")
        with pytest.raises(ValueError):
            _restore(d,f)
    assert views[0]==views[1] and predictions[0]==predictions[1]
    assert results[0]["search"]==results[1]["search"] and results[0]["confirmation"]==results[1]["confirmation"]
    assert results[1]["final"]["candidate_score"] > results[0]["final"]["candidate_score"] + 499000


@pytest.mark.parametrize("mode,code,stage,calls,spent",[
    ("defer-outer",200,"planning",1,()), ("cancel-inner",409,"planning",2,()),
    ("defer-search",200,"search",3,(_SOURCE,)), ("defer-freeze",200,"freeze",4,(_SOURCE,)),
    ("hold",200,"prefinal",5,(_SOURCE,_C)), ("wrong-candidate",409,"prefinal",5,(_SOURCE,_C)),
    ("cancel-prefinal",409,"prefinal",5,(_SOURCE,_C)), ("miss-gate",409,"prefinal",5,(_SOURCE,_C)),
    ("pin-store-failure",409,"report",5,(_SOURCE,_C,_F)),
])
def test_http_no_rearm_on_deferral_hold_cancel_invalid_choice_or_commit_handoff_failure(tmp_path,mode,code,stage,calls,spent):
    d=tmp_path/"fixture"
    f=_arrange(d,mode=mode)
    with TestClient(f.app) as c:
        resp=c.post(PATH)
        out=_public(resp,d)
        assert (resp.status_code,out["stage"],out["status"]) == (code,stage,"deferred" if code==200 else "blocked"),out
        assert not out["fixture_model_available"] and "candidate_score" not in resp.text
        assert c.get(PATH+"/report").status_code==_predict(c).status_code==c.post(PATH).status_code==409
    assert len(f.seen)==f.planner.calls_consumed==calls and not f.images
    assert tuple(n for n in (_SOURCE,_C,_F) if (d/n).is_file()) == spent
    assert (d/_BUNDLE).exists() == (mode=="pin-store-failure")
    fresh=_arrange(d,reuse=True)
    with TestClient(fresh.app) as c:
        assert c.post(PATH).status_code==409 and fresh.seen==[]


def test_public_projection_excludes_receipts_private_names_and_nonfinite_scores():
    raw = dict(status="completed",stage="final",training_objective="mae",rule_id="constant_mean",metric_id="mae",estimator_id="linear_regularized",
               confirmation_policy=dict(direction="minimize",pass_rule="role_review",minimum_gain=None),
               search=dict(search_rows=90,fold_count=3,candidate_mean_score=1,baseline_mean_score=3,
                           raw_example=PRIVATE),confirmation=dict(row_count=30,candidate_score=1.,baseline_score=2),
               final=dict(row_count=40,candidate_score=1.,baseline_score=2),run_pin=PRIVATE)
    assert PRIVATE not in str(_summary(raw))
    for bad in (raw|{"final":raw["final"]|{"candidate_score":float("nan")}},raw|{"rule_id":PRIVATE},raw|{"training_objective":"logloss"},
                raw|{"confirmation_policy":raw["confirmation_policy"]|{"pass_rule":PRIVATE}},
                raw|{"confirmation":raw["confirmation"]|{"row_count":True}}):
        with pytest.raises(ValueError):
            _summary(bad)
