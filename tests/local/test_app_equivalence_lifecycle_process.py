"""Real live host, typed role grants, ephemeral Linux child and invented CSV only."""
from dataclasses import asdict, fields, replace
from hashlib import sha256
import json
from statistics import mean
import sys

import pytest

from harness._artifact_io import json_bytes
from harness.broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningSession
from harness.contracts.common import canonical_json
from harness.equivalence_fixture_authority import EquivalenceFixtureHostPins
from harness.equivalence_fixture_lifecycle_authority import LifecycleHostSession
from harness.equivalence_fixture_lifecycle_controller import EquivalenceFixtureLifecycleController
from harness.model_lab import app_equivalence_lifecycle_process as lp
from test_app_equivalence_fixture_process import _csv
from test_equivalence_fixture_planning_transport import arrange, RoleDriver

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="spawned Linux evaluator")


def _setup(directory, *, cancelled=None, existing=False, poison=None):
    args, o, i = arrange()
    scope = replace(args["scope"], max_calls=5, max_seconds=180)
    planner = EquivalenceFixturePlanningSession(**(args | {"scope":scope, "expected_planning_sha256":scope.planning_sha256}))
    binding_pin = planner.source.binding_sha256
    def rank(groups, domain, seed):
        prefix = canonical_json(dict(schema_version="equivalence-unit-rank.v1", domain=domain,
                                     source_binding_sha256=binding_pin, seed=seed)) + b"\0"
        def weight(k):
            token = sha256(canonical_json(k)).digest()
            return sha256(prefix+token).digest(), token
        return sorted(groups, key=weight)
    # Independent generator/oracle: no implementation partition/score methods.
    groups = [(str(g%5), str(g)) for g in range(100)]  # role selected switch then sensor
    ranked = rank(groups, "outer_holdout", o["plan"]["seed"])
    final = set(ranked[:20])
    dev = rank(ranked[20:], "inner_confirmation", i["plan"]["confirmation_seed"])
    conf = set(dev[:15])
    rows, columns = [], {"confirmation":[], "final":[], "search":[]}
    for rep in range(2):
        for switch,sensor in groups:
            y = 2*int(sensor) + int(switch) + rep
            phase = "confirmation" if (switch,sensor) in conf else "final" if (switch,sensor) in final else "search"
            rows.append((sensor,switch, "CLOSED_TARGET_CANARY" if phase == poison else str(y)))
            columns[phase].append(y)
    raw = _csv(rows)
    if not existing:
        directory.mkdir(mode=0o700)
        f = directory/"source.fixture.csv"
        f.write_bytes(raw); f.chmod(0o600)
    pin = EquivalenceFixtureHostPins("a"*32, "b"*32, scope.planning_sha256, sha256(raw).hexdigest())
    host = LifecycleHostSession(pins=pin, expected_pins_sha256=pin.pins_sha256,
                               planning_session=planner, private_fixture_dir=directory)
    b = planner.run(RoleDriver(o,i))
    permit = host.prepare_intake(expected_binding_sha256=b.binding_sha256)
    params = dict(intake_permit=permit, binding=b, source=planner.source,
        expected_binding_sha256=b.binding_sha256, expected_source_sha256=pin.source_sha256, private_fixture_dir=directory,
        deadline_monotonic=planner.deadline_monotonic, cancelled=cancelled)
    return host, planner, params, columns


def _controller(host, planner, session, release):
    def exchange(raw, **limits):
        req = json.loads(raw)
        if req["schema_name"] == "EquivalenceFixtureSearchTurn":
            names = ["switch","sensor"]
            answer = dict(action="measure", metric_id="mae", rule_id="constant_mean", seed=53,
                confirmation_policy=dict(direction="minimize", pass_rule="role_review", minimum_gain=None),
                experiment=dict(estimator_id="linear_regularized", objective="mse", feature_cols=names, params={"alpha": 0.01},
                    preprocessing={"version":"static-feature-transform.v1", "features":{
                        name:dict(kind="numeric", missing_tokens=[], impute="reject", constant=None) for name in names}}))
        else:
            choose = {"EquivalenceFixtureFreezeTurn":"freeze", "EquivalenceFixturePrefinalTurn":"evaluate_final"}
            answer = dict(action=choose[req["schema_name"]], candidate_id=req["context"]["candidate_id"])
        return json_bytes(dict(request_id=req["request_id"], request_sha256=req["request_sha256"], raw_response=json.dumps(answer)))
    return EquivalenceFixtureLifecycleController(host_session=host, planning_session=planner, evaluator_session=session,
        release=release, search_exchange=exchange, freeze_exchange=exchange, prefinal_exchange=exchange)


def test_same_child_keeps_source_after_search_then_authentic_rows_and_two_aggregates(tmp_path, monkeypatch):
    d = tmp_path/"fixture"
    h, p, cfg, truth = _setup(d)
    # Spawn imports fresh. Neither sensitive operation may take place in parent.
    from harness.model_lab import declarative_equivalence_fixture_frozen as frozen
    monkeypatch.setattr(lp.intake, "_read_body", lambda *_: pytest.fail("parent opened source"))
    monkeypatch.setattr(frozen, "score_fixture_frozen", lambda *_: pytest.fail("parent scored rows"))
    ev = lp.SyntheticEquivalenceLifecycleSession(**cfg)
    release = ev.acquire()
    ctrl = _controller(h,p,ev,release)
    try:
        f = d/"source.fixture.csv"
        f.rename(d/"fixture-after-body-acquisition.csv")  # prove no reopen for either later score
        assert ev._proc.is_alive() and not any((d/m).exists() for m in lp._PHASE_MARKERS.values())
        public = ctrl.run().public_summary()
        assert public["status"] == "completed" and ev._proc is None
        c, final = (ev._receipts[k][0] for k in ("confirmation","final"))
        assert final.artifact_sha256 == c.artifact_sha256 and final.grant_sha256 != c.grant_sha256
        assert final.previous_receipt_sha256 == c.receipt_sha256 and c.previous_receipt_sha256 is None
        for receipt in (c,final):
            ys = truth[receipt.phase]
            assert receipt.rows == len(ys) and receipt.metric == "mae"
            assert receipt.model_score == pytest.approx(.5, abs=.01)
            assert receipt.baseline_score == pytest.approx(mean(abs(y-mean(truth["search"])) for y in ys))
            assert ev.verify_measurement(receipt) is receipt
            assert len(json_bytes(asdict(receipt))) <= lp._RECEIPT_LIMIT
            assert {f.name for f in fields(receipt)} == {
                "phase","metric","model_score","baseline_score","rows","artifact_sha256",
                "search_projection_sha256","grant_sha256","previous_receipt_sha256"}
            assert (d/lp._PHASE_MARKERS[receipt.phase]).read_bytes() == b""
            with pytest.raises(lp.LifecycleEvaluatorRejected):
                ev.verify_measurement(replace(receipt))
        object.__setattr__(final, "rows", final.rows+1)
        with pytest.raises(lp.LifecycleEvaluatorRejected):
            ev.verify_measurement(final)
        with pytest.raises(ValueError): ev.acquire()
        with pytest.raises(ValueError): ev.finalize(artifact=b"",permit=None)
    finally:
        ev.close()


@pytest.mark.parametrize("phase", ["confirmation","final"])
def test_cancel_after_durable_spend_no_receipt_and_no_phase_retry(tmp_path, phase):
    d = tmp_path/"fixture"
    marker = d/lp._PHASE_MARKERS[phase]
    h,p,cfg,_ = _setup(d, cancelled=marker.exists)
    ev = lp.SyntheticEquivalenceLifecycleSession(**cfg)
    release = ev.acquire()
    with pytest.raises(lp.LifecycleEvaluatorRejected):
        _controller(h,p,ev,release).run()
    assert marker.read_bytes() == b"" and phase not in ev._receipts and ev._proc is None
    assert (d/lp._PHASE_MARKERS["final"]).exists() == (phase == "final")
    with pytest.raises(lp.LifecycleEvaluatorRejected):
        ev.acquire()
    # A different timeline/host cannot reopen the same spent source, even if the original file is still intact.
    _,_,cfg2,_ = _setup(d,existing=True)
    with pytest.raises(lp.LifecycleEvaluatorRejected):
        lp.SyntheticEquivalenceLifecycleSession(**cfg2).acquire()


def test_final_bad_value_remains_spent_does_not_publish_partial_values(tmp_path):
    d = tmp_path/"fixture"
    h,p,cfg,_ = _setup(d, poison="final")
    ev = lp.SyntheticEquivalenceLifecycleSession(**cfg)
    release = ev.acquire()
    with pytest.raises(lp.LifecycleEvaluatorRejected) as failure:
        _controller(h,p,ev,release).run()
    assert str(d) not in str(failure.value) and "CANARY" not in str(failure.value)
    assert set(ev._receipts) == {"confirmation"} and (d/lp._PHASE_MARKERS["final"]).read_bytes() == b""
    assert ev._proc is None


def test_changed_artifact_after_authorization_does_not_open_scoring(tmp_path,monkeypatch):
    d = tmp_path/"fixture"
    h,p,cfg,_ = _setup(d)
    ev = lp.SyntheticEquivalenceLifecycleSession(**cfg)
    release = ev.acquire()
    confirm = ev.confirm
    monkeypatch.setattr(ev, "confirm", lambda *, artifact, permit: confirm(artifact=artifact+b" ",permit=permit))
    with pytest.raises(lp.LifecycleEvaluatorRejected):
        _controller(h,p,ev,release).run()
    assert ev._receipts == {} and all(not (d/name).exists() for name in lp._PHASE_MARKERS.values())


def test_changed_prebody_source_pin_leaves_original_directory_unopened(tmp_path,monkeypatch):
    d = tmp_path/"fixture"
    _,_,cfg,_ = _setup(d)
    def forbidden(*args): pytest.fail("no process start allowed")
    monkeypatch.setattr(lp.multiprocessing, "get_context", forbidden)
    with pytest.raises(lp.LifecycleEvaluatorRejected):
        lp.SyntheticEquivalenceLifecycleSession(**(cfg|{"expected_source_sha256":"f"*64})).acquire()
    assert sorted(f.name for f in d.iterdir()) == ["source.fixture.csv"]


def test_deadline_on_idle_child_cannot_deliver_or_score(tmp_path, monkeypatch):
    d = tmp_path/"fixture"
    h,p,cfg,_ = _setup(d)
    ev = lp.SyntheticEquivalenceLifecycleSession(**cfg)
    release = ev.acquire()
    import harness.broker.equivalence_fixture_planning_transport as t
    monkeypatch.setattr(t,"monotonic",lambda:p.deadline_monotonic+1)
    try:
        with pytest.raises(ValueError):
            _controller(h,p,ev,release).run()
        assert all(not (d/name).exists() for name in lp._PHASE_MARKERS.values())
    finally:
        ev.close()


def test_stale_serialized_intake_command_rejected_before_any_body_or_spawn(tmp_path, monkeypatch):
    d = tmp_path/"fixture"
    _,_,cfg,_ = _setup(d)
    ev = lp.SyntheticEquivalenceLifecycleSession(**cfg)
    # Simulate a stale queued command whose properties no longer agree with
    # the admitted original fixture host. Even the *other* directory is private.
    other = tmp_path/"other-invented"
    other.mkdir(mode=0o700)
    cmd = json.loads(ev._config)
    ev._config = json_bytes(cmd | {"directory":str(other)})
    def forbidden(*args): pytest.fail("no process start allowed")
    monkeypatch.setattr(lp.multiprocessing,"get_context",forbidden)
    with pytest.raises(lp.LifecycleEvaluatorRejected):
        ev.acquire()
    assert sorted(f.name for f in d.iterdir()) == ["source.fixture.csv"] and not list(other.iterdir())
