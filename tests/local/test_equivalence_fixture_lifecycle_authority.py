"""Authority tests on invented fixtures only. No production ledgers or external dispatch."""
from copy import copy
from dataclasses import replace
from unittest.mock import patch

import pytest

from harness.broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningSession
from harness.equivalence_fixture_authority import EquivalenceFixtureHostSession
from harness.equivalence_fixture_lifecycle_authority import LifecycleHostSession
from harness.model_lab.app_equivalence_lifecycle_process import SyntheticEquivalenceLifecycleSession
from test_equivalence_fixture_host_authority import _setup


pytestmark = pytest.mark.local_contract


def configured(directory, *, stop=None, cap=5):
    old, raw, config, exchange = _setup(directory, stop=stop)
    scope = replace(old.scope, max_calls=cap)
    planner = EquivalenceFixturePlanningSession(source=old.source, scope=scope, expected_planning_sha256=scope.planning_sha256,
        publisher_descriptor=old.publisher_descriptor, descriptor=old.descriptor,
        accepted_goal="Compare classifiers on unseen full predictor tuples.", research_mode="team", cancelled=stop)
    pins = replace(config["pins"], planning_sha256=scope.planning_sha256)
    config.update(pins=pins, expected_pins_sha256=pins.pins_sha256, planning_session=planner)
    return planner, raw, config, exchange


def armed(directory, *, stop=None):
    planner, raw, config, exchange = configured(directory, stop=stop)
    host = LifecycleHostSession(**config)
    binding = planner.run(exchange)
    permit = host.prepare_intake(expected_binding_sha256=binding.binding_sha256)
    args = dict(intake_permit=permit, source=planner.source, binding=binding,
        expected_binding_sha256=binding.binding_sha256, expected_source_sha256=config["pins"].source_sha256,
        private_fixture_dir=directory, deadline_monotonic=planner.deadline_monotonic)
    return host, planner, raw, args


def test_lifecycle_requires_explicit_early_adoption_and_original_budget(tmp_path):
    under, _, low, _ = configured(tmp_path, cap=4)
    with pytest.raises(ValueError, match="budget"): LifecycleHostSession(**low)
    assert under.calls_consumed == 0
    planner, _, config, _ = configured(tmp_path)
    host = LifecycleHostSession(**config)
    for cls in (LifecycleHostSession, EquivalenceFixtureHostSession):
        with pytest.raises(ValueError): cls(**config)
    with pytest.raises(TypeError): copy(host)
    with pytest.raises(ValueError): host.__init__(**config)
    late, _, late_cfg, exchange = configured(tmp_path)
    late.run(exchange)
    with pytest.raises(ValueError): LifecycleHostSession(**late_cfg)
    assert list(tmp_path.iterdir()) == []


def test_stage11_cannot_extend_ledger_or_retag_stage11_permit(tmp_path):
    planner, _, cfg, exchange = configured(tmp_path)
    stage11 = EquivalenceFixtureHostSession(**cfg)
    binding = planner.run(exchange)
    permit = stage11.prepare_intake(expected_binding_sha256=binding.binding_sha256)
    with pytest.raises(ValueError): LifecycleHostSession(**cfg)
    with pytest.raises(ValueError):
        SyntheticEquivalenceLifecycleSession(intake_permit=permit, source=planner.source, binding=binding,
            expected_binding_sha256=binding.binding_sha256, expected_source_sha256=cfg["pins"].source_sha256,
            private_fixture_dir=tmp_path, deadline_monotonic=planner.deadline_monotonic)
    planner.charge_worker_call(binding.binding_sha256)
    with pytest.raises(ValueError):
        planner.charge_lifecycle_call(binding.binding_sha256, "freeze", host_session=stage11)
    assert planner.calls_consumed == 3 and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("swapped", ["directory", "source", "plan", "deadline"])
def test_prebody_permit_accepts_only_original_host_child_no_retry(tmp_path, swapped):
    host, planner, _, args = armed(tmp_path)
    alter = {"directory": {"private_fixture_dir": tmp_path/"other"}, "source": {"expected_source_sha256":"1"*64},
             "plan":{"binding":replace(args["binding"])}, "deadline":{"deadline_monotonic":args["deadline_monotonic"]-1}}
    with patch("multiprocessing.get_context") as spawn:
        with pytest.raises(ValueError): SyntheticEquivalenceLifecycleSession(**(args | alter[swapped])).acquire()
        with pytest.raises(ValueError): SyntheticEquivalenceLifecycleSession(**args).acquire()
        spawn.assert_not_called()
    assert list(tmp_path.iterdir()) == [] and planner.calls_consumed == 2


def test_original_planner_cannot_be_debited_twice_or_in_wrong_order(tmp_path):
    host, planner, _, args = armed(tmp_path)
    pin = args["expected_binding_sha256"]
    charge = lambda name: planner.charge_lifecycle_call(pin, name, host_session=host)
    with pytest.raises(ValueError): charge("freeze")
    planner.charge_worker_call(pin)
    with pytest.raises(ValueError): charge("prefinal")
    with pytest.raises(ValueError): planner.charge_lifecycle_call(pin, "freeze", host_session=object())
    assert planner.calls_consumed == 3
    charge("freeze")
    with pytest.raises(ValueError): charge("freeze")
    charge("prefinal")
    with pytest.raises(ValueError): charge("prefinal")
    assert planner.calls_consumed == 5 and planner.remaining_calls == 0


def test_cancellation_and_forced_deadline_before_source(tmp_path):
    stopped = [False]
    _, _, _, args = armed(tmp_path, stop=lambda: stopped[0])
    ev = SyntheticEquivalenceLifecycleSession(**args)
    stopped[0] = True
    with patch("multiprocessing.get_context") as spawn:
        with pytest.raises(ValueError): ev.acquire()
        spawn.assert_not_called()
    _, planner, _, args = armed(tmp_path)
    ev = SyntheticEquivalenceLifecycleSession(**args)
    with patch("harness.broker.equivalence_fixture_planning_transport.monotonic", return_value=planner.deadline_monotonic + 1):
        with patch("multiprocessing.get_context") as spawn:
            with pytest.raises(ValueError): ev.acquire()
            spawn.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_child_grants_separate_and_nontransferable_through_real_fixture(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from test_studio_equivalence_lifecycle_fixture_e2e import _arrange, PATH

    f = _arrange(tmp_path / "isolated")
    observed = []
    authorize = LifecycleHostSession.authorize
    def probe(host, phase, **kw):
        ev = kw["evaluator_session"]
        if phase == "confirmation":
            with pytest.raises(ValueError):
                authorize(host, "final", **kw)
        permit = authorize(host, phase, **kw)
        with pytest.raises(ValueError):
            authorize(host, phase, **kw)
        with pytest.raises(ValueError):
            permit.check_live(evaluator_session=ev)
        with pytest.raises(TypeError):
            copy(permit)
        with pytest.raises(ValueError):
            replace(permit, _host=object())
        with pytest.raises(ValueError):
            replace(permit).consume(evaluator_session=ev, phase=phase, artifact_sha256=permit.artifact_sha256)
        with pytest.raises(ValueError):
            permit.consume(evaluator_session=object(), phase=phase, artifact_sha256=permit.artifact_sha256)
        observed.append((permit, ev))
        return permit
    monkeypatch.setattr(LifecycleHostSession, "authorize", probe)
    with TestClient(f.app) as client:
        r = client.post(PATH)
    assert r.status_code == 200 and r.json()["status"] == "completed", r.text
    (first, ev), (second, _) = observed
    assert first.phase == "confirmation" and second.phase == "final"
    assert first.artifact_sha256 == second.artifact_sha256 and first.measurement_sha256 == second.measurement_sha256
    assert first.selection_sha256 == second.selection_sha256 and second.decision_sha256 != first.decision_sha256
    assert first.grant_sha256 != second.grant_sha256 and first.previous_receipt_sha256 is None
    assert len(second.previous_receipt_sha256) == 64
    for grant in (first, second):
        with pytest.raises(ValueError): grant.check_live(evaluator_session=ev)
        with pytest.raises(ValueError): grant.consume(evaluator_session=ev, phase=grant.phase, artifact_sha256=grant.artifact_sha256)


@pytest.mark.parametrize("swap", ["copied_confirmation", "changed_artifact", "changed_measurement", "changed_candidate"])
def test_host_rechecks_confirmation_and_original_frozen_identity_even_after_role_accept(tmp_path, monkeypatch, swap):
    from fastapi.testclient import TestClient
    from harness.equivalence_fixture_lifecycle_controller import EquivalenceFixtureLifecycleController
    from test_studio_equivalence_lifecycle_fixture_e2e import _arrange, PATH, _C, _F

    d = tmp_path / "isolated"
    f = _arrange(d)
    verify = EquivalenceFixtureLifecycleController.verify_live
    def crossed(ctrl, stage, **kwargs):
        v = verify(ctrl, stage, **kwargs)
        if stage == "final":
            if swap == "copied_confirmation":
                v["confirmation"] = replace(v["confirmation"])
            else:
                field = {"changed_artifact": "frozen_sha256", "changed_measurement": "measurement_sha256",
                         "changed_candidate": "candidate_id"}[swap]
                v[field] = "9"*64
        return v
    monkeypatch.setattr(EquivalenceFixtureLifecycleController, "verify_live", crossed)
    with TestClient(f.app) as c:
        r = c.post(PATH)
        assert r.status_code == 409 and r.json()["stage"] == "final", r.text
        assert c.post(PATH).status_code == 409 and c.get(PATH + "/report").status_code == 409
    assert (d/_C).is_file() and not (d/_F).exists() and not f.images and f.planner.calls_consumed == 5
