"""Invented-only authority, including a genuine disposable child. No provider or real source."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import asdict, replace
from hashlib import sha256
import json
import pickle
from unittest.mock import patch

import pytest

from harness.broker.equivalence_fixture_planning_transport import (
    EquivalenceFixturePlanningScope, EquivalenceFixturePlanningSession,
)
from harness.contracts.common import canonical_json, canonical_sha256
from harness.equivalence_fixture_authority import EquivalenceFixtureHostPins, EquivalenceFixtureHostSession
from harness.model_lab.app_equivalence_fixture_process import SyntheticEquivalenceFixtureSession
from harness.source_intake_reservation import ApprovedSource
from harness.studio import assessment_scope_sha256
from test_declarative_equivalence_search_view import docs, plans, records, wire


def _setup(directory, *, stop=None):
    # Invent the expected digest before planning. Never open a fixture body to calculate it.
    raw = wire(records())
    d = docs()
    pub = d["publisher_descriptor"]
    source = ApprovedSource("synthetic:mark", "synthetic:edition", (), "https://mark.invalid/invented.csv",
                            pub.descriptor_sha256, "9"*64)
    desc = d["descriptor"].model_copy(update={"source_binding_sha256": source.binding_sha256})
    goal = "Compare classifiers on unseen full predictor tuples."
    scope = EquivalenceFixturePlanningScope(source.binding_sha256, desc.descriptor_sha256, canonical_sha256(goal),
        assessment_scope_sha256(goal, "team"), "synthetic-model", "ultra", 3, 120, 4096)
    planner = EquivalenceFixturePlanningSession(source=source, scope=scope, expected_planning_sha256=scope.planning_sha256,
        publisher_descriptor=pub, descriptor=desc, accepted_goal=goal, research_mode="team", cancelled=stop)
    pins = EquivalenceFixtureHostPins("1"*32, "2"*32, scope.planning_sha256, sha256(raw).hexdigest())
    outer, inner = plans({"expected_descriptor_sha256":desc.descriptor_sha256})
    def exchange(inp, **kwargs):
        request = json.loads(inp)
        plan = outer.model_dump(mode="json") if request["schema_name"] == "EquivalenceOuterProposal" else asdict(inner)
        answer = canonical_json(dict(action="propose", plan=plan, reason="Invented fixture contract.")).decode()
        return canonical_json(dict(request_id=request["request_id"], request_sha256=request["request_sha256"],
                                   raw_response=answer))
    host_config = dict(pins=pins, expected_pins_sha256=pins.pins_sha256, planning_session=planner,
                       private_fixture_dir=directory)
    return planner, raw, host_config, exchange


def _armed(directory, *, stop=None):
    planner, raw, host_config, exchange = _setup(directory, stop=stop)
    host = EquivalenceFixtureHostSession(**host_config)
    binding = planner.run(exchange)
    permit = host.prepare_intake(expected_binding_sha256=binding.binding_sha256)
    return planner, raw, host, dict(intake_permit=permit, source=planner.source, binding=binding,
        expected_binding_sha256=binding.binding_sha256, expected_source_sha256=host_config["pins"].source_sha256,
        private_fixture_dir=directory, deadline_monotonic=planner.deadline_monotonic)


def test_host_must_pin_before_callback_and_does_not_adopt_an_earlier_session(tmp_path):
    planner, _, config, exchange = _setup(tmp_path)
    for invalid in ({"expected_pins_sha256": "9"*64}, {"private_fixture_dir": "../other"}):
        with pytest.raises(ValueError):
            EquivalenceFixtureHostSession(**(config | invalid))
    assert planner.calls_consumed == 0
    h = EquivalenceFixtureHostSession(**config)
    with pytest.raises(ValueError):
        EquivalenceFixtureHostSession(**config)
    planner.run(exchange)
    with pytest.raises(TypeError):
        copy(h)
    with pytest.raises(ValueError):
        h.__init__(**config)
    # Separate live planner with valid plans, but no host designated before the first call.
    late, _, late_config, callback = _setup(tmp_path)
    old_binding = late.run(callback)
    partial = EquivalenceFixtureHostSession.__new__(EquivalenceFixtureHostSession)
    with pytest.raises(ValueError):
        partial.__init__(**late_config)
    with pytest.raises(ValueError):
        partial.prepare_intake(expected_binding_sha256=old_binding.binding_sha256)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("swap", ["body", "directory", "deadline", "binding"])
def test_mismatched_evaluator_cannot_spawn_open_or_retry_with_same_permit(tmp_path, swap):
    planner, _, host, config = _armed(tmp_path)
    state = dict(config)
    if swap == "binding":
        state["binding"] = replace(config["binding"])  # equivalent transcripts/digests still not the live chain
    elif swap == "body":
        state["expected_source_sha256"] = "8"*64
    elif swap == "deadline":
        state["deadline_monotonic"] -= 1
    else:
        state["private_fixture_dir"] = tmp_path/"different"
    with patch("multiprocessing.get_context") as spawn:
        with pytest.raises(ValueError): SyntheticEquivalenceFixtureSession(**state).acquire()
        with pytest.raises(ValueError): SyntheticEquivalenceFixtureSession(**config).acquire()
        spawn.assert_not_called()
    with pytest.raises(ValueError): host.prepare_intake(expected_binding_sha256=config["expected_binding_sha256"])
    assert planner.calls_consumed == 2
    assert list(tmp_path.iterdir()) == []


def test_cancelled_after_plans_blocks_child(tmp_path):
    stopped = [False]
    _, _, _, config = _armed(tmp_path, stop=lambda: stopped[0])
    evaluator = SyntheticEquivalenceFixtureSession(**config)
    stopped[0] = True
    with patch("multiprocessing.get_context") as spawn:
        with pytest.raises(ValueError): evaluator.acquire()
        spawn.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_only_exact_child_release_issues_one_search_claim_in_original_budget(tmp_path):
    stopped = [False]
    planner, raw, host, config = _armed(tmp_path, stop=lambda: stopped[0])
    permit = config["intake_permit"]
    with pytest.raises(TypeError): pickle.dumps(permit)
    disk = tmp_path/"source.fixture.csv"
    disk.write_bytes(raw)
    disk.chmod(0o600)
    with patch("multiprocessing.get_context") as spawn:
        with pytest.raises(ValueError):
            SyntheticEquivalenceFixtureSession(**(config | {"intake_permit":replace(permit)})).acquire()
        spawn.assert_not_called()
    evaluator = SyntheticEquivalenceFixtureSession(**config)
    release = evaluator.acquire()
    args = dict(release=release, evaluator_session=evaluator)
    a = host.issue(**args)
    assert a.binding_sha256 == config["binding"].binding_sha256 and a.fixture_only and not a.official_action_authorized
    assert a.search_projection_sha256 == release.commitment.search_projection_sha256
    assert a.nested_receipt_sha256 == release.commitment.nested_receipt_sha256
    assert a.outer_derivation_sha256 == release.commitment.outer_derivation_sha256
    assert a.release_commitment_sha256 == canonical_sha256(asdict(release.commitment))
    with pytest.raises(ValueError): host.verify(replace(a), **args)
    with pytest.raises(ValueError): host.verify(a, **(args | {"release": replace(release)}))
    with pytest.raises(ValueError): host.issue(**args)
    def attempt():
        try:
            return host.claim_worker(a, **args)
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attempt(), range(2)))
    assert sum(v is release.search_view for v in results) == 1 and results.count(None) == 1
    assert set(release.search_view.__slots__).isdisjoint(
        {"holdout_csv", "confirmation_csv", "sidecar", "development_csv", "source", "labels"})
    planner.charge_worker_call(a.binding_sha256)
    assert planner.remaining_calls == 0 and host.verify(a, **args) is a
    stopped[0] = True
    with pytest.raises(ValueError):
        host.verify(a, **args)
