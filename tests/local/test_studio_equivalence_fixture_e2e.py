"""Closed HTTP fixture with invented rows, in-memory scripted roles and a real Search fit.

The independent assignment oracle below belongs to the synthetic test generator,
not the app, and never runs on a dataset. No provider or operational evaluator.
"""
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from statistics import mean
import sys
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from harness._artifact_io import json_bytes
from harness.broker.equivalence_fixture_planning_transport import (
    EquivalenceFixturePlanningScope, EquivalenceFixturePlanningSession,
)
from harness.contracts.common import canonical_json, canonical_sha256
from harness.equivalence_fixture_authority import EquivalenceFixtureHostPins
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from harness.model_lab.declarative_equivalence_plan import EquivalenceDescriptor
from harness.source_intake_reservation import ApprovedSource
from harness.studio import assessment_scope_sha256
from harness.studio_equivalence_fixture import PATH, _measurement, create_synthetic_equivalence_fixture_app


pytestmark = pytest.mark.local_contract
linux_child = pytest.mark.skipif(sys.platform != "linux", reason="requires the guarded Linux fixture child")
SCOPE = "unseen_full_predictor_tuples_only"
GOAL = "Compare estimates for observations with unseen complete predictor tuples only."
HEADER = ["height", "width", "result", "private_note"]
PRIVATE = "CANARY_PRIVATE_DIAGNOSTIC"
POISON = "NOT_A_NUMERIC_TARGET_CANARY"


def _catalog():
    pub = CombinedPublisherDescriptor.model_validate(dict(schema_version="combined-publisher-descriptor.v2",
        table_id="input", columns=[dict(name=n, role=r, data_type=t, unit=None)
            for n, r, t in zip(HEADER, ("input", "input", "outcome", "metadata"),
                               ("number", "number", "number", "text"), strict=True)],
        documented_grain_keys=[], documented_group_keys=[], observation_description=None,
        documented_independence_basis=dict(kind="unknown", description=None)))
    source = ApprovedSource("synthetic:shapes", "synthetic:edition", (), "https://fixture.invalid/shapes.csv",
                            pub.descriptor_sha256, canonical_sha256("synthetic-normalized-csv"))
    desc = EquivalenceDescriptor(schema_version="equivalence-descriptor.v1", publisher_descriptor_sha256=pub.descriptor_sha256,
        source_binding_sha256=source.binding_sha256, approved_predictor_cols=HEADER[:2], comparison="exact_csv_lexical",
        scope=SCOPE)
    return pub, source, desc


def _source(binding, variant):
    # Rank the invented physical tuples independently of the implementation's
    # sidecar/partition or projection. Change *only* the named compartments.
    def rank(values, seed, domain):
        prefix = canonical_json(dict(schema_version="equivalence-unit-rank.v1", domain=domain,
                                     source_binding_sha256=binding, seed=seed)) + b"\0"
        def key(group):
            token = sha256(canonical_json(list(group))).digest()
            return sha256(prefix + token).digest(), token
        return sorted(values, key=key)
    groups = [(str(g), str(g % 7)) for g in range(80)]
    ranked = rank(groups, 31, "outer_holdout")
    final = set(ranked[:20])
    dev = rank(set(groups) - final, 37, "inner_confirmation")
    confirmation = set(dev[:15])
    search = rank(set(dev) - confirmation, 57, "search_folds")
    assert len(search) == 45 and not set(search) & (final | confirmation)
    rows = []
    for i in range(2):
        for h, w in groups:
            group = (h, w)
            held = group in final or group in confirmation
            label = str(3*int(h) + 2*int(w) + 1 + i)
            if (variant == "held-poison" and held) or (variant == "search-poison" and not held):
                label = POISON
            rows.append([h, w, label, f"RAW_OBSERVATION_CANARY_{h}_{i}"])
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(HEADER)
    writer.writerows(rows)
    expected = None
    if variant != "search-poison":
        fold_mae = []
        for k in range(3):
            valid = set(search[k::3])
            train = set(search) - valid
            constant = mean(float(y) for a,b,y,_ in rows if (a,b) in train)
            fold_mae.append(mean(abs(float(y) - constant) for a,b,y,_ in rows if (a,b) in valid))
        expected = mean(fold_mae)
    return buf.getvalue().encode(), expected


def _design():
    return dict(action="measure", metric_id="mae", rule_id="constant_mean", seed=831,
        experiment={"estimator_id": "linear_regularized", "objective": "mse", "feature_cols": HEADER[:2],
                    "params": {"alpha": 0.1}, "preprocessing": {"version": "static-feature-transform.v1",
                    "features": {c: dict(kind="numeric", missing_tokens=[], impute="reject", constant=None)
                                 for c in HEADER[:2]}}})


@dataclass
class Fixture:
    app: object
    planner: object
    seen: list
    source_pin: str
    expected_baseline: float | None


def _arrange(directory, *, mode="measured", variant="original", pin_override=None, reuse=False):
    pub, source, desc = _catalog()
    raw, expected = _source(source.binding_sha256, variant)
    if not reuse:
        directory.mkdir(mode=0o700)
        if mode not in {"defer-outer", "defer-inner", "cancel-inner", "changed-inner"}:
            file = directory / "source.fixture.csv"
            file.write_bytes(raw)
            file.chmod(0o600)
    stop = Event()
    scope = EquivalenceFixturePlanningScope(source.binding_sha256, desc.descriptor_sha256, canonical_sha256(GOAL),
        assessment_scope_sha256(GOAL, "team"), "fixture-planner", "high", 3, 120, 16384)
    planner = EquivalenceFixturePlanningSession(scope=scope, expected_planning_sha256=scope.planning_sha256,
        source=source, publisher_descriptor=pub, descriptor=desc, accepted_goal=GOAL, research_mode="team",
        cancelled=stop.is_set)
    actual_pin = sha256(raw).hexdigest()
    pins = EquivalenceFixtureHostPins(uuid4().hex, uuid4().hex, scope.planning_sha256, pin_override or actual_pin)
    seen = []

    def exchange(request_bytes, **limits):
        req = json.loads(request_bytes)
        seen.append(req)
        schema = req["schema_name"]
        if schema in {"EquivalenceOuterProposal", "EquivalenceInnerProposal"}:
            if mode == ("defer-outer" if schema == "EquivalenceOuterProposal" else "defer-inner"):
                answer = dict(action="defer", plan=None, reason=PRIVATE)
            else:
                if schema == "EquivalenceOuterProposal":
                    plan = dict(schema_version="equivalence-plan.v1", descriptor_sha256=desc.descriptor_sha256,
                                task="regression", target_col="result", tuple_cols=HEADER[:2], fraction_numerator=1,
                                fraction_denominator=4, seed=31, conflict_policy="retain_all_rows")
                else:
                    context = json.loads(req["messages"][-1][1])
                    plan = dict(schema_version="equivalence-inner-plan.v1", outer_plan_sha256=context["outer_plan_sha256"],
                                confirmation_numerator=1, confirmation_denominator=4,
                                confirmation_seed=37, n_splits=3, search_seed=57)
                    if mode == "cancel-inner":
                        stop.set()
                    if mode == "changed-inner":
                        plan["outer_plan_sha256"] = "f" * 64
                answer = dict(action="propose", plan=plan, reason="Explicit synthetic proposal.")
        else:
            assert schema == "EquivalenceFixtureSearchTurn"
            if mode == "defer-search":
                answer = dict(action="defer", metric_id=None, rule_id=None, seed=None, experiment=None)
            else:
                answer = _design()
        return json_bytes({"request_id": req["request_id"], "request_sha256": req["request_sha256"],
                           "raw_response": json.dumps(answer)})

    app = create_synthetic_equivalence_fixture_app(planning_session=planner, pins=pins,
        expected_pins_sha256=pins.pins_sha256, private_fixture_dir=directory, planning_exchange=exchange,
        search_exchange=exchange)
    return Fixture(app, planner, seen, actual_pin, expected)


def _public(response, directory):
    assert response.headers["cache-control"] == "no-store"
    for cut in (PRIVATE, POISON, "RAW_OBSERVATION_CANARY_", str(directory), "height", "private_note", "sha256"):
        assert cut not in response.text
    public = response.json()
    assert public["synthetic_only"] is True and public["split_claim"] == SCOPE
    assert public["official_evaluation"] is public["provider_verified"] is public["saved_model"] is False
    assert public["counts_toward_100"] is False and public["usage_accounting"] == "unknown"
    return public


@linux_child
def test_http_runs_real_search_fit_and_matches_independent_group_fold_baseline(tmp_path):
    f = _arrange(tmp_path / "invented")
    assert {r.path for r in f.app.routes} == {PATH}
    with TestClient(f.app) as c:
        assert _public(c.get(PATH), tmp_path)["status"] == "ready"
        for url, kwargs in [(PATH+"?x=1", {}), (PATH, {"headers":{"Origin":"https://other.invalid"}}),
                            (PATH, {"json":{"fixture_dir":"/tmp/not-authorized","mode":"final"}})]:
            assert c.post(url, **kwargs).status_code == 400
        assert not f.seen
        result = c.post(PATH)
        out = _public(result, tmp_path)
        assert (result.status_code, out["status"], out["stage"]) == (200, "search_measured", "search"), out
        assert (out["metric_id"], out["rule_id"], out["estimator_id"]) == ("mae", "constant_mean", "linear_regularized")
        assert (out["search_rows"], out["fold_count"]) == (90, 3)
        assert out["baseline_mean_score"] == pytest.approx(f.expected_baseline)
        assert 0 < out["candidate_mean_score"] < 2 < out["baseline_mean_score"]
        assert c.get(PATH).json() == out and c.post(PATH).status_code == 409
        for route in ["final", "confirmation", "predict", "source", "report"]:
            assert c.post(PATH+"/"+route).status_code == 404
    assert [r["schema_name"] for r in f.seen] == ["EquivalenceOuterProposal", "EquivalenceInnerProposal",
                                                  "EquivalenceFixtureSearchTurn"]
    assert f.planner.calls_consumed == 3 and len({r["request_id"] for r in f.seen}) == 3
    for cut in (POISON, "RAW_OBSERVATION_CANARY_", "private_note", str(tmp_path), f.source_pin):
        assert cut not in json.dumps(f.seen)


@pytest.mark.parametrize("mode,calls,status", [("defer-outer", 1, "deferred"), ("defer-inner", 2, "deferred"),
                                               ("cancel-inner", 2, "blocked"), ("changed-inner", 2, "blocked")])
def test_no_evaluator_for_prebody_deferral_cancel_or_wrong_parent_pin(tmp_path, monkeypatch, mode, calls, status):
    f = _arrange(tmp_path/"invented", mode=mode)
    reached = []
    def must_not_construct(*args, **kwargs):
        reached.append(True)
        raise AssertionError("source boundary reached")
    monkeypatch.setattr("harness.studio_equivalence_fixture.SyntheticEquivalenceFixtureSession", must_not_construct)
    with TestClient(f.app) as c:
        result = c.post(PATH)
        out = _public(result, tmp_path)
        assert result.status_code == (200 if status == "deferred" else 409)
        assert (out["stage"], out["status"]) == ("planning", status)
        assert "candidate_mean_score" not in out and c.post(PATH).status_code == 409
    assert f.planner.calls_consumed == len(f.seen) == calls and reached == []


@linux_child
def test_incorrect_preprovisioned_source_pin_never_reaches_search(tmp_path):
    f = _arrange(tmp_path/"invented", pin_override="f"*64)
    with TestClient(f.app) as c:
        response = c.post(PATH)
        out = _public(response, tmp_path)
        assert (response.status_code, out["stage"], out["status"]) == (409, "source_intake", "blocked")
        assert c.post(PATH).status_code == 409 and len(f.seen) == 2
    # Even a fresh host with the correct body pin cannot reopen this same already
    # reserved directory after a failed check. This is not a cross-host registry.
    fresh = _arrange(tmp_path/"invented", reuse=True)
    with TestClient(fresh.app) as c:
        second = c.post(PATH)
        assert second.status_code == 409 and _public(second, tmp_path)["stage"] == "source_intake"
        assert len(fresh.seen) == 2


@linux_child
def test_role_can_defer_search_without_default_estimator_or_report(tmp_path):
    f = _arrange(tmp_path/"invented", mode="defer-search")
    with TestClient(f.app) as c:
        response = c.post(PATH)
        out = _public(response, tmp_path)
        assert (response.status_code, out["stage"], out["status"]) == (200, "search", "deferred")
        assert "candidate_mean_score" not in out and "estimator_id" not in out
    assert len(f.seen) == 3


@linux_child
def test_poisoned_confirmation_and_final_do_not_change_search_facts_or_measurements(tmp_path, monkeypatch):
    # Observe private commitments at a verified boundary only in the test. The
    # HTTP surface has no mechanism to request a receipt, projection or replay.
    from harness.model_lab.app_equivalence_fixture_process import SyntheticEquivalenceFixtureSession
    acquire = SyntheticEquivalenceFixtureSession.acquire
    signals = []
    def observe(self):
        release = acquire(self)
        stamp = self.verify_returned_release(release)
        signals.append((stamp.body_sha256, stamp.outer_derivation_sha256, stamp.nested_receipt_sha256,
                        stamp.search_projection_sha256, release.search_view.search_sha256))
        return release
    monkeypatch.setattr(SyntheticEquivalenceFixtureSession, "acquire", observe)
    results = []
    for variant in ("original", "held-poison", "search-poison"):
        f = _arrange(tmp_path/variant, variant=variant)
        with TestClient(f.app) as c:
            response = c.post(PATH)
            out = _public(response, tmp_path)
            if variant == "search-poison":
                assert (response.status_code, out["stage"], out["status"]) == (409, "search", "blocked")
            else:
                assert (response.status_code, out["status"]) == (200, "search_measured"), out
                results.append((out, f.seen[-1]["context"]["search_profile"]))
    assert results[0] == results[1]
    # The Search source slice is unchanged, NOT its provenance-bound projection
    # pin: independent sessions and altered source bytes have different receipts.
    a, b, changed_search = signals
    assert all(a[i] != b[i] for i in range(4))
    assert a[4] == b[4] != changed_search[4]


def test_http_projection_rejects_arbitrary_metadata_and_nonfinite_measurements():
    good = dict(fixture_only=True, provider_verified=False, usage_accounting="unknown", official_evaluation=False,
                saved_model=False, split_claim=SCOPE, status="fixture_search_measured", estimator_id="hist_gbdt", training_objective="logloss",
                rule_id="majority_class", metric_id="macro_f1", fold_count=3, search_rows=90,
                candidate_mean_score=.7, baseline_mean_score=.4)
    assert PRIVATE not in str(_measurement(good | {"internal":PRIVATE}))
    for mutation in ({"estimator_id":PRIVATE}, {"training_objective":"mae"}, {"split_claim":"unseen_people"}, {"metric_id":["mae"]},
                     {"metric_id":"mae"}, {"baseline_mean_score":float("inf")}, {"fold_count":True},
                     {"search_rows":float("nan")}, {"official_evaluation":True}):
        with pytest.raises(ValueError):
            _measurement(good | mutation)
