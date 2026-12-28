"""App-owned control flow for an opt-in *invented* equivalence lifecycle.

Only immutable packets cross a fixture role callback. Keeping a private copy
of the exact measured choice, response and pinned fold measurement lets a later
role name that candidate, not merely a matching estimator family. No ranking,
default action, retry, held row, provider claim or operational scoring right.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import multiprocessing
from os import getpid
from threading import Lock
from uuid import uuid4

from . import _llm_json
from . import equivalence_fixture_worker as search
from ._artifact_io import json_bytes, sha256
from .model_lab._referee_metrics import lower_is_better
from .model_lab.declarative_equivalence_plan import describe_equivalence_feature_scope
from .model_lab.declarative_equivalence_search_view import build_equivalence_search_profile


class FixtureLifecycleRejected(ValueError):
    """Closed failure category. Do not expose raw role or source values."""


def _need(ok, code="scope"):
    if not ok:
        raise FixtureLifecycleRejected("equivalence_lifecycle_" + code)


def _packet(doc):
    return dict(**doc, request_sha256=sha256(json_bytes(doc)))


def _search_packet(profile, folds, scope):
    packet = search._request(profile, folds, scope)
    del packet["request_sha256"]
    packet["relay_scope"] = "equivalence_fixture_lifecycle_search"
    # This route CAN fit on Search and retain a fixture artifact, but only
    # after a separate role explicitly names this exact measured candidate.
    packet["context"]["capabilities"].update(retention="only_after_explicit_fixture_freeze")
    # The Stage-12 decision contract extends (never changes) the stock numeric
    # experiment. Missing policy is NOT a request to use an app default.
    directions = {"enum": ["minimize", "maximize"]}
    def policy(rule, gain):
        props = {"direction": directions, "pass_rule": {"const": rule}, "minimum_gain": gain}
        return dict(type="object", properties=props, required=list(props), additionalProperties=False)
    measure, defer = packet["schema"]["oneOf"]
    measure["properties"]["confirmation_policy"] = {"oneOf": [
        policy("role_review", {"type": "null"}), policy("gain_at_least", {"type": "number", "minimum": 0})]}
    defer["properties"]["confirmation_policy"] = {"type": "null"}
    for branch in (measure, defer):
        branch["required"].append("confirmation_policy")
    packet["context"]["capabilities"]["confirmation_policy"] = (
        "Specify the selected metric's registered direction. role_review sets no numerical threshold. "
        "gain_at_least requires Confirmation's directional candidate gain over the same frozen baseline "
        "to reach the stated absolute minimum. Neither policy authorizes Final without another explicit choice.")
    return _packet(packet)


def _choice(raw, profile):
    _need(type(raw) is dict and "confirmation_policy" in raw, "confirmation_policy")
    numeric = {k: v for k, v in raw.items() if k != "confirmation_policy"}
    chosen = search._choice(numeric, profile)
    policy = raw["confirmation_policy"]
    if chosen is None:
        _need(policy is None, "confirmation_policy")
    else:
        _need(type(policy) is dict and set(policy) == {"direction", "pass_rule", "minimum_gain"}, "confirmation_policy")
        direction = "minimize" if lower_is_better(chosen[2]) else "maximize"
        threshold = policy["minimum_gain"]
        _need(policy["direction"] == direction and (policy["pass_rule"] == "role_review" and threshold is None
              or policy["pass_rule"] == "gain_at_least" and type(threshold) in (int, float)
              and 0 <= threshold <= 1.7976931348623157e308), "confirmation_policy")
    return chosen, numeric, policy


def _require_eligible(policy, scores):
    if policy["pass_rule"] == "gain_at_least":
        gain = scores["candidate_score"] - scores["baseline_score"]
        if policy["direction"] == "minimize":
            gain = -gain
        _need(math.isfinite(gain) and gain >= policy["minimum_gain"], "confirmation_gate")


_PHASE = {
    "freeze": ("EquivalenceFixtureFreezeTurn", "fixture_freeze_reviewer", "freeze", "defer", "search"),
    "prefinal": ("EquivalenceFixturePrefinalTurn", "fixture_confirmation_reviewer", "evaluate_final", "hold", "confirmation"),
}


def _decision_packet(stage, scope, candidate_id, names, scores, policy, *, request_id=None):
    schema, role, accept, stop, key = _PHASE[stage]

    def branch(action, cid):
        return dict(type="object", required=["action", "candidate_id"], additionalProperties=False,
                    properties={"action": {"const": action}, "candidate_id": {"const": cid}})
    return _packet(dict(role=role, schema_name=schema, relay_scope="equivalence_fixture_" + stage,
        request_id=uuid4().hex if request_id is None else request_id, model=scope.model, effort=scope.effort,
        context={"candidate_id": candidate_id, **names, key: scores, "confirmation_policy": policy},
        instruction=(f"Inspect this measured {key} comparison. Choose {accept} and the exact named candidate "
                     f"only if supported; otherwise choose {stop} with candidate_id=null. "
                     "Synthetic fixture only; no redesign, replacement, or official evaluation."),
        schema={"oneOf": [branch(accept, candidate_id), branch(stop, None)]}))


def _decision(answer, stage, candidate_id):
    _, _, accept, stop, _ = _PHASE[stage]
    _need(type(answer) is dict and set(answer) == {"action", "candidate_id"}, "invalid_decision")
    if answer["action"] == stop:
        _need(answer["candidate_id"] is None, "invalid_decision")
        return stop
    _need(answer["action"] == accept and answer["candidate_id"] == candidate_id
          and type(candidate_id) is str and candidate_id, "invalid_decision")
    return accept


@dataclass(frozen=True, slots=True, repr=False)
class _Turn:
    request: bytes
    response: bytes

    def answer(self):
        req, reply = _llm_json.loads(self.request), _llm_json.loads(self.response)
        _need(type(req) is dict and type(reply) is dict, "wire")
        rid = req["request_id"]
        digest = req.pop("request_sha256")
        _need(set(reply) == {"request_id", "request_sha256", "raw_response"} and
              reply["request_id"] == rid and reply["request_sha256"] == digest == sha256(json_bytes(req)), "wire")
        return _llm_json.loads(reply["raw_response"])

    def identity(self):
        return [sha256(self.request), sha256(self.response)]


def _turn(planner, driver, packet):
    saved = []

    def record(request, **limits):
        # Capture only immutable, bounded returned bytes from the actual dispatch.
        reply = driver(request, **limits)
        if type(reply) is bytes and 0 < len(reply) <= 6 * limits["max_response_bytes"] + 4096:
            saved.append(_Turn(request, reply))
        return reply

    answer, pin = search._receive(planner, record, packet)
    _need(len(saved) == 1 and saved[0].request == json_bytes(packet) and sha256(saved[0].response) == pin
          and json_bytes(saved[0].answer()) == json_bytes(answer), "wire")
    return saved[0]


def _fitter(pipe, args):
    """No host session, held data, evaluator handle, source path or role callback."""
    try:
        from .model_lab.app_evaluator_process import _harden_child
        from .model_lab.declarative_equivalence_fixture_frozen import fit_fixture_frozen
        _harden_child()
        with search.threadpool_limits(limits=1):
            artifact = fit_fixture_frozen(**args)
        pipe.send_bytes(artifact)
    except Exception:
        try:
            pipe.send_bytes(b"")
        except OSError:
            pass
    finally:
        pipe.close()


def _fit(planner, **args):
    from .model_lab.declarative_equivalence_fixture_frozen import MAX_ARTIFACT_BYTES
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_fitter, args=(writer, args), daemon=True)
    try:
        planner.check_live()
        proc.start()
        writer.close()
        while not reader.poll(min(.05, planner.remaining_seconds)):
            planner.check_live()
            _need(proc.is_alive() or reader.poll(0), "freeze_failed")
        data = reader.recv_bytes(MAX_ARTIFACT_BYTES)
        planner.check_live()
        _need(bool(data), "freeze_failed")
        return data
    except (EOFError, OSError, RuntimeError):
        raise FixtureLifecycleRejected("equivalence_lifecycle_freeze_failed") from None
    finally:
        writer.close()
        reader.close()
        if proc.pid is not None:
            proc.join(.05)
            if proc.is_alive():
                proc.kill()
                proc.join()
            proc.close()


def _held_summary(receipt, phase, metric):
    _need(receipt.phase == phase and receipt.metric == metric
          and type(receipt.rows) is int and receipt.rows > 0
          and all(type(v) in (int, float) and math.isfinite(v) for v in (receipt.baseline_score, receipt.model_score)),
          "measurement")
    return dict(row_count=receipt.rows, baseline_score=receipt.baseline_score, candidate_score=receipt.model_score)


@dataclass(frozen=True, slots=True, repr=False)
class FixtureLifecycleResult:
    _summary: bytes
    artifact: bytes | None = None
    artifact_sha256: str | None = None

    def public_summary(self):
        return _llm_json.loads(self._summary)


def _deferred(stage):
    return FixtureLifecycleResult(json_bytes(dict(status="deferred", stage=stage)))


class EquivalenceFixtureLifecycleController:
    """One nonportable execution with independently authenticated host/evaluator peers."""
    def __init__(self, *, host_session, planning_session, evaluator_session, release, search_exchange,
                 freeze_exchange, prefinal_exchange, on_stage=None):
        from .broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningSession
        from .equivalence_fixture_lifecycle_authority import LifecycleHostSession
        from .model_lab.app_equivalence_lifecycle_process import SyntheticEquivalenceLifecycleSession
        _need(type(self) is EquivalenceFixtureLifecycleController and not hasattr(self, "_owner")
              and type(host_session) is LifecycleHostSession
              and type(planning_session) is EquivalenceFixturePlanningSession
              and type(evaluator_session) is SyntheticEquivalenceLifecycleSession
              and host_session.planning_session is planning_session
              and all(callable(c) for c in (search_exchange, freeze_exchange, prefinal_exchange))
              and (on_stage is None or callable(on_stage)))
        self._host, self._planner, self._evaluator, self._release = host_session, planning_session, evaluator_session, release
        self._exchanges = dict(search=search_exchange, freeze=freeze_exchange, prefinal=prefinal_exchange)
        self._on_stage = on_stage
        self._lock, self._spent = Lock(), False
        self._turns, self._evidence = {}, {}
        self._awaiting_search = False
        self._artifact = self._artifact_pin = self._confirmation = None
        self._armed = None
        self._owner, self._pid = self, getpid()

    def __reduce_ex__(self, protocol):
        raise TypeError("equivalence_lifecycle_nonportable")

    def _guard(self):
        _need(getattr(self, "_owner", None) is self and self._pid == getpid())
        self._planner.check_live()

    def _emit(self, stage):
        self._guard()
        if self._on_stage is not None:
            self._on_stage(stage)
        self._guard()

    def _exchange(self, stage, packet):
        planner = self._planner
        _need(stage not in self._turns, "turn_spent")
        if stage == "search":
            planner.charge_worker_call(self._binding.binding_sha256)
        else:
            planner.charge_lifecycle_call(self._binding.binding_sha256, stage, host_session=self._host)
        turn = _turn(planner, self._exchanges[stage], packet)
        self._turns[stage] = turn
        return turn.answer()

    def _measurement_id(self):
        return sha256(json_bytes(dict(version="fixture-lifecycle-measurement.v1",
            binding=self._binding.binding_sha256, projection=self._projection, candidate_id=self._candidate_id,
            search=self._turns["search"].identity(), measured_choice=sha256(self._choice), aggregate=sha256(self._scores))))

    def _decision_id(self, phase):
        turn = self._turns[phase]
        choice, policy = _llm_json.loads(self._choice), _llm_json.loads(self._policy)
        names = dict(estimator_id=choice["experiment"]["estimator_id"], rule_id=choice["rule_id"],
                     metric_id=choice["metric_id"], training_objective=choice["experiment"]["objective"])
        if phase == "freeze":
            scores = _llm_json.loads(self._scores)
        else:
            self._evaluator.verify_measurement(self._confirmation)
            scores = _held_summary(self._confirmation, "confirmation", names["metric_id"])
        # Recreate the packet from the authenticated measurement, not from
        # an echo of what the callback claims it saw.
        exact = _decision_packet(phase, self._planner.scope, self._candidate_id, names, scores, policy,
                                 request_id=_llm_json.loads(turn.request)["request_id"])
        _need(turn.request == json_bytes(exact), "decision_context")
        action = _decision(turn.answer(), phase, self._candidate_id)
        chain = {"parent": self._evidence["measurement"], "candidate_id": self._candidate_id, "action": action,
                 "turn": turn.identity(), "stage": phase, "version": "fixture-lifecycle-decision.v1"}
        if phase == "prefinal":
            chain.update(prior_selection=self._evidence["freeze"], artifact=self._artifact_pin,
                         confirmation=self._confirmation.receipt_sha256)
        return sha256(json_bytes(chain))

    def verify_search_owner(self, *, host_session, planning_session, evaluator_session, release):
        self._guard()
        _need(self._spent and self._awaiting_search and not self._turns
              and host_session is self._host and planning_session is self._planner
              and evaluator_session is self._evaluator and release is self._release, "search_owner")
        return self

    def verify_live(self, stage, *, host_session, evaluator_session, release):
        """For the original typed host only; no held row is available to verify."""
        self._guard()
        _need(host_session is self._host and evaluator_session is self._evaluator and release is self._release
              and stage in ("freeze", "final") and self._armed == stage, "unarmed")
        commit = evaluator_session.verify_returned_release(release)
        _need(commit.search_projection_sha256 == self._projection
              and self._planner.require_verified_binding(self._binding.binding_sha256) is self._binding, "scope")
        original = self._turns["search"].answer()
        _need(json_bytes(original.pop("confirmation_policy")) == self._policy and json_bytes(original) == self._choice
              and self._measurement_id() == self._evidence["measurement"]
              and self._decision_id("freeze") == self._evidence["freeze"]
              and _decision(self._turns["freeze"].answer(), "freeze", self._candidate_id) == "freeze"
              and self._artifact_pin == sha256(self._artifact), "chain")
        decision = "freeze"
        if stage == "final":
            evaluator_session.verify_measurement(self._confirmation)
            _need(self._confirmation.artifact_sha256 == self._artifact_pin
                  and self._decision_id("prefinal") == self._evidence["prefinal"]
                  and _decision(self._turns["prefinal"].answer(), "prefinal", self._candidate_id) == "evaluate_final",
                  "chain")
            _require_eligible(_llm_json.loads(self._policy),
                _held_summary(self._confirmation, "confirmation", _llm_json.loads(self._choice)["metric_id"]))
            decision = "prefinal"
        return dict(action=self._turns[decision].answer()["action"], candidate_id=self._candidate_id,
                    metric=_llm_json.loads(self._choice)["metric_id"], measurement_sha256=self._evidence["measurement"],
                    evidence_sha256=self._evidence[decision], frozen_sha256=self._artifact_pin,
                    confirmation=self._confirmation if stage == "final" else None)

    def run(self):
        self._guard()
        with self._lock:
            _need(not self._spent, "spent")
            self._spent = True
        try:
            return self._run()
        finally:
            self._armed = None
            self._evaluator.close()

    def _run(self):
        self._emit("search")
        planner, evaluator = self._planner, self._evaluator
        kwargs = dict(controller=self, evaluator_session=evaluator, release=self._release)
        self._awaiting_search = True
        try:
            view = self._host.claim_search(**kwargs)
        finally:
            self._awaiting_search = False
        self._binding = binding = planner.require_verified_binding(evaluator.binding_sha256)
        self._projection = evaluator.verify_returned_release(self._release).search_projection_sha256
        profile = build_equivalence_search_profile(publisher_descriptor=binding.publisher_descriptor,
            descriptor=binding.descriptor, plan=binding.outer_plan, search_view=view,
            source_binding_sha256=binding.source_binding_sha256, expected_descriptor_sha256=binding.scope.descriptor_sha256,
            expected_plan_sha256=binding.outer_plan.plan_sha256, expected_inner_plan_sha256=binding.inner_plan.plan_sha256,
            expected_projection_sha256=self._projection)
        raw = self._exchange("search", _search_packet(profile, len(view.folds), planner.scope))
        chosen, numeric, policy = _choice(raw, profile)
        if chosen is None:
            return _deferred("search")
        self._choice, self._policy = json_bytes(numeric), json_bytes(policy)
        scope, spec, objective, rule = chosen
        describe_equivalence_feature_scope(binding.outer_plan, spec.features, expected_plan_sha256=view.outer_plan_sha256)
        measured = search._measure(planner, view, self._projection, scope, spec, objective, rule)
        _need(measured["fold_count"] == len(view.folds) and measured["search_rows"] == profile["row_count"], "measurement")
        self._scores = json_bytes(measured)
        # Opaque, fresh identifier; the private measurement binds BOTH this name
        # and the whole actual experiment/paired score. It is not an authority.
        self._candidate_id = uuid4().hex
        names = dict(estimator_id=spec.estimator_id, rule_id=rule, metric_id=objective.metric_id, training_objective=spec.objective)
        self._evidence["measurement"] = self._measurement_id()
        self._emit("freeze")
        raw = self._exchange("freeze", _decision_packet("freeze", planner.scope, self._candidate_id, names, measured, policy))
        if _decision(raw, "freeze", self._candidate_id) == "defer":
            return _deferred("freeze")
        self._evidence["freeze"] = self._decision_id("freeze")
        self._artifact = _fit(planner, search_view=view, expected_projection_sha256=self._projection, profile=profile,
            planning_binding=binding, measure_choice=self._choice, expected_choice_sha256=sha256(self._choice),
            measurement_sha256=self._evidence["measurement"], selection_sha256=self._evidence["freeze"])
        self._artifact_pin = sha256(self._artifact)
        self._verify_manifest()
        self._emit("confirmation")
        self._armed = "freeze"
        permit = self._host.authorize("confirmation", **kwargs)
        self._confirmation = evaluator.confirm(permit=permit, artifact=self._artifact)
        self._armed = None
        evaluator.verify_measurement(self._confirmation)
        c = _held_summary(self._confirmation, "confirmation", objective.metric_id)
        self._emit("prefinal")
        raw = self._exchange("prefinal", _decision_packet("prefinal", planner.scope, self._candidate_id, names, c, policy))
        if _decision(raw, "prefinal", self._candidate_id) == "hold":
            return _deferred("prefinal")
        _require_eligible(policy, c)
        self._evidence["prefinal"] = self._decision_id("prefinal")
        self._emit("final")
        self._armed = "final"
        final_permit = self._host.authorize("final", **kwargs)
        result = evaluator.finalize(permit=final_permit, artifact=self._artifact)
        self._host.accept_final(result, **kwargs)
        f = _held_summary(result, "final", objective.metric_id)
        self._guard()
        return FixtureLifecycleResult(json_bytes(dict(status="completed", stage="final", **names, search=measured,
            confirmation_policy=policy, confirmation=c, final=f)), self._artifact, self._artifact_pin)

    def _verify_manifest(self):
        from .model_lab.declarative_equivalence_fixture_frozen import read_fixture_frozen_manifest
        manifest = read_fixture_frozen_manifest(self._artifact, self._artifact_pin)
        _need(manifest["measurement_sha256"] == self._evidence["measurement"]
              and manifest["selection_sha256"] == self._evidence["freeze"]
              and manifest["choice_sha256"] == sha256(self._choice)
              and manifest["search_projection_sha256"] == self._projection, "artifact_mismatch")


def run_equivalence_fixture_lifecycle(*, host_session, planning_session, evaluator_session, release, search_exchange,
                                      freeze_exchange, prefinal_exchange, on_stage=None):
    return EquivalenceFixtureLifecycleController(host_session=host_session, planning_session=planning_session,
        evaluator_session=evaluator_session, release=release, search_exchange=search_exchange,
        freeze_exchange=freeze_exchange, prefinal_exchange=prefinal_exchange, on_stage=on_stage).run()
