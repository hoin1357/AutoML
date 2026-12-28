"""Bounded Search-only experiments. No held-body handle, score permit or implicit selection.

The role authors one proposal per turn. A repeated *effective* recipe refers
to its original execution (including an original rejection), not a new fit.
Public rows deliberately omit missing-token spellings and arbitrary role text.
"""
import re
from uuid import uuid4

from . import _llm_json, equivalence_fixture_worker as worker
from ._artifact_io import json_bytes, sha256
from .model_lab.declarative_equivalence_actual_frozen import require_numeric, check_policy
from .model_lab.declarative_equivalence_nested import validate_equivalence_search_view
from .model_lab.declarative_equivalence_plan import describe_equivalence_feature_scope
from .model_lab.components.estimators import make_standard_estimator

MAX_TRIALS = 8
CODES = ("invalid_numeric_recipe", *worker.CandidateTrialFailure.codes)


def _need(ok, code="trial"):
    if not ok:
        raise ValueError("native_loop_" + code)


def _copy(v):
    return _llm_json.loads(json_bytes(v))


def lock_from_search(answer):
    _need(type(answer) is dict and set(answer) == {
        "action", "experiment", "seed", "rule_id", "metric_id", "confirmation_policy"}, "search")
    if answer["action"] == "defer":
        _need(all(v is None for k, v in answer.items() if k != "action"), "search")
        return None
    _need(answer["action"] == "measure", "search")
    lock = _copy({k: answer[k] for k in ("metric_id", "rule_id", "confirmation_policy")})
    check_policy(lock["confirmation_policy"], lock["metric_id"])
    return lock


def measure_choice(stage, answer, lock):
    """Pure reconstruction. Revision cannot replace locked comparison fields."""
    if stage == "search":
        _need(lock is not None and json_bytes(lock_from_search(answer)) == json_bytes(lock), "lock")
        return _copy({k: v for k, v in answer.items() if k != "confirmation_policy"})
    _need(re.fullmatch(r"decision_[1-7]", stage) and type(answer) is dict
          and set(answer) == {"action", "seed", "experiment"} and answer["action"] == "measure", "revision")
    return _copy({**answer, "metric_id": lock["metric_id"], "rule_id": lock["rule_id"]})


def _real(v):
    x = float(v)
    return x if x else 0.0


def recipe_info(choice, profile, binding):
    """Identity folds in effective factory defaults, type-equivalent numeric
    parameters and unordered missing-token sets. Feature order and seed remain
    significant. No fit; exact role-authored choice retained separately.
    """
    try:
        scope, spec, metric, rule = require_numeric(choice, profile)
    except (KeyError, ValueError, TypeError, OverflowError):
        return None, None, None
    # These check *authenticated host bindings*. Integrity failures must stop,
    # not be laundered as model-revisable recipe failures.
    describe_equivalence_feature_scope(binding.outer_plan, spec.features,
                                       expected_plan_sha256=binding.outer_plan.plan_sha256)
    if hasattr(binding, "bundle_descriptor"):
        from .model_lab.declarative_bundle_plan import validate_bundle_feature_selection
        validate_bundle_feature_selection(binding.bundle_descriptor, binding.join_plan, spec.features,
                                          expected_prebody_sha256=binding.prebody_sha256)
    params = make_standard_estimator(spec.estimator_id, task=scope.task, objective=spec.objective,
                                     seed=scope.seed, params=spec.params).get_params(deep=False)
    limits = worker.dev.parameter_limits(scope.task, spec.estimator_id, spec.objective)
    effective = {k: (None if params[k] is None else
                     (params[k] if limits[k][0] == (int,) else _real(params[k]))) for k in limits}
    features = {}
    for name in spec.features:
        entry = spec.preprocessing["features"][name]
        features[name] = dict(impute=entry["impute"],
                              constant=None if entry["constant"] is None else _real(entry["constant"]),
                              missing_tokens=sorted(entry["missing_tokens"]))
    effective_recipe = dict(estimator_id=spec.estimator_id, training_objective=spec.objective,
                            seed=scope.seed, feature_cols=list(spec.features), params=effective,
                            preprocessing=features)
    key = sha256(json_bytes(effective_recipe))
    # An unevaluated input string is never reflected to the next role.
    summary = {**effective_recipe, "preprocessing": {name: dict(impute=e["impute"],
                   constant=e["constant"], missing_token_count=len(e["missing_tokens"]))
                   for name, e in features.items()}}
    return key, summary, (scope, spec, metric, rule)


def trial_chain_sha256(source, engine, entries):
    """Read-only ordered commitment over EVERY role, exact raw proposal and
    public observation; includes rejected and reused proposals, not only the selected fit.
    """
    _need(type(engine) is str and re.fullmatch("[0-9a-f]{64}", engine)
          and type(source) is dict and 1 <= len(entries) <= MAX_TRIALS, "chain")
    parent = sha256(json_bytes(dict(kind="native-search-trial-root.v2", source=source, engine=engine)))
    seen = set()
    for i, (stage, role, answer, row) in enumerate(entries):
        _need(stage == ("search" if i == 0 else "decision_" + str(i)) and row["trial"] == i+1
              and type(role) is str and re.fullmatch("[0-9a-f]{64}", role) and role not in seen, "chain")
        seen.add(role)
        parent = sha256(json_bytes(dict(kind="native-search-trial.v2", parent=parent, stage=stage,
                                      role=role, answer=answer, observation=row)))
    return parent


def select_trial(cid, entries):
    """Read-only retrieval; never choose a candidate or reinterpret a revision."""
    _need(type(cid) is str and re.fullmatch("[0-9a-f]{32}", cid) and entries, "selection")
    lock = lock_from_search(entries[0][2])
    for stage, _, answer, row in entries:
        if row["status"] == "measured" and row["reused_from"] is None and row["candidate_id"] == cid:
            choice = measure_choice(stage, answer, lock)
            names = dict(metric_id=choice["metric_id"], rule_id=choice["rule_id"],
                         estimator_id=choice["experiment"]["estimator_id"],
                         training_objective=choice["experiment"]["objective"])
            return choice, names, _copy(row["search"])
    raise ValueError("native_loop_selection")


class NativeLoopTrials:
    """One controller's original Search projection throughout its finite study."""
    def __init__(self, *, profile, binding, view, projection_sha256, relay):
        validate_equivalence_search_view(view, expected_projection_sha256=projection_sha256)
        _need(view.outer_plan_sha256 == binding.outer_plan.plan_sha256
              and view.inner_plan_sha256 == binding.inner_plan.plan_sha256
              and len(view.folds) == binding.inner_plan.n_splits, "scope")
        self._profile, self._view, self._projection = json_bytes(profile), view, projection_sha256
        self._binding, self._relay = binding, relay
        self._entries, self._keys = (), {}
        self._lock = None

    @property
    def entries(self):
        return [_llm_json.loads(raw) for raw in self._entries]

    @property
    def history(self):
        return [entry[3] for entry in self.entries]

    @property
    def lock(self):
        return None if self._lock is None else _llm_json.loads(self._lock)

    def record(self, stage, answer, role_sha256):
        self._relay.check_live()
        count = len(self._entries)
        _need(count < MAX_TRIALS and stage == ("search" if not count else "decision_"+str(count))
              and type(role_sha256) is str and re.fullmatch("[a-f0-9]{64}", role_sha256)
              and role_sha256 not in {e[1] for e in self.entries}, "order")
        profile = _llm_json.loads(self._profile)
        lock = lock_from_search(answer) if count == 0 else self.lock
        _need(lock and lock["metric_id"] in worker.dev._SUPPORTED_METRICS[profile["task"]]
              and lock["rule_id"] in worker.dev.baseline_rule_ids(profile["task"]), "lock")
        raw = measure_choice(stage, answer, lock)
        key, summary, chosen = recipe_info(raw, profile, self._binding)
        row = dict(trial=count+1, status="rejected", candidate_id=None, reused_from=None,
                   search=None, recipe=summary, reason_code="invalid_numeric_recipe")
        # Invalid semantic proposals also consume a trial, without reading rows.
        if chosen is not None and key in self._keys:
            original = self.history[self._keys[key]-1]
            row = {**original, "trial": count+1, "reused_from": original["trial"]}
        elif chosen is not None:
            try:
                scores = worker._measure(self._relay, self._view, self._projection, *chosen,
                                         candidate_failures=True)
            except worker.CandidateTrialFailure as exc:
                row["reason_code"] = exc.code
            else:
                from .native_loop_packets import _check_scores
                _check_scores(scores, len(self._view.folds), profile["row_count"])
                row.update(status="measured", candidate_id=uuid4().hex, search=scores, reason_code=None)
        self._relay.check_live()
        self._entries += (json_bytes([stage, role_sha256, answer, row]),)
        if chosen is not None:
            self._keys.setdefault(key, count+1)
        self._lock = json_bytes(lock)
        return _copy(row)

    def select(self, cid):
        return select_trial(cid, self.entries)

    def chain_sha256(self, source, engine):
        return trial_chain_sha256(source, engine, self.entries)
