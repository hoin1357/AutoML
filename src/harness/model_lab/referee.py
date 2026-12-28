"""Fixed development scoring and one-time, sealed holdout evaluation."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from collections.abc import Iterable
from functools import wraps
from dataclasses import asdict, dataclass, replace
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
import pickle
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from harness._append_ledger import ledger_lock
from harness._artifact_io import publish_staged_directory, read_artifact_bytes, write_atomic_bytes

from . import kitchen
from ._referee_data import (
    BAYES_COST, EMPIRICAL_CALIBRATION, ROLLING_OBSERVED, Fold, _chronological_search_mask, _view,
    all_feature_subsets, batch_mutation_probes, candidate_batches, candidate_context,
    candidate_train, final_parity_probe, final_training, future_probes, make_folds, parse_recipe, prepare_frame,
    delivery_disclosure, history_features, make_confirmation_folds, resolve_classes, static_confirmation_indices,
    check_ranking_query_partition, search_prediction_view, static_ranking_query_keys, training_boundary_replay,
)
from ._referee_journal import append_search_journal
from ._referee_evidence import (
    binary_capacity_masks, released_error_examples, score_search_slices, search_feature_importance, search_native_importance,
    scoring_population, search_permutation_importance,
)
from ._referee_metrics import (
    PRIMARY_METRIC, REGRESSION_SHORTFALL_METRICS, SECONDARY_GATES, WORST_METRIC,
    aggregate_folds, bayes_cost_threshold, binary_fold_diagnostics,
    fit_baselines,
    directed_score, lower_is_better, normalize_predictions, objective_for, predict_baselines, prediction_errors,
    score_fold, secondary_gate_metrics, worst_metric,
)
from ._referee_temporal_rules import predict_temporal_rules
from .components._calibration import calibration_capacity, calibration_folds
from .components.objectives import _binary_threshold
from .oof_cache import SearchOOFCache


TOLERANCE = kitchen.PARITY_TOLERANCE
_EXTRA_MODULES = ContextVar("referee_extra_allowed_modules", default=())
_SEARCH_PREDICTIONS = ContextVar("referee_search_predictions", default=None)
_SEARCH_RULE_OUTPUTS = ContextVar("referee_search_rule_outputs", default=None)
_SCREEN_TRAINING_LIMIT = ContextVar("referee_screen_training_limit", default=None)


def _module_scope(function):
    """Carry host approvals through all nested probes without changing legacy helpers.

    ContextVar tokens isolate concurrent calls and are reset even on worker errors.
    Empty approvals omit the kitchen keyword for existing adapters/test doubles.
    """
    @wraps(function)
    def scoped(*args, **kwargs):
        approved = kitchen.validate_extra_allowed_modules(kwargs.get("extra_allowed_modules", ()))
        if "extra_allowed_modules" in kwargs:
            kwargs["extra_allowed_modules"] = approved
        token = _EXTRA_MODULES.set(approved)
        try:
            return function(*args, **kwargs)
        finally:
            _EXTRA_MODULES.reset(token)
    return scoped


def _module_kwargs():
    approved = _EXTRA_MODULES.get()
    return {"extra_allowed_modules": approved} if approved else {}


def _restore_modules(run_dir, *, manifest_digest=None):
    # Validate registry anchoring before trusting persisted host approvals.
    if manifest_digest is None:
        _, manifest_digest = _open_run(run_dir, check_engine=True)
    saved = _run_module_approvals(manifest_digest)
    requested = _EXTRA_MODULES.get()
    if requested and requested != saved:
        raise ValueError("Import approvals differ from the frozen Search run.")
    _EXTRA_MODULES.set(saved)


def _run_module_approvals(manifest_digest):
    encoded = (_ledger() / "runs" / f"{manifest_digest}.json").read_bytes()
    if _digest(encoded) != manifest_digest:
        raise ValueError("The trusted referee run registry is inconsistent.")
    manifest = json.loads(encoded)
    return kitchen.validate_extra_allowed_modules(manifest.get("extra_allowed_modules", ()))


_FAILED_ERROR = float(np.finfo(float).max)
_FORMAT = 1
_REQUIRED_SNAPSHOTS = {"recipe.json", "report.json"}
_RULE_SNAPSHOTS = {"rule_recommendation.json", "development.pkl", "policy.pkl"}
_ENGINE_FILES = ("*.py", "components/*.py", "runtime/*.py")
_ENGINE_DEPENDENCIES = (
    "numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "catboost", "statsmodels",
    "optuna", "statsforecast", "shap", "mapie", "category_encoders",
    "torch", "imbalanced-learn", "skrub", "prophet", "tabpfn", "neuralforecast", "mlforecast", "pygam", "boruta",
    "ngboost", "scikit-optimize", "tsfresh", "pyod",
)


def _json_bytes(document):
    return json.dumps(document, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _engine_digest():
    root = Path(__file__).parent
    # Discover files on each fingerprint so additions/removals also invalidate
    # frozen runs. Only hash sources; never import optional ML packages here.
    modules = {path.relative_to(root).as_posix(): _digest(path.read_bytes())
               for pattern in _ENGINE_FILES for path in sorted(root.glob(pattern))}
    modules["mlkit/__init__.py"] = _digest((root.parents[1] / "mlkit" / "__init__.py").read_bytes())
    # Include trusted helpers used for first-open reservation and raw sealed
    # partition validation, even though they live outside model_lab.
    for name in ("_pipeline_partition.py", "_artifact_io.py", "_append_ledger.py", "evaluator_reservation.py"):
        modules[f"harness/{name}"] = _digest((root.parent / name).read_bytes())
    dependencies = {}
    for name in _ENGINE_DEPENDENCIES:
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return _digest(_json_bytes({
        "modules": modules,
        "scoring_dependencies": dependencies,
    }))


def _ledger():
    override = os.environ.get("HARNESS_REFEREE_LEDGER")
    return Path(override).resolve() if override else Path.home() / ".harness" / "model-lab" / "referee"


def _write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def _holdout_ledger_paths(stage, digests):
    directory = _ledger() / stage
    return tuple(directory / f"{digest}.json" for digest in sorted(set(digests) - {None}))


def _write_holdout_bindings(paths, document, *, allow_identical=False):
    committed = _json_bytes(document)
    created = []
    try:
        for path in paths:
            try:
                _write_once(path, committed)
            except FileExistsError:
                if not allow_identical or path.read_bytes() != committed:
                    raise
            else:
                created.append(path)
    except OSError:
        for path in created:
            path.unlink()
        raise


def _register_recipe(recipe, document, development_sha256):
    paths = _holdout_ledger_paths("preregistrations", recipe.holdout_digests)
    try:
        _write_holdout_bindings(paths, {"recipe": document, "development_sha256": development_sha256},
                                allow_identical=True)
    except FileExistsError:
        raise ValueError("This holdout already has a different preregistered referee recipe or development data.") from None


def registered_recipe(holdout_digests, development_sha256):
    """Read an unused Search registration without claiming or opening any evaluation data."""
    digests = set(holdout_digests) - {None}
    if not digests or any(not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d) for d in digests):
        raise ValueError("Invalid holdout digest for recipe lookup.")
    paths = _holdout_ledger_paths("preregistrations", digests)
    existing = next((path for path in paths if path.exists()), None)
    document = None
    if existing is not None:
        record = json.loads(read_artifact_bytes(existing))
        if not isinstance(record, dict) or not isinstance(record.get("recipe"), dict):
            raise ValueError("Invalid preregistered referee recipe.")
        document = record["recipe"]
        # The original and the materialized holdout are aliases. Verify both,
        # even when the caller only knows the original partition's digest.
        bound = set(parse_recipe(document).holdout_digests)
        expected = _json_bytes({"recipe": document, "development_sha256": development_sha256})
        if not digests <= bound or any(
            not path.exists() or read_artifact_bytes(path) != expected
            for path in _holdout_ledger_paths("preregistrations", bound)
        ):
            raise ValueError("This holdout already has a different preregistered referee recipe or development data.")
        digests = bound
    for stage in ("confirmations", "holdouts"):
        if any(path.exists() for path in _holdout_ledger_paths(stage, digests)):
            raise ValueError("This holdout has already been claimed for confirmation or official evaluation.")
    return document


def check_registered_recipe(holdout_digests, development_sha256, document):
    """Catch conflicting splits before Search begins. The eventual write stays exclusive."""
    registered = registered_recipe(holdout_digests, development_sha256)
    if registered is not None and _json_bytes(registered) != _json_bytes(document):
        raise ValueError("This holdout already has a different preregistered referee recipe or development data.")


def register_search_recipe(holdout_digests, development_sha256, document):
    """Pin the validated split before EDA. Do not claim confirmation or holdout."""
    recipe = parse_recipe(document)
    if set(holdout_digests) - {None} != set(recipe.holdout_digests):
        raise ValueError("The split does not match the reserved evaluation partition.")
    check_registered_recipe(holdout_digests, development_sha256, document)
    _register_recipe(recipe, document, development_sha256)


def _confirmation_is_claimed(recipe):
    return any(path.exists() for path in _holdout_ledger_paths("confirmations", recipe.holdout_digests))


@contextmanager
def _assessment_lock(digests):
    """Serialize assessments for the same aliases without creating a score directory."""
    with ExitStack() as locks:
        for path in _holdout_ledger_paths("assessment-locks", digests):
            locks.enter_context(ledger_lock(path))
        yield


def _claim_confirmation(recipe, **binding):
    paths = _holdout_ledger_paths("confirmations", recipe.holdout_digests)
    # A pre-existing rule evaluation cannot be followed by another assessment.
    with _assessment_lock(recipe.holdout_digests):
        holdouts = _holdout_ledger_paths("holdouts", recipe.holdout_digests)
        if any(path.exists() for path in holdouts):
            raise ValueError("This holdout has already been claimed for its one-time official evaluation.")
        try:
            _write_holdout_bindings(paths, binding)
        except FileExistsError:
            raise ValueError("This holdout already has a winner claimed for Hidden Confirmation.") from None
    return _ledger() / "confirmations" / f"{recipe.holdout_sha256}.json"


@dataclass(frozen=True)
class HoldoutTicket:
    manifest_sha256: str
    holdout_sha256: str
    candidate_sha256: str | None
    recipe_sha256: str
    model_sha256: str
    holdout_identity_sha256: str | None = None
    custody_binding_sha256: str | None = None

    @property
    def claim_paths(self):
        # Cover both the original holdout and the exact bytes passed to the referee.
        return _holdout_ledger_paths("holdouts", (self.holdout_sha256, self.holdout_identity_sha256))

    @property
    def seal(self):
        seal = asdict(self)
        if self.holdout_identity_sha256 is None:
            seal.pop("holdout_identity_sha256")
        if self.custody_binding_sha256 is None:
            seal.pop("custody_binding_sha256")
        return seal

    @property
    def claim_path(self):
        return _ledger() / "holdouts" / f"{self.holdout_sha256}.json"

    @property
    def checkpoint(self):
        return self.claim_path.parent / "results" / self.holdout_sha256

    @contextmanager
    def locked(self):
        # Retain the legacy claim locks in addition to serializing against
        # Confirmation; established ledgers keep their original lock names.
        with _assessment_lock((self.holdout_sha256, self.holdout_identity_sha256)), ExitStack() as locks:
            for path in self.claim_paths:
                locks.enter_context(ledger_lock(path))
            yield

    def state(self, forward_binding):
        primary = self.claim_path
        alias_state = {"status": "alias", "holdout_sha256": self.holdout_sha256}
        state = None
        claims = self.claim_paths
        present = [path for path in claims if path.exists()]
        if present and len(present) != len(claims):
            raise ValueError("This holdout has already been claimed but its alias binding is incomplete.")
        for path in present:
            record = json.loads(path.read_bytes())
            if path == primary and (record.get("status") in {"pending", "committed"}
                                    and record.get("seal") == self.seal
                                    and record.get("forward_binding") == forward_binding):
                state = record
            elif path == primary or record != alias_state:
                raise ValueError("This holdout has already been claimed for its one-time official evaluation.")
        return state

    def reserve(self, forward_binding):
        state = {"status": "pending", "seal": self.seal, "forward_binding": forward_binding}
        if not self.claim_path.exists():
            write_atomic_bytes(self.claim_path, _json_bytes(state))
        alias = _json_bytes({"status": "alias", "holdout_sha256": self.holdout_sha256})
        for path in self.claim_paths:
            if path != self.claim_path and not path.exists():
                write_atomic_bytes(path, alias)

    def claim(self):
        with self.locked():
            if self.state(None) is not None:
                raise ValueError("This holdout has already been claimed for its one-time official evaluation.")
            self.reserve(None)
        return self.seal

    def bind_result(self, forward_binding, result_sha256):
        # Pin the exact output before publishing the checkpoint. A pending
        # claim never authorizes another invocation of the scorer.
        state = {"status": "pending", "seal": self.seal, "forward_binding": forward_binding,
                 "result_sha256": result_sha256}
        write_atomic_bytes(self.claim_path, _json_bytes(state))
        return state

    def commit(self, forward_binding, result_sha256):
        write_atomic_bytes(self.claim_path, _json_bytes({
            "status": "committed", "seal": self.seal, "forward_binding": forward_binding,
            "result_sha256": result_sha256,
        }))


def _direction(recipe, score):
    return directed_score(objective_for(recipe), score)


def _primary_metric(recipe):
    return objective_for(recipe).metric_id


def _worst_metric(recipe):
    if recipe.objective_spec is None and recipe.gate_metric is None:
        return WORST_METRIC[recipe.task]
    return worst_metric(objective_for(recipe))


def _aggregate(recipe, fold_scores):
    folds = list(fold_scores)
    objective = objective_for(recipe) if recipe.objective_spec is not None or recipe.gate_metric else None
    scores = aggregate_folds(recipe.task, folds, objective=objective)
    scores.update(secondary_gate_metrics(recipe.task, folds, recipe.secondary_gates))
    return scores


def _gain(recipe, baseline, candidate):
    primary = _primary_metric(recipe)
    if baseline[primary] is None or candidate[primary] is None:
        return None
    return _direction(recipe, baseline[primary]) - _direction(recipe, candidate[primary])


def _shortfall_gains(recipe, scores, baseline):
    if recipe.regression_large_shortfall_threshold is None:
        return {}
    return {
        f"{metric}_gain": baseline[metric] - scores[metric]
        if baseline[metric] is not None and scores[metric] is not None else None
        for metric in REGRESSION_SHORTFALL_METRICS
    }


def _quality_gate_specs(recipe):
    direction = "max" if lower_is_better(objective_for(recipe)) else "min"
    primary = {f"mean_{direction}": _primary_metric(recipe), f"worst_{direction}": _worst_metric(recipe)}
    return {
        **{gate: (metric, direction, recipe.gate[gate]) for gate, metric in primary.items() if gate in recipe.gate},
        **{gate: (*SECONDARY_GATES[recipe.task][gate], limit) for gate, limit in recipe.secondary_gates.items()},
    }


def _metric_passes(value, direction, limit):
    return (type(value) in (int, float) and math.isfinite(value)
            and (value <= limit if direction == "max" else value >= limit))


def _passes(recipe, scores):
    return all(_metric_passes(scores.get(metric), direction, limit)
               for metric, direction, limit in _quality_gate_specs(recipe).values())


def _gain_gate_spec(recipe):
    limit = recipe.gate.get("min_gain")
    if limit is None:
        return 0.0, False
    return limit, limit > 0 or bool(_quality_gate_specs(recipe))


def _passes_gain(recipe, scores):
    value = scores.get("baseline_gain")
    limit, inclusive = _gain_gate_spec(recipe)
    return _metric_passes(value, "min", limit) and (inclusive or value > limit)


def _secondary_results(recipe, scores):
    results = {}
    for gate, limit in recipe.secondary_gates.items():
        metric, direction = SECONDARY_GATES[recipe.task][gate]
        value = scores.get(metric)
        results[gate] = _metric_passes(value, direction, limit)
    return results


def _score(recipe, evaluation, predictions, threshold=None, baseline_cost=None, *, capacity_mask=None):
    origin = recipe.origin_col if recipe.task == "binary" else recipe.query_col
    return score_fold(
        recipe.task, evaluation[recipe.target_col], predictions, classes=recipe.classes,
        threshold=threshold, miss_cost=recipe.miss_cost, false_alarm_cost=recipe.false_alarm_cost,
        capacity=recipe.capacity, origins=evaluation[origin] if origin is not None else None,
        row_ids=evaluation[recipe.row_id_col] if recipe.row_id_col is not None else None,
        baseline_cost=baseline_cost, capacity_mask=capacity_mask,
        regression_large_shortfall_threshold=recipe.regression_large_shortfall_threshold,
        secondary_gates=recipe.secondary_gates,
        objective=objective_for(recipe),
    )


def _threshold(recipe, labels=None, predictions=None, folds=()):
    return _binary_threshold(
        recipe.miss_cost, recipe.false_alarm_cost, classes=recipe.classes, labels=labels, predictions=predictions,
        **calibration_capacity(folds, recipe.capacity, recipe.origin_col, recipe.row_id_col),
    )


def _fit_rules(recipe, train):
    return fit_baselines(
        recipe.task, train, recipe.target_col, classes=recipe.classes, group_col=recipe.group_col,
        origin_col=recipe.origin_col, rule_baselines=recipe.rule_baselines,
        categorical_rule_baselines=recipe.categorical_rule_baselines,
    )


def _calibration_folds(train, recipe):
    folds = calibration_folds(
        train, target_col=recipe.target_col, classes=recipe.classes,
        group_col=recipe.duplicate_unit_col or recipe.group_col,
        origin_col=recipe.origin_col if recipe.chronological else None, target_on_col=recipe.target_on_col,
        available_on_col=recipe.available_on_col, cohort_on_col=recipe.cohort_on_col,
        n_splits=recipe.n_splits, seed=recipe.seed, calibration_fraction=recipe.calibration_fraction,
        threshold_policy=recipe.threshold_policy,
    )
    if recipe.primary_slice_id is None:
        return folds
    # Preserve wide training. Learn the decision threshold only from eligible
    # out-of-fold examples. With no such examples use the existing Bayes fallback.
    selected = []
    for fold in folds:
        rows, _ = scoring_population(recipe, fold.evaluation, allow_empty=True)
        if not rows.empty:
            selected.append(replace(fold, evaluation=rows))
    return selected


def _evaluation_history(recipe, fixed, evaluation, *, rolling_source=None):
    if recipe.history_policy != ROLLING_OBSERVED:
        return fixed
    if rolling_source is not None:
        return rolling_source
    return pd.concat([fixed, evaluation], ignore_index=True)


def _refitted_rule_cutoff(cutoff, calibration_scores, refitted_scores):
    """Keep the held-out alert set when a refitted prior changes its probability scale."""
    alerts = calibration_scores >= cutoff
    if np.array_equal(refitted_scores >= cutoff, alerts):
        return cutoff
    boundary = (float(refitted_scores[alerts].min()) if alerts.any()
                else float(np.nextafter(refitted_scores.max(), np.inf)))
    return boundary if np.array_equal(refitted_scores >= boundary, alerts) else cutoff


def _rule_thresholds(recipe, states, raw_train, features):
    if recipe.task != "binary":
        return {}
    folds = _calibration_folds(raw_train, recipe)
    if not folds:
        return dict.fromkeys(states, _threshold(recipe))
    labels = []
    predictions = {name: [] for name in states}
    for fold in folds:
        training = candidate_train(fold.train, recipe, features)
        evaluation = candidate_train(fold.evaluation, recipe, features)
        fitted = _fit_rules(recipe, training)
        held = predict_baselines({name: fitted[name] for name in states}, evaluation)
        labels.append(fold.evaluation[recipe.target_col].to_numpy())
        for name in states:
            predictions[name].append(held[name])
    labels = np.concatenate(labels)
    cutoffs = {name: _threshold(recipe, labels, np.concatenate(parts), folds) for name, parts in predictions.items()}
    if recipe.chronological:
        # There is one disjoint calibration window. Translate its decisions, without
        # fitting another threshold to its labels, when full-data prior estimates shift.
        refitted = predict_baselines(states, evaluation)
        for name in refitted:
            cutoffs[name] = _refitted_rule_cutoff(cutoffs[name], held[name], refitted[name])
    return cutoffs


def _score_rules(fold, recipe, features, history_source):
    scored, mask = scoring_population(recipe, fold.evaluation)
    train = candidate_train(fold.train, recipe, features)
    evaluation = candidate_train(fold.evaluation, recipe, features)
    states = _fit_rules(recipe, train)
    thresholds = _rule_thresholds(recipe, states, fold.train, features)
    outputs = predict_baselines(states, evaluation)
    if recipe.temporal_rule_baselines:
        history = _evaluation_history(recipe, fold.train, fold.evaluation, rolling_source=history_source)
        outputs.update(predict_temporal_rules(
            recipe, history, fold.evaluation, fallback=states["constant_median"]["prediction"],
        ))
    collector = _SEARCH_RULE_OUTPUTS.get()
    if collector is not None and recipe.slice_specs:
        collector["by_fold"][fold.fold_id] = (outputs, thresholds)
    return {
        name: _score(recipe, scored, predictions[mask], thresholds.get(name))
        for name, predictions in outputs.items()
    }


def _restore_order(parts, positions, recipe):
    values = np.concatenate([
        normalize_predictions(recipe.task, part, len(rows), recipe.classes)
        for part, rows in zip(parts, positions, strict=True)
    ])
    return values[np.argsort(np.concatenate(positions))]


def _max_delta(first, second):
    with np.errstate(over="ignore"):
        delta = float(np.max(np.abs(first - second)))
    return min(delta, float(np.finfo(float).max))


def _parity(result):
    return min(result.parity_max_error, float(np.finfo(float).max))


@contextmanager
def _timed_phase(phase, fold_id=None, **details):
    started = perf_counter()
    try:
        yield
    except (kitchen.KitchenExecutionError, ValueError) as exc:
        # Keep the innermost failure, and preserve the original exception and sanitized traceback.
        if not hasattr(exc, "failure_context"):
            context = {"phase": phase, "elapsed_seconds": perf_counter() - started, **details}
            if fold_id is not None:
                context["fold_id"] = fold_id
            if isinstance(exc, kitchen.KitchenExecutionError):
                context["error"] = str(exc)
                if exc.worker_mode is not None:
                    context["worker_mode"] = exc.worker_mode
            exc.failure_context = context
        raise


def _candidate_calibration(source, train, recipe, features, *, quick=False, fold_id=None, timeout=None):
    if recipe.task != "binary":
        return None, 0.0, None, None
    with _timed_phase("threshold_split", fold_id):
        folds = _calibration_folds(train, recipe)
    if not folds:
        return _threshold(recipe), 0.0, None, None
    labels, estimates = [], []
    parity = 0.0
    # Static OOF models produce training-only threshold scores. Official and final models are replayed.
    verify_parity = recipe.chronological and not quick
    for index, fold in enumerate(folds, 1):
        with _timed_phase("threshold_calibration", fold_id, calibration_fold_id=fold.fold_id, calibration_split=index,
                          timeout_seconds=recipe.timeout if timeout is None else timeout):
            cutoff = fold.evaluation[recipe.origin_col].min() if recipe.chronological else None
            inputs = _candidate_fit_inputs(fold.train, recipe, features, cutoff)
            history = _evaluation_history(recipe, fold.train, fold.evaluation, rolling_source=train)
            batches, positions = candidate_batches(fold.evaluation, history, recipe, features)
            fitted = _fit_candidate(source, inputs, batches, recipe, verify_parity=verify_parity,
                                    execution_profile="screen_fast" if quick else "official_reproducible",
                                    timeout=timeout)
            estimates.append(_restore_order(fitted.predictions, positions, recipe))
            labels.append(fold.evaluation[recipe.target_col].to_numpy())
            if not quick:
                parity = max(parity, _parity(fitted))
    labels, estimates = np.concatenate(labels), np.concatenate(estimates)
    with _timed_phase("threshold_selection", fold_id):
        threshold = _threshold(recipe, labels, estimates, folds)
    return threshold, parity, labels, estimates


def _temporal_threshold(source, raw_train, recipe, features):
    threshold, parity, _, _ = _candidate_calibration(source, raw_train, recipe, features)
    return threshold, parity


def _check(fold_id, name, delta, **extra):
    return {
        "fold_id": fold_id, "check": name, "max_error": delta, "max_diff": delta,
        "passed": delta <= TOLERANCE, **extra,
    }


def _candidate_fit_inputs(raw_train, recipe, features, cutoff):
    train = candidate_train(raw_train, recipe, features, for_fit=True)
    if recipe.history_policy != ROLLING_OBSERVED:
        context = candidate_context(recipe)
        if recipe.auxiliary_target_cols:
            context["auxiliary_target_cols"] = list(recipe.auxiliary_target_cols)
        return train, context
    available_col = recipe.available_on_col or recipe.origin_col
    eligible = (
        raw_train[recipe.origin_col].lt(cutoff)
        & raw_train[recipe.target_on_col].lt(cutoff)
        & raw_train[available_col].lt(cutoff)
        & raw_train[recipe.target_col].notna()
    )
    history = _view(raw_train.loc[eligible], recipe, features, include_target=True, as_of=cutoff)
    publication_map = {feature: recipe.feature_available_on[feature] for feature in history_features(recipe, features)
                       if feature in recipe.feature_available_on}
    context = candidate_context(recipe, history=history)
    context.update({"history_cutoff": cutoff, "feature_available_on": publication_map})
    return train, context


def _same_fit_inputs(first, second):
    train, context = first
    compared_train, compared_context = second
    history = context["history_df"]
    return train.equals(compared_train) and (
        history is None or history.equals(compared_context["history_df"])
    )


def _fit_candidate(source, inputs, batches, recipe, *, verify_parity=True,
                   execution_profile="official_reproducible", collect_feature_importance=False, timeout=None):
    train, context = inputs
    return kitchen.run_candidate_batches(
        source, train, batches, recipe.target_col, context, timeout=recipe.timeout if timeout is None else timeout,
        **_module_kwargs(),
        **({} if verify_parity else {"verify_parity": False}),
        **({"execution_profile": execution_profile} if execution_profile == "screen_fast" else {}),
        **({"collect_feature_importance": True} if collect_feature_importance else {}),
    )


def _frozen_probe_predictions(source, fitted, batches, recipe):
    predictions = kitchen.predict_frozen_batches(
        source, fitted.model_bytes, batches, recipe.target_col, timeout=recipe.timeout,
        **_module_kwargs(),
    )
    return [
        normalize_predictions(recipe.task, prediction, len(frame), recipe.classes)
        for prediction, (frame, _) in zip(predictions, batches, strict=True)
    ]


def _batch_mutation_checks(source, fitted, official, positions, original, fold, recipe, future_checks):
    batches, comparisons = [], []
    rng = np.random.default_rng(recipe.seed)
    for (frame, context), batch_positions in zip(official, positions, strict=True):
        for name, edited, actual, expected in batch_mutation_probes(frame, recipe, rng):
            batches.append((edited, context))
            comparisons.append((name, actual, batch_positions[expected]))
    errors = {}
    failure = {}
    if batches:
        try:
            with _timed_phase("batch_mutation", fold.fold_id):
                outputs = _frozen_probe_predictions(source, fitted, batches, recipe)
        except (kitchen.KitchenExecutionError, ValueError) as exc:
            errors = {name: _FAILED_ERROR for name, _, _ in comparisons}
            failure["failure_context"] = exc.failure_context
        else:
            for output, (name, actual, expected) in zip(outputs, comparisons, strict=True):
                errors[name] = max(errors.get(name, 0.0), _max_delta(output[actual], original[expected]))
    if future_checks:
        # With one origin per official batch, future shadows also exercise extra rows.
        perturbation, addition, _ = future_checks
        errors.setdefault("batch_split", addition["max_error"])
        errors.setdefault("other_row_mutation", perturbation["max_error"])
    combined = _check(fold.fold_id, "batch_and_other_row_mutation", max(errors.values(), default=0.0),
                      applicable=bool(errors), probes=errors, **failure)
    legacy = []
    if "row_order_invariance" in errors:
        legacy.append(_check(fold.fold_id, "row_order_invariance", errors["row_order_invariance"]))
    return combined, legacy


def _future_mutation_checks(source, fitted, inputs, original, full, fold, recipe, features, first_context):
    future = future_probes(fold.evaluation, full, recipe, features)
    if future is None:
        return _check(fold.fold_id, "future_mutation", 0.0, applicable=False), [], 0.0
    parity = 0.0
    deltas = [_FAILED_ERROR] * 3
    mutated = future.mutated_development
    mutated_inputs = _candidate_fit_inputs(mutated.loc[fold.train.index], recipe, features, fold.train_end)
    anchor = mutated.loc[fold.evaluation.iloc[future.positions].index]
    history = _evaluation_history(recipe, mutated.loc[fold.train.index], anchor, rolling_source=mutated)
    replay_batches, replay_positions = candidate_batches(anchor, history, recipe, features)
    needs_refit = not _same_fit_inputs(inputs, mutated_inputs)
    failure = {}
    try:
        with _timed_phase("future_mutation", fold.fold_id):
            direct_batches = [(future.reference[0], first_context), (future.perturbed[0], first_context)]
            if not needs_refit:
                direct_batches.extend(replay_batches)
            reference, perturbed, *replay_predictions = _frozen_probe_predictions(source, fitted, direct_batches, recipe)
            size = len(future.positions)
            deltas[0] = _max_delta(reference[:size], perturbed[:size])
            deltas[1] = _max_delta(original[future.positions], reference[:size])
            if needs_refit:
                replay = _fit_candidate(source, mutated_inputs, replay_batches, recipe)
                replay_predictions = replay.predictions
                parity = _parity(replay)
            mutated_predictions = _restore_order(replay_predictions, replay_positions, recipe)
            deltas[2] = _max_delta(original[future.positions], mutated_predictions)
    except (kitchen.KitchenExecutionError, ValueError) as exc:
        failure["failure_context"] = exc.failure_context
    combined = _check(fold.fold_id, "future_mutation", max(deltas), applicable=True, origin=future.origin, **failure)
    legacy = [
        _check(fold.fold_id, name, delta, origin=future.origin)
        for name, delta in zip(
            ("future_perturbation", "future_addition", "dataset_future_perturbation"), deltas, strict=True,
        )
    ]
    return combined, legacy, parity


def _repeat_and_boundary_checks(source, fitted, inputs, official, positions, original, full, fold, recipe, features):
    mutated_train, mutated = training_boundary_replay(full, fold, recipe)
    mutated_inputs = _candidate_fit_inputs(mutated_train, recipe, features, fold.train_end)
    same_training = _same_fit_inputs(inputs, mutated_inputs)
    rolling = recipe.history_policy == ROLLING_OBSERVED
    if rolling:
        # Training labels are perturbed outside the training window. Replay the
        # same admissible observations to isolate their effect on fitted state.
        replay_batches, replay_positions = official, positions
    else:
        # Deliberately offer the mutated history in this probe: fixed-history
        # candidates must not react to labels outside their training window.
        replay_batches, replay_positions = candidate_batches(fold.evaluation, mutated, recipe, features)
    repeat_delta = boundary_delta = _FAILED_ERROR
    state_equal = False
    model_bytes_equal = prediction_delta = None
    parity = 0.0
    repeated = None
    repeat_failure = {}
    boundary_failure = {}
    try:
        with _timed_phase("repeatability_baseline", fold.fold_id):
            repeated = _fit_candidate(source, mutated_inputs if same_training else inputs, official, recipe)
            repeated_predictions = _restore_order(repeated.predictions, positions, recipe)
            repeat_delta = _max_delta(original, repeated_predictions)
            parity = _parity(repeated)
    except (kitchen.KitchenExecutionError, ValueError) as exc:
        repeat_failure["failure_context"] = exc.failure_context
    if repeated is not None:
        try:
            with _timed_phase("training_boundary_mutation", fold.fold_id):
                if same_training:
                    # This independent fit ran on the same projected training input.
                    replay = repeated
                    predictions = (
                        _frozen_probe_predictions(source, replay, replay_batches, recipe)
                        if recipe.chronological and not rolling else replay.predictions
                    )
                else:
                    replay = _fit_candidate(source, mutated_inputs, replay_batches, recipe)
                    predictions = replay.predictions
                model_bytes_equal = fitted.model_bytes == replay.model_bytes
                fitted_digest = getattr(fitted, "semantic_state_sha256", None)
                replay_digest = getattr(replay, "semantic_state_sha256", None)
                state_equal = (fitted_digest == replay_digest if fitted_digest and replay_digest
                               else model_bytes_equal)
                prediction_delta = _max_delta(original, _restore_order(predictions, replay_positions, recipe))
                boundary_delta = prediction_delta if state_equal else _FAILED_ERROR
                parity = max(parity, _parity(replay))
        except (kitchen.KitchenExecutionError, ValueError) as exc:
            boundary_failure["failure_context"] = exc.failure_context
    repeat = _check(fold.fold_id, "repeatability_baseline", repeat_delta, **repeat_failure)
    boundary = _check(fold.fold_id, "training_boundary_mutation", boundary_delta,
                      model_state_equal=state_equal, model_bytes_equal=model_bytes_equal,
                      prediction_max_error=prediction_delta, **boundary_failure)
    return repeat, boundary, max(parity, repeat_delta)


def _candidate_fold(source, full, fold, recipe, features, baseline):
    inputs = _candidate_fit_inputs(fold.train, recipe, features, fold.train_end)
    history = _evaluation_history(recipe, fold.train, fold.evaluation, rolling_source=full)
    official, positions = candidate_batches(fold.evaluation, history, recipe, features)
    search_rules = _SEARCH_RULE_OUTPUTS.get()
    with _timed_phase("official_fit", fold.fold_id):
        fitted = _fit_candidate(
            source, inputs, official, recipe,
            **({"collect_feature_importance": True} if search_rules is not None else {}),
        )
        original = _restore_order(fitted.predictions, positions, recipe)
    repeat, boundary, repeat_parity = _repeat_and_boundary_checks(
        source, fitted, inputs, official, positions, original, full, fold, recipe, features,
    )
    future, future_legacy, future_parity = _future_mutation_checks(
        source, fitted, inputs, original, full, fold, recipe, features, official[0][1],
    )
    batch, batch_legacy = _batch_mutation_checks(source, fitted, official, positions, original, fold, recipe, future_legacy)
    checks = [repeat, future, batch, boundary, *batch_legacy, *future_legacy]
    threshold, calibration_parity, calibration_targets, _ = _candidate_calibration(
        source, fold.train, recipe, features, fold_id=fold.fold_id,
    )
    parity = max(_parity(fitted), repeat_parity, future_parity, calibration_parity)
    scored, mask = scoring_population(recipe, fold.evaluation)
    scores = _score(recipe, scored, original[mask], threshold, baseline.get("avg_decision_cost"))
    scores.update(_shortfall_gains(recipe, scores, baseline))
    scores["baseline_gain"] = _gain(recipe, baseline, scores)
    result = {"fold_id": fold.fold_id, "metrics": scores}
    if recipe.primary_slice_id is not None:
        result.update(primary_slice_id=recipe.primary_slice_id, scored_rows=len(scored))
    from .components.contracts import _training_diagnostics
    diagnostics = _training_diagnostics(getattr(fitted, 'training_diagnostics', None))
    if diagnostics:
        result['training_diagnostics'] = diagnostics
    if recipe.threshold_policy == EMPIRICAL_CALIBRATION and calibration_targets is None:
        result["threshold_fallback"] = BAYES_COST
    if fitted.blend_weights is not None:
        result["blend_weights"] = list(fitted.blend_weights)
    if recipe.task in {"ranking", "regression"}:
        result["strongest_baseline_metrics"] = baseline
    collector = _SEARCH_PREDICTIONS.get()
    if collector is not None:
        rows = search_prediction_view(fold.evaluation, recipe, features)
        if recipe.row_id_col:
            rows[recipe.row_id_col] = fold.evaluation[recipe.row_id_col].to_numpy()
        rows = rows.drop(columns=["fold_id"], errors="ignore")
        rows.insert(0, "fold_id", fold.fold_id)
        rows["actual"] = fold.evaluation[recipe.target_col].to_numpy()
        if recipe.task == "regression":
            rows["predicted"] = original
            rows["residual"] = rows["actual"] - rows["predicted"]
            rows["abs_error"] = rows["residual"].abs()
        elif recipe.task == "binary":
            rows["predicted_prob"] = original
        elif recipe.task == "multiclass":
            rows["predicted_class"] = np.asarray(recipe.classes)[np.argmax(original, axis=1)]
            for index, label in enumerate(recipe.classes):
                rows[f"prob_{label}"] = original[:, index]
        else:
            rows["predicted_score"] = original
        collector.setdefault(tuple(features), []).append((rows, fold, original))
    if search_rules is not None and all(check["passed"] for check in checks) and parity <= TOLERANCE:
        if recipe.slice_specs:
            outputs, thresholds = search_rules["by_fold"][fold.fold_id]
            strongest = search_rules["strongest"]
            result["slices"] = score_search_slices(
                recipe, fold, recipe.slice_specs, original, outputs[strongest],
                approved_features=search_rules["approved_features"], model_threshold=threshold,
                rule_threshold=thresholds.get(strongest), strongest_rule=strongest, score=_score,
            )
        native = search_native_importance(getattr(fitted, "feature_importance", None), features, recipe)
        if native is not None:
            result["feature_importance"] = native
        elif getattr(fitted, "model_bytes", None):
            primary = _primary_metric(recipe)

            def predict_scores(perturbations):
                predictions = _frozen_probe_predictions(
                    source, fitted, [batch for part in perturbations for batch in part], recipe,
                )
                for offset in range(0, len(predictions), len(official)):
                    predicted = _restore_order(predictions[offset:offset + len(official)], positions, recipe)
                    yield _score(recipe, scored, predicted[mask], threshold)[primary]

            try:
                result["feature_importance"] = search_permutation_importance(
                    recipe, official, features, scores[primary], primary_metric=primary, predict_scores=predict_scores,
                )
            except (kitchen.KitchenExecutionError, ValueError):
                result["feature_importance"] = {"method": "search_permutation", "status": "unavailable", "features": []}
    return result, checks, parity


def _worst_fold(recipe, fold_results):
    comparable = fold_results
    worst_metric = _primary_metric(recipe)
    if recipe.task == "ranking":
        comparable = [fold for fold in fold_results if fold["metrics"]["error_diagnostics"]["positive_outcome_origins"]] or fold_results
        if _worst_metric(recipe) == "worst_origin_capture":
            worst_metric = "worst_origin_capture"
    return max(comparable, key=lambda item: _direction(recipe, item["metrics"][worst_metric]))["fold_id"]


def _evaluate_subset(source, development, folds, recipe, features, best_rule_folds, best_rule):
    fold_results, checks, parity = [], [], []
    for fold, baseline in zip(folds, best_rule_folds, strict=True):
        with _timed_phase("fold_evaluation", fold.fold_id):
            scored, fold_checks, delta = _candidate_fold(source, development, fold, recipe, features, baseline)
        fold_results.append(scored)
        checks.extend(fold_checks)
        parity.append(delta)
    metrics = _aggregate(recipe, (fold["metrics"] for fold in fold_results))
    metrics["baseline_gain"] = _gain(recipe, best_rule, metrics)
    return {
        "metrics": metrics, "folds": fold_results, "worst_fold": _worst_fold(recipe, fold_results),
        'training_diagnostics': {'by_fold': {fold['fold_id']: fold['training_diagnostics']
                                            for fold in fold_results if fold.get('training_diagnostics')}},
        "error_diagnostics": {"by_fold": {
            fold["fold_id"]: fold["metrics"]["error_diagnostics"] for fold in fold_results
        }},
        "leakage_check": {
            "passed": all(check["passed"] for check in checks),
            "max_error": max((check["max_error"] for check in checks), default=0.0),
            "checks": checks,
        },
        "reproducibility": {"passed": max(parity) <= TOLERANCE, "max_error": max(parity)},
    }


def _search_development(development, recipe):
    if recipe.confirmation_fraction is not None:
        train, _ = static_confirmation_indices(development, recipe)
        return development.iloc[train]
    if not (recipe.confirmation_folds or recipe.cohort_on_col):
        return development
    return development.loc[_chronological_search_mask(development, recipe)]


def _frozen_recipe(recipe, policy, development):
    if "classes" in policy:
        return replace(recipe, classes=tuple(policy["classes"]))
    return resolve_classes(recipe, _search_development(development, recipe))


def _rank_rules(folds, recipe, features, history_source):
    by_fold = []
    for fold in folds:
        with _timed_phase("baseline_scoring", fold.fold_id):
            by_fold.append(_score_rules(fold, recipe, features, history_source))
    baselines = {
        name: _aggregate(recipe, (fold[name] for fold in by_fold))
        for name in by_fold[0]
    }
    primary = _primary_metric(recipe)
    ranked = sorted(baselines, key=lambda name: (
        _direction(recipe, baselines[name][primary]),
        # Separated calibration can give distinct probability rules identical
        # alert costs. Prefer the more accurate probabilities on that tie.
        baselines[name]["brier"] if primary == "avg_decision_cost" and recipe.threshold_policy == EMPIRICAL_CALIBRATION else 0.0,
        name if recipe.regression_large_shortfall_threshold is not None else "",
    ))
    if recipe.regression_large_shortfall_threshold is not None:
        strongest = ranked[0]
        for name in ranked:
            baselines[name] = _aggregate(recipe, (
                {**fold[name], **_shortfall_gains(recipe, fold[name], fold[strongest])} for fold in by_fold
            ))
    return baselines, by_fold, ranked


def _eligible_rule(recipe, baselines, ranked):
    primary = _primary_metric(recipe)
    return next((name for name in ranked if math.isfinite(_direction(recipe, baselines[name][primary]))
                 and _passes(recipe, baselines[name])), None)


def _confirm_candidate(source, development, recipe, folds, features, rule_features):
    try:
        with _timed_phase("confirmation"):
            baselines, rule_folds, ranked = _rank_rules(folds, recipe, rule_features, development)
            strongest = ranked[0]
            result = _evaluate_subset(
                source, development, folds, recipe, features,
                [fold[strongest] for fold in rule_folds], baselines[strongest],
            )
    except (kitchen.KitchenExecutionError, ValueError) as exc:
        return {"evaluated": True, "passed": False, "status": "CANDIDATE_EVALUATION_FAILED",
                "failure_context": getattr(exc, "failure_context", None)}
    return {
        **result,
        "evaluated": True,
        **({"primary_slice_id": recipe.primary_slice_id,
            "scored_rows": sum(f["scored_rows"] for f in result["folds"])} if recipe.primary_slice_id else {}),
        "strongest_baseline": strongest,
        "strongest_baseline_metrics": baselines[strongest],
        **({"secondary_gate_results": _secondary_results(recipe, result["metrics"])} if recipe.secondary_gates else {}),
        "passed": (
            _passes(recipe, result["metrics"])
            and _passes_gain(recipe, result["metrics"])
            and result["leakage_check"]["passed"]
            and result["reproducibility"]["passed"]
        ),
    }


def _freeze_state(source, development, recipe, subsets, selected, best_rule, deployed_rule, decision,
                  *, deployment_refit=False, development_query_keys=None, search_max_train_rows=None):
    raw_train = final_training(development, recipe, deployment_refit=deployment_refit)
    rule_train = candidate_train(raw_train, recipe, subsets["all_features"])
    fitted_rules = _fit_rules(recipe, rule_train)
    names = {best_rule, deployed_rule} - {None}
    if recipe.task == "regression":
        # Fit every registered reference before sealing. The receipt can then
        # show each comparison without a second evaluation or any refitting.
        names.update(fitted_rules)
        names.update(f"temporal:{name}" for name in recipe.temporal_rule_baselines)
    temporal_names = sorted(names - fitted_rules.keys())
    rules = {name: fitted_rules[name] for name in sorted(names & fitted_rules.keys())}
    threshold_states = fitted_rules if recipe.chronological else rules
    thresholds = _rule_thresholds(recipe, threshold_states, raw_train, subsets["all_features"])
    policy = {
        "classes": recipe.classes, "rules": rules,
        "rule_thresholds": {name: value for name, value in thresholds.items() if name in rules},
    }
    if recipe.static_ranking:
        if development_query_keys is None:
            development_query_keys = static_ranking_query_keys(development, recipe)
        policy["development_query_digests"] = _ranking_query_digests(development_query_keys)
    if recipe.chronological:
        policy["monitoring_rules"] = fitted_rules
        policy["monitoring_rule_thresholds"] = thresholds
        if recipe.temporal_rule_baselines:
            policy["temporal_rule_fallback"] = fitted_rules["constant_median"]["prediction"]
    if temporal_names:
        policy["temporal_rules"] = temporal_names
        policy["temporal_rule_fallback"] = fitted_rules["constant_median"]["prediction"]
    snapshots = {"development.pkl": pickle.dumps(development, protocol=5)}
    final_error = 0.0
    diagnostics = {}
    if deployment_refit:
        diagnostics["final_fit_rows"] = len(raw_train)
    if decision == "deploy_ml":
        features = subsets[selected]
        inputs = _candidate_fit_inputs(raw_train, recipe, features, recipe.deployment_start)
        batches, _ = final_parity_probe(raw_train, development, recipe, features)
        row_ratio = len(raw_train) / search_max_train_rows if search_max_train_rows else 1.0
        timeout = recipe.timeout * max(2.5, row_ratio)
        with _timed_phase("final_fit", "final_training", timeout_seconds=timeout):
            fitted = _fit_candidate(source, inputs, batches, recipe, timeout=timeout)
            for prediction, (frame, _) in zip(fitted.predictions, batches, strict=True):
                normalize_predictions(recipe.task, prediction, len(frame), recipe.classes)
        final_error = _parity(fitted)
        if fitted.blend_weights is not None:
            diagnostics["blend_weights"] = list(fitted.blend_weights)
        if recipe.task == "binary":
            policy["ml_threshold"], calibration_parity, calibration_targets, _ = _candidate_calibration(
                source, raw_train, recipe, features, fold_id="final_training", timeout=timeout,
            )
            final_error = max(final_error, calibration_parity)
            if recipe.threshold_policy == EMPIRICAL_CALIBRATION and calibration_targets is None:
                policy["threshold_fallback"] = BAYES_COST
        snapshots["model.joblib"] = fitted.model_bytes
    elif recipe.threshold_policy == EMPIRICAL_CALIBRATION and not _calibration_folds(raw_train, recipe):
        policy["threshold_fallback"] = BAYES_COST
    snapshots["policy.pkl"] = pickle.dumps(policy, protocol=5)
    return snapshots, final_error, diagnostics


def _commit_run(output_dir, snapshots):
    manifest = _json_bytes({
        "version": _FORMAT,
        "files": {name: _digest(content) for name, content in snapshots.items()},
        "engine_sha256": _engine_digest(),
        "extra_allowed_modules": list(_EXTRA_MODULES.get()),
    })
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".referee-", dir=output_dir.parent, ignore_cleanup_errors=True) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        for name, content in snapshots.items():
            (stage / name).write_bytes(content)
        (stage / "manifest.json").write_bytes(manifest)
        anchor = _ledger() / "runs" / f"{_digest(manifest)}.json"
        try:
            _write_once(anchor, manifest)
        except FileExistsError:
            if anchor.read_bytes() != manifest:
                raise ValueError("The trusted referee run registry is inconsistent.") from None
        if output_dir.exists():
            raise ValueError("Referee output directory already exists.")
        publish_staged_directory(stage, output_dir)


def _read_recipe(recipe):
    recipe_bytes = _json_bytes(recipe) if isinstance(recipe, dict) else Path(recipe).read_bytes()
    document = json.loads(recipe_bytes)
    return recipe_bytes, document, parse_recipe(document)


def _development_input(development, *, legacy_dataframe=False):
    if isinstance(development, (str, os.PathLike)):
        development = Path(development).read_bytes()
    content = development if isinstance(development, bytes) else (
        None if legacy_dataframe else development.to_csv(index=False, lineterminator="\n").encode("utf-8")
    )
    return development, content


def _prepare_development(
    document, recipe, development, *, search_only=False, legacy_dataframe=False, preserve_source_rows=False,
    register=True, allow_chronological_holdout_rows=False,
):
    development, content = _development_input(development, legacy_dataframe=legacy_dataframe)
    if content is None:
        content = development.to_csv(index=False, lineterminator="\n").encode("utf-8")
    digest = _digest(content)
    if digest in recipe.holdout_digests:
        raise ValueError("Development input matches the sealed holdout SHA-256.")
    frame = prepare_frame(
        development, recipe, search_only=search_only, preserve_source_rows=preserve_source_rows,
        allow_chronological_holdout_rows=allow_chronological_holdout_rows,
    )
    if register:
        _register_recipe(recipe, document, digest)
    return frame, digest


def prepare_search_development(recipe, development):
    """Preregister the recipe and return only the unlocked Search partition."""
    _, document, parsed = _read_recipe(recipe)
    search, _ = _prepare_development(document, parsed, development, search_only=True)
    return resolve_classes(parsed, search), search


def _search_rule_recommendation(recipe, search, digest, features):
    baselines, _, ranked = _rank_rules(make_folds(search, recipe), recipe, features, search)
    strongest = ranked[0]
    eligible = _eligible_rule(recipe, baselines, ranked)
    primary = _primary_metric(recipe)
    return {
        "strongest_baseline": strongest, "strongest_baseline_score": baselines[strongest][primary],
        "strongest_baseline_metrics": baselines[strongest], "eligible_rule": eligible,
        "primary_metric": primary, "primary_score": baselines[eligible][primary] if eligible is not None else None,
        **({"primary_slice_id": recipe.primary_slice_id} if recipe.primary_slice_id else {}),
        "metrics": baselines.get(eligible), "development_sha256": digest,
    }


def evaluate_search_rules(recipe, development, *, allow_chronological_holdout_rows=False):
    """Score simple rules on Search, optionally filtering a combined chronological input."""
    _, document, recipe = _read_recipe(recipe)
    search, digest = _prepare_development(
        document, recipe, development, search_only=True, register=False,
        allow_chronological_holdout_rows=allow_chronological_holdout_rows,
    )
    recipe = resolve_classes(recipe, search)
    features = all_feature_subsets(search, recipe)["all_features"]
    return _search_rule_recommendation(recipe, search, digest, features)


def freeze_search_rule(recipe, development, output_dir, *, expected_recommendation):
    """Freeze the qualified Search rule for official Holdout scoring."""
    recipe_bytes, document, recipe = _read_recipe(recipe)
    if _confirmation_is_claimed(recipe):
        raise ValueError("A Search rule cannot replace a candidate after independent Confirmation has started.")
    development, _ = _development_input(development, legacy_dataframe=True)
    search, digest = _prepare_development(document, recipe, development, search_only=True, register=False)
    recipe = resolve_classes(recipe, search)
    subsets = all_feature_subsets(search, recipe)
    recommendation = _search_rule_recommendation(recipe, search, digest, subsets["all_features"])
    deployed_rule = recommendation["eligible_rule"]
    if deployed_rule is None or recommendation != expected_recommendation:
        raise ValueError("The qualified Search rule recommendation does not match the design run.")
    # The static Confirmation split has already been removed from this frame.
    fit_recipe = replace(recipe, confirmation_fraction=None)
    query_keys = static_ranking_query_keys(development, recipe) if recipe.static_ranking else None
    _register_recipe(recipe, document, digest)
    snapshots, _, _ = _freeze_state(
        None, search, fit_recipe, subsets, "all_features", recommendation["strongest_baseline"],
        deployed_rule, "deploy_rule", development_query_keys=query_keys,
    )
    report = {
        **recommendation, "status": "QUALIFIED", "deployment_recommendation": "deploy_rule",
        "pre_holdout_recommendation": "deploy_rule",
        "deployed_rule": deployed_rule, "task": recipe.task,
    }
    snapshots.update({
        "recipe.json": recipe_bytes,
        "report.json": _json_bytes(report),
        "rule_recommendation.json": _json_bytes(recommendation),
    })
    _commit_run(Path(output_dir), snapshots)
    return report


def search_anchor_fold_ids(recipe):
    """Return the outer registered Search folds, without preparing any evaluation rows."""
    ids = recipe.search_fold_ids
    return (ids[0], ids[-1]) if len(ids) > 1 else ids


def summarize_anchor_screens(recipe, screens):
    """Combine exactly the registered Search anchors using the referee's task metrics."""
    if tuple(screen["fold_id"] for screen in screens) != search_anchor_fold_ids(recipe):
        raise ValueError("Anchor scoring requires the first and last registered Search folds.")
    folds = [
        {"fold_id": screen["fold_id"], "metrics": {**screen["metrics"], "error_diagnostics": screen["error_diagnostics"]}}
        for screen in screens
    ]
    metrics = _aggregate(recipe, (fold["metrics"] for fold in folds))
    primary = _primary_metric(recipe)
    return {
        **({"primary_slice_id": recipe.primary_slice_id} if recipe.primary_slice_id else {}),
        "primary_metric": primary, "primary_score": metrics[primary], "metrics": metrics,
        "worst_fold": _worst_fold(recipe, folds),
        "error_diagnostics": {"by_fold": {screen["fold_id"]: screen["error_diagnostics"] for screen in screens}},
    }


@contextmanager
def screen_training_limit(rows: int):
    """Opt a Studio session into bounded training for exploratory screens only."""
    if type(rows) is not int or rows < 1:
        raise ValueError("Screen training limit must be a positive integer.")
    token = _SCREEN_TRAINING_LIMIT.set(rows)
    try:
        yield
    finally:
        _SCREEN_TRAINING_LIMIT.reset(token)


def _screen_training(train, recipe, source):
    """Sample within the already isolated training fold, preserving its row order."""
    limit = _SCREEN_TRAINING_LIMIT.get()
    if limit is None or len(train) <= limit:
        return train
    # Retain enough support for inner CV and training-only threshold calibration.
    minimum = max(10, recipe.n_splits)
    if (limit < minimum * max(1, len(recipe.classes)) or recipe.split_mode not in {"kfold", "stratified_kfold"}
            or recipe.task == "ranking" or recipe.query_col or (recipe.task == "binary" and recipe.capacity is not None)
            or recipe.slice_specs or recipe.auxiliary_target_cols or "sample_weight" in source
            or recipe.regression_large_shortfall_threshold is not None):
        return train
    rng = np.random.default_rng(recipe.seed)
    if recipe.task == "regression":
        positions = rng.choice(len(train), limit, replace=False)
    else:
        groups = train.groupby(recipe.target_col, sort=False, observed=True).indices
        if set(groups) != set(recipe.classes):
            return train
        # Largest remainders preserve the exact budget without building the unused split.
        counts = np.asarray([len(rows) for rows in groups.values()], dtype=np.int64)
        sizes, remainder = np.divmod(counts * limit, len(train))
        if sizes.min() < minimum:
            return train
        sizes[np.argsort(-remainder, kind="stable")[:limit - sizes.sum()]] += 1
        positions = np.concatenate([rng.choice(rows, size, replace=False)
                                    for rows, size in zip(groups.values(), sizes, strict=True)])
    positions.sort()
    return train.iloc[positions]


@_module_scope
def quick_screen_candidate(
    candidate_path, recipe, development, *, fold_id=None, fold_index=None, fold_ids=None, journal_dir=None,
    candidate_id=None, parent_id=None, hypothesis=None, family_id=None, include_prediction_errors=False,
    include_blend_inputs=False, extra_allowed_modules: Iterable[str] = (), before_fold=None,
):
    """Score Search folds against one fixed rule, with no replay or mutation probes."""
    start = perf_counter()
    source_bytes = Path(candidate_path).read_bytes()
    source = source_bytes.decode("utf-8-sig")
    kitchen.validate_candidate(source, **_module_kwargs())
    recipe, search = prepare_search_development(recipe, development)
    if fold_ids is not None:
        requested = tuple(fold_ids)
        if (fold_id is not None or fold_index is not None or not requested
                or not all(name in recipe.search_fold_ids for name in requested)
                or len(set(requested)) != len(requested)):
            raise ValueError("Screening requires distinct registered Search folds.")
    elif fold_index is not None:
        ids = recipe.search_fold_ids
        if type(fold_index) is not int or not 0 <= fold_index < len(ids) or fold_id is not None:
            raise ValueError("Invalid Search fold index.")
        requested = (ids[fold_index],)
    else:
        requested = (fold_id if fold_id is not None else search_anchor_fold_ids(recipe)[0],)

    folds = [make_folds(search, recipe, fold_id=name)[0] for name in requested]
    features = all_feature_subsets(search, recipe)["all_features"]
    baselines, rules_by_fold, ranked = _rank_rules(folds, recipe, features, search)
    strongest = ranked[0]
    baseline = baselines[strongest]
    fold_reports, fold_scores = [], []
    for fold, rules in zip(folds, rules_by_fold, strict=True):
        if before_fold is not None:
            before_fold()
        report, scores = _quick_screen_fold(
            source, search, fold, recipe, features, strongest, rules[strongest],
            include_prediction_errors=include_prediction_errors, include_blend_inputs=include_blend_inputs,
        )
        fold_reports.append(report)
        fold_scores.append(scores)

    result = fold_reports[0]
    if fold_ids is not None:
        metrics = _aggregate(recipe, fold_scores)
        primary = _primary_metric(recipe)
        result = {
            "stage": "quick_screen", "task": recipe.task,
            "execution_profile": "screen_fast", "promotion_eligible": False,
            "primary_metric": primary, "primary_score": metrics[primary], "metrics": metrics,
            "strongest_baseline": strongest, "baseline_score": baseline[primary],
            "gain": _gain(recipe, baseline, metrics), "folds": fold_reports,
            "error_diagnostics": {"by_fold": {report["fold_id"]: report["error_diagnostics"]
                                              for report in fold_reports}},
        }
        if any("train_rows" in report for report in fold_reports):
            # Fold totals count each fit separately, including any unsampled folds.
            result["train_rows"] = sum(report.get("train_rows", len(fold.train))
                                       for report, fold in zip(fold_reports, folds, strict=True))
            result["available_train_rows"] = sum(len(fold.train) for fold in folds)
    result["elapsed_seconds"] = perf_counter() - start
    if recipe.primary_slice_id is not None:
        result.update(primary_slice_id=recipe.primary_slice_id, scored_rows=sum(item["scored_rows"] for item in fold_reports))
    if journal_dir is not None:
        append_search_journal(
            Path(journal_dir), candidate_id=candidate_id, parent_id=parent_id, hypothesis=hypothesis,
            code_sha256=_digest(source_bytes), search_primary_score=result["primary_score"],
            leakage_passed=None, deployment_recommendation="screened",
            stage="quick_screen", family_id=family_id,
        )
    return result


def _quick_screen_fold(
    source, search, fold, recipe, features, strongest, baseline, *, include_prediction_errors, include_blend_inputs,
):
    start = perf_counter()
    train = _screen_training(fold.train, recipe, source)
    inputs = _candidate_fit_inputs(train, recipe, features, fold.train_end)
    history = _evaluation_history(recipe, fold.train, fold.evaluation, rolling_source=search)
    batches, positions = candidate_batches(fold.evaluation, history, recipe, features)
    with kitchen._exception_diagnostics("quick_screen"):
        with _timed_phase("anchor_fit", fold.fold_id):
            fitted = _fit_candidate(source, inputs, batches, recipe, verify_parity=False, execution_profile="screen_fast")
            estimates = _restore_order(fitted.predictions, positions, recipe)
        threshold, _, calibration_targets, calibration_estimates = _candidate_calibration(
            source, train, recipe, features, quick=True, fold_id=fold.fold_id,
        )
    scored, mask = scoring_population(recipe, fold.evaluation)
    estimates = estimates[mask]
    scores = _score(recipe, scored, estimates, threshold, baseline.get("avg_decision_cost"))
    scores.update(_shortfall_gains(recipe, scores, baseline))
    metrics = _aggregate(recipe, [scores])
    baseline = _aggregate(recipe, [baseline])
    primary = _primary_metric(recipe)
    gain = _gain(recipe, baseline, metrics)
    result = {
        "stage": "quick_screen", "task": recipe.task, "fold_id": fold.fold_id,
        "execution_profile": "screen_fast", "promotion_eligible": False,
        "primary_metric": primary, "primary_score": metrics[primary],
        "strongest_baseline": strongest, "baseline_score": baseline[primary], "gain": gain,
        "elapsed_seconds": perf_counter() - start, "metrics": metrics,
        "error_diagnostics": scores["error_diagnostics"],
    }
    if train is not fold.train:
        result.update(train_rows=len(train), available_train_rows=len(fold.train))
    if recipe.primary_slice_id is not None:
        result["scored_rows"] = len(scored)
    if recipe.task == "binary":
        result["threshold_policy"] = recipe.threshold_policy
        if recipe.threshold_policy == EMPIRICAL_CALIBRATION and calibration_targets is None:
            result["threshold_fallback"] = BAYES_COST
    origin = recipe.origin_col or recipe.group_col
    if include_blend_inputs:
        result["_blend_inputs"] = {
            "estimates": estimates.tolist(), "targets": scored[recipe.target_col].tolist(),
            "origins": scored[origin].tolist() if origin else None,
            "row_ids": scored[recipe.row_id_col].tolist() if recipe.row_id_col else None,
            "calibration_targets": calibration_targets.tolist() if calibration_targets is not None else None,
            "calibration_estimates": calibration_estimates.tolist() if calibration_estimates is not None else None,
        }
    if include_prediction_errors:
        result["prediction_errors"] = prediction_errors(
            recipe.task, scored[recipe.target_col], estimates, classes=recipe.classes,
            origins=scored[origin] if origin is not None else None,
        ).tolist()
    return result, scores


def _full_search(source, search, recipe, subsets):
    folds = make_folds(search, recipe)
    rule_outputs = {"by_fold": {}} if recipe.slice_specs or recipe.contract_id else None
    token = _SEARCH_RULE_OUTPUTS.set(rule_outputs)
    try:
        baselines, rule_folds, ranked_rules = _rank_rules(folds, recipe, subsets["all_features"], search)
        primary = _primary_metric(recipe)
        best_rule = ranked_rules[0]
        practical_rule = _eligible_rule(recipe, baselines, ranked_rules)
        comparisons = [fold[best_rule] for fold in rule_folds]
        if rule_outputs is not None:
            rule_outputs.update(strongest=best_rule, approved_features=subsets["all_features"])
        results = {
            name: _evaluate_subset(source, search, folds, recipe, features, comparisons, baselines[best_rule])
            for name, features in subsets.items()
        }
    finally:
        _SEARCH_RULE_OUTPUTS.reset(token)
    ordered = sorted(results, key=lambda name: _direction(recipe, results[name]["metrics"][primary]))
    eligible = [name for name in ordered if _passes(recipe, results[name]["metrics"])]
    selected = (eligible or ordered)[0]
    chosen = results[selected]
    leakage = {
        "passed": all(result["leakage_check"]["passed"] for result in results.values()),
        "max_error": max(result["leakage_check"]["max_error"] for result in results.values()),
        "checks": [{**check, "feature_subset": name} for name, result in results.items()
                   for check in result["leakage_check"]["checks"]],
    }
    parity = max(result["reproducibility"]["max_error"] for result in results.values())
    status = "QUALIFIED" if parity <= TOLERANCE else "DISQUALIFIED_REPRODUCIBILITY"
    if not leakage["passed"]:
        status = "DISQUALIFIED_LEAKAGE"
    report = {
        "task": recipe.task, "split_mode": recipe.split_mode, "status": status,
        "primary_metric": primary, "objective_spec": objective_for(recipe).model_dump(mode="json"), "gate": recipe.gate,
        "deployment_recommendation": "hold_needs_data_or_enrichment", "selected_feature_subset": selected,
        "strongest_baseline": best_rule, "eligible_rule": practical_rule, "deployed_rule": None,
        "metrics": chosen["metrics"], "folds": chosen["folds"],
        "search_max_train_rows": max(len(fold.train) for fold in folds),
        'training_diagnostics': chosen.get('training_diagnostics', {}),
        "worst_fold": chosen["worst_fold"], "error_diagnostics": chosen["error_diagnostics"],
        "baselines": baselines, "ablations": {name: result["metrics"] for name, result in results.items()},
        "leakage_check": leakage, "reproducibility": {"passed": parity <= TOLERANCE, "max_error": parity},
        "leakage_checks": leakage,
        "delivery_disclosure": delivery_disclosure(recipe),
    }
    if recipe.secondary_gates:
        report["secondary_gates"] = recipe.secondary_gates
        report["secondary_gate_results"] = _secondary_results(recipe, chosen["metrics"])
    if recipe.primary_slice_id is not None:
        report.update(primary_slice_id=recipe.primary_slice_id, scored_rows=sum(f["scored_rows"] for f in chosen["folds"]))
    if rule_outputs is not None:
        report["feature_importance"] = search_feature_importance(chosen["folds"])
        report["slices"] = [item for fold in chosen["folds"] for item in fold.get("slices", ())]
    if recipe.task == "binary":
        report["threshold_policy"] = recipe.threshold_policy
    qualified = status == "QUALIFIED" and bool(eligible) and _passes_gain(recipe, chosen["metrics"])
    return report, qualified, practical_rule


def _confirmation_search(search_run_dir, source_bytes, document, development_digest, recipe):
    files, manifest_digest = _open_run(search_run_dir, check_engine=True)
    if (
        files["candidate_pipeline.py"] != _digest(source_bytes)
        or json.loads(_snapshot(search_run_dir, files, "recipe.json")) != document
    ):
        raise ValueError("Confirmation must use the exact Search candidate and registered recipe.")
    report = json.loads(_snapshot(search_run_dir, files, "report.json"))
    if report.get("stage") != "search" or not report.get("search_qualified"):
        raise ValueError("Confirmation requires a qualified Search-only referee run.")
    if report.get("development_sha256") != development_digest:
        raise ValueError("Confirmation must use the exact registered Search development input.")
    if not (recipe.confirmation_folds or recipe.confirmation_fraction is not None):
        raise ValueError("Staged Confirmation requires a registered, locked Confirmation partition.")
    return report, manifest_digest


def _allows_rule_fallback(recipe, report, practical_rule):
    return (report["status"] == "QUALIFIED" and practical_rule is not None
            and not _passes_gain(recipe, report["metrics"])
            and (report["metrics"].get("baseline_gain") is not None or not _quality_gate_specs(recipe)))


@kitchen._exception_diagnostics("confirmation")
def _finalize_development(source, development, recipe, subsets, report, search_qualified, practical_rule, folds,
                          *, confirmation_claim=None):
    selected = report["selected_feature_subset"]
    best_rule = report["strongest_baseline"]
    decision = report["deployment_recommendation"]
    confirmation = {"evaluated": False, "passed": False} if folds else None
    if search_qualified:
        if folds:
            confirmation = _confirm_candidate(source, development, recipe, folds, subsets[selected], subsets["all_features"])
            if confirmation_claim is not None:
                _write_once(confirmation_claim.with_suffix(".result.json"), _json_bytes(confirmation))
        if confirmation is None or confirmation["passed"]:
            decision = "deploy_ml"
    elif _allows_rule_fallback(recipe, report, practical_rule):
        decision = "deploy_rule"

    snapshots = {}
    parity = report["reproducibility"]["max_error"]
    if decision in {"deploy_ml", "deploy_rule"}:
        deployed_rule = practical_rule if decision == "deploy_rule" else None
        refit = (recipe.final_fit_scope == "full_development_before_holdout"
                 and confirmation is not None and confirmation["passed"])
        try:
            with _timed_phase("finalization", "final_training"):
                snapshots, final_error, diagnostics = _freeze_state(
                    source, development, recipe, subsets, selected, best_rule, deployed_rule, decision,
                    deployment_refit=refit, search_max_train_rows=report.get("search_max_train_rows"),
                )
        except (kitchen.KitchenExecutionError, ValueError) as exc:
            # The sandbox cause carries a host-defined reason. Other messages may contain locked data.
            cause = exc.__cause__
            if isinstance(cause, kitchen.SandboxError):
                reason_code, error = cause.reason_code, cause.safe_message
            elif isinstance(exc, kitchen.KitchenExecutionError):
                reason_code, error = "finalization_worker_failed", "The isolated worker failed during finalization."
            else:
                reason_code, error = "finalization_invalid_state", "Finalization could not produce a valid frozen state."
            report["status"] = "FINALIZATION_FAILED"
            report["finalization_failure_context"] = {**exc.failure_context, "reason_code": reason_code, "error": error}
            decision = "hold_needs_data_or_enrichment"
        else:
            parity = max(parity, final_error)
            if final_error > TOLERANCE:
                report["finalization_failure_context"] = {
                    "phase": "final_prediction_replay",
                    "reason_code": "finalization_reproducibility_failed",
                    "error": "Finalization prediction replay exceeded the reproducibility tolerance.",
                }
                decision = "hold_needs_data_or_enrichment"
                snapshots = {}
            else:
                report.update(diagnostics)
    if confirmation is not None:
        parity = max(parity, confirmation.get("reproducibility", {}).get("max_error", 0.0))
    report.update({
        "deployment_recommendation": decision,
        "pre_holdout_recommendation": decision,
        "deployed_rule": practical_rule if decision == "deploy_rule" else None,
        "reproducibility": {"passed": parity <= TOLERANCE, "max_error": parity},
    })
    if parity > TOLERANCE:
        report["status"] = "DISQUALIFIED_REPRODUCIBILITY"
    confirmation_leakage = (confirmation or {}).get("leakage_check")
    if confirmation_leakage is not None:
        leakage = report["leakage_check"]
        report["leakage_checks"] = {
            "passed": leakage["passed"] and confirmation_leakage["passed"],
            "max_error": max(leakage["max_error"], confirmation_leakage["max_error"]),
            "checks": [*leakage["checks"], *(
                {**check, "feature_subset": selected} for check in confirmation_leakage["checks"]
            )],
        }
    if not report["leakage_checks"]["passed"]:
        report["status"] = "DISQUALIFIED_LEAKAGE"
    if confirmation is not None:
        report["confirmation"] = confirmation
    return snapshots


@_module_scope
def run_development(
    candidate_path, recipe, development, output_dir, *, evaluate_confirmation=True, search_run_dir=None,
    candidate_id=None, parent_id=None, hypothesis=None, family_id=None, shared_features_only=False,
    extra_allowed_modules: Iterable[str] = (),
):
    """Score Search folds and optionally validate a winner on locked Confirmation."""
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError("Referee output directory already exists.")
    if search_run_dir is not None and not evaluate_confirmation:
        raise ValueError("A prior Search run can only be used for staged Confirmation.")
    if search_run_dir is not None:
        _restore_modules(search_run_dir)
    source_bytes = Path(candidate_path).read_bytes()
    source = source_bytes.decode("utf-8-sig")
    kitchen.validate_candidate(source, **_module_kwargs())
    recipe_bytes, document, recipe = _read_recipe(recipe)
    locked = bool(recipe.confirmation_folds or recipe.confirmation_fraction is not None)
    if search_run_dir is not None and _confirmation_is_claimed(recipe):
        raise ValueError("This holdout already has a winner claimed for Hidden Confirmation.")
    snapshots = {}
    stage = None
    if search_run_dir is not None:
        development, content = _development_input(development)
        report, search_manifest = _confirmation_search(search_run_dir, source_bytes, document, _digest(content), recipe)
        claim = _claim_confirmation(recipe, search_manifest_sha256=search_manifest,
                                    recipe_sha256=_digest(recipe_bytes))
        if recipe.task in {"binary", "multiclass"} and not recipe.classes:
            recipe = resolve_classes(recipe, prepare_frame(development, recipe, search_only=True))
        frame = prepare_frame(development, recipe)
        folds = make_confirmation_folds(frame, recipe)
        subsets = all_feature_subsets(frame, recipe)
        report["search_reproducibility"] = report["reproducibility"]
        snapshots = _finalize_development(
            source, frame, recipe, subsets, report, True, None, folds, confirmation_claim=claim,
        )
        stage = "confirmation"
    else:
        development, _ = _development_input(development, legacy_dataframe=evaluate_confirmation)
        search, development_digest = _prepare_development(
            document, recipe, development, search_only=locked or not evaluate_confirmation,
            legacy_dataframe=evaluate_confirmation, preserve_source_rows=locked and evaluate_confirmation,
        )
        if evaluate_confirmation and locked and _confirmation_is_claimed(recipe):
            raise ValueError("This holdout already has a winner claimed for Hidden Confirmation.")
        recipe = resolve_classes(recipe, search)
        subsets = all_feature_subsets(search, recipe)
        if shared_features_only:
            subsets = {"all_features": subsets["all_features"]}
        predictions = {} if not evaluate_confirmation else None
        token = _SEARCH_PREDICTIONS.set(predictions)
        try:
            with kitchen._exception_diagnostics("confirmation" if evaluate_confirmation else "search"):
                report, search_qualified, practical_rule = _full_search(source, search, recipe, subsets)
        finally:
            _SEARCH_PREDICTIONS.reset(token)
        if evaluate_confirmation:
            claim = None
            if locked and search_qualified:
                claim = _claim_confirmation(
                    recipe, candidate_sha256=_digest(source_bytes), development_sha256=development_digest,
                )
            rule_fallback = not search_qualified and _allows_rule_fallback(recipe, report, practical_rule)
            frame = prepare_frame(development, recipe) if locked and (search_qualified or rule_fallback) else search
            folds = make_confirmation_folds(frame, recipe) if locked and search_qualified else ()
            if locked and not search_qualified:
                report["confirmation"] = {"evaluated": False, "passed": False}
            snapshots = _finalize_development(
                source, frame, recipe, subsets, report, search_qualified, practical_rule, folds,
                confirmation_claim=claim,
            )
        else:
            stage = "search"
            # Two registered subset names can refer to the same predictor tuple.
            parts = predictions.get(tuple(subsets[report["selected_feature_subset"]]), [])
            by_fold = {part[1].fold_id: part for part in reversed(parts)}
            parts = list(reversed(by_fold.values()))
            if parts:
                snapshots["search_predictions.csv"] = pd.concat([rows for rows, _, _ in parts], ignore_index=True).to_csv(
                    index=False, lineterminator="\n").encode("utf-8")
                if (recipe.contract_id and recipe.row_id_col
                        and report["leakage_check"]["passed"] and report["reproducibility"]["passed"]):
                    cache = SearchOOFCache(
                        contract_id=recipe.contract_id, data_sha256=development_digest,
                        bundle_id=candidate_id or _digest(source_bytes), classes=recipe.classes,
                    )
                    try:
                        for _, fold, values in parts:
                            cache.add_fold(fold, recipe, values, history_source=search)
                    except ValueError:
                        report["oof_cache_status"] = "unavailable_for_registered_folds"
                    else:
                        snapshots["search_oof_cache.json"] = cache.to_bytes()
                        report["oof_cache_status"] = "available"
            report["search_qualified"] = search_qualified
        report["development_sha256"] = development_digest
    if stage is not None:
        report["stage"] = stage
    if family_id is not None:
        report["family_id"] = family_id
    snapshots.update({"candidate_pipeline.py": source_bytes, "recipe.json": recipe_bytes, "report.json": _json_bytes(report)})
    _commit_run(output_dir, snapshots)
    append_search_journal(
        output_dir.parent, candidate_id=candidate_id, parent_id=parent_id, hypothesis=hypothesis,
        code_sha256=_digest(source_bytes), search_primary_score=report["metrics"][report["primary_metric"]],
        leakage_passed=report["leakage_check"]["passed"],
        deployment_recommendation="confirmation_hidden" if stage == "confirmation" else report["deployment_recommendation"],
        stage=stage, family_id=family_id,
    )
    return report


run_referee = run_development


def _open_run(run_dir, *, check_engine=False):
    run_dir = Path(run_dir)
    encoded = (run_dir / "manifest.json").read_bytes()
    digest = _digest(encoded)
    anchor = _ledger() / "runs" / f"{digest}.json"
    if not anchor.is_file() or anchor.read_bytes() != encoded:
        raise ValueError("Run manifest SHA-256 is absent from the trusted referee registry.")
    manifest = json.loads(encoded)
    files = manifest["files"]
    if (manifest.get("version") != _FORMAT or not _REQUIRED_SNAPSHOTS <= files.keys()
            or ("candidate_pipeline.py" not in files and not _RULE_SNAPSHOTS <= files.keys())):
        raise ValueError("Invalid referee run manifest.")
    if check_engine and manifest["engine_sha256"] != _engine_digest():
        raise ValueError("The installed referee implementation or scoring dependencies differ from the frozen run.")
    return files, digest


def _snapshot(run_dir, files, name):
    content = (Path(run_dir) / name).read_bytes()
    if _digest(content) != files.get(name):
        raise ValueError(f"Frozen {name} SHA-256 does not match the registered run.")
    return content


def load_search_oof_cache(run_dir) -> SearchOOFCache:
    """Read the host-owned OOF cache only from an anchored official Search run."""
    files, _ = _open_run(run_dir, check_engine=True)
    if "search_oof_cache.json" not in files:
        raise ValueError("This Search run has no verified OOF cache.")
    return SearchOOFCache.from_bytes(_snapshot(run_dir, files, "search_oof_cache.json"))


def _binary_period_stability(recipe, evaluation, predictions, rule_predictions, policy, baseline):
    """Compare the frozen action policies on fixed calendar periods in one scoring pass."""
    months = evaluation[recipe.cohort_column].dt.strftime("%Y-%m")
    periods = []
    model_slots, rule_slots = binary_capacity_masks(recipe, evaluation, predictions, rule_predictions)
    for month, positions in months.groupby(months, sort=True).indices.items():
        rows = evaluation.iloc[positions]
        model = _score(recipe, rows, predictions[positions], policy["ml_threshold"],
                       capacity_mask=model_slots[positions] if model_slots is not None else None)
        rule = _score(recipe, rows, rule_predictions[positions], policy["rule_thresholds"][baseline],
                      capacity_mask=rule_slots[positions] if rule_slots is not None else None)
        periods.append({
            "month": month, "rows": len(positions),
            "model_avg_decision_cost": model["avg_decision_cost"],
            "rule_avg_decision_cost": rule["avg_decision_cost"],
            "model_brier": model["brier"], "rule_brier": rule["brier"],
        })
    return periods


def _regression_holdout_rows(recipe, evaluation, predictions, baseline):
    rows = pd.DataFrame({"row_number": np.arange(1, len(evaluation) + 1)})
    if recipe.row_id_col is not None:
        ids = evaluation[recipe.row_id_col]
        # Keep spreadsheet applications from interpreting source identifiers as formulas.
        rows["row_id"] = ids.where(~ids.str.match(r"^\s*[=+@-]"), "'" + ids)
    for title, column in (("origin", recipe.origin_col), ("target_on", recipe.target_on_col),
                          ("cohort_on", recipe.cohort_on_col)):
        if column is not None:
            rows[title] = evaluation[column].map(pd.Timestamp.isoformat)
    rows["actual"] = evaluation[recipe.target_col]
    rows["prediction"] = predictions
    rows["strongest_baseline_prediction"] = baseline
    rows["absolute_error"] = (rows["prediction"] - rows["actual"]).abs()
    rows["strongest_baseline_absolute_error"] = (rows["strongest_baseline_prediction"] - rows["actual"]).abs()
    return rows.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _ranking_query_digests(keys):
    return sorted(_digest(key.encode("utf-8")) for key in set(keys))


def _holdout_artifacts(run_dir, ticket, state, *, custody=None):
    """Publish the trusted completed scores and any approved row artifact."""
    checkpoint = ticket.checkpoint
    encoded = (checkpoint / "holdout.json").read_bytes()
    result = json.loads(encoded)
    if (result.get("seal") != ticket.seal or result.get("status") != "OFFICIAL_HOLDOUT_SCORED"
            or state.get("result_sha256") != _digest(encoded)):
        raise ValueError("The claimed holdout has no matching official receipt.")
    artifacts = {"holdout.json": encoded, "evaluation.json": encoded}
    if rows := result.get("holdout_row_report"):
        if custody is not None:
            raise ValueError("An isolated evaluation cannot publish row-level results.")
        rows_content = (checkpoint / "holdout_rows.csv").read_bytes()
        if rows["file"] != "holdout_rows.csv" or rows["sha256"] != _digest(rows_content):
            raise ValueError("The official Holdout row report does not match its receipt.")
        artifacts = {"holdout_rows.csv": rows_content, **artifacts}
    if custody is not None:
        # A verified, existing checkpoint is the only input to transaction
        # recovery. Never compute a score or open a Holdout in this path.
        for name, content in artifacts.items():
            destination = run_dir / name
            if destination.exists() and destination.read_bytes() != content:
                raise ValueError("The claimed holdout has no matching official receipt.")
        ledger, frozen = custody
        ledger._commit_verified_receipt(frozen, _digest(encoded))
    for name, content in artifacts.items():
        destination = run_dir / name
        if destination.exists():
            if destination.read_bytes() != content:
                raise ValueError("The claimed holdout has no matching official receipt.")
        else:
            write_atomic_bytes(destination, content)
    return result, _digest(encoded)


def _save_holdout_result(ticket, result, rows):
    checkpoint = ticket.checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".holdout-", dir=checkpoint.parent, ignore_cleanup_errors=True) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        _write_once(staged / "holdout.json", _json_bytes(result))
        if rows is not None:
            _write_once(staged / "holdout_rows.csv", rows)
        publish_staged_directory(staged, checkpoint)


def _confirmed_result(recipe, files, report):
    """Authenticate the report's completed assessment against the private one-shot ledger."""
    assessment = report.get("confirmation")
    if not isinstance(assessment, dict) or assessment.get("evaluated") is not True:
        raise ValueError("No completed independent Confirmation was recorded for this run.")
    paths = _holdout_ledger_paths("confirmations", recipe.holdout_digests)
    primary = _ledger() / "confirmations" / f"{recipe.holdout_sha256}.json"
    claim_bytes = read_artifact_bytes(primary)
    claim = json.loads(claim_bytes)
    if any(read_artifact_bytes(path) != claim_bytes for path in paths):
        raise ValueError("Independent Confirmation alias bindings do not match.")
    if report.get("stage") == "confirmation":
        # Match the prior Search run already authenticated when the claim was
        # issued. Do not open any Search or Confirmation input data here.
        search_digest = claim.get("search_manifest_sha256", "") if isinstance(claim, dict) else ""
        if not isinstance(search_digest, str) or not re.fullmatch("[0-9a-f]{64}", search_digest):
            raise ValueError("Independent Confirmation has no matching Search claim.")
        encoded = read_artifact_bytes(_ledger() / "runs" / f"{search_digest}.json")
        if _digest(encoded) != search_digest:
            raise ValueError("Independent Confirmation Search claim is invalid.")
        search_files = json.loads(encoded)["files"]
        bound_recipe = claim.get("recipe_sha256", search_files.get("recipe.json"))
        if (search_files.get("candidate_pipeline.py") != files.get("candidate_pipeline.py")
                or bound_recipe != files.get("recipe.json")):
            raise ValueError("Independent Confirmation was claimed for a different candidate or recipe.")
    elif claim != {"candidate_sha256": files.get("candidate_pipeline.py"),
                  "development_sha256": report.get("development_sha256")}:
        raise ValueError("Independent Confirmation was claimed for a different candidate or development input.")
    if read_artifact_bytes(primary.with_suffix(".result.json")) != _json_bytes(assessment):
        raise ValueError("Independent Confirmation report differs from its trusted result.")
    return assessment


def _probe_passed(record):
    if not isinstance(record, dict):
        return False
    error = record.get("max_error")
    return record.get("passed") is True and type(error) in (int, float) and 0 <= error <= TOLERANCE


def _confirmation_eligible(recipe, assessment, report):
    scores = assessment.get("metrics") or {}
    return (assessment.get("passed") is True and report["status"] == "QUALIFIED"
            and report.get("pre_holdout_recommendation", report.get("deployment_recommendation")) == "deploy_ml"
            and _passes(recipe, scores) and _passes_gain(recipe, scores)
            and _probe_passed(assessment.get("leakage_check"))
            and _probe_passed(assessment.get("reproducibility"))
            and _probe_passed(report.get("leakage_checks", report.get("leakage_check")))
            and _probe_passed(report.get("reproducibility")))


def _verified_holdout_run(run_dir, approve_rule):
    files, manifest_digest = _open_run(run_dir, check_engine=True)
    _restore_modules(run_dir, manifest_digest=manifest_digest)
    report = json.loads(_snapshot(run_dir, files, "report.json"))
    decision = report.get("pre_holdout_recommendation", report.get("deployment_recommendation"))
    if report["status"] != "QUALIFIED" or not (decision == "deploy_ml" or (decision == "deploy_rule" and approve_rule is True)):
        raise ValueError("Official holdout scoring requires a qualified deploy_ml or explicitly approved deploy_rule.")
    recipe = parse_recipe(json.loads(_snapshot(run_dir, files, "recipe.json")))
    if "rule_recommendation.json" in files:
        recommendation = json.loads(_snapshot(run_dir, files, "rule_recommendation.json"))
        if (decision != "deploy_rule" or recommendation["eligible_rule"] != report["deployed_rule"]
                or recommendation["strongest_baseline"] != report["strongest_baseline"]):
            raise ValueError("Frozen Search rule recommendation does not match the registered run.")
    ticket = HoldoutTicket(
        manifest_digest, recipe.holdout_sha256, files.get("candidate_pipeline.py"), files["recipe.json"],
        files["model.joblib"] if decision == "deploy_ml" else files["policy.pkl"], recipe.holdout_identity_sha256,
    )
    return ticket, files, recipe, report, decision


class ReservedWithoutScoreReceipt(ValueError):
    """A verified one-shot attempt was reserved, but its score is not confirmed."""


def _isolated_ticket(ticket, files, recipe, context):
    """Recognize the evaluator's pinned deployment mode, never a role decision."""
    pinned = os.environ.get("HARNESS_ISOLATED_EVALUATOR_STORE_ID")
    if context is None:
        if pinned is not None:
            raise ValueError("Isolated evaluator custody is required by this deployment.")
        return ticket, None
    from harness.evaluator_reservation import CustodyContext, FrozenEvaluation

    if not isinstance(context, CustodyContext) or pinned != context.ledger.store_id:
        raise ValueError("Isolated evaluator custody must match the deployment store pin.")
    from harness.legacy_recovery_deny import require_legacy_unmarked_ledgers
    require_legacy_unmarked_ledgers(context.ledger)
    if recipe.release_error_examples or recipe.release_regression_holdout_rows:
        raise ValueError("Isolated evaluation requires aggregate-only Holdout reporting.")
    # Include both original and materialized digests from the frozen recipe,
    # plus any known alternate encodings registered by the evaluator host.
    if not isinstance(context.holdout_alias_digests, tuple):
        raise ValueError("Expected a tuple of registered alternate holdout digests.")
    alternate = (set(recipe.holdout_digests) | set(context.holdout_alias_digests)) - {ticket.holdout_sha256}
    frozen = FrozenEvaluation(
        context.family, context.edition, context.aliases,
        ticket.holdout_sha256, ticket.manifest_sha256, ticket.recipe_sha256,
        # A rule-only freeze has no source module. Its exact frozen report
        # identifies the chosen rule, and policy.pkl is its model artifact.
        ticket.candidate_sha256 or files["report.json"], ticket.model_sha256,
        tuple(sorted(alternate)),
    )
    ticket = replace(ticket, custody_binding_sha256=context.binding_sha256(frozen))
    return ticket, (context.ledger, frozen)


def _publish_holdout(run_dir, ticket, state, forward_binding, *, verify_files=None, custody=None):
    if custody is not None:
        ledger, frozen = custody
        registered = ledger.state(frozen)
        if registered.status == "unattempted":
            raise ValueError("There is no matching custody reservation for this Holdout.")
        if registered.status == "closed_without_result":
            raise ReservedWithoutScoreReceipt("The isolated evaluation was closed without a confirmed score.")
        if registered.status == "committed" and (
                state is None or state.get("result_sha256") != registered.result_sha256):
            raise ValueError("The committed custody result differs from the local Holdout claim.")
        if registered.status == "reserved" and state is None:
            raise ReservedWithoutScoreReceipt("The custody reservation is spent; no confirmed score is available.")
        if registered.status == "reserved" and state.get("status") == "committed":
            raise ValueError("The local Holdout was published before its custody result was committed.")
    if state is None:
        raise ValueError("The official Holdout result has no matching claim.")
    if not ticket.checkpoint.is_dir():
        message = ("This holdout has already been claimed; scoring outcome is unknown. "
                   "No durable receipt is available; do not rescore.")
        # A missing or malformed committed receipt is an integrity problem, not an
        # ordinary consumed reservation. Do not read row artifacts to diagnose it.
        if state == {"status": "pending", "seal": ticket.seal, "forward_binding": forward_binding}:
            for path in (ticket.checkpoint, *(run_dir / name for name in
                         ("holdout.json", "evaluation.json", "holdout_rows.csv"))):
                try:
                    path.lstat()
                except FileNotFoundError:
                    continue
                break
            else:
                raise ReservedWithoutScoreReceipt(message)
        raise ValueError(message)
    if verify_files is not None:
        for name in ("development.pkl", "policy.pkl", "candidate_pipeline.py", "model.joblib"):
            if name in verify_files:
                _snapshot(run_dir, verify_files, name)
    result, digest = _holdout_artifacts(run_dir, ticket, state, **({"custody": custody} if custody else {}))
    if state["status"] != "committed":
        ticket.commit(forward_binding, digest)
    return result


@_module_scope
def recover_holdout_receipt(run_dir, *, approve_rule=False, isolated_custody=None):
    """Repair publication only. This path cannot access the sealed input or execute a model."""
    ticket, files, recipe, _, _ = _verified_holdout_run(run_dir, approve_rule)
    ticket, custody = _isolated_ticket(ticket, files, recipe, isolated_custody)
    with ticket.locked():
        return _publish_holdout(Path(run_dir), ticket, ticket.state(None), None, verify_files=files,
                                **({"custody": custody} if custody else {}))


@_module_scope
def freeze_and_evaluate_holdout(run_dir, holdout_path, *, approve_rule=False, _forward_evidence=None,
                                _forward_binding=None, _reuse_committed=False,
                                _deferred_partition=None, isolated_custody=None,
                                extra_allowed_modules: Iterable[str] = ()):
    """Verify the frozen run, claim a preregistered holdout once and report aggregate scores."""
    if isolated_custody is not None:
        from harness.evaluator_reservation import CustodyContext
        from harness.legacy_recovery_deny import require_legacy_unmarked_ledgers
        if (not isinstance(isolated_custody, CustodyContext)
                or os.environ.get("HARNESS_ISOLATED_EVALUATOR_STORE_ID") != isolated_custody.ledger.store_id):
            raise ValueError("Isolated evaluator custody must match the deployment store pin.")
        require_legacy_unmarked_ledgers(isolated_custody.ledger)
    run_dir = Path(run_dir)
    ticket, files, recipe, report, decision = _verified_holdout_run(run_dir, approve_rule)
    ticket, custody = _isolated_ticket(ticket, files, recipe, isolated_custody)
    if custody is not None and (_forward_evidence is not None or _forward_binding is not None):
        raise ValueError("Forward callbacks are not supported by the isolated evaluator.")
    with ticket.locked():
        state = ticket.state(_forward_binding)
        if custody is not None:
            ledger, frozen = custody
            registered = ledger.state(frozen)
            if registered.status != "unattempted":
                if (registered.status == "committed" and state is not None
                        and state["status"] == "committed" and not _reuse_committed):
                    raise ValueError("This holdout has already been claimed for its one-time official evaluation.")
                return _publish_holdout(run_dir, ticket, state, _forward_binding, verify_files=files,
                                        custody=custody)
            if state is not None or ticket.checkpoint.exists():
                raise ValueError("The local Holdout record has no matching custody reservation.")
        if state is not None and state["status"] == "committed" and not _reuse_committed:
            raise ValueError("This holdout has already been claimed for its one-time official evaluation.")
        if state is not None or ticket.checkpoint.exists():
            return _publish_holdout(run_dir, ticket, state, _forward_binding, verify_files=files)
        if any((run_dir / name).exists() for name in ("holdout.json", "evaluation.json", "holdout_rows.csv")):
            raise ValueError("An official Holdout artifact already exists without its trusted result.")
        if _confirmation_is_claimed(recipe) and decision != "deploy_ml":
            raise ValueError("A Search rule cannot replace a candidate after independent Confirmation has started.")
        if decision == "deploy_ml" and (
            recipe.confirmation_folds or recipe.confirmation_fraction is not None or _confirmation_is_claimed(recipe)
        ):
            assessment = _confirmed_result(recipe, files, report)
            if not _confirmation_eligible(recipe, assessment, report):
                raise ValueError("Official Holdout scoring requires passing the registered independent Confirmation gates.")
        source = (_snapshot(run_dir, files, "candidate_pipeline.py").decode("utf-8-sig")
                  if "candidate_pipeline.py" in files else None)
        development = pickle.loads(_snapshot(run_dir, files, "development.pkl"))
        policy = pickle.loads(_snapshot(run_dir, files, "policy.pkl"))
        model_bytes = _snapshot(run_dir, files, "model.joblib") if decision == "deploy_ml" else None
        recipe = _frozen_recipe(recipe, policy, development)
        if model_bytes is not None:
            features = all_feature_subsets(development, recipe)[report["selected_feature_subset"]]
            batches, positions = final_parity_probe(final_training(development, recipe), development, recipe, features)
            with kitchen._exception_diagnostics("holdout"), _timed_phase("frozen_model_validation", "development"):
                parts = kitchen.predict_frozen_batches(
                    source, model_bytes, batches, recipe.target_col, timeout=recipe.timeout, **_module_kwargs(),
                )
                _restore_order(parts, positions, recipe)
        if _deferred_partition is not None:
            from harness._pipeline_partition import _deferred_external_inputs, _validate_deferred_external
            raw_development = _deferred_external_inputs(_deferred_partition, holdout_path, recipe, report)
        # Opening the sealed input consumes this first attempt, even if reading,
        # digest verification or parsing fails. Verify every claim alias under
        # the existing lock before the first read, not just before scoring.
        if custody is not None:
            # Burn the durable family/alias reservation first. A crash or
            # uncertainty before the legacy ticket is written cannot retry the
            # first read in this evaluator, even in a new worker/process.
            ledger.reserve(frozen)
        ticket.reserve(_forward_binding)
        if ticket.state(_forward_binding) != {"status": "pending", "seal": ticket.seal,
                                             "forward_binding": _forward_binding}:
            raise ValueError("The one-time holdout reservation could not be verified.")
        held = (read_artifact_bytes(Path(holdout_path)) if _deferred_partition is not None
                else Path(holdout_path).read_bytes())
        if _digest(held) != recipe.holdout_sha256:
            raise ValueError("Holdout SHA-256 does not match the preregistered digest.")
        if _deferred_partition is not None:
            _validate_deferred_external(raw_development, held, recipe)
        prepared = _preflight_holdout(held, recipe, development, policy)
        result, rows = _score_holdout(recipe, development, policy, report, decision, source, model_bytes,
                                      held, ticket.seal, _forward_evidence, prepared)
        state = ticket.bind_result(_forward_binding, _digest(_json_bytes(result)))
        _save_holdout_result(ticket, result, rows)
        return _publish_holdout(run_dir, ticket, state, _forward_binding,
                                **({"custody": custody} if custody else {}))


def _preflight_holdout(held, recipe, development, policy):
    """Validate the sealed projection and split boundaries before invoking any scorer."""
    evaluation = prepare_frame(held, recipe, holdout=True)
    excluded = set(recipe.auxiliary_target_cols)
    if recipe.duplicate_unit_col:
        excluded.add(recipe.duplicate_unit_col)
    columns = development.columns.difference(excluded, sort=False)
    if set(evaluation.columns) != set(columns):
        raise ValueError("The sealed holdout must have the development columns.")
    evaluation = evaluation.loc[:, columns]
    if recipe.static_ranking:
        check_ranking_query_partition(
            policy["development_query_digests"], _ranking_query_digests(static_ranking_query_keys(evaluation, recipe)),
            boundary="Development and sealed Holdout",
        )
    elif recipe.split_mode == "group_kfold" and set(evaluation[recipe.group_col]) & set(development[recipe.group_col]):
        raise ValueError("The sealed holdout and development must have disjoint groups for group_kfold.")
    if recipe.row_id_col and set(evaluation[recipe.row_id_col]) & set(development[recipe.row_id_col]):
        raise ValueError("The sealed holdout and development must have disjoint registered row identifiers.")
    return evaluation, *scoring_population(recipe, evaluation)


def _score_holdout(recipe, development, policy, report, decision, source, model_bytes,
                   held, seal, _forward_evidence, prepared):
    evaluation, scored, mask = prepared
    subsets = all_feature_subsets(development, recipe)
    projected = candidate_train(evaluation, recipe, subsets["all_features"])
    search_best_rule = best_rule = report["strongest_baseline"]
    rule_outputs = predict_baselines(policy["rules"], projected)
    history_source = _evaluation_history(recipe, development, evaluation)
    if policy.get("temporal_rules"):
        outputs = predict_temporal_rules(
            recipe, history_source, evaluation, fallback=policy["temporal_rule_fallback"],
            strict_history=_forward_evidence is not None,
        )
        rule_outputs.update({name: outputs[name] for name in policy["temporal_rules"]})
    baseline_scores = None
    if recipe.task == "regression":
        # Record the frozen references in the same claim. Only the registered
        # shortfall policy selects a comparator on the evaluation partition.
        baseline_scores = {name: _score(recipe, scored, prediction[mask]) for name, prediction in rule_outputs.items()}
        if recipe.regression_large_shortfall_threshold is not None:
            best_rule = min(baseline_scores, key=lambda name: (
                _direction(recipe, baseline_scores[name][_primary_metric(recipe)]), name,
            ))
        rule = baseline_scores[best_rule]
    else:
        rule = _score(recipe, scored, rule_outputs[best_rule][mask], policy["rule_thresholds"].get(best_rule))
    if model_bytes is None:
        deployed = report["deployed_rule"]
        predictions = rule_outputs[deployed]
        threshold = policy["rule_thresholds"].get(deployed)
    else:
        batches, positions = candidate_batches(
            evaluation, history_source, recipe, subsets[report["selected_feature_subset"]],
            strict_history=_forward_evidence is not None,
        )
        with kitchen._exception_diagnostics("holdout"), _timed_phase("holdout_prediction", "holdout"):
            parts = kitchen.predict_frozen_batches(source, model_bytes, batches, recipe.target_col,
                                                  timeout=recipe.timeout, **_module_kwargs())
        predictions = _restore_order(parts, positions, recipe)
        threshold = policy.get("ml_threshold")
    scores = _score(recipe, scored, predictions[mask], threshold, rule.get("avg_decision_cost"))
    scores.update(_shortfall_gains(recipe, scores, rule))
    official = _aggregate(recipe, [scores])
    official["baseline_gain"] = _gain(recipe, rule, scores)
    gate_results = {
        name: _metric_passes(official.get(metric), direction, limit)
        for name, (metric, direction, limit) in _quality_gate_specs(recipe).items()
    }
    primary = _primary_metric(recipe)
    gate_results["primary_metric_available"] = _metric_passes(official.get(primary), "min", -math.inf)
    if decision == "deploy_ml":
        gate_results["min_gain"] = _passes_gain(recipe, official)
        gate_results["strict_baseline_improvement"] = (official["baseline_gain"] is not None
                                                       and official["baseline_gain"] > 0)
    verdict = decision if all(gate_results.values()) else "hold_needs_data_or_enrichment"
    result = {
        "status": "OFFICIAL_HOLDOUT_SCORED", "task": recipe.task,
        "pre_holdout_recommendation": decision, "deployment_recommendation": verdict,
        # This is statistical eligibility under the registered criteria;
        # a task-specific interpretation is not a scorer decision.
        "assessment_eligible": all(gate_results.values()),
        "official_gate_results": gate_results,
        "seal": seal, "strongest_baseline": best_rule, "deployed_rule": report["deployed_rule"], "metrics": official,
        "delivery_disclosure": delivery_disclosure(recipe),
        "primary_metric": _primary_metric(recipe),
        "error_diagnostics": scores["error_diagnostics"],
        "strongest_baseline_result": {
            "metrics": _aggregate(recipe, [{**rule, **_shortfall_gains(recipe, rule, rule)}]),
            "error_diagnostics": rule["error_diagnostics"],
        },
    }
    if recipe.primary_slice_id is not None:
        result.update(primary_slice_id=recipe.primary_slice_id, scored_rows=len(scored))
    if recipe.release_error_examples:
        result["error_diagnostics"]["largest_errors"] = released_error_examples(
            recipe, scored, predictions[mask], rule_outputs[best_rule][mask],
        )
    if recipe.slice_specs:
        result["slices"] = {"by_fold": {"holdout": score_search_slices(
            recipe, Fold("holdout", development, evaluation), recipe.slice_specs,
            predictions, rule_outputs[search_best_rule], approved_features=subsets["all_features"],
            model_threshold=threshold, rule_threshold=policy["rule_thresholds"].get(search_best_rule),
            strongest_rule=search_best_rule, score=_score,
        )}}
    if recipe.task == "binary":
        result.update({
            "threshold_policy": recipe.threshold_policy,
            "bayes_threshold": bayes_cost_threshold(recipe.miss_cost, recipe.false_alarm_cost),
            "threshold": scores["threshold"],
        })
        if "threshold_fallback" in policy:
            result["threshold_fallback"] = policy["threshold_fallback"]
        result["strongest_baseline_result"]["threshold"] = rule["threshold"]
        if recipe.cohort_on_col and model_bytes is not None:
            result["period_stability"] = _binary_period_stability(
                recipe, scored, predictions[mask], rule_outputs[best_rule][mask], policy, best_rule,
            )
    if recipe.secondary_gates:
        result["secondary_gate_results"] = _secondary_results(recipe, official)
    if recipe.regression_large_shortfall_threshold is not None:
        result.update(
            search_strongest_baseline=search_best_rule,
            regression_large_shortfall_threshold=recipe.regression_large_shortfall_threshold,
        )
    if baseline_scores is not None:
        result["registered_baseline_metrics"] = {
            name: _aggregate(recipe, [{**score, **_shortfall_gains(recipe, score, rule)}])
            for name, score in baseline_scores.items()
        }
    if _forward_evidence is not None:
        # It runs inside the official claim with the already verified bytes, so a
        # lifecycle comparison never needs to reopen its challenger's sealed file.
        result["forward_evidence"] = _forward_evidence(evaluation, predictions, held)
    rows_content = None
    if recipe.release_regression_holdout_rows:
        rows_content = _regression_holdout_rows(
            recipe, scored.reset_index(drop=True), predictions[mask], rule_outputs[best_rule][mask],
        )
        result["holdout_row_report"] = {
            "file": "holdout_rows.csv", "sha256": _digest(rows_content), "row_count": len(scored),
        }
    return result, rows_content


def study_decision_evidence(run_dir, *, phase):
    """Return finite aggregates for the dedicated post-assessment role only.

    Does not evaluate, recover, publish, choose a candidate or read any input
    rows. Neither a model nor a plan may be revised using these assessments.
    """
    if phase not in {"confirmation", "holdout"}:
        raise ValueError("Only an independent assessment has post-study evidence.")
    run_dir = Path(run_dir)
    files, manifest = _open_run(run_dir)
    recipe = parse_recipe(json.loads(_snapshot(run_dir, files, "recipe.json")))
    report = json.loads(_snapshot(run_dir, files, "report.json"))
    primary = _primary_metric(recipe)
    if phase == "confirmation":
        assessed = _confirmed_result(recipe, files, report)
        scores, baseline = assessed.get("metrics") or {}, assessed.get("strongest_baseline_metrics") or {}
        passed = _confirmation_eligible(recipe, assessed, report)
    else:
        decision = report.get("pre_holdout_recommendation", report.get("deployment_recommendation"))
        if decision not in {"deploy_ml", "deploy_rule"} or report["status"] != "QUALIFIED":
            raise ValueError("No authorized official Holdout run was recorded.")
        ticket = HoldoutTicket(
            manifest, recipe.holdout_sha256, files.get("candidate_pipeline.py"), files["recipe.json"],
            files["model.joblib" if decision == "deploy_ml" else "policy.pkl"], recipe.holdout_identity_sha256,
        )
        # The normal Studio assessment has no forward comparison binding. An
        # interrupted or pending ledger is not a completed decision packet.
        state = ticket.state(None)
        encoded = read_artifact_bytes(run_dir / "holdout.json")
        assessed = json.loads(encoded)
        gates = assessed.get("official_gate_results")
        if (not state or state["status"] != "committed" or state.get("result_sha256") != _digest(encoded)
                or read_artifact_bytes(run_dir / "evaluation.json") != encoded
                or read_artifact_bytes(ticket.checkpoint / "holdout.json") != encoded
                or assessed.get("seal") != ticket.seal or assessed.get("status") != "OFFICIAL_HOLDOUT_SCORED"
                or assessed.get("primary_metric") != primary or not isinstance(gates, dict) or not gates
                or any(type(value) is not bool for value in gates.values())):
            raise ValueError("No matching committed official Holdout assessment is available.")
        scores = assessed["metrics"]
        baseline = assessed["strongest_baseline_result"]["metrics"]
        passed = all(gates.values())
        if (assessed.get("assessment_eligible", passed) is not passed
                or assessed.get("deployment_recommendation") != (decision if passed else "hold_needs_data_or_enrichment")):
            raise ValueError("The official Holdout outcome is inconsistent with its recorded gates.")

    evidence = []

    def add(kind, code, value):
        evidence.append({"evidence_id": f"{phase}.{code}", "kind": kind, "code": code, "value": value})

    def metric(code, value, low=-1e12, high=1e12):
        if type(value) in (int, float) and low <= value <= high:
            add("metric_summary", code, value)

    current, reference, gain = scores.get(primary), baseline.get(primary), scores.get("baseline_gain")
    add("study_status", "assessment_completed", bool(scores))
    add("study_status", "assessment_passed", bool(passed))
    add("diagnostic", "primary_metric_available", type(current) in (int, float) and -1e12 <= current <= 1e12)
    if type(gain) in (int, float) and -1e12 <= gain <= 1e12:
        add("diagnostic", "baseline_improvement_observed", gain > 0)
    if phase == "confirmation" and "leakage_check" in assessed:
        add("diagnostic", "leakage_checks_passed",
            _probe_passed(report.get("leakage_checks", report.get("leakage_check"))))
    if phase == "confirmation" and "reproducibility" in assessed:
        add("diagnostic", "reproducibility_passed", _probe_passed(report.get("reproducibility")))
    metric("candidate_primary_score", current)
    metric("baseline_primary_score", reference)
    metric("baseline_gain", gain)
    if recipe.task == "binary":
        recall = scores.get("recall")
        if type(recall) in (int, float) and 0 <= recall <= 1:
            metric("recall", recall, 0, 1)
            metric("miss_rate", 1 - recall, 0, 1)
        metric("false_alarm_rate", scores.get("false_alarm_rate"), 0, 1)
    return evidence


def build_referee_feedback(run_dir, *, search_only=False):
    """Build search feedback, preserving the legacy Python result for unlocked runs."""
    files, _ = _open_run(run_dir)
    development = json.loads(_snapshot(run_dir, files, "report.json"))
    evidence = {key: development[key] for key in ("feature_importance", "slices", "primary_slice_id", "scored_rows")
                if key in development}
    if search_only or "confirmation" in development or development.get("stage") == "search":
        feedback = {field: development[field] for field in ("metrics", "error_diagnostics")}
        feedback.update(evidence)
        for field in ("secondary_gates", "secondary_gate_results"):
            if field in development:
                feedback[field] = development[field]
        if development.get("stage") in {"search", "confirmation"}:
            public_fields = (
            "task", "primary_metric", "family_id", "search_qualified",
                "worst_fold", "strongest_baseline", "selected_feature_subset", "leakage_check",
            )
            feedback.update({field: development[field] for field in public_fields if field in development})
            feedback["reproducibility"] = development.get("search_reproducibility", development["reproducibility"])
            baseline = development["strongest_baseline"]
            feedback["strongest_baseline_metrics"] = development["baselines"][baseline]
        if development["task"] == "binary":
            recipe = parse_recipe(json.loads(_snapshot(run_dir, files, "recipe.json")))
            bayes_threshold = bayes_cost_threshold(recipe.miss_cost, recipe.false_alarm_cost)
            feedback.update({
                "threshold_policy": recipe.threshold_policy,
                "folds": [
                    {"fold_id": fold["fold_id"], "metrics": binary_fold_diagnostics(fold["metrics"], bayes_threshold)}
                    for fold in development["folds"]
                ],
            })
        elif development["task"] in {"ranking", "regression"}:
            strongest = development["strongest_baseline"]
            feedback.update({
                "folds": development["folds"],
                "strongest_baseline": strongest,
                "strongest_baseline_metrics": development["baselines"][strongest],
            })
        elif development["task"] == "multiclass":
            feedback["folds"] = development["folds"]
        return feedback
    fields = (
        "task", "split_mode", "status", "primary_metric", "gate", "deployment_recommendation", "selected_feature_subset",
        "strongest_baseline", "deployed_rule", "metrics", "worst_fold", "error_diagnostics", "baselines",
        "ablations", "leakage_check", "reproducibility",
    )
    feedback = {field: development[field] for field in fields}
    feedback.update(evidence)
    for field in ("secondary_gates", "secondary_gate_results"):
        if field in development:
            feedback[field] = development[field]
    feedback["folds"] = [
        {"fold_id": fold["fold_id"], "metrics": {
            name: value for name, value in fold["metrics"].items()
            if name != "error_diagnostics" or development["task"] == "multiclass"
        }}
        for fold in development["folds"]
    ]
    return feedback
