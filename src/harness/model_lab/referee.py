"""Fixed development scoring and one-time, sealed holdout evaluation."""

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterable
from functools import wraps
from dataclasses import asdict, dataclass, replace
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from . import kitchen
from ._referee_data import (
    BAYES_COST, EMPIRICAL_CALIBRATION, ROLLING_OBSERVED, _view,
    all_feature_subsets, batch_mutation_probes, calibration_fold, candidate_batches, candidate_context,
    candidate_train, final_parity_probe, final_training, future_probes, make_folds, parse_recipe, prepare_frame,
    delivery_disclosure, history_features, make_confirmation_folds, resolve_classes, static_confirmation_indices,
    training_boundary_replay,
)
from ._referee_journal import append_search_journal
from ._referee_metrics import (
    PRIMARY_METRIC, REGRESSION_SHORTFALL_METRICS, SECONDARY_GATES, WORST_METRIC,
    aggregate_folds, bayes_cost_threshold, binary_fold_diagnostics,
    fit_baselines, fit_cost_threshold,
    lower_is_better, normalize_predictions, predict_baselines, prediction_errors, score_fold, secondary_gate_metrics,
)
from ._referee_temporal_rules import predict_temporal_rules


TOLERANCE = 1e-12
_EXTRA_MODULES = ContextVar("referee_extra_allowed_modules", default=())
_SEARCH_PREDICTIONS = ContextVar("referee_search_predictions", default=None)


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


def _restore_modules(run_dir):
    # Validate registry anchoring before trusting persisted host approvals.
    _open_run(run_dir, check_engine=True)
    manifest = json.loads((Path(run_dir) / "manifest.json").read_bytes())
    saved = kitchen.validate_extra_allowed_modules(manifest.get("extra_allowed_modules", ()))
    requested = _EXTRA_MODULES.get()
    if requested and requested != saved:
        raise ValueError("Import approvals differ from the frozen Search run.")
    _EXTRA_MODULES.set(saved)


_FAILED_ERROR = float(np.finfo(float).max)
_FORMAT = 1
_REQUIRED_SNAPSHOTS = {"candidate_pipeline.py", "recipe.json", "report.json"}
_ENGINE_FILES = ("*.py", "components/*.py", "runtime/*.py")
_ENGINE_DEPENDENCIES = (
    "numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "catboost", "statsmodels",
    "optuna", "statsforecast", "shap", "mapie", "category_encoders",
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


def _register_recipe(holdout_sha256, document, development_sha256):
    path = _ledger() / "preregistrations" / f"{holdout_sha256}.json"
    committed = _json_bytes({"recipe": document, "development_sha256": development_sha256})
    try:
        _write_once(path, committed)
    except FileExistsError:
        if path.read_bytes() != committed:
            raise ValueError("This holdout already has a different preregistered referee recipe or development data.") from None


@dataclass(frozen=True)
class HoldoutTicket:
    manifest_sha256: str
    holdout_sha256: str
    candidate_sha256: str
    recipe_sha256: str
    model_sha256: str

    @property
    def claim_path(self):
        return _ledger() / "holdouts" / f"{self.holdout_sha256}.json"

    def claim(self):
        seal = asdict(self)
        try:
            _write_once(self.claim_path, _json_bytes(seal))
        except FileExistsError:
            raise ValueError("This holdout has already been claimed for its one-time official evaluation.") from None
        return seal


def _direction(task, score):
    return score if lower_is_better(task) else -score


def _primary_metric(recipe):
    return recipe.gate_metric or PRIMARY_METRIC[recipe.task]


def _worst_metric(recipe):
    return f"worst_fold_{recipe.gate_metric}" if recipe.gate_metric else WORST_METRIC[recipe.task]


def _aggregate(recipe, fold_scores):
    folds = list(fold_scores)
    scores = aggregate_folds(recipe.task, folds)
    scores.update(secondary_gate_metrics(recipe.task, folds, recipe.secondary_gates))
    if recipe.gate_metric:
        scores[_worst_metric(recipe)] = max(fold[recipe.gate_metric] for fold in folds)
    return scores


def _gain(recipe, baseline, candidate):
    primary = _primary_metric(recipe)
    return _direction(recipe.task, baseline[primary]) - _direction(recipe.task, candidate[primary])


def _shortfall_gains(recipe, scores, baseline):
    if recipe.regression_large_shortfall_threshold is None:
        return {}
    return {
        f"{metric}_gain": baseline[metric] - scores[metric]
        if baseline[metric] is not None and scores[metric] is not None else None
        for metric in REGRESSION_SHORTFALL_METRICS
    }


def _passes(recipe, scores):
    mean = scores[_primary_metric(recipe)]
    worst = scores[_worst_metric(recipe)]
    if lower_is_better(recipe.task):
        primary_passed = mean <= recipe.gate["mean_max"] and worst <= recipe.gate["worst_max"]
    else:
        primary_passed = mean >= recipe.gate["mean_min"] and worst >= recipe.gate["worst_min"]
    return primary_passed and all(_secondary_results(recipe, scores).values())


def _secondary_results(recipe, scores):
    results = {}
    for gate, limit in recipe.secondary_gates.items():
        metric, direction = SECONDARY_GATES[recipe.task][gate]
        value = scores.get(metric)
        results[gate] = value is not None and (value <= limit if direction == "max" else value >= limit)
    return results


def _score(recipe, evaluation, predictions, threshold=None, baseline_cost=None):
    origin = recipe.origin_col or recipe.group_col
    return score_fold(
        recipe.task, evaluation[recipe.target_col], predictions, classes=recipe.classes,
        threshold=threshold, miss_cost=recipe.miss_cost, false_alarm_cost=recipe.false_alarm_cost,
        capacity=recipe.capacity, origins=evaluation[origin] if origin is not None else None,
        row_ids=evaluation[recipe.row_id_col] if recipe.row_id_col is not None else None,
        baseline_cost=baseline_cost,
        regression_large_shortfall_threshold=recipe.regression_large_shortfall_threshold,
        secondary_gates=recipe.secondary_gates,
    )


def _threshold(recipe, labels=None, predictions=None):
    if predictions is None:
        return bayes_cost_threshold(recipe.miss_cost, recipe.false_alarm_cost)
    return fit_cost_threshold(
        labels, predictions, recipe.miss_cost,
        recipe.false_alarm_cost, positive_class=recipe.classes[1],
    )


def _fit_rules(recipe, train):
    return fit_baselines(
        recipe.task, train, recipe.target_col, classes=recipe.classes, group_col=recipe.group_col,
        origin_col=recipe.origin_col, rule_baselines=recipe.rule_baselines,
        categorical_rule_baselines=recipe.categorical_rule_baselines,
    )


def _calibration_folds(train, recipe):
    if recipe.threshold_policy == BAYES_COST:
        return []
    if recipe.chronological:
        return [calibration_fold(train, recipe)]
    if recipe.group_col:
        support = train[recipe.group_col].nunique()
        mode = "group_kfold"
    else:
        support = train[recipe.target_col].value_counts().reindex(recipe.classes, fill_value=0).min()
        mode = "stratified_kfold"
    count = min(3, recipe.n_splits, int(support))
    # No independent group or stratified split exists. Use the registered costs.
    if count < 2:
        return []
    folds = make_folds(train, replace(recipe, split_mode=mode, n_splits=count))
    if not recipe.group_col:
        return folds
    # No group-disjoint OOF can train on both classes when a label belongs to just one group.
    labels = set(recipe.classes)
    targets = train[recipe.target_col]
    if any(train.loc[targets.eq(label), recipe.group_col].nunique() < 2 for label in labels):
        return []
    result = []
    for fold in folds:
        missing = labels.difference(fold.train[recipe.target_col])
        if not missing:
            result.append(fold)
            continue
        # A full class landed in one test fold. Hold one of its groups out separately:
        # both complements now contain that class and OOF still covers every row once.
        held = fold.evaluation
        group = held.loc[held[recipe.target_col].isin(missing), recipe.group_col].iloc[0]
        member = held[recipe.group_col].eq(group)
        for part in (held.loc[member], held.loc[~member]):
            result.append(replace(fold, train=train.drop(part.index), evaluation=part))
    return result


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
    cutoffs = {name: _threshold(recipe, labels, np.concatenate(parts)) for name, parts in predictions.items()}
    if recipe.chronological:
        # There is one disjoint calibration window. Translate its decisions, without
        # fitting another threshold to its labels, when full-data prior estimates shift.
        refitted = predict_baselines(states, evaluation)
        for name in refitted:
            cutoffs[name] = _refitted_rule_cutoff(cutoffs[name], held[name], refitted[name])
    return cutoffs


def _score_rules(fold, recipe, features, history_source):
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
    return {
        name: _score(recipe, fold.evaluation, predictions, thresholds.get(name))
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


def _candidate_calibration(source, train, recipe, features, *, quick=False, fold_id=None):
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
        with _timed_phase("threshold_calibration", fold_id, calibration_fold_id=fold.fold_id, calibration_split=index):
            cutoff = fold.evaluation[recipe.origin_col].min() if recipe.chronological else None
            inputs = _candidate_fit_inputs(fold.train, recipe, features, cutoff)
            history = _evaluation_history(recipe, fold.train, fold.evaluation, rolling_source=train)
            batches, positions = candidate_batches(fold.evaluation, history, recipe, features)
            fitted = _fit_candidate(source, inputs, batches, recipe, verify_parity=verify_parity)
            estimates.append(_restore_order(fitted.predictions, positions, recipe))
            labels.append(fold.evaluation[recipe.target_col].to_numpy())
            parity = max(parity, _parity(fitted))
    labels, estimates = np.concatenate(labels), np.concatenate(estimates)
    with _timed_phase("threshold_selection", fold_id):
        threshold = _threshold(recipe, labels, estimates)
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
    train = candidate_train(raw_train, recipe, features)
    if recipe.history_policy != ROLLING_OBSERVED:
        return train, candidate_context(recipe)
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


def _fit_candidate(source, inputs, batches, recipe, *, verify_parity=True):
    train, context = inputs
    return kitchen.run_candidate_batches(
        source, train, batches, recipe.target_col, context, timeout=recipe.timeout,
        **_module_kwargs(),
        **({} if verify_parity else {"verify_parity": False}),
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
                state_equal = fitted.model_bytes == replay.model_bytes
                prediction_delta = _max_delta(original, _restore_order(predictions, replay_positions, recipe))
                boundary_delta = prediction_delta if state_equal else _FAILED_ERROR
                parity = max(parity, _parity(replay))
        except (kitchen.KitchenExecutionError, ValueError) as exc:
            boundary_failure["failure_context"] = exc.failure_context
    repeat = _check(fold.fold_id, "repeatability_baseline", repeat_delta, **repeat_failure)
    boundary = _check(fold.fold_id, "training_boundary_mutation", boundary_delta,
                      model_state_equal=state_equal, **boundary_failure)
    return repeat, boundary, max(parity, repeat_delta)


def _candidate_fold(source, full, fold, recipe, features, baseline):
    inputs = _candidate_fit_inputs(fold.train, recipe, features, fold.train_end)
    history = _evaluation_history(recipe, fold.train, fold.evaluation, rolling_source=full)
    official, positions = candidate_batches(fold.evaluation, history, recipe, features)
    with _timed_phase("official_fit", fold.fold_id):
        fitted = _fit_candidate(source, inputs, official, recipe)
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
    scores = _score(recipe, fold.evaluation, original, threshold, baseline.get("avg_decision_cost"))
    scores.update(_shortfall_gains(recipe, scores, baseline))
    scores["baseline_gain"] = _gain(recipe, baseline, scores)
    result = {"fold_id": fold.fold_id, "metrics": scores}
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
        columns = list(dict.fromkeys(c for c in (recipe.row_id_col, recipe.origin_col, *features) if c))
        rows = fold.evaluation.loc[:, columns].reset_index(drop=True).copy()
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
        else:
            rows["predicted_score"] = original
        collector.setdefault(tuple(features), []).append(rows)
    return result, checks, parity


def _worst_fold(recipe, fold_results):
    comparable = fold_results
    worst_metric = _primary_metric(recipe)
    if recipe.task == "ranking":
        comparable = [fold for fold in fold_results if fold["metrics"]["error_diagnostics"]["positive_outcome_origins"]] or fold_results
        worst_metric = _worst_metric(recipe)
    return max(comparable, key=lambda item: _direction(recipe.task, item["metrics"][worst_metric]))["fold_id"]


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
    if not recipe.confirmation_folds:
        return development
    boundary = recipe.confirmation_folds[0].validation_start
    # Even synthetic search probes must not read rows from the locked cohort.
    return development.loc[development[recipe.cohort_column].lt(boundary)]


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
        _direction(recipe.task, baselines[name][primary]),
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
                "failure_context": exc.failure_context}
    return {
        **result,
        "evaluated": True,
        "strongest_baseline": strongest,
        "strongest_baseline_metrics": baselines[strongest],
        **({"secondary_gate_results": _secondary_results(recipe, result["metrics"])} if recipe.secondary_gates else {}),
        "passed": (
            _passes(recipe, result["metrics"])
            and result["metrics"]["baseline_gain"] >= recipe.gate["min_gain"]
            and result["leakage_check"]["passed"]
            and result["reproducibility"]["passed"]
        ),
    }


def _freeze_state(source, development, recipe, subsets, selected, best_rule, deployed_rule, decision):
    # Partition the full registered frame once. Baselines, calibration and model
    # fitting must all consume this same Confirmation-free training selection.
    raw_train = final_training(development, recipe)
    rule_train = candidate_train(raw_train, recipe, subsets["all_features"])
    fitted_rules = _fit_rules(recipe, rule_train)
    names = {best_rule, deployed_rule} - {None}
    if recipe.regression_large_shortfall_threshold is not None:
        # Keep every registered comparator so the sealed phase can compare against
        # its strongest benchmark without fitting or changing any rule.
        names.update(fitted_rules)
        names.update(f"temporal:{name}" for name in recipe.temporal_rule_baselines)
    temporal_names = sorted(names - fitted_rules.keys())
    rules = {name: fitted_rules[name] for name in sorted(names & fitted_rules.keys())}
    threshold_states = fitted_rules if recipe.chronological else rules
    thresholds = _rule_thresholds(recipe, threshold_states, raw_train, subsets["all_features"])
    policy = {"rules": rules, "rule_thresholds": {name: value for name, value in thresholds.items() if name in rules}}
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
    if decision == "deploy_ml":
        features = subsets[selected]
        inputs = _candidate_fit_inputs(raw_train, recipe, features, recipe.deployment_start)
        batches, _ = final_parity_probe(raw_train, development, recipe, features)
        with _timed_phase("final_fit", "final_training"):
            fitted = _fit_candidate(source, inputs, batches, recipe)
        final_error = _parity(fitted)
        if fitted.blend_weights is not None:
            diagnostics["blend_weights"] = list(fitted.blend_weights)
        if recipe.task == "binary":
            policy["ml_threshold"], calibration_parity, calibration_targets, _ = _candidate_calibration(
                source, raw_train, recipe, features, fold_id="final_training",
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
    with TemporaryDirectory(prefix=".referee-", dir=output_dir.parent) as temp:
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
        stage.rename(output_dir)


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


def _prepare_development(document, recipe, development, *, search_only=False, legacy_dataframe=False):
    development, content = _development_input(development, legacy_dataframe=legacy_dataframe)
    if content is not None and _digest(content) == recipe.holdout_sha256:
        raise ValueError("Development input matches the sealed holdout SHA-256.")
    frame = prepare_frame(development, recipe, search_only=search_only)
    if content is None:
        content = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    digest = _digest(content)
    if digest == recipe.holdout_sha256:
        raise ValueError("Development input matches the sealed holdout SHA-256.")
    _register_recipe(recipe.holdout_sha256, document, digest)
    return frame, digest


def prepare_search_development(recipe, development):
    """Preregister the recipe and return only the unlocked Search partition."""
    _, document, parsed = _read_recipe(recipe)
    search, _ = _prepare_development(document, parsed, development, search_only=True)
    return resolve_classes(parsed, search), search


def search_anchor_fold_ids(recipe):
    """Return the outer registered Search folds, without preparing any evaluation rows."""
    if recipe.chronological:
        first, last = recipe.folds[0].fold_id, recipe.folds[-1].fold_id
    else:
        first, last = "fold-1", f"fold-{recipe.n_splits}"
    return (first,) if first == last else (first, last)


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
        "primary_metric": primary, "primary_score": metrics[primary], "metrics": metrics,
        "worst_fold": _worst_fold(recipe, folds),
        "error_diagnostics": {"by_fold": {screen["fold_id"]: screen["error_diagnostics"] for screen in screens}},
    }


@_module_scope
def quick_screen_candidate(
    candidate_path, recipe, development, *, fold_id=None, fold_index=None, journal_dir=None,
    candidate_id=None, parent_id=None, hypothesis=None, family_id=None, include_prediction_errors=False,
    include_blend_inputs=False, extra_allowed_modules: Iterable[str] = (),
):
    """Fit and score one registered Search fold with no replay or mutation probes."""
    start = perf_counter()
    source_bytes = Path(candidate_path).read_bytes()
    source = source_bytes.decode("utf-8-sig")
    kitchen.validate_candidate(source, **_module_kwargs())
    recipe, search = prepare_search_development(recipe, development)
    if fold_index is not None:
        ids = ([fold.fold_id for fold in recipe.folds] if recipe.chronological
               else [f"fold-{i + 1}" for i in range(recipe.n_splits)])
        if type(fold_index) is not int or not 0 <= fold_index < len(ids) or fold_id is not None:
            raise ValueError("Invalid Search fold index.")
        fold_id = ids[fold_index]
    requested_fold = fold_id if fold_id is not None else search_anchor_fold_ids(recipe)[0]
    fold, = make_folds(search, recipe, fold_id=requested_fold)
    features = all_feature_subsets(search, recipe)["all_features"]
    baselines, _, ranked = _rank_rules([fold], recipe, features, search)
    strongest = ranked[0]
    baseline = baselines[strongest]
    inputs = _candidate_fit_inputs(fold.train, recipe, features, fold.train_end)
    history = _evaluation_history(recipe, fold.train, fold.evaluation, rolling_source=search)
    batches, positions = candidate_batches(fold.evaluation, history, recipe, features)
    with _timed_phase("anchor_fit", fold.fold_id):
        fitted = _fit_candidate(source, inputs, batches, recipe, verify_parity=False)
        estimates = _restore_order(fitted.predictions, positions, recipe)
    threshold, _, calibration_targets, calibration_estimates = _candidate_calibration(
        source, fold.train, recipe, features, quick=True, fold_id=fold.fold_id,
    )
    scores = _score(recipe, fold.evaluation, estimates, threshold, baseline.get("avg_decision_cost"))
    scores.update(_shortfall_gains(recipe, scores, baseline))
    metrics = _aggregate(recipe, [scores])
    primary = _primary_metric(recipe)
    gain = _gain(recipe, baseline, metrics)
    result = {
        "stage": "quick_screen", "task": recipe.task, "fold_id": fold.fold_id,
        "primary_metric": primary, "primary_score": metrics[primary],
        "strongest_baseline": strongest, "baseline_score": baseline[primary], "gain": gain,
        "elapsed_seconds": perf_counter() - start, "metrics": metrics,
        "error_diagnostics": scores["error_diagnostics"],
    }
    if recipe.task == "binary":
        result["threshold_policy"] = recipe.threshold_policy
        if recipe.threshold_policy == EMPIRICAL_CALIBRATION and calibration_targets is None:
            result["threshold_fallback"] = BAYES_COST
    origin = recipe.origin_col or recipe.group_col
    if include_blend_inputs:
        result["_blend_inputs"] = {
            "estimates": estimates.tolist(), "targets": fold.evaluation[recipe.target_col].tolist(),
            "origins": fold.evaluation[origin].tolist() if origin else None,
            "row_ids": fold.evaluation[recipe.row_id_col].tolist() if recipe.row_id_col else None,
            "calibration_targets": calibration_targets.tolist() if calibration_targets is not None else None,
            "calibration_estimates": calibration_estimates.tolist() if calibration_estimates is not None else None,
        }
    if include_prediction_errors:
        result["prediction_errors"] = prediction_errors(
            recipe.task, fold.evaluation[recipe.target_col], estimates, classes=recipe.classes,
            origins=fold.evaluation[origin] if origin is not None else None,
        ).tolist()
    if journal_dir is not None:
        append_search_journal(
            Path(journal_dir), candidate_id=candidate_id, parent_id=parent_id, hypothesis=hypothesis,
            code_sha256=_digest(source_bytes), search_primary_score=metrics[primary],
            leakage_passed=None, deployment_recommendation="screened",
            stage="quick_screen", family_id=family_id,
        )
    return result


def _full_search(source, search, recipe, subsets):
    folds = make_folds(search, recipe)
    baselines, rule_folds, ranked_rules = _rank_rules(folds, recipe, subsets["all_features"], search)
    primary = _primary_metric(recipe)
    best_rule = ranked_rules[0]
    practical_rule = next((name for name in ranked_rules if _passes(recipe, baselines[name])), None)
    comparisons = [fold[best_rule] for fold in rule_folds]
    results = {
        name: _evaluate_subset(source, search, folds, recipe, features, comparisons, baselines[best_rule])
        for name, features in subsets.items()
    }
    ordered = sorted(results, key=lambda name: _direction(recipe.task, results[name]["metrics"][primary]))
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
    gain = chosen["metrics"]["baseline_gain"]
    status = "QUALIFIED" if parity <= TOLERANCE else "DISQUALIFIED_REPRODUCIBILITY"
    if not leakage["passed"]:
        status = "DISQUALIFIED_LEAKAGE"
    report = {
        "task": recipe.task, "split_mode": recipe.split_mode, "status": status,
        "primary_metric": primary, "gate": recipe.gate,
        "deployment_recommendation": "hold_needs_data_or_enrichment", "selected_feature_subset": selected,
        "strongest_baseline": best_rule, "deployed_rule": None,
        "metrics": chosen["metrics"], "folds": chosen["folds"],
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
    if recipe.task == "binary":
        report["threshold_policy"] = recipe.threshold_policy
    return report, status == "QUALIFIED" and bool(eligible) and gain >= recipe.gate["min_gain"], practical_rule


@_module_scope
def measure_search_ablations(search_run_dir, development):
    """Refit a frozen Search candidate without subsets of its registered inputs."""
    files, _ = _open_run(search_run_dir, check_engine=True)
    _restore_modules(search_run_dir)
    report = json.loads(_snapshot(search_run_dir, files, "report.json"))
    if report.get("stage") != "search" or report.get("selected_feature_subset") != "all_features":
        raise ValueError("Production ablation requires a frozen Search run on all_features.")
    document = json.loads(_snapshot(search_run_dir, files, "recipe.json"))
    recipe = parse_recipe(document)
    search, development_digest = _prepare_development(document, recipe, development, search_only=True)
    if report.get("development_sha256") != development_digest:
        raise ValueError("Production ablation requires the exact registered Search development input.")
    recipe = resolve_classes(recipe, search)
    subsets = all_feature_subsets(search, recipe)
    source = _snapshot(search_run_dir, files, "candidate_pipeline.py").decode("utf-8-sig")
    full_features = subsets.pop("all_features")
    best_rule = report["strongest_baseline"]
    folds = make_folds(search, recipe)
    baselines = [_score_rules(fold, recipe, full_features, search)[best_rule] for fold in folds]
    results = {}
    for name, features in subsets.items():
        masked = tuple(column for column in full_features if column not in features)
        result = {"masked_feature_cols": list(masked)}
        results[name] = result
        if set(masked) & {recipe.origin_col, recipe.group_col}:
            result.update(status="invalid_subset", error="The ablation must retain structural predictors.")
            continue
        # Retain the schema required by the original candidate, but conceal the
        # excluded values in training, evaluation and every historical view.
        excluded = set(masked)
        used_clocks = {recipe.feature_available_on[column] for column in features
                       if column in recipe.feature_available_on}
        structural = {recipe.origin_col, recipe.target_on_col, recipe.available_on_col, recipe.cohort_on_col}
        excluded.update(recipe.feature_available_on[column] for column in masked
                        if column in recipe.feature_available_on
                        and recipe.feature_available_on[column] not in used_clocks | structural)
        ablated = search.copy()
        for column in excluded:
            ablated[column] = ablated[column].where(np.zeros(len(ablated), dtype=bool))
        ablated_recipe = replace(recipe, masked_feature_cols=masked)
        try:
            measured = _evaluate_subset(
                source, ablated, make_folds(ablated, ablated_recipe), ablated_recipe, full_features,
                baselines, report["baselines"][best_rule],
            )
        except (kitchen.KitchenExecutionError, ValueError) as exc:
            result.update(status="evaluation_failed", error=str(exc))
            continue
        trusted = measured["leakage_check"]["passed"] and measured["reproducibility"]["passed"]
        result.update(
            **measured, status="measured" if trusted else "guardrail_failed",
            all_features_gain=_gain(recipe, measured["metrics"], report["metrics"]) if trusted else None,
        )
    return {
        "primary_metric": _primary_metric(recipe), "all_features": report["metrics"],
        "candidate_sha256": files["candidate_pipeline.py"],
        "strongest_baseline": best_rule, "subsets": results,
    }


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


def _finalize_development(source, development, recipe, subsets, report, search_qualified, practical_rule, folds):
    selected = report["selected_feature_subset"]
    best_rule = report["strongest_baseline"]
    decision = report["deployment_recommendation"]
    confirmation = {"evaluated": False, "passed": False} if folds else None
    if search_qualified:
        if folds:
            confirmation = _confirm_candidate(source, development, recipe, folds, subsets[selected], subsets["all_features"])
        if confirmation is None or confirmation["passed"]:
            decision = "deploy_ml"
    elif (
        report["status"] == "QUALIFIED" and report["metrics"]["baseline_gain"] < recipe.gate["min_gain"]
        and practical_rule is not None
    ):
        decision = "deploy_rule"

    snapshots = {}
    parity = report["reproducibility"]["max_error"]
    if decision in {"deploy_ml", "deploy_rule"}:
        deployed_rule = practical_rule if decision == "deploy_rule" else None
        diagnostics = {}
        try:
            with _timed_phase("finalization", "final_training"):
                snapshots, final_error, diagnostics = _freeze_state(
                    source, development, recipe, subsets, selected, best_rule, deployed_rule, decision,
                )
        except (kitchen.KitchenExecutionError, ValueError) as exc:
            if confirmation is None:
                raise
            confirmation["finalization_status"] = "CANDIDATE_FINALIZATION_FAILED"
            confirmation["finalization_failure_context"] = getattr(exc, "failure_context", None)
            final_error = _FAILED_ERROR
        parity = max(parity, final_error)
        if parity > TOLERANCE:
            decision = "hold_needs_data_or_enrichment"
            snapshots = {}
        else:
            report.update(diagnostics)
    if confirmation is not None:
        parity = max(parity, confirmation.get("reproducibility", {}).get("max_error", 0.0))
    report.update({
        "deployment_recommendation": decision,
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
    snapshots = {}
    stage = None
    if search_run_dir is not None:
        claim_path = _ledger() / "confirmations" / f"{recipe.holdout_sha256}.json"
        if claim_path.exists():
            raise ValueError("This holdout already has a winner claimed for Hidden Confirmation.")
        development, content = _development_input(development)
        report, search_manifest = _confirmation_search(search_run_dir, source_bytes, document, _digest(content), recipe)
        try:
            _write_once(claim_path, _json_bytes({"search_manifest_sha256": search_manifest}))
        except FileExistsError:
            raise ValueError("This holdout already has a winner claimed for Hidden Confirmation.") from None
        frame = prepare_frame(development, recipe)
        recipe = resolve_classes(recipe, _search_development(frame, recipe))
        folds = make_confirmation_folds(frame, recipe)
        subsets = all_feature_subsets(frame, recipe)
        report["search_reproducibility"] = report["reproducibility"]
        snapshots = _finalize_development(source, frame, recipe, subsets, report, True, None, folds)
        stage = "confirmation"
    else:
        frame, development_digest = _prepare_development(
            document, recipe, development, search_only=not evaluate_confirmation,
            legacy_dataframe=evaluate_confirmation,
        )
        search = _search_development(frame, recipe) if evaluate_confirmation else frame
        recipe = resolve_classes(recipe, search)
        subsets = all_feature_subsets(search, recipe)
        if shared_features_only:
            subsets = {"all_features": subsets["all_features"]}
        predictions = {} if not evaluate_confirmation else None
        token = _SEARCH_PREDICTIONS.set(predictions)
        try:
            report, search_qualified, practical_rule = _full_search(source, search, recipe, subsets)
        finally:
            _SEARCH_PREDICTIONS.reset(token)
        if evaluate_confirmation:
            folds = make_confirmation_folds(frame, recipe)
            snapshots = _finalize_development(
                source, frame, recipe, subsets, report, search_qualified, practical_rule, folds,
            )
        else:
            stage = "search"
            parts = predictions.get(tuple(subsets[report["selected_feature_subset"]]), [])
            if parts:
                snapshots["search_predictions.csv"] = pd.concat(parts, ignore_index=True).to_csv(
                    index=False, lineterminator="\n").encode("utf-8")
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
    if manifest.get("version") != _FORMAT or not _REQUIRED_SNAPSHOTS <= manifest["files"].keys():
        raise ValueError("Invalid referee run manifest.")
    if check_engine and manifest["engine_sha256"] != _engine_digest():
        raise ValueError("The installed referee implementation or scoring dependencies differ from the frozen run.")
    return manifest["files"], digest


def _snapshot(run_dir, files, name):
    content = (Path(run_dir) / name).read_bytes()
    if _digest(content) != files.get(name):
        raise ValueError(f"Frozen {name} SHA-256 does not match the registered run.")
    return content


def _binary_period_stability(recipe, evaluation, predictions, rule_predictions, policy, baseline):
    """Compare the frozen action policies on fixed calendar periods in one scoring pass."""
    months = evaluation[recipe.cohort_column].dt.strftime("%Y-%m")
    periods = []
    for month, positions in months.groupby(months, sort=True).indices.items():
        rows = evaluation.iloc[positions]
        model = _score(recipe, rows, predictions[positions], policy["ml_threshold"])
        rule = _score(recipe, rows, rule_predictions[positions], policy["rule_thresholds"][baseline])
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


@_module_scope
def freeze_and_evaluate_holdout(run_dir, holdout_path, *, approve_rule=False, _forward_evidence=None,
                                extra_allowed_modules: Iterable[str] = ()):
    """Verify the frozen run, claim a preregistered holdout once and report aggregate scores."""
    files, manifest_digest = _open_run(run_dir, check_engine=True)
    _restore_modules(run_dir)
    report = json.loads(_snapshot(run_dir, files, "report.json"))
    decision = report["deployment_recommendation"]
    if report["status"] != "QUALIFIED" or not (decision == "deploy_ml" or (decision == "deploy_rule" and approve_rule is True)):
        raise ValueError("Official holdout scoring requires a qualified deploy_ml or explicitly approved deploy_rule.")
    recipe = parse_recipe(json.loads(_snapshot(run_dir, files, "recipe.json")))
    receipt_path = Path(run_dir) / "holdout.json"
    evaluation_path = Path(run_dir) / "evaluation.json"
    rows_path = Path(run_dir) / "holdout_rows.csv"
    ticket = HoldoutTicket(
        manifest_digest, recipe.holdout_sha256, files["candidate_pipeline.py"], files["recipe.json"],
        files["model.joblib"] if decision == "deploy_ml" else files["policy.pkl"],
    )
    if receipt_path.exists() or evaluation_path.exists() or ticket.claim_path.exists():
        raise ValueError("This holdout has already been claimed for its one-time official evaluation.")
    if recipe.release_regression_holdout_rows and rows_path.exists():
        raise ValueError("The preregistered holdout row report already exists.")
    source = _snapshot(run_dir, files, "candidate_pipeline.py").decode("utf-8-sig")
    development = pickle.loads(_snapshot(run_dir, files, "development.pkl"))
    policy = pickle.loads(_snapshot(run_dir, files, "policy.pkl"))
    model_bytes = _snapshot(run_dir, files, "model.joblib") if decision == "deploy_ml" else None
    recipe = resolve_classes(recipe, _search_development(development, recipe))
    held = Path(holdout_path).read_bytes()
    if _digest(held) != recipe.holdout_sha256:
        raise ValueError("Holdout SHA-256 does not match the preregistered digest.")
    seal = ticket.claim()

    evaluation = prepare_frame(held, recipe, holdout=True)
    if set(evaluation.columns) != set(development.columns):
        raise ValueError("The sealed holdout must have the development columns.")
    evaluation = evaluation.loc[:, development.columns]
    if recipe.split_mode == "group_kfold" and set(evaluation[recipe.group_col]) & set(development[recipe.group_col]):
        raise ValueError("The sealed holdout and development must have disjoint groups for group_kfold.")
    if recipe.row_id_col and set(evaluation[recipe.row_id_col]) & set(development[recipe.row_id_col]):
        raise ValueError("The sealed holdout and development must have disjoint registered row identifiers.")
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
    if recipe.regression_large_shortfall_threshold is not None:
        baseline_scores = {name: _score(recipe, evaluation, prediction) for name, prediction in rule_outputs.items()}
        best_rule = min(baseline_scores, key=lambda name: (baseline_scores[name][_primary_metric(recipe)], name))
        rule = baseline_scores[best_rule]
    else:
        rule = _score(recipe, evaluation, rule_outputs[best_rule], policy["rule_thresholds"].get(best_rule))
    if model_bytes is None:
        deployed = report["deployed_rule"]
        predictions = rule_outputs[deployed]
        scores = _score(recipe, evaluation, predictions, policy["rule_thresholds"].get(deployed), rule.get("avg_decision_cost"))
    else:
        batches, positions = candidate_batches(
            evaluation, history_source, recipe, subsets[report["selected_feature_subset"]],
            strict_history=_forward_evidence is not None,
        )
        with _timed_phase("holdout_prediction", "holdout"):
            parts = kitchen.predict_frozen_batches(source, model_bytes, batches, recipe.target_col,
                                                  timeout=recipe.timeout, **_module_kwargs())
        predictions = _restore_order(parts, positions, recipe)
        scores = _score(recipe, evaluation, predictions, policy.get("ml_threshold"), rule.get("avg_decision_cost"))
    scores.update(_shortfall_gains(recipe, scores, rule))
    official = _aggregate(recipe, [scores])
    official["baseline_gain"] = _gain(recipe, rule, scores)
    result = {
        "status": "OFFICIAL_HOLDOUT_SCORED", "task": recipe.task, "deployment_recommendation": decision,
        "seal": seal, "strongest_baseline": best_rule, "deployed_rule": report["deployed_rule"], "metrics": official,
        "delivery_disclosure": delivery_disclosure(recipe),
        "primary_metric": _primary_metric(recipe),
        "error_diagnostics": scores["error_diagnostics"],
        "strongest_baseline_result": {
            "metrics": _aggregate(recipe, [{**rule, **_shortfall_gains(recipe, rule, rule)}]),
            "error_diagnostics": rule["error_diagnostics"],
        },
    }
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
                recipe, evaluation, predictions, rule_outputs[best_rule], policy, best_rule,
            )
    if recipe.secondary_gates:
        result["secondary_gate_results"] = _secondary_results(recipe, official)
    if baseline_scores is not None:
        result.update(
            search_strongest_baseline=search_best_rule,
            regression_large_shortfall_threshold=recipe.regression_large_shortfall_threshold,
            registered_baseline_metrics={
                name: _aggregate(recipe, [{**score, **_shortfall_gains(recipe, score, rule)}])
                for name, score in baseline_scores.items()
            },
        )
    if _forward_evidence is not None:
        # It runs inside the official claim with the already verified bytes, so a
        # lifecycle comparison never needs to reopen its challenger's sealed file.
        result["forward_evidence"] = _forward_evidence(evaluation, predictions, held)
    if recipe.release_regression_holdout_rows:
        rows_content = _regression_holdout_rows(recipe, evaluation, predictions, rule_outputs[best_rule])
        result["holdout_row_report"] = {
            "file": rows_path.name, "sha256": _digest(rows_content), "row_count": len(evaluation),
        }
        _write_once(rows_path, rows_content)
    encoded = _json_bytes(result)
    _write_once(receipt_path, encoded)
    _write_once(evaluation_path, encoded)
    return result


def build_referee_feedback(run_dir, *, search_only=False):
    """Build search feedback, preserving the legacy Python result for unlocked runs."""
    files, _ = _open_run(run_dir)
    development = json.loads(_snapshot(run_dir, files, "report.json"))
    if search_only or "confirmation" in development or development.get("stage") == "search":
        feedback = {field: development[field] for field in ("metrics", "error_diagnostics")}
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
