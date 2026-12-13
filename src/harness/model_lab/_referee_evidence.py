"""Explain scored predictions using the registered scoring policy."""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from ._referee_data import _view
from ._referee_metrics import _class_order, _label_indices, _numeric_targets, lower_is_better, normalize_predictions, objective_for
from .components.objectives import _binary_capacity_mask
from .components._prediction_view import _COMPARISONS, slice_mask


_MAX_IMPORTANCE_FEATURES = 8
_MAX_RELEASED_ERROR_EXAMPLES = 5


def released_error_examples(recipe, evaluation, predictions, baseline):
    """Release only bounded diagnostic values, with display ordinals assigned after ranking."""
    task = recipe.task
    classes = recipe.classes
    targets = evaluation[recipe.target_col]
    prediction = normalize_predictions(task, predictions, len(targets), classes)
    rule = normalize_predictions(task, baseline, len(targets), classes)
    if task == "multiclass":
        labels = _label_indices(targets, _class_order(task, classes))
        positions = np.arange(len(labels))
        errors = 1.0 - prediction[positions, labels]
        rule_errors = 1.0 - rule[positions, labels]
        actual = labels + 1
        prediction = prediction.argmax(axis=1) + 1
        error_kind = "true_class_probability_error"
    else:
        actual = _label_indices(targets, _class_order(task, classes)) if task == "binary" else _numeric_targets(targets)
        error_kind = "probability_error" if task == "binary" else "regression_error"
        if task == "ranking":
            comparison = pd.DataFrame({"actual": actual, "prediction": prediction, "rule": rule})
            ranks = comparison.groupby(evaluation[recipe.query_col].to_numpy(), sort=False).rank(pct=True, ascending=False)
            actual, prediction, rule = ranks["actual"].to_numpy(), ranks["prediction"].to_numpy(), ranks["rule"].to_numpy()
            error_kind = "relative_rank_error"
        errors = np.abs(actual - prediction)
        rule_errors = np.abs(actual - rule)
    positions = [index for index in np.argsort(-errors, kind="stable")[:_MAX_RELEASED_ERROR_EXAMPLES]
                 if errors[index] > 0]
    return [
        {
            "row_number": ordinal, "actual": float(actual[index]), "prediction": float(prediction[index]),
            "absolute_error": float(errors[index]), "strongest_baseline_absolute_error": float(rule_errors[index]),
            "error_kind": error_kind,
        }
        for ordinal, index in enumerate(positions, 1)
    ]


@dataclass(frozen=True)
class SearchSliceSpec:
    slice_id: str
    column: str
    op: str
    value: bool | int | float | str | tuple | None = None


def _literal(value):
    return type(value) in {bool, int, str} or (type(value) is float and math.isfinite(value))


def parse_search_slice_specs(value) -> tuple[SearchSliceSpec, ...]:
    if value is None:
        return ()
    if not isinstance(value, (tuple, list)):
        raise ValueError("slice_specs must list declarative Search slice definitions.")
    slices = []
    identifiers = set()
    required = {"slice_id", "column", "op"}
    for entry in value:
        if not isinstance(entry, dict) or not required <= entry.keys() <= required | {"value"}:
            raise ValueError("A Search slice needs slice_id, column and op, plus any operand.")
        slice_id, column, op = (entry[k] for k in ("slice_id", "column", "op"))
        if not all(isinstance(name, str) and name.strip() for name in (slice_id, column, op)):
            raise ValueError("Search slice identifiers, columns and operators must be nonempty strings.")
        if slice_id in identifiers:
            raise ValueError("Search slice identifiers must be unique.")
        operand = entry.get("value")
        if op == "is_missing":
            if operand is not None:
                raise ValueError("Search slice is_missing takes no operand.")
        elif op == "in":
            if not isinstance(operand, (tuple, list)) or not operand or not all(map(_literal, operand)):
                raise ValueError("Search slice in requires a nonempty list of finite scalar operands.")
            operand = tuple(operand)
        elif op not in _COMPARISONS or not _literal(operand):
            raise ValueError("Search slice needs a supported operator and a finite scalar operand.")
        slices.append(SearchSliceSpec(slice_id, column, op, operand))
        identifiers.add(slice_id)
    return tuple(slices)


def _slice_mask(values, spec):
    return slice_mask(values, op=spec.op, value=spec.value, slice_id=spec.slice_id)


def scoring_population(recipe, evaluation, *, allow_empty=False):
    """Select on the prediction-time view, including publication masks, never on labels."""
    spec = recipe.primary_slice
    if spec is None:
        return evaluation, slice(None)
    visible = _view(evaluation, recipe, (spec.column,), include_target=False)
    mask = _slice_mask(visible[spec.column], spec)
    if not allow_empty and not mask.any():
        raise ValueError("The primary evaluation slice has no visible rows.")
    return evaluation.iloc[mask], mask


def binary_capacity_masks(recipe, evaluation, model_predictions, rule_predictions):
    """Allocate on the full population before selecting diagnostic slices or periods."""
    if recipe.task != "binary" or recipe.capacity is None:
        return None, None
    origins = evaluation[recipe.origin_col] if recipe.origin_col else None
    row_ids = evaluation[recipe.row_id_col] if recipe.row_id_col else None
    return tuple(_binary_capacity_mask(
        normalize_predictions("binary", predictions, len(evaluation), recipe.classes), recipe.capacity, origins, row_ids,
    ) for predictions in (model_predictions, rule_predictions))


def score_search_slices(recipe, fold, specs, model_predictions, rule_predictions, *, approved_features,
                        model_threshold, rule_threshold, strongest_rule, score):
    """Use only values visible at prediction time and the strongest rule's original scores."""
    if not specs:
        return []
    columns = tuple(dict.fromkeys(spec.column for spec in specs))
    approved = set(approved_features) | {recipe.origin_col, recipe.group_col}
    forbidden = recipe.internal_times | {recipe.row_id_col, recipe.target_col}
    if set(columns) - approved or set(columns) & forbidden:
        raise ValueError("Search slices require approved predictor columns.")
    objective = objective_for(recipe)
    metric = objective.metric_id
    scores = []
    visible = _view(fold.evaluation, recipe, columns, include_target=False)
    query_col = recipe.origin_col or recipe.group_col
    model_predictions, rule_predictions = np.asarray(model_predictions), np.asarray(rule_predictions)
    model_slots, rule_slots = binary_capacity_masks(recipe, fold.evaluation, model_predictions, rule_predictions)
    for spec in specs:
        mask = _slice_mask(visible[spec.column], spec)
        sliced = fold.evaluation.iloc[mask]
        result = {
            "slice_id": spec.slice_id, "fold_id": fold.fold_id, "row_count": len(sliced),
            "fold_row_count": len(fold.evaluation), "primary_metric": metric,
            "strongest_rule": strongest_rule, "model_score": None, "rule_score": None,
            "improvement": None, "status": "empty" if sliced.empty else "scored",
        }
        if not sliced.empty:
            if recipe.task == "ranking":
                queries = sliced[query_col].unique()
                result["query_count"] = len(queries)
                if len(fold.evaluation.loc[fold.evaluation[query_col].isin(queries)]) != len(sliced):
                    result["status"] = "partial_ranking_queries"
            if result["status"] == "scored":
                rule = score(recipe, sliced, rule_predictions[mask], rule_threshold,
                             **({"capacity_mask": rule_slots[mask]} if rule_slots is not None else {}))
                model = score(recipe, sliced, model_predictions[mask], model_threshold, rule.get("avg_decision_cost"),
                              **({"capacity_mask": model_slots[mask]} if model_slots is not None else {}))
                result.update(model_score=model[metric], rule_score=rule[metric])
                if model[metric] is None or rule[metric] is None:
                    result["status"] = "undefined_metric"
                else:
                    result["improvement"] = (
                        rule[metric] - model[metric] if lower_is_better(objective) else model[metric] - rule[metric]
                    )
        scores.append(result)
    return scores


def _permuted_batches(recipe, batches, column, rng):
    changed = []
    changed_rows = 0
    for frame, context in batches:
        series = frame[column]
        groups = [np.arange(len(frame))]
        if recipe.group_col and not recipe.chronological:
            groups = frame.groupby(recipe.group_col, sort=False, dropna=False).indices.values()
        values = series.copy()
        for group in groups:
            present = group[series.iloc[group].notna().to_numpy()]
            if len(present) < 2:
                continue
            original = series.iloc[present]
            if original.nunique() < 2:
                continue
            shuffled = original.iloc[rng.permutation(len(present))]
            if np.array_equal(original.to_numpy(), shuffled.to_numpy()):
                shuffled = original.iloc[np.roll(np.arange(len(present)), 1)]
            values.iloc[present] = shuffled.array
        differences = int(series.ne(values).fillna(False).where(series.notna(), False).sum())
        changed_rows += differences
        changed.append((frame.assign(**{column: values}) if differences else frame, context))
    return changed, changed_rows


def search_native_importance(native, features, recipe):
    """Keep estimator-native contributions for approved Search input columns."""
    if not native:
        return None
    excluded = recipe.internal_times | {recipe.row_id_col, recipe.target_col}
    allowed = set(features) - excluded
    values = [row for row in native['features'] if row['feature'] in allowed]
    return {**native, 'features': values} if values else None


def search_permutation_importance(recipe, official, features, base_score, *, primary_metric, predict_scores):
    """Measure frozen Search predictions after permuting already-visible feature values.

    Temporal batches share an origin and an as-of history. Restrict exchanges to
    those batches so future values never move backwards. Keep missingness and
    ranking queries fixed. Predict all perturbations in one frozen worker run.
    """
    excluded = recipe.time_columns | {recipe.group_col, recipe.row_id_col, recipe.target_col}
    eligible = [column for column in features if column not in excluded]
    evidence = {
        "method": "search_permutation", "primary_metric": primary_metric,
        "base_score": base_score, "features": [], "candidate_feature_count": len(eligible),
    }
    if base_score is None:
        return {**evidence, "status": "undefined_metric"}
    rng = np.random.default_rng(recipe.seed)
    perturbations = []
    names = []
    for column in eligible:
        perturbed, changed_rows = _permuted_batches(recipe, official, column, rng)
        if changed_rows:
            perturbations.append(perturbed)
            names.append((column, changed_rows))
        if len(perturbations) == _MAX_IMPORTANCE_FEATURES:
            break
    scores = predict_scores(perturbations) if perturbations else ()
    minimize = lower_is_better(objective_for(recipe))
    for (column, changed_rows), score in zip(names, scores, strict=True):
        drop = None
        if score is not None and math.isfinite(score):
            drop = float(score - base_score if minimize else base_score - score)
        evidence["features"].append({
            "feature": column, "changed_rows": changed_rows,
            "permuted_score": float(score) if drop is not None else None, "importance": drop,
        })
    evidence["status"] = "scored" if any(item["importance"] is not None for item in evidence["features"]) else (
        "undefined_metric" if evidence["features"] else "no_exchangeable_rows"
    )
    evidence["features"].sort(key=lambda item: (item["importance"] is None, -(item["importance"] or 0), item["feature"]))
    return evidence


def search_feature_importance(fold_results):
    """Keep the measured scope visible without mixing scores across folds."""
    return {"by_fold": {fold["fold_id"]: fold["feature_importance"] for fold in fold_results
                        if "feature_importance" in fold}}
