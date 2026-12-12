"""Training-only calibration partitions shared by the referee and components."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold


EMPIRICAL_CALIBRATION = "empirical_calibration"
BAYES_COST = "bayes_cost"


@dataclass(frozen=True)
class CalibrationFold:
    fold_id: str
    train: pd.DataFrame
    evaluation: pd.DataFrame


def calibration_capacity(folds, capacity, origin_col=None, row_id_col=None):
    """Keep each scored origin or static validation batch separate when pooling OOF scores."""
    if capacity is None or not folds:
        return {"capacity": capacity}
    origins = np.concatenate([
        fold.evaluation[origin_col].to_numpy() if origin_col else np.full(len(fold.evaluation), index)
        for index, fold in enumerate(folds)
    ])
    row_ids = np.concatenate([fold.evaluation[row_id_col].to_numpy() for fold in folds]) if row_id_col else None
    return {"capacity": capacity, "origins": origins, "row_ids": row_ids}


def training_before(frame, boundary, *, target_on_col, available_on_col, cohort_on_col=None, strict):
    """Return rows whose outcomes and inputs were available at the boundary."""
    clocks = [target_on_col, available_on_col]
    if cohort_on_col is not None:
        clocks.append(cohort_on_col)
    times = frame.loc[:, clocks]
    eligible = times.lt(boundary) if strict else times.le(boundary)
    return frame.loc[eligible.all(axis=1)]


def chronological_calibration_fold(
    train, *, target_col, classes, origin_col, target_on_col, available_on_col=None,
    cohort_on_col=None, calibration_fraction=0.3,
):
    """Reserve later origins when strictly prior training contains both classes."""
    origins = train[origin_col]
    dates = origins.sort_values().unique()
    classes = set(classes)
    split = int(len(dates) * (1 - calibration_fraction))
    fallback = None
    for position in sorted(range(1, len(dates)), key=lambda position: abs(position - split)):
        origin = dates[position]
        earlier = training_before(
            train.loc[origins.lt(origin)], origin, target_on_col=target_on_col or origin_col,
            available_on_col=available_on_col or origin_col, cohort_on_col=cohort_on_col, strict=True,
        )
        if set(earlier[target_col]) != classes:
            continue
        later = train.loc[origins.ge(origin)]
        fold = CalibrationFold("calibration", earlier, later)
        if set(later[target_col]) == classes:
            return fold
        if fallback is None:
            fallback = fold
    return fallback


def calibration_folds(
    train, *, target_col, classes, group_col=None, origin_col=None, target_on_col=None,
    available_on_col=None, cohort_on_col=None, n_splits=3, seed=42, calibration_fraction=0.3,
    threshold_policy=EMPIRICAL_CALIBRATION,
):
    """Select independent calibration slices from the supplied training partition."""
    if threshold_policy == BAYES_COST:
        return []
    if origin_col is not None:
        fold = chronological_calibration_fold(
            train, target_col=target_col, classes=classes, origin_col=origin_col,
            target_on_col=target_on_col, available_on_col=available_on_col,
            cohort_on_col=cohort_on_col, calibration_fraction=calibration_fraction,
        )
        return [] if fold is None else [fold]

    targets = train[target_col]
    if group_col is None:
        support = targets.value_counts().reindex(classes, fill_value=0).min()
        count = min(3, n_splits, int(support))
        if count < 2:
            return []
        splitter = StratifiedKFold(n_splits=count, shuffle=True, random_state=seed)
        return [
            CalibrationFold(f"fold-{index}", train.iloc[fit], train.iloc[held])
            for index, (fit, held) in enumerate(splitter.split(train, targets), 1)
        ]

    groups = train[group_col]
    count = min(3, n_splits, groups.nunique())
    # No independent group OOF can fit both classes if a class lives in one group.
    if count < 2 or any(groups[targets.eq(label)].nunique() < 2 for label in classes):
        return []
    classes = set(classes)
    result = []
    for index, (fit, held) in enumerate(GroupKFold(n_splits=count).split(train, groups=groups), 1):
        training, evaluation = train.iloc[fit], train.iloc[held]
        fold_id = f"fold-{index}"
        missing = classes.difference(training[target_col])
        if not missing:
            result.append(CalibrationFold(fold_id, training, evaluation))
            continue
        # Hold one group separately so both complements can fit every class.
        group = evaluation.loc[evaluation[target_col].isin(missing), group_col].iloc[0]
        member = evaluation[group_col].eq(group).to_numpy()
        for part in (held[member], held[~member]):
            other = np.ones(len(train), dtype=bool)
            other[part] = False
            result.append(CalibrationFold(fold_id, train.iloc[other], train.iloc[part]))
    return result
