"""Draft model-lab time boundaries using scikit-learn's TimeSeriesSplit.

Upstream BSD-3-Clause implementation reviewed at scikit-learn 1.8.0,
646da0f072a8afef6a980aa427a710311e67eb9d, sklearn/model_selection/_split.py.
Call the installed class directly so upstream controls the partition algorithm.
"""

from collections.abc import Iterable
from datetime import date


def _iso_day(value: date | str) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str):
        try:
            day = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            if day.isoformat() == value:
                return day
    raise ValueError("Fold origins must use calendar dates in YYYY-MM-DD format.")


def draft_folds(
    origins: Iterable[date | str], *, n_splits: int, test_size: int, embargo_days: int = 0,
) -> list[dict[str, str]]:
    """Split unique origin dates and return inclusive validation date ranges.

    Supply development origins only. ``test_size`` counts distinct origins, so
    validation windows can span different calendar lengths for irregular data.
    ``train_end`` is the last date by which a training outcome must be known;
    ``embargo_days`` sets additional calendar days before validation starts.
    """
    if type(n_splits) is not int or not 2 <= n_splits <= 8:
        raise ValueError("Draft between two and eight model-lab folds.")
    if type(test_size) is not int or test_size < 1:
        raise ValueError("Each validation fold needs at least one distinct origin.")
    if type(embargo_days) is not int or embargo_days < 0:
        raise ValueError("Embargo must be a nonnegative number of calendar days.")

    days = sorted({_iso_day(origin) for origin in origins})
    try:
        from sklearn.model_selection import TimeSeriesSplit
    except ImportError as exc:
        raise ValueError("Install the harness model-lab dependencies to draft time folds.") from exc

    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    folds = []
    for fold_number, (train, validation) in enumerate(splitter.split(days), start=1):
        start, end = days[validation[0]], days[validation[-1]]
        label_deadline = start.toordinal() - 1 - embargo_days
        if label_deadline <= days[train[0]].toordinal():
            raise ValueError(f"No training outcome can mature before fold {fold_number}; expand the training period.")
        folds.append({
            "fold_id": f"fold-{fold_number}",
            "train_end": date.fromordinal(label_deadline).isoformat(),
            "validation_start": start.isoformat(),
            "validation_end": end.isoformat(),
        })
    return folds
