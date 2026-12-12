"""Host-only Search predictions for later train-only reuse."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ._referee_data import ROLLING_OBSERVED, Fold, Recipe, _train_before, make_folds
from ._referee_metrics import normalize_predictions


_ClassLabel = bool | int | float | str


@dataclass(frozen=True)
class SearchOOFTrainingRows:
    row_ids: tuple[str, ...]
    predictions: np.ndarray


class _SearchRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class _SearchPrediction(_SearchRecord):
    row_id: str = Field(min_length=1)
    origin: str | None
    prediction: float | tuple[float, ...]


class _SearchHistoryRow(_SearchRecord):
    row_id: str = Field(min_length=1)
    known_at: str


class _SearchFold(_SearchRecord):
    fold_id: str = Field(min_length=1)
    train_end: str | None
    task: Literal["regression", "binary", "multiclass", "ranking"]
    train_row_ids: tuple[str, ...]
    rows: tuple[_SearchPrediction, ...]
    rolling_history: tuple[_SearchHistoryRow, ...] = ()

    @model_validator(mode="after")
    def disjoint_rows(self):
        train_ids = set(self.train_row_ids)
        evaluation_ids = {row.row_id for row in self.rows}
        if (
            not train_ids or len(train_ids) != len(self.train_row_ids)
            or len(evaluation_ids) != len(self.rows) or not train_ids.isdisjoint(evaluation_ids)
        ):
            raise ValueError("OOF producer training and prediction rows must be unique and disjoint.")
        if self.train_end is None:
            if self.rolling_history or any(row.origin is not None for row in self.rows):
                raise ValueError("Static Search OOF cannot report temporal origins or rolling history.")
            return self
        # A rolling row becomes visible only after each of its clocks.
        for row in self.rolling_history:
            _time(row.known_at)
        boundary = _time(self.train_end)
        if any(row.origin is None or _time(row.origin) <= boundary for row in self.rows):
            raise ValueError("OOF prediction origins must follow the producer training cutoff.")
        return self


def _time(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("OOF time boundaries must include a valid timezone.")
    return timestamp


def _row_ids(frame, recipe):
    key = recipe.row_id_col
    if not key or key not in frame:
        raise ValueError("Search OOF requires a registered row_id_col.")
    ids = frame[key].astype("string")
    if ids.isna().any() or ids.str.strip().eq("").any() or not ids.is_unique:
        raise ValueError("Search OOF requires unique nonempty row IDs.")
    return ids.tolist()


def _training_bounds(fold, recipe):
    train_ids = _row_ids(fold.train, recipe)
    evaluation_ids = _row_ids(fold.evaluation, recipe)
    if not train_ids or not evaluation_ids or not set(train_ids).isdisjoint(evaluation_ids):
        raise ValueError("OOF training and evaluation rows must be nonempty and disjoint.")
    if not recipe.chronological:
        if fold.train_end is not None or recipe.history_enabled:
            raise ValueError("Static Search OOF requires static fold boundaries and no temporal history.")
        if recipe.split_mode == "group_kfold" and not set(fold.train[recipe.group_col]).isdisjoint(
            fold.evaluation[recipe.group_col],
        ):
            raise ValueError("Static grouped OOF must keep training and evaluation groups disjoint.")
        return None, train_ids
    if fold.train_end is None:
        raise ValueError("Chronological Search OOF requires an explicit train_end.")
    cutoff = _time(fold.train_end)
    if cutoff >= recipe.holdout_start:
        raise ValueError("Search OOF training must end before the sealed holdout.")
    eligible = _train_before(fold.train, recipe, cutoff, strict=False)
    if len(eligible) != len(fold.train) or fold.train[recipe.target_col].isna().any():
        raise ValueError("OOF training rows must be mature and published by train_end.")
    if not fold.train[recipe.origin_col].le(cutoff).all() or not fold.evaluation[recipe.origin_col].gt(cutoff).all():
        raise ValueError("OOF training and evaluation origins must be separated by train_end.")
    return cutoff, train_ids


class SearchOOFCache(_SearchRecord):
    """Serialize inside the referee's sealed Search run, outside candidate inputs."""

    provenance: Literal["search_oof_v1"] = "search_oof_v1"
    contract_id: str = Field(min_length=1)
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bundle_id: str = Field(min_length=1)
    classes: tuple[_ClassLabel, ...]
    folds: list[_SearchFold] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_folds(self):
        fold_ids = {fold.fold_id for fold in self.folds}
        row_ids = {row.row_id for fold in self.folds for row in fold.rows}
        if len(fold_ids) != len(self.folds) or len(row_ids) != sum(len(fold.rows) for fold in self.folds):
            raise ValueError("Search OOF requires unique fold IDs and prediction row IDs.")
        return self

    def _check_recipe(self, recipe):
        if recipe.contract_id is not None and recipe.contract_id != self.contract_id:
            raise ValueError("Search OOF contract differs from the registered recipe.")
        if self.data_sha256 in recipe.holdout_digests:
            raise ValueError("Search OOF data identity matches the sealed holdout.")
        if self.classes != recipe.classes or tuple(map(type, self.classes)) != tuple(map(type, recipe.classes)):
            raise ValueError("Search OOF class order differs from the registered class order.")

    def add_fold(self, fold: Fold, recipe: Recipe, predictions, *, history_source=None) -> None:
        """Capture official Search predictions and record the scope that produced them."""
        self._check_recipe(recipe)
        cutoff, train_ids = _training_bounds(fold, recipe)
        evaluation = fold.evaluation
        if any(previous.fold_id == fold.fold_id for previous in self.folds):
            raise ValueError("Search OOF already contains this producer fold.")
        row_ids = _row_ids(evaluation, recipe)
        if recipe.chronological:
            window = next((window for window in recipe.folds if window.fold_id == fold.fold_id), None)
            if (window is None or window.train_end != cutoff
                    or not evaluation[recipe.cohort_column].between(window.validation_start, window.validation_end).all()):
                raise ValueError("OOF predictions must come from a registered Search validation window.")
            origins = evaluation[recipe.origin_col].map(lambda origin: origin.isoformat())
        else:
            if history_source is None:
                raise ValueError("Static Search OOF requires the official Search partition for fold provenance.")
            expected, = make_folds(history_source, recipe, fold_id=fold.fold_id)
            if (set(_row_ids(expected.train, recipe)) != set(train_ids)
                    or set(_row_ids(expected.evaluation, recipe)) != set(row_ids)):
                raise ValueError("Static Search OOF rows must match the registered Search split.")
            origins = [None] * len(row_ids)
        scores = normalize_predictions(recipe.task, predictions, len(row_ids), self.classes)
        rows = tuple(
            _SearchPrediction(row_id=row_id, origin=origin,
                              prediction=float(score) if np.ndim(score) == 0 else tuple(map(float, score)))
            for row_id, origin, score in zip(row_ids, origins, scores, strict=True)
        )
        seen = {row.row_id for previous in self.folds for row in previous.rows}
        if any(row.row_id in seen for row in rows):
            raise ValueError("Search OOF already contains one of these prediction rows.")
        rolling_history = ()
        if recipe.history_enabled and recipe.history_policy == ROLLING_OBSERVED and recipe.history_max_origins != 0:
            if history_source is None:
                raise ValueError("Search OOF needs the official rolling history source for provenance.")
            search_end = recipe.confirmation_folds[0].validation_start if recipe.confirmation_folds else recipe.holdout_start
            if not history_source[recipe.cohort_column].lt(search_end).all():
                raise ValueError("Search OOF rolling history must stay in the Search partition.")
            clocks = list(dict.fromkeys((recipe.origin_col, recipe.target_on_col,
                                         recipe.available_on_col or recipe.origin_col)))
            known_at = history_source[clocks].max(axis=1)
            eligible = known_at.lt(max(_time(row.origin) for row in rows)) & history_source[recipe.target_col].notna()
            rolling_history = tuple(
                _SearchHistoryRow(row_id=row_id, known_at=clock.isoformat())
                for row_id, clock in zip(_row_ids(history_source.loc[eligible], recipe), known_at.loc[eligible], strict=True)
            )
        self.folds.append(_SearchFold(fold_id=fold.fold_id, train_end=cutoff.isoformat() if cutoff is not None else None,
                                     task=recipe.task,
                                     train_row_ids=tuple(train_ids), rows=rows, rolling_history=rolling_history))

    def to_bytes(self) -> bytes:
        return (self.model_dump_json() + "\n").encode("utf-8")

    @classmethod
    def from_bytes(cls, content: bytes):
        """Decode bytes that the referee verified against its trusted Search run manifest."""
        try:
            cache = cls.model_validate_json(content)
        except ValidationError as exc:
            raise ValueError("Invalid host Search OOF artifact.") from exc
        if "provenance" not in cache.model_fields_set:
            raise ValueError("The cache is missing its Search OOF provenance tag.")
        return cache

    def load_training_rows(self, outer_fold: Fold, recipe: Recipe, *, contract_id, data_sha256,
                           bundle_id) -> SearchOOFTrainingRows:
        """Align eligible OOF predictions to the external fold's training rows."""
        if (self.contract_id, self.data_sha256, self.bundle_id) != (contract_id, data_sha256, bundle_id):
            raise ValueError("Search OOF contract, data, or bundle identity does not match.")
        self._check_recipe(recipe)
        cutoff, train_ids = _training_bounds(outer_fold, recipe)
        predictions = (self._temporal_predictions(outer_fold, recipe, cutoff, train_ids) if recipe.chronological
                       else self._static_predictions(outer_fold, recipe, train_ids))
        row_ids = tuple(row_id for row_id in train_ids if row_id in predictions)
        if len(row_ids) == len(train_ids) and not self._is_complete_static_confirmation(outer_fold, recipe, train_ids):
            raise ValueError("Full Search OOF coverage requires static Confirmation trained on the full Search split.")
        shape = (0, len(self.classes)) if recipe.task == "multiclass" else (0,)
        values = np.asarray([predictions[row_id] for row_id in row_ids]) if row_ids else np.empty(shape)
        return SearchOOFTrainingRows(row_ids, values)

    def _is_complete_static_confirmation(self, outer_fold, recipe, train_ids):
        if recipe.chronological or recipe.confirmation_fraction is None or outer_fold.fold_id != "confirmation-1":
            return False
        train_scope = set(train_ids)
        return len(self.folds) == recipe.n_splits and all(
            train_scope == set(fold.train_row_ids).union(row.row_id for row in fold.rows)
            for fold in self.folds
        )

    def _static_predictions(self, outer_fold, recipe, train_ids):
        predictions = {}
        train_scope = set(train_ids)
        registered = {f"fold-{i}" for i in range(1, recipe.n_splits + 1)}
        for fold in self.folds:
            if fold.fold_id not in registered or fold.train_end is not None or fold.task != recipe.task:
                raise ValueError("Search OOF producer fold metadata differs from the registered recipe.")
            if (fold.fold_id == outer_fold.fold_id or not train_scope.issuperset(fold.train_row_ids)
                    or not fold.rows):
                continue
            values = normalize_predictions(recipe.task, [row.prediction for row in fold.rows], len(fold.rows), self.classes)
            predictions.update((row.row_id, value) for row, value in zip(fold.rows, values, strict=True)
                               if row.row_id in train_scope)
        return predictions

    def _temporal_predictions(self, outer_fold, recipe, cutoff, train_ids):
        outer_window = next((window for window in (*recipe.folds, *recipe.confirmation_folds)
                             if window.fold_id == outer_fold.fold_id), None)
        if outer_window is not None:
            cohorts = outer_fold.evaluation[recipe.cohort_column]
            if outer_window.train_end != cutoff or not cohorts.between(
                outer_window.validation_start, outer_window.validation_end,
            ).all():
                raise ValueError("The external fold does not match its registered boundaries.")
        outer_train = outer_fold.train.copy(deep=False)
        outer_train.index = train_ids
        windows = {window.fold_id: window for window in recipe.folds}
        predictions = {}
        for fold in self.folds:
            window = windows.get(fold.fold_id)
            if window is None or fold.train_end is None or window.train_end != _time(fold.train_end) or fold.task != recipe.task:
                raise ValueError("Search OOF producer fold metadata differs from the registered recipe.")
            producer_end = window.train_end
            if fold.fold_id == outer_fold.fold_id or producer_end >= cutoff or not fold.rows:
                continue
            train_at_producer = set(_train_before(outer_train, recipe, producer_end, strict=False).index)
            if train_at_producer != set(fold.train_row_ids):
                continue
            values = normalize_predictions(recipe.task, [row.prediction for row in fold.rows], len(fold.rows), self.classes)
            # Any rolling history outside the external train makes later predictions ineligible.
            outside_history = min((_time(history.known_at) for history in fold.rolling_history
                                   if history.row_id not in outer_train.index), default=None)
            for row, value in zip(fold.rows, values, strict=True):
                if row.row_id not in outer_train.index:
                    continue
                origin = outer_train.at[row.row_id, recipe.origin_col]
                cohort = outer_train.at[row.row_id, recipe.cohort_column]
                if origin != _time(row.origin) or not window.validation_start <= cohort <= window.validation_end:
                    raise ValueError("Search OOF row clocks differ from the registered validation rows.")
                if outside_history is None or outside_history >= origin:
                    predictions[row.row_id] = value
        return predictions
