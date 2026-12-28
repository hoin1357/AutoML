"""Inactive, evaluator-owned temporal DEV partition mechanics.

No source retrieval, held source access, model fit, research choice, or score.
The caller must bind the already admitted publisher-separated DEV snapshot,
approved descriptor, exact LLM-selected temporal plan and role evidence
independently. Only the frozen Search snapshot and its admitted folds may
later be used for Search/profile/model research. The Confirmation bytes and
excluded populations remain private app/evaluator material.
"""
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from hashlib import sha256
import io
import math
import re

from harness.contracts.common import canonical_json
from .declarative_limits import MAX_DATA_BYTES, validate_csv_bounds, validate_shape_bounds
from .declarative_temporal_plan import TemporalFinalSplitPlan, parse_temporal_clock
from .declarative_temporal_receipt import (
    TemporalDevReceipt, TemporalFoldMaterialization, build_temporal_dev_receipt,
)


MIN_TRAINING_ROWS = 20
MIN_VALIDATION_ROWS = 5
MIN_CONFIRMATION_ROWS = 5
# Exact finite ASCII decimal values; no imputation, categorical conversion,
# or inferred scaling. Match the existing numeric engine magnitude bound.
_NUMERIC_LITERAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_NUMERIC_BOUND = 1e12


class TemporalPartitionReason(str, Enum):
    INVALID_INPUT = "temporal_partition_invalid_input"
    PLAN_IDENTITY_MISMATCH = "temporal_partition_plan_identity_mismatch"
    DEVELOPMENT_IDENTITY_MISMATCH = "temporal_partition_development_identity_mismatch"
    INVALID_CLOCK = "temporal_partition_invalid_clock"
    PREMATURE_LABEL_CLOCK = "temporal_partition_premature_label_clock"
    DEVELOPMENT_CROSSES_FINAL = "temporal_partition_development_crosses_final"
    INVALID_GRAIN = "temporal_partition_invalid_grain"
    INSUFFICIENT_SEARCH_FOLD = "temporal_partition_insufficient_search_fold"
    INSUFFICIENT_CONFIRMATION = "temporal_partition_insufficient_confirmation"
    INVALID_MEMBERSHIP = "temporal_partition_invalid_membership"
    FEATURE_UNAVAILABLE_AT_ORIGIN = "temporal_partition_feature_unavailable_at_origin"
    INVALID_SEARCH_NUMERIC = "temporal_partition_invalid_search_numeric"
    RESOURCE_LIMIT = "temporal_partition_resource_limit"
    INVALID_RECEIPT = "temporal_partition_invalid_receipt"


class TemporalPartitionRejected(ValueError):
    """Fixed safe category only, never include private observation values."""

    def __init__(self, reason: TemporalPartitionReason):
        if type(reason) is not TemporalPartitionReason:
            raise TypeError("Use a fixed temporal partition rejection reason.")
        self.reason = reason
        self.code = reason.value
        super().__init__(self.code)


def _reject(reason):
    raise TemporalPartitionRejected(reason) from None


@dataclass(frozen=True, repr=False)
class TemporalDevPartitions:
    """Private materialization (never serialize to a model role or UI)."""

    folds: tuple[TemporalFoldMaterialization, ...]
    frozen_search_csv: bytes
    frozen_search_indices: tuple[int, ...]
    confirmation_csv: bytes
    confirmation_indices: tuple[int, ...]
    excluded_indices: tuple[int, ...]
    excluded_by_reason: dict[str, tuple[int, ...]]
    receipt: TemporalDevReceipt


def _pin(value):
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        _reject(TemporalPartitionReason.INVALID_INPUT)
    return value


def _clock(value, clock_format):
    try:
        return parse_temporal_clock(value, clock_format)
    except (ValueError, TypeError, OverflowError):
        _reject(TemporalPartitionReason.INVALID_CLOCK)


def _preflight(development_csv, plan, *, expected_development_sha256, expected_plan_sha256,
               descriptor_sha256, role_evidence_sha256):
    for pin in (expected_development_sha256, expected_plan_sha256, descriptor_sha256, role_evidence_sha256):
        _pin(pin)
    if type(plan) is not TemporalFinalSplitPlan:
        _reject(TemporalPartitionReason.PLAN_IDENTITY_MISMATCH)
    try:
        plan = TemporalFinalSplitPlan.model_validate(plan.model_dump(mode="json"))
    except (ValueError, TypeError, KeyError):
        _reject(TemporalPartitionReason.PLAN_IDENTITY_MISMATCH)
    if plan.plan_sha256 != expected_plan_sha256:
        _reject(TemporalPartitionReason.PLAN_IDENTITY_MISMATCH)
    if type(development_csv) is not bytes or not 0 < len(development_csv) <= MAX_DATA_BYTES:
        _reject(TemporalPartitionReason.RESOURCE_LIMIT)
    if sha256(development_csv).hexdigest() != expected_development_sha256:
        _reject(TemporalPartitionReason.DEVELOPMENT_IDENTITY_MISMATCH)
    try:
        rows = validate_csv_bounds(development_csv, max_header_chars=256)
    except ValueError:
        _reject(TemporalPartitionReason.INVALID_INPUT)
    return plan, rows


def _column_positions(header, plan):
    required = {plan.origin_col, plan.target_on_col, plan.label_available_on_col, plan.target_col,
                *plan.feature_cols, *plan.feature_available_on.values(), *plan.grain_columns}
    if (not required <= set(header) or any(name != name.strip()
            or any(char in name for char in "\x00\r\n") for name in header)):
        _reject(TemporalPartitionReason.INVALID_INPUT)
    return {name:header.index(name) for name in required}


def _clock_scan(raw, plan, rows, final_start):
    """Read only eligibility metadata to derive membership, before values."""
    origins, settlements, publications = [], [], []
    seen_grains = set()
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        positions = _column_positions(header, plan)
        for row in reader:
            if any("\x00" in value for value in row):
                _reject(TemporalPartitionReason.INVALID_INPUT)
            origin = _clock(row[positions[plan.origin_col]], plan.clock_format)
            target_on = _clock(row[positions[plan.target_on_col]], plan.clock_format)
            available_on = _clock(row[positions[plan.label_available_on_col]], plan.clock_format)
            if origin >= final_start:
                # A separately admitted DEV source must never include the
                # registered final-origin interval or a later observation.
                _reject(TemporalPartitionReason.DEVELOPMENT_CROSSES_FINAL)
            if target_on < origin or available_on < target_on:
                _reject(TemporalPartitionReason.PREMATURE_LABEL_CLOCK)
            if plan.grain_columns:
                grain = [row[positions[col]] for col in plan.grain_columns]
                if any(not value.strip() for value in grain):
                    _reject(TemporalPartitionReason.INVALID_GRAIN)
                identity = sha256(canonical_json(grain)).digest()
                if identity in seen_grains:
                    _reject(TemporalPartitionReason.INVALID_GRAIN)
                seen_grains.add(identity)
            origins.append(origin)
            settlements.append(target_on)
            publications.append(available_on)
    if len(origins) != rows:
        _reject(TemporalPartitionReason.INVALID_MEMBERSHIP)
    return header, positions, origins, settlements, publications


def _memberships(plan, origins, settlements, publications):
    """Derive exactly the selected windows; never adjust, sample or refit."""
    def clock(value):
        return _clock(value, plan.clock_format)

    try:
        embargo = timedelta(days=plan.embargo_days)
        freeze = clock(plan.freeze_cutoff)
        freeze_label_end = freeze - embargo
        confirmation_start, confirmation_end = clock(plan.confirmation_start), clock(plan.confirmation_end)
        final_start = clock(plan.final_start)
        windows = [(window.fold_id, clock(window.train_cutoff), clock(window.train_cutoff)-embargo,
                    clock(window.validation_start), clock(window.validation_end)) for window in plan.search_windows]
    except (OverflowError, ValueError):
        _reject(TemporalPartitionReason.INVALID_CLOCK)

    # One strict eligibility envelope for *all* Search evidence, including
    # validation. No tuning on labels that the final freeze would embargo.
    freeze_eligible = tuple(i for i, (origin, target_on, available_on) in
        enumerate(zip(origins, settlements, publications, strict=True))
        if origin < freeze and target_on < freeze_label_end and available_on < freeze_label_end)
    eligible_set = set(freeze_eligible)
    folds, used, evaluated = [], set(), set()
    for fold_id, train_cutoff, label_end, start, end in windows:
        training = tuple(i for i in freeze_eligible if origins[i] < train_cutoff
                         and settlements[i] < label_end and publications[i] < label_end)
        validation = tuple(i for i in freeze_eligible if start <= origins[i] < end)
        if len(training) < MIN_TRAINING_ROWS or len(validation) < MIN_VALIDATION_ROWS:
            _reject(TemporalPartitionReason.INSUFFICIENT_SEARCH_FOLD)
        if set(training) & set(validation) or evaluated.intersection(validation):
            _reject(TemporalPartitionReason.INVALID_MEMBERSHIP)
        used.update(training)
        used.update(validation)
        evaluated.update(validation)
        folds.append((fold_id, training, validation))

    # Freeze the union of *admitted* Search train/validation rows only. An
    # earlier eligible row that never appeared in a fold is outside scope.
    frozen = tuple(sorted(used))
    confirmation = tuple(i for i, (origin, target_on, available_on) in
        enumerate(zip(origins, settlements, publications, strict=True))
        if confirmation_start <= origin < confirmation_end and target_on < final_start
        and available_on < final_start)
    if len(confirmation) < MIN_CONFIRMATION_ROWS:
        _reject(TemporalPartitionReason.INSUFFICIENT_CONFIRMATION)
    confirmation_set = set(confirmation)
    if used & confirmation_set:
        _reject(TemporalPartitionReason.INVALID_MEMBERSHIP)
    excluded = tuple(i for i in range(len(origins)) if i not in used and i not in confirmation_set)
    reasons = {}
    for i in excluded:
        if origins[i] < freeze:
            reason = ("outside_registered_search_folds" if i in eligible_set
                      else "search_label_not_available_at_freeze")
        elif confirmation_start <= origins[i] < confirmation_end:
            reason = "confirmation_label_not_available_before_final"
        else:
            reason = "outside_registered_time_windows"
        reasons.setdefault(reason, []).append(i)
    return folds, frozen, confirmation, excluded, {key:tuple(reasons[key]) for key in sorted(reasons)}


def parse_temporal_numeric(value: str) -> float:
    """Exact finite numeric predictor/target contract for trusted app code."""
    if type(value) is not str or not _NUMERIC_LITERAL.fullmatch(value):
        raise ValueError("Expected a finite numeric temporal literal.")
    try:
        numeric = float(value)
    except (ValueError, OverflowError):
        raise ValueError("Expected a finite numeric temporal literal.") from None
    if not math.isfinite(numeric) or abs(numeric) > _NUMERIC_BOUND:
        raise ValueError("Expected a bounded finite numeric temporal literal.")
    return numeric


def _materialize(raw, plan, header, positions, origins, folds, frozen, confirmation, excluded):
    # One source-order streaming pass. Keep all fold/partition byte snapshots
    # private; no excluded bytes enter the returned result. Every materialized
    # subset is independently subject to the same bounded CSV capacity profile.
    memberships = [frozen, confirmation, excluded, *(membership for _, train, valid in folds
                                                    for membership in (train, valid))]
    row_sets = [set(indices) for indices in memberships]
    feature_clocks = tuple(dict.fromkeys(plan.feature_available_on.values()))
    with ExitStack() as stack:
        source = stack.enter_context(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline=""))
        buffers = [stack.enter_context(io.BytesIO()) for _ in row_sets]
        streams = [stack.enter_context(io.TextIOWrapper(buf, encoding="utf-8", newline="")) for buf in buffers]
        writers = [csv.writer(stream, lineterminator="\r\n") for stream in streams]
        reader = csv.reader(source, strict=True)
        if next(reader) != header:
            _reject(TemporalPartitionReason.INVALID_MEMBERSHIP)
        for writer in writers:
            writer.writerow(header)
        for ordinal, row in enumerate(reader):
            if ordinal in row_sets[0] or ordinal in row_sets[1]:
                # Availability is a physical clock fact, not inferred from a
                # feature value. Check it for selected Search/C rows only.
                if any(_clock(row[positions[clock]], plan.clock_format) > origins[ordinal]
                       for clock in feature_clocks):
                    _reject(TemporalPartitionReason.FEATURE_UNAVAILABLE_AT_ORIGIN)
            if ordinal in row_sets[0]:
                # Only admitted Search numerical values are inspected in
                # development. C's numeric values are left for the judge
                # after its separate durable evaluation reservation.
                for name in (*plan.feature_cols, plan.target_col):
                    try:
                        parse_temporal_numeric(row[positions[name]])
                    except ValueError:
                        _reject(TemporalPartitionReason.INVALID_SEARCH_NUMERIC)
            for members, writer in zip(row_sets, writers, strict=True):
                if ordinal in members:
                    writer.writerow(row)
        for stream in streams:
            stream.flush()
        data = [buf.getvalue() for buf in buffers]
    try:
        for indices, raw_slice in zip(memberships, data, strict=True):
            if indices:
                validate_shape_bounds(len(indices), len(header), len(raw_slice))
            elif len(raw_slice) > MAX_DATA_BYTES:
                _reject(TemporalPartitionReason.RESOURCE_LIMIT)
    except ValueError:
        _reject(TemporalPartitionReason.RESOURCE_LIMIT)
    folded = tuple(TemporalFoldMaterialization(fold_id, train, valid, data[3+2*i], data[4+2*i])
                   for i, (fold_id,train,valid) in enumerate(folds))
    return data[0], data[1], data[2], folded


def materialize_temporal_dev_partitions(development_csv: bytes, plan: TemporalFinalSplitPlan, *,
                                       expected_development_sha256: str, expected_plan_sha256: str,
                                       descriptor_sha256: str, role_evidence_sha256: str) -> TemporalDevPartitions:
    """Apply exactly one explicit temporal plan to a proven DEV snapshot.

    Logical ordinals are private zero-based CSV data-record positions, not
    synthesized observation identifiers or predictors. No final bytes are
    accepted. No automatic window, cutoff, feature, or numeric fallback.
    """
    plan, rows = _preflight(development_csv, plan, expected_development_sha256=expected_development_sha256,
                            expected_plan_sha256=expected_plan_sha256, descriptor_sha256=descriptor_sha256,
                            role_evidence_sha256=role_evidence_sha256)
    try:
        final_start = _clock(plan.final_start, plan.clock_format)
        header, positions, origins, settlements, publications = _clock_scan(
            development_csv, plan, rows, final_start)
        folds, frozen, confirmation, excluded, reasons = _memberships(plan, origins, settlements, publications)
        frozen_csv, confirmation_csv, excluded_csv, fold_snapshots = _materialize(
            development_csv, plan, header, positions, origins, folds, frozen, confirmation, excluded)
    except (csv.Error, UnicodeError, IndexError, KeyError):
        _reject(TemporalPartitionReason.INVALID_INPUT)
    try:
        receipt = build_temporal_dev_receipt(plan=plan, development_csv=development_csv,
            expected_development_sha256=expected_development_sha256, expected_plan_sha256=expected_plan_sha256,
            descriptor_sha256=descriptor_sha256, role_evidence_sha256=role_evidence_sha256,
            folds=fold_snapshots, frozen_search_csv=frozen_csv, frozen_search_indices=frozen,
            confirmation_csv=confirmation_csv, confirmation_indices=confirmation,
            excluded_csv=excluded_csv, excluded_indices=excluded, excluded_by_reason=reasons)
    except (ValueError, TypeError, KeyError):
        _reject(TemporalPartitionReason.INVALID_RECEIPT)
    return TemporalDevPartitions(fold_snapshots, frozen_csv, frozen, confirmation_csv,
                                 confirmation, excluded, reasons, receipt)
