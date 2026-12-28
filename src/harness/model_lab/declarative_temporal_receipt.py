"""Inactive temporal v3 commitments for already admitted development bytes.

No publisher/body acquisition, final-source opening, fitting, scoring,
registry dispatch, or ledger mutation belongs here. The trusted partition
kernel supplies explicit logical-row memberships; this module independently
checks exact slice bytes and structural population invariants. Later
verification must rederive memberships from the original admitted DEV and
the registered plan, not accept a receipt or arbitrary row list as proof.
Separate-source v1 receipts and existing combined/static v2 formats are
intentionally unchanged.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import timedelta
import hashlib
import io
import re

from harness import _llm_json
from harness.contracts.common import canonical_json, canonical_sha256
from harness.source_intake_reservation import ApprovedSource, SourceIntakeReceipt
from .declarative_limits import MAX_DATA_BYTES, MAX_ROWS, validate_csv_bounds, validate_shape_bounds


_DEV_SCHEMA = "temporal-development-receipt.v3"
_FINAL_SCHEMA = "temporal-final-source-binding.v3"
_CLOCK_SCHEMA = "temporal-clock-binding.v3"
_MAX_RECEIPT_BYTES = 2 * 1024 * 1024
_MAX_FOLDS = 5
_EXCLUSION_REASONS = frozenset({
    "search_label_not_available_at_freeze",
    "outside_registered_search_folds",
    "confirmation_label_not_available_before_final",
    "outside_registered_time_windows",
})


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Require an exact temporal SHA-256 commitment.")
    return value


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _clock(value, clock_format):
    from .declarative_temporal_plan import parse_temporal_clock
    return parse_temporal_clock(value, clock_format)


def _label_cutoff(value, clock_format, embargo_days):
    try:
        instant = _clock(value, clock_format) - timedelta(days=embargo_days)
        if clock_format == "iso-day":
            return instant.isoformat()
        return instant.isoformat(timespec="seconds").replace("+00:00", "Z")
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Invalid exact temporal label maturity cutoff.") from None


def _checked_plan(plan, expected_plan_sha256):
    from .declarative_temporal_plan import TemporalFinalSplitPlan
    if type(plan) is not TemporalFinalSplitPlan:
        raise ValueError("Require an exact registered temporal plan.")
    parsed = TemporalFinalSplitPlan.model_validate(plan.model_dump(mode="json"))
    if parsed.plan_sha256 != _digest(expected_plan_sha256):
        raise ValueError("Registered temporal plan commitment differs.")
    return parsed


@dataclass(frozen=True)
class TemporalPopulation:
    """Aggregate size, exact CSV identity and canonical logical-row identity."""
    rows: int
    csv_sha256: str
    membership_sha256: str

    def __post_init__(self):
        if type(self.rows) is not int or not 0 <= self.rows <= MAX_ROWS:
            raise ValueError("Invalid temporal population size.")
        _digest(self.csv_sha256)
        _digest(self.membership_sha256)
        if (self.rows == 0) != (self.membership_sha256 == canonical_sha256([])):
            raise ValueError("Population size must agree with its empty or nonempty membership.")


@dataclass(frozen=True, repr=False)
class TemporalFoldMaterialization:
    """Private trusted kernel handoff, never stored in a receipt or role packet."""
    fold_id: str
    training_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    training_csv: bytes
    validation_csv: bytes


@dataclass(frozen=True)
class TemporalFoldReceipt:
    fold_id: str
    train_cutoff: str
    training_label_cutoff: str
    validation_start: str
    validation_end: str
    training: TemporalPopulation
    validation: TemporalPopulation

    def __post_init__(self):
        if (type(self.fold_id) is not str or not self.fold_id or len(self.fold_id) > 128
                or any(type(value) is not str or not value or len(value) > 64 for value in
                       (self.train_cutoff, self.training_label_cutoff,
                        self.validation_start, self.validation_end))
                or type(self.training) is not TemporalPopulation or self.training.rows <= 0
                or type(self.validation) is not TemporalPopulation or self.validation.rows <= 0
                or self.training.csv_sha256 == self.validation.csv_sha256
                or self.training.membership_sha256 == self.validation.membership_sha256):
            raise ValueError("Require exact distinct nonempty temporal fold populations and cutoffs.")


@dataclass(frozen=True)
class TemporalExclusionReceipt:
    reason: str
    population: TemporalPopulation

    def __post_init__(self):
        if (type(self.reason) is not str or self.reason not in _EXCLUSION_REASONS
                or type(self.population) is not TemporalPopulation or self.population.rows <= 0):
            raise ValueError("Require a nonempty population with an exact temporal exclusion category.")


@dataclass(frozen=True)
class TemporalClockBinding:
    """Exact time semantics, separate from an opaque plan hash."""
    clock_format: str
    origin_col: str
    target_on_col: str
    label_available_on_col: str
    feature_available_on: tuple[tuple[str, str], ...]
    freeze_cutoff: str
    embargo_days: int
    freeze_label_cutoff: str
    confirmation_start: str
    confirmation_end: str
    confirmation_label_cutoff: str
    final_start: str
    final_end: str
    evaluation_cutoff: str
    schema_version: str = _CLOCK_SCHEMA

    def __post_init__(self):
        columns = (self.origin_col, self.target_on_col, self.label_available_on_col)
        if (type(self.schema_version) is not str or self.schema_version != _CLOCK_SCHEMA
                or any(type(value) is not str or not value or len(value) > 128 for value in columns)
                or type(self.feature_available_on) is not tuple
                or any(type(pair) is not tuple or len(pair) != 2
                       or any(type(item) is not str or not item or len(item) > 128 for item in pair)
                       for pair in self.feature_available_on)
                or len({pair[0] for pair in self.feature_available_on}) != len(self.feature_available_on)
                or self.feature_available_on != tuple(sorted(self.feature_available_on))
                or type(self.embargo_days) is not int or self.embargo_days < 0):
            raise ValueError("Invalid immutable temporal clock binding.")
        freeze, mature, c_start, c_end, c_mature, final_start, final_end, evaluation = (
            _clock(value, self.clock_format) for value in (
                self.freeze_cutoff, self.freeze_label_cutoff, self.confirmation_start,
                self.confirmation_end, self.confirmation_label_cutoff, self.final_start,
                self.final_end, self.evaluation_cutoff))
        if (self.freeze_label_cutoff != _label_cutoff(self.freeze_cutoff,self.clock_format,self.embargo_days)
                or self.confirmation_label_cutoff != self.final_start
                or not mature <= freeze <= c_start < c_end <= final_start < final_end <= evaluation
                or c_mature != final_start):
            raise ValueError("Temporal maturity cutoffs differ from the registered windows.")

    @classmethod
    def from_plan(cls, plan):
        return cls(clock_format=plan.clock_format, origin_col=plan.origin_col,
            target_on_col=plan.target_on_col,label_available_on_col=plan.label_available_on_col,
            feature_available_on=tuple(sorted(plan.feature_available_on.items())),
            freeze_cutoff=plan.freeze_cutoff,embargo_days=plan.embargo_days,
            freeze_label_cutoff=_label_cutoff(plan.freeze_cutoff,plan.clock_format,plan.embargo_days),
            confirmation_start=plan.confirmation_start,confirmation_end=plan.confirmation_end,
            confirmation_label_cutoff=plan.final_start,final_start=plan.final_start,
            final_end=plan.final_end,evaluation_cutoff=plan.evaluation_cutoff)


@dataclass(frozen=True, repr=False)
class TemporalDevReceipt:
    """Aggregate commitments only, never a membership list or held score."""
    full_development: TemporalPopulation
    plan_sha256: str
    descriptor_sha256: str
    role_evidence_sha256: str
    clock: TemporalClockBinding
    folds: tuple[TemporalFoldReceipt, ...]
    frozen_search: TemporalPopulation
    confirmation: TemporalPopulation
    excluded: TemporalPopulation
    excluded_by_reason: tuple[TemporalExclusionReceipt, ...]
    schema_version: str = _DEV_SCHEMA

    def __post_init__(self):
        for digest in (self.plan_sha256,self.descriptor_sha256,self.role_evidence_sha256):
            _digest(digest)
        populations=(self.full_development,self.frozen_search,self.confirmation,self.excluded)
        if (type(self.schema_version) is not str or self.schema_version != _DEV_SCHEMA
                or type(self.clock) is not TemporalClockBinding
                or any(type(value) is not TemporalPopulation for value in populations)
                or any(value.rows <= 0 for value in populations[:3])
                or self.full_development.rows != self.frozen_search.rows + self.confirmation.rows + self.excluded.rows
                or len({value.csv_sha256 for value in populations}) != len(populations)
                or len({value.membership_sha256 for value in populations}) != len(populations)
                or self.full_development.membership_sha256 != canonical_sha256(list(range(self.full_development.rows)))
                or type(self.folds) is not tuple or not 2 <= len(self.folds) <= _MAX_FOLDS
                or any(type(fold) is not TemporalFoldReceipt for fold in self.folds)
                or tuple(fold.fold_id for fold in self.folds) != tuple(
                    f"fold-{i}" for i in range(1,len(self.folds)+1))
                or type(self.excluded_by_reason) is not tuple
                or any(type(item) is not TemporalExclusionReceipt for item in self.excluded_by_reason)
                or tuple(item.reason for item in self.excluded_by_reason)
                    != tuple(sorted({item.reason for item in self.excluded_by_reason}))
                or sum(item.population.rows for item in self.excluded_by_reason) != self.excluded.rows):
            raise ValueError("Invalid temporal development population receipt.")
        freeze = _clock(self.clock.freeze_cutoff,self.clock.clock_format)
        prior_end = prior_train = None
        for fold in self.folds:
            train, mature, start, end = (_clock(value,self.clock.clock_format) for value in (
                fold.train_cutoff,fold.training_label_cutoff,fold.validation_start,fold.validation_end))
            if (fold.training_label_cutoff != _label_cutoff(
                    fold.train_cutoff,self.clock.clock_format,self.clock.embargo_days)
                    or not mature <= train <= start < end <= freeze
                    or (prior_train is not None and train <= prior_train)
                    or (prior_end is not None and start < prior_end)
                    or fold.training.rows + fold.validation.rows > self.frozen_search.rows):
                raise ValueError("Temporal fold cutoff or population differs from frozen Search.")
            prior_end,prior_train=end,train
        if sum(fold.validation.rows for fold in self.folds) > self.frozen_search.rows:
            raise ValueError("Temporal validation populations exceed frozen Search.")

    @property
    def development_sha256(self):
        return self.full_development.csv_sha256

    @property
    def receipt_sha256(self):
        return canonical_sha256(asdict(self))


def _indices(value, row_count, *, nonempty=True):
    if (type(value) is not tuple or (nonempty and not value)
            or any(type(index) is not int or not 0 <= index < row_count for index in value)
            or tuple(sorted(set(value))) != value):
        raise ValueError("Temporal membership must contain exact ordered unique logical row positions.")
    return set(value)


def _snapshot(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_DATA_BYTES:
        raise ValueError("Require an exact bounded private temporal CSV snapshot.")


def build_temporal_dev_receipt(*, plan, development_csv: bytes, expected_development_sha256: str,
                               expected_plan_sha256: str, descriptor_sha256: str, role_evidence_sha256: str,
                               folds: tuple[TemporalFoldMaterialization,...],
                               frozen_search_csv: bytes, frozen_search_indices: tuple[int,...],
                               confirmation_csv: bytes, confirmation_indices: tuple[int,...],
                               excluded_csv: bytes, excluded_indices: tuple[int,...],
                               excluded_by_reason: dict[str,tuple[int,...]]) -> TemporalDevReceipt:
    """Commit exact kernel-selected memberships and one deterministic CSV projection.

    The plan/window kernel is the only component that determines row
    eligibility and exclusion reasons. Here, validate membership algebra
    and compare every supplied slice to the canonical CRLF projection of
    the original admitted DEV. No original row or membership list goes
    into the receipt. Use verify_temporal_dev_receipt for independent
    rederivation of semantic time eligibility and exclusion categories.
    """
    plan=_checked_plan(plan,expected_plan_sha256)
    _digest(descriptor_sha256)
    _digest(role_evidence_sha256)
    _snapshot(development_csv)
    if _sha(development_csv) != _digest(expected_development_sha256):
        raise ValueError("Admitted temporal development digest differs.")
    row_count=validate_csv_bounds(development_csv,max_header_chars=256)
    if (type(folds) is not tuple or len(folds) != len(plan.search_windows)
            or any(type(fold) is not TemporalFoldMaterialization for fold in folds)
            or tuple(fold.fold_id for fold in folds) != tuple(window.fold_id for window in plan.search_windows)
            or type(excluded_by_reason) is not dict
            or any(type(reason) is not str or reason not in _EXCLUSION_REASONS for reason in excluded_by_reason)):
        raise ValueError("Exact registered fold identities and safe exclusion categories are required.")

    frozen=_indices(frozen_search_indices,row_count)
    confirmed=_indices(confirmation_indices,row_count)
    excluded=_indices(excluded_indices,row_count,nonempty=False)
    if (frozen & confirmed or frozen & excluded or confirmed & excluded
            or frozen | confirmed | excluded != set(range(row_count))):
        raise ValueError("Frozen Search, Confirmation and excluded membership must be disjoint and exhaustive.")

    # Keep only membership sets and hash state; no second full CSV row list.
    populations = [("frozen", frozen_search_indices,frozen_search_csv),
                   ("confirmation",confirmation_indices,confirmation_csv),
                   ("excluded",excluded_indices,excluded_csv)]
    search, used_validation, reason_union = set(),set(),set()
    for ordinal,fold in enumerate(folds):
        train=_indices(fold.training_indices,row_count)
        validation=_indices(fold.validation_indices,row_count)
        if train & validation or used_validation & validation or not (train | validation) <= frozen:
            raise ValueError("Temporal fold membership overlaps or is outside exact frozen Search.")
        search.update(train | validation)
        used_validation.update(validation)
        populations += [(("training",ordinal),fold.training_indices,fold.training_csv),
                        (("validation",ordinal),fold.validation_indices,fold.validation_csv)]
    if search != frozen:
        raise ValueError("Frozen Search must be the exact union of all admitted Search fold populations.")
    for reason,positions in sorted(excluded_by_reason.items()):
        selected=_indices(positions,row_count)
        if reason_union & selected or not selected <= excluded:
            raise ValueError("Temporal exclusion reasons overlap or include non-excluded rows.")
        reason_union.update(selected)
        populations.append((("reason",reason),positions,None))
    if reason_union != excluded:
        raise ValueError("Excluded temporal population must have exact exhaustive reason memberships.")
    for name,_,snapshot in populations:
        if not (type(name) is tuple and name[0]=="reason"):
            _snapshot(snapshot)

    members=[set(positions) for _,positions,_ in populations]
    hashers=[hashlib.sha256() for _ in populations]
    sizes=[0 for _ in populations]
    try:
        with (io.TextIOWrapper(io.BytesIO(development_csv),encoding="utf-8-sig",newline="") as source,
                io.StringIO(newline="") as row_buffer):
            reader=csv.reader(source,strict=True)
            writer=csv.writer(row_buffer,lineterminator="\r\n")
            def encode(row):
                row_buffer.seek(0)
                row_buffer.truncate()
                writer.writerow(row)
                return row_buffer.getvalue().encode("utf-8")
            header=next(reader)
            encoded_header=encode(header)
            for index,hasher in enumerate(hashers):
                hasher.update(encoded_header)
                sizes[index]=len(encoded_header)
            seen=0
            for ordinal,row in enumerate(reader):
                encoded=encode(row)
                for index,positions in enumerate(members):
                    if ordinal in positions:
                        sizes[index]+=len(encoded)
                        if sizes[index] > MAX_DATA_BYTES:
                            raise ValueError("Temporal CSV projection exceeds its bounded size.")
                        hashers[index].update(encoded)
                seen+=1
            if seen != row_count:
                raise ValueError("Temporal logical record framing differs from its preflight.")
    except (csv.Error,UnicodeError):
        raise ValueError("Could not verify exact temporal CSV projections.") from None

    committed={}
    for index,(name,positions,snapshot) in enumerate(populations):
        if sizes[index] > MAX_DATA_BYTES:
            raise ValueError("Temporal CSV projection exceeds its bounded size.")
        if positions:
            validate_shape_bounds(len(positions),len(header),sizes[index])
        digest=hashers[index].hexdigest()
        if snapshot is not None and (_sha(snapshot) != digest or len(snapshot) != sizes[index]):
            raise ValueError("Temporal snapshot differs from the exact registered logical-row projection.")
        committed[name]=TemporalPopulation(len(positions),digest,canonical_sha256(list(positions)))
    clock=TemporalClockBinding.from_plan(plan)
    fold_receipts=tuple(TemporalFoldReceipt(window.fold_id,window.train_cutoff,
        _label_cutoff(window.train_cutoff,plan.clock_format,plan.embargo_days),
        window.validation_start,window.validation_end,committed[("training",ordinal)],
        committed[("validation",ordinal)]) for ordinal,window in enumerate(plan.search_windows))
    reasons=tuple(TemporalExclusionReceipt(reason,committed[("reason",reason)])
                  for reason in sorted(excluded_by_reason))
    return TemporalDevReceipt(TemporalPopulation(row_count,expected_development_sha256,
        canonical_sha256(list(range(row_count)))),plan.plan_sha256,descriptor_sha256,role_evidence_sha256,
        clock,fold_receipts,committed["frozen"],committed["confirmation"],committed["excluded"],reasons)


def verify_temporal_dev_receipt(receipt, *, development_csv, plan, expected_receipt_sha256,
                                expected_development_sha256, expected_plan_sha256,
                                descriptor_sha256, role_evidence_sha256):
    """Recompute the admitted DEV kernel's eligibility and exact memberships.

    No protected source/score access or new authority. Return the freshly
    materialized private DEV snapshots only after an exact receipt match.
    The caller must separately hold the original trusted pins.
    """
    from .declarative_temporal_partition import materialize_temporal_dev_partitions
    if (type(receipt) is not TemporalDevReceipt or receipt.receipt_sha256 != _digest(expected_receipt_sha256)
            or receipt.development_sha256 != _digest(expected_development_sha256)
            or receipt.plan_sha256 != _digest(expected_plan_sha256)
            or receipt.descriptor_sha256 != _digest(descriptor_sha256)
            or receipt.role_evidence_sha256 != _digest(role_evidence_sha256)):
        raise ValueError("Temporal development receipt differs from its independent commitments.")
    observed=materialize_temporal_dev_partitions(development_csv,plan,
        expected_development_sha256=expected_development_sha256,expected_plan_sha256=expected_plan_sha256,
        descriptor_sha256=descriptor_sha256,role_evidence_sha256=role_evidence_sha256)
    if type(observed.receipt) is not TemporalDevReceipt or observed.receipt != receipt:
        raise ValueError("Recomputed temporal membership, cutoff or exclusion receipt differs.")
    return observed


def _json_record(value, expected_type):
    if type(value) is not expected_type:
        raise ValueError("Require an exact typed temporal record.")
    encoded=canonical_json(asdict(value))
    if not 0 < len(encoded) <= _MAX_RECEIPT_BYTES:
        raise ValueError("Temporal commitment exceeds its bounded metadata size.")
    return encoded


def _clock_from_doc(doc):
    if type(doc) is not dict or doc.get("schema_version") != _CLOCK_SCHEMA:
        raise ValueError
    pairs=doc.get("feature_available_on")
    if type(pairs) is not list or any(type(pair) is not list for pair in pairs):
        raise ValueError
    return TemporalClockBinding(**{**doc,"feature_available_on":tuple(tuple(pair) for pair in pairs)})


def temporal_dev_receipt_json(receipt: TemporalDevReceipt) -> bytes:
    return _json_record(receipt,TemporalDevReceipt)


def temporal_dev_receipt_from_json(encoded: bytes) -> TemporalDevReceipt:
    try:
        if type(encoded) is not bytes or not 0 < len(encoded) <= _MAX_RECEIPT_BYTES:
            raise ValueError
        doc=_llm_json.loads(encoded)
        if type(doc) is not dict or doc.get("schema_version") != _DEV_SCHEMA:
            raise ValueError
        doc["clock"]=_clock_from_doc(doc["clock"])
        for name in ("full_development","frozen_search","confirmation","excluded"):
            doc[name]=TemporalPopulation(**doc[name])
        if type(doc["folds"]) is not list or type(doc["excluded_by_reason"]) is not list:
            raise ValueError
        doc["folds"]=tuple(TemporalFoldReceipt(**{**fold,"training":TemporalPopulation(**fold["training"]),
            "validation":TemporalPopulation(**fold["validation"])}) for fold in doc["folds"])
        doc["excluded_by_reason"]=tuple(TemporalExclusionReceipt(**{**item,
            "population":TemporalPopulation(**item["population"])}) for item in doc["excluded_by_reason"])
        value=TemporalDevReceipt(**doc)
        if temporal_dev_receipt_json(value) != encoded:
            raise ValueError
    except (ValueError,TypeError,KeyError,AttributeError,RecursionError,OverflowError,UnicodeError):
        raise ValueError("Invalid or noncanonical temporal development receipt.") from None
    return value


@dataclass(frozen=True, repr=False)
class TemporalFinalSourceBinding:
    """Private commitment to a separately admitted original final source.

    It binds the existing v1 intake receipt verbatim. No v3 source ledger
    is created and neither this type nor its hash grants permission to open
    or evaluate the protected source.
    """
    development_source: ApprovedSource
    development_raw_sha256: str
    development_sha256: str
    dev_receipt_sha256: str
    plan_sha256: str
    descriptor_sha256: str
    role_evidence_sha256: str
    final_receipt: SourceIntakeReceipt
    holdout_alias_digests: tuple[str, ...]
    clock: TemporalClockBinding
    schema_version: str = _FINAL_SCHEMA

    def __post_init__(self):
        for value in (self.development_raw_sha256,self.development_sha256,self.dev_receipt_sha256,
                      self.plan_sha256,self.descriptor_sha256,self.role_evidence_sha256):
            _digest(value)
        if (type(self.schema_version) is not str or self.schema_version != _FINAL_SCHEMA
                or type(self.development_source) is not ApprovedSource
                or type(self.final_receipt) is not SourceIntakeReceipt
                or type(self.final_receipt.source) is not ApprovedSource
                or type(self.clock) is not TemporalClockBinding
                or self.development_source.descriptor_sha256 != self.descriptor_sha256
                or self.final_receipt.source.descriptor_sha256 != self.descriptor_sha256
                or self.development_source.locator == self.final_receipt.source.locator
                or self.development_source.binding_sha256 == self.final_receipt.source.binding_sha256
                or any(type(value) is not str or not re.fullmatch(r"[a-f0-9]{32}",value)
                       for value in (self.final_receipt.store_id,self.final_receipt.attempt_id))
                or type(self.holdout_alias_digests) is not tuple or len(self.holdout_alias_digests) > 100):
            raise ValueError("Require distinct exact approved temporal development and final source identities.")
        identities = (self.development_source,self.final_receipt.source)
        markers=[item.startswith("synthetic:") for source in identities
                 for item in (source.family,source.edition,*source.aliases)]
        if any(markers) and not all(markers):
            raise ValueError("Synthetic and real temporal source identities must not be mixed.")
        receipt=self.final_receipt
        for digest in (receipt.raw_sha256,receipt.normalized_sha256,receipt.custody_artifact_sha256,
                       *self.holdout_alias_digests):
            _digest(digest)
        aliases=set(self.holdout_alias_digests)
        if (len(aliases)!=len(self.holdout_alias_digests)
                or receipt.normalized_sha256 in aliases
                or receipt.custody_artifact_sha256 in aliases | {receipt.raw_sha256,receipt.normalized_sha256}
                or (receipt.raw_sha256!=receipt.normalized_sha256 and receipt.raw_sha256 not in aliases)
                or {self.development_raw_sha256,self.development_sha256} &
                    (aliases | {receipt.raw_sha256,receipt.normalized_sha256,receipt.custody_artifact_sha256})):
            raise ValueError("Temporal final source identity or aliases overlap original development.")
        object.__setattr__(self,"holdout_alias_digests",tuple(sorted(aliases)))

    @property
    def holdout_sha256(self):
        return self.final_receipt.normalized_sha256

    @property
    def final_start(self):
        return self.clock.final_start

    @property
    def final_end(self):
        return self.clock.final_end

    @property
    def evaluation_cutoff(self):
        return self.clock.evaluation_cutoff

    @property
    def binding_sha256(self):
        return canonical_sha256(asdict(self))


def bind_temporal_final_source(dev_receipt, plan, *, expected_dev_receipt_sha256, expected_plan_sha256,
                               development_source, development_raw_sha256, final_receipt,holdout_alias_digests):
    """Create inactive metadata only; original receipts remain unchanged."""
    plan=_checked_plan(plan,expected_plan_sha256)
    if (type(dev_receipt) is not TemporalDevReceipt
            or dev_receipt.receipt_sha256 != _digest(expected_dev_receipt_sha256)
            or dev_receipt.plan_sha256 != plan.plan_sha256
            or dev_receipt.clock != TemporalClockBinding.from_plan(plan)
            or tuple((fold.fold_id,fold.train_cutoff,fold.validation_start,fold.validation_end)
                     for fold in dev_receipt.folds)
                != tuple((window.fold_id,window.train_cutoff,window.validation_start,window.validation_end)
                         for window in plan.search_windows)):
        raise ValueError("Temporal final binding differs from the exact registered development receipt.")
    binding=TemporalFinalSourceBinding(development_source,development_raw_sha256,dev_receipt.development_sha256,
        dev_receipt.receipt_sha256,plan.plan_sha256,dev_receipt.descriptor_sha256,dev_receipt.role_evidence_sha256,
        final_receipt,holdout_alias_digests,dev_receipt.clock)
    # Even a known alternative held digest may not be any admitted DEV
    # population, not just the full normalized DEV. No raw rows are examined.
    development_digests={dev_receipt.development_sha256,development_raw_sha256,
        dev_receipt.frozen_search.csv_sha256,dev_receipt.confirmation.csv_sha256,dev_receipt.excluded.csv_sha256}
    for fold in dev_receipt.folds:
        development_digests.update((fold.training.csv_sha256,fold.validation.csv_sha256))
    development_digests.update(item.population.csv_sha256 for item in dev_receipt.excluded_by_reason)
    if development_digests & (set(binding.holdout_alias_digests) | {final_receipt.raw_sha256,
            final_receipt.normalized_sha256,final_receipt.custody_artifact_sha256}):
        raise ValueError("Temporal final identity overlaps a registered development population.")
    return binding


def verify_temporal_final_source_binding(binding, *, dev_receipt, plan, expected_binding_sha256,
                                        expected_dev_receipt_sha256, expected_plan_sha256,
                                        expected_final_receipt_sha256,
                                        expected_development_source_binding_sha256,
                                        expected_development_raw_sha256,
                                        descriptor_sha256, role_evidence_sha256):
    """Verify exact metadata pins, not an intake or evaluator reservation."""
    if (type(binding) is not TemporalFinalSourceBinding
            or binding.binding_sha256 != _digest(expected_binding_sha256)
            or binding.final_receipt.receipt_sha256 != _digest(expected_final_receipt_sha256)
            or binding.development_source.binding_sha256 != _digest(expected_development_source_binding_sha256)
            or binding.development_raw_sha256 != _digest(expected_development_raw_sha256)
            or binding.descriptor_sha256 != _digest(descriptor_sha256)
            or binding.role_evidence_sha256 != _digest(role_evidence_sha256)):
        raise ValueError("Temporal final source metadata differs from its independent commitments.")
    rebuilt=bind_temporal_final_source(dev_receipt,plan,expected_dev_receipt_sha256=expected_dev_receipt_sha256,
        expected_plan_sha256=expected_plan_sha256,development_source=binding.development_source,
        development_raw_sha256=binding.development_raw_sha256,final_receipt=binding.final_receipt,
        holdout_alias_digests=binding.holdout_alias_digests)
    if rebuilt!=binding:
        raise ValueError("Temporal final source binding differs from the registered plan and DEV receipt.")
    return binding.binding_sha256


def temporal_final_source_binding_json(binding: TemporalFinalSourceBinding) -> bytes:
    return _json_record(binding,TemporalFinalSourceBinding)


def temporal_final_source_binding_from_json(encoded: bytes) -> TemporalFinalSourceBinding:
    def source_from_doc(doc):
        if type(doc) is not dict or type(doc.get("aliases")) is not list:
            raise ValueError
        return ApprovedSource(**{**doc,"aliases":tuple(doc["aliases"])})
    try:
        if type(encoded) is not bytes or not 0 < len(encoded) <= _MAX_RECEIPT_BYTES:
            raise ValueError
        doc=_llm_json.loads(encoded)
        if type(doc) is not dict or doc.get("schema_version") != _FINAL_SCHEMA:
            raise ValueError
        doc["development_source"]=source_from_doc(doc["development_source"])
        final=doc["final_receipt"]
        if type(final) is not dict or type(doc["holdout_alias_digests"]) is not list:
            raise ValueError
        doc["final_receipt"]=SourceIntakeReceipt(**{**final,"source":source_from_doc(final["source"])})
        doc["holdout_alias_digests"]=tuple(doc["holdout_alias_digests"])
        doc["clock"]=_clock_from_doc(doc["clock"])
        value=TemporalFinalSourceBinding(**doc)
        if temporal_final_source_binding_json(value)!=encoded:
            raise ValueError
    except (ValueError,TypeError,KeyError,AttributeError,RecursionError,OverflowError,UnicodeError):
        raise ValueError("Invalid or noncanonical temporal final source binding.") from None
    return value


def temporal_known_source_keys(binding: TemporalFinalSourceBinding, *, dev_receipt: TemporalDevReceipt) -> frozenset[str]:
    """Metadata identity set for a future registry; not a freshness verdict.

    Reuse the same master intake/evaluation ledger and known source lineage
    checks in a future versioned authority. No new table, store, reservation,
    family alias or count is generated here. Unknown provenance cannot be
    established from exact digests alone.
    """
    if (type(binding) is not TemporalFinalSourceBinding or type(dev_receipt) is not TemporalDevReceipt
            or dev_receipt.receipt_sha256 != binding.dev_receipt_sha256
            or dev_receipt.development_sha256 != binding.development_sha256
            or dev_receipt.plan_sha256 != binding.plan_sha256):
        raise ValueError("Require exact temporal source metadata.")
    keys=binding.development_source._keys() | binding.final_receipt.source._keys()
    keys.update("content:"+digest for digest in (binding.development_raw_sha256,binding.development_sha256,
        binding.final_receipt.raw_sha256,binding.holdout_sha256,*binding.holdout_alias_digests))
    # Known nonempty derived DEV slices are also lineage evidence. A
    # header-only excluded population is a schema, not a new data identity.
    derived=[dev_receipt.frozen_search,dev_receipt.confirmation,dev_receipt.excluded]
    for fold in dev_receipt.folds:
        derived.extend((fold.training,fold.validation))
    derived.extend(item.population for item in dev_receipt.excluded_by_reason)
    keys.update("content:"+p.csv_sha256 for p in derived if p.rows>0)
    return frozenset(keys)
