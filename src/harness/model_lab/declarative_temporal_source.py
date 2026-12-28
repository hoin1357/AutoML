"""Inactive publisher-separated temporal source boundary checks.

Pure metadata and judge-side byte validation only. No source retrieval, path
or ledger access, model fit, receipt creation for an evaluation, or score.
Before any real acquisition a trusted host must independently authenticate
the publisher documentation, original source/role approval and store pins.
At final, only the isolated judge may supply held bytes, and only after its
own successful durable one-use reservation and verified sealed v1 intake
receipt. This module does not manufacture that reservation or verify an OS
boundary. Never expose this function or its private inputs to research roles.

A declared origin coverage is a half-open population window, not evidence that
every day/time in the window is populated. We check exact window membership
and any independently documented row count, never invent a calendar density.
Full DEV can contain excluded late observations: only the exact bound frozen
Search and Confirmation memberships must meet their own maturity boundaries.
No re-splitting against final rows, refit, rolling label use, or held row-level
diagnostic is performed here.
"""
from dataclasses import asdict, dataclass
from datetime import timedelta
import csv
import hashlib
import io
import re

from harness.contracts.common import canonical_json, canonical_sha256
from harness.source_intake_reservation import ApprovedSource, SourceIntakeReceipt

from .declarative_limits import MAX_DATA_BYTES, validate_csv_bounds
from .declarative_source_intake import NormalizationPlan, normalization_plan_document


_CODES = frozenset({
    "temporal_source_metadata_invalid", "temporal_source_binding_mismatch",
    "temporal_source_schema_invalid", "temporal_source_clock_invalid",
    "temporal_source_clock_order_invalid", "temporal_source_feature_unavailable",
    "temporal_source_numeric_invalid",
    "temporal_source_development_boundary", "temporal_source_frozen_maturity",
    "temporal_source_confirmation_maturity", "temporal_source_final_boundary",
    "temporal_source_final_maturity", "temporal_source_identity_invalid",
    "temporal_source_population_overlap", "temporal_source_membership_mismatch",
})


class TemporalSourceGateRejected(ValueError):
    """Fixed technical code only, never a row, label, identifier or count."""
    def __init__(self, code):
        self.code = code if type(code) is str and code in _CODES else "temporal_source_metadata_invalid"
        super().__init__(self.code)


def _reject(code):
    raise TemporalSourceGateRejected(code) from None


def _digest(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, repr=False)
class TemporalSourceMetadata:
    """Private pre-body source/normalization/clock-plan commitment.

    The existing ApprovedSource and NormalizationPlan remain unchanged and
    no v1 SourceIntakeReceipt is replaced. This record binds both distinct
    documented publisher partitions to the same approved descriptor/plan.
    It is not an acquisition or final evaluation permit.
    """
    development_source: ApprovedSource
    final_source: ApprovedSource
    development_normalization: NormalizationPlan
    final_normalization: NormalizationPlan
    descriptor_sha256: str
    plan_sha256: str

    def document(self):
        doc=asdict(self)
        doc["development_normalization"]=normalization_plan_document(self.development_normalization)
        doc["final_normalization"]=normalization_plan_document(self.final_normalization)
        return doc

    @property
    def metadata_sha256(self):
        return canonical_sha256({"schema_version":"temporal-separated-source-metadata.v1", **self.document()})


def validate_temporal_source_metadata(descriptor, plan, *, development_source, final_source,
        development_normalization, final_normalization, expected_descriptor_sha256,
        expected_plan_sha256, expected_development_source_binding_sha256,
        expected_final_source_binding_sha256) -> TemporalSourceMetadata:
    """Pre-body verification against independently pinned documentary metadata.

    Each approved source locator must differ, while common family/edition
    lineage is allowed and may be essential for deduplication. Both schemas
    and normalization columns are exact, no inference from row samples. The
    temporal plan validator checks the documented calendar, observation
    grain, three label/origin clocks and ex-ante input availability.
    """
    from .declarative_temporal_plan import (
        TemporalPublisherDescriptor, TemporalFinalSplitPlan, validate_temporal_plan_against_descriptor,
    )

    try:
        if (type(descriptor) is not TemporalPublisherDescriptor or type(plan) is not TemporalFinalSplitPlan
                or type(development_source) is not ApprovedSource or type(final_source) is not ApprovedSource
                or type(development_normalization) is not NormalizationPlan
                or type(final_normalization) is not NormalizationPlan
                or any(not _digest(pin) for pin in (
                    expected_descriptor_sha256, expected_plan_sha256,
                    expected_development_source_binding_sha256, expected_final_source_binding_sha256))):
            _reject("temporal_source_metadata_invalid")
        descriptor = TemporalPublisherDescriptor.model_validate(descriptor.model_dump(mode="json"))
        plan = TemporalFinalSplitPlan.model_validate(plan.model_dump(mode="json"))
        validate_temporal_plan_against_descriptor(plan, descriptor)
        if (descriptor.descriptor_sha256 != expected_descriptor_sha256
                or plan.plan_sha256 != expected_plan_sha256
                or development_source.binding_sha256 != expected_development_source_binding_sha256
                or final_source.binding_sha256 != expected_final_source_binding_sha256
                or development_source.binding_sha256 == final_source.binding_sha256
                or development_source.locator == final_source.locator):
            _reject("temporal_source_binding_mismatch")
        names = tuple(col.name for col in descriptor.columns)
        markers = [value.startswith("synthetic:") for source in (development_source, final_source)
                   for value in (source.family, source.edition, *source.aliases)]
        if any(markers) and not all(markers):
            _reject("temporal_source_binding_mismatch")
        for source, normalizer in ((development_source,development_normalization), (final_source,final_normalization)):
            if (source.descriptor_sha256 != descriptor.descriptor_sha256
                    or source.normalization_sha256 != normalizer.digest
                    or normalizer.columns != names
                    # The opt-in all-numeric format cannot represent the
                    # required documentary ISO-day or UTC timestamp fields.
                    or normalizer.format == "csv_headerless_numeric_trim_ascii"):
                _reject("temporal_source_binding_mismatch")
        return TemporalSourceMetadata(development_source, final_source, development_normalization,
                                      final_normalization, expected_descriptor_sha256, expected_plan_sha256)
    except TemporalSourceGateRejected:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, UnicodeError, RecursionError):
        _reject("temporal_source_metadata_invalid")


def _clock(value, clock_format):
    from .declarative_temporal_plan import parse_temporal_clock
    try:
        return parse_temporal_clock(value, clock_format)
    except (ValueError, TypeError, OverflowError):
        _reject("temporal_source_clock_invalid")


def _parse_population(raw, descriptor, plan, *, population, expected_rows=None, check_numeric=True):
    """Private bounded scan of exact lexical fields and documented clocks."""
    try:
        if (type(raw) is not bytes or not 0 < len(raw) <= MAX_DATA_BYTES):
            _reject("temporal_source_schema_invalid")
        observed_rows = validate_csv_bounds(raw, max_header_chars=256)
        if expected_rows is not None and observed_rows != expected_rows:
            _reject("temporal_source_schema_invalid")
    except TemporalSourceGateRejected:
        raise
    except (ValueError, TypeError, UnicodeError, csv.Error):
        _reject("temporal_source_schema_invalid")

    clock_format = plan.clock_format
    final_start, final_end = (_clock(getattr(plan,name),clock_format) for name in ("final_start","final_end"))
    freeze = _clock(plan.freeze_cutoff,clock_format)
    frozen_maturity = freeze - timedelta(days=plan.embargo_days)
    confirmation_start, confirmation_end = (_clock(getattr(plan,name),clock_format)
                                             for name in ("confirmation_start","confirmation_end"))
    evaluation_cutoff = _clock(plan.evaluation_cutoff,clock_format)
    development_coverage = descriptor.development_origin_coverage
    dev_start, dev_end = (_clock(getattr(development_coverage,name),clock_format) for name in ("start","end"))
    unique_origin = descriptor.documented_row_grain.kind == "one_observation_per_origin"
    identities, origins = set(), set()
    try:
        with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = next(rows, [])
            if header != [column.name for column in descriptor.columns]:
                _reject("temporal_source_schema_invalid")
            origin_pos = header.index(plan.origin_col)
            target_on_pos = header.index(plan.target_on_col)
            publication_pos = header.index(plan.label_available_on_col)
            feature_clocks = tuple({header.index(name) for name in plan.feature_available_on.values()})
            numeric_cols = tuple(header.index(name) for name in (*plan.feature_cols, plan.target_col))
            grain = tuple(header.index(name) for name in plan.grain_columns)
            for row in rows:
                origin = _clock(row[origin_pos],clock_format)
                settlement = _clock(row[target_on_pos],clock_format)
                publication = _clock(row[publication_pos],clock_format)
                if not origin <= settlement <= publication:
                    _reject("temporal_source_clock_order_invalid")
                # Excluded DEV rows never enter research, frozen fit or
                # scoring. Do not inspect their feature clocks/values. The
                # private frozen/C/held populations are checked separately.
                if population != "development":
                    if any(_clock(row[pos],clock_format) > origin for pos in feature_clocks):
                        _reject("temporal_source_feature_unavailable")
                    if check_numeric:
                        from .declarative_temporal_partition import parse_temporal_numeric
                        try:
                            for pos in numeric_cols:
                                parse_temporal_numeric(row[pos])
                        except ValueError:
                            _reject("temporal_source_numeric_invalid")
                # Every full DEV row is pre-final, regardless of whether
                # its labels were eligible for frozen Search or Confirmation.
                if population == "holdout":
                    if not final_start <= origin < final_end:
                        _reject("temporal_source_final_boundary")
                    if settlement >= evaluation_cutoff or publication >= evaluation_cutoff:
                        _reject("temporal_source_final_maturity")
                else:
                    if not dev_start <= origin < dev_end or not origin < final_start:
                        _reject("temporal_source_development_boundary")
                    if population == "frozen":
                        if not origin < freeze or settlement >= frozen_maturity or publication >= frozen_maturity:
                            _reject("temporal_source_frozen_maturity")
                    elif population == "confirmation":
                        if not confirmation_start <= origin < confirmation_end:
                            _reject("temporal_source_membership_mismatch")
                        if settlement >= final_start or publication >= final_start:
                            _reject("temporal_source_confirmation_maturity")
                    elif population != "development":
                        _reject("temporal_source_metadata_invalid")
                if unique_origin and origin in origins:
                    _reject("temporal_source_identity_invalid")
                origins.add(origin)
                if grain:
                    key = tuple(row[pos] for pos in grain)
                    # Keep exactly registered lexical identities. Reject
                    # ambiguous padding/missing keys instead of repairing
                    # them or substituting the local source row number.
                    if any(not item.strip() or item != item.strip() or "\x00" in item for item in key):
                        _reject("temporal_source_identity_invalid")
                    digest = hashlib.sha256(canonical_json(key)).digest()
                    if digest in identities:
                        _reject("temporal_source_identity_invalid")
                    identities.add(digest)
    except TemporalSourceGateRejected:
        raise
    except (ValueError, TypeError, UnicodeError, csv.Error, KeyError, IndexError, OverflowError):
        _reject("temporal_source_schema_invalid")
    # These private sets exist only for the immediate judge's overlap check.
    # No returned/public API includes them, counts or observation examples.
    return origins, identities


def _checked_metadata(descriptor, plan, metadata, expected_metadata_sha256):
    try:
        if (type(metadata) is not TemporalSourceMetadata or not _digest(expected_metadata_sha256)
                or metadata.metadata_sha256 != expected_metadata_sha256):
            _reject("temporal_source_binding_mismatch")
        checked = validate_temporal_source_metadata(descriptor, plan,
            development_source=metadata.development_source, final_source=metadata.final_source,
            development_normalization=metadata.development_normalization,
            final_normalization=metadata.final_normalization,
            expected_descriptor_sha256=metadata.descriptor_sha256, expected_plan_sha256=metadata.plan_sha256,
            expected_development_source_binding_sha256=metadata.development_source.binding_sha256,
            expected_final_source_binding_sha256=metadata.final_source.binding_sha256)
        if checked != metadata:
            _reject("temporal_source_binding_mismatch")
    except TemporalSourceGateRejected:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, UnicodeError, RecursionError):
        _reject("temporal_source_binding_mismatch")


def _verified_dev_parts(development_csv, plan, metadata, dev_receipt, expected_dev_receipt_sha256):
    from .declarative_temporal_receipt import TemporalDevReceipt, verify_temporal_dev_receipt
    try:
        if (type(dev_receipt) is not TemporalDevReceipt or not _digest(expected_dev_receipt_sha256)
                or dev_receipt.receipt_sha256 != expected_dev_receipt_sha256
                or dev_receipt.plan_sha256 != metadata.plan_sha256
                or dev_receipt.descriptor_sha256 != metadata.descriptor_sha256
                or type(development_csv) is not bytes or not 0 < len(development_csv) <= MAX_DATA_BYTES
                or _sha(development_csv) != dev_receipt.development_sha256):
            _reject("temporal_source_membership_mismatch")
        parts = verify_temporal_dev_receipt(dev_receipt, development_csv=development_csv, plan=plan,
            expected_receipt_sha256=expected_dev_receipt_sha256,
            expected_development_sha256=dev_receipt.development_sha256,
            expected_plan_sha256=metadata.plan_sha256, descriptor_sha256=metadata.descriptor_sha256,
            role_evidence_sha256=dev_receipt.role_evidence_sha256)
        if parts.receipt != dev_receipt:
            _reject("temporal_source_membership_mismatch")
        return parts
    except TemporalSourceGateRejected:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, UnicodeError, RecursionError):
        _reject("temporal_source_membership_mismatch")


def validate_temporal_development_body(development_csv, plan, descriptor, metadata, dev_receipt, *,
                                      expected_metadata_sha256, expected_dev_receipt_sha256) -> None:
    """Private DEV-only preflight; no held input or Confirmation label inspection.

    Use after deterministic DEV materialization, before releasing Search to
    research. Catch documentary origin/identity violations, exact membership
    mismatch and admitted feature-clock errors before a final attempt exists.
    Confirmation remains private and its numeric values are not checked here.
    """
    _checked_metadata(descriptor, plan, metadata, expected_metadata_sha256)
    parts = _verified_dev_parts(development_csv, plan, metadata, dev_receipt, expected_dev_receipt_sha256)
    _parse_population(development_csv, descriptor, plan, population="development",
        expected_rows=metadata.development_normalization.expected_rows)
    _parse_population(parts.frozen_search_csv, descriptor, plan, population="frozen",
        expected_rows=dev_receipt.frozen_search.rows)
    _parse_population(parts.confirmation_csv, descriptor, plan, population="confirmation",
        expected_rows=dev_receipt.confirmation.rows, check_numeric=False)
    return None


def validate_temporal_final_body(development_csv, holdout_csv, plan, descriptor, metadata, dev_receipt,
        final_binding, *, expected_metadata_sha256, expected_dev_receipt_sha256,
        expected_final_binding_sha256) -> None:
    """Pure judge-only final boundary gate; call *after* actual final reservation.

    The future evaluator first verifies the original v1 held-source ledger
    receipt, frozen model/claim, and its own committed one-use attempt before
    opening the exact held bytes. Here, independently verify the same
    deterministic DEV memberships and source identities; never choose a new
    split or expose final clock/label/row statistics. A valid result returns
    None, not a score, prediction or permission. Any failure is one fixed
    technical reason; the future judge must close the spent final attempt.
    """
    from .declarative_temporal_receipt import TemporalDevReceipt, TemporalFinalSourceBinding, bind_temporal_final_source
    try:
        if (type(metadata) is not TemporalSourceMetadata or type(dev_receipt) is not TemporalDevReceipt
                or type(final_binding) is not TemporalFinalSourceBinding
                or type(final_binding.final_receipt) is not SourceIntakeReceipt
                or any(not _digest(pin) for pin in (expected_metadata_sha256, expected_dev_receipt_sha256,
                                                   expected_final_binding_sha256))
                or metadata.metadata_sha256 != expected_metadata_sha256
                or dev_receipt.receipt_sha256 != expected_dev_receipt_sha256
                or final_binding.binding_sha256 != expected_final_binding_sha256):
            _reject("temporal_source_binding_mismatch")
        _checked_metadata(descriptor, plan, metadata, expected_metadata_sha256)
        if (final_binding.development_source != metadata.development_source
                or final_binding.final_receipt.source != metadata.final_source
                or final_binding.plan_sha256 != metadata.plan_sha256
                or final_binding.descriptor_sha256 != metadata.descriptor_sha256
                or (metadata.development_normalization.expected_raw_sha256 is not None
                    and final_binding.development_raw_sha256 != metadata.development_normalization.expected_raw_sha256)
                or (metadata.final_normalization.expected_raw_sha256 is not None
                    and final_binding.final_receipt.raw_sha256 != metadata.final_normalization.expected_raw_sha256)):
            _reject("temporal_source_binding_mismatch")
        reconstructed = bind_temporal_final_source(dev_receipt, plan,
            expected_dev_receipt_sha256=expected_dev_receipt_sha256, expected_plan_sha256=metadata.plan_sha256,
            development_source=metadata.development_source, development_raw_sha256=final_binding.development_raw_sha256,
            final_receipt=final_binding.final_receipt, holdout_alias_digests=final_binding.holdout_alias_digests)
        if reconstructed != final_binding:
            _reject("temporal_source_binding_mismatch")
        if (type(development_csv) is not bytes or type(holdout_csv) is not bytes
                or not 0 < len(development_csv) <= MAX_DATA_BYTES or not 0 < len(holdout_csv) <= MAX_DATA_BYTES
                or _sha(development_csv) != final_binding.development_sha256
                or _sha(holdout_csv) != final_binding.holdout_sha256):
            _reject("temporal_source_binding_mismatch")
    except TemporalSourceGateRejected:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, UnicodeError, RecursionError):
        _reject("temporal_source_binding_mismatch")

    # Re-materialize only the already admitted DEV to verify exact registered
    # membership digests and byte identities. No final source values enter this
    # deterministic verification or any preparation for training.
    parts = _verified_dev_parts(development_csv, plan, metadata, dev_receipt, expected_dev_receipt_sha256)

    dev_origins, dev_ids = _parse_population(development_csv, descriptor, plan, population="development",
        expected_rows=metadata.development_normalization.expected_rows)
    _parse_population(parts.frozen_search_csv, descriptor, plan, population="frozen",
        expected_rows=dev_receipt.frozen_search.rows)
    _parse_population(parts.confirmation_csv, descriptor, plan, population="confirmation",
        expected_rows=dev_receipt.confirmation.rows)
    held_origins, held_ids = _parse_population(holdout_csv, descriptor, plan, population="holdout",
        expected_rows=metadata.final_normalization.expected_rows)
    if dev_origins & held_origins or dev_ids & held_ids:
        _reject("temporal_source_population_overlap")
    return None
