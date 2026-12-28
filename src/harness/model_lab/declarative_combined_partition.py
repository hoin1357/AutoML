"""Evaluator-only mechanical derivation of a combined static source.

The approved plan is chosen before source-body access. This helper does not
retrieve a source, reserve authority, choose a plan, score anything, or return
a role/UI payload. A trusted caller must independently establish the exact
approved descriptor, plan and role-evidence pins, consume the one-use source
reservation, and commit the resulting derivation and sealed Holdout before
releasing DEV. Never expose this result object to a research role.
"""
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import re

from harness.contracts.common import canonical_json, canonical_sha256
from harness.source_intake_reservation import CombinedDerivation
from .declarative_combined_plan import CombinedOuterSplitPlan
from .declarative_limits import MAX_DATA_BYTES, validate_csv_bounds


# Technical lower bounds, not a choice of inner split or research method:
# the existing DEV path requires 20 training, five Search validation, and
# five Confirmation rows. Further inner-fold/class/group feasibility must
# be validated by the app for the exact later LLM decision.
MIN_DEVELOPMENT_ROWS = 30
MIN_HOLDOUT_ROWS = 5
_SCHEMA = "combined-outer-unit-rank.v1"


class CombinedPartitionRejected(ValueError):
    """Mechanical rejection at its originating check; never report values."""
    def __init__(self, category, message):
        self.category = category
        super().__init__(message)


@dataclass(frozen=True, repr=False)
class CombinedStaticPartitions:
    """Private evaluator handoff. Both snapshots contain labels."""
    development_csv: bytes
    holdout_csv: bytes
    derivation: CombinedDerivation
    full_units: int
    development_units: int
    holdout_units: int


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Require exact approved combined partition digests.")
    return value


def _sha(data):
    return sha256(data).hexdigest()


def _columns(header, names):
    if not set(names) <= set(header):
        raise CombinedPartitionRejected("schema", "Registered combined partition columns are absent from the normalized source.")
    return tuple(header.index(name) for name in names)


def _key(row, positions):
    values = [row[i] for i in positions]
    if any(not value.strip() for value in values):
        raise CombinedPartitionRejected("identity", "Registered combined partition keys must be complete and nonblank.")
    # No case folding, type inference, padding removal, or concatenation
    # ambiguity: the approved physical fields retain exact lexical identity.
    return canonical_json(values)


def _rank_prefix(plan, source_binding_sha256):
    # The binding commits to the reviewed descriptor, NOT the body or labels.
    # Logical position and explicit physical group keys use disjoint domains.
    return canonical_json({"schema_version": _SCHEMA, "strategy": plan.strategy,
                           "source_binding_sha256": source_binding_sha256, "seed": plan.seed}) + b"\0"


def _holdout_membership(units, count, *, numerator, denominator, prefix):
    # Exact integer floor of the explicitly selected fraction of units.
    # Unit ties have an exact lexical key/ordinal tie-break; never adjust the
    # split in response to a target distribution, duplicate, or row minimum.
    unique = sorted(set(units), key=lambda unit: (
        sha256(prefix + (canonical_json(unit) if type(unit) is int else unit)).digest(), unit))
    held_count = len(unique) * numerator // denominator
    if not 0 < held_count < len(unique):
        raise CombinedPartitionRejected("shape", "The exact combined partition fraction leaves an empty unit set.")
    held = set(unique[:held_count])
    held_indices = tuple(index for index, unit in enumerate(units) if unit in held)
    development_indices = tuple(index for index, unit in enumerate(units) if unit not in held)
    if len(development_indices) + len(held_indices) != count:
        raise ValueError("Combined partition membership is not exhaustive.")
    if len(development_indices) < MIN_DEVELOPMENT_ROWS or len(held_indices) < MIN_HOLDOUT_ROWS:
        raise CombinedPartitionRejected("shape", "The exact combined partition does not meet technical row minima.")
    return development_indices, held_indices, len(unique), held_count


def _materialize(raw, held_indices):
    """Serialize both exact logical populations in original source order.

    Use the Studio UTF-8 CSV writer's canonical CRLF record terminator, no
    synthetic row-ID column, no label stripping or feature edits.
    """
    held = set(held_indices)
    with (io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as source,
          io.BytesIO() as dev_buf, io.BytesIO() as hold_buf):
        with (io.TextIOWrapper(dev_buf, encoding="utf-8", newline="") as development,
              io.TextIOWrapper(hold_buf, encoding="utf-8", newline="") as holdout):
            reader = csv.reader(source, strict=True)
            writers = (csv.writer(development, lineterminator="\r\n"),
                       csv.writer(holdout, lineterminator="\r\n"))
            header = next(reader)
            for writer in writers:
                writer.writerow(header)
            for ordinal, row in enumerate(reader):
                writers[ordinal in held].writerow(row)
            development.flush()
            holdout.flush()
            return dev_buf.getvalue(), hold_buf.getvalue()


def derive_combined_static_partitions(normalized_csv: bytes, plan: CombinedOuterSplitPlan, *,
                                      expected_source_sha256: str, expected_plan_sha256: str,
                                      source_binding_sha256: str,
                                      role_evidence_sha256: str) -> CombinedStaticPartitions:
    """Materialize the exact pre-body static plan with private hash commitments.

    Membership is label-independent. Position mode selects physical logical
    record positions (zero-based after the header), not observation identities.
    Group mode selects exact documented group tuples; the fraction is of
    distinct groups, which can differ from the resulting row fraction.
    The full source must already be normalized under its approved contract.
    Exact full records may repeat on one side, but cannot cross this boundary;
    crossing causes a failure, not automatic grouping, dropping or re-splitting.
    """
    expected_source = _digest(expected_source_sha256)
    expected_plan = _digest(expected_plan_sha256)
    binding = _digest(source_binding_sha256)
    role_evidence = _digest(role_evidence_sha256)
    if type(plan) is not CombinedOuterSplitPlan:
        raise ValueError("Require an explicit approved combined outer partition plan.")
    try:
        # A DTO may contain a mutable list even if the host pinned an earlier
        # copy; revalidate and require its actual canonical digest.
        plan = CombinedOuterSplitPlan.model_validate(plan.model_dump(mode="json"))
    except (ValueError, TypeError):
        raise ValueError("Invalid approved combined outer partition plan.") from None
    if plan.plan_sha256 != expected_plan:
        raise ValueError("Combined partition plan differs from its approved identity.")
    if type(normalized_csv) is not bytes or not 0 < len(normalized_csv) <= MAX_DATA_BYTES:
        raise ValueError("Require bounded immutable normalized combined CSV bytes.")
    if _sha(normalized_csv) != expected_source:
        raise ValueError("Combined source differs from its admitted normalized identity.")
    # Validate input dimensions/bytes before any full-body parse or allocation.
    # Match Studio's exact header restrictions; never trim or rename a column.
    count = validate_csv_bounds(normalized_csv, max_header_chars=256)
    if count < MIN_DEVELOPMENT_ROWS + MIN_HOLDOUT_ROWS:
        raise CombinedPartitionRejected("shape", "Combined source does not meet technical row minima.")

    try:
        units = []
        fingerprints = []
        grain_keys = set()
        group_keys = {}
        with io.TextIOWrapper(io.BytesIO(normalized_csv), encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader)
            if any(name != name.strip() or any(c in name for c in "\x00\r\n") for name in header):
                raise CombinedPartitionRejected("schema", "Combined source header would change in Studio; normalize before admission.")
            _columns(header, (plan.target_col,))
            grain_positions = _columns(header, plan.grain_columns)
            group_positions = _columns(header, plan.group_cols)
            for ordinal, row in enumerate(reader):
                if not any(value.strip() for value in row) or any("\x00" in value for value in row):
                    raise CombinedPartitionRejected("schema", "Combined source includes a row that Studio cannot preserve.")
                if grain_positions:
                    grain_digest = sha256(_key(row, grain_positions)).digest()
                    if grain_digest in grain_keys:
                        raise CombinedPartitionRejected("identity", "Registered observation-grain key is not unique.")
                    grain_keys.add(grain_digest)
                if plan.strategy == "group_hash":
                    group = _key(row, group_positions)
                    # Intern compact serialized key values, not the full rows.
                    units.append(group_keys.setdefault(group, group))
                elif plan.strategy == "position_hash":
                    units.append(ordinal)
                else:
                    raise ValueError("Unsupported combined partition strategy.")
                fingerprints.append(sha256(canonical_json(row)).digest())
        if len(units) != count:
            raise CombinedPartitionRejected("shape", "Combined source record count differs from its validated shape.")
        dev_ids, hold_ids, full_units, hold_units = _holdout_membership(
            units, count, numerator=plan.fraction_numerator, denominator=plan.fraction_denominator,
            prefix=_rank_prefix(plan, binding))
        # Reject exact copies across the proposed split. This is deliberately
        # a fail-closed equality check using cryptographic full-row digests;
        # never find a new assignment in which this check would pass.
        if {fingerprints[i] for i in dev_ids} & {fingerprints[i] for i in hold_ids}:
            raise CombinedPartitionRejected("overlap", "Exact source records cross the proposed combined partition.")
        development, holdout = _materialize(normalized_csv, hold_ids)
        # CRLF output can be slightly larger than normalized LF source bytes.
        # Enforce the shared technical limits independently on both artifacts.
        if (validate_csv_bounds(development, max_header_chars=256) != len(dev_ids)
                or validate_csv_bounds(holdout, max_header_chars=256) != len(hold_ids)):
            raise CombinedPartitionRejected("shape", "Combined partition serialization changed the registered record population.")
        derivation = CombinedDerivation(
            full_normalized_sha256=expected_source,
            development_sha256=_sha(development), holdout_sha256=_sha(holdout),
            full_rows=count, development_rows=len(dev_ids), holdout_rows=len(hold_ids),
            development_membership_sha256=canonical_sha256(list(dev_ids)),
            holdout_membership_sha256=canonical_sha256(list(hold_ids)),
            plan_sha256=expected_plan, role_evidence_sha256=role_evidence)
        return CombinedStaticPartitions(development, holdout, derivation, full_units,
                                        full_units - hold_units, hold_units)
    except (csv.Error, UnicodeError):
        # Do not disclose raw parser text, record examples or group values.
        raise CombinedPartitionRejected("schema", "Combined partition CSV validation failed.") from None
