"""Private evaluator primitive for a pre-approved exact-predictor-tuple split.

This opt-in path takes already admitted, normalized CSV bytes. Its caller must
authenticate every pre-body pin, own the one-use authority and keep both the
labeled snapshots and the membership sidecar sealed. A content hash is not
authorization. Nothing here fetches, chooses, retries, writes, or scores.
"""
import csv
from dataclasses import dataclass, fields
from hashlib import sha256
import io
import re

from harness.contracts.common import canonical_json, canonical_sha256
from .declarative_combined_partition import MIN_DEVELOPMENT_ROWS, MIN_HOLDOUT_ROWS, _materialize
from .declarative_combined_plan import CombinedPublisherDescriptor
from .declarative_equivalence_plan import validate_equivalence_plan
from .declarative_limits import MAX_DATA_BYTES, MAX_ROWS, validate_csv_bounds


_DOMAINS = frozenset(("outer_holdout", "inner_confirmation", "search_folds"))
_HASH = re.compile(r"[a-f0-9]{64}")
_SCOPE = "unseen_full_predictor_tuples_only"
_POLICY = "retain_all_rows"
_RECEIPT = "equivalence-outer-derivation.v1"
_SIDECAR = "equivalence-outer-membership.v1"


def _digest(value):
    if type(value) is not str or _HASH.fullmatch(value) is None:
        raise ValueError("Expected an exact evaluator commitment.")
    return value


def _wire(obj):
    return {field.name: getattr(obj, field.name) for field in fields(obj)}


@dataclass(frozen=True, repr=False)
class EquivalenceSidecar:
    """Evaluator only. Positions refer to logical records, zero-based after header."""
    development_ordinals: tuple[int, ...]
    holdout_ordinals: tuple[int, ...]
    development_group_ids: tuple[str, ...]
    holdout_group_ids: tuple[str, ...]
    schema_version: str = _SIDECAR

    @property
    def sidecar_sha256(self):
        return canonical_sha256(_wire(self))


@dataclass(frozen=True, repr=False)
class EquivalenceDerivation:
    """A separate versioned receipt; never re-used as a legacy CombinedDerivation."""
    source_binding_sha256: str
    descriptor_sha256: str
    plan_sha256: str
    role_evidence_sha256: str
    full_normalized_sha256: str
    development_sha256: str
    holdout_sha256: str
    full_rows: int
    development_rows: int
    holdout_rows: int
    full_units: int
    development_units: int
    holdout_units: int
    sidecar_sha256: str
    development_membership_sha256: str
    holdout_membership_sha256: str
    scope: str = _SCOPE
    conflict_policy: str = _POLICY
    schema_version: str = _RECEIPT

    @property
    def derivation_sha256(self):
        return canonical_sha256(_wire(self))


@dataclass(frozen=True, repr=False)
class EquivalencePartitions:
    """Evaluator only. Both byte strings contain labels; group IDs are also private."""
    development_csv: bytes
    holdout_csv: bytes
    derivation: EquivalenceDerivation
    sidecar: EquivalenceSidecar


def rank_equivalence_ids(group_ids, *, source_binding_sha256, seed, domain):
    """Order distinct opaque group IDs without body, ordinal, multiplicity or labels."""
    _digest(source_binding_sha256)
    if (type(domain) is not str or domain not in _DOMAINS
            or type(seed) is not int or not 0 <= seed < 2**32
            or type(group_ids) not in (list, tuple, frozenset, set)
            or not 0 < len(group_ids) <= MAX_ROWS):
        raise ValueError("Invalid equivalence unit ranking parameters.")
    unique = {_digest(unit) for unit in group_ids}
    prefix = canonical_json({"schema_version": "equivalence-unit-rank.v1", "domain": domain,
                             "source_binding_sha256": source_binding_sha256, "seed": seed}) + b"\0"
    return tuple(sorted(unique, key=lambda unit: (sha256(prefix + bytes.fromhex(unit)).digest(), unit)))


def verify_equivalence_membership(derivation, sidecar, *, expected_derivation_sha256):
    """Verify a private handoff against a separately pinned receipt, without reopening CSV."""
    pin = _digest(expected_derivation_sha256)
    if (type(derivation) is not EquivalenceDerivation or type(sidecar) is not EquivalenceSidecar
            or derivation.schema_version != _RECEIPT or sidecar.schema_version != _SIDECAR
            or derivation.scope != _SCOPE or derivation.conflict_policy != _POLICY):
        raise ValueError("Invalid equivalence handoff type, version or scope.")
    for name, value in _wire(derivation).items():
        if name.endswith("_sha256"):
            _digest(value)
        elif name.endswith(("_rows", "_units")) and (type(value) is not int or not 0 < value <= MAX_ROWS):
            raise ValueError("Invalid equivalence handoff counts.")
    if (derivation.derivation_sha256 != pin or derivation.full_rows != derivation.development_rows + derivation.holdout_rows
            or derivation.development_rows < MIN_DEVELOPMENT_ROWS or derivation.holdout_rows < MIN_HOLDOUT_ROWS):
        raise ValueError("Equivalence derivation identity or population mismatch.")

    populations = ((sidecar.development_ordinals, sidecar.development_group_ids, derivation.development_rows,
                    derivation.development_units, derivation.development_membership_sha256),
                   (sidecar.holdout_ordinals, sidecar.holdout_group_ids, derivation.holdout_rows,
                    derivation.holdout_units, derivation.holdout_membership_sha256))
    all_ordinals, all_groups = set(), set()
    for ordinals, group_ids, nrows, nunits, membership_sha256 in populations:
        if (type(ordinals) is not tuple or type(group_ids) is not tuple
                or len(ordinals) != nrows or len(group_ids) != nrows
                or any(type(i) is not int or not 0 <= i < derivation.full_rows for i in ordinals)
                or any(a >= b for a, b in zip(ordinals, ordinals[1:]))
                or not all_ordinals.isdisjoint(ordinals) or canonical_sha256(ordinals) != membership_sha256):
            raise ValueError("Invalid equivalence logical record membership.")
        units = {_digest(unit) for unit in group_ids}
        if len(units) != nunits or not all_groups.isdisjoint(units):
            raise ValueError("Invalid equivalence group membership.")
        all_ordinals.update(ordinals)
        all_groups.update(units)
    if (len(all_ordinals) != derivation.full_rows or len(all_groups) != derivation.full_units
            or sidecar.sidecar_sha256 != derivation.sidecar_sha256):
        raise ValueError("Invalid equivalence sidecar identity or coverage.")


def _lexical_group_ids(raw, expected_header, columns):
    """Compare exact decoded field tuples (not numerical values or raw CSV quote styles)."""
    registry, reverse, ordered = {}, {}, []
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        if (tuple(header) != expected_header
                or any(name != name.strip() or any(c in name for c in "\0\r\n") for name in header)):
            raise ValueError("Equivalence input does not match its approved normalized header.")
        positions = tuple(header.index(col) for col in columns)
        for row in reader:
            if not any(v.strip() for v in row) or any("\0" in v for v in row):
                raise ValueError("Equivalence input contains a record Studio cannot preserve.")
            key = tuple(row[i] for i in positions)
            group = registry.get(key)
            if group is None:
                # Equality uses the raw tuple; the digest is an opaque sidecar
                # reference, not a lossy substitute for checking equality.
                group = canonical_sha256(key)
                if group in reverse:
                    raise ValueError("Equivalence group references are ambiguous.")
                registry[key] = group
                reverse[group] = True
            ordered.append(group)
    return tuple(ordered)


def derive_equivalence_partitions(normalized_csv, plan, *, publisher_descriptor, descriptor,
                                  expected_source_sha256, expected_plan_sha256, expected_descriptor_sha256,
                                  source_binding_sha256, role_evidence_sha256) -> EquivalencePartitions:
    """Apply exactly one pre-body plan; floor the fraction of distinct complete tuples.

    'Complete' means all selected physical columns, including empty lexical
    values. Conflicting outcomes are retained with no special treatment. Raw
    source rows (including unused fields) survive in their original order.
    No inference is made about patients, households, time, or entity identity.
    """
    for value in (expected_source_sha256, expected_plan_sha256, expected_descriptor_sha256,
                  source_binding_sha256, role_evidence_sha256):
        _digest(value)
    # Work with one fresh publisher snapshot for both plan validation and header
    # validation; the legacy publisher DTO contains mutable lists.
    try:
        obj = (publisher_descriptor.model_dump(mode="json") if type(publisher_descriptor) is CombinedPublisherDescriptor
               else publisher_descriptor)
        publisher = CombinedPublisherDescriptor.model_validate(obj)
    except (TypeError, ValueError):
        raise ValueError("Invalid approved equivalence publisher descriptor.") from None
    checked = validate_equivalence_plan(publisher_descriptor=publisher, descriptor=descriptor, plan=plan,
                                       source_binding_sha256=source_binding_sha256,
                                       expected_descriptor_sha256=expected_descriptor_sha256,
                                       expected_plan_sha256=expected_plan_sha256)
    if checked.conflict_policy != _POLICY:
        raise ValueError("Unsupported equivalence conflict policy.")
    if (type(normalized_csv) is not bytes or not 0 < len(normalized_csv) <= MAX_DATA_BYTES
            or sha256(normalized_csv).hexdigest() != expected_source_sha256):
        raise ValueError("Equivalence source differs from its admitted normalized identity.")
    count = validate_csv_bounds(normalized_csv, max_header_chars=256)
    if count < MIN_DEVELOPMENT_ROWS + MIN_HOLDOUT_ROWS:
        raise ValueError("Equivalence source does not meet technical row minima.")
    groups = _lexical_group_ids(normalized_csv, tuple(col.name for col in publisher.columns), checked.tuple_cols)
    if len(groups) != count:
        raise ValueError("Equivalence parser disagrees on logical record count.")
    ranked = rank_equivalence_ids(groups, seed=checked.seed, source_binding_sha256=source_binding_sha256,
                                  domain="outer_holdout")
    held_count = len(ranked) * checked.fraction_numerator // checked.fraction_denominator
    if not 0 < held_count < len(ranked):
        raise ValueError("Exact equivalence fraction leaves an empty unit set.")
    held_groups = set(ranked[:held_count])
    hold = tuple(i for i, group in enumerate(groups) if group in held_groups)
    dev = tuple(i for i, group in enumerate(groups) if group not in held_groups)
    if len(dev) < MIN_DEVELOPMENT_ROWS or len(hold) < MIN_HOLDOUT_ROWS:
        raise ValueError("Exact equivalence partition does not meet technical row minima.")
    development, holdout = _materialize(normalized_csv, hold)
    if (validate_csv_bounds(development, max_header_chars=256) != len(dev)
            or validate_csv_bounds(holdout, max_header_chars=256) != len(hold)):
        raise ValueError("Equivalence serialization changed the logical record population.")
    sidecar = EquivalenceSidecar(dev, hold, tuple(groups[i] for i in dev), tuple(groups[i] for i in hold))
    receipt = EquivalenceDerivation(
        source_binding_sha256=source_binding_sha256, descriptor_sha256=expected_descriptor_sha256,
        plan_sha256=expected_plan_sha256, role_evidence_sha256=role_evidence_sha256,
        full_normalized_sha256=expected_source_sha256, development_sha256=sha256(development).hexdigest(),
        holdout_sha256=sha256(holdout).hexdigest(), full_rows=count, development_rows=len(dev), holdout_rows=len(hold),
        full_units=len(ranked), development_units=len(ranked) - held_count, holdout_units=held_count,
        sidecar_sha256=sidecar.sidecar_sha256, development_membership_sha256=canonical_sha256(dev),
        holdout_membership_sha256=canonical_sha256(hold))
    return EquivalencePartitions(development, holdout, receipt, sidecar)
