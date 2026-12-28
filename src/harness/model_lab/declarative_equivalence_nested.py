"""Inactive evaluator-only nested partition, with a physically Search-only projection.

The evaluator must receive independently authenticated outer receipt and pre-body
inner plan/evidence pins. A digest is an identity, not authority. No Final bytes,
outcomes, research role, model fit, sampling or score are inputs to assignment.
All indices below are zero-based logical records after the header. Only the
Search view may leave this evaluator boundary, and only for a trusted executor.
"""
from dataclasses import dataclass
from hashlib import sha256
import re

from harness.contracts.common import canonical_sha256
from .declarative_combined_partition import _materialize
from .declarative_equivalence_partition import rank_equivalence_ids, verify_equivalence_membership
from .declarative_limits import MAX_DATA_BYTES, MAX_ROWS, validate_csv_bounds


_SCOPE = "unseen_full_predictor_tuples_only"
_INNER = "equivalence-inner-plan.v1"
_VIEW = "equivalence-search-projection.v1"
_RECEIPT = "equivalence-nested-receipt.v1"
_MIN_TRAIN = 20
_MIN_VALIDATION = _MIN_CONFIRMATION = 5
_MAX_FOLDS = 5


def _pin(value):
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Invalid equivalence identity pin.")


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


@dataclass(frozen=True, slots=True)
class EquivalenceInnerPlan:
    """Role-selected pre-body choices, no defaults; the schema fixes the algorithm.

    Floor the chosen fraction of distinct DEV groups for Confirmation. Rank
    remaining groups independently and distribute round-robin across validation
    folds. Each fold trains on the exact complement within Search.
    """
    schema_version: str
    outer_plan_sha256: str
    confirmation_numerator: int
    confirmation_denominator: int
    confirmation_seed: int
    n_splits: int
    search_seed: int

    def __post_init__(self):
        _pin(self.outer_plan_sha256)
        if (type(self.schema_version) is not str or self.schema_version != _INNER
                or not _integer(self.confirmation_numerator, 1, 1_000_000)
                or not _integer(self.confirmation_denominator, 2, 1_000_000)
                or self.confirmation_numerator >= self.confirmation_denominator
                or not _integer(self.confirmation_seed, 0, 2**32-1)
                or not _integer(self.search_seed, 0, 2**32-1)
                or not _integer(self.n_splits, 2, _MAX_FOLDS)):
            raise ValueError("Invalid explicit equivalence inner plan.")

    @property
    def plan_sha256(self):
        return canonical_sha256({key: getattr(self, key) for key in self.__slots__})


@dataclass(frozen=True, repr=False, slots=True)
class EquivalenceSearchFold:
    fold_id: str
    train_indices: tuple[int, ...]         # relative ONLY to search_csv
    validation_indices: tuple[int, ...]    # relative ONLY to search_csv


@dataclass(frozen=True, repr=False, slots=True)
class EquivalenceSearchView:
    """Executor-private: contains Search only. Do not serialize to a model role."""
    schema_version: str
    scope: str
    source_binding_sha256: str
    descriptor_sha256: str
    outer_plan_sha256: str
    inner_plan_sha256: str
    outer_derivation_sha256: str
    inner_role_evidence_sha256: str
    search_csv: bytes
    folds: tuple[EquivalenceSearchFold, ...]

    @property
    def search_sha256(self):
        return sha256(self.search_csv).hexdigest()

    @property
    def projection_sha256(self):
        return canonical_sha256({
            "schema_version": self.schema_version, "scope": self.scope,
            "source_binding_sha256": self.source_binding_sha256, "descriptor_sha256": self.descriptor_sha256,
            "outer_plan_sha256": self.outer_plan_sha256, "inner_plan_sha256": self.inner_plan_sha256,
            "outer_derivation_sha256": self.outer_derivation_sha256,
            "inner_role_evidence_sha256": self.inner_role_evidence_sha256,
            "search_sha256": self.search_sha256,
            "search_relative_folds": [(fold.fold_id, fold.train_indices, fold.validation_indices)
                                      for fold in self.folds],
        })


def _ordered_indices(indices, count, minimum):
    return (type(indices) is tuple and minimum <= len(indices) <= count
            and all(_integer(i, 0, count - 1) and (j == 0 or indices[j-1] < i)
                    for j, i in enumerate(indices)))


def validate_equivalence_search_view(view, *, expected_projection_sha256):
    """Authenticate before release; never obtain the expected pin from the view."""
    _pin(expected_projection_sha256)
    if (type(view) is not EquivalenceSearchView
            or type(view.schema_version) is not str or view.schema_version != _VIEW
            or type(view.scope) is not str or view.scope != _SCOPE
            or type(view.search_csv) is not bytes or not 0 < len(view.search_csv) <= MAX_DATA_BYTES
            or type(view.folds) is not tuple or not 2 <= len(view.folds) <= _MAX_FOLDS):
        raise ValueError("Invalid equivalence Search projection.")
    for pin in (view.source_binding_sha256, view.descriptor_sha256, view.outer_plan_sha256, view.inner_plan_sha256,
                view.outer_derivation_sha256, view.inner_role_evidence_sha256):
        _pin(pin)
    # Cheap bounds before hashing attacker-supplied arrays; do not open CSV
    # until projection (including actual bytes' digest) matches the trusted pin.
    for index, fold in enumerate(view.folds, 1):
        if (type(fold) is not EquivalenceSearchFold or type(fold.fold_id) is not str
                or fold.fold_id != f"fold-{index}"
                or not _ordered_indices(fold.train_indices, MAX_ROWS, _MIN_TRAIN)
                or not _ordered_indices(fold.validation_indices, MAX_ROWS, _MIN_VALIDATION)):
            raise ValueError("Invalid equivalence Search fold.")
    if view.projection_sha256 != expected_projection_sha256:
        raise ValueError("Equivalence Search projection differs from its approved identity.")
    rows = validate_csv_bounds(view.search_csv, max_header_chars=256)
    seen = set()
    for fold in view.folds:
        train, valid = fold.train_indices, fold.validation_indices
        if (max(train[-1], valid[-1]) >= rows or len(train) + len(valid) != rows
                or not set(train).isdisjoint(valid) or not seen.isdisjoint(valid)):
            raise ValueError("Equivalence Search fold is not an exact partition.")
        seen.update(valid)
    if len(seen) != rows:
        raise ValueError("Equivalence Search folds do not cover Search.")
    return view


@dataclass(frozen=True, repr=False, slots=True)
class EquivalenceNestedReceipt:
    """Evaluator only; row-level/group metadata is not a model-role payload."""
    schema_version: str
    outer_derivation_sha256: str
    outer_plan_sha256: str
    inner_plan_sha256: str
    inner_role_evidence_sha256: str
    development_sha256: str
    search_sha256: str
    confirmation_sha256: str
    search_rows: int
    confirmation_rows: int
    search_membership_sha256: str          # DEV-relative in admitted DEV order
    confirmation_membership_sha256: str    # DEV-relative in admitted DEV order
    search_projection_sha256: str          # pins exact Search-relative fold maps

    @property
    def receipt_sha256(self):
        return canonical_sha256({key: getattr(self, key) for key in self.__slots__})


@dataclass(frozen=True, repr=False, slots=True)
class EquivalenceNestedPartitions:
    search_view: EquivalenceSearchView
    confirmation_csv: bytes
    search_indices: tuple[int, ...]        # DEV-relative, NOT relative to full source
    confirmation_indices: tuple[int, ...]  # DEV-relative, NOT relative to full source
    receipt: EquivalenceNestedReceipt


def build_nested_equivalence_partitions(development_csv, inner_plan, *, outer_derivation, outer_sidecar,
                                        expected_outer_derivation_sha256, expected_inner_plan_sha256,
                                        inner_role_evidence_sha256) -> EquivalenceNestedPartitions:
    """Materialize exact pre-approved memberships; never accept a full/Final CSV.

    The evaluator pins the ordered private sidecar, which binds group IDs and
    original logical ordinals to these exact DEV bytes (and disjoint Final IDs).
    Membership is computed solely from that association, distinct group ranks
    and explicit plan choices. Never open Final; never rerank to meet minima.
    """
    _pin(expected_inner_plan_sha256)
    _pin(inner_role_evidence_sha256)
    if type(inner_plan) is not EquivalenceInnerPlan:
        raise ValueError("An explicit equivalence inner plan is required.")
    inner_plan.__post_init__()
    if inner_plan.plan_sha256 != expected_inner_plan_sha256:
        raise ValueError("Equivalence nested plan differs from its approved identity.")
    verify_equivalence_membership(outer_derivation, outer_sidecar,
                                  expected_derivation_sha256=expected_outer_derivation_sha256)
    if inner_plan.outer_plan_sha256 != outer_derivation.plan_sha256:
        raise ValueError("Equivalence nested plan differs from its approved identity.")
    if (type(development_csv) is not bytes or not 0 < len(development_csv) <= MAX_DATA_BYTES
            or sha256(development_csv).hexdigest() != outer_derivation.development_sha256):
        raise ValueError("Equivalence DEV differs from its admitted identity.")

    groups = outer_sidecar.development_group_ids
    ordered = rank_equivalence_ids(groups, source_binding_sha256=outer_derivation.source_binding_sha256,
                                   seed=inner_plan.confirmation_seed, domain="inner_confirmation")
    count = len(ordered) * inner_plan.confirmation_numerator // inner_plan.confirmation_denominator
    if count < 1 or len(ordered) - count < inner_plan.n_splits:
        raise ValueError("Insufficient distinct groups for the exact equivalence inner plan.")
    confirmation_groups = set(ordered[:count])
    search_indices = tuple(i for i, group in enumerate(groups) if group not in confirmation_groups)
    confirmation_indices = tuple(i for i, group in enumerate(groups) if group in confirmation_groups)
    if len(confirmation_indices) < _MIN_CONFIRMATION:
        raise ValueError("Exact equivalence Confirmation does not meet technical row minima.")
    search_groups = tuple(groups[i] for i in search_indices)
    ordered_search = rank_equivalence_ids(search_groups, source_binding_sha256=outer_derivation.source_binding_sha256,
                                          seed=inner_plan.search_seed, domain="search_folds")
    validation_bucket = {group: i % inner_plan.n_splits for i, group in enumerate(ordered_search)}
    folds = []
    for k in range(inner_plan.n_splits):
        train = tuple(i for i, group in enumerate(search_groups) if validation_bucket[group] != k)
        valid = tuple(i for i, group in enumerate(search_groups) if validation_bucket[group] == k)
        if len(train) < _MIN_TRAIN or len(valid) < _MIN_VALIDATION:
            raise ValueError("Exact equivalence Search fold does not meet technical row minima.")
        folds.append(EquivalenceSearchFold(f"fold-{k+1}", train, valid))

    # Materialize only after all choices are fixed. The outer evaluator already
    # checked the pinned DEV bytes. CRLF preserves quoted CR/LF lexemes, and
    # no hidden feature/group/row-ID column is added.
    search_csv, confirmation_csv = _materialize(development_csv, confirmation_indices)
    if (validate_csv_bounds(search_csv, max_header_chars=256) != len(search_indices)
            or validate_csv_bounds(confirmation_csv, max_header_chars=256) != len(confirmation_indices)):
        raise ValueError("Equivalence nested materialization differs from its membership.")
    view = EquivalenceSearchView(_VIEW, _SCOPE, outer_derivation.source_binding_sha256,
                                 outer_derivation.descriptor_sha256, outer_derivation.plan_sha256,
                                 expected_inner_plan_sha256, expected_outer_derivation_sha256,
                                 inner_role_evidence_sha256, search_csv, tuple(folds))
    receipt = EquivalenceNestedReceipt(
        _RECEIPT, expected_outer_derivation_sha256, inner_plan.outer_plan_sha256, expected_inner_plan_sha256,
        inner_role_evidence_sha256, outer_derivation.development_sha256, view.search_sha256,
        sha256(confirmation_csv).hexdigest(), len(search_indices), len(confirmation_indices),
        canonical_sha256(search_indices), canonical_sha256(confirmation_indices), view.projection_sha256)
    return EquivalenceNestedPartitions(view, confirmation_csv, search_indices, confirmation_indices, receipt)
