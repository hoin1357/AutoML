"""Evaluator-private mechanics for one reviewed static bundle and unseen full tuples.

No file, network, registry, model role, score, parser guessing or fallback.
Call only after the original native planning authority and reservation have
been verified. Return ONLY search_view to the trusted Search executor. All
other populations, including their memberships, stay with the evaluator.
Prediction takes a NEW, label-free fact and the exact original reference
snapshots supplied by the caller, never a fetched training archive or vault.
"""
from dataclasses import asdict, dataclass, replace
import csv
import hashlib
import io
import re

from harness.contracts.common import canonical_sha256
from . import declarative_bundle_join as mechanics
from .bundle_intake_diagnostics import BundleExactRejected, BundleIntakeRejected, intake_step, materialization_reason
from .declarative_bundle_custody import BundleMemberIdentity, _CanonicalHash
from .declarative_bundle_plan import bind_bundle_members
from .declarative_bundle_native_metadata import project_bundle_origins
from .declarative_bundle_zip import extract_bundle_zip
from .declarative_equivalence_nested import EquivalenceNestedPartitions, build_nested_equivalence_partitions
from .declarative_equivalence_partition import EquivalencePartitions, derive_equivalence_partitions
from .declarative_equivalence_plan import describe_equivalence_feature_scope, validate_equivalence_plan
from .declarative_limits import MAX_DATA_BYTES, MAX_EXPANDED_CELLS


def _need(value, code):
    if not value:
        raise BundleExactRejected(code)


def _pin(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _bytes(raw):
    _need(type(raw) is bytes and 0 < len(raw) <= MAX_DATA_BYTES, "bundle_archive_bounds")
    return hashlib.sha256(raw).hexdigest()


def _checked(binding, expected):
    # A digest is not authority. A native child separately replays the original
    # wires before invoking this kernel; a prediction host verifies publication.
    from harness.broker.dot_bundle_native_transport import BundleNativeBinding
    from harness.broker.dot_native_loop_transport import BundleLoopBinding
    _need(type(binding) in (BundleNativeBinding,BundleLoopBinding) and _pin(expected) and binding.binding_sha256 == expected,
          "bundle_native_binding")
    d, plan, flat, desc = (binding.bundle_descriptor, binding.join_plan,
                           binding.publisher_descriptor, binding.descriptor)
    metadata = binding.metadata
    lock, origins, projected = project_bundle_origins(metadata, plan, binding.source_binding_sha256)
    outer, inner = binding.outer_plan, binding.inner_plan
    _need(metadata.descriptor_sha256 == binding.scope.descriptor_sha256 and
          origins == binding.feature_lineage and projected.descriptor_sha256 == desc.descriptor_sha256 and
          lock.prebody_sha256 == binding.prebody_sha256 and
          lock.derived_descriptor_sha256 == flat.descriptor_sha256 and outer.target_col == plan.target_col
          and inner.outer_plan_sha256 == outer.plan_sha256, "bundle_join_scope")
    validate_equivalence_plan(publisher_descriptor=flat, descriptor=desc, plan=outer,
        expected_descriptor_sha256=desc.descriptor_sha256, expected_plan_sha256=outer.plan_sha256,
        source_binding_sha256=binding.source_binding_sha256)
    return d, plan, lock


@dataclass(frozen=True, slots=True, repr=False)
class BundlePredictionContract:
    """Metadata ONLY. Its identity is committed alongside the training receipt.

    member_digests are in the role-selected join order, not publisher/ZIP order.
    Origins are (flat alias, physical member, physical column) in tuple order.
    """
    binding_sha256: str
    source_binding_sha256: str
    source_edition_sha256: str
    prebody_sha256: str
    raw_join_sha256: str
    training_archive_sha256: str
    member_digests: tuple[tuple[str, str], ...]
    fact_header: tuple[str, ...]
    origins: tuple[tuple[str, str, str], ...]
    schema_version: str = "bundle-target-free-prediction-contract.v1"

    @property
    def contract_sha256(self):
        return canonical_sha256(asdict(self))


def _prediction_contract(binding, d, plan, lock, members, archive_sha256):
    names = (d.fact.member, *(step.lookup_member for step in plan.joins))
    _need(_pin(archive_sha256) and type(members) is tuple and len(members) == len(names)
          and all(type(m) is BundleMemberIdentity and m.member == n and
                  all(_pin(v) for v in (m.raw_sha256, m.normalized_sha256, m.normalized_lf_sha256))
                  and type(m.normalized_bytes) is int and 0 < m.normalized_bytes <= MAX_DATA_BYTES
                  for n, m in zip(names, members, strict=True)), "bundle_member_identity")
    hashes = tuple((m.member, m.raw_sha256) for m in members)
    _, _, raw_join_pin = bind_bundle_members(d, plan, dict(hashes), expected_prebody_sha256=lock.prebody_sha256)
    label_free = tuple(c.name for c in d.fact.descriptor.columns if c.role != "outcome")
    by_alias = {o.alias: (o.member, o.column) for o in binding.feature_lineage}
    origins = tuple((name, *by_alias[name]) for name in binding.outer_plan.tuple_cols)
    return BundlePredictionContract(binding.binding_sha256, binding.source_binding_sha256,
        d.source_edition_sha256, lock.prebody_sha256, raw_join_pin, archive_sha256, hashes, label_free, origins)


def prediction_contract_for(binding, *, expected_binding_sha256, members, archive_sha256):
    """Reconstruct from VERIFIED source receipt (no member data or source open).

    Compare .contract_sha256 with the independent receipt pin before use.
    """
    try:
        d, plan, lock = _checked(binding, expected_binding_sha256)
        return _prediction_contract(binding, d, plan, lock, members, archive_sha256)
    except Exception:
        raise BundleExactRejected("bundle_prediction_contract") from None


@dataclass(frozen=True, repr=False, slots=True)
class _PrivateMaterialization:
    joined_csv: bytes
    outer: EquivalencePartitions
    nested: EquivalenceNestedPartitions
    members: tuple[BundleMemberIdentity, ...]
    join: mechanics.BundleReceipt
    archive_sha256: str
    prediction_contract: BundlePredictionContract
    population_lf_sha256: tuple[str, ...]  # joined, DEV, Search, Confirmation, Final

    def __reduce_ex__(self, protocol):
        raise TypeError("private_bundle_materialization")

    @property
    def content_sha256(self):
        o, n = self.outer.derivation, self.nested.receipt
        return frozenset({self.archive_sha256, self.join.output_sha256, *self.population_lf_sha256,
            *(m.raw_sha256 for m in self.members), *(m.normalized_sha256 for m in self.members),
            *(m.normalized_lf_sha256 for m in self.members),
            o.development_sha256, o.holdout_sha256, n.search_sha256, n.confirmation_sha256})


def _canonical_member(raw, member, budget):
    # Same strictly bounded, literal CSV grammar used for joining. Compute
    # canonical identities before relational checks, so membership collisions
    # or a later rejected join cannot silently revive an observed identity.
    sink = _CanonicalHash()
    writer = csv.writer(sink, lineterminator="\r\n")
    writer.writerow(member.columns)
    writer.writerows(mechanics._rows(raw, member, budget))
    return BundleMemberIdentity(member.name, member.digest, sink.digest.hexdigest(),
                                sink.lf_digest.hexdigest(), sink.size)


def _observe_population_lf(raw, expected_crlf_sha256, record):
    # Input is one bounded, already materialized canonical CSV, not a new
    # source acquisition. Serialize logical records to preserve literal
    # newlines inside fields. In particular, do NOT use bytes.replace().
    sink = _CanonicalHash()
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", newline="") as f:
        csv.writer(sink, lineterminator="\r\n").writerows(csv.reader(f, strict=True))
    _need(sink.digest.hexdigest() == expected_crlf_sha256, "bundle_canonical_population")
    lf = sink.lf_digest.hexdigest()
    record({lf})
    return lf


def materialize_bundle_exact(raw_archive, *, binding, expected_binding_sha256, ignored_members=(), observe=None):
    """Pure private kernel, not a source authority or release API.

    The evaluator owns the live reserve and supplies observe(set[str]) to
    durably record identities as they become known. No old fixture outer
    split: the SAME pre-body lexical tuple set controls all three stages.
    """
    stage = "bundle_metadata"
    try:
        d, plan, lock = _checked(binding, expected_binding_sha256)
        def record(hashes):
            if observe is not None:
                with intake_step("bundle_ledger_observe"):
                    observe(hashes)
        archive_pin = _bytes(raw_archive)
        record({archive_pin})
        names = lock.member_names
        stage = "bundle_zip_envelope"
        z = extract_bundle_zip(raw_archive, fact_member=names[0], lookup_members=names[1:],
                               ignored_members=ignored_members)
        record(set(z.member_sha256.values()))
        stage = "bundle_declared_members"
        admission, steps, raw_join_pin = bind_bundle_members(d, plan, z.member_sha256,
            expected_prebody_sha256=lock.prebody_sha256)
        compiled = mechanics._compile(admission, steps)
        stage = "bundle_member_csv"
        identities = []
        budget = [MAX_EXPANDED_CELLS]
        for member in (compiled.fact, *(s.member for s in compiled.steps)):
            ident = _canonical_member(z.members[member.name], member, budget)
            identities.append(ident)
            record({ident.normalized_sha256, ident.normalized_lf_sha256})
        members = tuple(identities)
        _need(len({m.normalized_sha256 for m in members}) == len(members), "bundle_member_overlap")
        stage = "bundle_join"
        joined = mechanics.apply_bundle_join(admission, steps, z.members, expected_join_sha256=raw_join_pin)
        record({joined.receipt.output_sha256})
        joined_lf = _observe_population_lf(joined.csv_bytes, joined.receipt.output_sha256, record)
        flat = lock.derived_descriptor
        _need(compiled.header == tuple(c.name for c in flat.columns) and
              z.archive_sha256 == archive_pin, "bundle_derived_schema")
        desc, outer_plan, inner_plan = binding.descriptor, binding.outer_plan, binding.inner_plan
        stage = "bundle_partition"
        outer = derive_equivalence_partitions(joined.csv_bytes, outer_plan, publisher_descriptor=flat,
            descriptor=desc, expected_source_sha256=joined.receipt.output_sha256,
            expected_plan_sha256=outer_plan.plan_sha256, expected_descriptor_sha256=desc.descriptor_sha256,
            source_binding_sha256=binding.source_binding_sha256, role_evidence_sha256=binding.outer_role_evidence_sha256)
        o = outer.derivation
        record({o.development_sha256, o.holdout_sha256})
        dev_lf = _observe_population_lf(outer.development_csv, o.development_sha256, record)
        final_lf = _observe_population_lf(outer.holdout_csv, o.holdout_sha256, record)
        nested = build_nested_equivalence_partitions(outer.development_csv, inner_plan, outer_derivation=o,
            outer_sidecar=outer.sidecar, expected_outer_derivation_sha256=o.derivation_sha256,
            expected_inner_plan_sha256=inner_plan.plan_sha256, inner_role_evidence_sha256=binding.inner_role_evidence_sha256)
        n = nested.receipt
        record({n.search_sha256, n.confirmation_sha256})
        search_lf = _observe_population_lf(nested.search_view.search_csv, n.search_sha256, record)
        confirm_lf = _observe_population_lf(nested.confirmation_csv, n.confirmation_sha256, record)
        _need(joined.receipt.fact_rows == o.full_rows == n.search_rows+n.confirmation_rows+o.holdout_rows,
              "bundle_population")
        stage = "bundle_join"
        contract = _prediction_contract(binding, d, plan, lock, members, archive_pin)
        return _PrivateMaterialization(joined.csv_bytes, outer, nested, members, joined.receipt, archive_pin, contract,
                                       (joined_lf, dev_lf, search_lf, confirm_lf, final_lf))
    except Exception as exc:
        raise BundleIntakeRejected(materialization_reason(exc, stage)) from None


def predict_bundle_features(raw_archive, *, binding, expected_binding_sha256, prediction_contract,
                            expected_contract_sha256, feature_cols):
    """Flatten only a NEW target-free bundle to the frozen model's named inputs.

    The verified publication supplies both expected pins and the manifest's
    feature_cols. Prediction compares literal lookup content to the committed
    edition. The archive must consist of the new fact and these lookups only.
    Metadata and every other outcome are forbidden as model inputs. No labels
    are required, filled, read from training storage or generated. The exact
    training archive is rejected before extraction. This is not a test of
    whether a caller's individual observations are statistically novel.
    """
    try:
        d, plan, lock = _checked(binding, expected_binding_sha256)
        pc = prediction_contract
        _need(type(pc) is BundlePredictionContract and _pin(expected_contract_sha256)
              and pc.contract_sha256 == expected_contract_sha256 and pc.binding_sha256 == expected_binding_sha256
              and pc.source_binding_sha256 == binding.source_binding_sha256 and pc.prebody_sha256 == lock.prebody_sha256
              and pc.source_edition_sha256 == d.source_edition_sha256
              and pc.schema_version == "bundle-target-free-prediction-contract.v1", "bundle_prediction_contract")
        original = dict(pc.member_digests)
        columns = tuple(c.name for c in d.fact.descriptor.columns if c.role != "outcome")
        _need(pc.fact_header == columns and _bytes(raw_archive) != pc.training_archive_sha256, "bundle_fresh_fact")
        scope = describe_equivalence_feature_scope(binding.outer_plan, feature_cols,
                                                  expected_plan_sha256=binding.outer_plan.plan_sha256)
        admission, steps, pin = bind_bundle_members(d, plan, original, expected_prebody_sha256=lock.prebody_sha256)
        compiled = mechanics._compile(admission, steps)
        _need(pin == pc.raw_join_sha256, "bundle_snapshot_binding")
        names = lock.member_names
        fresh = extract_bundle_zip(raw_archive, fact_member=names[0], lookup_members=names[1:])
        fact = compiled.fact
        _need(fresh.member_sha256[fact.name] != original[fact.name]
              and all(fresh.member_sha256[n] == original[n] for n in names[1:]), "bundle_lookup_snapshot")
        # Project the *schema*, not a data record. Remap key positions once,
        # dropping all documentary outcomes. Every literal/key relation below
        # uses the very same join engine as evaluator materialization.
        c = replace(compiled, fact=replace(fact, digest=fresh.member_sha256[fact.name], columns=columns),
            steps=tuple(replace(s, fact_index=columns.index(fact.columns[s.fact_index])) for s in compiled.steps),
            header=columns+compiled.header[len(fact.columns):])
        indices = tuple(c.header.index(n) for n in scope.physical_feature_cols)
        blobs = (fresh.members[c.fact.name], *(fresh.members[s.member.name] for s in c.steps))
        return mechanics._execute_literal_join(c, blobs, projection=indices)
    except Exception:
        raise BundleExactRejected("bundle_target_free_prediction") from None
