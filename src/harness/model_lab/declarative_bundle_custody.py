"""Inactive evaluator-side static bundle composition; no Studio, network or judge route.

ApprovedSource is one family with the full explicit constituent alias inventory.
The two role plans and reviewed dictionary must be pinned before receiving a
body. Only the fixture adapter below consumes a one-use intake: it uses an
already pinned evaluator ledger and a private vault path. Its new tagged row
in the SAME aliases/content namespace is intentionally unreadable as an old
single/combined receipt. Parsed members and both labelled populations belong
inside the evaluator; neither proofs nor DTOs grant access to a role.
"""
from dataclasses import asdict, dataclass
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlsplit
from uuid import uuid4

from harness._artifact_io import require_plain
from harness.contracts.common import canonical_json, canonical_sha256
from harness.source_intake_reservation import ApprovedSource, CombinedDerivation, SourceIntakeLedger
from .declarative_bundle_join import BundleReceipt, apply_bundle_join
from .declarative_bundle_zip import extract_bundle_zip, validate_bundle_zip_names
from .declarative_combined_partition import CombinedStaticPartitions, derive_combined_static_partitions
from .declarative_limits import MAX_DATA_BYTES
from .declarative_source_intake import _preflight_destination, _store_sealed
from .declarative_source_vault import seal_combined_source, verify_vault_available


class BundleCustodyRejected(ValueError):
    """Bounded technical category, without selectors, locators or cell values."""


def _require(ok, code):
    if not ok:
        raise BundleCustodyRejected(code)


def _digest(s):
    return type(s) is str and re.fullmatch(r"[0-9a-f]{64}", s) is not None


def bundle_normalization_sha256(*, ignored_members=()):
    """Pin exact ignored archive names and versioned literal CSV mechanics.

    The dictionary separately pins all participating names and their exact
    headers. No numerical coercion, cell trimming, drop, sort or imputation.
    """
    _require(type(ignored_members) is tuple and len(ignored_members) <= 16 and
             all(type(n) is str and 0 < len(n) <= 192 for n in ignored_members) and
             len(set(ignored_members)) == len(ignored_members), "invalid_ignored_members")
    return canonical_sha256({"schema_version": "bundle-source-normalization.v1",
        "archive": "strict-zip32.v1", "ignored_members": ignored_members,
        "members": "exact-csv-values-utf8-crlf-and-lf-alias.v1", "join": "bundle-join.v1",
        "output": "exact-csv-values-utf8-crlf.v1"})


@dataclass(frozen=True, repr=False)
class BundleCustody:
    source: ApprovedSource
    binding: object
    expected_binding_sha256: str
    member_aliases: tuple
    ignored_members: tuple

    @property
    def custody_sha256(self):
        return canonical_sha256({"schema_version": "bundle-prebody-custody.v1",
            "source_binding_sha256": self.source.binding_sha256,
            "role_chain_binding_sha256": self.expected_binding_sha256,
            "member_aliases": self.member_aliases, "ignored_members": self.ignored_members})


def _checked(custody, expected):
    from .declarative_bundle_bridge import verify_bundle_outer_binding
    from .declarative_bundle_plan import prepare_bundle_join
    _require(type(custody) is BundleCustody and type(custody.source) is ApprovedSource and
             _digest(expected) and custody.custody_sha256 == expected, "custody_binding")
    source = custody.source
    _require(urlsplit(source.locator).hostname.endswith(".invalid") and
             all(s.startswith("synthetic:") for s in (source.family,source.edition,*source.aliases)),
             "fixture_only")
    _require(source.normalization_sha256 == bundle_normalization_sha256(ignored_members=custody.ignored_members),
             "normalization_binding")
    checked = verify_bundle_outer_binding(custody.binding,
        expected_binding_sha256=custody.expected_binding_sha256, source=source)
    join_lock = prepare_bundle_join(checked.descriptor, checked.join_plan)
    _require(source.descriptor_sha256 == join_lock.descriptor_sha256 and
             checked.derived_descriptor.descriptor_sha256 == join_lock.derived_descriptor_sha256 and
             checked.outer_plan.target_col == checked.join_plan.target_col and
             _digest(checked.role_evidence_sha256), "plan_binding")
    names = join_lock.member_names
    validate_bundle_zip_names(fact_member=names[0], lookup_members=names[1:],
                              ignored_members=custody.ignored_members)
    roster = custody.member_aliases
    _require(type(roster) is tuple and len(roster) == len(names) and
             all(type(v) is tuple and len(v) == 2 for v in roster) and
             tuple(v[0] for v in roster) == tuple(sorted(names)), "constituent_aliases")
    ids = []
    for _, aliases in roster:
        _require(type(aliases) is tuple and 1 <= len(aliases) <= len(source.aliases) and
                 all(type(a) is str and a in source.aliases for a in aliases) and
                 tuple(sorted(aliases)) == aliases, "constituent_aliases")
        ids.extend(aliases)
    _require(len(set(ids)) == len(ids), "constituent_aliases")
    return checked, join_lock


def prepare_bundle_custody(*, source, binding, expected_binding_sha256, member_aliases, ignored_members=()):
    """Recheck closed plans and every constituent alias before any reservation/body.

    The host must supply and later independently retain the exact custody digest.
    This cannot discover missing synonyms or verify publisher provenance itself.
    """
    try:
        _require(type(source) is ApprovedSource and _digest(expected_binding_sha256) and
                 type(member_aliases) is dict and 2 <= len(member_aliases) <= 3 and
                 all(type(k) is str and type(v) is tuple for k, v in member_aliases.items()),
                 "custody_metadata")
        roster = tuple(sorted((k, tuple(sorted(v))) for k, v in member_aliases.items()))
        result = BundleCustody(source, binding, expected_binding_sha256, roster, ignored_members)
        _checked(result, result.custody_sha256)
        return result
    except Exception:
        raise BundleCustodyRejected("custody_metadata") from None


@dataclass(frozen=True, repr=False)
class BundleMemberIdentity:
    member: str
    raw_sha256: str
    normalized_sha256: str
    normalized_lf_sha256: str  # legacy-friendly canonical record terminators only
    normalized_bytes: int


@dataclass(frozen=True, repr=False)
class BundleMaterializationReceipt:
    custody_sha256: str
    source_binding_sha256: str
    prebody_join_sha256: str
    archive_sha256: str
    members: tuple[BundleMemberIdentity, ...]  # fact, then explicit role plan order
    join: BundleReceipt
    derivation: CombinedDerivation
    schema_version: str = "bundle-materialization-receipt.v1"

    @property
    def receipt_sha256(self):
        return canonical_sha256(asdict(self))

    def _content(self):
        d = self.derivation
        return {self.archive_sha256, self.join.output_sha256, d.development_sha256, d.holdout_sha256,
                *(x.raw_sha256 for x in self.members), *(x.normalized_sha256 for x in self.members),
                *(x.normalized_lf_sha256 for x in self.members)}


@dataclass(frozen=True, repr=False)
class _BundleMaterialization:
    partitions: CombinedStaticPartitions
    receipt: BundleMaterializationReceipt


class _CanonicalHash:
    """Bound the canonical member representation without retaining a second body."""
    def __init__(self):
        self.digest = hashlib.sha256()
        self.lf_digest = hashlib.sha256()
        self.size = 0

    def write(self, s):
        raw = s.encode("utf-8")
        self.size += len(raw)
        _require(self.size <= MAX_DATA_BYTES, "member_bounds")
        self.digest.update(raw)
        # csv.writer writes one whole record. Convert ONLY its terminator;
        # preserve embedded CRLF/CR/LF bytes, including the header.
        _require(raw.endswith(b"\r\n"), "member_framing")
        self.lf_digest.update(memoryview(raw)[:-2])
        self.lf_digest.update(b"\n")
        return len(s)


def _canonical_member(raw, receipt):
    # Only called AFTER apply_bundle_join strictly parsed these exact immutable
    # bytes and bounded every cell, logical record, header and input dimension.
    # Hash one exact serialization; preserve leading zeros, quoted newlines etc.
    sink = _CanonicalHash()
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(sink, lineterminator="\r\n")
        rows = 0
        for row in csv.reader(f, strict=True):
            writer.writerow(row)
            rows += 1
    _require(rows == receipt.rows+1, "member_shape")
    return BundleMemberIdentity(receipt.member, receipt.sha256, sink.digest.hexdigest(),
                                sink.lf_digest.hexdigest(), sink.size)


def _materialize(raw, custody, checked, join_lock, observe=None):
    from .declarative_bundle_plan import bind_bundle_members
    names = join_lock.member_names
    _require(type(raw) is bytes and 0 < len(raw) <= MAX_DATA_BYTES, "bundle_archive_bounds")
    if observe:
        observe({hashlib.sha256(raw).hexdigest()})
    extracted = extract_bundle_zip(raw, fact_member=names[0], lookup_members=names[1:],
                                   ignored_members=custody.ignored_members)
    if observe:
        observe(set(extracted.member_sha256.values()))
    admission, plan, pin = bind_bundle_members(checked.descriptor, checked.join_plan,
        extracted.member_sha256, expected_prebody_sha256=join_lock.prebody_sha256)
    joined = apply_bundle_join(admission, plan, extracted.members, expected_join_sha256=pin)
    # The independently derived column dictionary must agree byte-for-value
    # with the materialized header; never discover or repair a column by name.
    with io.TextIOWrapper(io.BytesIO(joined.csv_bytes), encoding="utf-8", newline="") as f:
        _require(next(csv.reader(f, strict=True)) == [c.name for c in checked.derived_descriptor.columns],
                 "derived_schema")
    members = tuple(_canonical_member(extracted.members[m.member], m) for m in joined.receipt.members)
    if observe:
        observe({joined.receipt.output_sha256, *(m.normalized_sha256 for m in members),
                 *(m.normalized_lf_sha256 for m in members)})
    _require(len({m.normalized_sha256 for m in members}) == len(members), "member_overlap")
    parts = derive_combined_static_partitions(joined.csv_bytes, checked.outer_plan,
        expected_source_sha256=joined.receipt.output_sha256,
        expected_plan_sha256=checked.outer_plan.plan_sha256,
        source_binding_sha256=custody.source.binding_sha256,
        role_evidence_sha256=checked.role_evidence_sha256)
    if observe:
        observe({parts.derivation.development_sha256, parts.derivation.holdout_sha256})
    _require(joined.receipt.fact_rows == parts.derivation.full_rows, "partition_shape")
    receipt = BundleMaterializationReceipt(custody.custody_sha256, custody.source.binding_sha256,
        join_lock.prebody_sha256, extracted.archive_sha256, members, joined.receipt, parts.derivation)
    return _BundleMaterialization(parts, receipt)


def materialize_bundle_partitions(raw_archive, *, custody, expected_custody_sha256):
    """Private pure kernel for already reserved evaluator bytes; grants NO access.

    Does not open any source or issue an authority. Do not return this private
    result from a worker, expose it to a role, or persist its plaintext.
    """
    try:
        checked, lock = _checked(custody, expected_custody_sha256)
        return _materialize(raw_archive, custody, checked, lock)
    except Exception:
        raise BundleCustodyRejected("bundle_materialization") from None


@dataclass(frozen=True, repr=False)
class CommittedBundleReceipt:
    store_id: str
    attempt_id: str
    custody_artifact_sha256: str
    materialization: BundleMaterializationReceipt
    schema_version: str = "bundle-source-receipt.v1"

    @property
    def receipt_sha256(self):
        return canonical_sha256(asdict(self))


@dataclass(frozen=True, repr=False)
class BundleDevelopmentRelease:
    """Trusted private DEV handoff only; the receipt is NOT role/UI metadata."""
    development_csv: bytes
    receipt: CommittedBundleReceipt


def _attested(descriptor):
    return {m.publisher_sha256 for m in (descriptor.fact, *descriptor.lookups) if m.publisher_sha256 is not None}


def _state_doc(custody, promised, materialization=None):
    # A new version/tag is essential: neither a v1 nor a combined-v2 reader
    # may mistake this row or its extra content aliases for its own authority.
    return canonical_json({"schema_version": "bundle-source-intake-binding.v1",
        "custody_sha256": custody.custody_sha256,
        "source_binding_sha256": custody.source.binding_sha256,
        "publisher_member_pins": sorted(promised),
        "materialization": None if materialization is None else asdict(materialization)}).decode()


def _row(db, family):
    return db.execute("SELECT binding,attempt,status,raw,normalized,artifact FROM intakes WHERE family=?",
                      (family,)).fetchone()


def _require_state(db, custody, fields, content):
    family = custody.source.family
    alias_keys = {x[0] for x in db.execute("SELECT key FROM aliases WHERE family=?", (family,))}
    stored = {x[0] for x in db.execute("SELECT digest FROM content WHERE family=?", (family,))}
    _require(_row(db, family) == fields and alias_keys == custody.source._keys() and stored == content,
             "bundle_ledger_state")


def _conflict(db, table, column, ids):
    # Only fixed internal table/column constants; every ID is a bound value.
    if not ids:
        return set()
    return {r[0] for r in db.execute(
        f"SELECT family FROM {table} WHERE {column} IN ({','.join('?' for _ in ids)})", sorted(ids))}


def _reserve(ledger, custody, promised):
    source, attempt = custody.source, uuid4().hex
    keys = source._keys()
    fields = (_state_doc(custody, promised), attempt, "reserved", None, None, None)
    with ledger._transaction(True) as db:
        _require(_row(db, source.family) is None and not _conflict(db, "aliases", "key", keys) and
                 not _conflict(db, "content", "digest", promised), "bundle_spent")
        db.execute("INSERT INTO intakes VALUES (?,?,?,?,?,?,?)", (source.family, *fields))
        db.executemany("INSERT INTO aliases VALUES (?,?)", ((k, source.family) for k in sorted(keys)))
        db.executemany("INSERT INTO content VALUES (?,?)", ((k, source.family) for k in sorted(promised)))
    with ledger._transaction(False) as db:
        _require_state(db, custody, fields, promised)
    return attempt


def _reserved_fields(custody, promised, attempt):
    return _state_doc(custody, promised), attempt, "reserved", None, None, None


def _observe(ledger, custody, promised, known, attempt, observed):
    # Index ONLY identities already observed in this one private intake, not
    # guesses. If an unknown alias collides, keep every newly observed
    # non-conflicting identity spent and close in the SAME transaction.
    fresh = observed - known
    if not fresh:
        return
    family = custody.source.family
    with ledger._transaction(True) as db:
        _require_state(db, custody, _reserved_fields(custody, promised, attempt), known)
        used = {r[0] for r in db.execute(
            f"SELECT digest FROM content WHERE digest IN ({','.join('?' for _ in fresh)})", sorted(fresh))}
        db.executemany("INSERT INTO content VALUES (?,?)", ((k, family) for k in sorted(fresh-used)))
        if used:
            db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=? AND attempt=?",
                       (family, attempt))
    known.update(fresh-used)
    _require(not used, "bundle_content_spent")


def _close(ledger, custody, promised, known, attempt):
    # A failed commit/readback could already have committed. Never rewrite
    # it or renew a previously issued lease. Only close OUR exact own reserve.
    with ledger._transaction(True) as db:
        _require_state(db, custody, _reserved_fields(custody, promised, attempt), known)
        db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=? AND attempt=?",
                   (custody.source.family, attempt))


def _committed_fields(custody, promised, receipt):
    m = receipt.materialization
    return (_state_doc(custody, promised, m), receipt.attempt_id, "committed",
            m.archive_sha256, m.join.output_sha256, receipt.custody_artifact_sha256)


def _commit(ledger, custody, promised, known, attempt, sealed, materialization):
    fields = _reserved_fields(custody, promised, attempt)
    family = custody.source.family
    m = materialization
    hashes = m._content()
    _require(promised <= hashes == known and sealed.source_binding_sha256 == m.source_binding_sha256 and
        (sealed.raw_sha256, sealed.normalized_sha256, sealed.holdout_sha256, sealed.derivation_sha256,
         sealed.intake_attempt_id) == (m.archive_sha256, m.join.output_sha256, m.derivation.holdout_sha256,
         m.derivation.derivation_sha256, attempt), "bundle_seal_identity")
    receipt = CommittedBundleReceipt(ledger.store_id, attempt, sealed.custody_artifact_sha256, m)
    with ledger._transaction(True) as db:
        _require_state(db, custody, fields, known)
        # Canonical member digests are dedup aliases only, not independent
        # score receipts or new dataset families. Commit all metadata at once.
        db.execute("UPDATE intakes SET binding=?,attempt=?,status=?,raw=?,normalized=?,artifact=? WHERE family=?",
                   (*_committed_fields(custody, promised, receipt), family))
    with ledger._transaction(False) as db:
        _require_state(db, custody, _committed_fields(custody, promised, receipt), hashes)
    return receipt


def verify_committed_bundle_receipt(receipt, *, intake_ledger, pinned_store_id, custody,
                                    expected_custody_sha256, expected_receipt_sha256):
    """Readback only; does not reopen a source, private vault or evaluation lease."""
    try:
        checked, _ = _checked(custody, expected_custody_sha256)
        _require(type(receipt) is CommittedBundleReceipt and type(intake_ledger) is SourceIntakeLedger and
                 intake_ledger.store_id == pinned_store_id == receipt.store_id and
                 receipt.receipt_sha256 == expected_receipt_sha256 and
                 type(receipt.materialization) is BundleMaterializationReceipt and
                 receipt.materialization.custody_sha256 == expected_custody_sha256 and
                 receipt.schema_version == "bundle-source-receipt.v1", "bundle_receipt")
        with intake_ledger._transaction(False) as db:
            _require_state(db, custody, _committed_fields(custody, _attested(checked.descriptor), receipt),
                           receipt.materialization._content())
    except Exception:
        raise BundleCustodyRejected("bundle_receipt") from None
    return receipt.receipt_sha256


def acquire_synthetic_bundle(*, custody, expected_custody_sha256, intake_ledger, pinned_store_id,
                             evaluator_key, sealed_path, read_fixture):
    """One-shot, evaluator-private SYNTHETIC transaction. Never fetch a real source.

    read_fixture() is the trusted child fixture delivery boundary, never a
    research-role callback. No path discovery, durable store initialization,
    private key generation, role transport, or final evaluation is provided.
    The existing owner must supply a pinned non-replaceable ledger and isolated
    key/directory. A caller's ordinary process is NOT process isolation; no
    worker or real source/identity/provenance has been activated or verified.
    A collision closes the attempt. Once computed, observable content pins
    survive failures; identities not yet obtainable from an invalid envelope
    cannot be deduced. Unknown aliases, alternate edits or rollback outside
    this pinned store require independent governance. No final judge/open.
    """
    attempt = None
    stage = "bundle_preflight"
    try:
        checked, lock = _checked(custody, expected_custody_sha256)
        promised = _attested(checked.descriptor)
        known = set(promised)
        _require(type(intake_ledger) is SourceIntakeLedger and intake_ledger.store_id == pinned_store_id and
                 callable(read_fixture) and os.name == "posix", stage)
        path = Path(sealed_path).absolute()
        # This adapter targets an evaluator-owned existing POSIX directory.
        # Never initialize a store, follow a symlink, or use a permissive
        # database. OS permissions do not establish a separate principal.
        for parent in {path.parent, intake_ledger.path.parent}:
            _require(parent.resolve(strict=True) == parent, stage)
            meta = require_plain(parent)
            _require(stat.S_ISDIR(meta.st_mode) and meta.st_uid == os.geteuid() and
                     not (meta.st_mode & 0o077), stage)
        meta = require_plain(intake_ledger.path)
        _require(stat.S_ISREG(meta.st_mode) and meta.st_uid == os.geteuid() and
                 not (meta.st_mode & 0o077), stage)
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        else:
            raise BundleCustodyRejected(stage)
        verify_vault_available(evaluator_key)
        _preflight_destination(path.parent)
        stage = "bundle_reservation"
        attempt = _reserve(intake_ledger, custody, promised)
        stage = "bundle_fixture_read"
        raw = read_fixture()
        stage = "bundle_materialization"
        result = _materialize(raw, custody, checked, lock,
            lambda hashes: _observe(intake_ledger, custody, promised, known, attempt, hashes))
        stage = "bundle_seal"
        sealed = seal_combined_source(raw_bytes=raw, holdout_bytes=result.partitions.holdout_csv,
            derivation=result.partitions.derivation, key=evaluator_key,
            source_binding_sha256=custody.source.binding_sha256, intake_attempt_id=attempt)
        _store_sealed(path, sealed.artifact)
        stage = "bundle_commit"
        receipt = _commit(intake_ledger, custody, promised, known, attempt, sealed, result.receipt)
        return BundleDevelopmentRelease(result.partitions.development_csv, receipt)
    except Exception:
        if attempt is not None:
            try:
                _close(intake_ledger, custody, promised, known, attempt)
            except Exception:
                pass  # Reserved/uncertain/committed always remain spent.
    raise BundleCustodyRejected(stage) from None
