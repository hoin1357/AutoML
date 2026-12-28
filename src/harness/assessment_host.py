"""Host-only, single-use prospective assessment launch authority.

The browser may reference an opaque handle, never provide source descriptors,
paths, keys, evaluator settings, model overrides or approval facts. A trusted
server must independently authenticate scope and derive current draft/project
IDs and upload/development bytes before claiming. This registry verifies
committed source metadata and existing pinned stores, not custody isolation,
provider identity, role intent, qualification, or permission to read/score.
No active Studio route or source-body access is implemented here.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
from typing import TYPE_CHECKING
from uuid import uuid4

from ._artifact_io import require_plain, sha256
from .broker.codex_transport import CODEX_EFFORTS
from .contracts.common import Contract, SHA256, canonical_sha256
from .evaluator_reservation import CustodyContext, CustodyLedger
from .model_lab.declarative_limits import MAX_DATA_BYTES, validate_csv_bounds
from .source_intake_reservation import ApprovedSource, SourceIntakeLedger, SourceIntakeReceipt

if TYPE_CHECKING:
    from .combined_assessment_authority import CombinedAssessmentHostAuthority

_SCHEMA = "prospective-assessment-host.v1"
_MAX_UPLOAD_BYTES = 70_000_000
_MAX_RESPONSE_BYTES = 2_000_000


def _hex(value, width):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{" + str(width) + "}", value):
        raise ValueError("Invalid exact assessment identity.")
    return value


def _digest(value):
    return _hex(value, 64)


def _private_file(path):
    info = require_plain(path)
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("Require an existing private plain host store.")


def _private_parent(path):
    info = require_plain(path.parent)
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("Host registry requires a private existing directory.")


class AssessmentStartRef(Contract):
    """The sole future browser-supplied assessment-specific launch field."""
    handle: SHA256


@dataclass(frozen=True, repr=False)
class AssessmentHostAuthority:
    """Private, immutable launch metadata. Never serialize to role/UI packets."""

    draft_id: str
    project_id: str
    upload_sha256: str
    development_sha256: str
    approved_scope_sha256: str
    receipt: SourceIntakeReceipt
    holdout_alias_digests: tuple[str, ...]
    intake_store_id: str
    confirmation_store_id: str
    final_store_id: str
    model: str
    effort: str
    max_calls: int
    max_seconds: float
    max_response_bytes: int
    final_capable: bool

    def __post_init__(self):
        for key in (self.draft_id, self.project_id, self.intake_store_id,
                    self.confirmation_store_id, self.final_store_id):
            _hex(key, 32)
        for digest in (self.upload_sha256, self.development_sha256, self.approved_scope_sha256):
            _digest(digest)
        if (len({self.intake_store_id, self.confirmation_store_id, self.final_store_id}) != 3
                or type(self.receipt) is not SourceIntakeReceipt
                or type(self.receipt.source) is not ApprovedSource
                or self.receipt.store_id != self.intake_store_id):
            raise ValueError("Require exact committed source and distinct pinned stores.")
        for key in (self.receipt.raw_sha256, self.receipt.normalized_sha256, self.receipt.custody_artifact_sha256):
            _digest(key)
        _hex(self.receipt.attempt_id, 32)
        if type(self.holdout_alias_digests) is not tuple or len(self.holdout_alias_digests) > 100:
            raise ValueError("Require exact known alternate holdout digests.")
        for key in self.holdout_alias_digests:
            _digest(key)
        aliases = set(self.holdout_alias_digests)
        if (len(aliases) != len(self.holdout_alias_digests) or self.receipt.normalized_sha256 in aliases
                or (self.receipt.raw_sha256 != self.receipt.normalized_sha256
                    and self.receipt.raw_sha256 not in aliases)):
            raise ValueError("Exact raw and normalized source identities must be bound without duplication.")
        object.__setattr__(self, "holdout_alias_digests", tuple(sorted(aliases)))
        if {self.upload_sha256, self.development_sha256} & (
                aliases | {self.receipt.raw_sha256, self.receipt.normalized_sha256,
                           self.receipt.custody_artifact_sha256}):
            raise ValueError("Approved development/upload identity overlaps the sealed source.")
        if (type(self.model) is not str or self.model.lower().startswith("sk-") or self.model == "codex-default"
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", self.model)
                or type(self.effort) is not str or self.effort not in CODEX_EFFORTS
                or type(self.max_calls) is not int or not 1 <= self.max_calls <= 24
                or type(self.max_seconds) not in (int, float) or not 60 <= self.max_seconds <= 1800
                or not math.isfinite(self.max_seconds)
                or type(self.max_response_bytes) is not int or not 1024 <= self.max_response_bytes <= _MAX_RESPONSE_BYTES
                or type(self.final_capable) is not bool):
            raise ValueError("Require explicit bounded research settings and final-capability selection.")

    @property
    def authority_sha256(self):
        return canonical_sha256({"schema_version": _SCHEMA, **asdict(self)})

    @property
    def holdout_sha256(self):
        # Accessor only; preserve the exact v1 serialized fields and digest.
        return self.receipt.normalized_sha256


@dataclass(frozen=True, repr=False)
class ClaimedAssessmentHost:
    """Private launch ticket returned once, after the durable claim commits."""

    handle: str
    claim_id: str
    authority: AssessmentHostAuthority | CombinedAssessmentHostAuthority
    intake_ledger: SourceIntakeLedger
    confirmation_ledger: CustodyLedger
    custody: CustodyContext

    @property
    def authority_sha256(self):
        return self.authority.authority_sha256

    def research_settings(self):
        # No source, ledger, key, path or approval metadata enters the research
        # relay. The authority hash is an audit commitment, not score authority.
        a = self.authority
        from .model_lab.static_feature_profile import feature_kwargs
        return {**feature_kwargs(getattr(a, "feature_transform_version", None)),
                "model": a.model, "reasoning_effort": a.effort, "max_calls": a.max_calls,
                "max_seconds": a.max_seconds, "max_response_bytes": a.max_response_bytes,
                "assessment_authority_sha256": self.authority_sha256}

    def verify_source(self):
        """Check the committed source metadata, never grant source access."""
        return _verify_authority_receipt(self.authority, self.intake_ledger)


@dataclass(frozen=True, repr=False)
class AssessmentPublicationIdentity:
    """Read-only host metadata after a claim, never a fresh launch ticket."""

    authority: AssessmentHostAuthority | CombinedAssessmentHostAuthority
    claim_id: str


def _authority_json(authority):
    return json.dumps(asdict(authority), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _authority_from_json(encoded):
    try:
        doc = json.loads(encoded)
        receipt = doc.pop("receipt")
        source = receipt.pop("source")
        source["aliases"] = tuple(source["aliases"])
        receipt["source"] = ApprovedSource(**source)
        doc["receipt"] = SourceIntakeReceipt(**receipt)
        doc["holdout_alias_digests"] = tuple(doc["holdout_alias_digests"])
        authority = AssessmentHostAuthority(**doc)
    except (TypeError, ValueError, KeyError, AttributeError):
        raise ValueError("Invalid stored assessment authority.") from None
    if _authority_json(authority) != encoded:
        raise ValueError("Stored assessment authority is not its exact canonical record.")
    return authority


def _registry_authority_from_json(encoded):
    """Explicit v1/v2 dispatch; do not reinterpret v1 canonical records."""
    from . import _llm_json
    from .combined_assessment_authority import combined_authority_from_json, _MAX_AUTHORITY_BYTES

    if type(encoded) is not str or not 0 < len(encoded.encode("utf-8")) <= _MAX_AUTHORITY_BYTES:
        raise ValueError("Invalid bounded stored assessment authority.")
    doc = _llm_json.loads(encoded)
    if type(doc) is not dict:
        raise ValueError("Invalid stored assessment authority.")
    if "schema_version" in doc:
        return combined_authority_from_json(encoded)
    return _authority_from_json(encoded)


def _verify_authority_receipt(authority, intake):
    from .combined_assessment_authority import CombinedAssessmentHostAuthority

    if (type(authority) not in (AssessmentHostAuthority, CombinedAssessmentHostAuthority)
            or type(intake) is not SourceIntakeLedger or authority.intake_store_id != intake.store_id):
        raise ValueError("Authority differs from its existing pinned source-intake store.")
    if type(authority) is CombinedAssessmentHostAuthority:
        proof = intake.verify_combined_receipt(authority.receipt)
    else:
        proof = intake.verify_receipt(authority.receipt)
    if proof != authority.receipt.receipt_sha256:
        raise ValueError("Could not verify committed source intake receipt.")
    return proof


def _read_bytes_digest(value, limit):
    if type(value) is not bytes or not 0 < len(value) <= limit:
        raise ValueError("Require the exact bounded server-admitted bytes.")
    return sha256(value)


class AssessmentHostRegistry:
    """Persistent opaque launch handles, independently pinned by the host.

    POSIX-private prototype. Never initialize/reset an existing registry or its
    ledgers. These SQLite checks cannot detect restored/cloned stores, a host
    falsifying approval or a separate account opening data off-protocol.
    """

    def __init__(self, path, store_id, *, intake_ledger, confirmation_ledger, final_ledger):
        if (os.name != "posix" or type(intake_ledger) is not SourceIntakeLedger
                or type(confirmation_ledger) is not CustodyLedger or type(final_ledger) is not CustodyLedger):
            raise ValueError("Require explicit existing private evaluator stores.")
        self.path, self.store_id = Path(path).absolute(), _hex(store_id, 32)
        self._intake, self._confirmation, self._final = intake_ledger, confirmation_ledger, final_ledger
        self._verify_store_files()

    @classmethod
    def initialize(cls, path, *, intake_ledger, confirmation_ledger, final_ledger):
        path = Path(path).absolute()
        # Use the host's explicitly pinned ledgers, not a newly created fallback.
        store = cls(path, uuid4().hex, intake_ledger=intake_ledger,
                    confirmation_ledger=confirmation_ledger, final_ledger=final_ledger)
        store._verify_store_identities()
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600))
        with closing(store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE identity (version INTEGER PRIMARY KEY CHECK(version=1), id TEXT NOT NULL,
                          intake_id TEXT NOT NULL, confirmation_id TEXT NOT NULL, final_id TEXT NOT NULL,
                          intake_path TEXT NOT NULL, confirmation_path TEXT NOT NULL, final_path TEXT NOT NULL)""")
            db.execute("INSERT INTO identity VALUES (1,?,?,?,?,?,?,?)", store._identity())
            db.execute("""CREATE TABLE authorities (
                handle TEXT PRIMARY KEY NOT NULL, draft_id TEXT UNIQUE NOT NULL, project_id TEXT UNIQUE NOT NULL,
                source_receipt TEXT UNIQUE NOT NULL, authority_sha TEXT UNIQUE NOT NULL, authority TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('registered','claimed')), claim_id TEXT UNIQUE,
                CHECK((status='claimed')=(claim_id IS NOT NULL)))""")
        with store._transaction(False):
            pass
        return store

    def _ledgers(self):
        return self._intake, self._confirmation, self._final

    def _identity(self):
        ledgers = self._ledgers()
        return (self.store_id, *(ledger.store_id for ledger in ledgers), *(str(ledger.path) for ledger in ledgers))

    def _verify_store_files(self):
        _private_parent(self.path)
        ledgers = self._ledgers()
        if len({ledger.store_id for ledger in ledgers}) != 3 or self.store_id in {ledger.store_id for ledger in ledgers}:
            raise ValueError("Require distinct registry and evaluator store identities.")
        for ledger in ledgers:
            _hex(ledger.store_id, 32)
            _private_file(ledger.path)
        for index, left in enumerate(ledgers):
            if any(left.path.samefile(right.path) for right in ledgers[:index]):
                raise ValueError("Evaluator store paths cannot alias.")
        try:
            self.path.lstat()
        except FileNotFoundError:
            return
        _private_file(self.path)
        if any(self.path.samefile(ledger.path) for ledger in ledgers):
            raise ValueError("Host registry cannot alias an evaluator store.")

    def _verify_store_identities(self):
        self._verify_store_files()
        for ledger in self._ledgers():
            # Read the trusted store identity using its established transaction
            # validation. No reserve/finish/model/body path is used.
            with ledger._transaction(False):
                pass

    def _connect(self):
        _private_file(self.path)
        db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=10)
        try:
            db.execute("PRAGMA synchronous=FULL")
        except BaseException:
            db.close()
            raise
        return db

    @contextmanager
    def _transaction(self, write):
        self._verify_store_files()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            identity=db.execute("SELECT * FROM identity").fetchall()
            expected=(1,*self._identity())
            columns=[r[1] for r in db.execute("PRAGMA table_info(identity)")]
            if columns[-1:] == ['recovery_binding_sha256'] and len(identity)==1:
                expected+=(_digest(identity[0][-1]),)
            if identity != [expected]:
                raise ValueError("Host registry pin or evaluator store configuration differs.")
            yield db

    def _current(self, authority):
        """Fresh metadata check, not a scoring reservation."""
        self._verify_store_identities()
        if ((authority.intake_store_id, authority.confirmation_store_id, authority.final_store_id)
                != tuple(ledger.store_id for ledger in self._ledgers())):
            raise ValueError("Authority differs from its existing pinned stores.")
        _verify_authority_receipt(authority, self._intake)
        for ledger in (self._confirmation, self._final):
            with ledger._transaction(False) as db:
                self._no_existing_evaluation(authority,db)

    @staticmethod
    def _no_existing_evaluation(authority, db):
        """Check existing evaluator lineage claims in a supplied transaction."""
        from .combined_assessment_authority import CombinedAssessmentHostAuthority

        source = authority.receipt.source
        keys = {"id:" + key for key in (source.family, *source.aliases)}
        keys.update("content:" + digest for digest in (
            authority.holdout_sha256, *authority.holdout_alias_digests))
        if type(authority) is CombinedAssessmentHostAuthority:
            # Combined DEV must also be fresh relative to prior *evaluation*
            # identities, even though it must not appear in held aliases.
            keys.update("content:" + digest for digest in (
                authority.receipt.raw_sha256, authority.receipt.normalized_sha256,
                authority.development_sha256))
        keys = tuple(sorted(keys))
        if (db.execute("SELECT 1 FROM attempts WHERE family=?", (source.family,)).fetchone()
                or db.execute(f"SELECT 1 FROM aliases WHERE key IN ({','.join('?' for _ in keys)})",
                              keys).fetchone()):
            raise ValueError("Existing evaluation claim prevents fresh prospective launch.")

    @contextmanager
    def _combined_fresh_locks(self, authority):
        """Serialize freshness checks with live evaluator reservations.

        The caller already holds the host registry's BEGIN IMMEDIATE lock.
        Verify the immutable committed intake metadata first (release the
        intake transaction), then acquire Confirmation and Final in that
        order. Neither ledger is modified or given a scoring reservation.
        The host metadata mutation must commit *inside* this context.
        Existing evaluator paths don't hold a ledger lock while obtaining a
        registry claim; preserving this order avoids lock inversion.
        """
        self._verify_claimed_source(authority)
        with self._confirmation._transaction(True) as confirmation:
            with self._final._transaction(True) as final:
                self._no_existing_evaluation(authority, confirmation)
                self._no_existing_evaluation(authority, final)
                yield

    @staticmethod
    def _project(handle, status, authority):
        return {"handle": handle, "status": status, "capabilities": {
            "execution_kind": "trusted_declarative_assessment", "research_only": True,
            "final_capable": authority.final_capable, "official_evaluation_authorized": False,
            "model": authority.model, "effort": authority.effort, "max_calls": authority.max_calls,
            "max_seconds": authority.max_seconds, "max_response_bytes": authority.max_response_bytes,
        }}

    @staticmethod
    def _lookup(db, handle):
        row = db.execute("""SELECT draft_id,project_id,source_receipt,authority_sha,authority,status,claim_id
                            FROM authorities WHERE handle=?""", (_hex(handle, 64),)).fetchone()
        if row is None:
            raise ValueError("No matching prospective launch handle.")
        authority = _registry_authority_from_json(row[4])
        if (row[:4] != (authority.draft_id, authority.project_id, authority.receipt.receipt_sha256,
                       authority.authority_sha256) or row[5] not in {"registered", "claimed"}
                or (row[6] is not None) != (row[5] == "claimed")):
            raise ValueError("Stored prospective authority does not match its commitment.")
        if row[6] is not None:
            _hex(row[6], 32)
        return authority, row[5], row[6]

    def register(self, *, receipt, custody, draft_id, project_id, upload_sha256, development_sha256,
                 approved_scope_sha256, model, effort, max_calls, max_seconds, max_response_bytes, final_capable):
        """Host approves exactly one fresh source/draft/project launch."""
        if (type(custody) is not CustodyContext or type(custody.ledger) is not CustodyLedger
                or custody.ledger.path != self._final.path or custody.ledger.store_id != self._final.store_id
                or type(receipt) is not SourceIntakeReceipt
                or type(receipt.source) is not ApprovedSource
                or (custody.family, custody.edition, custody.aliases)
                != (receipt.source.family, receipt.source.edition, receipt.source.aliases)):
            raise ValueError("Source receipt and pinned final custody identity differ.")
        from .recovery_runtime_gate import require_legacy_unmarked
        require_legacy_unmarked(self)
        authority = AssessmentHostAuthority(draft_id, project_id, upload_sha256, development_sha256,
            approved_scope_sha256, receipt, custody.holdout_alias_digests,
            self._intake.store_id, self._confirmation.store_id, self._final.store_id,
            model, effort, max_calls, max_seconds, max_response_bytes, final_capable)
        handle = secrets.token_hex(32)
        with self._transaction(True) as db:
            self._current(authority)
            # Studio presently names its project after the draft. Distinct
            # future names are supported, but identities cannot cross-reuse.
            if db.execute("""SELECT 1 FROM authorities WHERE draft_id IN (?,?) OR project_id IN (?,?)""",
                          (draft_id, project_id, draft_id, project_id)).fetchone():
                raise ValueError("Draft or project already has prospective authority.")
            from .combined_assessment_authority import _reject_registry_source_overlap
            _reject_registry_source_overlap(db, authority)
            try:
                db.execute("INSERT INTO authorities VALUES (?,?,?,?,?,?,'registered',NULL)",
                           (handle, draft_id, project_id, receipt.receipt_sha256,
                            authority.authority_sha256, _authority_json(authority)))
            except sqlite3.IntegrityError:
                raise ValueError("Source or launch identity already has prospective authority.") from None
        with self._transaction(False) as db:
            if self._lookup(db, handle) != (authority, "registered", None):
                raise ValueError("Could not verify the committed prospective authority.")
        return self._project(handle, "registered", authority)

    def register_combined(self, authority, *, expected_authority_sha256,
                          expected_planning_authority_sha256, descriptor, accepted_goal,
                          previous_validation_error, request_json, response_json, diagnostic_json,
                          observed_admission_calls, observed_admission_elapsed_seconds):
        """Trusted host registration of one exact pre-body combined plan.

        A caller must supply the full verified relay evidence, exact source
        commitment and externally pinned approvals. Parsing a v2 record or
        constructing a scope lock never grants a launch on its own.
        """
        from .recovery_runtime_gate import require_legacy_unmarked
        require_legacy_unmarked(self)
        from .combined_assessment_authority import (
            _verify_combined_admission, _reject_registry_source_overlap,
            combined_authority_from_json, combined_authority_json,
        )
        _verify_combined_admission(authority, expected_authority_sha256=expected_authority_sha256,
            expected_planning_authority_sha256=expected_planning_authority_sha256, descriptor=descriptor,
            accepted_goal=accepted_goal, previous_validation_error=previous_validation_error,
            request_json=request_json,response_json=response_json,diagnostic_json=diagnostic_json,
            observed_admission_calls=observed_admission_calls,
            observed_admission_elapsed_seconds=observed_admission_elapsed_seconds)
        encoded = combined_authority_json(authority)
        authority = combined_authority_from_json(encoded)
        if authority.authority_sha256 != _digest(expected_authority_sha256):
            raise ValueError("Combined authority changed after evidence verification.")
        handle = secrets.token_hex(32)
        with self._transaction(True) as db:
            with self._combined_fresh_locks(authority):
                if db.execute("""SELECT 1 FROM authorities
                                 WHERE draft_id IN (?,?) OR project_id IN (?,?) OR source_receipt=?""",
                              (authority.draft_id, authority.project_id, authority.draft_id,
                               authority.project_id, authority.receipt.receipt_sha256)).fetchone():
                    raise ValueError("Combined source or project already has prospective authority.")
                _reject_registry_source_overlap(db, authority)
                try:
                    db.execute("INSERT INTO authorities VALUES (?,?,?,?,?,?,'registered',NULL)",
                               (handle, authority.draft_id, authority.project_id,authority.receipt.receipt_sha256,
                                authority.authority_sha256, encoded))
                except sqlite3.IntegrityError:
                    raise ValueError("Combined source or launch identity already has prospective authority.") from None
                # Commit before the evaluator metadata locks are released.
                # An uncertain committed row must not produce a handle or
                # permit a second registration.
                db.commit()
        with self._transaction(False) as db:
            if self._lookup(db, handle) != (authority, "registered", None):
                raise ValueError("Could not verify the committed combined authority.")
            self._current(authority)
        return self._project(handle, "registered", authority)

    def public_status(self, handle):
        """Return only the nonsecret handle, limited capabilities and status."""
        with self._transaction(False) as db:
            authority, status, _ = self._lookup(db, handle)
        return self._project(handle, status, authority)

    def _verify_claimed_source(self, authority):
        # An existing confirmation/final attempt is expected during evaluation
        # and publication. Do not use _current, which guards only fresh launch.
        self._verify_store_identities()
        if ((authority.intake_store_id, authority.confirmation_store_id, authority.final_store_id)
                != tuple(ledger.store_id for ledger in self._ledgers())):
            raise ValueError("Claimed authority differs from its pinned existing stores.")
        return _verify_authority_receipt(authority, self._intake)

    def verify_claim(self, handle, claim_id, authority_sha256):
        """Verify exact consumed authority, with no launch/retry permission."""
        _hex(claim_id, 32)
        _digest(authority_sha256)
        with self._transaction(False) as db:
            authority, status, actual_claim = self._lookup(db, handle)
        if (status != "claimed" or actual_claim != claim_id
                or authority.authority_sha256 != authority_sha256):
            raise ValueError("No matching consumed prospective authority.")
        self._verify_claimed_source(authority)
        return authority

    def claimed_for_publication(self, project_id):
        """Resolve a project on the trusted host; no data path or launch ticket."""
        _hex(project_id, 32)
        with self._transaction(False) as db:
            row = db.execute("SELECT handle FROM authorities WHERE project_id=?", (project_id,)).fetchone()
            if row is None:
                raise ValueError("No claimed prospective publication for the project.")
            authority, status, claim_id = self._lookup(db, row[0])
        if status != "claimed" or authority.project_id != project_id:
            raise ValueError("No claimed prospective publication for the project.")
        self._verify_claimed_source(authority)
        return AssessmentPublicationIdentity(authority, claim_id)

    def claim(self, handle, *, draft_id, project_id, upload_bytes, development_bytes=None, approved_scope_sha256):
        """Trusted server only; commit consumption before returning launch metadata.

        The actual Studio worker has not started. A failure/uncertain outcome
        after commit leaves the handle spent. Invalid route/draft bytes are not
        authority and do not consume an unrelated valid handle.
        """
        from .recovery_runtime_gate import require_legacy_unmarked
        require_legacy_unmarked(self)
        _hex(draft_id, 32)
        _hex(project_id, 32)
        _digest(approved_scope_sha256)
        upload_sha = _read_bytes_digest(upload_bytes, _MAX_UPLOAD_BYTES)
        development = upload_bytes if development_bytes is None else development_bytes
        development_sha = _read_bytes_digest(development, MAX_DATA_BYTES)
        claim_id = uuid4().hex
        from .combined_assessment_authority import CombinedAssessmentHostAuthority, _reject_registry_source_overlap

        with self._transaction(True) as db:
            authority, status, _ = self._lookup(db, handle)
            if status != "registered":
                raise ValueError("Prospective launch handle is already spent.")
            if (authority.draft_id, authority.project_id, authority.upload_sha256,
                    authority.development_sha256, authority.approved_scope_sha256) != (
                    draft_id, project_id, upload_sha, development_sha, approved_scope_sha256):
                raise ValueError("Launch differs from the exact authorized draft, project, bytes or scope.")
            if type(authority) is CombinedAssessmentHostAuthority:
                # The derived DEV snapshot has one exact canonical CSV
                # population and column order; no upload-side reserialization
                # or alternate training/final slice can spend its handle.
                if (upload_bytes != development
                        or validate_csv_bounds(development, max_header_chars=256)
                            != authority.receipt.derivation.development_rows):
                    raise ValueError("Combined development snapshot differs from its exact derived membership.")
                with io.TextIOWrapper(io.BytesIO(development), encoding="utf-8-sig", newline="") as stream:
                    header = next(csv.reader(stream, strict=True), [])
                if header != [column.name for column in authority.scope_lock.descriptor.columns]:
                    raise ValueError("Combined development header differs from the exact reviewed descriptor.")
                with self._combined_fresh_locks(authority):
                    _reject_registry_source_overlap(db, authority, exclude_handle=handle)
                    db.execute("UPDATE authorities SET status='claimed',claim_id=? WHERE handle=?", (claim_id, handle))
                    db.commit()
            else:
                self._current(authority)
                # Only parse the exact registered development side, never an unmatched
                # body. Reject resource overflow before consuming the one-shot launch.
                validate_csv_bounds(development, skip_blank_rows=True)
                _reject_registry_source_overlap(db, authority, exclude_handle=handle)
                db.execute("UPDATE authorities SET status='claimed',claim_id=? WHERE handle=?", (claim_id, handle))
        with self._transaction(False) as db:
            if self._lookup(db, handle) != (authority, "claimed", claim_id):
                raise ValueError("Could not verify the consumed prospective launch handle.")
            # If the pinned source/store disappears after commit, fail closed:
            # there is no available handle and no launch permission to retry.
            self._current(authority)
        source = authority.receipt.source
        custody = CustodyContext(self._final, source.family, source.edition, source.aliases,
                                 authority.holdout_alias_digests)
        return ClaimedAssessmentHost(handle, claim_id, authority, self._intake, self._confirmation, custody)
