"""One-time prospective publisher intake, separate from final evaluation.

Trusted evaluator deployment only. Exact locator+descriptor binds pre-approved
identity, not a promise the publisher body is immutable. The caller enforces the
approved retrieval (no redirects here), computes actual raw/normalized hashes,
and verifies its isolated durable sealed artifact. Neither a reservation nor a
receipt permits scoring; the separate CustodyLedger must bind exact content and
frozen model before evaluation. No I/O of source data, URL fetching, label
exposure, or scoring is implemented here.

Initialize once on the authorized persistent filesystem. Pin its existing ID
outside researcher access. Never replace/reset it after loss. As with the final
ledger, SQLite cannot detect cloned/rolled-back stores, incomplete aliases,
tampered host metadata, or an operator reading bytes outside this protocol.
"""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit
from uuid import uuid4

from .model_lab.declarative_limits import MAX_ROWS


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected an actual lowercase SHA-256 digest.")
    return value


def _canonical(value):
    return json.dumps(asdict(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha(value):
    return sha256(value.encode("utf-8")).hexdigest()


def _locator(value):
    # Only exact credential-free public HTTPS locators; this is NOT a fetcher
    # or SSRF/network allowlist. Host reviews the publisher/host/port/path.
    if not isinstance(value, str) or not value or len(value) > 2048 or not value.isascii() or any(
        c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value
    ) or "\\" in value or "?" in value or "#" in value:
        raise ValueError("Expected one canonical public HTTPS source locator without query or fragment.")
    parsed = urlsplit(value)
    if (not value.startswith("https://") or parsed.scheme != "https" or not parsed.hostname
            or parsed.netloc != parsed.hostname or not parsed.path.startswith("/")
            or any(part in {".", ".."} for part in parsed.path.split("/"))
            or parsed.username is not None or parsed.password is not None):
        raise ValueError("Expected one canonical public HTTPS source locator without credentials.")
    return value


@dataclass(frozen=True)
class ApprovedSource:
    family: str
    edition: str
    aliases: tuple[str, ...]
    locator: str                 # exact host-reviewed publisher locator
    descriptor_sha256: str       # digest of reviewed immutable metadata/approval descriptor, NOT the body
    normalization_sha256: str    # approved normalization procedure/version contract

    def __post_init__(self):
        if not isinstance(self.aliases, tuple) or len(self.aliases) > 100:
            raise ValueError("Expected at most 100 canonical source aliases.")
        for value in (self.family, self.edition, *self.aliases):
            if (not isinstance(value, str) or not value or len(value) > 1024 or value != value.strip()
                    or any(ord(c) < 32 or ord(c) == 127 for c in value)):
                raise ValueError("Expected a nonempty canonical source identifier.")
        if self.family in self.aliases or len(set(self.aliases)) != len(self.aliases):
            raise ValueError("Family and aliases must be distinct.")
        object.__setattr__(self, "aliases", tuple(sorted(self.aliases)))
        _locator(self.locator)
        _digest(self.descriptor_sha256)
        _digest(self.normalization_sha256)

    def _keys(self):
        return {"id:" + s for s in (self.family, *self.aliases)} | {"locator:" + _sha(self.locator)}

    @property
    def binding_sha256(self):
        return _sha("approved-source-v1\0" + _canonical(self))


@dataclass(frozen=True)
class SourceIntakeReceipt:
    """Private custody metadata. Caller verifies against the existing ledger."""
    source: ApprovedSource
    store_id: str
    attempt_id: str
    raw_sha256: str
    normalized_sha256: str
    custody_artifact_sha256: str

    @property
    def receipt_sha256(self):
        return _sha("source-intake-receipt-v1\0" + _canonical(self))


@dataclass(frozen=True)
class IntakeState:
    status: str
    receipt: SourceIntakeReceipt | None = None


def _combined_digest(value):
    if type(value) is not str:
        raise ValueError("Expected an actual lowercase SHA-256 digest.")
    return _digest(value)


@dataclass(frozen=True)
class CombinedDerivation:
    """Private commitment to an evaluator's exact, pre-planned partition.

    The trusted caller computes all hashes/counts from the one admitted full
    body and its disjoint logical-row membership. This ledger cannot itself
    reconstruct or prove membership from digests, or choose a split.
    """
    full_normalized_sha256: str
    development_sha256: str
    holdout_sha256: str
    full_rows: int
    development_rows: int
    holdout_rows: int
    development_membership_sha256: str
    holdout_membership_sha256: str
    plan_sha256: str
    role_evidence_sha256: str

    def __post_init__(self):
        for digest in (self.full_normalized_sha256, self.development_sha256, self.holdout_sha256,
                       self.development_membership_sha256, self.holdout_membership_sha256,
                       self.plan_sha256, self.role_evidence_sha256):
            _combined_digest(digest)
        if (any(type(count) is not int or not 0 < count <= MAX_ROWS
                for count in (self.full_rows, self.development_rows, self.holdout_rows))
                or self.full_rows != self.development_rows + self.holdout_rows
                or len({self.full_normalized_sha256, self.development_sha256, self.holdout_sha256}) != 3
                or self.development_membership_sha256 == self.holdout_membership_sha256):
            raise ValueError("Combined derivation requires distinct nonempty exhaustive partition identities.")

    @property
    def derivation_sha256(self):
        return _sha("combined-source-derivation-v1\0" + _canonical(self))


def _combined_content(raw, normalized, artifact, derivation):
    """Full and both slice identities share the existing global content index."""
    _combined_digest(raw)
    _combined_digest(normalized)
    _combined_digest(artifact)
    if (type(derivation) is not CombinedDerivation
            or normalized != derivation.full_normalized_sha256
            or raw in {derivation.development_sha256, derivation.holdout_sha256}):
        raise ValueError("Combined source digests differ from their exact derivation.")
    return {raw, normalized, derivation.development_sha256, derivation.holdout_sha256}


@dataclass(frozen=True)
class CombinedSourceIntakeReceipt:
    """Distinct v2 receipt, never substitutable as a separated v1 receipt.

    raw/normalized still identify the entire publisher body, not its final
    slice. Only the explicit holdout_sha256 property identifies that slice.
    """
    source: ApprovedSource
    store_id: str
    attempt_id: str
    raw_sha256: str
    normalized_sha256: str
    custody_artifact_sha256: str
    derivation: CombinedDerivation

    def __post_init__(self):
        if (type(self.source) is not ApprovedSource
                or any(type(value) is not str or not re.fullmatch(r"[0-9a-f]{32}", value)
                       for value in (self.store_id, self.attempt_id))):
            raise ValueError("Existing exact combined source intake identity is required.")
        _combined_content(self.raw_sha256, self.normalized_sha256,
                          self.custody_artifact_sha256, self.derivation)

    @property
    def holdout_sha256(self):
        return self.derivation.holdout_sha256

    @property
    def receipt_sha256(self):
        return _sha("source-intake-receipt-v2\0" + _canonical(self))


@dataclass(frozen=True)
class CombinedIntakeState:
    status: str
    receipt: CombinedSourceIntakeReceipt | None = None


@dataclass(frozen=True)
class _CombinedBinding:
    source: ApprovedSource
    plan_sha256: str
    role_evidence_sha256: str
    derivation: CombinedDerivation | None = None
    schema_version: str = "combined-intake-binding.v1"

    def __post_init__(self):
        if type(self.source) is not ApprovedSource:
            raise ValueError("An exact approved combined source descriptor is required.")
        _combined_digest(self.plan_sha256)
        _combined_digest(self.role_evidence_sha256)
        if self.derivation is not None and (
                type(self.derivation) is not CombinedDerivation
                or (self.derivation.plan_sha256, self.derivation.role_evidence_sha256)
                != (self.plan_sha256, self.role_evidence_sha256)):
            raise ValueError("Combined derivation differs from the pre-body plan and role evidence.")


class SourceIntakeLedger:
    """One-shot prospective source-body admission; never a scoring ledger."""

    def __init__(self, path, store_id):
        if not isinstance(store_id, str) or not re.fullmatch(r"[0-9a-f]{32}", store_id):
            raise ValueError("A pinned source-intake store ID is required.")
        self.path = Path(path).absolute()
        self.store_id = store_id

    @classmethod
    def initialize(cls, path):
        path = Path(path).absolute()
        # Never repurpose an existing, empty or partially created store.
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        store = cls(path, uuid4().hex)
        with closing(store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE source_intake_identity (version INTEGER PRIMARY KEY CHECK(version=1), id TEXT NOT NULL)")
            db.execute("INSERT INTO source_intake_identity VALUES (1, ?)", (store.store_id,))
            db.execute("""CREATE TABLE intakes (
                family TEXT PRIMARY KEY NOT NULL, binding TEXT NOT NULL, attempt TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL CHECK(status IN ('reserved','closed_without_receipt','committed')),
                raw TEXT, normalized TEXT, artifact TEXT,
                CHECK((status='committed')=(raw IS NOT NULL)),
                CHECK((status='committed')=(normalized IS NOT NULL)),
                CHECK((status='committed')=(artifact IS NOT NULL)))""")
            db.execute("""CREATE TABLE aliases (key TEXT PRIMARY KEY NOT NULL,
                       family TEXT NOT NULL REFERENCES intakes(family))""")
            db.execute("""CREATE TABLE content (digest TEXT PRIMARY KEY NOT NULL,
                       family TEXT NOT NULL REFERENCES intakes(family))""")
        return store

    def _connect(self):
        db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=10)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
        except BaseException:
            db.close()
            raise
        return db

    @contextmanager
    def _transaction(self, write):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            identity=db.execute("SELECT version,id FROM source_intake_identity").fetchall()
            if identity==[(2,self.store_id)]:
                # Fresh-only recovery schema; old binaries only accept v1.
                if (db.execute("SELECT version,id FROM recovery_seed_identity").fetchall()!=[(1,self.store_id)] or
                    db.execute("SELECT store_id FROM recovery_epoch_meta").fetchall()!=[(self.store_id,)]):
                    raise ValueError("Invalid recovery-mode ledger identity.")
            elif identity != [(1, self.store_id)]:
                raise ValueError("Source-intake store identity/version does not match its pin.")
            yield db

    @staticmethod
    def _read(db, source):
        if not isinstance(source, ApprovedSource):
            raise ValueError("An approved source descriptor is required.")
        keys = sorted(source._keys())
        families = {r[0] for r in db.execute(
            f"SELECT family FROM aliases WHERE key IN ({','.join('?' for _ in keys)})", keys)}
        row = db.execute("SELECT binding,attempt,status,raw,normalized,artifact FROM intakes WHERE family=?",
                         (source.family,)).fetchone()
        if not families and row is None:
            return None
        if (families != {source.family} or row is None or row[0] != _canonical(source)
                or {r[0] for r in db.execute("SELECT key FROM aliases WHERE family=?", (source.family,))}
                != set(keys)):
            raise ValueError("Source alias, locator or approved descriptor conflict.")
        expected = set()
        if row[2] == "committed":
            expected = {_digest(row[3]), _digest(row[4])}
            _digest(row[5])
        if {r[0] for r in db.execute("SELECT digest FROM content WHERE family=?", (source.family,))} != expected:
            raise ValueError("Source custody content index conflict.")
        return row

    def state(self, source):
        """Status/receipt only; never grants permission to open publisher bytes."""
        with self._transaction(False) as db:
            row = self._read(db, source)
            if row is None:
                return IntakeState("unattempted")
            receipt = (SourceIntakeReceipt(source, self.store_id, row[1], *row[3:])
                       if row[2] == "committed" else None)
            return IntakeState(row[2], receipt)

    def reserve(self, source):
        """Only the first caller obtains an attempt ID, BEFORE opening body."""
        attempt = uuid4().hex
        with self._transaction(True) as db:
            if self._read(db, source) is not None:
                raise ValueError("This source intake attempt is already spent.")
            db.execute("INSERT INTO intakes VALUES (?,?,?,'reserved',NULL,NULL,NULL)",
                       (source.family, _canonical(source), attempt))
            db.executemany("INSERT INTO aliases VALUES (?,?)",
                           ((key, source.family) for key in sorted(source._keys())))
        # An uncertain commit/readback never grants retrieval permission.
        with self._transaction(False) as db:
            row = self._read(db, source)
            if row is None or row[1:] != (attempt, "reserved", None, None, None):
                raise ValueError("Could not verify the committed source intake reservation.")
        return attempt

    def commit(self, source, attempt, *, retrieved_locator, raw_sha256, normalized_sha256,
               custody_artifact_sha256):
        """Register already verified actual hashes after durable sealed storage.

        Host must compute these from *this* retrieval, not placeholders, and
        compare the sealed artifact readback before calling. Exact same receipt
        commit may be repeated after crash; it does not grant permission to fetch
        or score. Duplicate content across unknown aliases is spent and closed.
        """
        if not isinstance(source, ApprovedSource) or retrieved_locator != source.locator:
            raise ValueError("Retrieved locator does not exactly match the approved source.")
        hashes = tuple(map(_digest, (raw_sha256, normalized_sha256, custody_artifact_sha256)))
        duplicate = False
        with self._transaction(True) as db:
            row = self._read(db, source)
            if row is None or row[1] != attempt:
                raise ValueError("No matching source intake reservation.")
            if row[2] == "reserved":
                keys = sorted(set(hashes[:2]))
                prior = db.execute(
                    f"SELECT family FROM content WHERE digest IN ({','.join('?' for _ in keys)})", keys).fetchone()
                if prior is not None:
                    db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=?", (source.family,))
                    duplicate = True
                else:
                    db.executemany("INSERT INTO content VALUES (?,?)", ((key, source.family) for key in keys))
                    db.execute("UPDATE intakes SET status='committed',raw=?,normalized=?,artifact=? WHERE family=?",
                               (*hashes, source.family))
            elif row[2:] != ("committed", *hashes):
                raise ValueError("Terminal source intake outcome cannot change.")
        if duplicate:
            raise ValueError("Source content already admitted under another identity; intake spent without receipt.")
        expected = SourceIntakeReceipt(source, self.store_id, attempt, *hashes)
        if self.state(source) != IntakeState("committed", expected):
            raise ValueError("Could not verify the committed source intake receipt.")
        return expected

    def close_without_receipt(self, source, attempt):
        """Known failed/uncertain intake remains spent and never retried."""
        with self._transaction(True) as db:
            row = self._read(db, source)
            if row is None or row[1] != attempt:
                raise ValueError("No matching source intake reservation.")
            if row[2] == "reserved":
                db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=?", (source.family,))
            elif row[2] != "closed_without_receipt":
                raise ValueError("Terminal source intake outcome cannot change.")
        return self.state(source)

    def verify_receipt(self, receipt):
        """Read back exact committed metadata; no authority to evaluate."""
        if (not isinstance(receipt, SourceIntakeReceipt) or receipt.store_id != self.store_id
                or self.state(receipt.source) != IntakeState("committed", receipt)):
            raise ValueError("No matching committed source intake receipt.")
        return receipt.receipt_sha256

    @staticmethod
    def _read_combined(db, binding):
        """Read a tagged combined record without accepting a v1 reservation.

        The existing table and pinned store identity are unchanged. All
        earlier v1 readers reject the tagged binding rather than granting a
        fresh alias or interpreting it as a separated publisher test source.
        """
        source = binding.source
        keys = sorted(source._keys())
        families = {row[0] for row in db.execute(
            f"SELECT family FROM aliases WHERE key IN ({','.join('?' for _ in keys)})", keys)}
        row = db.execute("SELECT binding,attempt,status,raw,normalized,artifact FROM intakes WHERE family=?",
                         (source.family,)).fetchone()
        if not families and row is None:
            return None
        if (families != {source.family} or row is None
                or {item[0] for item in db.execute("SELECT key FROM aliases WHERE family=?", (source.family,))}
                != set(keys)):
            raise ValueError("Combined source alias, locator or approved descriptor conflict.")
        derivation = None
        try:
            if type(row[1]) is not str or not re.fullmatch(r"[0-9a-f]{32}", row[1]):
                raise ValueError("Invalid stored attempt.")
            if row[2] == "committed":
                doc = json.loads(row[0])
                derivation = CombinedDerivation(**doc["derivation"])
                expected_binding = _CombinedBinding(source, binding.plan_sha256,
                                                    binding.role_evidence_sha256, derivation)
                expected_content = _combined_content(*row[3:], derivation)
            elif row[2] in {"reserved", "closed_without_receipt"} and row[3:] == (None, None, None):
                expected_binding = _CombinedBinding(source, binding.plan_sha256, binding.role_evidence_sha256)
                expected_content = set()
            else:
                raise ValueError("Invalid stored combined status.")
            # Canonical comparison rejects earlier v1 records, changed
            # descriptors/plan/evidence, unknown fields and noncanonical JSON.
            if row[0] != _canonical(expected_binding):
                raise ValueError("Inexact stored combined binding.")
        except (TypeError, ValueError, KeyError, RecursionError):
            raise ValueError("Combined source descriptor, mode, plan or role evidence conflict.") from None
        if {item[0] for item in db.execute("SELECT digest FROM content WHERE family=?", (source.family,))} != expected_content:
            raise ValueError("Combined source custody content index conflict.")
        return row, derivation

    def state_combined(self, source, *, plan_sha256, role_evidence_sha256):
        """Status/receipt only. No state, even committed, grants retrieval."""
        binding = _CombinedBinding(source, plan_sha256, role_evidence_sha256)
        with self._transaction(False) as db:
            record = self._read_combined(db, binding)
            if record is None:
                return CombinedIntakeState("unattempted")
            row, derivation = record
            receipt = (CombinedSourceIntakeReceipt(source, self.store_id, row[1], *row[3:], derivation)
                       if row[2] == "committed" else None)
            return CombinedIntakeState(row[2], receipt)

    def reserve_combined(self, source, *, plan_sha256, role_evidence_sha256):
        """One full-body retrieval permit, durably bound to the exact plan."""
        binding = _CombinedBinding(source, plan_sha256, role_evidence_sha256)
        attempt = uuid4().hex
        with self._transaction(True) as db:
            if self._read_combined(db, binding) is not None:
                raise ValueError("This combined source intake attempt is already spent.")
            db.execute("INSERT INTO intakes VALUES (?,?,?,'reserved',NULL,NULL,NULL)",
                       (source.family, _canonical(binding), attempt))
            db.executemany("INSERT INTO aliases VALUES (?,?)",
                           ((key, source.family) for key in sorted(source._keys())))
        # No retrieval grant on an uncertain commit or readback.
        with self._transaction(False) as db:
            exact = ((_canonical(binding), attempt, "reserved", None, None, None), None)
            if self._read_combined(db, binding) != exact:
                raise ValueError("Could not verify the committed combined source intake reservation.")
        return attempt

    def commit_combined(self, source, attempt, *, retrieved_locator, raw_sha256, normalized_sha256,
                        custody_artifact_sha256, derivation):
        """Attach verified derivation atomically; never returns source bytes.

        The host must already have computed the exact plan-derived identities
        from its reserved retrieval and durably verified the sealed artifact.
        A repeated exact metadata commit is only receipt recovery, not a
        retrieval, DEV publication or evaluation permit.
        """
        if type(source) is not ApprovedSource or retrieved_locator != source.locator:
            raise ValueError("Retrieved locator does not exactly match the approved combined source.")
        expected = CombinedSourceIntakeReceipt(source, self.store_id, attempt, raw_sha256,
                                               normalized_sha256, custody_artifact_sha256, derivation)
        binding = _CombinedBinding(source, derivation.plan_sha256, derivation.role_evidence_sha256)
        committed_binding = _CombinedBinding(source, binding.plan_sha256, binding.role_evidence_sha256, derivation)
        hashes = (raw_sha256, normalized_sha256, custody_artifact_sha256)
        keys = sorted(_combined_content(*hashes, derivation))
        duplicate = False
        with self._transaction(True) as db:
            record = self._read_combined(db, binding)
            if record is None or record[0][1] != attempt:
                raise ValueError("No matching combined source intake reservation.")
            row, stored = record
            if row[2] == "reserved":
                prior = db.execute(
                    f"SELECT family FROM content WHERE digest IN ({','.join('?' for _ in keys)})", keys).fetchone()
                if prior is not None:
                    db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=?", (source.family,))
                    duplicate = True
                else:
                    db.executemany("INSERT INTO content VALUES (?,?)", ((key, source.family) for key in keys))
                    db.execute("UPDATE intakes SET binding=?,status='committed',raw=?,normalized=?,artifact=? WHERE family=?",
                               (_canonical(committed_binding), *hashes, source.family))
            elif row[2:] != ("committed", *hashes) or stored != derivation:
                raise ValueError("Terminal combined source intake outcome cannot change.")
        if duplicate:
            raise ValueError("Combined source content already admitted under another identity; intake spent without receipt.")
        if self.state_combined(source, plan_sha256=binding.plan_sha256,
                               role_evidence_sha256=binding.role_evidence_sha256) != CombinedIntakeState("committed", expected):
            raise ValueError("Could not verify the committed combined source intake receipt.")
        return expected

    def close_combined_without_receipt(self, source, attempt, *, plan_sha256, role_evidence_sha256):
        """Keep a known failed or uncertain full-body attempt spent."""
        binding = _CombinedBinding(source, plan_sha256, role_evidence_sha256)
        with self._transaction(True) as db:
            record = self._read_combined(db, binding)
            if record is None or record[0][1] != attempt:
                raise ValueError("No matching combined source intake reservation.")
            row, _ = record
            if row[2] == "reserved":
                db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=?", (source.family,))
            elif row[2] != "closed_without_receipt":
                raise ValueError("Terminal combined source intake outcome cannot change.")
        return self.state_combined(source, plan_sha256=plan_sha256, role_evidence_sha256=role_evidence_sha256)

    def verify_combined_receipt(self, receipt):
        """Read back exact committed metadata without granting retrieval authority."""
        if type(receipt) is not CombinedSourceIntakeReceipt or receipt.store_id != self.store_id:
            raise ValueError("No matching committed combined source intake receipt.")
        state = self.state_combined(receipt.source, plan_sha256=receipt.derivation.plan_sha256,
                                    role_evidence_sha256=receipt.derivation.role_evidence_sha256)
        if state != CombinedIntakeState("committed", receipt):
            raise ValueError("No matching committed combined source intake receipt.")
        return receipt.receipt_sha256

    # Separate typed record sharing the exact same aliases, content index and
    # source attempt. Avoid importing the optional equivalence engine for v1/v2.
    def state_equivalence(self, binding):
        from .model_lab.declarative_equivalence_custody import equivalence_state
        return equivalence_state(self, binding)

    def reserve_equivalence(self, binding):
        from .model_lab.declarative_equivalence_custody import equivalence_reserve
        return equivalence_reserve(self, binding)

    def commit_equivalence(self, binding, attempt, *, retrieved_locator, raw_sha256, normalized_sha256,
                           custody_artifact_sha256, outer, nested):
        from .model_lab.declarative_equivalence_custody import equivalence_commit
        return equivalence_commit(self, binding, attempt, retrieved_locator=retrieved_locator,
            raw_sha256=raw_sha256, normalized_sha256=normalized_sha256, custody_artifact_sha256=custody_artifact_sha256,
            outer=outer, nested=nested)

    def close_equivalence_without_receipt(self, binding, attempt):
        from .model_lab.declarative_equivalence_custody import equivalence_close
        return equivalence_close(self, binding, attempt)

    def verify_equivalence_receipt(self, receipt):
        from .model_lab.declarative_equivalence_custody import verify_equivalence_receipt
        return verify_equivalence_receipt(self, receipt)
