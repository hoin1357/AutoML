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
            if db.execute("SELECT version,id FROM source_intake_identity").fetchall() != [(1, self.store_id)]:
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
