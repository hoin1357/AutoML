"""App-owned, one-use evaluation reservations. No data paths, data bytes or scoring.

The evaluator's trusted operator must supply canonical family/edition/aliases and
the externally pinned store ID. Put the database on a persistent filesystem with
working SQLite locks; never copy/reset it to obtain another attempt. This module
cannot detect missing aliases, restored snapshots, or two independent copies.
A reservation consumes permission before opening data, not proof that scoring ran.
"""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase SHA-256 digest.")
    return value


@dataclass(frozen=True)
class FrozenEvaluation:
    family: str
    edition: str
    aliases: tuple[str, ...]
    holdout_sha256: str
    manifest_sha256: str
    recipe_sha256: str
    candidate_sha256: str
    model_sha256: str
    holdout_alias_digests: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.aliases, tuple) or len(self.aliases) > 100:
            raise ValueError("Expected up to 100 canonical source aliases.")
        for value in (self.family, self.edition, *self.aliases):
            if not isinstance(value, str) or not value or value != value.strip() or len(value) > 1024:
                raise ValueError("Expected a nonempty canonical source identifier.")
        if self.family in self.aliases or len(set(self.aliases)) != len(self.aliases):
            raise ValueError("Family and aliases must be distinct.")
        if not isinstance(self.holdout_alias_digests, tuple) or len(self.holdout_alias_digests) > 100:
            raise ValueError("Expected up to 100 known alternate holdout digests.")
        for digest in self.holdout_alias_digests:
            _digest(digest)
        if (self.holdout_sha256 in self.holdout_alias_digests
                or len(set(self.holdout_alias_digests)) != len(self.holdout_alias_digests)):
            raise ValueError("Primary and alternate holdout digests must be distinct.")
        object.__setattr__(self, "holdout_alias_digests", tuple(sorted(self.holdout_alias_digests)))
        object.__setattr__(self, "aliases", tuple(sorted(self.aliases)))
        for name in ("holdout_sha256", "manifest_sha256", "recipe_sha256", "candidate_sha256", "model_sha256"):
            _digest(getattr(self, name))

    def _keys(self):
        source_ids = {"id:" + s for s in (self.family, *self.aliases)}
        return source_ids | {"content:" + d for d in (self.holdout_sha256, *self.holdout_alias_digests)}


@dataclass(frozen=True)
class LedgerState:
    status: str
    result_sha256: str | None = None


class CustodyLedger:
    """Create once, then construct with the deployment's *existing* store ID."""

    def __init__(self, path, store_id):
        if not isinstance(store_id, str) or not re.fullmatch(r"[0-9a-f]{32}", store_id):
            raise ValueError("A pinned store ID is required.")
        self.path = Path(path).absolute()
        self.store_id = store_id

    @classmethod
    def initialize(cls, path):
        # Never initialize an existing, empty, partially created, or wrong DB.
        path = Path(path).absolute()
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        store = cls(path, uuid4().hex)
        with closing(store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE identity (version INTEGER PRIMARY KEY CHECK(version=1), id TEXT NOT NULL)")
            db.execute("INSERT INTO identity VALUES (1, ?)", (store.store_id,))
            db.execute("""CREATE TABLE attempts (
                family TEXT PRIMARY KEY NOT NULL, binding TEXT NOT NULL, attempt TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL CHECK(status IN ('reserved','closed_without_result','committed')),
                result TEXT, CHECK((status='committed')=(result IS NOT NULL)))""")
            db.execute("""CREATE TABLE aliases (key TEXT PRIMARY KEY NOT NULL,
                       family TEXT NOT NULL REFERENCES attempts(family))""")
        return store

    def _connect(self):
        # mode=rw: missing/replaced paths must not silently become empty stores.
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
            identity=db.execute("SELECT version,id FROM identity").fetchall()
            if identity==[(2,self.store_id)]:
                # Fresh-only recovery schema; old binaries only accept v1.
                if (db.execute("SELECT version,id FROM recovery_seed_identity").fetchall()!=[(1,self.store_id)] or
                    db.execute("SELECT store_id FROM recovery_epoch_meta").fetchall()!=[(self.store_id,)]):
                    raise ValueError("Invalid recovery-mode ledger identity.")
            elif identity != [(1, self.store_id)]:
                raise ValueError("Evaluation store identity/version does not match its pin.")
            yield db

    @staticmethod
    def _read(db, frozen):
        keys = sorted(frozen._keys())
        families = {r[0] for r in db.execute(
            f"SELECT family FROM aliases WHERE key IN ({','.join('?' for _ in keys)})", keys)}
        row = db.execute("SELECT binding,attempt,status,result FROM attempts WHERE family=?",
                         (frozen.family,)).fetchone()
        if not families and row is None:
            return None
        if (families != {frozen.family} or row is None or row[0] != _binding(frozen)
                or {r[0] for r in db.execute("SELECT key FROM aliases WHERE family=?", (frozen.family,))}
                != set(keys)):
            raise ValueError("Source aliases or frozen evaluation binding conflict.")
        return row

    def state(self, frozen):
        """Read status, never return permission to open or score data."""
        with self._transaction(False) as db:
            row = self._read(db, frozen)
            return LedgerState(row[2], row[3]) if row else LedgerState("unattempted")

    def reserve(self, frozen):
        """Only first caller gets an attempt ID. Use before any protected read."""
        attempt = uuid4().hex
        with self._transaction(True) as db:
            if self._read(db, frozen) is not None:
                raise ValueError("This evaluation attempt is already spent.")
            db.execute("INSERT INTO attempts VALUES (?,?,?,'reserved',NULL)",
                       (frozen.family, _binding(frozen), attempt))
            db.executemany("INSERT INTO aliases VALUES (?,?)",
                           ((key, frozen.family) for key in sorted(frozen._keys())))
        # On an uncertain commit/readback there is no permission to open bytes.
        with self._transaction(False) as db:
            row = self._read(db, frozen)
            if row is None or row[1:] != (attempt, "reserved", None):
                raise ValueError("Could not verify the committed reservation.")
        return attempt

    def finish(self, frozen, attempt, *, result_sha256=None):
        """Record a durable result digest or explicitly close without a score.

        Only finish with a digest after verifying the actual result artifact.
        Replaying the same finish can recover its receipt, never score again.
        """
        status = "closed_without_result" if result_sha256 is None else "committed"
        if result_sha256 is not None:
            _digest(result_sha256)
        with self._transaction(True) as db:
            row = self._read(db, frozen)
            if row is None or row[1] != attempt:
                raise ValueError("No matching reservation.")
            if row[2] == "reserved":
                db.execute("UPDATE attempts SET status=?,result=? WHERE family=?",
                           (status, result_sha256, frozen.family))
            elif row[2:] != (status, result_sha256):
                raise ValueError("Terminal evaluation outcome cannot change.")
        return self.state(frozen)


    def _commit_verified_receipt(self, frozen, result_sha256):
        """Publication-only recovery, after the host has verified its result checkpoint.

        Never acquires or returns permission to evaluate. The trusted referee
        must verify its frozen seal, local claim and immutable result digest
        first. A matching already-committed digest is an idempotent recovery.
        """
        _digest(result_sha256)
        expected = LedgerState("committed", result_sha256)
        with self._transaction(True) as db:
            row = self._read(db, frozen)
            if row is None:
                raise ValueError("No matching custody reservation.")
            if row[2] == "reserved":
                db.execute("UPDATE attempts SET status='committed',result=? WHERE family=?",
                           (result_sha256, frozen.family))
            elif row[2:] != ("committed", result_sha256):
                raise ValueError("Terminal evaluation outcome cannot change.")
        if self.state(frozen) != expected:
            raise ValueError("Could not verify the committed evaluation result.")
        return expected


@dataclass(frozen=True)
class CustodyContext:
    """Trusted evaluator deployment input; never accept from a research role or upload.

    Source identities/aliases come from the already reviewed source registry.
    The evaluator host owns the existing pinned store, not the model designer.
    """
    ledger: CustodyLedger
    family: str
    edition: str
    aliases: tuple[str, ...] = ()
    holdout_alias_digests: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.ledger, CustodyLedger):
            raise ValueError("An existing pinned evaluator ledger is required.")

    def binding_sha256(self, frozen):
        # Only an opaque hash goes into the referee's public result seal.
        return sha256(("evaluator-custody-v1\0" + self.ledger.store_id + "\0" +
                       _binding(frozen)).encode("utf-8")).hexdigest()


def _binding(frozen):
    return json.dumps(asdict(frozen), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
