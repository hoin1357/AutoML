"""Host-only, development reservation for a static compound-unit proposal.

Canonical equality is a conservative collision signal, never a freshness proof.
Only an identical intake and plan may resume. Legacy/single-column assessments
have no comparable source records; do not migrate, overwrite or infer them.
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import csv
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import io
from pathlib import Path
import re
import sqlite3

from ._artifact_io import json_bytes, read_artifact_bytes

_DOMAIN = b"automl.grouped-source.v1\0"
_DIGEST = re.compile(r"[a-f0-9]{64}")
_ISO_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-9]{2})?")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_MAX_ROWS, _MAX_COLUMNS, _MAX_BYTES = 500_000, 1024, 70_000_000


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _scalar(value):
    # Cross-container coincidence is a reason to STOP a different intake, not
    # a reason to merge parsed IDs (e.g. '001' and 1) or feed them to a model.
    if value is None or value == "":
        return ["empty"]
    if isinstance(value, (datetime, date)):
        value = value.isoformat()
    elif not isinstance(value, (str, int, float, Decimal, bool)):
        raise ValueError("grouped_source_unsupported_scalar")
    text = str(value)
    if len(text) <= 512 and _NUMBER.fullmatch(text):
        try:
            sign, digits, exp = Decimal(text).as_tuple()
        except InvalidOperation:
            raise ValueError("grouped_source_unsupported_number") from None
        if not any(digits):
            return ["number", 0, "0", 0]
        # No Decimal.normalize(): its context can round long identifiers.
        end = len(digits)
        while end > 1 and digits[end - 1] == 0:
            end -= 1
        return ["number", sign, "".join(map(str, digits[:end])), exp + len(digits) - end]
    if _ISO_TIME.fullmatch(text):
        try:
            when = datetime.fromisoformat(text)
        except ValueError:
            pass  # Keep invalid date-like identifiers as exact text.
        else:
            if when.tzinfo is not None:
                try:
                    when = when.astimezone(timezone.utc)
                except OverflowError:
                    raise ValueError("grouped_source_unsupported_time") from None
            return ["datetime", when.isoformat()]
    if text.casefold() in {"true", "false"}:
        return ["bool", text.casefold()]
    return ["text", text]


def _records(content, suffix):
    if suffix == ".csv":
        with io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline="") as stream:
            yield from csv.reader(stream, strict=True)
    elif suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq
        source = pq.ParquetFile(pa.BufferReader(content))
        schema = source.schema_arrow
        if (not 0 < source.metadata.num_rows <= _MAX_ROWS
                or not 0 < len(schema) <= _MAX_COLUMNS
                or sum(source.metadata.row_group(i).total_byte_size for i
                       in range(source.metadata.num_row_groups)) > _MAX_BYTES):
            raise ValueError("grouped_source_size_limit")
        # Do not deserialize nested, binary, extension, or complex scalar data.
        allowed = (pa.types.is_integer, pa.types.is_floating, pa.types.is_decimal,
                   pa.types.is_boolean, pa.types.is_string, pa.types.is_large_string,
                   pa.types.is_date, pa.types.is_timestamp, pa.types.is_null)
        if any(not any(test(f.type) for test in allowed) for f in schema):
            raise ValueError("grouped_source_unsupported_scalar")
        yield schema.names
        for batch in source.iter_batches(batch_size=1024):
            yield from zip(*(col.to_pylist() for col in batch.columns), strict=True)
    else:
        raise ValueError("grouped_source_requires_staged_csv_or_parquet")


@dataclass(frozen=True)
class SourceIdentity:
    source_sha256: str
    raw_sha256: str
    target_column: str
    columns: tuple[str, ...]
    row_count: int
    # Counts and row signatures are private host information; never role DTOs.
    _row_sha256: tuple[str, ...] = field(repr=False)


def canonical_source_identity(source_path, *, target_column, expected_raw_sha256=None):
    """Read the host's original staged source, not a split or caller-provided hash.

    Header order, row order, numeric spelling, encoding BOM and CSV/Parquet
    representation are not independent-source evidence. The source hash is
    independent of the proposed target and includes duplicate multiplicities.
    """
    path = Path(source_path)
    content = read_artifact_bytes(path, limit=_MAX_BYTES)
    raw = _sha(content)
    if expected_raw_sha256 is not None and raw != expected_raw_sha256:
        raise ValueError("grouped_source_staging_digest_changed")
    rows = _records(content, path.suffix.lower())
    try:
        fields = tuple(next(rows, ()))
        if (not 0 < len(fields) <= _MAX_COLUMNS
                or any(not isinstance(c, str) or not c or c != c.strip() for c in fields)
                or len(set(c.casefold() for c in fields)) != len(fields)
                or target_column not in fields):
            raise ValueError("grouped_source_schema_invalid")
        order = sorted(range(len(fields)), key=fields.__getitem__)
        columns = tuple(fields[i] for i in order)
        schema = hashlib.sha256(_DOMAIN + b"row\0" + json_bytes(columns))
        counts = Counter()
        n = 0
        for n, row in enumerate(rows, 1):
            if n > _MAX_ROWS or len(row) != len(fields):
                raise ValueError("grouped_source_invalid_record_or_limit")
            h = schema.copy()
            h.update(json_bytes([_scalar(row[i]) for i in order]))
            counts[h.hexdigest()] += 1
        if not n:
            raise ValueError("grouped_source_empty")
    finally:
        rows.close()
    manifest = hashlib.sha256(_DOMAIN + b"table\0" + schema.digest())
    keys = tuple(sorted(counts))
    for key in keys:
        manifest.update(bytes.fromhex(key) + counts[key].to_bytes(8, "big"))
    return SourceIdentity(manifest.hexdigest(), raw, target_column, columns, n, keys)


@dataclass(frozen=True)
class DevelopmentReservation:
    source_sha256: str
    plan_sha256: str
    resumed: bool
    # Not an evaluation ticket and cannot be deserialized as one.


def require_grouped_official_freshness():
    """No complete trusted provenance registry exists in this release."""
    raise ValueError("grouped_source_freshness_unverified")


def reserve_grouped_source(ledger_dir, identity, *, group_columns, split_policy_sha256, approval_sha256):
    """Atomically reserve one source/accepted target/plan for development only.

    The server supplies its own ledger_dir, immutable staged input and hashes
    of the accepted agreement and concrete split policy (including seed).
    This hash-only registry sees full original rows, not the old sealed data.
    Changes to schema, corrected rows, missing lineage, or another ledger can
    evade content-overlap detection. No official freshness is asserted.
    """
    if not isinstance(identity, SourceIdentity) or not isinstance(group_columns, (tuple, list)):
        raise ValueError("grouped_source_plan_invalid")
    groups = tuple(group_columns)
    if (len(groups) < 2 or any(not isinstance(c, str) or c not in identity.columns for c in groups)
            or len(set(groups)) != len(groups) or identity.target_column in groups
            or any(not isinstance(d, str) or not _DIGEST.fullmatch(d)
                   for d in (split_policy_sha256, approval_sha256))):
        raise ValueError("grouped_source_plan_invalid")
    plan = _sha(_DOMAIN + b"plan\0" + json_bytes({
        "source": identity.source_sha256, "target": identity.target_column,
        "groups": groups, "policy": split_policy_sha256, "approval": approval_sha256,
    }))
    # This is a separate index: never open or rewrite original preregistrations,
    # confirmations, holdouts, run registries, or artifacts.
    directory = Path(ledger_dir) / "grouped-development-v1"
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "sources.sqlite3", timeout=20)) as db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS plans "
                       "(source TEXT PRIMARY KEY, raw TEXT NOT NULL, plan TEXT NOT NULL) WITHOUT ROWID")
            db.execute("CREATE TABLE IF NOT EXISTS members "
                       "(row_sha TEXT PRIMARY KEY, source TEXT NOT NULL) WITHOUT ROWID")
            db.execute("CREATE INDEX IF NOT EXISTS members_by_source ON members (source, row_sha)")
            existing = db.execute("SELECT raw, plan FROM plans WHERE source=?",
                                  (identity.source_sha256,)).fetchone()
            if existing:
                if existing != (identity.raw_sha256, plan):
                    raise ValueError("grouped_source_already_bound")
                # Verify the entire index rather than repairing a partial write.
                found = tuple(r[0] for r in db.execute(
                    "SELECT row_sha FROM members WHERE source=? ORDER BY row_sha", (identity.source_sha256,)))
                if found != identity._row_sha256:
                    raise ValueError("grouped_source_registry_inconsistent")
                return DevelopmentReservation(identity.source_sha256, plan, resumed=True)
            db.execute("INSERT INTO plans VALUES (?, ?, ?)", (identity.source_sha256, identity.raw_sha256, plan))
            try:
                db.executemany("INSERT INTO members VALUES (?, ?)",
                               ((r, identity.source_sha256) for r in identity._row_sha256))
            except sqlite3.IntegrityError:
                raise ValueError("grouped_source_known_record_overlap") from None
            return DevelopmentReservation(identity.source_sha256, plan, resumed=False)