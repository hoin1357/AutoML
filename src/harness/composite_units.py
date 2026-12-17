"""Versioned, exact-text grouping for an explicitly approved static Studio table.

Staged cells are text, not measured quantities: "01", "1", and "1.0" differ.
No stripping, case folding, numeric coercion or inferred physical meaning.
"""
from __future__ import annotations

import hashlib

KEY_VERSION = "ordered-staged-text-v1"
UNIT = "__automl_composite_unit_v1"


def validate_columns(columns, header, excluded=()):
    if len({field.casefold() for field in header}) != len(header):
        raise ValueError("Composite units require unambiguous physical column names.")
    if (not isinstance(columns, (list, tuple)) or len(columns) < 2
            or any(not isinstance(name, str) or name not in header for name in columns)
            or len({name.casefold() for name in columns}) != len(columns)
            or set(columns).intersection(excluded)):
        raise ValueError("composite_group_columns requires at least two distinct registered input columns.")
    if UNIT.casefold() in {name.casefold() for name in header}:
        raise ValueError("Source uses the reserved composite unit column.")
    return list(columns)


def tuple_id(cells):
    # Version/domain plus fixed-width byte lengths make the encoding injective
    # prior to hashing, even for embedded delimiters, newlines and non-ASCII.
    digest = hashlib.sha256(b"AutoML:ordered-staged-text-v1\0")
    for cell in cells:
        if not isinstance(cell, str) or not cell.strip() or cell != cell.strip():
            raise ValueError("Composite identifiers must be nonblank exact text without surrounding whitespace.")
        raw = cell.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()

def preview_group_geometry(path, columns, *, target, row_id_column=None, excluded=()):
    """Count approved exact-text units on an unsealed source. Never assign cohorts.

    The temporary database stores only fixed-width opaque IDs. Its single-table
    uniqueness constraint bounds RAM use and treats repeated units identically
    across CSV/Parquet batch boundaries. The caller owns approval/provenance.
    """
    import csv
    from pathlib import Path
    import sqlite3
    from contextlib import closing, ExitStack

    from ._artifact_io import require_plain

    path = Path(path)
    require_plain(path)
    with ExitStack() as resources:
        if path.suffix.casefold() == ".parquet":
            import pyarrow.parquet as pq
            from ._parquet_partition import parquet_header

            header = parquet_header(path)
            parquet = resources.enter_context(pq.ParquetFile(path))
            if parquet.schema_arrow.names != header:
                raise ValueError("Composite source changed before preview.")
        elif path.suffix.casefold() == ".csv":
            raw = resources.enter_context(path.open(encoding="utf-8-sig", newline=""))
            reader = csv.reader(raw, strict=True)
            header = next(reader, [])
        else:
            raise ValueError("Composite units require a CSV or staged Parquet source.")
        if not isinstance(target, str) or target not in header:
            raise ValueError("Composite units require a registered physical target.")
        columns = validate_columns(columns, header, (target, row_id_column, *excluded))
        if path.suffix.casefold() == ".parquet":
            def cells():
                for batch in parquet.iter_batches(columns=columns, batch_size=8192, use_threads=False):
                    yield from zip(*(batch.column(c).to_pylist() for c in columns), strict=True)
        else:
            positions = [header.index(c) for c in columns]
            def cells():
                for row in reader:
                    if not row:
                        continue
                    if len(row) != len(header):
                        raise ValueError("Composite source rows must match the registered header.")
                    yield (row[i] for i in positions)

        # Empty filename creates a private, disk-backed database removed on close.
        db = resources.enter_context(closing(sqlite3.connect("")))
        db.execute("CREATE TABLE units (k BLOB PRIMARY KEY) WITHOUT ROWID")
        row_count = 0
        def values():
            nonlocal row_count
            for cell_tuple in cells():
                row_count += 1
                yield (bytes.fromhex(tuple_id(cell_tuple)),)
        db.executemany("INSERT OR IGNORE INTO units VALUES (?)", values())
        n_units, = db.execute("SELECT COUNT(*) FROM units").fetchone()
    if n_units < 2:
        raise ValueError("Composite geometry needs at least two distinct units.")
    return {"row_count": row_count, "unit_count": n_units, "repeated_row_count": row_count - n_units,
            "key_version": KEY_VERSION}
