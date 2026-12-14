"""Exact development-only statistics with bounded CSV batches and a temporary disk index."""

from contextlib import closing
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import chain, pairwise
from pathlib import Path
import sqlite3
import stat
from statistics import median

from .._artifact_io import require_plain
from .._resources import plan_resources
from ..broker.capabilities import reserved_identifier
from . import rows, transforms
from .onboard import _check_header, _classify


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)


def _ticks(value, kind):
    if kind == "date":
        return rows._date(value).toordinal() * 86_400_000_000
    return (transforms.instant(value) - _EPOCH) // _MICROSECOND


@dataclass
class _Column:
    name: str
    details: bool
    count: int = 0
    kind: str | None = None
    previous: float | int | None = None
    ascending: bool = True
    descending: bool = True

    def update(self, db, index, batch):
        values = [v for v in batch if v.strip()]
        if not values:
            return
        self.count += len(values)
        # Preserve lexical keys. A later leading-zero ID can turn an apparently
        # numeric column into text, making e.g. '1' and '1.0' distinct again.
        unique = dict.fromkeys(values)
        if self.kind != "text":
            kind = _classify(unique)
            self.kind = kind if self.kind in (None, kind) else "text"
        if not self.details:
            return
        if self.kind != "text":
            for raw in unique:
                unique[raw] = rows._number(raw) if self.kind == "number" else _ticks(raw, self.kind)
            if self.ascending or self.descending:
                previous = () if self.previous is None else (self.previous,)
                ordered = [unique[v] for v in values]
                self.ascending = self.ascending and all(a <= b for a, b in pairwise(chain(previous, ordered)))
                self.descending = self.descending and all(a >= b for a, b in pairwise(chain(previous, ordered)))
                self.previous = ordered[-1]
        db.executemany("INSERT OR IGNORE INTO seen VALUES (?, ?, ?)",
                       ((index, raw, value) for raw, value in unique.items()))

    def statistics(self, db, index):
        if self.kind == "text":
            distinct, = db.execute("SELECT count(*) FROM seen WHERE idx=?", (index,)).fetchone()
        else:
            distinct, low, high, integer = db.execute("""
                SELECT count(DISTINCT value), min(value), max(value), min(CAST(value AS INTEGER)=value)
                FROM seen WHERE idx=?
            """, (index,)).fetchone()
        result = {"distinct_count": distinct, "cardinality_ratio": distinct / self.count}
        if self.kind == "number":
            result.update(integer_like=bool(integer), nonnegative=low >= 0,
                          binary=distinct == 2 and low == 0 and high == 1)
        if self.kind in ("date", "timestamp") or (self.kind == "number" and integer and distinct == self.count):
            result["monotonic"] = self.ascending or self.descending
        if self.kind in ("date", "timestamp") and distinct > 1:
            # Only the middle one or two gaps leave the disk-backed sort.
            gaps = db.execute("""
                WITH timeline AS (SELECT DISTINCT value FROM seen WHERE idx=?),
                     steps AS (SELECT value-lag(value) OVER (ORDER BY value) AS step FROM timeline)
                SELECT step FROM steps WHERE step IS NOT NULL ORDER BY step LIMIT ? OFFSET ?
            """, (index, 1 + distinct % 2, (distinct - 2) // 2))
            result["median_step_seconds"] = median(timedelta(microseconds=step).total_seconds() for step, in gaps)
        return result


def profile_csv(table_id: str, path: Path, include_missing_rates: bool) -> dict:
    meta = require_plain(path)
    if not stat.S_ISREG(meta.st_mode) or not meta.st_size:
        raise ValueError("Invalid regular artifact file or size.")
    digest = hashlib.sha256()
    total_bytes = 0

    def lines(source):
        nonlocal total_bytes
        for line in source:
            data = line.encode("utf-8")
            digest.update(data)
            if not total_bytes:
                line = line.removeprefix("\ufeff")
            total_bytes += len(data)
            yield line

    # An empty SQLite filename creates a private temporary DB removed on close.
    with closing(sqlite3.connect("")) as db, path.open(encoding="utf-8", newline="") as source:
        try:
            reader = csv.reader(lines(source), strict=True)
            header = next(reader, [])
            _check_header(header, table_id)
            plan = plan_resources(0, len(header), size_bytes=meta.st_size)
            db.execute("PRAGMA temp_store=FILE")
            db.execute(f"PRAGMA cache_size=-{min(32768, plan.memory_mb * 128)}")
            db.execute("CREATE TABLE seen(idx INTEGER, raw TEXT, value, PRIMARY KEY(idx, raw)) WITHOUT ROWID")
            columns = [_Column(name, include_missing_rates and not reserved_identifier(name)) for name in header]
            count = 0
            while True:
                batch = []
                start = total_bytes
                for record in reader:
                    if len(record) != len(header):
                        raise ValueError(f"Source {table_id} has invalid row width.")
                    batch.append(record)
                    if len(batch) >= plan.batch_rows or total_bytes - start >= 4_000_000:
                        break
                if not batch:
                    break
                count += len(batch)
                for i, values in enumerate(zip(*batch)):
                    columns[i].update(db, i, values)
        except (UnicodeError, csv.Error):
            raise ValueError(f"Source {table_id} must be a valid UTF-8 CSV.") from None
        if not count:
            raise ValueError(f"Source {table_id} has no data rows.")
        fields = []
        for index, col in enumerate(columns):
            item = {"name": col.name, "data_type": col.kind or "text", "nullable": col.count < count}
            if include_missing_rates:
                item["missing_rate"] = (count - col.count) / count
                if col.details and col.count >= 2:
                    item["column_profile"] = col.statistics(db, index)
            fields.append(item)
        return {"table_id": table_id, "rows": count, "sha256": digest.hexdigest(), "columns": fields}
