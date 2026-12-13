"""Reserve rows from a Studio Parquet table without loading the full table."""

import csv
import hashlib
import stat
from contextlib import ExitStack
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ._artifact_io import require_plain
from ._pipeline_partition import ReservedDataset, _holdout_count, _partition_paths, _settlements
from ._resources import check_disk_space, plan_resources
from .model_lab._referee_data import _DERIVED_TARGET_ON, _timestamp_series


def parquet_header(path):
    if not stat.S_ISREG(require_plain(path).st_mode):
        raise ValueError("Partition input must be a regular file.")
    with path.open("rb") as stream, pq.ParquetFile(stream) as table:
        schema = table.schema_arrow
        if (not schema.names or not table.metadata.num_rows or len(set(schema.names)) != len(schema)
                or any(not field.name.strip() or not pa.types.is_string(field.type) for field in schema)):
            raise ValueError("Partitioning requires a nonempty Studio table with unique text columns.")
        return schema.names


def clock_sample(path):
    """Use the same bounded sample as CSV when no clock is registered."""
    with path.open("rb") as stream, pq.ParquetFile(stream) as table:
        return next(table.iter_batches(batch_size=256, use_threads=False)).to_pydict()


def _collect_units(db, table, batch_rows, *, strategy, row_id, group, clock, origin, outcome, days, vectors):
    # Read only split keys on the first pass. All SQL names below are internal.
    names = list(dict.fromkeys(name for name in (row_id, group, clock, origin, outcome, *vectors)
                               if name is not None))
    for name in names:
        if name not in table.schema_arrow.names:
            raise ValueError(f"Partition input is missing registered column {name!r}.")
    if clock and _DERIVED_TARGET_ON in table.schema_arrow.names:
        raise ValueError(f"Input data cannot contain the reserved outcome clock {_DERIVED_TARGET_ON!r}.")
    offset = 0
    for batch in table.iter_batches(columns=names, batch_size=batch_rows, use_threads=False):
        data = {name: batch.column(name).fill_null("") for name in names}
        position = pa.array(range(offset, offset + batch.num_rows))
        fields = {"pos": position}
        for name in (row_id, group):
            if name and any(not value.strip() for value in data[name].to_pylist()):
                raise ValueError(f"Partition identifiers in {name!r} must be present.")
        if row_id:
            fields["identifier"] = data[row_id]
        if clock:
            clocks = {k: _timestamp_series(pd.Series(data[k].to_pylist(), dtype="object", name=k), nullable=False)
                      for k in {clock, origin, outcome} if k}
            settled = _settlements(clocks[origin], clocks.get(outcome), days)
            # DuckDB's default TIMESTAMP loses sub-microsecond boundaries.
            fields["unit"] = clocks[clock].dt.as_unit("ns").array.asi8
            fields["settled"] = settled.dt.as_unit("ns").array.asi8
        else:
            key = group if strategy == "group_kfold" else row_id
            fields["unit"] = data[key] if key else position.cast(pa.string())
        if vectors:
            fields["inputs"] = pa.StructArray.from_arrays([data[k] for k in vectors],
                                                           names=[str(i) for i in range(len(vectors))])
        db.register("batch_keys", pa.table(fields))
        op = "INSERT INTO units" if offset else "CREATE TEMP TABLE units AS"
        db.execute(f"{op} SELECT * FROM batch_keys")
        db.unregister("batch_keys")
        offset += batch.num_rows
    if row_id and db.execute("SELECT 1 FROM units GROUP BY identifier HAVING count(*)>1 LIMIT 1").fetchone():
        raise ValueError(f"Partition identifiers in {row_id!r} must be present and unique.")


def _classify(db, chronological, cutoff, duplicates, vectors):
    if duplicates:
        db.execute("""CREATE TEMP VIEW keyed AS SELECT * REPLACE
                      (min(unit) OVER (PARTITION BY inputs) AS unit) FROM units""")
    else:
        db.execute("CREATE TEMP VIEW keyed AS SELECT * FROM units")
    if cutoff is None:
        db.execute("CREATE TEMP TABLE distinct_keys AS SELECT DISTINCT unit FROM keyed")
        count = db.execute("SELECT count(*) FROM distinct_keys").fetchone()[0]
        held = _holdout_count(count)
        if chronological:
            ns = db.execute("SELECT unit FROM distinct_keys ORDER BY unit DESC LIMIT 1 OFFSET ?", [held - 1]).fetchone()[0]
            cutoff = pd.Timestamp(ns, unit="ns", tz="UTC")
        else:
            # Same deterministic order as _static_mask, including repeated groups.
            db.execute("""CREATE TEMP TABLE held AS SELECT unit FROM distinct_keys
                          ORDER BY sha256('pipeline-holdout-v1:' || unit), unit LIMIT ?""", [held])
    if chronological:
        db.execute("""CREATE TEMP TABLE flags AS SELECT pos, CASE WHEN unit >= $cutoff THEN 1
                      WHEN settled >= $cutoff THEN 2 ELSE 0 END AS flag FROM keyed""", {"cutoff": cutoff.value})
    else:
        db.execute("""CREATE TEMP TABLE flags AS SELECT pos, CAST(unit IN (SELECT unit FROM held) AS INT)
                      AS flag FROM keyed""")
    extra = {}
    if vectors:
        overlap = db.execute("""WITH tagged AS (SELECT inputs, flag FROM units JOIN flags USING (pos))
                                SELECT count(*) FROM tagged h SEMI JOIN tagged d
                                ON h.inputs=d.inputs AND d.flag=0 WHERE h.flag=1""").fetchone()[0]
        if duplicates and overlap:
            raise ValueError("Development and holdout share inputs registered in duplicate_group_columns.")
        extra.update(overlap_columns=vectors, overlapping_holdout_rows=overlap, duplicate_group_columns=duplicates)
    return cutoff, extra


def _write_rows(db, table, batch_rows, paths, expected_hash):
    # A second sequential scan preserves file order and Python CSV quoting/CRLF.
    # Even empty fields need delimiters and a CRLF per row, plus two headers.
    kept = db.execute("SELECT count(*) FROM flags WHERE flag <> 2").fetchone()[0]
    check_disk_space(paths[0].parent, (kept + 2) * (len(table.schema_arrow) + 1))
    flags = db.execute("SELECT flag FROM flags ORDER BY pos")
    counts = [0, 0, 0]
    created = []
    try:
        with ExitStack() as stack:
            writers = []
            for path in paths:
                stream = stack.enter_context(path.open("x", encoding="utf-8", newline=""))
                created.append(path)
                writer = csv.writer(stream)
                writer.writerow(table.schema_arrow.names)
                writers.append(writer)
            for batch in table.iter_batches(batch_size=batch_rows, use_threads=False):
                rows = zip(*(col.to_pylist() for col in batch.columns), strict=True)
                for (flag,), row in zip(flags.fetchmany(batch.num_rows), rows, strict=True):
                    counts[flag] += 1
                    if flag != 2:
                        writers[flag].writerow(row)
            if not counts[0] or not counts[1] or flags.fetchone() or sum(counts) != table.metadata.num_rows:
                raise ValueError("Reserved development and holdout must both contain eligible rows.")
        hashes = []
        for path in paths:
            with path.open("rb") as stream:
                hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
        if expected_hash is not None and hashes[1] != expected_hash.lower():
            raise ValueError("Generated holdout differs from the registered SHA-256.")
        return counts, hashes
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def partition_parquet(path, run_dir, header, *, strategy, time_column, origin_column, target_on_column,
                      maturity_days, row_id_column, group_column, target, auxiliary, duplicate_group_columns,
                      cutoff, holdout_start, holdout_sha256):
    paths = _partition_paths(run_dir)
    meta = require_plain(path)
    vectors = []
    if not time_column and (target is not None or duplicate_group_columns):
        hidden = {row_id_column, group_column, target, *auxiliary}
        vectors = duplicate_group_columns or [name for name in header if name not in hidden]
    with path.open("rb") as stream, pq.ParquetFile(stream) as table, TemporaryDirectory(dir=run_dir) as work:
        if table.schema_arrow.names != header:
            raise ValueError("Input table changed during partitioning.")
        plan = plan_resources(table.metadata.num_rows, len(header), size_bytes=meta.st_size)
        config = dict(memory_limit=f"{plan.memory_mb}MB", threads=plan.threads, temp_directory=work,
                      autoinstall_known_extensions=False, autoload_known_extensions=False)
        with duckdb.connect(config=config) as db:
            db.execute("SET enable_external_access = false")
            _collect_units(db, table, plan.batch_rows, strategy=strategy, row_id=row_id_column, group=group_column,
                           clock=time_column, origin=origin_column, outcome=target_on_column,
                           days=maturity_days, vectors=vectors)
            cutoff, extra = _classify(db, time_column is not None, cutoff, duplicate_group_columns, vectors)
            counts, hashes = _write_rows(db, table, plan.batch_rows, paths, holdout_sha256)
    boundary = (holdout_start or cutoff.isoformat()) if time_column else None
    metadata = dict(schema_version="pipeline-partition.v1", strategy=strategy, supplied_holdout=False,
                    time_column=time_column, target_on_column=target_on_column, origin_column=origin_column,
                    target_maturity_days=maturity_days, group_column=group_column, holdout_start=boundary,
                    development_rows=counts[0], holdout_rows=counts[1], crossing_rows_excluded=counts[2],
                    development_sha256=hashes[0], holdout_sha256=hashes[1], **extra)
    return ReservedDataset(*paths, hashes[1], time_column, boundary, metadata)
