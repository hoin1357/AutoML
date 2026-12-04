"""Build point-in-time views of approved local sources on the referee side."""

from collections.abc import Sequence
import csv
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path

import pandas as pd

from .rows import MAX_BYTES, MAX_ROWS, ROW_ID


@dataclass(frozen=True)
class AsOfSource:
    """One versioned lookup. Empty key tuples select global publications."""

    table_id: str
    path: str | Path
    left_on: tuple[str, ...] = ()
    right_on: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()
    available_on_col: str = "available_on"
    strict_before: bool = False
    expected_sha256: str | None = None


@dataclass(frozen=True)
class AsOfView:
    frame: pd.DataFrame
    source_hashes: dict[str, str]
    join_lineage: tuple[dict, ...]


def _read_source(path, table_id, text_columns, *, preserve_text=False):
    with Path(path).open("rb") as stream:
        snapshot = stream.read(MAX_BYTES + 1)
    if not 0 < len(snapshot) <= MAX_BYTES:
        raise ValueError(f"Invalid CSV source size for {table_id!r}.")
    try:
        records = csv.reader(io.StringIO(snapshot.decode("utf-8-sig"), newline=""), strict=True)
        header = next(records, [])
        if (
            not header
            or any(not column.strip() or not column.isprintable() for column in header)
            or len({column.casefold() for column in header}) != len(header)
        ):
            raise ValueError(f"Source {table_id!r} has invalid or duplicate CSV headers.")
        if missing := set(text_columns) - set(header):
            raise ValueError(f"Source {table_id!r} is missing columns {sorted(missing)}.")
        for row_number, record in enumerate(records, start=1):
            if row_number > MAX_ROWS or len(record) != len(header):
                raise ValueError(f"Source {table_id!r} exceeds the row limit or has an invalid row width.")
        frame = pd.read_csv(
            io.BytesIO(snapshot), encoding="utf-8-sig",
            dtype="string" if preserve_text else dict.fromkeys(text_columns, "string"),
            keep_default_na=False, na_values=[""], skip_blank_lines=False,
        )
    except (UnicodeError, csv.Error, pd.errors.ParserError) as exc:
        raise ValueError(f"Source {table_id!r} must be a valid UTF-8 CSV.") from exc
    return frame, hashlib.sha256(snapshot).hexdigest()


def _instants(frame, column, table_id):
    values = frame[column]
    if not values.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].+)?", na=False).all():
        raise ValueError(f"Source {table_id!r} column {column!r} requires ISO dates or timestamps.")
    try:
        # Compare UTC nanoseconds. A timestamp cast to microseconds could admit a late release.
        return pd.to_datetime(values, format="ISO8601", utc=True).astype("datetime64[ns, UTC]").astype("int64")
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Source {table_id!r} column {column!r} has an invalid timestamp.") from exc


def _join_keys(frame, columns, table_id):
    keys = {}
    for index, column in enumerate(columns):
        values = frame[column]
        if values.isna().any() or values.str.strip().eq("").any():
            raise ValueError(f"Source {table_id!r} has missing values in join key {column!r}.")
        keys[f"key{index}"] = values
    return keys


def build_asof_view(
    base_path: str | Path,
    external_sources: Sequence[AsOfSource],
    *,
    origin_col: str = "origin",
    base_table_id: str = "base",
    preserve_base_text: bool = False,
) -> AsOfView:
    """Return one keyed ASOF view in base row order, plus original CSV hashes and lineage.

    Supply only the local base rows approved for the current development or holdout
    scope. For each source, include its latest applicable edition as of each base
    origin, with missing external values where no edition was available. The result
    always includes the matched publication column and carries explicitly selected
    features as ``<table_id>__<column>``. Keys retain their CSV text. ISO dates and
    offset-free timestamps use UTC. Ambiguous duplicate editions are rejected.
    """
    import duckdb

    sources = tuple(external_sources)
    table_ids = [base_table_id, *(source.table_id for source in sources)]
    if any(not isinstance(name, str) or not ROW_ID.fullmatch(name) for name in table_ids):
        raise ValueError("ASOF sources need valid table identifiers.")
    if not sources or len({name.casefold() for name in table_ids}) != len(table_ids):
        raise ValueError("Provide at least one external source and distinct ASOF table identifiers.")
    for source in sources:
        if len(source.left_on) != len(source.right_on) or any(
            len(set(columns)) != len(columns)
            for columns in (source.left_on, source.right_on, source.columns)
        ):
            raise ValueError(f"Source {source.table_id!r} needs distinct, paired ASOF key columns and unique projections.")

    base_keys = tuple(dict.fromkeys(key for source in sources for key in source.left_on))
    base, base_hash = _read_source(
        base_path, base_table_id, (*base_keys, origin_col), preserve_text=preserve_base_text,
    )
    if base.empty:
        raise ValueError("The ASOF base ledger must contain data rows.")
    base_binding = pd.DataFrame({
        "input_order": range(len(base)),
        "origin_ns": _instants(base, origin_col, base_table_id),
        **_join_keys(base, base_keys, base_table_id),
    })

    hashes = {base_table_id: base_hash}
    joins, selections, output_names, lineage = [], [], [], []
    seen_names = {name.casefold() for name in base.columns}
    # DuckDB sees only registered frames. Lock the settings and prevent disk spill.
    config = {
        "enable_external_access": "false",
        "autoinstall_known_extensions": "false",
        "autoload_known_extensions": "false",
        "lock_configuration": "true",
        "temp_directory": "",
    }
    with duckdb.connect(database=":memory:", config=config) as connection:
        connection.register("ledger", base_binding)
        for index, source in enumerate(sources):
            name, clock = source.table_id, source.available_on_col
            external, hashes[name] = _read_source(source.path, name, (*source.right_on, clock))
            if source.expected_sha256 is not None and hashes[name] != source.expected_sha256:
                raise ValueError(f"ASOF source {name!r} differs from its expected SHA-256.")
            if missing := set(source.columns) - set(external.columns):
                raise ValueError(f"Source {name!r} is missing projected columns {sorted(missing)}.")
            projection = tuple(dict.fromkeys((clock, *source.columns)))
            output = {column: f"{name}__{column}" for column in projection}
            normalized_names = {column.casefold() for column in output.values()}
            if normalized_names & seen_names:
                raise ValueError(f"ASOF output columns for {name!r} collide with existing columns.")
            seen_names.update(normalized_names)

            keys = _join_keys(external, source.right_on, name)
            binding = pd.DataFrame({
                **keys,
                "available_ns": _instants(external, clock, name),
                **{f"value{i}": external[column] for i, column in enumerate(projection)},
            })
            if binding.duplicated(subset=[*keys, "available_ns"]).any():
                raise ValueError(f"Source {name!r} has duplicate key and publication instants.")
            alias = f"edition{index}"
            connection.register(alias, binding)
            # Only private ordinal identifiers reach SQL. Paths, headers and values stay out of SQL text.
            conditions = [
                f"ledger.key{base_keys.index(key)} = {alias}.key{i}"
                for i, key in enumerate(source.left_on)
            ]
            operator = "<" if source.strict_before else "<="
            conditions.append(f"{alias}.available_ns {operator} ledger.origin_ns")
            joins.append(f"ASOF LEFT JOIN {alias} ON " + " AND ".join(conditions))
            selections.extend(f"{alias}.value{i}" for i in range(len(projection)))
            output_names.extend(output.values())
            lineage.append({
                "base_table_id": base_table_id,
                "table_id": name,
                "join_type": "ASOF LEFT JOIN",
                "left_on": list(source.left_on),
                "right_on": list(source.right_on),
                "origin_col": origin_col,
                "available_on_col": clock,
                "availability_condition": f"{name}.{clock} {operator} {base_table_id}.{origin_col}",
                "output_columns": output,
            })
        sql = f"SELECT {', '.join(selections)} FROM ledger {' '.join(joins)} ORDER BY ledger.input_order"
        lookup = connection.execute(sql).fetchdf()
    lookup.columns = output_names
    for source, join in zip(sources, lineage, strict=True):
        published = join["output_columns"][join["available_on_col"]]
        matched = lookup[published].notna()
        join["matched_rows"] = int(matched.sum())
        join["unmatched_rows"] = len(base) - join["matched_rows"]
        available = _instants(lookup.loc[matched], published, source.table_id)
        origins = base_binding.loc[matched, "origin_ns"]
        violations = available >= origins if source.strict_before else available > origins
        join["future_leakage_rows"] = int(violations.sum())
        if join["future_leakage_rows"]:
            raise ValueError(f"ASOF source {source.table_id!r} violated its availability cutoff.")
    return AsOfView(pd.concat([base, lookup], axis=1), hashes, tuple(lineage))
