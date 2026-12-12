"""Build point-in-time views of approved local sources on the referee side."""

from collections.abc import Sequence
import csv
from dataclasses import dataclass
from datetime import UTC
import hashlib
import io
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from harness._service_dates import service_date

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
    effective_on: tuple[str, str] | None = None
    effective_timezone: str = "UTC"
    received_at_col: str | None = None
    text_columns: tuple[str, ...] = ()
    track_versions: bool = False
    require_offset: bool = False
    clock_kind: Literal["publication", "receipt"] = "publication"


@dataclass(frozen=True)
class AsOfView:
    frame: pd.DataFrame
    source_hashes: dict[str, str]
    join_lineage: tuple[dict, ...]


def _read_source(path, table_id, text_columns, *, preserve_text=False, expected_sha256=None):
    with Path(path).open("rb") as stream:
        snapshot = stream.read(MAX_BYTES + 1)
    if not 0 < len(snapshot) <= MAX_BYTES:
        raise ValueError(f"Invalid CSV source size for {table_id!r}.")
    digest = hashlib.sha256(snapshot).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"ASOF source {table_id!r} differs from its expected SHA-256.")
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
    return frame, digest


def _instants(frame, column, table_id, *, require_offset=False):
    values = frame[column]
    if require_offset and not values.str.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:\d{2})", na=False
    ).all():
        raise ValueError(f"Source {table_id!r} column {column!r} requires timezone-aware ISO timestamps.")
    if not values.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].+)?", na=False).all():
        raise ValueError(f"Source {table_id!r} column {column!r} requires ISO dates or timestamps.")
    try:
        # Compare UTC nanoseconds. A timestamp cast to microseconds could admit a late release.
        return pd.to_datetime(values, format="ISO8601", utc=True).astype("datetime64[ns, UTC]").astype("int64")
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Source {table_id!r} column {column!r} has an invalid timestamp.") from exc


def _local_days(values, timezone, table_id, column):
    try:
        zone = UTC if timezone == "UTC" else ZoneInfo(timezone)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise ValueError(f"Source {table_id!r} has an invalid IANA service timezone.") from error
    if not values.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].+)?", na=False).all():
        raise ValueError(f"Source {table_id!r} column {column!r} requires ISO dates or timestamps.")
    try:
        # Resolve each distinct key once. A date already denotes a civil day in the service.
        return values.map({value: service_date(value, zone).isoformat() for value in values.unique()}).astype("string")
    except (ValueError, OverflowError) as error:
        raise ValueError(f"Source {table_id!r} column {column!r} has an invalid effective day.") from error


def _join_keys(frame, bindings, table_id):
    keys = {}
    for index, (column, timezone) in enumerate(bindings):
        values = frame[column]
        if values.isna().any() or values.str.strip().eq("").any():
            raise ValueError(f"Source {table_id!r} has missing values in join key {column!r}.")
        keys[f"key{index}"] = _local_days(values, timezone, table_id, column) if timezone else values
    return keys


def _binding_keys(source):
    pairs = list(zip(source.left_on, source.right_on, strict=True))
    if source.effective_on and source.effective_on not in pairs:
        pairs.append(source.effective_on)
    return (
        tuple((left, source.effective_timezone if (left, right) == source.effective_on else None)
              for left, right in pairs),
        tuple((right, source.effective_timezone if (left, right) == source.effective_on else None)
              for left, right in pairs),
    )


def _selected_versions(selected, rows, published, received):
    versions = []
    for row, count in selected.value_counts(sort=False).sort_index().items():
        source_row = int(row)
        edition = rows.iloc[source_row - 1]
        versions.append({
            "source_row": source_row,
            "published_at": str(edition[published]) if published else None,
            "received_at": str(edition[received]) if received else None,
            "matched_rows": int(count),
        })
    return versions


def _received_editions(binding, keys, publication_ns, received_ns, table_id):
    clocks = ["published_ns", "received_ns"]
    editions = binding.assign(published_ns=publication_ns, received_ns=received_ns)
    if editions.duplicated(subset=[*keys, *clocks]).any():
        raise ValueError(f"Source {table_id!r} has duplicate key, publication and receipt instants.")
    # When multiple editions become available together, prefer the latest publication.
    order = [*keys, "available_ns", *clocks]
    editions = editions.sort_values(order, ascending=[True] * (len(keys) + 1) + [False, False])
    editions = editions.drop_duplicates(subset=[*keys, "available_ns"])
    published = editions["published_ns"]
    latest = editions.groupby(list(keys), sort=False)["published_ns"].cummax() if keys else published.cummax()
    # A late delivery of an older publication must not replace a more recent revision.
    return editions.loc[published == latest].drop(columns=clocks)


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
    features as ``<table_id>__<column>``. Raw keys retain their CSV text. Effective-day
    keys use the source service calendar. Offset-free publication and origin clocks
    use UTC. Ambiguous duplicate editions are rejected.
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

    bindings = [_binding_keys(source) for source in sources]
    base_keys = tuple(dict.fromkeys(key for left, _ in bindings for key in left))
    base, base_hash = _read_source(
        base_path, base_table_id, (*[column for column, _ in base_keys], origin_col), preserve_text=preserve_base_text,
    )
    if base.empty:
        raise ValueError("The ASOF base ledger must contain data rows.")
    base_binding = pd.DataFrame({
        "input_order": range(len(base)),
        "origin_ns": _instants(base, origin_col, base_table_id),
        **_join_keys(base, base_keys, base_table_id),
    })

    hashes = {base_table_id: base_hash}
    joins, selections, output_names, lineage, version_sources = [], [], [], [], {}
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
        for index, (source, (left_keys, right_keys)) in enumerate(zip(sources, bindings, strict=True)):
            name, clock = source.table_id, source.available_on_col
            received = source.received_at_col
            clock_columns = (clock, received) if received else (clock,)
            external, hashes[name] = _read_source(
                source.path, name, (*[column for column, _ in right_keys], *clock_columns, *source.text_columns),
                expected_sha256=source.expected_sha256,
            )
            if missing := set(source.columns) - set(external.columns):
                raise ValueError(f"Source {name!r} is missing projected columns {sorted(missing)}.")
            projection = tuple(dict.fromkeys((*clock_columns, *source.columns)))
            output = {column: f"{name}__{column}" for column in projection}
            normalized_names = {column.casefold() for column in output.values()}
            if normalized_names & seen_names:
                raise ValueError(f"ASOF output columns for {name!r} collide with existing columns.")
            seen_names.update(normalized_names)

            keys = _join_keys(external, right_keys, name)
            publication_ns = _instants(external, clock, name, require_offset=source.require_offset or received is not None)
            available_ns = publication_ns
            if received:
                received_ns = _instants(external, received, name, require_offset=True)
                available_ns = publication_ns.where(publication_ns >= received_ns, received_ns)
            binding = pd.DataFrame({
                **keys,
                "available_ns": available_ns,
                **{f"value{i}": external[column] for i, column in enumerate(projection)},
            })
            if source.track_versions:
                binding["source_row"] = range(1, len(external) + 1)
                version_sources[name] = external[list(clock_columns)]
            if received:
                binding = _received_editions(binding, keys, publication_ns, received_ns, name)
            elif binding.duplicated(subset=[*keys, "available_ns"]).any():
                raise ValueError(f"Source {name!r} has duplicate key and publication instants.")
            alias = f"edition{index}"
            connection.register(alias, binding)
            # Only private ordinal identifiers reach SQL. Paths, headers and values stay out of SQL text.
            conditions = [
                f"ledger.key{base_keys.index(key)} = {alias}.key{i}"
                for i, key in enumerate(left_keys)
            ]
            operator = "<" if source.strict_before else "<="
            conditions.append(f"{alias}.available_ns {operator} ledger.origin_ns")
            joins.append(f"ASOF LEFT JOIN {alias} ON " + " AND ".join(conditions))
            selections.extend(f"{alias}.value{i}" for i in range(len(projection)))
            output_names.extend(output.values())
            if source.track_versions:
                selections.append(f"{alias}.source_row")
                output_names.append(f"source_row_{index}")
            release = f"{name}.{clock}"
            if received:
                release = f"max({release}, {name}.{received})"
            lineage.append({
                "base_table_id": base_table_id,
                "table_id": name,
                "join_type": "ASOF LEFT JOIN",
                "left_on": [column for column, _ in left_keys],
                "right_on": [column for column, _ in right_keys],
                "origin_col": origin_col,
                "available_on_col": clock,
                "availability_condition": f"{release} {operator} {base_table_id}.{origin_col}",
                "output_columns": output,
            })
            if source.effective_on:
                lineage[-1]["effective_day"] = {
                    "left": source.effective_on[0], "right": source.effective_on[1],
                    "timezone": source.effective_timezone,
                }
        sql = f"SELECT {', '.join(selections)} FROM ledger {' '.join(joins)} ORDER BY ledger.input_order"
        lookup = connection.execute(sql).fetchdf()
    lookup.columns = output_names
    for index, (source, join) in enumerate(zip(sources, lineage, strict=True)):
        published = join["output_columns"][join["available_on_col"]]
        matched = lookup[published].notna()
        join["matched_rows"] = int(matched.sum())
        join["unmatched_rows"] = len(base) - join["matched_rows"]
        available = _instants(lookup.loc[matched], published, source.table_id)
        if source.received_at_col:
            received = join["output_columns"][source.received_at_col]
            received_ns = _instants(lookup.loc[matched], received, source.table_id)
            available = available.where(available >= received_ns, received_ns)
            join["received_at_col"] = source.received_at_col
        origins = base_binding.loc[matched, "origin_ns"]
        violations = available >= origins if source.strict_before else available > origins
        join["future_leakage_rows"] = int(violations.sum())
        if join["future_leakage_rows"]:
            raise ValueError(f"ASOF source {source.table_id!r} violated its availability cutoff.")
        if source.track_versions:
            selected = lookup.pop(f"source_row_{index}")
            published = source.available_on_col if source.clock_kind == "publication" else None
            received = source.received_at_col if published else source.available_on_col
            kind = "publication_and_receipt" if published and received else source.clock_kind
            edition_rule = (
                "Latest eligible publication, with receipt time ordering editions of the same publication."
                if published and received else f"Latest eligible {source.clock_kind} timestamp."
            )
            join.update(
                source_sha256=hashes[source.table_id], match_rate=join["matched_rows"] / len(base),
                missing_rows=join["unmatched_rows"],
                availability_clock_kind=kind, published_at_col=published, received_at_col=received,
                edition_rule=edition_rule,
                selected_versions=_selected_versions(
                    selected, version_sources[source.table_id], published, received,
                ),
            )
    return AsOfView(pd.concat([base, lookup], axis=1), hashes, tuple(lineage))
