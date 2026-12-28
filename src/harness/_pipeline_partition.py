"""Reserve evaluation rows before any role receives dataset context."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import hashlib
import io
from pathlib import Path
import re

import pandas as pd

from ._artifact_io import read_artifact_bytes, require_plain, sha256
from .source_intake_reservation import SourceIntakeLedger, SourceIntakeReceipt
from .evaluator_failure import safe_overlap_kind
from .model_lab._referee_data import (
    MaturityLag, _DERIVED_TARGET_ON, _names, _period_end, _target_maturity_days, _target_maturity_times, _timestamp, _timestamp_series,
    check_ranking_query_partition, validate_static_ranking_split,
)


_STATIC_MODES = frozenset({"kfold", "group_kfold", "stratified_kfold"})


@dataclass(frozen=True)
class ReservedDataset:
    development_path: Path
    holdout_path: Path | None
    holdout_sha256: str
    time_column: str | None
    holdout_start: str | None
    metadata: dict

    def __post_init__(self):
        # None is reserved for an explicit, host-verified metadata-only mode.
        # This DTO is not itself proof of the receipt; the trusted partition
        # entrypoint verifies the pinned intake ledger before constructing it.
        descriptor_only = self.metadata.get("external_holdout_descriptor_only") is True
        if self.holdout_path is None:
            receipt = self.metadata.get("source_intake_receipt_sha256")
            if (not descriptor_only or self.metadata.get("external_holdout_deferred") is not True
                    or self.metadata.get("supplied_holdout") is not True
                    or self.metadata.get("holdout_rows") is not None
                    or self.metadata.get("holdout_sha256") != self.holdout_sha256
                    or not isinstance(self.holdout_sha256, str) or not re.fullmatch("[0-9a-f]{64}", self.holdout_sha256)
                    or not isinstance(receipt, str) or not re.fullmatch("[0-9a-f]{64}", receipt)):
                raise ValueError("A missing Holdout path requires a verified descriptor-only partition.")
        elif descriptor_only:
            raise ValueError("Descriptor-only external Holdout cannot have a research-workspace path.")


def index_observations(partition: ReservedDataset) -> ReservedDataset:
    """Derive row keys or calendar coordinates without changing the seal or membership."""
    temporal = partition.metadata["strategy"] == "chronological"
    if (partition.holdout_path is None or partition.metadata["strategy"] not in {"kfold", "chronological"}
            or partition.metadata["supplied_holdout"]):
        raise ValueError("Indexing requires an internally split static or dated dataset.")
    with partition.development_path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    names = {c.casefold() for c in header}
    metadata = dict(partition.metadata, holdout_identity_sha256=partition.holdout_sha256)

    def unique(name):
        while name.casefold() in names:
            name = "auto_" + name
        return name

    if temporal:
        origin = metadata["origin_column"]
        position = header.index(origin)
        fields = [unique("calendar_month"), unique("calendar_iso_weekday")]
        metadata["calendar_inputs"] = dict(zip(fields, ("month", "iso_weekday"), strict=True))

        def indexed(rows):
            for row in rows:
                row[position] = _period_end(row[position])
                day = _timestamp(row[position], origin)
                yield [day.month, day.isoweekday(), *row]
    else:
        fields = [unique("observation_id")]
        metadata["observation_key"] = fields[0]

        def indexed(rows):
            for i, row in enumerate(rows, 1):
                yield [i, *row]
    paths = {}
    for kind, path in (("development", partition.development_path), ("holdout", partition.holdout_path)):
        dest = path.with_name(f"{kind}_indexed.csv")
        with path.open("rb") as raw, dest.open("x", encoding="utf-8", newline="") as target:
            if hashlib.file_digest(raw, "sha256").hexdigest() != metadata[f"{kind}_sha256"]:
                raise ValueError("Partition changed before indexing.")
            raw.seek(0)
            with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as source:
                rows = csv.reader(source, strict=True)
                if next(rows) != header:
                    raise ValueError("Mismatched partition columns.")
                writer = csv.writer(target)
                writer.writerow([*fields, *header])
                writer.writerows(indexed(rows))
        with dest.open("rb") as stream:
            metadata[f"{kind}_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        paths[f"{kind}_path"] = dest
    return replace(partition, **paths, holdout_sha256=metadata["holdout_sha256"], metadata=metadata)


def group_development_copies(partition: ReservedDataset) -> ReservedDataset:
    """Keep repeated source rows together within development without exposing a new predictor."""
    from array import array

    columns = partition.metadata.get("duplicate_group_columns")
    if partition.holdout_path is None and (columns or partition.metadata.get("duplicate_unit_col")):
        raise ValueError("Descriptor-only external Holdout cannot transform duplicate-group partitions.")
    if not columns or partition.metadata.get("duplicate_unit_col"):
        return partition
    source = partition.development_path
    with source.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != partition.metadata["development_sha256"]:
            raise ValueError("Development data changed before grouping duplicate rows.")
        raw.seek(0)
        with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
            records = csv.reader(stream, strict=True)
            header = next(records)
            positions = [header.index(name) for name in columns]
            # Keep only fixed-size signatures in memory, never all source records.
            groups, units = {}, array("Q")
            for row in records:
                key = hashlib.sha256(repr(tuple(row[i] for i in positions)).encode()).digest()
                units.append(groups.setdefault(key, len(groups)))
            repeats = len(units) - len(groups)
            if not repeats:
                return partition
            del groups
            name = "duplicate_unit"
            while name.casefold() in {field.casefold() for field in header}:
                name = "auto_" + name
            stream.seek(0)
            records = csv.reader(stream, strict=True)
            next(records)
            dest = source.with_name("development_grouped.csv")
            with dest.open("x", encoding="utf-8", newline="") as target:
                writer = csv.writer(target)
                writer.writerow([*header, name])
                writer.writerows([*row, unit] for row, unit in zip(records, units, strict=True))
    with dest.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return replace(partition, development_path=dest, metadata=dict(
        partition.metadata, duplicate_unit_col=name, development_duplicate_rows=repeats, development_sha256=digest,
    ))


def _parse_csv(data: bytes) -> tuple[list[str], list[list[str]]]:
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or any(not name.strip() for name in header):
            raise ValueError("Partition input requires a header with unique nonempty column names.")
        records = [row for row in reader if row]
        if not records or any(len(row) != len(header) for row in records):
            raise ValueError("Partition input requires data rows matching the header width.")
        return header, records
    except (UnicodeError, csv.Error):
        raise ValueError("Partition input must be a valid UTF-8 CSV.") from None


def _csv_bytes(header: list[str], records: list[list[str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(records)
    return stream.getvalue().encode("utf-8")


def _column(header: list[str], records: list[list[str]], name: str) -> list[str]:
    if name not in header:
        raise ValueError(f"Partition input is missing registered column {name!r}.")
    position = header.index(name)
    return [row[position] for row in records]


def _times(header: list[str], records: list[list[str]], name: str) -> pd.Series:
    values = pd.Series(_column(header, records, name), dtype="object", name=name)
    return _timestamp_series(values, nullable=False)


def _settlement_times(header, records, origin_column, target_on_column, maturity_days):
    if _DERIVED_TARGET_ON in header:
        raise ValueError(f"Input data cannot contain the reserved outcome clock {_DERIVED_TARGET_ON!r}.")
    origins = _times(header, records, origin_column)
    settlements = _times(header, records, target_on_column) if maturity_days is None else None
    return _settlements(origins, settlements, maturity_days)


def _settlements(origins, settlements, maturity_days):
    if maturity_days is not None:
        return _target_maturity_times(origins, maturity_days)
    if settlements.lt(origins).any():
        raise ValueError("Outcome times must occur on or after their origin.")
    return settlements


def _keys(header: list[str], records: list[list[str]], name: str, *, unique: bool = False) -> list[str]:
    values = _column(header, records, name)
    if any(not value.strip() for value in values) or (unique and len(set(values)) != len(values)):
        requirement = "present and unique" if unique else "present"
        raise ValueError(f"Partition identifiers in {name!r} must be {requirement}.")
    return values


def _holdout_count(total: int) -> int:
    if total < 2:
        raise ValueError("Partitioning needs at least two distinct split units.")
    return (total + 4) // 5


def _static_mask(keys: list[str]) -> list[bool]:
    # Fixed namespace keeps assignment reproducible across processes and Python versions.
    ordered = sorted(set(keys), key=lambda key: (sha256(f"pipeline-holdout-v1:{key}".encode()), key))
    held = set(ordered[:_holdout_count(len(ordered))])
    return [key in held for key in keys]


def _input_vectors(header, records, columns):
    positions = [header.index(name) for name in columns]
    return (tuple(row[i] for i in positions) for row in records)


def _duplicate_units(header, records, columns, keys):
    # Stable representative per vector. A unique row keeps its previous split key.
    representative = {}
    for vector, key in zip(_input_vectors(header, records, columns), keys, strict=True):
        representative[vector] = min(key, representative.get(vector, key))
    return [representative[vector] for vector in _input_vectors(header, records, columns)]


def _partition_paths(run_dir: Path) -> tuple[Path, Path]:
    split_dir = run_dir / "05_splits"
    private_dir = run_dir / "private"
    for directory in (run_dir, split_dir, private_dir):
        directory.mkdir(parents=True, exist_ok=True)
        require_plain(directory)
    return split_dir / "development.csv", private_dir / "holdout.csv"


def _write_partitions(run_dir: Path, development: bytes, holdout: bytes) -> tuple[Path, Path]:
    development_path, holdout_path = _partition_paths(run_dir)
    created = []
    try:
        for path, data in ((holdout_path, holdout), (development_path, development)):
            with path.open("xb") as stream:
                created.append(path)
                stream.write(data)
    except OSError:
        for path in created:
            path.unlink()
        raise
    return development_path, holdout_path


def _deferred_external_inputs(partition, holdout_path, recipe, report):
    """Bind the external source and its exact raw development CSV to the frozen run.

    No sealed input is opened by this check. The raw development bytes are needed
    for overlap checks even when the frozen policy only retains Search rows.
    """
    if (not isinstance(partition, ReservedDataset)
            or partition.metadata.get("external_holdout_deferred") is not True
            or partition.metadata.get("external_holdout_descriptor_only") is True
            or partition.holdout_path is None or holdout_path is None
            or partition.holdout_path != Path(holdout_path)
            or partition.holdout_sha256 != recipe.holdout_sha256
            or partition.metadata["holdout_sha256"] != recipe.holdout_sha256):
        raise ValueError("Deferred external Holdout differs from the frozen registration.")
    if recipe.duplicate_unit_col or recipe.holdout_identity_sha256 not in (None, recipe.holdout_sha256):
        raise ValueError("A transformed external partition requires separate sealed validation.")
    strategy = "chronological" if recipe.chronological else "group_kfold" if recipe.split_mode == "group_kfold" else "kfold"
    if (partition.metadata["strategy"] != strategy
            or (recipe.chronological and (
                _timestamp(partition.holdout_start, "holdout_start") != recipe.holdout_start
                or partition.time_column != recipe.cohort_column))):
        raise ValueError("Deferred external Holdout has a different frozen split boundary.")
    development = read_artifact_bytes(partition.development_path)
    if sha256(development) != report.get("development_sha256") or sha256(development) != partition.metadata["development_sha256"]:
        raise ValueError("Deferred external Holdout requires the exact frozen development CSV.")
    return development


class PartitionOverlapError(ValueError):
    """The registered source populations intersect; remains a ValueError.

    The optional fixed kind identifies the first failing existing check only.
    It is not a row example, population count or permission to reopen data.
    Legacy callers without a known kind retain the generic overlap failure.
    """

    def __init__(self, *args, overlap_kind=None):
        super().__init__(*args)
        self.overlap_kind = safe_overlap_kind(overlap_kind)


def _validate_supplied_csv(development, held, header, records, *, auxiliary, row_ids,
                           row_id_column, strategy, groups, group_column, static_ranking,
                           times, time_column, cutoff, origin_column, target_on_column, maturity_days):
    """Shared raw partition checks, independent of the caller's ownership/access policy."""
    if development == held:
        raise PartitionOverlapError("Development input matches the held-out CSV.",
                                    overlap_kind="identical_content")
    held_header, held_records = _parse_csv(held)
    if set(header) - auxiliary != set(held_header) - auxiliary:
        raise ValueError("Development and held-out CSVs must have the same columns.")
    if row_ids is not None and set(row_ids).intersection(_keys(held_header, held_records, row_id_column, unique=True)):
        raise PartitionOverlapError("Development and holdout share registered row IDs.",
                                    overlap_kind="registered_row_ids")
    if strategy == "chronological":
        held_times = _times(held_header, held_records, time_column)
        _settlement_times(held_header, held_records, origin_column, target_on_column, maturity_days)
        if cutoff is None:
            cutoff = held_times.min()
        if times.ge(cutoff).any() or held_times.lt(cutoff).any():
            raise PartitionOverlapError("Supplied CSVs cross the registered holdout time boundary.",
                                        overlap_kind="time_boundary")
    elif strategy == "group_kfold":
        held_groups = _keys(held_header, held_records, group_column)
        if static_ranking:
            check_ranking_query_partition(groups, held_groups, boundary="Development and Holdout")
        elif set(groups).intersection(held_groups):
            raise PartitionOverlapError("Development and holdout share registered groups.",
                                        overlap_kind="registered_groups")
    elif row_ids is None:
        comparable = [name for name in header if name not in auxiliary]
        held_values = set(_input_vectors(held_header, held_records, comparable))
        if any(row in held_values for row in _input_vectors(header, records, comparable)):
            raise PartitionOverlapError("Development and holdout share CSV rows. Register distinct row IDs for repeated observations.",
                                        overlap_kind="identical_rows")
    return held_header, held_records, cutoff


def _validate_deferred_external(development, held, recipe):
    """Validate raw partitions using the frozen recipe, after the judge's first-open claim."""
    header, records = _parse_csv(development)
    _validate_supplied_csv(
        development, held, header, records, auxiliary=set(recipe.auxiliary_target_cols),
        row_ids=_keys(header, records, recipe.row_id_col, unique=True) if recipe.row_id_col else None,
        row_id_column=recipe.row_id_col, strategy=recipe.split_mode,
        groups=_keys(header, records, recipe.group_col) if recipe.group_col else None,
        group_column=recipe.group_col, static_ranking=recipe.static_ranking,
        times=_times(header, records, recipe.cohort_column) if recipe.chronological else None,
        time_column=recipe.cohort_column, cutoff=recipe.holdout_start, origin_column=recipe.origin_col,
        target_on_column=recipe.target_on_col, maturity_days=recipe.target_maturity_days,
    )


def partition_dataset(
    dataset_path: Path,
    run_dir: Path,
    *,
    target: str | None = None,
    auxiliary_target_cols: list[str] | tuple[str, ...] = (),
    time_column: str | None = None,
    origin_column: str | None = None,
    group_column: str | None = None,
    row_id_column: str | None = None,
    duplicate_group_columns: list[str] | None = None,
    target_on_column: str | None = None,
    target_maturity_days: MaturityLag | None = None,
    holdout_start: str | None = None,
    holdout_path: Path | None = None,
    holdout_sha256: str | None = None,
    split_mode: str | None = None,
    task: str | None = None,
    defer_external_holdout: bool = False,
    external_holdout_receipt: SourceIntakeReceipt | None = None,
    external_holdout_ledger: SourceIntakeLedger | None = None,
) -> ReservedDataset:
    """Reserve rows before intake.

    Explicit descriptor-only mode is trusted evaluator host input, not a
    research role option. It verifies custody metadata against an existing
    pinned source-intake store and preserves all supplied TRAIN bytes without
    resolving/materializing a Holdout file. It grants no scoring authority.
    """
    dataset_path = Path(dataset_path)
    descriptor_only = external_holdout_receipt is not None or external_holdout_ledger is not None
    receipt_sha256 = None
    if descriptor_only:
        if (not isinstance(external_holdout_receipt, SourceIntakeReceipt)
                or not isinstance(external_holdout_ledger, SourceIntakeLedger)
                or defer_external_holdout is not True or holdout_path is not None
                or holdout_sha256 != external_holdout_receipt.normalized_sha256):
            raise ValueError("Descriptor-only external Holdout requires an exact normalized digest, receipt and pinned existing ledger; no path.")
        receipt_sha256 = external_holdout_ledger.verify_receipt(external_holdout_receipt)
        # Descriptor-only admission must never infer timing/split semantics
        # from TRAIN data. The trusted caller supplies the registered role
        # decision; no date-like values or arbitrary names choose a split.
        if split_mode not in {"chronological", *_STATIC_MODES}:
            raise ValueError("Descriptor-only external Holdout requires an explicit registered split mode.")
        if split_mode == "chronological" and (not time_column or not origin_column or not holdout_start):
            raise ValueError("Descriptor-only chronological Holdout requires explicit split clock, origin and registered holdout_start.")
        if duplicate_group_columns is not None:
            raise ValueError("Descriptor-only external Holdout cannot transform duplicate-group partitions.")
    if defer_external_holdout and holdout_path is not None:
        if not isinstance(holdout_sha256, str) or not re.fullmatch("[0-9a-fA-F]{64}", holdout_sha256):
            raise ValueError("Deferred external Holdout requires a registered SHA-256 before intake.")
        if Path(holdout_path).samefile(dataset_path):
            raise ValueError("Development input matches the sealed holdout.")
    parquet = dataset_path.suffix.casefold() == ".parquet"
    if parquet:
        if holdout_path is not None or descriptor_only:
            raise ValueError("A supplied holdout requires a CSV development input.")
        from ._parquet_partition import parquet_header, partition_parquet

        header = parquet_header(dataset_path)
    else:
        development = read_artifact_bytes(dataset_path)
        header, records = _parse_csv(development)
    if split_mode not in {None, "chronological", *_STATIC_MODES}:
        raise ValueError("Unsupported partition split mode.")
    if split_mode in _STATIC_MODES and (time_column is not None or holdout_start is not None):
        raise ValueError("Static partitioning cannot use a holdout time boundary.")
    if split_mode == "group_kfold" and group_column is None:
        raise ValueError("Grouped partitioning requires a registered group column.")
    if time_column is None and split_mode not in _STATIC_MODES and (
        split_mode == "chronological" or holdout_start is not None or group_column is None
    ):
        from .studio_data import _DATE_VALUE

        # Use only the shape of the values. An arbitrary field name is not a declaration
        # of a clock. The selected clock is parsed and validated for every row below.
        if parquet:
            from ._parquet_partition import clock_sample
            sample = clock_sample(dataset_path)
        else:
            sample = dict(zip(header, zip(*records[:256], strict=True), strict=True))
        candidates = [name for name, values in sample.items()
                      if name not in {target, target_on_column, row_id_column, group_column, _DERIVED_TARGET_ON}
                      and any(_DATE_VALUE.fullmatch((value or "").strip()) for value in values)]
        if origin_column is not None:
            candidates = [origin_column]
        if len(candidates) == 1:
            time_column = candidates[0]
        elif len(candidates) > 1:
            raise ValueError("Register the split clock in config when multiple date columns match.")
    chronological = time_column is not None
    if not chronological and (split_mode == "chronological" or holdout_start is not None):
        raise ValueError("A chronological holdout requires one registered time column.")
    origin_column = origin_column or time_column
    if target is not None and target in {time_column, origin_column, group_column, row_id_column, target_on_column}:
        raise ValueError("The outcome cannot serve as a partition key or timestamp.")
    if target is not None and target not in header:
        raise ValueError(f"Partition input is missing registered column {target!r}.")
    auxiliary = set(_names(auxiliary_target_cols, "auxiliary_target_cols"))
    if auxiliary and (chronological or not auxiliary <= set(header)
                      or auxiliary.intersection({target, group_column, row_id_column, origin_column, target_on_column})):
        raise ValueError("auxiliary_target_cols must name separate outcomes in a static development table.")

    use_groups = split_mode == "group_kfold" or (split_mode is None and group_column is not None)
    strategy = "chronological" if chronological else "group_kfold" if use_groups else "kfold"
    validate_static_ranking_split(task, strategy, group_column)
    if duplicate_group_columns is not None:
        if chronological or group_column is not None or target is None:
            raise ValueError("duplicate_group_columns requires a registered target and an ungrouped static split.")
        if (not isinstance(duplicate_group_columns, list) or not duplicate_group_columns
                or not all(isinstance(name, str) and name in header for name in duplicate_group_columns)
                or len(set(duplicate_group_columns)) != len(duplicate_group_columns)
                or {target, row_id_column, *auxiliary}.intersection(duplicate_group_columns)):
            raise ValueError("duplicate_group_columns must name unique input columns excluding target and row ID.")
    static_ranking = task == "ranking" and not chronological
    holdout_supplied = holdout_path is not None or descriptor_only
    deferred = holdout_supplied and defer_external_holdout
    if deferred:
        held_digests = {holdout_sha256.lower()}
        if descriptor_only:
            held_digests.add(external_holdout_receipt.raw_sha256)
        if sha256(development) in held_digests:
            raise ValueError("Development input matches the sealed holdout.")
        if duplicate_group_columns:
            raise ValueError("Deferred external Holdout cannot yet transform duplicate-group partitions.")
        if chronological and holdout_start is None:
            raise ValueError("Deferred chronological Holdout requires a registered holdout_start.")
    cutoff = None if holdout_start is None else _timestamp(holdout_start, "holdout_start")
    maturity_days = _target_maturity_days(target_maturity_days)
    if chronological:
        if target_on_column is None and maturity_days is None:
            raise ValueError("Chronological partitioning requires a settlement timestamp column or explicit target_maturity_days (0 for same-day outcomes).")
        if maturity_days is not None and target_on_column is not None:
            raise ValueError("Provide either target_on_column or target_maturity_days.")
        if target_on_column is not None and target_on_column in {time_column, origin_column}:
            raise ValueError("The settlement timestamp must be separate from the decision and split clocks.")
    elif target_on_column is not None or maturity_days is not None:
        raise ValueError("An outcome settlement timestamp or maturity lag requires chronological partitioning.")

    if target is None and strategy == "kfold" and not holdout_supplied and group_column is None:
        # Before intake there is no agreed target. A declared row identifier
        # distinguishes rows, not independent units. Keep exact non-ID copies
        # together without guessing predictors or discarding observations.
        duplicate_group_columns = [name for name in header if name != row_id_column and name not in auxiliary] or None

    if parquet:
        return partition_parquet(
            dataset_path, Path(run_dir), header, strategy=strategy, time_column=time_column,
            origin_column=origin_column, target_on_column=target_on_column, maturity_days=maturity_days,
            row_id_column=row_id_column, group_column=group_column, target=target, auxiliary=auxiliary,
            duplicate_group_columns=duplicate_group_columns, cutoff=cutoff, holdout_start=holdout_start,
            holdout_sha256=holdout_sha256,
        )

    groups = _keys(header, records, group_column) if group_column is not None else None
    row_ids = _keys(header, records, row_id_column, unique=True) if row_id_column is not None else None
    if chronological:
        times = _times(header, records, time_column)
        settlements = _settlement_times(header, records, origin_column, target_on_column, maturity_days)

    if deferred:
        # Never inspect or materialize the external file in the developer's
        # run directory. The registered digest is verified only by the judge.
        if chronological and (times.ge(cutoff).any() or settlements.ge(cutoff).any()):
            raise ValueError("Deferred external development must be partitioned and mature before the registered boundary.")
        held_records = None
    elif holdout_supplied:
        holdout = read_artifact_bytes(Path(holdout_path))
        if holdout_sha256 is not None and sha256(holdout) != holdout_sha256.lower():
            raise ValueError("Supplied holdout differs from the registered SHA-256.")
        held_header, held_records, cutoff = _validate_supplied_csv(
            development, holdout, header, records, auxiliary=auxiliary, row_ids=row_ids,
            row_id_column=row_id_column, strategy=strategy, groups=groups, group_column=group_column,
            static_ranking=static_ranking, times=times if chronological else None, time_column=time_column,
            cutoff=cutoff, origin_column=origin_column, target_on_column=target_on_column, maturity_days=maturity_days,
        )
    else:
        held_header = header
        if chronological:
            if cutoff is None:
                distinct = sorted(times.unique())
                cutoff = distinct[-_holdout_count(len(distinct))]
            mask = times.ge(cutoff)
            settlements = settlements.loc[~mask]
        else:
            keys = (groups if strategy == "group_kfold" else row_ids)
            if keys is None:
                keys = [str(index) for index in range(len(records))]
            if duplicate_group_columns:
                keys = _duplicate_units(header, records, duplicate_group_columns, keys)
            mask = _static_mask(keys)
        held_records = [row for row, held in zip(records, mask, strict=True) if held]
        records = [row for row, held in zip(records, mask, strict=True) if not held]
        if static_ranking:
            check_ranking_query_partition(_column(header, records, group_column),
                                          _column(header, held_records, group_column),
                                          boundary="Development and Holdout", source_keys=groups)
        holdout = _csv_bytes(header, held_records)
        if holdout_sha256 is not None and sha256(holdout) != holdout_sha256.lower():
            raise ValueError("Generated holdout differs from the registered SHA-256.")

    crossing_rows = 0
    if chronological:
        mature = settlements.lt(cutoff)
        crossing_rows = int((~mature).sum())
        records = [row for row, eligible in zip(records, mature, strict=True) if eligible]
    if not records or (not deferred and not held_records):
        raise ValueError("Reserved development and holdout must both contain eligible rows.")
    if not holdout_supplied or crossing_rows:
        development = _csv_bytes(header, records)

    boundary = (holdout_start or cutoff.isoformat()) if chronological else None
    digest = holdout_sha256.lower() if deferred else sha256(holdout)
    metadata = {
        "schema_version": "pipeline-partition.v1",
        "strategy": strategy,
        "supplied_holdout": holdout_supplied,
        "time_column": time_column,
        "target_on_column": target_on_column,
        "origin_column": origin_column,
        "target_maturity_days": maturity_days,
        "group_column": group_column,
        "holdout_start": boundary,
        "development_rows": len(records),
        "holdout_rows": None if deferred else len(held_records),
        "crossing_rows_excluded": crossing_rows,
        "development_sha256": sha256(development),
        "holdout_sha256": digest,
    }
    if deferred:
        split_dir = Path(run_dir) / "05_splits"
        for directory in (Path(run_dir), split_dir):
            directory.mkdir(parents=True, exist_ok=True)
            require_plain(directory)
        development_path = split_dir / "development.csv"
        with development_path.open("xb") as stream:
            stream.write(development)
        metadata["external_holdout_deferred"] = True
        if descriptor_only:
            metadata.update(external_holdout_descriptor_only=True, source_intake_receipt_sha256=receipt_sha256)
        return ReservedDataset(development_path, None if descriptor_only else Path(holdout_path),
                               digest, time_column, boundary, metadata)
    if not chronological and (target is not None or duplicate_group_columns):
        hidden = {row_id_column, group_column, target, *auxiliary}
        columns = duplicate_group_columns or [c for c in header if c not in hidden]
        if columns:
            seen = set(_input_vectors(header, records, columns))
            overlap = sum(vector in seen for vector in _input_vectors(held_header, held_records, columns))
            if duplicate_group_columns and overlap:
                raise ValueError("Development and holdout share inputs registered in duplicate_group_columns.")
            metadata.update(overlap_columns=columns, overlapping_holdout_rows=overlap,
                            duplicate_group_columns=duplicate_group_columns)
    development_path, sealed_path = _write_partitions(Path(run_dir), development, holdout)
    return ReservedDataset(development_path, sealed_path, digest, time_column, boundary, metadata)
