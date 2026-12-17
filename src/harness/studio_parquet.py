"""Import chosen desktop tables into one ordered, disk-backed Studio table."""

import csv
import os
from pathlib import Path
import shutil
import stat
import tempfile

import duckdb

from ._artifact_io import ArtifactIntegrityError, require_plain
from ._resources import plan_resources
from .studio_data import (_DATE_VALUE, _ID_NAME, _INCOMPATIBLE_TABLES,
                          _DataError, _csv_delimiter, _excel_rows, _lookup_columns, _validated_rows)
from .studio_progress import watch_copy


class TableResourceError(ValueError):
    """Storage problems are not fixable by asking the provider for another schema."""


class TableMemoryError(TableResourceError):
    memory_exhausted = True


def _stage_excel(source, dest, warnings):
    try:
        with source.open("rb") as book, dest.open("x", encoding="utf-8", newline="") as out:
            rows = _excel_rows(book, warnings, streaming=True)
            csv.writer(out).writerows(_validated_rows(rows))
    except (_DataError, OSError, MemoryError):
        raise
    except Exception:
        raise _DataError("엑셀을 읽지 못했습니다. 암호가 없는 XLSX 또는 UTF-8 CSV로 저장하세요.") from None


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _header(path):
    # DuckDB silently renames duplicate headers. Read only the header here.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        delimiter = _csv_delimiter(stream)
        skipped = 0
        while True:
            line = stream.readline(1_100_000)
            skipped += 1
            if not line or len(line) == 1_100_000:
                raise _DataError("열 이름이 없거나 너무 깁니다.")
            if line.strip():
                break
    names = [name.strip() for name in next(csv.reader([line], delimiter=delimiter, strict=True))]
    if len(names) > 1024 or any(len(name) > 256 or "\x00" in name for name in names):
        raise _DataError("열은 1,024개, 이름은 한 줄 256자까지 지원합니다.")
    if not all(names) or len(set(map(str.casefold, names))) != len(names):
        raise _DataError("첫 행의 열 이름이 비었거나 중복됐습니다. 대소문자만 다른 이름도 확인하세요.")
    return names, skipped, delimiter


def _scan(path, names, skipped, delimiter):
    # All values stay textual until a later training step explicitly converts them.
    values = ", ".join(map(_quote, names))
    sql = f"""SELECT * FROM read_csv($path, auto_detect=false, header=false, skip=$skip, delim=$delimiter,
              compression='none', columns=$columns, force_not_null=$names, hive_partitioning=false)
              WHERE CASE WHEN contains(concat({values}), chr(0)) THEN error('studio_nul')
                         ELSE trim(concat({values})) <> '' END"""
    args = dict(path=str(path), skip=skipped, delimiter=delimiter, columns=dict.fromkeys(names, "VARCHAR"), names=names)
    return sql, args


def _bad_key(db, source, name, params=None):
    col = _quote(name)
    return db.execute(
        rf"""SELECT 1 FROM {source} GROUP BY {col}
             HAVING regexp_full_match({col}, '[\s\p{{Z}}]*') OR count(*)>1 LIMIT 1""", params
    ).fetchone()


def _combine(db, paths, warnings, join_keys=None):
    base, skipped, delimiter = _header(paths[0])
    scan, args = _scan(paths[0], base, skipped, delimiter)
    if len(paths) == 1:
        return scan, args, base

    output = list(base)
    references = []
    for index, path in enumerate(paths[1:]):
        names, skip, delimiter = _header(path)
        other, params = _scan(path, names, skip, delimiter)
        same = join_keys is None and set(names) == set(base)
        if index == 0:
            append = same
            if append and not db.execute("CREATE TEMP TABLE stacked AS " + scan, args).fetchone()[0]:
                raise _DataError("첫 파일에 데이터 행이 없습니다.")
        elif same != append:
            raise _DataError("행을 이어 붙일 파일과 열을 추가할 파일은 함께 선택할 수 없습니다.")
        if append:
            if not db.execute("INSERT INTO stacked BY NAME " + other, params).fetchone()[0]:
                raise _DataError("데이터 행이 없는 파일이 있습니다.")
            continue

        left, right, keep_unmatched = _lookup_columns(base, names, join_keys[index] if join_keys else None)
        extra = [name for name in names if name != right]
        if set(map(str.casefold, output)).intersection(map(str.casefold, extra)) or len(output) + len(extra) > 1024:
            raise _DataError("합친 열 이름이 중복되거나 열 개수가 1,024개를 넘습니다.")
        output.extend(extra)
        table = f"ref{index}"
        if not db.execute(f"CREATE TEMP TABLE {table} AS " + other, params).fetchone()[0]:
            raise _DataError("데이터 행이 없는 파일이 있습니다.")
        if _bad_key(db, table, right):
            raise _DataError(f"연결할 파일의 ‘{right}’ 열에 빈 값이나 중복 값이 있습니다.")
        references.append((table, left, right, extra, keep_unmatched))

    if append:
        warnings.append(f"열 이름이 같은 파일 {len(paths)}개의 행을 순서대로 이어 붙였습니다.")
        return "SELECT * FROM stacked", {}, output

    # Joins can reorder input even with preserve_insertion_order enabled.
    seq = "_studio_order"
    while seq in set(map(str.casefold, base)):
        seq += "_"
    fields, joins, missing = [f"b.* EXCLUDE ({seq})"], [], []
    for table, left, right, extra, keep_unmatched in references:
        quote_right = _quote(right)
        fields.extend(f"COALESCE({table}.{_quote(name)}, '') AS {_quote(name)}" for name in extra)
        joins.append(f"LEFT JOIN {table} ON b.{_quote(left)}={table}.{quote_right}")
        if not keep_unmatched:
            missing.append(f"{table}.{quote_right} IS NULL")
    checked = f"WHERE CASE WHEN {' OR '.join(missing)} THEN error('studio_missing_key') ELSE true END" if missing else ""
    sql = f"""SELECT {', '.join(fields)}
              FROM (SELECT *, row_number() OVER () AS {seq} FROM ({scan})) b
              {' '.join(joins)}
              {checked}
              ORDER BY b.{seq}"""
    keys = ", ".join(left for _, left, _, _, _ in references)
    warnings.append(f"기준 파일의 행을 유지하고 {keys} 열로 파일 {len(paths)}개를 연결했습니다.")
    if any(keep for _, _, _, _, keep in references):
        warnings.append("일치하는 보조 기록이 없는 기준 행도 유지하고, 연결할 수 없는 값은 비워 둡니다.")
    return sql, args, output


def _profile(db, table, columns, rows, warnings):
    source = "read_parquet(?, hive_partitioning=false)"
    head = db.execute(f"SELECT * FROM {source} LIMIT 100", [str(table)]).fetchall()
    dates, ids = [], []
    for i, name in enumerate(columns):
        sample = [row[i].strip() for row in head]
        if any(_DATE_VALUE.fullmatch(value) for value in sample):
            dates.append(name)
        if _ID_NAME.search(name) and all(sample) and len(set(sample)) == len(sample):
            if not _bad_key(db, source, name, [str(table)]):
                ids.append(name)
    return dict(columns=columns, rows=rows, dates=dates, ids=ids, warnings=warnings)


def prepare_parquet(sources: list[Path], dest: Path, *, join_keys=None) -> dict:
    """Use a private spill directory and publish only after full validation."""
    if not sources:
        raise ValueError("CSV 또는 엑셀(.xlsx) 파일을 선택하세요.")
    if join_keys is not None and (not join_keys or len(join_keys) != len(sources) - 1):
        raise _DataError(_INCOMPATIBLE_TABLES)
    try:
        paths = []
        for path in sources:
            if path.suffix.lower() not in {".csv", ".xlsx"} or path.anchor.startswith(("\\\\", "//")):
                raise _DataError("로컬 디스크의 UTF-8 CSV 또는 엑셀(.xlsx) 파일을 선택하세요.")
            if not stat.S_ISREG(require_plain(path).st_mode):
                raise _DataError("일반 파일을 선택하세요.")
            paths.append(path.resolve(strict=True))
        if dest.resolve() in paths:
            raise _DataError("원본 파일과 다른 저장 위치가 필요합니다.")

        warnings = []
        with tempfile.TemporaryDirectory(dir=dest.parent.resolve()) as folder:
            for index, path in enumerate(paths):
                if path.suffix.lower() == ".xlsx":
                    paths[index] = Path(folder) / f"sheet-{index}.csv"
                    _stage_excel(path, paths[index], warnings)
                elif "[" in str(path):
                    # DuckDB treats brackets as filename patterns, even in bound paths.
                    paths[index] = Path(folder) / f"source-{index}.csv"
                    shutil.copyfile(path, paths[index])
            staged = Path(folder) / "table.parquet"
            plan = plan_resources(0, 0, size_bytes=sum(p.stat().st_size for p in paths))
            config = dict(threads=str(min(4, plan.threads)),
                          memory_limit=f"{plan.memory_mb}MB", temp_directory=folder, preserve_insertion_order="true",
                          autoinstall_known_extensions="false", autoload_known_extensions="false")
            with duckdb.connect(config=config) as db:
                db.execute("SET allowed_paths = ?", [[str(p) for p in [*paths, staged]]])
                db.execute("SET enable_external_access = false")
                sql, args, columns = _combine(db, paths, warnings, join_keys)
                with watch_copy(db):
                    rows = db.execute(f"COPY ({sql}) TO $dest (FORMAT PARQUET, COMPRESSION ZSTD)",
                                      dict(args, dest=str(staged))).fetchone()[0]
                if not rows:
                    raise _DataError("열 이름과 데이터가 한 행 이상 있는 파일을 선택하세요.")
                profile = _profile(db, staged, columns, rows, warnings)
            os.replace(staged, dest)
            return profile
    except _DataError:
        raise
    except (MemoryError, duckdb.OutOfMemoryException):
        raise TableMemoryError("자료를 정리할 메모리가 부족해요. 다른 작업을 종료한 뒤 다시 시도하세요.") from None
    except (OSError, ArtifactIntegrityError, duckdb.IOException):
        raise TableResourceError("자료를 저장하거나 읽지 못했어요. 저장 공간과 파일 접근 권한을 확인하세요.") from None
    except (csv.Error, UnicodeError, duckdb.Error) as error:
        if str(error).startswith("Invalid Input Error: studio_missing_key"):
            raise ValueError("기준 파일의 공통 열에 연결할 수 없는 값이 있습니다.") from None
        raise ValueError("CSV의 UTF-8 인코딩, 구분 기호와 행마다 열 개수가 맞는지 확인하세요.") from None
