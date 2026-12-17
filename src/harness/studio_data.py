"""Normalize a local upload before consultation without exposing its records."""

import csv
import io
import re
from datetime import date, time
from pathlib import Path
from zipfile import ZipFile

from ._artifact_io import read_artifact_bytes, write_atomic_bytes
from .studio_progress import current_upload, watch_rows


_MAX_BYTES = 70_000_000  # Also enforced by the artifact reader used for partitioning.
_INCOMPATIBLE_TABLES = ("파일을 한 표로 합칠 수 없어요. 열 구성이 같거나 공통 열이 하나이고 추가할 열이 있어야 해요. "
                        "서로 다른 분석은 프로젝트를 나눠 주세요.")
_DATE_VALUE = re.compile(r"\d{4}-(?:0[1-9]|1[0-2])|(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}/\d{1,2}/\d{4})(?:[ T].*)?")
_ID_NAME = re.compile(r"(?:^|[_ 가-힣-])(?i:id|key|no|uuid)$|ID$|Id$|번호$|식별자$|아이디$")


class _DataError(ValueError):
    """A message safe for display, without source records or paths."""


class _SizeLimit(_DataError):
    """A table that can be retried with the desktop disk-backed importer."""


def _csv_delimiter(stream):
    """Probe the first nonempty header without consuming records or guessing data types."""
    try:
        while True:
            line = stream.readline(1_100_000)
            if not line or len(line) == 1_100_000:
                raise _DataError("열 이름이 없거나 너무 깁니다.")
            if line.strip():
                break
        candidates = {}
        for delimiter in (",", ";", "\t", "|"):
            if delimiter not in line:
                continue
            try:
                names = next(csv.reader([line], delimiter=delimiter, strict=True))
            except csv.Error:
                continue
            if len(names) > 1:
                candidates[delimiter] = len(names)
        if len(candidates) <= 1:
            return next(iter(candidates), ",")
        # A literal separator in a name can make the header ambiguous.
        # Prefer the existing comma format when both interpretations fit.
        start = stream.tell()
        for delimiter, width in candidates.items():
            stream.seek(start)
            try:
                sample = csv.reader(iter(stream.readline, ""), delimiter=delimiter, strict=True)
                for row in sample:
                    if any(c.strip() for c in row) and len(row) != width:
                        break
                    if stream.tell() - start >= 65536:
                        return delimiter
                else:
                    return delimiter
            except csv.Error:
                continue
        raise _DataError("CSV 구분자가 일정하지 않습니다. 첫 행과 자료의 열 개수를 확인하세요.")
    finally:
        stream.seek(0)


def _csv_rows(data, warnings):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp949")
        warnings.append("한글 Windows 형식의 CSV를 UTF-8로 변환했습니다.")
    stream = io.StringIO(text, newline="")
    return watch_rows(csv.reader(stream, delimiter=_csv_delimiter(stream), strict=True), stream, len(text))


def _cell_text(cell):
    value = cell.value
    if value is None:
        return ""
    if cell.data_type in {"f", "e"}:
        raise _DataError("수식이나 오류가 있는 셀을 확인하고, 계산 결과를 값으로 붙여넣은 파일을 사용하세요.")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, int) and re.fullmatch(r"0{2,}", cell.number_format or ""):
        return str(value).zfill(len(cell.number_format))
    return str(value)


def _excel_rows(archive, warnings, *, streaming=False):
    from openpyxl import load_workbook

    progress = current_upload.get()
    sheet_ranges = []
    with ZipFile(archive) as packed:
        entries = packed.infolist()
        # Read-only worksheets stream row by row. Shared strings and workbook
        # metadata still have to fit in memory, even during a disk-backed import.
        total = sum(entry.file_size for entry in entries)
        sheets = sum(entry.file_size for entry in entries
                     if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", entry.filename))
        if len(entries) > 2000 or total - sheets > 200_000_000 or sheets > 4_000_000_000:
            raise _DataError("압축을 풀면 너무 큰 엑셀 파일입니다. 분석할 시트만 CSV로 저장하세요.")
        if not streaming and total > 200_000_000:
            raise _SizeLimit("압축을 풀면 너무 큰 엑셀 파일입니다. 분석할 시트만 CSV로 저장하세요.")
        for entry in entries:
            if entry.filename.lower().endswith((".xml", ".rels")):
                with packed.open(entry) as stream:
                    if progress and entry.filename.startswith("xl/worksheets/"):
                        sheet_ranges.append((archive.tell(), entry.compress_size))
                    tail = b""
                    for chunk in iter(lambda: stream.read(65536), b""):
                        chunk = tail + chunk.replace(b"\x00", b"")
                        if b"<!DOCTYPE" in chunk or b"<!ENTITY" in chunk:
                            raise _DataError("지원하지 않는 엑셀 문서입니다. CSV로 저장해 주세요.")
                        tail = chunk[-8:]
    book = load_workbook(archive, read_only=True, keep_links=False)
    try:
        for sheet in book.worksheets:
            # Formatting in distant empty cells can greatly inflate worksheet dimensions.
            sheet.reset_dimensions()
            width = 0
            bounds = None
            for index, cells in enumerate(sheet.iter_rows(max_row=1_048_576), 1):
                if progress and index % 256 == 0:
                    # The read-only reader streams the active ZIP member. Its byte
                    # position works even when Excel omits or inflates the row count.
                    position = archive.tell()
                    if bounds is None:
                        bounds = next(((start, size) for start, size in sheet_ranges
                                       if start < position <= start + size), None)
                    if bounds:
                        progress.update((position - bounds[0]) / bounds[1])
                row = [_cell_text(cell) for cell in cells]
                while row and not row[-1].strip():
                    row.pop()
                if not row:
                    continue
                if not width:
                    width = len(row)
                    if len(book.worksheets) > 1:
                        warnings.append(f"여러 시트 중 데이터가 있는 첫 번째 시트 ‘{sheet.title}’만 사용합니다.")
                yield row + [""] * (width - len(row))
            if width:
                return
    finally:
        book.close()


def _checked_rows(source, warnings):
    suffix = source.suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise _DataError("CSV 또는 엑셀(.xlsx) 파일을 선택하세요.")
    try:
        data = read_artifact_bytes(source, limit=_MAX_BYTES)
    except (OSError, ValueError, RuntimeError):
        raise _DataError("파일을 읽을 수 없습니다. 비어 있지 않은 70MB 이하의 파일을 선택하세요.") from None
    rows = _csv_rows(data, warnings) if suffix == ".csv" else _excel_rows(io.BytesIO(data), warnings)
    del data
    yield from _validated_rows(rows)


def _validated_rows(rows):
    columns, count = [], 0
    for number, row in enumerate(rows, start=1):
        if not any(value.strip() for value in row):
            continue
        if any("\x00" in value for value in row):
            raise _DataError("읽을 수 없는 문자가 있습니다. UTF-8 CSV 또는 엑셀로 다시 저장하세요.")
        if not columns:
            columns = [value.strip() for value in row]
            if not all(columns) or len(set(columns)) != len(columns):
                raise _DataError("첫 행의 열 이름이 비었거나 중복됐습니다. 열마다 다른 이름을 입력하세요.")
            if len(columns) > 1024 or any(len(name) > 256 or "\n" in name or "\r" in name for name in columns):
                raise _DataError("열이 너무 많거나 이름이 깁니다. 열은 1,024개, 이름은 한 줄 256자까지 지원합니다.")
            yield columns
            continue
        if len(row) != len(columns):
            raise _DataError(f"{number}번째 행의 열 개수가 제목 행과 다릅니다. 구분 기호와 빈 열을 확인하세요.")
        count += 1
        yield row
    if not count:
        raise _DataError("열 이름과 데이터가 한 행 이상 있는 파일을 선택하세요.")


def _lookup_columns(base, names, pair=None):
    if pair is None:
        shared = set(base).intersection(names)
        if len(shared) != 1:
            raise _DataError(_INCOMPATIBLE_TABLES)
        key, = shared
        pair = key, key, False
    left, right, keep_unmatched = pair
    if left not in base or right not in names or len(names) == 1:
        raise _DataError(_INCOMPATIBLE_TABLES)
    return left, right, keep_unmatched


def _combined_rows(sources, warnings, join_keys=None):
    """Stream the first table. Only unique reference keys and their values stay in memory."""
    base = _checked_rows(sources[0], warnings)
    columns = next(base)
    output = columns.copy()
    lookups = []
    lookup_bytes = 0
    for index, source in enumerate(sources[1:], start=1):
        rows = _checked_rows(source, warnings)
        names = next(rows)
        same = join_keys is None and set(names) == set(columns)
        if index == 1:
            append = same
        elif same != append:
            raise _DataError("행을 이어 붙일 파일과 열을 추가할 파일은 함께 선택할 수 없습니다.")
        if same:
            if index == 1:
                warnings.append(f"열 이름이 같은 파일 {len(sources)}개의 행을 순서대로 이어 붙였습니다.")
                yield columns
                yield from base
            order = [names.index(name) for name in columns]
            for row in rows:
                yield [row[i] for i in order]
            continue

        left, right, keep_unmatched = _lookup_columns(columns, names, join_keys[index - 1] if join_keys else None)
        position = names.index(right)
        extra = [name for name in names if name != right]
        if (set(map(str.casefold, output)).intersection(map(str.casefold, extra))
                or len(output) + len(extra) > 1024):
            raise _DataError("합친 열 이름이 중복되거나 열 개수가 1,024개를 넘습니다.")
        output.extend(extra)
        lookup = {}
        for row in rows:
            # Repeated Excel strings can expand far beyond the uploaded workbook size.
            lookup_bytes += sum(len(value.encode("utf-8")) + 1 for value in row)
            if lookup_bytes > _MAX_BYTES:
                raise _SizeLimit("연결할 자료가 70MB를 넘습니다. 파일을 줄여 주세요.")
            value = row.pop(position)
            if not value.strip() or value in lookup:
                raise _DataError(f"연결할 파일의 ‘{right}’ 열에 빈 값이나 중복 값이 있습니다.")
            lookup[value] = row
        lookups.append((columns.index(left), lookup, [""] * len(extra) if keep_unmatched else None))

    if lookups:
        keys = ", ".join(columns[i] for i, _, _ in lookups)
        warnings.append(f"기준 파일의 행을 유지하고 {keys} 열로 파일 {len(sources)}개를 연결했습니다.")
        if any(blanks is not None for _, _, blanks in lookups):
            warnings.append("일치하는 보조 기록이 없는 기준 행도 유지하고, 연결할 수 없는 값은 비워 둡니다.")
        yield output
        for row in base:
            for i, lookup, blanks in lookups:
                extra = lookup.get(row[i], blanks)
                if extra is None:
                    raise _DataError(f"기준 파일의 ‘{columns[i]}’ 열에 연결할 수 없는 값이 있습니다.")
                row.extend(extra)
            yield row


def prepare_tables(sources: list[Path], dest: Path, *, join_keys=None) -> dict:
    """Append equivalent tables or join unique lookups onto the first table."""
    if not sources:
        raise ValueError("CSV 또는 엑셀(.xlsx) 파일을 선택하세요.")
    if join_keys is not None and (not join_keys or len(join_keys) != len(sources) - 1):
        raise _DataError(_INCOMPATIBLE_TABLES)
    if len(sources) == 1:
        return prepare_data(sources[0], dest)
    if any(source.resolve() == dest.resolve() for source in sources):
        raise ValueError("원본 파일과 다른 저장 위치가 필요합니다.")
    warnings = []
    return _write_profile(_combined_rows(sources, warnings, join_keys), dest, warnings)


def prepare_data(source: Path, dest: Path) -> dict:
    """Write one UTF-8 CSV atomically and return only its structural summary."""
    if source.resolve() == dest.resolve():
        raise ValueError("원본 파일과 다른 저장 위치가 필요합니다.")
    warnings = []
    return _write_profile(_checked_rows(source, warnings), dest, warnings)


def _write_profile(rows, dest, warnings):
    try:
        output = io.BytesIO()
        stream = io.TextIOWrapper(output, encoding="utf-8", newline="")
        writer = csv.writer(stream)
        columns = next(rows)
        dates = set()
        ids = {i: set() for i, name in enumerate(columns) if _ID_NAME.search(name)}
        writer.writerow(columns)
        for count, row in enumerate(rows, start=1):
            if count <= 100:
                dates.update(i for i, value in enumerate(row) if _DATE_VALUE.fullmatch(value.strip()))
            for i in list(ids):
                if not row[i].strip() or row[i] in ids[i]:
                    del ids[i]
                else:
                    ids[i].add(row[i])
            writer.writerow(row)
            if output.tell() > _MAX_BYTES:
                raise _SizeLimit("변환한 CSV가 70MB를 넘습니다. 파일을 줄여 주세요.")
        stream.flush()
        if output.tell() > _MAX_BYTES:
            raise _SizeLimit("변환한 CSV가 70MB를 넘습니다. 파일을 줄여 주세요.")
    except _DataError:
        raise
    except Exception:
        raise ValueError("파일 내용을 읽을 수 없습니다. UTF-8 CSV나 암호가 없는 엑셀로 다시 저장하세요.") from None
    write_atomic_bytes(dest, output.getvalue())
    return {"columns": columns, "rows": count, "warnings": warnings,
            "dates": [name for i, name in enumerate(columns) if i in dates], "ids": [columns[i] for i in ids]}


def build_config(profile: dict, options: dict) -> dict:
    """Register partition keys only. The consultation determines the target and task."""
    from .studio_composite_contract import reject_unapproved_composite_options

    reject_unapproved_composite_options(options)
    if not isinstance(options, dict):
        raise ValueError("자료 분석 설정을 확인하세요.")
    columns = profile["columns"]
    mode = options.get("mode", "auto")
    config = {}

    def column(key, label):
        name = options.get(key)
        if not isinstance(name, str) or name not in columns:
            raise ValueError(f"{label}에 해당하는 열을 선택하세요.")
        if name in [value for k, value in config.items() if k.endswith("_col")]:
            raise ValueError("시간, 결과 확정 시점, 그룹, 행 번호는 서로 다른 열을 선택하세요.")
        return name

    if profile["rows"] < 2:
        raise ValueError("학습용 자료와 평가용 자료를 나눌 수 있도록 여러 행을 첨부하세요.")
    if options.get("id"):
        config["row_id_col"] = column("id", "행 번호")
    if mode == "auto":
        if profile["dates"]:
            raise ValueError("날짜로 보이는 열이 있습니다. 시간순으로 예측할지 일반 자료로 분석할지 선택하세요.")
    elif mode == "static":
        config["split_mode"] = "kfold"
    elif mode == "group":
        config.update(split_mode="group_kfold", group_col=column("group", "그룹"))
    elif mode == "time":
        config.update(split_mode="chronological", origin_col=column("origin", "예측 시점"))
        lag = options.get("lag")
        if options.get("settled"):
            if lag is not None:
                raise ValueError("결과가 확정되는 날짜 열과 소요 일수 중 하나만 지정하세요.")
            config["target_on_col"] = column("settled", "결과 확정 시점")
        elif lag == "month_end" or (type(lag) is int and 0 <= lag <= 36500):
            config["target_maturity_days"] = lag
        else:
            raise ValueError("결과 확정 날짜 열이나 걸리는 일수(0~36,500일)를 지정하세요. 당일 확정은 0입니다.")
    else:
        raise ValueError("자료를 어떻게 나눌지 선택하세요.")
    return config
