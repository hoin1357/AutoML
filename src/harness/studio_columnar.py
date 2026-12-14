"""Stage flat Parquet and JSON records for Studio's checked CSV combiner."""

import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as parquet

from .studio_data import _DataError
from .studio_progress import current_upload, watch_rows


def _check_names(names):
    keys = [name.strip().casefold() for name in names]
    if not keys or not all(keys) or len(set(keys)) != len(keys):
        raise _DataError("열 이름이 비었거나 중복됐습니다. 대소문자만 다른 이름도 확인하세요.")
    if len(keys) > 1024 or any(len(n) > 256 or any(c in n for c in "\n\r\x00") for n in names):
        raise _DataError("열은 1,024개, 이름은 한 줄 256자까지 지원합니다.")


def _parquet(source, dest):
    # A file handle prevents dataset discovery, globbing and remote reads.
    with source.open("rb") as stream, parquet.ParquetFile(stream) as table:
        schema = table.schema_arrow
        _check_names(schema.names)
        for field in schema:
            kind = field.type
            if (pa.types.is_nested(kind) or pa.types.is_binary(kind) or pa.types.is_large_binary(kind)
                    or pa.types.is_fixed_size_binary(kind)):
                raise _DataError("Parquet의 중첩 열과 바이너리 열은 값 하나씩 담은 일반 열로 변환하세요.")
        if not table.metadata.num_rows:
            raise _DataError("데이터 행이 없는 Parquet 파일입니다.")
        with dest.open("xb") as out, arrow_csv.CSVWriter(out, schema) as writer:
            progress = current_upload.get()
            written = 0
            for batch in table.iter_batches(batch_size=4096, use_threads=False):
                writer.write_batch(batch)
                if progress:
                    written += batch.num_rows
                    progress.update(written / table.metadata.num_rows)


def _object(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise _DataError("JSON 객체 안에 중복된 열 이름이 있습니다.")
    if any(isinstance(value, (dict, list)) for value in row.values()):
        raise _DataError("JSON의 중첩 객체나 목록은 값 하나씩 담은 일반 열로 변환하세요.")
    return row


def _invalid_number(_):
    raise _DataError("JSON의 NaN이나 무한대는 숫자 또는 null로 바꿔 주세요.")


def _array_rows(stream, decoder):
    # Decode one object at a time. Bound only the current record, not the whole file.
    block = ""
    index = 0

    def token():
        nonlocal block, index
        while True:
            index = json.decoder.WHITESPACE.match(block, index).end()
            if index < len(block):
                return block[index]
            block, index = stream.read(65536), 0
            if not block:
                return ""

    if token() != "[":
        raise _DataError("JSON은 객체를 담은 배열로 준비하세요.")
    index += 1
    if token() != "]":
        while True:
            if token() != "{":
                raise _DataError("JSON 배열 안에 객체만 넣어 주세요.")
            while True:
                try:
                    row, index = decoder.raw_decode(block, index)
                    break
                except json.JSONDecodeError:
                    if len(block) - index >= 2_000_000:
                        raise _DataError("JSON의 한 행이 너무 길거나 형식이 잘못됐습니다.") from None
                    extra = stream.read(65536)
                    if not extra:
                        raise
                    block, index = block[index:] + extra, 0
            yield row
            if token() != ",":
                break
            index += 1
    if token() != "]":
        raise ValueError
    index += 1
    if token():
        raise ValueError


def _json(source, dest):
    # Keep number lexemes intact and do not let schema sampling discard late fields.
    decoder = json.JSONDecoder(object_pairs_hook=_object, parse_int=str, parse_float=str,
                               parse_constant=_invalid_number)
    with source.open(encoding="utf-8-sig") as stream:
        def rows():
            if source.suffix.lower() == ".json":
                yield from _array_rows(stream, decoder)
                return
            while line := stream.readline(2_000_001):
                if len(line) > 2_000_000:
                    raise _DataError("JSONL의 한 행이 너무 깁니다.")
                if line.strip():
                    row = decoder.decode(line)
                    if not isinstance(row, dict):
                        raise _DataError("JSONL은 한 줄에 객체 하나로 준비하세요.")
                    yield row

        columns = {}
        for row in watch_rows(rows(), stream.buffer):
            columns.update(dict.fromkeys(row))
            if len(columns) > 1024:
                raise _DataError("열은 1,024개까지 지원합니다.")
        _check_names(columns)
        progress = current_upload.get()
        if progress:
            progress.advance()
        stream.seek(0)
        with dest.open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(columns))
            writer.writeheader()
            writer.writerows(watch_rows(rows(), stream.buffer))


def stage_columnar(source: Path, dest: Path) -> None:
    """Write a new temporary CSV without exposing parser details to the UI."""
    try:
        if source.suffix.lower() == ".parquet":
            _parquet(source, dest)
        else:
            _json(source, dest)
    except _DataError:
        raise
    except Exception:
        raise _DataError("Parquet 또는 UTF-8 JSON·JSONL 형식과 저장 공간을 확인하세요.") from None
