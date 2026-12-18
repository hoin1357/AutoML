"""Stage one hash-pinned EIA worksheet as the previously verified ordinary Studio CSV."""
import argparse
import csv
import hashlib
import io
import os
import stat
from contextlib import contextmanager
from datetime import datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

SOURCE_URL = "https://www.eia.gov/electricity/gridmonitor/knownissues/xls/HST.xlsx"
XLSX_BYTES = 40_045_656
XLSX_SHA256 = "b4ae9f2081e6d6c082dacbe1221896dc917b9ef69ca54543564b865903beb763"
CSV_NAME = "EIA-HST.Published-Hourly-Data.csv"
CSV_BYTES = 27_559_483
CSV_SHA256 = "6c15f840f94a4a15263192dc00d210e20f18c763ca62bbc479101545461a5448"
SHEET = "Published Hourly Data"
ROWS, WIDTH, BATCH = 100_513, 81, 4096

def _require(value):
    if not value:
        raise ValueError("The pinned public source or expected conversion does not match.")

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        raise ValueError("Pinned publisher URL redirected.")

def _download():
    req = Request(SOURCE_URL, headers={"Accept-Encoding": "identity", "User-Agent": "AutoML-Studio validation"})
    downloader = build_opener(ProxyHandler({}), _NoRedirect())
    deadline = monotonic() + 100
    with downloader.open(req, timeout=15) as response:
        _require(response.status == 200 and response.geturl() == SOURCE_URL
                 and response.headers.get("Content-Encoding", "identity").lower() == "identity")
        length = response.headers.get("Content-Length")
        _require(length is None or (length.isdecimal() and int(length) == XLSX_BYTES))
        out = io.BytesIO()
        while chunk := response.read(131072):
            _require(out.tell() + len(chunk) <= XLSX_BYTES and monotonic() <= deadline)
            out.write(chunk)
        return out.getvalue()

def _checked_bytes(path, size):
    s = path.lstat()
    _require(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(s.st_mode)
             and not (getattr(s, "st_file_attributes", 0) & 0x400) and s.st_size == size)
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    _require(len(data) == size)
    return data

@contextmanager
def _pinned_sheet(raw):
    _require(len(raw) == XLSX_BYTES and hashlib.sha256(raw).hexdigest() == XLSX_SHA256)
    # openpyxl 3.1.5: its normal read_worksheets opens the XML of EVERY sheet to
    # query dimensions. Read only shared workbook metadata and the approved member.
    from openpyxl.reader.excel import ExcelReader
    from openpyxl.styles.stylesheet import apply_stylesheet
    from openpyxl.worksheet._read_only import ReadOnlyWorksheet
    reader = ExcelReader(io.BytesIO(raw), read_only=True, data_only=False, keep_links=False)
    try:
        reader.read_manifest()
        reader.read_strings()
        reader.read_workbook()
        apply_stylesheet(reader.archive, reader.wb)
        entries = list(reader.parser.find_sheets())
        item, rel = entries[0]
        _require(len(entries) == 9 and item.name == SHEET and rel.target == "xl/worksheets/sheet1.xml"
                 and rel.Type == "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet")
        sheet = ReadOnlyWorksheet(reader.wb, item.name, rel.target, reader.shared_strings)
        yield sheet
    finally:
        reader.archive.close()

def _table(sheet):
    rows = iter(sheet.iter_rows())
    header_cells = next(rows)
    header = [c.value for c in header_cells]
    _require(len(header) == WIDTH and all(type(v) is str and v.strip() == v and v for v in header)
             and len(set(header)) == WIDTH and not any(c.data_type in {"e", "f"} for c in header_cells))
    return header, rows

def _values(row):
    _require(len(row) == WIDTH and not any(c.data_type in {"e", "f"} for c in row))
    return [c.value for c in row]

def _schema(sheet):
    import pyarrow as pa
    header, rows = _table(sheet)
    kinds = [set() for _ in header]
    n = 0
    for row in rows:
        n += 1
        _require(n <= ROWS)
        for col, v in enumerate(_values(row)):
            if v is not None:
                kinds[col].add(type(v))
                _require(type(v) is not int or abs(v) <= 2**53)
    _require(n == ROWS)
    mapping = {frozenset(): pa.null(), frozenset([int]): pa.int64(), frozenset([float]): pa.float64(),
               frozenset([int, float]): pa.float64(), frozenset([datetime]): pa.timestamp("us"),
               frozenset([str]): pa.string()}
    _require(all(frozenset(k) in mapping for k in kinds))
    return pa.schema([(h, mapping[frozenset(k)]) for h, k in zip(header, kinds)])

def _write_csv(sheet, target):
    import pyarrow as pa
    import pyarrow.csv as ac
    schema = _schema(sheet)
    header, rows = _table(sheet)
    _require(header == schema.names)
    n = 0
    writer = csv.writer(target)
    writer.writerow(header)
    while chunk := list(islice(rows, BATCH)):
        values = [_values(r) for r in chunk]
        arrays = [pa.array(column, type=t.type, safe=True) for column, t in zip(zip(*values), schema)]
        batch = pa.RecordBatch.from_arrays(arrays, schema=schema)
        sink = pa.BufferOutputStream()
        opts = ac.WriteOptions(include_header=False)
        with ac.CSVWriter(sink, schema, write_options=opts) as arrow:
            arrow.write_batch(batch)
        csv_rows = csv.reader(io.StringIO(sink.getvalue().to_pybytes().decode("utf-8"), newline=""), strict=True)
        writer.writerows(csv_rows)
        n += len(values)
    _require(n == ROWS)

def approve_source(path):
    _require(path.name == CSV_NAME)
    data = _checked_bytes(path, CSV_BYTES)
    _require(hashlib.sha256(data).hexdigest() == CSV_SHA256)
    return path

def stage(destination, *, workbook=None):
    _require(destination.name == CSV_NAME and destination.is_absolute()
             and destination.parent.resolve(strict=True) == destination.parent and not os.path.lexists(destination))
    raw = _download() if workbook is None else _checked_bytes(workbook, XLSX_BYTES)
    with TemporaryDirectory(prefix="eia-hst-", dir=destination.parent) as folder:
        stage = Path(folder) / CSV_NAME
        with _pinned_sheet(raw) as sheet, stage.open("x", newline="", encoding="utf-8") as output:
            _write_csv(sheet, output)
        approve_source(stage)
        # Same private volume; atomic publish without overwriting a race-created file.
        os.link(stage, destination)
    return destination

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        stage(args.output)
    except Exception as error:
        p.exit(2, "Pinned EIA source not staged (" + type(error).__name__ + ").\n")
    print("Verified the pinned EIA source and ordinary Studio CSV digest.")

if __name__ == "__main__":
    main()
