"""Synthetic code-path tests only: no provider, no network, no real task scores."""
import hashlib
import io
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import hosted_dot_eia_source as eia
import hosted_dot_studio_worker as worker

def workbook(*, first=eia.SHEET, formula=False):
    ss = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rs = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml."
    out = io.BytesIO()
    value = "<f>1+1</f><v>2</v>" if formula else "<v>2</v>"
    with ZipFile(out, "w") as z:
        z.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   f'<Override PartName="/xl/workbook.xml" ContentType="{mime}sheet.main+xml"/></Types>')
        names = [first] + [f"other{n}" for n in range(8)]
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{ss}" xmlns:r="{rs}"><sheets>' +
                   "".join(f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>' for i, name in enumerate(names, 1))
                   + "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{pkg}">' +
                   "".join(f'<Relationship Id="rId{i}" Type="{rs}/worksheet" Target="worksheets/sheet{i}.xml"/>'
                           for i in range(1, 10)) + "</Relationships>")
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ss}"><dimension ref="A1:A2"/><sheetData>'
                   '<row r="1"><c r="A1" t="inlineStr"><is><t>Quantity</t></is></c></row>'
                   f'<row r="2"><c r="A2">{value}</c></row></sheetData></worksheet>')
        for i in range(2, 10):
            z.writestr(f"xl/worksheets/sheet{i}.xml", "<intentionally-not-well-formed")
    return out.getvalue()

def pin(monkeypatch, original, expected=b"Quantity\r\n2\r\n"):
    for key, val in dict(XLSX_BYTES=len(original), XLSX_SHA256=hashlib.sha256(original).hexdigest(),
                         ROWS=1, WIDTH=1, CSV_BYTES=len(expected), CSV_SHA256=hashlib.sha256(expected).hexdigest()).items():
        monkeypatch.setattr(eia, key, val)

def test_named_sheet_only_and_publish_without_overwrite(tmp_path, monkeypatch):
    original = workbook()
    pin(monkeypatch, original)
    source, output = tmp_path / "fixture.xlsx", tmp_path / eia.CSV_NAME
    source.write_bytes(original)
    assert eia.stage(output, workbook=source) == eia.approve_source(output) == output
    assert output.read_bytes() == b"Quantity\r\n2\r\n"
    with pytest.raises(ValueError):
        eia.stage(output, workbook=source)
    assert output.read_bytes() == b"Quantity\r\n2\r\n"

@pytest.mark.parametrize("failure", ["source", "output", "sheet", "formula"])
def test_fail_closed_before_publishing(failure, tmp_path, monkeypatch):
    raw = workbook(first="Changed" if failure == "sheet" else eia.SHEET, formula=failure == "formula")
    pin(monkeypatch, raw)
    source, output = tmp_path / "fixture.xlsx", tmp_path / eia.CSV_NAME
    source.write_bytes(raw)
    if failure in {"source", "output"}:
        monkeypatch.setattr(eia, "XLSX_SHA256" if failure == "source" else "CSV_SHA256", "0"*64)
    with pytest.raises(ValueError):
        eia.stage(output, workbook=source)
    assert not output.exists() and source.read_bytes() == raw

def test_date_null_float_string_csv_use_normalized_studio_spelling(monkeypatch):
    monkeypatch.setattr(eia, "WIDTH", 4)
    monkeypatch.setattr(eia, "ROWS", 2)
    monkeypatch.setattr(eia, "BATCH", 1)
    rows = [("when", "qty", "text", "empty"), (datetime(2020,1,2,3,4,5), 1, "x,y", None),
            (datetime(2020,1,3), 2.5, '"quoted"', None)]
    sheet = SimpleNamespace(iter_rows=lambda: ([SimpleNamespace(value=v, data_type="n") for v in row] for row in rows))
    out = io.StringIO(newline="")
    eia._write_csv(sheet, out)
    assert out.getvalue() == ('when,qty,text,empty\r\n2020-01-02 03:04:05.000000,1,"x,y",\r\n'
                              '2020-01-03 00:00:00.000000,2.5,"""quoted""",\r\n')

def test_eia_study_binds_to_canonical_app_input_and_goal(tmp_path, monkeypatch):
    import json
    raw = workbook()
    pin(monkeypatch, raw)
    display = "Quantity\r\n2\r\n"
    (tmp_path / "input.csv").write_bytes(display.encode())
    meta = {"provider":"dot_assisted", "search_only":True, "public_research":False, "max_tokens":None,
            "model":"gpt-6.2-astra", "effort":"ultra", "message":worker._EIA_GOAL,
            "profile":{"rows":1,"columns":["Quantity"],"warnings":[],"filename":eia.CSV_NAME}}
    m = tmp_path / "meta.json"
    m.write_text(json.dumps(meta),encoding="utf-8")
    worker._verify_eia_input(tmp_path)
    meta["message"] = worker._GOAL
    m.write_text(json.dumps(meta),encoding="utf-8")
    with pytest.raises(ValueError):
        worker._verify_eia_input(tmp_path)
    meta["message"] = worker._EIA_GOAL
    meta["search_only"] = False
    m.write_text(json.dumps(meta),encoding="utf-8")
    with pytest.raises(ValueError):
        worker._verify_eia_input(tmp_path)

@pytest.mark.parametrize("reason", ["redirect", "length", "encoding", "long", "status", "short"])
def test_download_binding_and_integrity_without_network(monkeypatch, reason):
    raw = b"abc"
    pin(monkeypatch, raw)
    class Response(io.BytesIO):
        status = 503 if reason == "status" else 200
        headers = {"Content-Encoding":"gzip" if reason == "encoding" else "identity",
                   "Content-Length":"1" if reason == "length" else "3"}
        def geturl(self):
            return eia.SOURCE_URL+"?other" if reason == "redirect" else eia.SOURCE_URL
    resp = Response(b"abcd" if reason == "long" else b"ab" if reason == "short" else raw)
    monkeypatch.setattr(eia, "build_opener", lambda *_: SimpleNamespace(open=lambda *_args,**_kwargs: resp))
    with pytest.raises(ValueError):
        with eia._pinned_sheet(eia._download()):
            pass

def test_explicit_study_only_and_not_inferred_from_filename():
    assert worker._approved_study(worker._UCI) == (worker.approve_source, worker._verify_application_input, worker._GOAL)
    assert worker._approved_study(worker._EIA) == (eia.approve_source, worker._verify_eia_input, worker._EIA_GOAL)
    with pytest.raises(ValueError):
        worker._approved_study(eia.CSV_NAME)
