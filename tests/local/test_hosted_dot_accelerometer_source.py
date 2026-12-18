"""Small synthetic loader and stock intake tests; no live provider, evaluation, or predictions."""
from hashlib import sha256
import io
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import hosted_dot_accelerometer_source as accel


def archive(member, body, *, extra=False):
    out = io.BytesIO()
    with ZipFile(out, "w") as z:
        z.writestr(member, body)
        if extra:
            z.writestr("extra.txt", "other")
    return out.getvalue()


def pin(mp, z, raw, rows=2):
    for key, val in dict(ZIP_BYTES=len(z), ZIP_SHA256=sha256(z).hexdigest(), CSV_BYTES=len(raw),
                         CSV_SHA256=sha256(raw).hexdigest(), ROWS=rows).items():
        mp.setattr(accel, key, val)


DATA = b"wconfid,pctid,x,y,z\n1,12,0,1,-0.5\n1,13,1,0,2\n"


def test_isolated_cli_entrypoint(tmp_path):
    script = Path(accel.__file__).resolve()
    command = [sys.executable, "-I", "-B", str(script)]
    help_page = subprocess.run(
        [*command, "--help"], cwd=tmp_path, check=True, capture_output=True, text=True, timeout=15,
    )
    assert "--output" in help_page.stdout
    # An invalid destination fails before attempting any source download.
    invalid = tmp_path / "wrong.csv"
    rejected = subprocess.run(
        [*command, "--output", str(invalid)], cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert rejected.returncode == 2 and "(ValueError)" in rejected.stderr
    assert not invalid.exists()


def test_digest_does_not_accept_directory_or_wrong_size(tmp_path):
    with pytest.raises(ValueError):
        accel.file_digest(tmp_path, exact_size=0)
    artifact = tmp_path / "payload"
    artifact.write_bytes(b"abc")
    with pytest.raises(ValueError):
        accel.file_digest(artifact, exact_size=4)
    assert accel.file_digest(artifact, exact_size=3) == sha256(b"abc").hexdigest()


def test_verified_original_flows_through_ordinary_intake(tmp_path, monkeypatch):
    from harness.studio_desktop import prepare_upload

    z = archive(accel.CSV_NAME, DATA)
    pin(monkeypatch, z, DATA)
    t = accel.stage(tmp_path / accel.CSV_NAME, archive=z)
    assert accel.approve_source(t) == t and t.read_bytes() == DATA
    with pytest.raises(FileExistsError):
        accel.stage(t, archive=z)
    project = tmp_path / "project"
    project.mkdir()
    intake = prepare_upload([t], project, desktop=False)
    # Studio's authenticated upload/hosted entry wraps this ordinary table profile.
    profile = {**intake, "filename": t.name}
    normalized = DATA.replace(b"\n", b"\r\n")
    monkeypatch.setattr(accel, "APP_BYTES", len(normalized))
    monkeypatch.setattr(accel, "APP_SHA256", sha256(normalized).hexdigest())
    accel.verify_intake(profile, project)
    with pytest.raises(ValueError):
        accel.verify_intake(intake, project)
    with pytest.raises(ValueError):
        accel.verify_intake({**profile, "filename": "other.csv"}, project)
    monkeypatch.setattr(accel, "APP_SHA256", "0" * 64)
    with pytest.raises(ValueError):
        accel.verify_intake(profile, project)


@pytest.mark.parametrize("bad", ["zip_hash", "csv_hash", "member", "size", "header", "width", "empty", "rows", "extra"])
def test_reject_before_staging(bad, monkeypatch, tmp_path):
    raw = {"header": DATA.replace(b"wconfid", b"other"), "width": DATA.replace(b"1,13,1,0,2", b"1,13"),
           "empty": DATA.replace(b"1,13,1,0,2", b"1,13,,0,2")}.get(bad, DATA)
    z = archive("alternative.csv" if bad == "member" else accel.CSV_NAME, raw, extra=bad == "extra")
    pin(monkeypatch, z, raw, rows=3 if bad == "rows" else 2)
    if bad in ("zip_hash", "csv_hash"):
        monkeypatch.setattr(accel, "ZIP_SHA256" if bad == "zip_hash" else "CSV_SHA256", "1" * 64)
    if bad == "size":
        monkeypatch.setattr(accel, "CSV_BYTES", len(raw) + 1)
    output = tmp_path / accel.CSV_NAME
    with pytest.raises(ValueError):
        accel.stage(output, archive=z)
    assert not output.exists()


@pytest.mark.parametrize("kind", ["ok", "url", "status", "encoding", "length", "truncated", "long"])
def test_download_pinned_transport(kind, monkeypatch):
    class Reply(io.BytesIO):
        status = 206 if kind == "status" else 200
        headers = {"Content-Encoding": "gzip" if kind == "encoding" else "identity",
                   "Content-Length": "5" if kind == "length" else "3"}

        def geturl(self):
            return accel.SOURCE_URL + "/other" if kind == "url" else accel.SOURCE_URL

    class Opener:
        def open(self, request, timeout):
            assert request.full_url == accel.SOURCE_URL and 0 < timeout <= 10
            return Reply({"truncated": b"ab", "long": b"abcd"}.get(kind, b"abc"))

    monkeypatch.setattr(accel, "ZIP_BYTES", 3)
    monkeypatch.setattr(accel, "build_opener", lambda *args: Opener())
    if kind == "ok":
        assert accel._download() == b"abc"
    else:
        with pytest.raises(ValueError):
            accel._download()
