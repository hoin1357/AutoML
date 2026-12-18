"""Stage the pinned, unmodified five-column UCI Accelerometer CSV. No study is enabled here."""

import argparse
import csv
import io
import stat
from hashlib import sha256
from pathlib import Path
from time import monotonic
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

SOURCE_URL = "https://archive.ics.uci.edu/static/public/846/accelerometer.zip"
SOURCE_DOI = "10.24432/C5Q61V"
ZIP_BYTES = 770_989
ZIP_SHA256 = "00557d031124defb8cebc6ae62cb1833e4cadde546c6c2b1997a8925d92816b0"
CSV_NAME = "accelerometer (1).csv"
CSV_BYTES = 3_731_094
CSV_SHA256 = "296a94eaf40643e1188012a4ee37d0b2c397bbc04decd39cfbe9952b8c841674"
HEADER = ("wconfid", "pctid", "x", "y", "z")
ROWS = 153_000
APP_BYTES = 3_884_095
APP_SHA256 = "8851ca357fdeb17e45269f4e7333da6b8234a118cf0bf7e17b357e46ca617807"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("The approved source redirected.")


def file_digest(path, *, exact_size):
    """Validate a regular, non-reparse file without importing neighboring scripts."""
    st = path.lstat()
    if (not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)
            or getattr(st, "st_file_attributes", 0) & 0x400 or st.st_size != exact_size):
        raise ValueError("A pinned artifact does not have the expected physical shape.")
    with path.open("rb") as stream:
        raw = stream.read(exact_size + 1)
    if len(raw) != exact_size:
        raise ValueError("A pinned artifact changed size.")
    return sha256(raw).hexdigest()


def _download():
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    request = Request(SOURCE_URL, headers={"Accept-Encoding": "identity", "User-Agent": "AutoML-Studio validation"})
    deadline = monotonic() + 30
    with opener.open(request, timeout=10) as response:
        size = response.headers.get("Content-Length")
        if (response.status != 200 or response.geturl() != SOURCE_URL
                or response.headers.get("Content-Encoding", "identity").lower() != "identity"
                or (size is not None and (not size.isdecimal() or int(size) != ZIP_BYTES))):
            raise ValueError("Unexpected approved source response.")
        chunks = bytearray()
        while data := response.read(min(65536, ZIP_BYTES + 1 - len(chunks))):
            chunks.extend(data)
            if monotonic() >= deadline or len(chunks) > ZIP_BYTES:
                raise ValueError("The approved source exceeded its bound.")
    if len(chunks) != ZIP_BYTES:
        raise ValueError("Incomplete approved source.")
    return bytes(chunks)


def _member(archive: bytes):
    if len(archive) != ZIP_BYTES or sha256(archive).hexdigest() != ZIP_SHA256:
        raise ValueError("The publisher archive identity changed.")
    with ZipFile(io.BytesIO(archive)) as package:
        entries = package.infolist()
        if len(entries) != 1:
            raise ValueError("Unexpected approved archive member count.")
        entry = entries[0]
        if (entry.filename != CSV_NAME or entry.is_dir() or entry.flag_bits & 1
                or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                or entry.file_size != CSV_BYTES or not 0 < entry.compress_size <= ZIP_BYTES):
            raise ValueError("Unexpected approved archive member.")
        with package.open(entry) as stream:
            raw = stream.read(CSV_BYTES + 1)  # EOF also verifies member CRC.
    if len(raw) != CSV_BYTES or sha256(raw).hexdigest() != CSV_SHA256:
        raise ValueError("The publisher CSV identity changed.")
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if tuple(next(rows, ())) != HEADER:
            raise ValueError("Unexpected approved CSV header.")
        n = 0
        for row in rows:
            n += 1
            if n > ROWS or len(row) != len(HEADER) or any(not col for col in row):
                raise ValueError("Unexpected approved table shape.")
        if n != ROWS:
            raise ValueError("Incomplete approved table.")
    return raw


def stage(destination, *, archive=None):
    if (not destination.is_absolute() or destination.name != CSV_NAME
            or destination.parent.resolve(strict=True) != destination.parent):
        raise ValueError("A fresh local staging directory and the published filename are required.")
    raw = _member(_download() if archive is None else archive)
    with destination.open("xb") as output:
        output.write(raw)
    return destination


def approve_source(path):
    if (not path.is_absolute() or path.resolve(strict=True) != path or path.name != CSV_NAME
            or file_digest(path, exact_size=CSV_BYTES) != CSV_SHA256):
        raise ValueError("Not the pinned original publisher CSV.")
    return path


def verify_intake(profile, project):
    """Match the bytes and shape returned by ordinary Studio, without initiating a run."""
    from harness.studio_desktop import input_name
    if (profile.get("filename") != CSV_NAME or profile.get("rows") != ROWS
            or profile.get("columns") != list(HEADER) or profile.get("warnings") != []
            or input_name(profile) != "input.csv"
            or file_digest(project / "input.csv", exact_size=APP_BYTES) != APP_SHA256):
        raise ValueError("Studio did not preserve the approved ordinary CSV projection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        stage(args.output)
    except Exception as error:
        parser.exit(2, f"Approved public source unavailable ({type(error).__name__}).\n")
    print(f"Verified UCI Accelerometer source, DOI {SOURCE_DOI}, CC BY 4.0.")


if __name__ == "__main__":
    main()
