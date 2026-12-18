"""Stage only the pinned UCI Dry Bean workbook; never transform its rows."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import stat
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from zipfile import ZipFile

SOURCE_URL = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
SOURCE_DOI = "10.24432/C50S4B"
ZIP_BYTES = 4_738_776
ZIP_SHA256 = "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f"
XLSX_NAME = "Dry_Bean_Dataset.xlsx"
WORKBOOK_MEMBER = "DryBeanDataset/" + XLSX_NAME
XLSX_BYTES = 3_043_341
XLSX_SHA256 = "a9efa69741c6c5d95167c962a13da23a456f7e940402a5add12639790e01f714"
STUDIO_INPUT_BYTES = 3_827_715
STUDIO_INPUT_SHA256 = "0328fd1ea08286cf2b44577496a81f2ef0c9b7b03ef00e7301ce466c58bee7e5"
APP_HEADER = (
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation",
    "Eccentricity", "ConvexArea", "EquivDiameter", "Extent", "Solidity",
    "roundness", "Compactness", "ShapeFactor1", "ShapeFactor2", "ShapeFactor3",
    "ShapeFactor4", "Class",
)
APP_ROWS = 13_611
_ARCHIVE_MEMBERS = {
    "DryBeanDataset/",
    WORKBOOK_MEMBER,
    "DryBeanDataset/Dry_Bean_Dataset.txt",
    "DryBeanDataset/Dry_Bean_Dataset.arff",
}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        raise ValueError("The pinned publisher URL redirected.")


def file_digest(path, *, exact_size):
    st = path.lstat()
    if (not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)
            or getattr(st, "st_file_attributes", 0) & 0x400 or st.st_size != exact_size):
        raise ValueError("A pinned artifact does not have the expected physical shape.")
    with path.open("rb") as stream:
        raw = stream.read(exact_size + 1)
    if len(raw) != exact_size:
        raise ValueError("A pinned artifact changed size.")
    return hashlib.sha256(raw).hexdigest()


def _download(path):
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    request = Request(SOURCE_URL, headers={"Accept-Encoding": "identity", "User-Agent": "AutoML-Studio validation"})
    deadline = monotonic() + 30
    count = 0
    with opener.open(request, timeout=10) as source, path.open("xb") as target:
        if source.status != 200 or source.geturl() != SOURCE_URL:
            raise ValueError("The pinned source was unavailable.")
        length = source.headers.get("Content-Length")
        if length is not None and (not length.isdecimal() or int(length) != ZIP_BYTES):
            raise ValueError("The publisher archive size changed.")
        while raw := source.read(64 * 1024):
            count += len(raw)
            if monotonic() > deadline or count > ZIP_BYTES:
                raise ValueError("Source download exceeded the approved bound.")
            target.write(raw)
    if count != ZIP_BYTES:
        raise ValueError("Publisher archive did not finish.")


def _validated_workbook(archive):
    if file_digest(archive, exact_size=ZIP_BYTES) != ZIP_SHA256:
        raise ValueError("Publisher archive identity changed.")
    with ZipFile(archive) as zipfile:
        items = zipfile.infolist()
        if len(items) != len(_ARCHIVE_MEMBERS) or {x.filename for x in items} != _ARCHIVE_MEMBERS:
            raise ValueError("The ZIP member set changed.")
        info = zipfile.getinfo(WORKBOOK_MEMBER)
        name = PurePosixPath(info.filename)
        if (name.is_absolute() or ".." in name.parts or info.is_dir() or info.flag_bits & 1
                or stat.S_ISLNK(info.external_attr >> 16) or info.file_size != XLSX_BYTES):
            raise ValueError("The approved workbook member is invalid.")
        with zipfile.open(info) as source:
            data = source.read(XLSX_BYTES + 1)
        if len(data) != XLSX_BYTES or hashlib.sha256(data).hexdigest() != XLSX_SHA256:
            raise ValueError("The workbook bytes differ from the approved source.")
        return data


def stage(destination, *, archive=None):
    if (not destination.is_absolute() or destination.name != XLSX_NAME
            or destination.parent.resolve(strict=True) != destination.parent):
        raise ValueError("Use the fixed workbook name in a fresh local staging folder.")
    if archive is None:
        with TemporaryDirectory(prefix="uci-602-", dir=destination.parent) as folder:
            package = Path(folder) / "source.zip"
            _download(package)
            verified = _validated_workbook(package)
    else:
        verified = _validated_workbook(archive)
    # We never extract all archive paths or overwrite an existing workbook.
    with destination.open("xb") as stream:
        stream.write(verified)
    return destination


def approve_source(path):
    if (not path.is_absolute() or path.resolve(strict=True) != path or path.name != XLSX_NAME
            or file_digest(path, exact_size=XLSX_BYTES) != XLSX_SHA256):
        raise ValueError("The Studio input is not the exact approved public workbook.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        stage(args.output)
    except Exception as error:
        parser.exit(2, f"Approved public source unavailable ({type(error).__name__}).\n")
    print(f"Verified UCI Dry Bean source workbook, DOI {SOURCE_DOI}, CC BY 4.0.", flush=True)


if __name__ == "__main__":
    main()
