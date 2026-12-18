"""Read the exact encrypted fixture member after checking GitHub's ZIP digest."""
import argparse
import base64
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import stat
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

MAX_ZIP = 32_768
MAX_ENVELOPE = 12_288


def extract(path, expected_digest):
    if not re.fullmatch(r"(sha256:)?[0-9a-f]{64}", expected_digest):
        raise ValueError("Expected GitHub's artifact archive SHA-256.")
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_ZIP:
        raise ValueError("Expected one small encrypted artifact archive.")
    with path.open("rb") as stream:
        raw = stream.read(MAX_ZIP + 1)
    if len(raw) > MAX_ZIP or sha256(raw).hexdigest() != expected_digest.removeprefix("sha256:"):
        raise ValueError("Artifact archive hash mismatch.")
    with ZipFile(BytesIO(raw)) as archive:
        member, = archive.infolist()
        if (member.filename != "request.ciphertext.json" or member.is_dir()
                or stat.S_ISLNK(member.external_attr >> 16)
                or member.compress_type not in {ZIP_STORED, ZIP_DEFLATED}
                or not 0 < member.file_size <= MAX_ENVELOPE or not 0 < member.compress_size <= MAX_ZIP):
            raise ValueError("Expected one bounded ciphertext member.")
        with archive.open(member) as stream:
            content = stream.read(MAX_ENVELOPE + 1)
        if len(content) != member.file_size:
            raise ValueError("Artifact member size mismatch.")
        return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    try:
        encrypted = extract(args.archive, args.sha256)
    except (OSError, BadZipFile, ValueError):
        parser.exit(2, "Encrypted fixture archive did not verify.\n")
    print(base64.b64encode(encrypted).decode("ascii"))


if __name__ == "__main__":
    main()
