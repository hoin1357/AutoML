"""Materialize one encrypted Studio request after verifying its official GitHub ZIP digest."""
import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import stat
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

MAX_ZIP = 737_280
MAX_ENVELOPE = 705_024


def extract(path, expected_digest):
    if not re.fullmatch(r"(sha256:)?[0-9a-f]{64}", expected_digest):
        raise ValueError
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_ZIP:
        raise ValueError
    with path.open("rb") as stream:
        raw = stream.read(MAX_ZIP + 1)
    if len(raw) > MAX_ZIP or sha256(raw).hexdigest() != expected_digest.removeprefix("sha256:"):
        raise ValueError
    with ZipFile(BytesIO(raw)) as archive:
        member, = archive.infolist()
        if (member.filename != "request.ciphertext.json" or member.is_dir()
                or stat.S_ISLNK(member.external_attr >> 16)
                or member.compress_type not in {ZIP_STORED, ZIP_DEFLATED}
                or not 0 < member.file_size <= MAX_ENVELOPE or not 0 < member.compress_size <= MAX_ZIP):
            raise ValueError
        with archive.open(member) as stream:
            content = stream.read(MAX_ENVELOPE + 1)
        if len(content) != member.file_size:
            raise ValueError
        return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("private_directory", type=Path)
    parser.add_argument("sequence")
    args = parser.parse_args()
    try:
        directory = args.private_directory.absolute()
        st = directory.lstat()
        if (not re.fullmatch(r"(?:[1-9]|1[0-9]|report)", args.sequence)
                or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid()
                or st.st_mode & 0o077 or directory.resolve() != directory):
            raise ValueError
        content = extract(args.archive, args.sha256)
        output = directory / f"out-{args.sequence}.cipher"
        fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        print(sha256(content).hexdigest())
    except (OSError, BadZipFile, ValueError):
        parser.exit(2, "Encrypted Studio archive did not verify.\n")


if __name__ == "__main__":
    main()
