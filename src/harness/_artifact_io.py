"""Bounded regular-file reads and canonical artifact hashes for onboarding."""

import hashlib
import json
import stat
from pathlib import Path


def json_bytes(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class ArtifactIntegrityError(RuntimeError):
    pass


def require_plain(path: Path):
    details = path.lstat()
    if stat.S_ISLNK(details.st_mode) or (
        getattr(details, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ArtifactIntegrityError("Artifact storage contains an indirect path.")
    return details


def read_artifact_bytes(path: Path, *, limit=70_000_000):
    meta = require_plain(path)
    if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= limit:
        raise ValueError("Invalid regular artifact file or size.")
    return path.read_bytes()


def read_json(path):
    return json.loads(read_artifact_bytes(Path(path)))
