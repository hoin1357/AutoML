"""Host-only metadata dispatch custody for one fresh stock CSV intake."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import stat
from typing import Callable

from pydantic import TypeAdapter

from . import studio_lifecycle
from ._artifact_io import require_plain
from .broker.capabilities import _column_name, reserved_identifier
from .broker.dot_assisted_transport import _private
from .contracts.common import SHA256, canonical_sha256
from .studio_desktop import input_name


@dataclass(frozen=True)
class IntakeTransmissionPermit:
    """A local operator's metadata-only scope, never authentication or training consent."""
    source_sha256: str
    ordered_columns: tuple[str, ...]
    policy_revision_sha256: str
    current_policy_revision: Callable[[], str | None]
    admitted_calculation_catalog_sha256: str | None = None


@contextmanager
def _open_plain(path: Path):
    if path.resolve(strict=True) != path:
        raise PermissionError("intake_input_is_not_direct")
    info = require_plain(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= 70_000_000:
        raise PermissionError("intake_input_not_plain_local_file")
    if os.name == "nt":
        import msvcrt
        from .studio_win_file_identity import _Standard, _information, open_read, path_identity, stream_identity

        identity = path_identity(path)
        with open_read(path) as stream:
            handle=msvcrt.get_osfhandle(stream.fileno())
            if stream_identity(stream) != identity or _information(handle, 1, _Standard()).links != 1:
                raise PermissionError("intake_input_identity_changed")
            yield stream, identity
    else:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            fd = os.fstat(stream.fileno())
            if (fd.st_dev, fd.st_ino, fd.st_nlink) != (info.st_dev, info.st_ino, 1):
                raise PermissionError("intake_input_identity_changed")
            yield stream, (fd.st_dev, fd.st_ino, fd.st_size, fd.st_mtime_ns, fd.st_ctime_ns)


def _read_record(path):
    with _open_plain(path) as (stream, _):
        raw = stream.read(1_048_577)
    if len(raw) > 1_048_576:
        raise PermissionError("intake_record_oversized")
    data = json.loads(raw)
    if type(data) is not dict:
        raise PermissionError("intake_record_not_object")
    return data


def _visible(columns):
    visible = []
    for name in columns:
        try:
            if not reserved_identifier(name):
                visible.append(_column_name(name))
        except ValueError:
            continue
    return tuple(visible)


def _snapshot(project, worker_generation, permit, current_catalog_sha256):
    if (permit.current_policy_revision() != permit.policy_revision_sha256
            or current_catalog_sha256() != permit.admitted_calculation_catalog_sha256):
        raise PermissionError("metadata_transmission_scope_revoked")
    with _private(project):
        # Independent of lru_cache held for ordinary resume behavior.
        build = studio_lifecycle.resume_contract.__wrapped__()
        meta = _read_record(project / "meta.json")
        worker = _read_record(project / "worker.json")
        if (meta.get("id") != project.name or meta.get("resume_contract") != build
                or meta.get("autonomous_research_intake") != "v1" or not meta.get("search_only")
                or meta.get("provider") != "dot_assisted" or meta.get("public_research") is not False
                or meta.get("model") != "gpt-6.2-astra" or meta.get("effort") != "ultra"
                or worker.get("pid") != os.getpid() or worker.get("generation") != worker_generation):
            raise PermissionError("intake_project_build_or_worker_changed")
        studio_lifecycle.check_worker(project, worker_generation)
        profile = meta["profile"]
        if (meta.get("source_profile") or profile.get("tables") or input_name(profile) != "input.csv"
                or tuple(profile["columns"]) != permit.ordered_columns):
            raise PermissionError("intake_stock_single_table_schema_mismatch")
        with _open_plain(project / "input.csv") as (stream, identity):
            source_sha = file_digest(stream, "sha256").hexdigest()
        if source_sha != permit.source_sha256:
            raise PermissionError("intake_source_digest_mismatch")
    if (permit.current_policy_revision() != permit.policy_revision_sha256
            or current_catalog_sha256() != permit.admitted_calculation_catalog_sha256):
        raise PermissionError("metadata_transmission_scope_revoked")
    return {
        "project":project.name, "generation":worker_generation, "build_sha256":build,
        "source_sha256":source_sha, "schema_sha256":canonical_sha256(profile),
        "physical_identity_sha256":canonical_sha256(identity),
        "policy_revision_sha256":permit.policy_revision_sha256,
        "catalog_sha256":permit.admitted_calculation_catalog_sha256,
        "goal_sha256":canonical_sha256(meta["message"]),
        "transport_sha256":canonical_sha256({k:meta[k] for k in (
            "provider","model","effort","search_only","public_research","max_seconds","dot_max_calls")}),
        "visible_columns_sha256":canonical_sha256(_visible(permit.ordered_columns)),
        "transmission_scope":"local_host_metadata_only_not_user_approval",
    }


@dataclass(frozen=True)
class FrozenIntakeCustody:
    project: Path
    generation: str
    permit: IntakeTransmissionPermit
    pins_sha256: str
    current_catalog_sha256: Callable[[], str | None]

    @property
    def visible_columns(self):
        return _visible(self.permit.ordered_columns)

    def current(self):
        try:
            return canonical_sha256(_snapshot(self.project, self.generation, self.permit,
                                              self.current_catalog_sha256)) == self.pins_sha256
        except (OSError, ValueError, TypeError, KeyError):
            return False


def seal_intake(project, generation, permit, *, current_catalog_sha256, origin_meta_sha256):
    if (type(permit) is not IntakeTransmissionPermit or type(permit.ordered_columns) is not tuple
            or not permit.ordered_columns or len(set(permit.ordered_columns)) != len(permit.ordered_columns)
            or not all(type(c) is str for c in permit.ordered_columns)):
        raise PermissionError("explicit_metadata_transmission_scope_required")
    for value in (permit.source_sha256, permit.policy_revision_sha256, origin_meta_sha256):
        TypeAdapter(SHA256).validate_python(value)
    if permit.admitted_calculation_catalog_sha256 is not None:
        TypeAdapter(SHA256).validate_python(permit.admitted_calculation_catalog_sha256)
    with _private(project):
        # Compare to the app-owned canonical metadata before the optional
        # on-ready callback or role could inspect/alter private artifacts.
        if canonical_sha256(_read_record(project / "meta.json")) != origin_meta_sha256:
            raise PermissionError("original_studio_upload_profile_changed")
        pins = _snapshot(project, generation, permit, current_catalog_sha256)
        if canonical_sha256(_read_record(project / "meta.json")) != origin_meta_sha256:
            raise PermissionError("original_studio_upload_profile_changed")
    return FrozenIntakeCustody(project, generation, permit, canonical_sha256(pins), current_catalog_sha256)
