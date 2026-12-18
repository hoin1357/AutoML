"""Inactive, POSIX-only fresh synthetic source issuer for a descriptive pilot.

Only an authenticated host may supply an operator opt-in. The issuer never
takes imported bytes or a dataset path, writes an input table, or grants any
evaluation capability. An observed plan still requires its normal approval.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
from hashlib import sha256 as _hash
import io
import os
from pathlib import Path
import re
import stat
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, model_validator

from . import studio_lifecycle
from ._artifact_io import json_bytes, sha256
from .contracts.common import Contract, SHA256
from .studio_observed_approval import DescriptionSourceProof, ProjectID

_NAMESPACE = ".observed-synthetic-originals-v1"
_MAX_RECEIPT = 4096
_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class SyntheticDescriptionOptIn(Contract, frozen=True):
    """Host-verified explicit opt-in to create synthetic descriptive data only."""
    action: Literal["generate_synthetic_description_only"]
    principal_sha256: SHA256
    consent_sha256: SHA256


class SyntheticGroupedDescriptionOptIn(Contract, frozen=True):
    """Host-verified opt-in for a new grouped pilot corpus, never a user source."""
    action: Literal["generate_grouped_synthetic_description_only"]
    principal_sha256: SHA256
    consent_sha256: SHA256


SyntheticOptIn = Annotated[SyntheticDescriptionOptIn | SyntheticGroupedDescriptionOptIn, Field(discriminator="action")]
_GROUPED_GENERATOR = "app-synthetic-grouped-observations.v1"
_CALENDAR_GENERATOR = "app-synthetic-observations.v1"


class _Original(Contract, frozen=True):
    generator: Literal["app-synthetic-observations.v1", "app-synthetic-grouped-observations.v1"]
    scope: Literal["description_only"]
    official_use: Literal["forbidden"]
    project_id: ProjectID
    cohort_id: ProjectID
    build_sha256: SHA256
    view_sha256: SHA256
    opt_in: SyntheticOptIn

    @model_validator(mode="after")
    def exact_generator(self):
        expected = _GROUPED_GENERATOR if type(self.opt_in) is SyntheticGroupedDescriptionOptIn else _CALENDAR_GENERATOR
        if self.generator != expected:
            raise ValueError("synthetic_description_generator_mismatch")
        return self


def _generate(cohort_id):
    """Deterministically regenerate the originally minted synthetic cohort."""
    if not _HEX32.fullmatch(cohort_id):
        raise ValueError("synthetic_description_invalid_cohort")
    text = io.StringIO(newline="")
    rows = csv.writer(text, lineterminator="\n")
    rows.writerow(("observed_day", "measured_quantity", "synthetic_observation"))
    for month in (1, 2):
        for day in range(1, 13):
            canonical_id = f"synth-{cohort_id}-{month:02}-{day:02}"
            value = int.from_bytes(_hash(canonical_id.encode("ascii")).digest()[:2], "big") % 101
            rows.writerow((f"2024-{month:02}-{day:02}", value, canonical_id))
    return text.getvalue().encode("ascii")


def _generate_grouped(cohort_id):
    if not _HEX32.fullmatch(cohort_id):
        raise ValueError("synthetic_description_invalid_cohort")
    text = io.StringIO(newline="")
    rows = csv.writer(text, lineterminator="\n")
    rows.writerow(("observed_day", "fixture_setting", "fixture_layout", "metric_one", "metric_two",
                   "metric_three", "synthetic_observation"))
    for i, setting in enumerate(("steady", "alternate")):
        for j, layout in enumerate(("front", "side")):
            for index in range(1, 7):
                value = index + i + j
                distinct = f"synth-{cohort_id}-{i}-{j}-{index}"
                rows.writerow((f"2024-01-{index:02}", setting, layout, value, 2 * value,
                               value + 4 if index != 5 else "", distinct))
    return text.getvalue().encode("ascii")


def _original_view(generator, cohort):
    return _generate_grouped(cohort) if generator == _GROUPED_GENERATOR else _generate(cohort)


@contextmanager
def _private(path):
    # The same local OS account is trusted. Do not claim cross-user or OS sandbox isolation.
    if (os.name != "posix" or not all(hasattr(os, key) for key in ("O_NOFOLLOW", "O_DIRECTORY"))
            or not path.is_absolute() or path.resolve(strict=True) != path):
        raise PermissionError("synthetic_description_private_workspace_required")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError("synthetic_description_private_workspace_required")
        yield fd
    finally:
        os.close(fd)


def _record_name(project_id):
    if type(project_id) is not str or not _HEX32.fullmatch(project_id):
        raise ValueError("synthetic_description_invalid_project")
    return "source-" + project_id + ".json"


def _read(fd, name):
    leaf = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd)
    with os.fdopen(leaf, "rb") as handle:
        info = os.fstat(handle.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != 0o400 or not 0 < info.st_size <= _MAX_RECEIPT):
            raise PermissionError("synthetic_description_invalid_receipt")
        raw = handle.read(_MAX_RECEIPT + 1)
    if len(raw) != info.st_size:
        raise PermissionError("synthetic_description_invalid_receipt")
    return raw


class SyntheticObservedStore:
    """Host-only store under an isolated app pilot workspace, not Studio projects."""

    def __init__(self, pilot_workspace: Path):
        self.workspace = pilot_workspace
        self.root = pilot_workspace / _NAMESPACE

    def create(self, *, project_id: str, opt_in: SyntheticOptIn):
        if type(opt_in) not in {SyntheticDescriptionOptIn, SyntheticGroupedDescriptionOptIn}:
            raise PermissionError("synthetic_description_explicit_opt_in_required")
        opt_in = type(opt_in).model_validate_json(opt_in.model_dump_json())
        name = _record_name(project_id)
        cohort = uuid4().hex
        generator = _GROUPED_GENERATOR if type(opt_in) is SyntheticGroupedDescriptionOptIn else _CALENDAR_GENERATOR
        view = _original_view(generator, cohort)
        original = _Original(generator=generator, scope="description_only",
            official_use="forbidden", project_id=project_id, cohort_id=cohort,
            build_sha256=studio_lifecycle.resume_contract(), view_sha256=sha256(view), opt_in=opt_in)
        raw = json_bytes(original.model_dump(mode="json"))
        with _private(self.workspace) as fd:
            try:
                os.mkdir(_NAMESPACE, mode=0o700, dir_fd=fd)
            except FileExistsError:
                pass
            else:
                os.fsync(fd)
        with _private(self.root) as fd:
            leaf = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400, dir_fd=fd)
            with os.fdopen(leaf, "wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.fsync(fd)
        return self.open(project_id=project_id, principal_sha256=opt_in.principal_sha256)

    def open(self, *, project_id: str, principal_sha256: str):
        _record_name(project_id)
        if type(principal_sha256) is not str or not _HEX64.fullmatch(principal_sha256):
            raise PermissionError("synthetic_description_principal_required")
        handle = _BoundSource(self, project_id, principal_sha256)
        handle._verified()
        return handle

    def verify_claim_metadata(self, proof: DescriptionSourceProof, *, principal_sha256: str):
        """Revalidate a captured grouped proof without opening or regenerating the source."""
        if (type(proof) is not DescriptionSourceProof or proof.scope != "description_only"
                or type(principal_sha256) is not str or not _HEX64.fullmatch(principal_sha256)):
            return False
        try:
            original, raw = _BoundSource(self, proof.project_id, principal_sha256)._receipt()
        except (OSError, ValueError):
            return False
        return (original.generator == _GROUPED_GENERATOR and original.scope == "description_only"
                and original.official_use == "forbidden" and type(original.opt_in) is SyntheticGroupedDescriptionOptIn
                and original.build_sha256 == proof.build_sha256 and original.view_sha256 == proof.view_sha256
                and sha256(raw) == proof.claim_sha256)


class _BoundSource:
    """Private bytes/authority for the observed approval executor, never a route response."""

    def __init__(self, store, project_id, principal):
        self.store = store
        self.project_id = project_id
        self.principal = principal

    def _receipt(self):
        with _private(self.store.root) as fd:
            raw = _read(fd, _record_name(self.project_id))
        original = _Original.model_validate_json(raw)
        if (json_bytes(original.model_dump(mode="json")) != raw or original.project_id != self.project_id
                or original.opt_in.principal_sha256 != self.principal
                or original.build_sha256 != studio_lifecycle.resume_contract()):
            raise PermissionError("synthetic_description_receipt_mismatch")
        return original, raw

    def _verified(self):
        original, raw = self._receipt()
        view = _original_view(original.generator, original.cohort_id)
        if sha256(view) != original.view_sha256:
            raise PermissionError("synthetic_description_view_mismatch")
        return original, view, raw

    def private_view(self):
        return self._verified()[1]

    def verify_description_view(self, *, project_id, build_sha256, view_sha256):
        if project_id != self.project_id:
            return None
        try:
            original, _, raw = self._verified()
        except (OSError, ValueError):
            return None
        if (build_sha256, view_sha256) != (original.build_sha256, original.view_sha256):
            return None
        return DescriptionSourceProof(scope="description_only", project_id=original.project_id,
            build_sha256=original.build_sha256, view_sha256=original.view_sha256, claim_sha256=sha256(raw))
