"""Opt-in, one-project synthetic observed report capability, not a model/report registry."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Annotated, Literal, Callable

from pydantic import Field

from . import studio_lifecycle
from ._artifact_io import json_bytes, read_artifact_bytes, require_plain, sha256
from .contracts.common import Contract, SHA256, canonical_sha256
from .observed_association import ReportObserved
from .studio_observed_approval import ObservedApproval
from .studio_observed_report import NarrativeReceipt, ObservedNarrative, build_grouped_observed_report

_NAME = "observed-report.v1.json"
_LIMIT = 65_536
_SYNTHETIC_NOTE = "합성 시험 데이터(실데이터 아님)\n\n"
_HEX32 = re.compile(r"[a-f0-9]{32}")


class ObservedPilotGrant(Contract, frozen=True):
    """Private lookup result only: independently authorized synthetic cohort with accepted role receipt."""

    cohort: Literal["isolated_synthetic"]
    project_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
    build_sha256: SHA256
    source_claim_sha256: SHA256
    approval_turn: Annotated[int, Field(ge=1, le=1_000_000)]
    offer_sha256: SHA256
    evidence_ids: list[SHA256] = Field(min_length=1, max_length=8)
    receipt: NarrativeReceipt


def _require(ok):
    if not ok:
        raise PermissionError("Observed synthetic report is unavailable.")


def _directory(path, *, parent_private=False):
    _require(path.is_absolute() and path.resolve(strict=True) == path)
    info = require_plain(path)
    _require(stat.S_ISDIR(info.st_mode))
    if os.name == "nt":
        from . import dot_windows_private as private

        with private.private_directory(path, parent_private=parent_private):
            return
    _require(os.name == "posix" and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700)


def _publish_new(path, raw):
    """Publish once. A failed verification never makes a file downloadable."""
    if os.name == "nt":
        from . import dot_windows_private as private

        # Keep every ancestor pinned through the NTFS rename and DACL validation.
        with private.private_directory(path.parent):
            private.write_new_bytes(path, raw)
        return
    staged = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".observed-report-", delete=False) as stream:
            staged = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_private(path):
    if os.name == "nt":
        from . import dot_windows_private as private

        with private.private_directory(path.parent):
            return private.read_bytes(path, limit=_LIMIT)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        _require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1
                 and stat.S_IMODE(info.st_mode) == 0o600 and 0 < info.st_size <= _LIMIT)
        raw = stream.read(_LIMIT + 1)
        after = os.fstat(stream.fileno())
        _require(len(raw) == info.st_size == after.st_size and info.st_mtime_ns == after.st_mtime_ns
                 and info.st_ctime_ns == after.st_ctime_ns and after.st_nlink == 1)
        return raw


class ObservedPilotReportStore:
    """One isolated project, one immutable file, one co-located release.

    The injected verifier is the synthetic pilot's trusted source and actual
    role receipt resolver. No endpoint accepts it. Restart loses release
    authority; an orphan or independently rewritten self-consistent file is
    never shown. This is not production or cross-process resume.
    """

    def __init__(self, storage: Path, *, project_id: str,
                 verify_grant: Callable[[Path], ObservedPilotGrant | None]):
        _require(type(project_id) is str and _HEX32.fullmatch(project_id) and callable(verify_grant))
        _directory(storage)
        self._storage = storage
        self._project = storage / project_id
        self._verify_grant = verify_grant
        self._lock = Lock()
        self._released = None

    @property
    def storage(self):
        return self._storage

    def _verified(self, project, *, statuses):
        _require(project == self._project)
        _directory(self._storage)
        _directory(project, parent_private=True)
        run = project / "run"
        _directory(run, parent_private=True)
        _require(not os.path.lexists(project / "cancel") and not os.path.lexists(project / "restart.pending.json"))
        grant = self._verify_grant(project)
        _require(type(grant) is ObservedPilotGrant)
        grant = ObservedPilotGrant.model_validate_json(grant.model_dump_json())
        _require(grant.project_id == project.name and grant.build_sha256 == studio_lifecycle.resume_contract())
        state = json.loads(read_artifact_bytes(project / "state.json", limit=4_000_000))
        _require(type(state) is dict and state.get("status") in statuses
                 and state.get("generation") == grant.receipt.generation
                 and studio_lifecycle.worker_ref(project).get("generation") == grant.receipt.generation)
        return grant, run / _NAME

    def publish(self, approval: ObservedApproval, *, disposition: ReportObserved, records,
                narrative: ObservedNarrative, receipt: NarrativeReceipt, check_limits):
        """Trusted stock pilot worker only; no external submission or data read."""
        _require(type(approval) is ObservedApproval and type(disposition) is ReportObserved
                 and type(receipt) is NarrativeReceipt and callable(check_limits))
        with self._lock:
            _require(self._released is None)
            check_limits()
            grant, path = self._verified(approval.project, statuses={"running", "completed"})
            _require(receipt == grant.receipt and disposition.evidence_ids == grant.evidence_ids)
            raw = build_grouped_observed_report(
                approval, turn=grant.approval_turn, offer_sha256=grant.offer_sha256, disposition=disposition,
                records=records, narrative=narrative, receipt=receipt, check_limits=check_limits,
                expected_source_claim_sha256=grant.source_claim_sha256,
            )
            # The verified grant, not the narrative or an HTTP flag, supplies
            # synthetic provenance. Seal and hash the exact delivered text here.
            artifact = json.loads(raw)
            artifact["cohort"] = grant.cohort
            artifact["text"] = _SYNTHETIC_NOTE + artifact["text"]
            raw = json_bytes(artifact)
            _require(len(raw) <= _LIMIT)
            check_limits()
            _require(self._verified(approval.project, statuses={"running", "completed"}) == (grant, path))
            _publish_new(path, raw)
            _require(_read_private(path) == raw)
            check_limits()
            _require(self._verified(approval.project, statuses={"running", "completed"}) == (grant, path))
            # The grant's consumed offer hash already binds the immutable source
            # and role selection; the builder reverified the actual approval.
            self._released = (canonical_sha256(grant.model_dump(mode="json")), sha256(raw))
            return self._released[1]

    def download(self, project: Path):
        with self._lock:
            _require(self._released is not None)
            grant, path = self._verified(project, statuses={"completed"})
            grant_digest, artifact_digest = self._released
            _require(canonical_sha256(grant.model_dump(mode="json")) == grant_digest)
            raw = _read_private(path)
            _require(sha256(raw) == artifact_digest)
            item = json.loads(raw)
            _require(json_bytes(item) == raw and type(item.get("text")) is str
                     and item.get("kind") == "studio_observed_report.v1" and item.get("scope") == "description_only"
                     and item.get("cohort") == grant.cohort and item["text"].startswith(_SYNTHETIC_NOTE)
                     and item.get("project_id") == grant.project_id and item.get("approval_turn") == grant.approval_turn
                     and item.get("offer_sha256") == grant.offer_sha256 and item.get("evidence_ids") == grant.evidence_ids
                     and item.get("receipt") == grant.receipt.model_dump(mode="json")
                     and item.get("model_created") is item.get("official_evaluation") is item.get("prediction") is False)
            _require(self._verified(project, statuses={"completed"}) == (grant, path))
            return item["text"].encode("utf-8")
