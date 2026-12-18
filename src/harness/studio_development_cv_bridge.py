"""Private Studio worker bridge for one exact synthetic development execution.

No app route, CLI option, authority issuer, source opener, report or persistence.
Only a host-owned test capability can select this worker branch.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import re
from time import monotonic
from typing import Protocol

from . import studio_lifecycle
from ._artifact_io import read_json
from .model_lab.development_cv import (
    ApprovedDevelopmentInput, DevelopmentCVPlan, DevelopmentEvidence, execute_development_cv,
)
from .model_lab.kitchen import worker_deadline


_PURPOSE = "synthetic_development_cv_v1"
_PRIVATE_FILES = {"meta.json", "worker.json"}
_HEX32 = re.compile("[a-f0-9]{32}")
_HEX64 = re.compile("[a-f0-9]{64}")
_MAX_WALL_SECONDS = 120
# These exact source/view pairs grant no model, fold or metric choices.
_SYNTHETIC_SNAPSHOT_PINS = frozenset({
    ("8e14a3112ffb6602bac0b82ef52c37b749bbc9665caffadcd9dff107a86d11b6",
     "b6ad8f78a9ee8f74e03ee0d5f42f981e010915e08f929e2165a0d5805a73bef9"),
    ("a681ec4d2bff31bafbe25b53968ea686c7bc5ddb2477819c587645741a7381ec",
     "3abac54efef3783e2d77394b33df85ee2c41eeb7d88d5fe75f5bee023c5399be"),
})


@dataclass(frozen=True)
class SyntheticDevelopmentCVBinding:
    project: Path
    principal_sha256: str
    worker_generation: str
    build_sha256: str
    purpose: str
    receipt_id: str
    accepted_plan_sha256: str
    source_sha256: str
    view_sha256: str


class SyntheticDevelopmentCVHost(Protocol):
    """Injected fixture host; never construct from an HTTP body or worker settings.

    Verify the active session and allowed source in check_active, even once
    consumed. consume must recheck the whole binding and atomically spend it
    against the same current host state before providing generated input.
    Never hydrate a grant or authorize an ordinary, descriptive or protected view.
    """

    def check_active(self, binding: SyntheticDevelopmentCVBinding) -> bool: ...
    def consume(self, binding: SyntheticDevelopmentCVBinding) -> ApprovedDevelopmentInput: ...


@dataclass(frozen=True)
class SyntheticDevelopmentCVJob:
    principal_sha256: str
    worker_generation: str
    receipt_id: str
    accepted_plan_sha256: str
    plan: DevelopmentCVPlan
    host: SyntheticDevelopmentCVHost


@dataclass(frozen=True)
class _BoundAuthority:
    binding: SyntheticDevelopmentCVBinding
    host: SyntheticDevelopmentCVHost

    def consume(self, receipt_id, *, proposal_sha256):
        if (receipt_id != self.binding.receipt_id or proposal_sha256 != self.binding.accepted_plan_sha256
                or self.host.check_active(self.binding) is not True):
            raise PermissionError("synthetic_cv_approval_unavailable")
        return self.host.consume(self.binding)


def run_synthetic_development_cv(project, settings, job) -> DevelopmentEvidence:
    if (type(job) is not SyntheticDevelopmentCVJob or type(settings) is not dict
            or settings != {"generation": job.worker_generation} or type(job.plan) is not DevelopmentCVPlan
            or type(job.worker_generation) is not str or not _HEX32.fullmatch(job.worker_generation)
            or type(job.principal_sha256) is not str or not _HEX64.fullmatch(job.principal_sha256)
            or type(job.receipt_id) is not str or not 1 <= len(job.receipt_id) <= 200
            or not isinstance(project, Path) or not project.is_absolute() or not _HEX32.fullmatch(project.name)):
        raise PermissionError("synthetic_cv_host_only")
    plan = DevelopmentCVPlan.model_validate(job.plan.model_dump(mode="python"))
    bound_build = studio_lifecycle.resume_contract()
    if (plan.project_id != project.name or plan.generation != int(job.worker_generation, 16)
            or plan.build_sha256 != bound_build or job.accepted_plan_sha256 != plan.digest()
            or (plan.source_sha256, plan.view_sha256) not in _SYNTHETIC_SNAPSHOT_PINS):
        raise PermissionError("synthetic_cv_context_mismatch")
    wall_seconds = len(plan.folds) * len(plan.candidate_sha256s) * plan.timeout_seconds
    if wall_seconds > _MAX_WALL_SECONDS:
        raise ValueError("synthetic_cv_budget_exceeds_cap")
    binding = SyntheticDevelopmentCVBinding(
        project, job.principal_sha256, job.worker_generation, bound_build, _PURPOSE, job.receipt_id,
        job.accepted_plan_sha256, plan.source_sha256, plan.view_sha256)
    deadline = monotonic() + wall_seconds

    def require_current():
        if (monotonic() >= deadline or job.host.check_active(binding) is not True
                or project.resolve(strict=True) != project
                or {p.name for p in project.iterdir()} != _PRIVATE_FILES):
            raise PermissionError("synthetic_cv_context_unavailable")
        meta = read_json(project / "meta.json")
        if (meta != {"id": project.name, "purpose": _PURPOSE, "principal_sha256": job.principal_sha256,
                     "generation": job.worker_generation, "resume_contract": bound_build}
                or studio_lifecycle.worker_ref(project).get("pid") != os.getpid()):
            raise PermissionError("synthetic_cv_context_mismatch")
        studio_lifecycle.check_worker(project, job.worker_generation)
        return deadline

    require_current()
    with worker_deadline(require_current):
        evidence = execute_development_cv(plan, receipt_id=job.receipt_id,
                                          authority=_BoundAuthority(binding, job.host), enabled=True)
    require_current()  # No measurements leave this worker if context changed during the computation.
    return evidence
