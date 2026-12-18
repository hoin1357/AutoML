"""Private synthetic worker: project a separately received role selection onto sealed CV facts.

No route, grant issuer, network call, fitting, ranking, prediction or official evaluation.
A private host must independently authenticate admission, measurement and the later role
receipt after every restart. A project's own files cannot authorize their own publication.
"""
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Annotated, Callable, Literal

from pydantic import Field

from . import studio_lifecycle
from ._artifact_io import json_bytes, read_json, sha256
from .contracts.common import Contract, ID, SHA256, canonical_sha256
from .studio_observed_report_store import _directory, _publish_new, _read_private


class _Row(Contract, frozen=True):
    candidate_sha256: SHA256
    fold_id: ID
    train_rows: Annotated[int, Field(gt=0, le=10_000)]
    validation_rows: Annotated[int, Field(gt=0, le=10_000)]
    metric_id: Literal['mae', 'rmse']
    value: Annotated[float, Field(ge=0)]


class _Measured(Contract, frozen=True):
    proposal_sha256: SHA256
    observations: tuple[_Row, ...] = Field(min_length=1, max_length=16)


class SelectForReport(Contract, frozen=True):
    action: Literal['report']
    evidence_sha256: SHA256
    # Ordinals address the exact original worker response. Never sort them or infer a default.
    ordinals: tuple[Annotated[int, Field(ge=0, lt=16)], ...] = Field(min_length=1, max_length=16)


class AcceptedDevelopmentReport(Contract, frozen=True):
    cohort: Literal['isolated_synthetic']
    project_id: Annotated[str, Field(pattern=r'^[a-f0-9]{32}$')]
    generation: Annotated[str, Field(pattern=r'^[a-f0-9]{32}$')]
    principal_sha256: SHA256
    build_sha256: SHA256
    proposal_sha256: SHA256
    # The executor receipt, not the role, pins the full original on-disk evidence bytes.
    executor_evidence_file_sha256: SHA256
    role_request_sha256: SHA256
    role_response_sha256: SHA256
    accepted_action_sha256: SHA256
    selection: SelectForReport


@dataclass(frozen=True)
class DevelopmentReportReplay:
    # Trusted host resolver, never exposed in a route or populated from project files.
    active_grant: Callable[[Path], AcceptedDevelopmentReport | None]


def _require(ok):
    if not ok:
        raise PermissionError('synthetic_development_report_unavailable')


def replay(project, settings, capability):
    """Create once or reopen byte-identically. Return no artifact on revocation/tamper."""
    _require(type(capability) is DevelopmentReportReplay and isinstance(project, Path))
    evidence_path = project / 'development-cv.evidence.v1.json'
    report_path = project / 'development-cv.report.v1.json'

    def authorize():
        _directory(project.parent)
        _directory(project, parent_private=True)
        grant = capability.active_grant(project)
        _require(type(grant) is AcceptedDevelopmentReport)
        grant = AcceptedDevelopmentReport.model_validate_json(grant.model_dump_json())
        _require(type(settings) is dict and settings == {'generation': grant.generation}
                 and project.name == grant.project_id and grant.build_sha256 == studio_lifecycle.resume_contract()
                 and grant.accepted_action_sha256 == canonical_sha256(grant.selection.model_dump(mode='json')))
        allowed = {'meta.json', 'worker.json', evidence_path.name}
        _require({p.name for p in project.iterdir()} in (allowed, allowed | {report_path.name}))
        _require(read_json(project / 'meta.json') == {'id': project.name, 'purpose': 'synthetic_development_cv_v1',
                 'generation': grant.generation, 'principal_sha256': grant.principal_sha256,
                 'resume_contract': grant.build_sha256})
        studio_lifecycle.check_worker(project, grant.generation)
        return grant

    grant = authorize()
    original = _read_private(evidence_path)
    _require(sha256(original) == grant.executor_evidence_file_sha256)
    measured = _Measured.model_validate_json(original)
    facts = measured.model_dump(mode='json')
    _require(original == json_bytes(facts) and measured.proposal_sha256 == grant.proposal_sha256
             and canonical_sha256({'contract': 'development-cv-measurements-v1', 'evidence': facts})
             == grant.selection.evidence_sha256)
    order = grant.selection.ordinals
    _require(len(set(order)) == len(order) and max(order) < len(measured.observations))
    raw = json_bytes({'kind': 'development_cv_report.v1', 'scope': 'synthetic_development_only',
                      'official_evaluation': False, 'model_exported': False, 'prediction': False,
                      'grant_sha256': canonical_sha256(grant.model_dump(mode='json')),
                      'observations': [facts['observations'][i] for i in order]})
    _require(authorize() == grant)
    if not os.path.lexists(report_path):
        try:
            _publish_new(report_path, raw)
        except FileExistsError:
            pass  # Concurrent same-grant replay still must authenticate exact bytes below.
    _require(_read_private(report_path) == raw and _read_private(evidence_path) == original and authorize() == grant)
    return raw


class SealedDevelopmentRun(Contract, frozen=True):
    """Independent execution receipt issued AFTER an actual worker result, not a role or request."""
    project_id: Annotated[str, Field(pattern=r'^[a-f0-9]{32}$')]
    generation: Annotated[str, Field(pattern=r'^[a-f0-9]{32}$')]
    principal_sha256: SHA256
    build_sha256: SHA256
    proposal_sha256: SHA256
    executor_evidence_file_sha256: SHA256
    cohort: Literal['isolated_synthetic']


def retain_worker_result(project, evidence, *, sealed_run):
    """Host-only side effect after measurement; never calls any model or chooses a result.

    An independent receipt resolver is required. No receipt defaults, no overwrite, no
    training on restart. A measurement journal cannot release or create a report.
    """
    from dataclasses import asdict
    from .model_lab.development_cv import DevelopmentEvidence

    _require(type(evidence) is DevelopmentEvidence and isinstance(project, Path) and callable(sealed_run))
    path = project / 'development-cv.evidence.v1.json'

    def current():
        _directory(project.parent)
        _directory(project, parent_private=True)
        pin = sealed_run(project)
        _require(type(pin) is SealedDevelopmentRun)
        pin = SealedDevelopmentRun.model_validate_json(pin.model_dump_json())
        _require(project.name == pin.project_id and studio_lifecycle.resume_contract() == pin.build_sha256
                 and read_json(project/'meta.json') == {'id': project.name, 'purpose': 'synthetic_development_cv_v1',
                    'generation': pin.generation, 'principal_sha256': pin.principal_sha256,
                    'resume_contract': pin.build_sha256})
        studio_lifecycle.check_worker(project, pin.generation)
        allowed = {'meta.json', 'worker.json'}
        _require({p.name for p in project.iterdir()} in (allowed, allowed | {path.name}))
        return pin

    pin = current()
    raw = json_bytes(asdict(evidence))
    _require(0 < len(raw) <= 65_536 and sha256(raw) == pin.executor_evidence_file_sha256)
    value = _Measured.model_validate_json(raw)
    _require(value.proposal_sha256 == pin.proposal_sha256 and json_bytes(value.model_dump(mode='json')) == raw)
    _require(current() == pin)
    if not os.path.lexists(path):
        try:
            _publish_new(path, raw)
        except FileExistsError:
            pass
    _require(_read_private(path) == raw and current() == pin)
    return pin.executor_evidence_file_sha256
