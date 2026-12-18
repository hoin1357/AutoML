"""Private app-authored synthetic report-or-hold call, separate from fitting.

No routes, raw data, report writes, evaluator calls, or provider attestation.
An external relay witness must independently pin the exact request and reply;
this module checks evidence and action but cannot create such a witness.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, model_validator

from . import studio_lifecycle
from ._artifact_io import json_bytes, read_json, sha256
from .broker.context import RoleContext
from .broker import dot_assisted_transport as relay
from .broker.dot_assisted_transport import DotAssistedTransport, EFFORT, MODEL
from .broker.injection_guard import validate_output
from .broker.release import canonical_json
from .broker.transport import send_attempt
from .contracts.common import Contract, SHA256, canonical_sha256
from .studio_development_report_replay import (
    AcceptedDevelopmentReport, SealedDevelopmentRun, SelectForReport, _Measured,
)
from .studio_observed_report_store import _directory, _publish_new, _read_private
from .studio_research_selector import DispatchResult, _parse, _provider_object

_ID = Annotated[str, Field(pattern=r'^[a-f0-9]{32}$')]
_INSTRUCTION = (
    'Choose whether to report a selection of these exact synthetic development measurements or hold. '
    'If reporting, give distinct displayed ordinals in the order you want them presented. '
    'Do not rank, average, infer a final score, or add unsupported observations. '
    'Echo the attempt and use null ordinals if holding.'
)


class DevelopmentReportEnvelope(Contract):
    attempt: _ID
    action: Literal['report', 'hold']
    ordinals: list[Annotated[int, Field(ge=0, lt=16)]] | None = Field(min_length=1, max_length=16)

    @model_validator(mode='after')
    def explicit_selection(self):
        if ((self.action == 'report') != (self.ordinals is not None)
                or (self.ordinals and len(set(self.ordinals)) != len(self.ordinals))):
            raise ValueError('development_report_requires_explicit_unique_ordinals')
        return self


@dataclass(frozen=True)
class ReportWireWitness:
    """Host captured the claim bytes before forwarding and the reply before submitting.

    Trusted local operator boundary, not a deserialized project/role grant and
    not provider identity, usage or proof that a model was used.
    """
    ticket: str
    request: bytes
    request_sha256: str
    response_sha256: str


def _caller_error():
    return PermissionError('synthetic_report_selection_unavailable')


def request_report_selection(project: Path, mailbox: Path, *, sealed_run, wire_witness,
                             max_seconds: float = 120.0) -> AcceptedDevelopmentReport | None:
    """Use only app-originated messages and return at most one report grant, no publication."""
    if mailbox.parent != project.parent or mailbox == project:
        raise _caller_error()
    _directory(project.parent)
    _directory(mailbox, parent_private=True)
    evidence_path = project / 'development-cv.evidence.v1.json'

    def current():
        _directory(project, parent_private=True)
        pin = sealed_run(project)
        if type(pin) is not SealedDevelopmentRun:
            raise _caller_error()
        pin = SealedDevelopmentRun.model_validate_json(pin.model_dump_json())
        if (pin.project_id != project.name or pin.build_sha256 != studio_lifecycle.resume_contract()
                or {p.name for p in project.iterdir()} != {'meta.json', 'worker.json', evidence_path.name}
                or read_json(project / 'meta.json') != {
                    'id': project.name, 'purpose': 'synthetic_development_cv_v1', 'generation': pin.generation,
                    'principal_sha256': pin.principal_sha256, 'resume_contract': pin.build_sha256}):
            raise _caller_error()
        studio_lifecycle.check_worker(project, pin.generation)
        original = _read_private(evidence_path)
        if sha256(original) != pin.executor_evidence_file_sha256:
            raise _caller_error()
        facts = _Measured.model_validate_json(original).model_dump(mode='json')
        if json_bytes(facts) != original or facts['proposal_sha256'] != pin.proposal_sha256:
            raise _caller_error()
        return pin, facts

    pin, facts = current()
    # Reserve one immutable project/evidence-specific turn outside the project
    # work area. No duplicate dispatch via a fresh mailbox or after uncertain close.
    claim = project.parent / ('.report-role-' + canonical_sha256(pin.model_dump(mode='json')))
    try:
        _publish_new(claim, b'synthetic-development-report-role-v1')
    except FileExistsError as exc:
        raise _caller_error() from exc
    if current() != (pin, facts):
        raise _caller_error()
    attempt = uuid4().hex
    # Stable display aliases, no source/plan hashes, paths, raw/full evaluation
    # rows, nor raw candidate identifiers leave this boundary.
    aliases = {}
    visible = []
    for ordinal, row in enumerate(facts['observations']):
        code = row['candidate_sha256']
        candidate = aliases.setdefault(code, f"c{len(aliases) + 1:02d}")
        visible.append({'ordinal': ordinal, 'candidate': candidate, 'metric': row['metric_id'], 'value': row['value']})
    body = {'scope': 'synthetic_development_only', 'attempt': attempt, 'observations': visible}
    validate_output(body, _INSTRUCTION)
    schema = _provider_object(DevelopmentReportEnvelope)
    context = RoleContext((("system", _INSTRUCTION), ("user", canonical_json(body))),
                          'development_cv_report', DevelopmentReportEnvelope.__name__, canonical_json(schema),
                          max_output_tokens=256)
    transport = DotAssistedTransport(mailbox, project_id=pin.project_id, model=MODEL, effort=EFFORT,
                                    max_calls=1, max_seconds=max_seconds,
                                    max_request_bytes=32_768, max_response_bytes=16_384)
    reply = send_attempt(transport, context)
    result = _parse(reply, DevelopmentReportEnvelope, schema, _INSTRUCTION)
    if isinstance(result, DispatchResult) or result.attempt != attempt:
        raise _caller_error()
    witness = wire_witness(project)
    if (type(witness) is not ReportWireWitness or not _same_completed_call(
            mailbox, pin.project_id, context, witness, reply.output.encode('utf-8')) or current() != (pin, facts)):
        raise _caller_error()
    if result.action == 'hold':
        return None
    if max(result.ordinals) >= len(visible):
        raise _caller_error()
    selection = SelectForReport(action='report', ordinals=tuple(result.ordinals), evidence_sha256=canonical_sha256(
        {'contract': 'development-cv-measurements-v1', 'evidence': facts}))
    return AcceptedDevelopmentReport(
        **pin.model_dump(), selection=selection,
        role_request_sha256=witness.request_sha256, role_response_sha256=witness.response_sha256,
        accepted_action_sha256=canonical_sha256(selection.model_dump(mode='json')),
    )


def _same_completed_call(mailbox, project_id, context, witness, response):
    if (type(witness.ticket) is not str or not re.fullmatch(r'[a-f0-9]{32}', witness.ticket)
            or type(witness.request) is not bytes or not 0 < len(witness.request) <= 32_768
            or sha256(witness.request) != witness.request_sha256 or sha256(response) != witness.response_sha256):
        return False
    try:
        with relay._locked(mailbox) as root:
            run = relay._read_json(root / 'run.json')
            if (run.get('project_id') != project_id or run.get('calls') != 1 or run.get('active') is not None
                    or run.get('request_bytes') != len(witness.request) or run.get('response_bytes') != len(response)
                    or (root / 'cancel').exists() or (root / 'stopped.json').exists()):
                return False
            call = relay._call(root, witness.ticket)
            request = relay._read_bytes(call / 'request.json', limit=32_768)
            submit = relay._read_bytes(call / 'reply.json', limit=16_384)
            if request != witness.request or submit != response:
                return False
            claim = relay._read_json(call / 'claim.json')
            terminal = relay._read_json(call / 'terminal.json')
            if (claim != {'ticket': witness.ticket, 'request_sha256': witness.request_sha256}
                    or terminal != {'status': 'completed', 'request_sha256': witness.request_sha256,
                                    'response_sha256': witness.response_sha256, 'actual_model': None,
                                    'provider_request_id': None, 'input_tokens': None, 'output_tokens': None,
                                    'provider_verified': False}):
                return False
            envelope = json.loads(request)
    except (OSError, ValueError, RuntimeError):
        return False
    # Bind every request field, including the transport's ticket/deadline and cap.
    # End time is assigned by the transport, so use the hash of the stored request
    # and the independent witness, never trust a witness's standalone deadline.
    return (json_bytes(envelope) == witness.request and envelope == {
        'ticket': witness.ticket, 'project_id': project_id, 'role': context.role,
        'schema_name': context.schema_name, 'messages': json.loads(json_bytes(context.messages)),
        'schema_json': context.schema_json, 'model': MODEL, 'effort': EFFORT,
        'expires_at': envelope.get('expires_at'), 'requested_max_output_tokens': context.max_output_tokens,
    } and type(envelope.get('expires_at')) in (int, float))
