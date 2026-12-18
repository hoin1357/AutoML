"""Opt-in synthetic, proposal-only app role. No Studio routes, source access or fit.

The caller supplies an admitted synthetic alias catalog and a trusted callback to
read the current binding. This entry point never accepts host-written messages,
a RoleContext, a model response, an injected transport or an execution receipt.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, StringConstraints, model_validator

from .broker.context import RoleContext
from .broker.dot_assisted_transport import DotAssistedTransport
from .broker.injection_guard import validate_output
from .broker.release import canonical_json, digest
from .broker.transport import send_attempt
from .contracts.common import Contract, SHA256
from .studio_research_selector import DispatchResult, _parse, _provider_object

_ATTEMPT = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
_INPUT = Annotated[str, StringConstraints(pattern=r"^f[0-9]{2}$")]
_LAYOUT = Annotated[str, StringConstraints(pattern=r"^v[0-9]{2}$")]
_CANDIDATE = Annotated[str, StringConstraints(pattern=r"^c[0-9]{2}$")]
_METRIC = Literal["mae", "rmse"]
_SECONDS = Annotated[int, Field(ge=1, le=60)]
_INSTRUCTION = (
    "Using only these allowed development options, propose the inputs, candidates, metric, "
    "layout and seconds to compare, or hold. Make every choice explicit. The proposal "
    "does not open data or grant execution. Echo the request reference. Use null for "
    "proposal if holding."
)


class _Candidate(Contract):
    alias: _CANDIDATE
    family: Literal["constant", "linear", "tree"]


class _Layout(Contract):
    alias: _LAYOUT
    folds: int = Field(ge=2, le=4)


class DevelopmentPreviewOptions(Contract):
    # No freeform dataset text, physical names, row lists, scores, counts,
    # artifact IDs, source hashes, or mutable capability forwarded by the caller.
    scope: Literal["synthetic_development_cv_preview"]
    task: Literal["regression"]
    inputs: list[_INPUT] = Field(min_length=1, max_length=32)
    candidates: list[_Candidate] = Field(min_length=1, max_length=4)
    layouts: list[_Layout] = Field(min_length=1, max_length=4)
    metrics: list[_METRIC] = Field(min_length=1, max_length=2)
    timeouts_seconds: list[_SECONDS] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def unique_options(self):
        for values in (self.inputs, [i.alias for i in self.candidates],
                       [i.alias for i in self.layouts], self.metrics, self.timeouts_seconds):
            if len(values) != len(set(values)):
                raise ValueError("duplicate_preview_option")
        return self


class _Proposal(Contract):
    inputs: list[_INPUT] = Field(min_length=1, max_length=32)
    candidates: list[_CANDIDATE] = Field(min_length=1, max_length=4)
    layout: _LAYOUT
    metric: _METRIC
    timeout_seconds: _SECONDS

    @model_validator(mode="after")
    def unique_choices(self):
        if len(self.inputs) != len(set(self.inputs)) or len(self.candidates) != len(set(self.candidates)):
            raise ValueError("duplicate_proposal_option")
        return self


class DevelopmentPreviewEnvelope(Contract):
    attempt: _ATTEMPT
    action: Literal["propose", "hold"]
    proposal: _Proposal | None

    @model_validator(mode="after")
    def exact_choice(self):
        if (self.action == "propose") != (self.proposal is not None):
            raise ValueError("development_choice_body")
        return self


class DevelopmentPreviewBinding(Contract, frozen=True):
    project: _ATTEMPT
    generation: int = Field(ge=1)
    build_sha256: SHA256
    # Current local snapshot / alias mapping, not digest of the role output.
    binding_sha256: SHA256
    model: Literal["gpt-6.2-astra"]
    effort: Literal["ultra"]



@dataclass(frozen=True)
class DevelopmentPreviewResult:
    """No authority. A downstream host must independently accept the exact resolved plan."""
    status: Literal["selected", "held", "rejected"]
    reason: str | None = None
    proposal_json: str | None = None
    proposal_sha256: str | None = None


def request_development_preview(mailbox: Path, *, options: DevelopmentPreviewOptions,
                                binding: DevelopmentPreviewBinding, current_binding,
                                max_seconds: float = 120.0):
    """One real, project-scoped Dot mailbox, one attempt. Caller owns cancellation of scope.

    'selected' means a typed role proposal arrived, not that its model identity was
    attested, the user accepted it, or its candidate was fitted or released.
    """
    if type(binding) is not DevelopmentPreviewBinding or type(options) is not DevelopmentPreviewOptions:
        raise TypeError("development_preview_contract_required")
    bound = DevelopmentPreviewBinding.model_validate(binding.model_dump())
    visible = DevelopmentPreviewOptions.model_validate(options.model_dump())
    if current_binding() != bound:
        return DevelopmentPreviewResult("rejected", "development_role_lineage_mismatch")
    attempt = uuid4().hex
    public = dict(visible.model_dump(mode="json"), attempt=attempt)
    validate_output(public, _INSTRUCTION)
    schema = _provider_object(DevelopmentPreviewEnvelope)
    ctx = RoleContext((("system", _INSTRUCTION), ("user", canonical_json(public))),
                      "development_cv_preview", DevelopmentPreviewEnvelope.__name__, canonical_json(schema))
    transport = DotAssistedTransport(mailbox, project_id=bound.project, model=bound.model,
                                    effort=bound.effort, max_calls=1, max_seconds=max_seconds,
                                    max_request_bytes=32768, max_response_bytes=16384)
    reply = send_attempt(transport, ctx)
    if current_binding() != bound:
        return DevelopmentPreviewResult("rejected", "development_role_lineage_mismatch")
    parsed = _parse(reply, DevelopmentPreviewEnvelope, schema, _INSTRUCTION)
    if isinstance(parsed, DispatchResult):
        return DevelopmentPreviewResult("rejected", parsed.reason_code)
    if parsed.attempt != attempt:
        return DevelopmentPreviewResult("rejected", "development_role_stale_attempt")
    if parsed.action == "hold":
        return DevelopmentPreviewResult("held")
    pick = parsed.proposal
    if (not set(pick.inputs) <= set(visible.inputs) or
            not set(pick.candidates) <= {c.alias for c in visible.candidates} or
            pick.layout not in {v.alias for v in visible.layouts} or
            pick.metric not in visible.metrics or pick.timeout_seconds not in visible.timeouts_seconds):
        return DevelopmentPreviewResult("rejected", "development_role_unavailable_option")
    fingerprint = digest([bound.model_dump(mode="json"), ctx.messages, ctx.schema_json,
                          parsed.model_dump(mode="json")])
    return DevelopmentPreviewResult("selected", proposal_json=canonical_json(pick.model_dump(mode="json")),
                                    proposal_sha256=fingerprint)
