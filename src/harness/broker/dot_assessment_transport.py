"""Bounded, explicit *research-only* relay for a prospective app assessment.

No active Studio route constructs this class yet. The trusted host must supply
its separately verified authority commitment and only app-authored role contexts.
This module does not authenticate provider model/usage, authorize any data access,
fit/score, establish custody, approve a final intent, or activate deployment.
The ordinary DEV predicate and stock send_attempt guard are unchanged.
"""
import math
from pathlib import Path
import re
from threading import Lock
from time import monotonic

from .codex_transport import CODEX_EFFORTS
from .context import RoleContext
from .dot_transport import DotAgentMailboxTransport, _MAX_RESPONSE_BYTES
from .transport import TransportResult
from .._artifact_io import json_bytes, write_atomic_bytes


# A role string alone cannot authorize a different protocol. In particular,
# stock SplitPlanProposal, arbitrary CandidateDesignTurn, evaluator and
# service-ontology prediction contexts are not assessment research messages.
_ALLOWED = frozenset({
    ("ontology_preview", "OntologyOverview"),
    ("consultation", "ConsultationStep"),
    ("ontology", "OntologyProposal"),
    ("split_designer", "FinalSplitPlanProposal"),
    ("ontology_search_eda", "SearchEDATurn"),
    ("model_design", "DeclarativeDevDesignTurn"),
    ("model_design", "DeclarativeAssessmentSearchTurn"),
    ("model_design", "DeclarativeFreezeChoice"),
    ("pre_holdout_decision", "DeclarativeFinalChoice"),
    ("customer_report", "ReportNarrative"),
})
_MAX_REQUEST_BYTES = 2_000_000


class DotAssessmentResearchTransport:
    """One fresh, finite mailbox, with a host-selected model and authority digest.

    The commitment is an audit/binding identifier only; constructing an object
    with a digest does not produce an authorized assessment. The separate
    future host route must independently verify the commitment, role evidence
    and exact phase before acting. Even a valid final-choice response is only
    research intent. No protected data locator or evaluator handle enters this
    transport. It exposes no method to open data or charge a provider.
    """

    live = True

    def __init__(self, mailbox: Path, *, model: str, reasoning_effort: str,
                 assessment_authority_sha256: str, max_calls: int, max_seconds: float,
                 max_response_bytes: int, cancelled=None, deadline_monotonic: float | None = None,
                 feature_transform_version=None):
        from ..model_lab.orchestration.schema import assessment_search_schema_name
        assessment_search_schema_name(feature_transform_version)
        self._feature_transform_version = feature_transform_version
        if (type(model) is not str or model.lower().startswith("sk-") or model.lower() == "codex-default"
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", model)
                or type(reasoning_effort) is not str or reasoning_effort not in CODEX_EFFORTS
                or type(assessment_authority_sha256) is not str
                or not re.fullmatch(r"[a-f0-9]{64}", assessment_authority_sha256)):
            raise ValueError("Require explicit assessment research binding, model and reasoning effort.")
        if (type(max_calls) is not int or not 1 <= max_calls <= 24
                or type(max_response_bytes) is not int or not 1024 <= max_response_bytes <= _MAX_RESPONSE_BYTES
                or type(max_seconds) not in (int, float) or not 0 < max_seconds <= 1800 or not math.isfinite(max_seconds)
                or (cancelled is not None and not callable(cancelled))
                or (deadline_monotonic is not None and (type(deadline_monotonic) not in (int,float)
                    or not math.isfinite(deadline_monotonic) or deadline_monotonic <= monotonic()))):
            raise ValueError("Require finite assessment research call/time/response limits.")
        self._mailbox = Path(mailbox)
        self._mailbox.mkdir(mode=0o700, exist_ok=False)
        self._model, self._effort = model, reasoning_effort
        self._authority = assessment_authority_sha256
        self._max_calls, self._max_seconds, self._max_response_bytes = max_calls, max_seconds, max_response_bytes
        self._deadline = monotonic() + max_seconds
        if deadline_monotonic is not None:
            self._deadline = min(self._deadline, deadline_monotonic)
        self._calls, self._terminal = 0, False
        self._split_plan_rejection = None
        self._lock, self._cancelled = Lock(), cancelled

    @property
    def remaining_calls(self):
        return 0 if self._terminal or monotonic() >= self._deadline else max(0, self._max_calls - self._calls)

    @property
    def remaining_seconds(self):
        return max(0., self._deadline - monotonic())

    def run_spec(self):
        return {"provider": "dot-assessment-research-mailbox", "execution_kind": "trusted_declarative_assessment",
                "model": self._model, "reasoning_effort": self._effort, "research_only": True,
                "assessment_authority_sha256": self._authority, "official_action_authorized": False,
                "source_access_authorized": False, "provider_verified": False, "usage_available": False,
                "usage_accounting": "unknown", "cost": None, "max_calls": self._max_calls,
                "max_seconds": self._max_seconds, "max_response_bytes": self._max_response_bytes,
                **({"feature_transform_version": self._feature_transform_version} if self._feature_transform_version else {})}

    def accepts(self, context):
        from ..model_lab.orchestration.schema import (TRANSFORMED_SEARCH_SCHEMA, assessment_search_schema_name,
                                                     declarative_assessment_search_schema)
        from .release import canonical_json

        allowed = _ALLOWED
        if self._feature_transform_version is not None:
            allowed = (_ALLOWED - {("model_design", "DeclarativeDevDesignTurn"), ("model_design", "DeclarativeAssessmentSearchTurn")}
                       | {("model_design", assessment_search_schema_name(self._feature_transform_version))})
            if (type(context) is RoleContext and context.schema_name == TRANSFORMED_SEARCH_SCHEMA
                    and context.schema_json != canonical_json(declarative_assessment_search_schema(
                        feature_transform_version=self._feature_transform_version))):
                return False
        if (type(context) is not RoleContext or type(context.role) is not str or type(context.schema_name) is not str
                or (context.role, context.schema_name) not in allowed or type(context.messages) is not tuple
                or not context.messages or type(context.schema_json) is not str or not context.schema_json):
            return False
        if context.timeout_seconds is not None and (type(context.timeout_seconds) not in (int, float)
                or not 0 < context.timeout_seconds <= 1e9 or not math.isfinite(context.timeout_seconds)):
            return False
        # Reject non-text tool/file messages and bound app-authored request
        # bytes before publishing a mailbox. The caller owns phase/evidence
        # validation; names do not themselves prove the context's provenance.
        if any(type(item) is not tuple or len(item) != 2 or type(item[0]) is not str or item[0] not in {"system", "user", "assistant"}
               or type(item[1]) is not str for item in context.messages):
            return False
        try:
            size = len(context.schema_json.encode("utf-8")) + sum(len(text.encode("utf-8")) for _, text in context.messages)
        except UnicodeError:
            return False
        return size <= _MAX_REQUEST_BYTES

    @property
    def split_plan_rejection(self):
        """Last settled split-plan validation rejection: request ID and category only.

        A fresh send clears this marker. It is not an eligible response or a
        way to reset a terminal mailbox. The worker must verify the exact files
        bound to the dispatched context before issuing any recovery request.
        """
        return self._split_plan_rejection

    def send(self, context: RoleContext) -> TransportResult:
        with self._lock:
            if (self._split_plan_rejection is not None and (
                    not self.accepts(context) or (context.role, context.schema_name) != ("split_designer", "FinalSplitPlanProposal"))):
                self._terminal = True
                self._split_plan_rejection = None
                return TransportResult("unsupported")
            self._split_plan_rejection = None
            if not self.accepts(context) or not self.remaining_calls or (self._cancelled and self._cancelled()):
                return TransportResult("unsupported")
            self._calls += 1  # reserve once before publishing the exact app messages
            # Share the existing private, digest-bound mailbox exchange. Keep
            # separate authority metadata outside the agent message and record
            # separate research eligibility, never DEV/provider/evaluator approval.
            def reject_split_plan(request_id, reason):
                self._split_plan_rejection = (request_id, reason)
            result = DotAgentMailboxTransport._exchange(self, context, timeout=self.remaining_seconds,
                max_response_bytes=self._max_response_bytes, dev_action=True, cancelled=self._cancelled,
                assessment_authority_sha256=self._authority,
                on_split_plan_schema_rejection=reject_split_plan)
            if result.status != "completed":
                # Only exact, settled split-plan validation failure may be
                # followed by another fresh role call. Uncertain/invalid
                # transport outcomes and every other role remain terminal.
                if result.status != "rejected" or self._split_plan_rejection is None:
                    self._terminal = True
                    self._split_plan_rejection = None
            return result

    def _record(self, folder, request_hash, relay_status, **observed):
        write_atomic_bytes(folder / "diagnostic.json", json_bytes({
            "request_sha256": request_hash, "assessment_authority_sha256": self._authority,
            "relay_status": relay_status, "relay_scope": "assessment_research_only",
            "provider_verified": False, "provider_request_id": None, "actual_model": None,
            "input_tokens": None, "output_tokens": None, "cost": None,
            "official_action_authorized": False, "source_access_authorized": False,
            "provider_authenticated_authority": False, "research_action_authorized": False,
            "research_response_eligible": False, **observed,
        }))


def send_assessment_research_attempt(transport, context, *, assessment_authority_sha256):
    """Explicit prospective path only, with honest pipeline stage accounting.

    Ordinary send_attempt still rejects unmetered model-design responses. A
    bounded assessment relay delivers research intent under the exact host
    commitment; unknown usage stays null and conveys no scoring authority.
    """
    from .transport import normalize_transport_result, _attempt_observer, _wire_sizes

    if (type(transport) is not DotAssessmentResearchTransport
            or transport.run_spec().get("assessment_authority_sha256") != assessment_authority_sha256
            or not transport.accepts(context)):
        return TransportResult("unsupported")
    record = _attempt_observer.get()
    sizes = {}
    token = _wire_sizes.set(sizes if record else None)
    started = monotonic()
    result = None
    try:
        try:
            result = normalize_transport_result(transport.send(context))
        except TimeoutError:
            result = TransportResult("timeout")
        except OSError:
            result = TransportResult("unavailable")
        return result
    finally:
        _wire_sizes.reset(token)
        if record and (result is not None or transport.live):
            record(context, result, monotonic() - started, sizes)
