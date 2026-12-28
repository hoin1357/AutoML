"""App-owned, metadata-only archive planning relay.

This class is deliberately not an APITransport, ordinary DEV mailbox or
assessment research transport. A trusted caller supplies an independently
approved pre-admission authority pin and the exact reviewed metadata/goal.
No source locator, body, source-access capability or evaluator object is
accepted. Only the app's generated ArchiveAdmissionProposal contexts
can be dispatched. Its evidence is research intent, not permission to fetch,
score, claim an assessment, or assert provider-authenticated usage.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import stat
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

from harness._artifact_io import (
    ArtifactIntegrityError, json_bytes, read_artifact_bytes, require_plain, sha256, write_atomic_bytes,
)
from harness import _llm_json
from harness.model_lab.declarative_archive_plan import (
    ArchivePlanRejected, MAX_ARCHIVE_PLAN_ATTEMPTS, build_archive_admission_role_context,
)
from .codex_transport import CODEX_EFFORTS
from .dot_transport import DotAgentMailboxTransport

if TYPE_CHECKING:
    from harness.model_lab.declarative_archive_plan import ArchiveAdmissionEvidence

_MAX_RESPONSE_BYTES = 64 * 1024
_REQUEST_LIMIT = 2_000_000
_DIAGNOSTIC_LIMIT = 16_384
_SCOPE = "archive_planning_only"
_ROLE_PAIR = ("split_designer", "ArchiveAdmissionProposal")
# Even the shortest subsequent assessment needs consultation, ontology, inner
# plan, Search, freeze and conditional final decision. This reserve is not a
# promise of completion, a model call, or a guarantee of evaluator authority.
MIN_POST_PLANNING_CALLS = 6
_RETRYABLE = frozenset({
    "invalid_archive_plan_schema", "archive_undocumented_date", "archive_undocumented_target", "archive_undocumented_feature",
    "archive_undocumented_grain", "archive_coverage_unavailable", "archive_window_outside_coverage",
    "archive_window_capacity_impossible",
})
_SETTLED_SCHEMA = frozenset({"schema_valid", "schema_invalid", "invalid_json"})


@dataclass(frozen=True, repr=False)
class ArchivePlanningAttempt:
    """Private technical outcome and exact file pins, never rejected role text."""

    ordinal: int
    status: str
    reason: str | None
    request_id: str | None = None
    request_file_sha256: str | None = None
    response_file_sha256: str | None = None
    diagnostic_file_sha256: str | None = None


@dataclass(frozen=True, repr=False)
class ArchivePlanningResult:
    """Typed research intent only. Residual budget is a snapshot, not a grant."""

    status: str
    reason: str | None
    evidence: ArchiveAdmissionEvidence | None
    attempts: tuple[ArchivePlanningAttempt, ...]
    calls_consumed: int  # planning-stage reservations only
    prior_calls_consumed: int
    remaining_calls: int
    remaining_seconds: float
    provider_verified: bool = False
    usage_available: bool = False
    usage_accounting: str = "unknown"
    total_provider_tokens: None = None
    provider_cost: None = None
    official_evaluation_authorized: bool = False
    source_access_authorized: bool = False

    @property
    def total_calls_consumed(self):
        return self.calls_consumed + self.prior_calls_consumed

    @property
    def ready_for_admission_review(self):
        return self.status == "plan_accepted" and self.evidence is not None


class DotArchivePlanningTransport:
    """One fresh execution of app-authored pre-admission role requests.

    max_calls/max_seconds apply to the same research run, not a fresh role
    allowance. At most three total planning attempts are dispatched, and the
    remaining call and time budget is reserved for the later app path. If
    earlier stages spent time or calls, keep the original absolute deadline
    and debit their reservations. The caller must additionally use the
    *live* remaining_seconds at any later handoff to
    account for time spent after this planning stage. This class cannot prove
    that a trusted host has authorized intake or that the provider is genuine.
    """

    def __init__(self, mailbox: Path, *, descriptor, accepted_goal: str,
                 archive_planning_authority_sha256: str, model: str, reasoning_effort: str,
                 max_calls: int, max_seconds: float, max_response_bytes: int,
                 reserve_calls: int = MIN_POST_PLANNING_CALLS, reserve_seconds: float = 1.,
                 calls_already_spent: int = 0, deadline_monotonic: float | None = None, cancelled=None):
        if (type(archive_planning_authority_sha256) is not str
                or not re.fullmatch(r"[a-f0-9]{64}", archive_planning_authority_sha256)
                or type(model) is not str or model.lower().startswith("sk-") or model.lower() == "codex-default"
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", model)
                or type(reasoning_effort) is not str or reasoning_effort not in CODEX_EFFORTS
                or type(max_calls) is not int or not 1 <= max_calls <= 24
                or type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or not 0 < max_seconds <= 1800
                or type(max_response_bytes) is not int or not 1024 <= max_response_bytes <= _MAX_RESPONSE_BYTES
                or type(reserve_calls) is not int or not MIN_POST_PLANNING_CALLS <= reserve_calls <= 24
                or type(calls_already_spent) is not int or not 0 <= calls_already_spent <= max_calls
                or (calls_already_spent > 0 and deadline_monotonic is None)
                or type(reserve_seconds) not in (int,float) or not math.isfinite(reserve_seconds)
                or not 0 < reserve_seconds <= 1800
                or (deadline_monotonic is not None and (type(deadline_monotonic) not in (int,float)
                    or not math.isfinite(deadline_monotonic) or deadline_monotonic > monotonic()+max_seconds))
                or (cancelled is not None and not callable(cancelled))):
            raise ValueError("Require exact pre-admission pin and finite archive planning settings.")
        # Revalidate and snapshot only the metadata builder's accepted inputs;
        # mutation of the caller's descriptor after this point cannot change
        # the app-authored scope. No arbitrary RoleContext constructor input.
        first = build_archive_admission_role_context(descriptor=descriptor, accepted_goal=accepted_goal)
        if (first.role, first.schema_name) != _ROLE_PAIR:
            raise ValueError("Invalid app archive role context.")
        payload = _llm_json.loads(first.messages[1][1])
        self._descriptor_json = json_bytes(payload["publisher_descriptor"])
        self._goal = payload["accepted_goal"]
        self._authority = archive_planning_authority_sha256
        self._model, self._effort = model, reasoning_effort
        self._max_calls, self._max_seconds, self._max_response_bytes = max_calls, max_seconds, max_response_bytes
        self._reserve_calls, self._reserve_seconds, self._cancelled = reserve_calls, reserve_seconds, cancelled
        self._calls, self._prior_calls = 0, calls_already_spent
        self._used = False
        self._active_context = None
        self._lock = Lock()
        self._deadline = monotonic()+max_seconds if deadline_monotonic is None else deadline_monotonic
        self._planning_cutoff = self._deadline - reserve_seconds
        self._mailbox = Path(mailbox)
        self._mailbox.mkdir(mode=0o700, exist_ok=False)
        metadata = require_plain(self._mailbox)
        if not stat.S_ISDIR(metadata.st_mode) or (os.name != "nt" and metadata.st_mode & 0o077):
            raise ValueError("Require a new private archive planning mailbox.")

    @property
    def remaining_calls(self):
        """Actual unconsumed count, even on failure; this is not usable authority."""
        return max(0, self._max_calls - self._prior_calls - self._calls)

    @property
    def deadline_monotonic(self):
        """Private original live deadline; never reset at downstream handoff."""
        return self._deadline

    @property
    def remaining_seconds(self):
        return max(0., self._deadline - monotonic())

    def run_spec(self):
        return {"provider": "dot-archive-planning-mailbox", "relay_scope": _SCOPE,
                "archive_planning_authority_sha256": self._authority,
                "model": self._model, "reasoning_effort": self._effort,
                "max_calls": self._max_calls, "max_seconds": self._max_seconds,
                "max_response_bytes": self._max_response_bytes, "max_planning_attempts": MAX_ARCHIVE_PLAN_ATTEMPTS,
                "reserved_post_planning_calls": self._reserve_calls,
                "reserved_post_planning_seconds": self._reserve_seconds, "prior_calls_consumed": self._prior_calls,
                "provider_verified": False, "usage_available": False, "usage_accounting": "unknown",
                "source_access_authorized": False, "official_action_authorized": False, "cost": None}

    def _is_app_dispatch(self, context, authority_pin):
        # The shared private exchange cannot be used as a generic combined
        # sender. Only this one run's internally constructed context is active.
        return (self._used and self._active_context is context and authority_pin == self._authority)

    def _record(self, folder, request_hash, relay_status, **observed):
        # All flags keep their literal non-authorizing meaning, including
        # schema_valid (which only makes the response a research proposal).
        encoded = json_bytes({
            "request_sha256": request_hash, "archive_planning_authority_sha256": self._authority,
            "relay_status": relay_status, "relay_scope": _SCOPE,
            "provider_verified": False, "provider_request_id": None, "actual_model": None,
            "input_tokens": None, "output_tokens": None, "cost": None,
            "official_action_authorized": False, "source_access_authorized": False,
            "provider_authenticated_authority": False, "research_action_authorized": False,
            "research_response_eligible": False, **observed,
        })
        write_atomic_bytes(folder / "diagnostic.json", encoded)
        return sha256(encoded)

    def _result(self, status, reason, attempts, evidence=None):
        return ArchivePlanningResult(status, reason, evidence, tuple(attempts), self._calls,
                                      self._prior_calls, self.remaining_calls, self.remaining_seconds)

    def run(self) -> ArchivePlanningResult:
        """Dispatch the explicit app role, with at most bounded validation recovery.

        No replay after an uncertain response or a second run() call. Any
        recovered valid proposal is the new role's exact answer, never a
        corrected version produced by this app transport.
        """
        from harness.model_lab.declarative_archive_plan import (
            verify_archive_admission_evidence, verify_archive_admission_relay,
        )

        with self._lock:
            if self._used:
                raise ValueError("Archive planning mailbox is already spent.")
            self._used = True
        attempts = []
        previous_error = None
        for ordinal in range(1, MAX_ARCHIVE_PLAN_ATTEMPTS + 1):
            if self._cancelled is not None and self._cancelled():
                return self._result("cancelled", "cancelled", attempts)
            if self.remaining_calls <= self._reserve_calls or monotonic() >= self._planning_cutoff:
                return self._result("research_budget_exhausted", "research_budget_exhausted", attempts)
            descriptor = _llm_json.loads(self._descriptor_json)
            context = build_archive_admission_role_context(
                descriptor=descriptor, accepted_goal=self._goal, attempt_ordinal=ordinal,
                previous_validation_error=previous_error,
            )
            if (context.role, context.schema_name) != _ROLE_PAIR:
                return self._result("evidence_invalid", "archive_relay_evidence_invalid", attempts)
            settled = []

            def capture(request_id, schema_status, *file_hashes):
                # These pins are computed during the actual exchange, not from
                # reinterpretation of whichever files appear later.
                settled.append((request_id, schema_status, *file_hashes))

            self._calls += 1  # reserve once before publishing a mailbox request
            self._active_context = context
            try:
                response = DotAgentMailboxTransport._exchange(
                    self, context, timeout=max(0.,self._planning_cutoff-monotonic()),
                    max_response_bytes=self._max_response_bytes,
                    dev_action=True, cancelled=self._cancelled,
                    archive_planning_authority_sha256=self._authority, on_archive_plan_settlement=capture,
                    archive_planning_deadline_monotonic=self._planning_cutoff,
                )
            finally:
                self._active_context = None
            if self._cancelled is not None and self._cancelled():
                attempts.append(ArchivePlanningAttempt(ordinal, "transport_failed", "cancelled"))
                return self._result("cancelled", "cancelled", attempts)
            if len(settled) != 1 or settled[0][1] not in _SETTLED_SCHEMA:
                # No authenticated schema rejection => no recovery, even if a
                # response file exists. A mismatch/time-out is not a role error.
                reason = response.status if response.status in {"timeout", "unavailable", "rejected"} else "rejected"
                attempts.append(ArchivePlanningAttempt(ordinal, "transport_failed", reason))
                return self._result("transport_failed", reason, attempts)
            request_id, schema_status, *pins = settled[0]
            try:
                if ((schema_status == "schema_valid") != (response.status == "completed")
                        or (schema_status != "schema_valid" and (response.status != "rejected" or response.output is not None))
                        or not re.fullmatch(r"[a-f0-9]{32}", request_id)):
                    raise ValueError("Archive validation settlement differs.")
                folder = self._mailbox / request_id
                if not stat.S_ISDIR(require_plain(folder).st_mode):
                    raise ValueError("Require the exact response directory.")
                request_raw = read_artifact_bytes(folder / "request.json", limit=_REQUEST_LIMIT)
                response_raw = read_artifact_bytes(folder / "response.json", limit=6*self._max_response_bytes+4096)
                diagnostic_raw = read_artifact_bytes(folder / "diagnostic.json", limit=_DIAGNOSTIC_LIMIT)
                actual_pins = [sha256(value) for value in (request_raw, response_raw, diagnostic_raw)]
                if actual_pins != pins:
                    raise ValueError("Archive role files changed after settlement.")
                if _llm_json.loads(request_raw).get("request_id") != request_id:
                    raise ValueError("Archive request directory identity differs.")
                if schema_status == "schema_valid" and _llm_json.loads(response_raw).get("raw_response") != response.output:
                    raise ValueError("Archive accepted response differs from the settled wire.")
            except (OSError, ArtifactIntegrityError, ValueError, TypeError, KeyError):
                attempts.append(ArchivePlanningAttempt(ordinal, "evidence_invalid", "archive_relay_evidence_invalid"))
                return self._result("evidence_invalid", "archive_relay_evidence_invalid", attempts)
            args = dict(descriptor=descriptor, accepted_goal=self._goal, attempt_ordinal=ordinal,
                        previous_validation_error=previous_error, request_json=request_raw,
                        response_json=response_raw, diagnostic_json=diagnostic_raw,
                        expected_planning_authority_sha256=self._authority, expected_model=self._model,
                        expected_effort=self._effort)
            try:
                if schema_status != "schema_valid":
                    verified_status = verify_archive_admission_relay(**args, allow_schema_rejection=True)
                    if verified_status != schema_status:
                        raise ArchivePlanRejected("archive_relay_evidence_invalid")
                    # The technical wire category is known, but the response
                    # remains ineligible and is never parsed as a chosen plan.
                    raise ArchivePlanRejected("invalid_archive_plan_schema")
                evidence = verify_archive_admission_evidence(**args)
            except ArchivePlanRejected as error:
                reason = error.code
                if reason not in _RETRYABLE:
                    if reason == "archive_plan_boundary_violation":
                        attempts.append(ArchivePlanningAttempt(ordinal, "boundary_violation", reason, request_id, *pins))
                        return self._result("boundary_violation", reason, attempts)
                    attempts.append(ArchivePlanningAttempt(ordinal, "evidence_invalid", "archive_relay_evidence_invalid"))
                    return self._result("evidence_invalid", "archive_relay_evidence_invalid", attempts)
                attempts.append(ArchivePlanningAttempt(ordinal, "rejected", reason, request_id, *pins))
                previous_error = reason
                continue
            if self._cancelled is not None and self._cancelled():
                attempts.append(ArchivePlanningAttempt(ordinal,"cancelled","cancelled",request_id,*pins))
                return self._result("cancelled","cancelled",attempts)
            if evidence.proposal.action == "defer":
                attempts.append(ArchivePlanningAttempt(ordinal, "deferred", None, request_id, *pins))
                return self._result("deferred", None, attempts, evidence)
            # Match the evaluator's pre-reservation call floor: consultation,
            # ontology, one model, Search finish, freeze and prefinal, plus a
            # separate baseline measurement if the exact proposal names one.
            # Another role call could not repair an insufficient residual
            # budget; never change/remove the LLM's comparison choice.
            needed = MIN_POST_PLANNING_CALLS + int(evidence.proposal.plan.method.comparison_rule_id is not None)
            if self.remaining_calls < needed:
                attempts.append(ArchivePlanningAttempt(ordinal, "rejected", "research_budget_exhausted", request_id, *pins))
                return self._result("research_budget_exhausted", "research_budget_exhausted", attempts)
            attempts.append(ArchivePlanningAttempt(ordinal, "accepted", None, request_id, *pins))
            if monotonic() >= self._planning_cutoff:
                return self._result("research_budget_exhausted", "research_budget_exhausted", attempts)
            return self._result("plan_accepted", None, attempts, evidence)
        return self._result("plan_recovery_exhausted", previous_error, attempts)
