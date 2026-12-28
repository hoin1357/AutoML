"""Explicit DEV-only mailboxes for real, app-authored Dot agent round trips.

The calling host invokes the selected Dot agent. A returned raw answer is NOT a
provider-authenticated receipt. The diagnostic transport authorizes nothing;
the bounded DEV transport may feed app Search/consultation only, never an
independent Confirmation or final evaluation.
"""

import json
import math
import os
import re
import stat
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from uuid import uuid4

from .._artifact_io import ArtifactIntegrityError, json_bytes, read_artifact_bytes, require_plain, sha256, write_atomic_bytes
from .codex_transport import CODEX_EFFORTS, _prompt_message
from .context import RoleContext
from .transport import TransportResult, wire_schema_json


_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
# Initially only the pre-training app consultation role. No evaluation, model
# design, prediction, file-reading or post-fit contexts may cross this bridge.
_DEV_ROLES = frozenset({"consultation"})
_MAX_RESPONSE_BYTES = 2_000_000
# Only app roles used before private candidate confirmation. The report role
# can describe DEV evidence, but cannot authorize deployment or prediction.
_TEMPORAL_RESEARCH_SCHEMAS = frozenset({"TemporalResearchMethodProposal","TemporalSearchTurn","TemporalFreezeChoice","TemporalFinalChoice"})
_ARCHIVE_RESEARCH_SCHEMAS = frozenset({"ArchiveConsultationChoice","ArchiveOntologyChoice","ArchiveSearchTurn","ArchiveFreezeChoice","ArchiveFinalChoice"})
_DEV_ACTION_ROLES = frozenset({"consultation", "ontology_preview", "ontology", "ontology_search_eda",
                               "split_designer", "model_design", "customer_report"})


def _strict_json(raw):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def nonfinite(_):
        raise ValueError("Non-finite JSON number")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def _schema_status(raw: str, schema: str) -> str:
    try:
        instance = _strict_json(raw)
    except (ValueError, RecursionError):
        return "invalid_json"
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        return "schema_validation_unavailable"
    try:
        return "schema_valid" if Draft202012Validator(json.loads(schema)).is_valid(instance) else "schema_invalid"
    except (ValueError, TypeError, RecursionError):
        return "schema_validation_unavailable"


class DotAgentMailboxTransport:
    """An opt-in, one-shot diagnostics transport, not an official LLM provider.

    A fresh private response directory binds the exact app messages and schema
    to the selected model/effort and a request digest. A host may forward only
    `agent_message` to a fresh Dot agent. It atomically returns an envelope
    containing just request_id, request_sha256 and raw_response. The reply is
    inspected for JSON/schema conformance, NOT treated as metered or verified.
    """

    live = True

    def __init__(self, mailbox: Path, *, model: str, reasoning_effort: str,
                 dev_only: bool, timeout_seconds: float = 300):
        if dev_only is not True:
            raise ValueError("This mailbox is restricted to explicit DEV diagnostics.")
        if not isinstance(model, str) or model.lower().startswith("sk-") or not _MODEL_ID.fullmatch(model) or reasoning_effort not in CODEX_EFFORTS:
            raise ValueError("An explicit valid model and reasoning effort are required.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("A finite positive timeout is required.")
        self._mailbox = Path(mailbox)
        self._model, self._effort = model, reasoning_effort
        self._timeout = timeout_seconds
        self._used = False

    def run_spec(self) -> dict:
        return {"provider": "dot_agent_mailbox_dev", "model": self._model,
                "reasoning_effort": self._effort, "dev_only": True,
                "provider_verified": False, "usage_available": False,
                "timeout_seconds": self._timeout}

    def send(self, context: RoleContext) -> TransportResult:
        if (self._used or context.role not in _DEV_ROLES
                or context.schema_name in {"CombinedSourceAdmissionProposal", "TemporalFinalPlanProposal"}
                or (isinstance(context.schema_name,str) and context.schema_name.startswith(("EquivalenceNative","BundleNative","EquivalenceLoopV2","BundleLoopV2"))) or context.schema_name in _TEMPORAL_RESEARCH_SCHEMAS
                or context.schema_name == "ArchiveAdmissionProposal" or context.schema_name in _ARCHIVE_RESEARCH_SCHEMAS):
            return TransportResult("unsupported")
        self._used = True
        return self._exchange(context, timeout=self._timeout, max_response_bytes=_MAX_RESPONSE_BYTES)

    def _exchange(self, context: RoleContext, *, timeout: float, max_response_bytes: int,
                  dev_action: bool = False, cancelled=None, assessment_authority_sha256: str | None = None,
                  on_split_plan_schema_rejection=None, combined_planning_authority_sha256: str | None = None,
                  on_combined_plan_settlement=None, temporal_planning_authority_sha256: str | None = None,
                  on_temporal_plan_settlement=None, temporal_planning_deadline_monotonic: float | None = None,
                  temporal_research_authority_sha256: str | None = None, on_temporal_research_settlement=None,
                  temporal_research_deadline_monotonic: float | None = None,
                  archive_planning_authority_sha256: str | None = None, on_archive_plan_settlement=None,
                  archive_planning_deadline_monotonic: float | None = None,
                  archive_research_authority_sha256: str | None = None, on_archive_research_settlement=None,
                  archive_research_deadline_monotonic: float | None = None, on_equivalence_settlement=None,
                  on_bundle_native_settlement=None, on_equivalence_loop_settlement=None,
                  on_bundle_loop_settlement=None) -> TransportResult:
        try:
            # Native equivalence is a distinct, chained seven-role session. Generic
            # DEV and older research transports cannot dispatch even its first role.
            eq_native = (isinstance(context.schema_name,str) and context.schema_name.startswith("EquivalenceNative")) or on_equivalence_settlement is not None
            bundle_native = (isinstance(context.schema_name,str) and context.schema_name.startswith("BundleNative")) or on_bundle_native_settlement is not None
            eq_loop = (isinstance(context.schema_name,str) and context.schema_name.startswith("EquivalenceLoopV2")) or on_equivalence_loop_settlement is not None
            bundle_loop = (isinstance(context.schema_name,str) and context.schema_name.startswith("BundleLoopV2")) or on_bundle_loop_settlement is not None
            # Reject even a borrowed unbound exchange method using a generic
            # schema on a loop owner. A marker can restrict, never grant access.
            if getattr(self, "_native_loop_owner", False) and not (eq_loop or bundle_loop):
                return TransportResult("unsupported")
            native = eq_native or bundle_native or eq_loop or bundle_loop
            if native:
                if sum((eq_native,bundle_native,eq_loop,bundle_loop)) != 1:
                    return TransportResult("unsupported")
                if eq_loop:
                    from .dot_native_loop_transport import DotEquivalenceLoopTransport as session_type
                    settlement = on_equivalence_loop_settlement
                elif bundle_loop:
                    from .dot_native_loop_transport import DotBundleLoopTransport as session_type
                    settlement = on_bundle_loop_settlement
                elif bundle_native:
                    from .dot_bundle_native_transport import DotBundleNativeTransport as session_type
                    settlement = on_bundle_native_settlement
                else:
                    from .dot_equivalence_transport import DotEquivalenceTransport as session_type
                    settlement = on_equivalence_settlement
                if ((eq_loop or bundle_loop) and any(v is not None for v in (
                        on_split_plan_schema_rejection,on_combined_plan_settlement,on_temporal_plan_settlement,
                        on_temporal_research_settlement,on_archive_plan_settlement,on_archive_research_settlement,
                        temporal_planning_deadline_monotonic,temporal_research_deadline_monotonic,
                        archive_planning_deadline_monotonic,archive_research_deadline_monotonic))):
                    return TransportResult("unsupported")
                if (type(self) is not session_type or not dev_action
                        or any(v is not None for v in (assessment_authority_sha256, combined_planning_authority_sha256,
                            temporal_planning_authority_sha256, temporal_research_authority_sha256,
                            archive_planning_authority_sha256, archive_research_authority_sha256))
                        or not self._is_native_dispatch(context, settlement)):
                    return TransportResult("unsupported")
                self.check_live()
            if context.schema_name == "DeclarativeTransformedAssessmentSearchTurn":
                # A regular DEV relay cannot opt in by changing a role/schema label.
                from .dot_assessment_transport import DotAssessmentResearchTransport
                if (type(self) is not DotAssessmentResearchTransport or not dev_action
                        or assessment_authority_sha256 != self._authority or not self.accepts(context)):
                    return TransportResult("unsupported")
            # This new schema is never part of the ordinary DEV/assessment
            # protocol, even when a generic role name happens to be allowed.
            if ((context.schema_name == "CombinedSourceAdmissionProposal" and combined_planning_authority_sha256 is None)
                    or (context.schema_name == "TemporalFinalPlanProposal" and temporal_planning_authority_sha256 is None)
                    or (context.schema_name in _TEMPORAL_RESEARCH_SCHEMAS and temporal_research_authority_sha256 is None)
                    or (context.schema_name=="ArchiveAdmissionProposal" and archive_planning_authority_sha256 is None)
                    or (context.schema_name in _ARCHIVE_RESEARCH_SCHEMAS and archive_research_authority_sha256 is None)):
                return TransportResult("unsupported")
            # A separate opt-in wire binding only for the metadata-only
            # combined planning relay. It is never an assessment claim.
            if combined_planning_authority_sha256 is not None:
                from .dot_combined_planning_transport import DotCombinedPlanningTransport

                if (type(self) is not DotCombinedPlanningTransport
                        or not self._is_app_dispatch(context, combined_planning_authority_sha256)
                        or assessment_authority_sha256 is not None or not dev_action
                        or (context.role, context.schema_name) != ("split_designer", "CombinedSourceAdmissionProposal")
                        or type(combined_planning_authority_sha256) is not str
                        or not re.fullmatch(r"[a-f0-9]{64}", combined_planning_authority_sha256)
                        or not callable(on_combined_plan_settlement)):
                    return TransportResult("rejected")
            if temporal_planning_authority_sha256 is not None:
                # Only the new inactive metadata-only temporal relay can
                # publish this distinct wire; no change to prior protocols.
                from .dot_temporal_planning_transport import DotTemporalPlanningTransport

                if (type(self) is not DotTemporalPlanningTransport
                        or not self._is_app_dispatch(context, temporal_planning_authority_sha256)
                        or assessment_authority_sha256 is not None or combined_planning_authority_sha256 is not None
                        or not dev_action or (context.role, context.schema_name) != ("split_designer","TemporalFinalPlanProposal")
                        or type(temporal_planning_authority_sha256) is not str
                        or not re.fullmatch(r"[a-f0-9]{64}", temporal_planning_authority_sha256)
                        or not callable(on_temporal_plan_settlement)
                        or type(temporal_planning_deadline_monotonic) not in (int,float)
                        or not math.isfinite(temporal_planning_deadline_monotonic)):
                    return TransportResult("rejected")
                if temporal_planning_deadline_monotonic <= monotonic():
                    return TransportResult("timeout")
            if temporal_research_authority_sha256 is not None:
                from .dot_temporal_research_transport import DotTemporalResearchTransport, TEMPORAL_RESEARCH_ROLES
                if (type(self) is not DotTemporalResearchTransport
                        or not self._is_app_dispatch(context, temporal_research_authority_sha256)
                        or assessment_authority_sha256 is not None or combined_planning_authority_sha256 is not None
                        or temporal_planning_authority_sha256 is not None or not dev_action
                        or (context.role,context.schema_name) not in TEMPORAL_RESEARCH_ROLES
                        or type(temporal_research_authority_sha256) is not str
                        or not re.fullmatch(r"[a-f0-9]{64}",temporal_research_authority_sha256)
                        or not callable(on_temporal_research_settlement)
                        or type(temporal_research_deadline_monotonic) not in (int,float)
                        or not math.isfinite(temporal_research_deadline_monotonic)):
                    return TransportResult("rejected")
                if temporal_research_deadline_monotonic<=monotonic():
                    return TransportResult("timeout")
            if archive_planning_authority_sha256 is not None:
                # Only the new inactive metadata-only archive relay can
                # publish this distinct wire; no change to prior protocols.
                from .dot_archive_planning_transport import DotArchivePlanningTransport

                if (type(self) is not DotArchivePlanningTransport
                        or not self._is_app_dispatch(context, archive_planning_authority_sha256)
                        or assessment_authority_sha256 is not None or combined_planning_authority_sha256 is not None
                        or temporal_planning_authority_sha256 is not None or temporal_research_authority_sha256 is not None
                        or archive_research_authority_sha256 is not None
                        or not dev_action or (context.role, context.schema_name) != ("split_designer","ArchiveAdmissionProposal")
                        or type(archive_planning_authority_sha256) is not str
                        or not re.fullmatch(r"[a-f0-9]{64}", archive_planning_authority_sha256)
                        or not callable(on_archive_plan_settlement)
                        or type(archive_planning_deadline_monotonic) not in (int,float)
                        or not math.isfinite(archive_planning_deadline_monotonic)):
                    return TransportResult("rejected")
                if archive_planning_deadline_monotonic <= monotonic():
                    return TransportResult("timeout")
            if archive_research_authority_sha256 is not None:
                from .dot_archive_research_transport import DotArchiveResearchTransport, ARCHIVE_RESEARCH_ROLES
                if (type(self) is not DotArchiveResearchTransport
                        or not self._is_app_dispatch(context, archive_research_authority_sha256)
                        or assessment_authority_sha256 is not None or combined_planning_authority_sha256 is not None
                        or temporal_planning_authority_sha256 is not None or temporal_research_authority_sha256 is not None
                        or archive_planning_authority_sha256 is not None or not dev_action
                        or (context.role,context.schema_name) not in ARCHIVE_RESEARCH_ROLES
                        or type(archive_research_authority_sha256) is not str
                        or not re.fullmatch(r"[a-f0-9]{64}",archive_research_authority_sha256)
                        or not callable(on_archive_research_settlement)
                        or type(archive_research_deadline_monotonic) not in (int,float)
                        or not math.isfinite(archive_research_deadline_monotonic)):
                    return TransportResult("rejected")
                if archive_research_deadline_monotonic<=monotonic():
                    return TransportResult("timeout")
            self._mailbox.mkdir(mode=0o700, parents=True, exist_ok=True)
            parent = require_plain(self._mailbox)
            # No silent use of a shared/group/world-accessible POSIX mailbox.
            if not stat.S_ISDIR(parent.st_mode) or (os.name != "nt" and parent.st_mode & 0o077):
                return TransportResult("rejected")
            request_id = uuid4().hex
            folder = self._mailbox / request_id
            folder.mkdir(mode=0o700)
            prompt = "\n\n".join(_prompt_message(role, text, context.schema_name) for role, text in context.messages)
            schema = wire_schema_json(context, prompt)
            body = {"request_id": request_id, "role": context.role, "schema_name": context.schema_name,
                    "requested_model": self._model, "requested_effort": self._effort,
                    "messages": [list(item) for item in context.messages], "schema_json": schema,
                    "agent_message": prompt + "\n\n<output_schema>\n" + schema + "\n</output_schema>"}
            response_eligibility_key = "dev_response_eligible"
            if assessment_authority_sha256 is not None:
                # Separate trusted relay-binding metadata is not forwarded as
                # instruction text. Existing DEV calls supply no such fields.
                if (type(assessment_authority_sha256) is not str
                        or not re.fullmatch(r"[a-f0-9]{64}", assessment_authority_sha256)):
                    return TransportResult("rejected")
                body.update(relay_scope="assessment_research_only", assessment_authority_sha256=assessment_authority_sha256)
                response_eligibility_key = "research_response_eligible"
            if combined_planning_authority_sha256 is not None:
                body.update(relay_scope="combined_source_planning_only",
                            combined_planning_authority_sha256=combined_planning_authority_sha256)
                response_eligibility_key = "research_response_eligible"
            if temporal_planning_authority_sha256 is not None:
                body.update(relay_scope="temporal_planning_only",
                            temporal_planning_authority_sha256=temporal_planning_authority_sha256)
                response_eligibility_key = "research_response_eligible"
            if temporal_research_authority_sha256 is not None:
                body.update(relay_scope="temporal_research_only",
                            temporal_research_authority_sha256=temporal_research_authority_sha256)
                response_eligibility_key = "research_response_eligible"
            if archive_planning_authority_sha256 is not None:
                body.update(relay_scope="archive_planning_only",
                            archive_planning_authority_sha256=archive_planning_authority_sha256)
                response_eligibility_key = "research_response_eligible"
            if archive_research_authority_sha256 is not None:
                body.update(relay_scope="archive_research_only",
                            archive_research_authority_sha256=archive_research_authority_sha256)
                response_eligibility_key = "research_response_eligible"
            if native:
                body.update(self._native_fields)
                response_eligibility_key = "research_response_eligible"
            request_hash = sha256(json_bytes(body))
            request_bytes = json_bytes({**body, "request_sha256": request_hash})
            if ((combined_planning_authority_sha256 is not None or temporal_planning_authority_sha256 is not None
                    or temporal_research_authority_sha256 is not None or archive_planning_authority_sha256 is not None
                    or archive_research_authority_sha256 is not None) and len(request_bytes) > 2_000_000):
                return TransportResult("rejected")
            if temporal_planning_authority_sha256 is not None and temporal_planning_deadline_monotonic <= monotonic():
                return TransportResult("timeout")
            if temporal_research_authority_sha256 is not None and temporal_research_deadline_monotonic<=monotonic():
                return TransportResult("timeout")
            if archive_planning_authority_sha256 is not None and archive_planning_deadline_monotonic <= monotonic():
                return TransportResult("timeout")
            if archive_research_authority_sha256 is not None and archive_research_deadline_monotonic<=monotonic():
                return TransportResult("timeout")
            if native:
                if len(request_bytes) > 2_000_000:
                    return TransportResult("rejected")
                self.check_live()
            write_atomic_bytes(folder / "request.json", request_bytes)
            timeout = min(timeout, context.timeout_seconds or timeout)
            deadline = monotonic() + timeout
            if temporal_planning_authority_sha256 is not None:
                deadline = min(deadline, temporal_planning_deadline_monotonic)
            if temporal_research_authority_sha256 is not None:
                deadline = min(deadline, temporal_research_deadline_monotonic)
            if archive_planning_authority_sha256 is not None:
                deadline = min(deadline, archive_planning_deadline_monotonic)
            if archive_research_authority_sha256 is not None:
                deadline = min(deadline, archive_research_deadline_monotonic)
            if native:
                deadline = min(deadline, self.deadline_monotonic)
            response_path = folder / "response.json"
            while monotonic() < deadline:
                if cancelled is not None and cancelled():
                    self._record(folder, request_hash, "cancelled")
                    return TransportResult("unavailable")
                try:
                    # JSON quoting can expand raw response bytes; cap both the
                    # envelope read and the decoded text itself.
                    encoded = read_artifact_bytes(response_path, limit=6 * max_response_bytes + 4096)
                except FileNotFoundError:
                    sleep(min(0.1, max(0, deadline - monotonic())))
                    continue
                try:
                    reply = _strict_json(encoded)
                    valid_envelope = (isinstance(reply, dict)
                        and set(reply) == {"request_id", "request_sha256", "raw_response"}
                        and reply["request_id"] == request_id and reply["request_sha256"] == request_hash
                        and isinstance(reply["raw_response"], str) and bool(reply["raw_response"].strip())
                        and len(reply["raw_response"].encode("utf-8")) <= max_response_bytes)
                except (ValueError, RecursionError):
                    valid_envelope = False
                if not valid_envelope:
                    self._record(folder, request_hash, "invalid_envelope")
                    return TransportResult("rejected")
                raw = reply["raw_response"]
                status = _schema_status(raw, schema)
                diagnostic_file_sha256 = self._record(folder, request_hash, "raw_response_received",
                             response_sha256=sha256(raw.encode("utf-8")), schema_status=status,
                             **{response_eligibility_key: dev_action and status == "schema_valid"})
                # A narrowly scoped assessment split-plan caller may record
                # recoverable *validation* failure only after a bound envelope
                # and its diagnostic have been written. Return rejected with
                # no output exactly as before; never publish invalid role text.
                if (assessment_authority_sha256 is not None and dev_action
                        and (context.role, context.schema_name) == ("split_designer", "FinalSplitPlanProposal")
                        and on_split_plan_schema_rejection is not None
                        and status in ("schema_invalid", "invalid_json")):
                    on_split_plan_schema_rejection(request_id, status)
                if combined_planning_authority_sha256 is not None:
                    # Only an exactly bound envelope that reached durable
                    # diagnostic recording is a settled combined response.
                    # The dedicated coordinator still re-verifies all files
                    # and checks semantics; unbound/uncertain replies fail.
                    on_combined_plan_settlement(request_id, status, sha256(request_bytes),
                                                sha256(encoded), diagnostic_file_sha256)
                if temporal_planning_authority_sha256 is not None:
                    on_temporal_plan_settlement(request_id,status,sha256(request_bytes),sha256(encoded),diagnostic_file_sha256)
                if temporal_research_authority_sha256 is not None:
                    on_temporal_research_settlement(request_id,status,sha256(request_bytes),sha256(encoded),diagnostic_file_sha256)
                if archive_planning_authority_sha256 is not None:
                    on_archive_plan_settlement(request_id,status,sha256(request_bytes),sha256(encoded),diagnostic_file_sha256)
                if archive_research_authority_sha256 is not None:
                    on_archive_research_settlement(request_id,status,sha256(request_bytes),sha256(encoded),diagnostic_file_sha256)
                # No provider token counts or attestations are available. The
                # raw response remains in the dedicated DEV mailbox for audit;
                # it cannot be used as an accepted research/design response.
                if native:
                    settlement(request_id,status,sha256(request_bytes),sha256(encoded),diagnostic_file_sha256)
                if dev_action:
                    # Only this explicitly bounded, isolated DEV transport
                    # publishes schema-conforming raw answers. Usages remain
                    # unset; ordinary providers retain their strict guard.
                    return TransportResult("completed", raw) if status == "schema_valid" else TransportResult("rejected")
                return TransportResult("usage_unconfirmed")
            self._record(folder, request_hash, "timeout")
            return TransportResult("timeout")
        except (OSError, ArtifactIntegrityError, ValueError, TypeError, RecursionError):
            return TransportResult("rejected")

    @staticmethod
    def _record(folder, request_hash, relay_status, **observed):
        write_atomic_bytes(folder / "diagnostic.json", json_bytes({"request_sha256": request_hash,
            "relay_status": relay_status, "provider_verified": False,
            "provider_request_id": None, "actual_model": None, "input_tokens": None,
            "output_tokens": None, "cost": None, "official_action_authorized": False,
            "provider_authenticated_authority": False,
            **({} if observed.get("dev_response_eligible") else {"research_action_authorized": False}),
            **observed}))


class DotDevMailboxTransport(DotAgentMailboxTransport):
    """Fresh one-run live DEV transport with an explicit count/time/byte budget.

    A trusted local relay owns fresh agent invocation; no remote mailbox, API
    keys, model selection heuristics or self-asserted provider metadata. No
    restart/replay is admitted: a fresh private mailbox is required at birth.
    The controller and pipeline must additionally require Search-only mode.
    """

    def __init__(self, mailbox: Path, *, model: str, reasoning_effort: str, dev_only: bool,
                 max_calls: int, max_seconds: float, max_response_bytes: int, cancelled=None,
                 execution_kind: str = "kitchen"):
        if (type(max_calls) is not int or not 1 <= max_calls <= 24
                or type(max_response_bytes) is not int or not 1024 <= max_response_bytes <= _MAX_RESPONSE_BYTES
                or type(max_seconds) not in (int, float) or not math.isfinite(max_seconds)
                or not 0 < max_seconds <= 1800):
            raise ValueError("A finite DEV role-count, runtime and response-byte budget is required.")
        if execution_kind not in ("kitchen", "trusted_declarative_dev"):
            raise ValueError("Unknown DEV execution capability.")
        self._execution_kind = execution_kind
        super().__init__(mailbox, model=model, reasoning_effort=reasoning_effort, dev_only=dev_only,
                         timeout_seconds=max_seconds)
        # Interrupted calls consume their reservation, and never reopen an old
        # mailbox in a new process. A new project is required for a new run.
        self._mailbox.mkdir(mode=0o700, exist_ok=False)
        self._max_calls, self._max_seconds, self._max_response_bytes = max_calls, max_seconds, max_response_bytes
        self._deadline = monotonic() + max_seconds
        self._calls = 0
        self._terminal = False
        self._lock = Lock()
        self._cancelled = cancelled

    @property
    def remaining_calls(self) -> int:
        return 0 if self._terminal or monotonic() >= self._deadline else max(0, self._max_calls - self._calls)

    @property
    def remaining_seconds(self) -> float:
        return max(0., self._deadline - monotonic())

    def run_spec(self) -> dict:
        return {"provider": "dot-dev-mailbox", "model": self._model, "reasoning_effort": self._effort,
                "dev_only": True, "search_only": True, "provider_verified": False,
                "usage_available": False, "usage_accounting": "unknown", "cost": None,
                "max_calls": self._max_calls, "max_seconds": self._max_seconds,
                "max_response_bytes": self._max_response_bytes, "execution_kind": self._execution_kind}

    def send(self, context: RoleContext) -> TransportResult:
        with self._lock:
            if (context.role not in _DEV_ACTION_ROLES or context.schema_name in {"CombinedSourceAdmissionProposal","TemporalFinalPlanProposal"}
                    or (isinstance(context.schema_name,str) and context.schema_name.startswith(("EquivalenceNative","EquivalenceLoopV2","BundleLoopV2"))) or context.schema_name in _TEMPORAL_RESEARCH_SCHEMAS
                    or context.schema_name=="ArchiveAdmissionProposal" or context.schema_name in _ARCHIVE_RESEARCH_SCHEMAS
                    or not self.remaining_calls or (self._cancelled and self._cancelled())):
                return TransportResult("unsupported")
            self._calls += 1  # debit before any request becomes visible
            result = self._exchange(context, timeout=self.remaining_seconds,
                                    max_response_bytes=self._max_response_bytes, dev_action=True, cancelled=self._cancelled)
            # No automatic repetition after an unknown/abandoned relay. This
            # also prevents a late reply authorizing an extra live call.
            if result.status != "completed":
                self._terminal = True
            return result
