"""Host-only POSIX synthetic Observed pilot, with no HTTP or provider activation."""
from __future__ import annotations

from pathlib import Path
import os
import re
from secrets import compare_digest
import stat
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator

from . import studio_lifecycle
from ._append_ledger import ledger_lock
from ._artifact_io import json_bytes, read_json, require_plain, sha256, write_atomic_bytes
from .broker.transport import ScriptedTransport, send_attempt
from .contracts.common import Contract, SHA256, canonical_sha256
from .observed_association import ReportObserved
from .studio_grouped_observed_wire import (
    VisibleGroupedScope, _context, dispatch_grouped_disposition, dispatch_grouped_selection,
    grouped_disposition_context, grouped_selection_context,
)
from .studio_observed_approval import ObservedApproval, ObservedRoleSelection
from .studio_observed_report import FactRef, NarrativeReceipt, ObservedNarrative
from .studio_observed_synthetic_source import SyntheticGroupedDescriptionOptIn, SyntheticObservedStore
from .studio_research_selector import DispatchResult, _parse, _provider_object

_HEX32 = re.compile(r"[a-f0-9]{32}")
_HEX64 = re.compile(r"[a-f0-9]{64}")
_NARRATIVE = (
    "Use only these measured observations. Explicitly select coverage, a measured highlight, or a comparison "
    "of the same metric in two groups, or hold. No forecasting or causal claims. "
    "Use null for operands that do not apply."
)
# Public schema facts of this generated source; the role still chooses every operation and operand.
_GROUPS = [{"field": "fixture_setting", "domain": ["steady", "alternate"]},
           {"field": "fixture_layout", "domain": ["front", "side"]}]
_MEASURES = ["metric_one", "metric_two", "metric_three"]


class PilotDecision(Contract):
    turn: int = Field(ge=1, le=1_000_000)
    offer_sha256: SHA256
    token: SHA256
    choice: Literal["accept", "decline"]


class NarrativeBlockWire(Contract):
    kind: Literal["coverage", "highlight", "compare"]
    evidence_id: SHA256 | None
    fact: FactRef | None
    left: FactRef | None
    right: FactRef | None

    @model_validator(mode="after")
    def fields_match(self):
        present = {field for field in ("evidence_id", "fact", "left", "right") if getattr(self, field) is not None}
        expected = {"coverage": {"evidence_id"}, "highlight": {"fact"}, "compare": {"left", "right"}}
        if present != expected[self.kind]:
            raise ValueError("observed_narrative_fields")
        return self


class PilotNarrativeWire(Contract):
    action: Literal["report", "hold"]
    blocks: list[NarrativeBlockWire] | None = Field(min_length=1, max_length=8)
    reason: str | None = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def exact_action(self):
        if ((self.blocks is not None) != (self.action == "report")
                or (self.reason is not None) != (self.action == "hold")):
            raise ValueError("observed_narrative_action")
        if self.blocks is not None:
            self.to_narrative()
        return self

    def to_narrative(self):
        return ObservedNarrative.model_validate({"action": "report",
            "blocks": [block.model_dump(mode="json", exclude_none=True) for block in self.blocks]})


def _private(path):
    if os.name != "posix" or not path.is_absolute() or path.resolve(strict=True) != path:
        raise PermissionError("observed_pilot_private_workspace")
    info = require_plain(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise PermissionError("observed_pilot_private_workspace")


def _request_sha(context):
    return canonical_sha256(dict(role=context.role, schema=context.schema_name, schema_json=context.schema_json,
                                 messages=context.messages))


def _response_sha(reply):
    return sha256(reply.output.encode("utf-8"))


class SyntheticObservedPilot:
    """Bridge for a launcher-authenticated principal; never parse a browser cookie here.

    Only the reviewed non-live fixture transport and host-generated corpus are
    admitted. The future isolated Studio launcher owns authentication, budgets,
    process generation, status projection and report publisher capability.
    """

    def __init__(self, workspace: Path, *, transport: ScriptedTransport, check_limits, publish_report=None):
        _private(workspace)
        if any(item.name not in {"observed-pilot-projects", ".observed-synthetic-originals-v1"}
               for item in workspace.iterdir()):
            raise PermissionError("observed_pilot_workspace_in_use")
        if not isinstance(transport, ScriptedTransport) or transport.live is not False:
            raise PermissionError("observed_pilot_fixture_transport_only")
        self.projects = workspace / "observed-pilot-projects"
        self.projects.mkdir(mode=0o700, exist_ok=True)
        _private(self.projects)
        self.sources = SyntheticObservedStore(workspace)
        self.transport = transport
        self.check_limits = check_limits
        self.publish_report = publish_report

    def _folder(self, project_id, principal):
        if (type(project_id) is not str or not _HEX32.fullmatch(project_id)
                or type(principal) is not str or not _HEX64.fullmatch(principal)):
            raise PermissionError("observed_pilot_not_found")
        path = self.projects / project_id
        try:
            _private(path)
            saved = read_json(path / "pilot-state.json")
        except (OSError, ValueError, RuntimeError):
            raise PermissionError("observed_pilot_not_found") from None
        if (type(saved) is not dict or saved.get("project_id") != project_id
                or type(saved.get("principal_sha256")) is not str or not _HEX64.fullmatch(saved["principal_sha256"])
                or not compare_digest(saved["principal_sha256"], principal)
                or saved.get("build_sha256") != studio_lifecycle.resume_contract()):
            raise PermissionError("observed_pilot_not_found")
        return path, saved

    @staticmethod
    def _save(path, previous, **changes):
        state = {**previous, **changes}
        write_atomic_bytes(path / "pilot-state.json", json_bytes(state))
        return state

    def _call(self, context):
        self.check_limits()
        result = send_attempt(self.transport, context)
        self.check_limits()
        return result

    def status(self, project_id, *, principal_sha256):
        _, state = self._folder(project_id, principal_sha256)
        return {key: state[key] for key in ("status", "reason_code", "evidence_id", "report_sha256") if key in state}

    def start(self, *, principal_sha256, generation, opt_in, goal):
        """Call only after authenticated opt-in explicitly allowed synthetic generation."""
        if (type(opt_in) is not SyntheticGroupedDescriptionOptIn or opt_in.principal_sha256 != principal_sha256
                or type(generation) is not str or not _HEX32.fullmatch(generation)):
            raise PermissionError("observed_pilot_opt_in_required")
        scope = VisibleGroupedScope.model_validate(dict(goal=goal, groups=_GROUPS, measures=_MEASURES))
        context = grouped_selection_context(scope)
        self.check_limits()
        ident = uuid4().hex
        path = self.projects / ident
        path.mkdir(mode=0o700)
        state = self._save(path, {}, project_id=ident, principal_sha256=principal_sha256, generation=generation,
                           build_sha256=studio_lifecycle.resume_contract(), status="selecting")
        phase = "source"
        try:
            source = self.sources.create(project_id=ident, opt_in=opt_in)
            view = source.private_view()
            proof = source.verify_description_view(project_id=ident, build_sha256=state["build_sha256"],
                                                   view_sha256=sha256(view))
            if proof is None:
                raise PermissionError("observed_pilot_source_unverified")
            state = self._save(path, state, source_claim_sha256=proof.claim_sha256)
            phase = "selection"
            reply = self._call(context)
            pick = dispatch_grouped_selection(reply, scope=scope, offer=lambda plan: plan)
            if pick.status != "selected":
                self._save(path, state, status="held" if pick.status == "held" else "failed",
                           reason_code=pick.reason_code or "selection_held")
                return ident, None
            phase = "offer"
            approval = ObservedApproval(path, principal_sha256=principal_sha256, permission=source)
            selection = ObservedRoleSelection(request_sha256=_request_sha(context), response_sha256=_response_sha(reply),
                                              plan=pick.result)
            offer = approval.issue(turn=1, selection=selection, view=view)
            self.check_limits()
            self._save(path, state, status="awaiting_approval", plan=offer.plan.model_dump(mode="json"),
                       offer_sha256=offer.offer_sha256)
            return ident, offer
        except (OSError, ValueError, RuntimeError):
            self._save(path, state, status="failed", reason_code=phase + "_failed")
            return ident, None

    def decide(self, project_id, *, principal_sha256, decision: PilotDecision):
        if type(decision) is not PilotDecision:
            raise PermissionError("observed_pilot_exact_decision_required")
        path, _ = self._folder(project_id, principal_sha256)
        with ledger_lock(path / "pilot-decision"):
            _, state = self._folder(project_id, principal_sha256)
            if state["status"] != "awaiting_approval":
                raise PermissionError("observed_pilot_decision_closed")
            source = self.sources.open(project_id=project_id, principal_sha256=principal_sha256)
            approval = ObservedApproval(path, principal_sha256=principal_sha256, permission=source)
            self.check_limits()
            binding = {"turn": decision.turn, "offer_sha256": decision.offer_sha256}
            approval.decide(**binding, token=decision.token, choice=decision.choice)
            if decision.choice == "decline":
                self._save(path, state, status="held", reason_code="customer_declined")
            else:
                state = self._save(path, state, status="measuring")
                self._after_approval(path, state, approval, source, binding)
        return self.status(project_id, principal_sha256=principal_sha256)

    def _after_approval(self, path, state, approval, source, binding):
        from .observed_grouped_summary import AggregateGroupedObserved

        phase = "measurement"
        try:
            plan = AggregateGroupedObserved.model_validate(state["plan"])
            measured = approval.execute(**binding, plan=plan, view=source.private_view(), check_limits=self.check_limits)
            write_atomic_bytes(path / "observed-facts.json", json_bytes(measured))
            ref = measured["evidence_id"]
            state = self._save(path, state, status="reviewing", evidence_id=ref)
            phase = "disposition"

            def read(request):
                item = read_json(path / "observed-facts.json")
                return approval.select_grouped_report(**binding, request=request, records={ref: item})

            context = grouped_disposition_context(evidence_id=ref, read_bound_evidence=read)
            selected = dispatch_grouped_disposition(self._call(context), evidence_id=ref, report=lambda request: request)
            if selected.status != "selected":
                self._save(path, state, status="held" if selected.status == "held" else "failed",
                           reason_code=selected.reason_code or "disposition_held")
                return

            phase = "narrative"
            disposition = selected.result
            facts = read(disposition)
            context = _context({"evidence": facts, "accepted_evidence_ids": disposition.evidence_ids},
                               _NARRATIVE, "observed_pilot_narrative", PilotNarrativeWire)
            reply = self._call(context)
            choice = _parse(reply, PilotNarrativeWire, _provider_object(PilotNarrativeWire), _NARRATIVE)
            if isinstance(choice, DispatchResult) or choice.action == "hold":
                self._save(path, state, status="failed" if isinstance(choice, DispatchResult) else "held",
                           reason_code="narrative_unavailable" if isinstance(choice, DispatchResult) else "narrative_held")
                return
            if self.publish_report is None:
                self._save(path, state, status="failed", reason_code="report_publisher_unavailable")
                return
            narrative = choice.to_narrative()
            receipt = NarrativeReceipt(generation=state["generation"], evidence_sha256=canonical_sha256(facts),
                plan_sha256=measured["plan_sha256"], request_sha256=_request_sha(context),
                response_sha256=_response_sha(reply), accepted_action_sha256=canonical_sha256(narrative.model_dump(mode="json")))
            phase = "publication"
            write_atomic_bytes(path / "observed-report-selection.json", json_bytes({
                "scope": "description_only", "source_claim_sha256": state["source_claim_sha256"],
                "project_id": approval.project.name, **binding, "disposition": disposition.model_dump(mode="json"),
                "receipt": receipt.model_dump(mode="json"), "narrative": narrative.model_dump(mode="json"),
            }))
            result = self.publish_report(approval, disposition=disposition, records={ref: facts[0]},
                                         narrative=narrative, receipt=receipt, check_limits=self.check_limits)
            if type(result) is not str or not _HEX64.fullmatch(result):
                raise ValueError("observed_pilot_report_unverified")
            self.check_limits()  # If interrupted after rendering, keep the artifact inaccessible.
            self._save(path, state, status="reported", report_sha256=result)
        except (OSError, ValueError, RuntimeError):
            # No raw reply/errors leak and no failed stage switches programs or reruns.
            self._save(path, state, status="failed", reason_code=phase + "_failed")
