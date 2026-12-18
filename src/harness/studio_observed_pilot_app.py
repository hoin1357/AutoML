"""Private one-study synthetic pilot using the stock Studio cookie boundary."""
from __future__ import annotations

import os
from pathlib import Path
import re
from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException
from fastapi.responses import Response
from pydantic import Field

from . import studio_lifecycle
from ._artifact_io import json_bytes, read_json, sha256, write_atomic_bytes
from .contracts.common import Contract, canonical_sha256
from .studio_observed_pilot import PilotDecision, SyntheticObservedPilot
from .studio_observed_report import NarrativeReceipt
from .studio_observed_report_store import ObservedPilotGrant, ObservedPilotReportStore
from .studio_observed_synthetic_source import SyntheticGroupedDescriptionOptIn

_BASE = "/api/observed-pilot/projects"
_UNAVAILABLE = "The synthetic study is unavailable."
_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError)


class PilotStart(Contract):
    goal: str = Field(min_length=1, max_length=4000)
    action: Literal["generate_grouped_synthetic_description_only"]


class ObservedPilotRoutes:
    """An internal server capability, never an HTTP payload or a mode inferred from data."""

    def __init__(self, workspace: Path, *, transport, check_limits):
        if not workspace.is_absolute() or workspace.resolve(strict=True) != workspace or any(workspace.iterdir()):
            raise PermissionError("Observed pilot requires a fresh private directory.")
        self.pilot = SyntheticObservedPilot(workspace, transport=transport, check_limits=check_limits,
                                             publish_report=self._publish)
        self.storage = self.pilot.projects
        self._owner = None
        self._used = False
        self._lock = Lock()
        self._released = None
        self._source_proof = None
        self._generation = uuid4().hex

    def _grant(self, project):
        # Called by publish and download. The latter may never open the view.
        proof = self._source_proof
        if proof is None or project.name != proof.project_id:
            return None
        state = read_json(project / "pilot-state.json")
        chosen = read_json(project / "observed-report-selection.json")
        if type(state) is not dict or type(chosen) is not dict:
            return None
        released = self._released
        if released is None:
            if state.get("status") != "reviewing":
                return None
        elif (project.name != released[0] or state.get("status") != "reported"
              or state.get("report_sha256") != released[2]):
            return None
        receipt = NarrativeReceipt.model_validate(chosen["receipt"])
        if (receipt.generation != self._generation or state.get("generation") != self._generation
                or state.get("principal_sha256") != self._owner or state.get("project_id") != project.name
                or chosen.get("project_id") != project.name or chosen.get("offer_sha256") != state.get("offer_sha256")
                or chosen.get("scope") != "description_only"
                or not proof.claim_sha256 == chosen.get("source_claim_sha256") == state.get("source_claim_sha256")
                or not self.pilot.sources.verify_claim_metadata(proof, principal_sha256=self._owner)):
            return None
        return ObservedPilotGrant(cohort="isolated_synthetic", project_id=project.name, build_sha256=proof.build_sha256,
            source_claim_sha256=proof.claim_sha256, approval_turn=chosen["turn"], offer_sha256=chosen["offer_sha256"],
            evidence_ids=chosen["disposition"]["evidence_ids"], receipt=receipt)

    def _publish(self, approval, *, disposition, records, narrative, receipt, check_limits):
        project = approval.project
        if self._released is not None or project.parent != self.storage or receipt.generation != self._generation:
            raise PermissionError("Observed pilot report cannot be published.")
        check_limits()
        source = self.pilot.sources.open(project_id=project.name, principal_sha256=self._owner)
        proof = source.verify_description_view(project_id=project.name, build_sha256=studio_lifecycle.resume_contract(),
                                               view_sha256=sha256(source.private_view()))
        if proof is None:
            raise PermissionError("Observed pilot report source is not authorized.")
        self._source_proof = proof
        try:
            (project / "run").mkdir(mode=0o700)
            studio_lifecycle.register(project, os.getpid(), self._generation)
            state = {"generation": self._generation, "status": "running"}
            write_atomic_bytes(project / "state.json", json_bytes(state))
            store = ObservedPilotReportStore(self.storage, project_id=project.name, verify_grant=self._grant)
            digest = store.publish(approval, disposition=disposition, records=records, narrative=narrative,
                                   receipt=receipt, check_limits=check_limits)
            write_atomic_bytes(project / "state.json", json_bytes({**state, "status": "completed"}))
            self._released = (project.name, store, digest)
            return digest
        finally:
            if self._released is None:
                self._source_proof = None

    def mount_authenticated(self, app, *, principal):
        if self._owner is not None or type(principal) is not str or not re.fullmatch(r"[0-9a-f]{64}", principal):
            raise PermissionError("Observed pilot is already mounted or unauthorized.")
        self._owner = principal

        @app.post(_BASE)
        def start(body: PilotStart):
            if not body.goal.strip():
                raise HTTPException(400, "Explicit permission for generated observations is required.")
            with self._lock:
                if self._used:
                    raise HTTPException(409, "This pilot already started its one study.")
                self._used = True
            consent = canonical_sha256({"scope": body.action, "generation": self._generation,
                                        "principal": principal, "goal": body.goal})
            opt_in = SyntheticGroupedDescriptionOptIn(action=body.action, principal_sha256=principal, consent_sha256=consent)
            try:
                project, offer = self.pilot.start(principal_sha256=principal, generation=self._generation,
                                                  opt_in=opt_in, goal=body.goal)
                result = self.pilot.status(project, principal_sha256=principal)
            except _ERRORS:
                raise HTTPException(409, "The synthetic study could not start.") from None
            return {"project_id": project, "source_action": body.action, **result,
                    "offer": offer.model_dump(mode="json") if offer else None}

        @app.get(_BASE + "/{project}")
        def status(project: str):
            try:
                return self.pilot.status(project, principal_sha256=principal)
            except _ERRORS:
                raise HTTPException(404, _UNAVAILABLE) from None

        @app.post(_BASE + "/{project}/decision")
        def decide(project: str, body: PilotDecision):
            status(project)
            try:
                return self.pilot.decide(project, principal_sha256=principal, decision=body)
            except _ERRORS:
                raise HTTPException(409, "The exact approval is unavailable or already used.") from None

        @app.get(_BASE + "/{project}/files/observed-report")
        def download(project: str):
            released = self._released
            if released is None or project != released[0]:
                raise HTTPException(404, _UNAVAILABLE)
            try:
                # Store checks the current pilot state and exact report SHA twice.
                body = released[1].download(self.storage / project)
            except _ERRORS:
                raise HTTPException(404, _UNAVAILABLE) from None
            return Response(body, media_type="text/plain; charset=utf-8",
                            headers={"Content-Disposition": 'attachment; filename="observed-report.txt"'})


def create_observed_pilot_app(workspace: Path, origin: str, launch_nonce: str, *, transport, check_limits):
    """Host-only new app instance. Only a scripted transport and new generated data are supported."""
    if not re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}", origin):
        raise PermissionError("The observed pilot must bind to loopback.")
    if type(launch_nonce) is not str or re.fullmatch(r"[A-Za-z0-9_-]{32,128}", launch_nonce) is None:
        raise PermissionError("The observed pilot requires a private launch nonce.")
    from .studio import create_app

    capability = ObservedPilotRoutes(workspace, transport=transport, check_limits=check_limits)
    return create_app(capability.storage, origin, launch_nonce, observed_pilot=capability)
