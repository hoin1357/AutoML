"""Unwired ordinary-Studio admission for exactly one approved observed computation.

Only a trusted Studio host may construct this object, supply the active session
binding or obtain verified role receipts. This is not a source classifier, an
HTTP endpoint, or permission to use a descriptive view for evaluation.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re
from secrets import compare_digest, token_hex
import stat
from time import time
from typing import Annotated, Literal, Protocol

from pydantic import Field, TypeAdapter, model_validator

from . import studio_lifecycle
from ._append_ledger import ledger_lock
from ._artifact_io import json_bytes, read_artifact_bytes, require_plain, sha256, write_atomic_bytes
from .contracts.common import Contract, SHA256, canonical_sha256
from .observed_association import AggregateObserved, MAX_BYTES, ObservedViewAuthority, ReportObserved, aggregate_observed
from .observed_grouped_summary import (AggregateGroupedObserved, GroupedObservedAuthority,
                                      aggregate_grouped_observed, select_grouped_observed_evidence)

_RECORD = "observed-association-approval.json"
_MAX_RECORD = 16_384
_TTL_SECONDS = 900
_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
ProjectID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Turn = Annotated[int, Field(ge=1, le=1_000_000)]
ObservedPlan = Annotated[AggregateObserved | AggregateGroupedObserved, Field(discriminator="action")]
_PLAN = TypeAdapter(ObservedPlan)


class DescriptionSourceProof(Contract, frozen=True):
    """Returned only by the host's authoritative, durable eligibility verifier."""
    scope: Literal["description_only"]
    project_id: ProjectID
    build_sha256: SHA256
    view_sha256: SHA256
    claim_sha256: SHA256


class DescriptionSourcePermission(Protocol):
    def verify_description_view(
        self, *, project_id: str, build_sha256: str, view_sha256: str
    ) -> DescriptionSourceProof | None:
        """Return only a currently valid durable claim, never infer eligibility."""


class ObservedRoleSelection(Contract, frozen=True):
    """Private host input, to be built from an authenticated accepted role receipt."""
    request_sha256: SHA256
    response_sha256: SHA256
    plan: ObservedPlan


class ObservedOffer(Contract, frozen=True):
    scope: Literal["description_only"]
    turn: Turn
    expires_at: int
    offer_sha256: SHA256
    token: SHA256
    plan: ObservedPlan


class _Record(Contract, frozen=True):
    schema_version: Literal["studio-observed-approval.v1"] = "studio-observed-approval.v1"
    source: DescriptionSourceProof
    principal_sha256: SHA256
    turn: Turn
    expires_at: int
    selection: ObservedRoleSelection
    token_sha256: SHA256
    status: Literal["pending", "approved", "declined", "consumed"] = "pending"
    consent_sha256: SHA256 | None = None

    @property
    def offer_sha256(self):
        return canonical_sha256(self.model_dump(mode="json", exclude={"status", "consent_sha256"}))

    @property
    def acceptance_sha256(self):
        return canonical_sha256({"offer_sha256": self.offer_sha256, "choice": "accept"})

    @model_validator(mode="after")
    def check_consent(self):
        expected = self.acceptance_sha256 if self.status in {"approved", "consumed"} else None
        if self.consent_sha256 != expected:
            raise ValueError("observed_approval_record_invalid")
        return self


def _view_digest(view: bytes):
    if type(view) is not bytes or not 0 < len(view) <= MAX_BYTES:
        raise ValueError("observed_view_size_limit")
    return sha256(view)


def _exact_hex(value):
    return type(value) is str and _HEX64.fullmatch(value) is not None


class ObservedApproval:
    def __init__(self, project: Path, *, principal_sha256: str,
                 permission: DescriptionSourcePermission | None):
        if not _exact_hex(principal_sha256) or not _HEX32.fullmatch(project.name):
            raise ValueError("observed_approval_context_invalid")
        self.project = project
        self.path = project / _RECORD
        self.principal_sha256 = principal_sha256
        self.permission = permission

    @contextmanager
    def _locked(self):
        if not self.project.is_absolute() or self.project.resolve(strict=True) != self.project:
            raise ValueError("observed_approval_context_invalid")
        project_stat = require_plain(self.project)
        if (not stat.S_ISDIR(project_stat.st_mode) or (os.name == "posix"
                and (project_stat.st_uid != os.getuid() or stat.S_IMODE(project_stat.st_mode) != 0o700))):
            raise ValueError("observed_approval_context_invalid")
        lock = self.path.with_name(f".{self.path.name}.lock")
        try:
            if not stat.S_ISREG(require_plain(lock).st_mode):
                raise ValueError("observed_approval_context_invalid")
        except FileNotFoundError:
            pass
        # The existing private project ACL is part of the trust boundary.
        with ledger_lock(self.path):
            yield

    def _load(self):
        try:
            raw = read_artifact_bytes(self.path, limit=_MAX_RECORD)
        except FileNotFoundError:
            return None
        current = _Record.model_validate_json(raw)
        if raw != json_bytes(current.model_dump(mode="json")):
            raise ValueError("observed_approval_record_invalid")
        if (current.source.project_id != self.project.name
                or current.source.build_sha256 != studio_lifecycle.resume_contract()
                or current.principal_sha256 != self.principal_sha256):
            raise PermissionError("observed_approval_context_mismatch")
        return current

    def _save(self, current, **updates):
        payload = current.model_dump(mode="json") | updates
        checked = _Record.model_validate(payload)
        raw = json_bytes(checked.model_dump(mode="json"))
        if len(raw) > _MAX_RECORD:
            raise ValueError("observed_approval_record_invalid")
        write_atomic_bytes(self.path, raw)

    def _source(self, digest, expected=None):
        if self.permission is None:
            raise PermissionError("observed_source_claim_unverified")
        binding = {"project_id": self.project.name, "build_sha256": studio_lifecycle.resume_contract(),
                   "view_sha256": digest}
        proof = self.permission.verify_description_view(**binding)
        if (type(proof) is not DescriptionSourceProof or proof.scope != "description_only"
                or any(getattr(proof, key) != value for key, value in binding.items())
                or (expected is not None and proof != expected)):
            raise PermissionError("observed_source_claim_unverified")
        return proof

    def issue(self, *, turn: int, selection: ObservedRoleSelection, view: bytes) -> ObservedOffer:
        """Accept only an exact aggregate plan selected by the authorized role, no fallback."""
        if type(selection) is not ObservedRoleSelection:
            raise ValueError("observed_role_selection_required")
        canonical = ObservedRoleSelection.model_validate_json(selection.model_dump_json())
        with self._locked():
            old = self._load()
            if type(turn) is not int or not 1 <= turn <= 1_000_000 or (
                    old is not None and (turn <= old.turn or old.status == "consumed")):
                raise PermissionError("observed_approval_stale")
            source = self._source(_view_digest(view))
            token = token_hex(32)
            current = _Record(source=source, principal_sha256=self.principal_sha256, turn=turn,
                              expires_at=int(time()) + _TTL_SECONDS, selection=canonical,
                              token_sha256=sha256(token.encode("ascii")))
            self._save(current)
            return ObservedOffer(scope="description_only", turn=turn, expires_at=current.expires_at,
                                 offer_sha256=current.offer_sha256, token=token, plan=canonical.plan)

    def _active(self, *, status, turn, offer_sha256):
        current = self._load()
        if (current is None or current.status != status or type(turn) is not int or current.turn != turn
                or not _exact_hex(offer_sha256) or not compare_digest(current.offer_sha256, offer_sha256)
                or time() >= current.expires_at):
            raise PermissionError("observed_approval_stale")
        return current

    def decide(self, *, turn: int, offer_sha256: str, token: str, choice: Literal["accept", "decline"]):
        """Call only after ordinary Studio authenticated the consenting operator."""
        if type(choice) is not str or choice not in {"accept", "decline"} or not _exact_hex(token):
            raise PermissionError("observed_approval_invalid")
        with self._locked():
            current = self._active(status="pending", turn=turn, offer_sha256=offer_sha256)
            if not compare_digest(current.token_sha256, sha256(token.encode("ascii"))):
                raise PermissionError("observed_approval_invalid")
            if choice == "decline":
                self._save(current, status="declined")
                return
            self._source(current.source.view_sha256, current.source)
            self._save(current, status="approved", consent_sha256=current.acceptance_sha256)

    def execute(self, *, turn: int, offer_sha256: str, plan: ObservedPlan, view: bytes, check_limits):
        """Consume before aggregating, never return a reusable work authority to the caller."""
        if type(plan) not in {AggregateObserved, AggregateGroupedObserved}:
            raise ValueError("observed_role_selection_required")
        plan = _PLAN.validate_json(plan.model_dump_json())
        check_limits()
        with self._locked():
            current = self._active(status="approved", turn=turn, offer_sha256=offer_sha256)
            if plan != current.selection.plan or _view_digest(view) != current.source.view_sha256:
                raise PermissionError("observed_approval_scope_mismatch")
            source = self._source(current.source.view_sha256, current.source)
            authority, perform = self._execution_binding(current, source, plan)
            self._save(current, status="consumed")
        return perform(plan, authority=authority, project_id=self.project.name, view=view, check_limits=check_limits)

    @staticmethod
    def _execution_binding(current, source, plan):
        facts = dict(scope=source.scope, project_id=source.project_id, claim_sha256=source.claim_sha256,
                     consent_sha256=current.consent_sha256, view_sha256=source.view_sha256)
        if type(plan) is AggregateGroupedObserved:
            authority = GroupedObservedAuthority(**facts, plan_sha256=canonical_sha256(plan.model_dump(mode="json")))
            return authority, aggregate_grouped_observed
        authority = ObservedViewAuthority(**facts, clock=plan.clock, measure=plan.measure,
                                          start=plan.start, end=plan.end, basis=plan.basis)
        return authority, aggregate_observed

    def select_grouped_report(self, *, turn: int, offer_sha256: str, request: ReportObserved, records,
                              expected_source_claim_sha256=None):
        """Read a completed host record, never retry or re-open a study."""
        if type(request) is not ReportObserved:
            raise ValueError("observed_role_selection_required")
        request = ReportObserved.model_validate_json(request.model_dump_json())
        with self._locked():
            current = self._load()
            if (current is None or current.status != "consumed" or type(turn) is not int or current.turn != turn
                    or not _exact_hex(offer_sha256) or not compare_digest(current.offer_sha256, offer_sha256)
                    or type(current.selection.plan) is not AggregateGroupedObserved):
                raise PermissionError("observed_group_report_not_bound")
            source = self._source(current.source.view_sha256, current.source)
            if expected_source_claim_sha256 is not None and source.claim_sha256 != expected_source_claim_sha256:
                raise PermissionError("observed_group_report_source_not_bound")
            authority, _ = self._execution_binding(current, source, current.selection.plan)
        return select_grouped_observed_evidence(request, authority=authority, records=records)
