"""Role isolation for broker context assembly."""

import json
import re
import unicodedata
from dataclasses import dataclass

from harness.contracts.consultation import ScopeResponse

from .capabilities import DATA_KINDS, build_data_capability_summary, check_metadata_scope, reserved_identifier
from .injection_guard import inspect_inputs
from .release import UNTRUSTED_DATA_CONTEXT_VERSION, PromptRelease, canonical_json, digest


ROLE_STAGES = {
    "customer_simulator": {"CONSULTING"},
    "consultation": {"CONSULTING"},
    "ontology": {"ONTOLOGY_BUILDING"},
    "model_design": {"DESIGNING"},
    "customer_assessment": {"REPORTED"},
    "evaluator": {"REPORTED"},
}

ROLE_INPUTS = {
    "customer_simulator": {"customer_card", "transcript", "customer_report"},
    "consultation": {"transcript", "confirmed_claims", *DATA_KINDS},
    "ontology": {"consultation_handoff", "data_profile", "approved_source_metadata"},
    "model_design": {"verified_ontology", "business_requirements", "data_profile", "core_registry", "validation_result"},
    "customer_assessment": {"customer_card", "transcript", "customer_report"},
    "evaluator": {"customer_report", "task_contract", "approved_evaluation_data", "evaluation_rubric"},
}

_RESERVED_SOURCE = re.compile(r"(?<![a-z0-9])(?:hold[ _-]?out|sealed|evaluator[ _-]private)(?![a-z0-9])|보류\s*정답|봉인\s*평가")
_SOURCE_LOCATORS = {"artifact_id", "source_artifact_id", "table_id", "file_id", "filename", "asset", "path"}
_SOURCE_SCOPE_FIELDS = {"split", "source_split", "dataset_split", "partition", "data_scope", "artifact_scope"}
_SOURCE_FIELDS = _SOURCE_LOCATORS | _SOURCE_SCOPE_FIELDS


def _reserved_source(value: str) -> bool:
    normalized = unicodedata.normalize("NFKC", value)
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", normalized).casefold()
    return bool(_RESERVED_SOURCE.search(words))


def _check_ontology_source_scope(value: object) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, str) and key in _SOURCE_FIELDS and _reserved_source(child):
                raise PermissionError("Reserved evaluation sources are unavailable to ontology")
            _check_ontology_source_scope(child)
    elif isinstance(value, list):
        for child in value:
            _check_ontology_source_scope(child)


@dataclass(frozen=True)
class RoleScope:
    case_id: str
    episode_id: str
    actor: str
    stage: str


@dataclass(frozen=True)
class RoleArtifact:
    artifact_id: str
    kind: str
    case_id: str
    episode_id: str
    audiences: frozenset[str]
    content_json: str
    sha256: str
    verified_metadata_json: str | None = None

    @classmethod
    def freeze(
        cls, artifact_id: str, kind: str, case_id: str, episode_id: str,
        audiences: frozenset[str], content: dict, *, verified_source_metadata: dict | None = None,
    ) -> "RoleArtifact":
        if verified_source_metadata is not None:
            if kind not in DATA_KINDS or not isinstance(verified_source_metadata, dict):
                raise ValueError("Publication evidence requires a data metadata artifact")
            check_metadata_scope(verified_source_metadata, case_id, episode_id)
        bound = content if verified_source_metadata is None else [content, verified_source_metadata]
        return cls(artifact_id, kind, case_id, episode_id, frozenset(audiences), canonical_json(content), digest(bound),
                   canonical_json(verified_source_metadata) if verified_source_metadata is not None else None)

    def snapshot(self, scope: RoleScope, *, legacy=False, opportunity_metadata=True,
                 column_profile_metadata=True) -> dict:
        if (
            self.case_id != scope.case_id
            or self.episode_id != scope.episode_id
            or scope.actor not in self.audiences
            or self.kind not in ROLE_INPUTS[scope.actor]
        ):
            raise PermissionError("Artifact reference denied for this role and episode")
        content = json.loads(self.content_json)
        metadata = json.loads(self.verified_metadata_json) if self.verified_metadata_json is not None else None
        if not isinstance(content, dict) or digest(content if metadata is None else [content, metadata]) != self.sha256:
            raise ValueError("Artifact digest does not match broker input")
        for key in ("case_id", "episode_id"):
            if key in content and content[key] != getattr(scope, key):
                raise PermissionError("Artifact content has an incompatible case or episode")
        if self.kind == "transcript":
            turns = []
            seen_ids, adviser_ids = set(), set()
            for turn in content["turns"]:
                if turn["role"] not in {"customer", "consultation"}:
                    continue
                check_metadata_scope(turn, scope.case_id, scope.episode_id)
                if not isinstance(turn["turn_id"], str) or not isinstance(turn["text"], str):
                    raise ValueError("A transcript turn needs an identifier and text, not raw records.")
                entry = {key: turn[key] for key in ("turn_id", "role", "text")}
                if opportunity_metadata and not legacy:
                    if not turn["turn_id"].strip() or turn["turn_id"] in seen_ids:
                        raise ValueError("Visible transcript turn IDs must be unique and nonempty")
                    seen_ids.add(turn["turn_id"])
                    if turn.get("scope_response") is not None:
                        response = ScopeResponse.model_validate(turn["scope_response"])
                        if turn["role"] != "customer" or response.proposal_turn_id not in adviser_ids:
                            raise ValueError("Only a customer can record a choice about a displayed option")
                        entry["scope_response"] = response.model_dump(mode="json")
                    if turn["role"] == "consultation":
                        adviser_ids.add(turn["turn_id"])
                turns.append(entry)
            return {"turns": turns}
        if scope.actor == "consultation" and self.kind in DATA_KINDS:
            if reserved_identifier(self.artifact_id):
                raise PermissionError("Reserved data artifacts are unavailable to consultation.")
            return build_data_capability_summary(
                content, case_id=scope.case_id, episode_id=scope.episode_id, legacy=legacy,
                opportunity_metadata=opportunity_metadata, source_metadata=metadata,
                descriptions_only=self.kind == "file_descriptions", column_profile_metadata=column_profile_metadata,
            )
        if scope.actor == "consultation" and self.kind == "confirmed_claims":
            # Claim text is resolved from this request's customer turns in build().
            refs = []
            for claim in content.get("claims", []):
                check_metadata_scope(claim, scope.case_id, scope.episode_id)
                refs.extend(claim.get("source_turn_ids", []))
            return {"source_turn_ids": refs}
        return content


@dataclass(frozen=True)
class RoleContext:
    messages: tuple[tuple[str, str], ...]
    role: str
    schema_name: str
    schema_json: str
    input_risks_json: str = "[]"


class ContextBuilder:
    def __init__(self, release: PromptRelease):
        self.release = release

    def build(self, scope: RoleScope, artifacts: tuple[RoleArtifact, ...]) -> RoleContext:
        if scope.stage not in ROLE_STAGES.get(scope.actor, set()):
            raise PermissionError("Role cannot act in this stage")
        if not scope.case_id or not scope.episode_id:
            raise PermissionError("Broker role scope requires a case and an episode")
        role = self.release.for_role(scope.actor)
        version = self.release.context_builder_version
        isolate_data = version == UNTRUSTED_DATA_CONTEXT_VERSION and scope.actor in {"consultation", "ontology"}
        inputs = []
        risks = []
        seen = set()
        for artifact in artifacts:
            if artifact.artifact_id in seen:
                raise ValueError("Artifact reference must be unique in a request")
            seen.add(artifact.artifact_id)
            content = artifact.snapshot(scope, legacy=self.release.version == "2.3.0",
                                        opportunity_metadata=version in {"4", "5", "6", UNTRUSTED_DATA_CONTEXT_VERSION},
                                        column_profile_metadata=version == UNTRUSTED_DATA_CONTEXT_VERSION)
            if isolate_data and scope.actor == "ontology" and artifact.kind in {"data_profile", "approved_source_metadata"}:
                _check_ontology_source_scope({"artifact_id": artifact.artifact_id, "content": content})
            entry = {
                "artifact_id": artifact.artifact_id,
                "kind": artifact.kind,
                "content": content,
            }
            if isolate_data:
                # Consultation's metadata projection drops descriptions. Inspect those
                # fields without exposing them, and inspect only role-visible turns.
                inspected = (json.loads(artifact.content_json)
                             if scope.actor == "consultation" and artifact.kind in DATA_KINDS else content)
                risk = inspect_inputs(artifact.kind, inspected)
                patterns = set(risk["patterns"])
                if risk["patterns"]:
                    risks.append(risk)
                if scope.actor == "ontology" and artifact.verified_metadata_json is not None:
                    metadata = json.loads(artifact.verified_metadata_json)
                    _check_ontology_source_scope(metadata)
                    entry["verified_source_metadata"] = metadata
                    metadata_risk = inspect_inputs("approved_source_metadata", metadata)
                    if metadata_risk["patterns"]:
                        risks.append(metadata_risk)
                        patterns.update(metadata_risk["patterns"])
                entry["data_boundary"] = {"trust": "untrusted", "instruction_risks": sorted(patterns)}
            inputs.append(entry)
        if scope.actor == "consultation":
            customer_turns = {turn["turn_id"]: turn["text"] for item in inputs if item["kind"] == "transcript"
                              for turn in item["content"]["turns"] if turn["role"] == "customer"}
            for item in inputs:
                if item["kind"] == "confirmed_claims":
                    refs = item["content"]["source_turn_ids"]
                    if not set(refs) <= customer_turns.keys():
                        raise PermissionError("Confirmed claims must reference visible customer turns.")
                    item["content"] = {"claims": [{"source_turn_id": ref, "text": customer_turns[ref]}
                                                  for ref in dict.fromkeys(refs)]}
        return RoleContext(
            messages=(("system", role.instruction), ("user", canonical_json({"artifacts": inputs}))),
            role=scope.actor,
            schema_name=role.schema_name,
            schema_json=role.schema_json,
            input_risks_json=canonical_json(risks),
        )
