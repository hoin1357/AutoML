"""Design-only tests for customer-owned choices, metadata provenance and release replay."""

from dataclasses import replace
import json
from pathlib import Path
from shutil import copytree

import pytest
from pydantic import ValidationError

from harness.broker import ContextBuilder, PromptRelease, RoleArtifact, RoleScope
from harness.broker.release import canonical_json
from harness.contracts.consultation import Transcript


ROOT = Path(__file__).resolve().parents[2]
SCOPE = RoleScope("case", "ep", "consultation", "CONSULTING")


def artifact(kind, payload, **kwargs):
    return RoleArtifact.freeze("record", kind, SCOPE.case_id, SCOPE.episode_id,
                               frozenset({SCOPE.actor}), payload, **kwargs)


def turns():
    return [
        {"turn_id": "u1", "role": "customer", "text": "I need the usual report."},
        {"turn_id": "a1", "role": "consultation", "text": "Would a second column help?"},
        {"turn_id": "u2", "role": "customer", "text": "Keep our original report only.",
         "scope_response": {"proposal_turn_id": "a1", "choice": "keep_original"}},
    ]


def test_customer_choice_survives_modern_projection_only():
    ref = artifact("transcript", {"turns": turns()})
    assert ref.snapshot(SCOPE)["turns"][-1]["scope_response"]["choice"] == "keep_original"
    assert "scope_response" not in ref.snapshot(SCOPE, opportunity_metadata=False)["turns"][-1]
    assert "scope_response" not in ref.snapshot(SCOPE, legacy=True)["turns"][-1]


@pytest.mark.parametrize("change", [
    {"role": "consultation"},
    {"scope_response": {"proposal_turn_id": "u1", "choice": "accept"}},
    {"scope_response": {"proposal_turn_id": "later", "choice": "accept"}},
    {"scope_response": {"proposal_turn_id": "a1", "choice": "maybe"}},
    {"scope_response": {"proposal_turn_id": "a1", "choice": "accept", "customer_email": "private"}},
    {"turn_id": "u1"},
])
def test_transcript_rejects_invalid_choices_in_both_entry_points(change):
    history = turns()
    history[-1].update(change)
    with pytest.raises((ValueError, ValidationError)):
        artifact("transcript", {"turns": history}).snapshot(SCOPE)
    with pytest.raises(ValidationError):
        Transcript.model_validate({
            "schema_version": "2.2", "artifact_scope": "test_only", "case_id": "case", "episode_id": "ep",
            "turns": [{**turn, "received_at": f"2026-01-01T10:00:0{i}+00:00"} for i, turn in enumerate(history)],
        })


def test_metadata_and_provenance_are_bound_together():
    profile = {"tables": [{"table_id": "observations", "columns": ["day", "count"]}]}
    first = artifact("data_profile", profile)
    trusted = artifact("data_profile", profile, verified_source_metadata={"case_id": "case", "facts": []})
    assert first.sha256 != trusted.sha256
    with pytest.raises(ValueError, match="digest"):
        replace(trusted, verified_metadata_json=canonical_json({"facts": []})).snapshot(SCOPE)
    with pytest.raises(PermissionError):
        artifact("data_profile", profile, verified_source_metadata={"case_id": "someone_else"})
    with pytest.raises(ValueError):
        artifact("transcript", {"turns": []}, verified_source_metadata={})


def test_pinned_schema_round_trip_and_tamper(tmp_path):
    root = tmp_path / "release"
    copytree(ROOT / "prompts", root)
    original = PromptRelease.load(root)
    for role in original.roles:
        (root / f"{role.schema_name}.schema.json").write_text(role.schema_json, encoding="utf8")
    assert PromptRelease.load(root, expected_release_id=original.release_id) == original
    target = root / "ConsultationStep.schema.json"
    schema = json.loads(target.read_bytes())
    schema["title"] += "x"
    target.write_text(json.dumps(schema), encoding="utf8")
    with pytest.raises(ValueError, match="fingerprint"):
        PromptRelease.load(root, expected_release_id=original.release_id)


def test_historical_release_uses_the_historical_projection():
    frozen = PromptRelease.load(ROOT / "prompts", version="2.3.0")
    ref = artifact("transcript", {"turns": turns()})
    old = ContextBuilder(frozen).build(SCOPE, (ref,))
    new = ContextBuilder(PromptRelease.load(ROOT / "prompts")).build(SCOPE, (ref,))
    assert "scope_response" not in old.messages[1][1]
    assert "keep_original" in new.messages[1][1]
    assert "decision_terms" not in old.schema_json
    assert "decision_terms" in new.schema_json
