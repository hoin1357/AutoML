"""Explicit capability pinning, original byte compatibility, and no cross-profile wire replay."""
from dataclasses import asdict, replace
import json
import pytest

from harness.assessment_host import ClaimedAssessmentHost
from harness.combined_assessment_authority import (
    CombinedPlanningAuthority, combined_authority_from_json, combined_authority_json,
)
from harness.contracts.common import canonical_sha256
from harness.model_lab.static_feature_profile import VERSION, PLANNING_SCHEMA
from harness.model_lab.declarative_combined_plan import (
    CombinedPlanRejected, build_combined_admission_role_context, verify_combined_admission_evidence,
)
from harness.model_lab.declarative_final_plan import FinalPlanningAuthority
from test_combined_assessment_authority import _case
import test_declarative_combined_evidence as evidence_helpers
from test_declarative_combined_plan import descriptor


def test_default_byte_compatibility_and_explicit_prebody_profile():
    fields = dict(source_binding_sha256='1'*64, descriptor_sha256='2'*64, accepted_goal_sha256='3'*64,
                  approved_scope_sha256='4'*64, model='fixture-llm', effort='medium',
                  max_calls=18, max_seconds=120, max_response_bytes=4096)
    before = {**fields, 'schema_version':'combined-planning-authority.v1'}
    old = CombinedPlanningAuthority(**fields)
    new = CombinedPlanningAuthority(**fields, feature_transform_version=VERSION)
    assert asdict(old) == before and old.planning_authority_sha256 == canonical_sha256(before)
    assert asdict(new) == {**before,'schema_version':PLANNING_SCHEMA}
    assert old.planning_authority_sha256 != new.planning_authority_sha256
    rebuilt = CombinedPlanningAuthority(**asdict(new))
    assert new == rebuilt and new.feature_transform_version == rebuilt.feature_transform_version == VERSION
    for bad in ('guess', '', [], 1, True):
        with pytest.raises(ValueError):
            CombinedPlanningAuthority(**fields, feature_transform_version=bad)
    scope = dict(agreement_sha256='b'*64, allow_research_criterion=True, allow_fit_scope_choice=True,
                 confirmed_criterion=None, confirmed_fit_scope=None)
    assert 'feature_transform_version' not in FinalPlanningAuthority(**scope).model_dump(mode='json')
    assert FinalPlanningAuthority(**scope, feature_transform_version=VERSION).model_dump(mode='json')['feature_transform_version']==VERSION


def test_bound_context_requires_its_own_exact_prebody_wires(monkeypatch):
    legacy = evidence_helpers._relay_packet()
    builder = build_combined_admission_role_context
    monkeypatch.setattr(evidence_helpers, 'build_combined_admission_role_context',
                        lambda **kw: builder(**kw, feature_transform_version=VERSION))
    new = evidence_helpers._relay_packet()
    req = json.loads(new['request_json'])
    facts = json.loads(req['messages'][1][1])
    assert facts['capabilities']['feature_transform_version'] == VERSION
    assert 'categorical' in facts['capabilities']['model_inputs']
    assert 'does not supply categorical encoding' not in req['messages'][0][1]
    assert req['schema_name'] == 'CombinedSourceAdmissionProposal'
    assert verify_combined_admission_evidence(**legacy).proposal.action=='propose'
    assert verify_combined_admission_evidence(**new, feature_transform_version=VERSION).proposal.action=='propose'
    for packet, version in ((new,None),(legacy,VERSION)):
        with pytest.raises(CombinedPlanRejected, match='combined_relay_evidence_invalid'):
            verify_combined_admission_evidence(**packet, feature_transform_version=version)


def test_combined_registry_rejects_retagging_committed_legacy_evidence(tmp_path):
    from test_combined_assessment_authority import _verify
    registry, authority, packet = _case(tmp_path)
    new = replace(authority, planning=replace(authority.planning,feature_transform_version=VERSION))
    assert authority.feature_transform_version is None and new.feature_transform_version == VERSION
    assert authority.authority_sha256 != new.authority_sha256
    assert combined_authority_from_json(combined_authority_json(new)) == new
    with pytest.raises((CombinedPlanRejected,ValueError)):
        _verify(registry,new,packet)
    assert _verify(registry,authority,packet) == authority.authority_sha256
    # Transport settings carry exactly the trusted registered capability, not a role claim.
    claim = ClaimedAssessmentHost('h','i',new,*registry._ledgers())
    assert claim.research_settings()['feature_transform_version']==VERSION
    assert 'feature_transform_version' not in replace(claim,authority=authority).research_settings()


def test_capability_words_only_opted_in_not_acquisition_authority():
    old=build_combined_admission_role_context(descriptor=descriptor(),accepted_goal='Measure one outcome.')
    new=build_combined_admission_role_context(descriptor=descriptor(),accepted_goal='Measure one outcome.',
                                              feature_transform_version=VERSION)
    assert old.schema_json==new.schema_json and old.messages!=new.messages
    assert 'feature_transform_version' not in old.messages[1][1]
    assert 'does not supply categorical encoding' in old.messages[0][1]
    payload=json.loads(new.messages[1][1])
    for key in ('source_access_authorized','official_evaluation_authorized'):
        assert payload['capabilities'][key] is False
