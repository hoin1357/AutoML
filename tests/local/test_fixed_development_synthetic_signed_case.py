"""Distinct Ed25519 *synthetic-only* scope keys, no provider or learner."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Lock

import pytest

pytest.importorskip("cryptography")
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from harness.contracts.common import canonical_json, canonical_sha256
from harness.model_lab import fixed_development_synthetic_signed_case as app
from harness.model_lab.fixed_development_multiclass import FixedDevelopmentInputs


def proof():
    case=app.SyntheticFixedCase(scope=app._PURPOSE,cohort="synthetic_fixture_only",nonce_sha256="0"*64,
        project="1"*32,planning_generation="2"*32,executor_generation="3"*32,build_sha256="4"*64,
        source_sha256="5"*64,membership_sha256="6"*64,train_view_sha256="7"*64,
        validation_view_sha256="8"*64,accepted_intent_sha256="9"*64,accepted_plan_sha256="a"*64,
        accepted_candidate_action_sha256="b"*64,developer_execution_sha256="c"*64,
        independent_custody_receipt_sha256="d"*64,authenticated_owner_evidence_sha256="e"*64,
        owner_principal_sha256="f"*64,active_owner_revision_sha256="1"*64,
        approved_column_aliases=("f1","f2","category"),approved_target_alias="category",train_rows=3,
        validation_rows=3,after_ms=1000,before_ms=5000,local_guarded_development=True,allow_donor_test=False,
        allow_official=False,allow_model_export=False,allow_prediction_output=False,allow_external_release=False)
    root,custodian=Ed25519PrivateKey.generate(),Ed25519PrivateKey.generate()
    pub=lambda key:key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)
    def signatures(body):
        return app.SignedSyntheticFixedCase(body,root.sign(app._OWNER_DOMAIN+body),custodian.sign(app._CUSTODY_DOMAIN+body))
    current=[case.active_owner_revision_sha256,case.build_sha256,case.executor_generation]
    time=[2000]
    spent={}
    opened=[]
    guard=Lock()
    def reserve(nonce,digest):
        with guard:
            if nonce in spent:
                return False
            spent[nonce]=digest
            return True
    def opener(bound):
        assert bound==case and case.nonce_sha256 in spent
        opened.append(bound)
        return FixedDevelopmentInputs(case.developer_execution_sha256,case.source_sha256,
            "publisher_defined_development_only",(0,1,2),(3,4,5),(),(),())
    host=app.SyntheticFixedCaseHost(case,canonical_sha256(case.model_dump(mode="json")),pub(root),pub(custodian),
        lambda:time[0],lambda:tuple(current),reserve,opener)
    raw=canonical_json(case.model_dump(mode="json"))
    return case,host,signatures(raw),current,time,spent,opened,signatures


@pytest.mark.parametrize("bad", ["disabled","missing","wrong-case","untrusted-owner","same-key","wrong-domain",
                                "expired","too-early","foreign-build","foreign-gen","revoked","noncanonical",
                                "allows-official","real-cohort","reordered-alias"])
def test_invalid_scope_never_starts_an_opener_or_reserves(bad):
    case,host,sig,current,time,spent,opened,signatures=proof()
    enabled=True
    if bad=="disabled": enabled=False
    if bad=="missing": sig=None
    if bad=="wrong-case": host=replace(host,expected_case_sha256="0"*64)
    if bad=="untrusted-owner": host=replace(host,verified_owner_public_key=b"x"*32)
    if bad=="same-key": host=replace(host,verified_owner_public_key=host.verified_custody_public_key)
    if bad=="wrong-domain": sig=replace(sig,detached_owner_signature=sig.detached_custody_signature)
    if bad=="expired": time[0]=5000
    if bad=="too-early": time[0]=999
    if bad=="foreign-build": current[1]="0"*64
    if bad=="foreign-gen": current[2]="0"*32
    if bad=="revoked": current[0]="0"*64
    if bad=="noncanonical": sig=signatures(sig.canonical_bytes+b" ")
    if bad in {"allows-official","real-cohort","reordered-alias"}:
        update={"allows-official":{"allow_official":True},"real-cohort":{"cohort":"real_source"},
            "reordered-alias":{"approved_column_aliases":["f2","f1","category"]}}[bad]
        sig=signatures(canonical_json(case.model_dump(mode="json") | update))
    with pytest.raises(PermissionError):
        app.establish_fixture_authority(sig,host=host,enabled=enabled)
    assert not opened and not spent


def test_exact_detached_signatures_authorize_only_one_fixture_open():
    case,host,sig,_,_,spent,opened,_=proof()
    cap=app.establish_fixture_authority(sig,host=host,enabled=True)
    assert not spent and not opened
    with pytest.raises(PermissionError):
        cap.consume_verified_execution("0"*64)
    assert not spent and not opened
    def once(_):
        try:
            cap.consume_verified_execution(case.developer_execution_sha256)
            return "opened"
        except PermissionError:
            return "denied"
    with ThreadPoolExecutor(2) as pool:
        result=list(pool.map(once,range(2)))
    assert sorted(result)==["denied","opened"] and len(opened)==len(spent)==1


@pytest.mark.parametrize("phase", ["before_reserve","during_reserve","during_open"])
def test_revocation_or_expiry_never_returns_fixture_view(phase):
    case,host,sig,current,time,spent,opened,_=proof()
    base=host
    if phase=="during_reserve":
        def reserve(*args):
            result=base.reserve_once(*args); time[0]=5000
            return result
        host=replace(host,reserve_once=reserve)
    if phase=="during_open":
        def opener(bound):
            result=base.open_bound_fixture(bound); current[0]="0"*64
            return result
        host=replace(host,open_bound_fixture=opener)
    cap=app.establish_fixture_authority(sig,host=host,enabled=True)
    if phase=="before_reserve": time[0]=5000
    with pytest.raises(PermissionError):
        cap.consume_verified_execution(case.developer_execution_sha256)
    assert bool(spent)==(phase!="before_reserve")
    assert bool(opened)==(phase=="during_open")


def test_classifier_exact_55_aliases_are_case_bounded_not_a_shared_limit_change():
    case,host,_,_,_,spent,opened,signatures=proof()
    aliases=tuple(f"feature_{index}" for index in range(54))+("category",)
    sample=app.SyntheticFixedCase.model_validate_json(canonical_json(
        case.model_dump(mode="json") | {"approved_column_aliases":aliases}))
    raw=canonical_json(sample.model_dump(mode="json"))
    certified=replace(host,expected_case=sample,expected_case_sha256=canonical_sha256(sample.model_dump(mode="json")))
    cap=app.establish_fixture_authority(signatures(raw),host=certified,enabled=True)
    assert cap.active_verified_execution(sample.developer_execution_sha256)
    assert not opened and not spent
    # Exact membership, not just count; borrow another directly signed 55-name set.
    changed=sample.model_dump(mode="json") | {"approved_column_aliases":[*aliases[1:-1],"unapproved","category"]}
    with pytest.raises(PermissionError):
        app.establish_fixture_authority(signatures(canonical_json(changed)),host=certified,enabled=True)
    with pytest.raises(PermissionError):
        app.establish_fixture_authority(signatures(canonical_json(changed | {
            "approved_column_aliases":[*(f"feature_{index}" for index in range(96)),"category"]
        })),host=certified,enabled=True)
    assert not opened and not spent
