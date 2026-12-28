"""Synthetic typed source commitments and intentional multi-kind registry collisions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import pytest

from harness._artifact_io import sha256
from harness.assessment_host import AssessmentHostRegistry
from harness.evaluator_reservation import FrozenEvaluation
from harness.model_lab.declarative_equivalence_custody import (
    EquivalenceIntakeBinding, equivalence_source_receipt_json, equivalence_source_receipt_from_json,
)
from harness.model_lab.declarative_equivalence_registry import reserve_equivalence_source
from harness.model_lab.declarative_equivalence_nested import EquivalenceInnerPlan, build_nested_equivalence_partitions
from harness.model_lab.declarative_equivalence_partition import derive_equivalence_partitions
from harness.model_lab.declarative_equivalence_plan import EquivalencePlan
from test_equivalence_fixture_planning_transport import arrange
from test_app_evaluator_process import provision


def source_case(proof=None):
    args, op, ip = arrange()
    p, d, s = args["publisher_descriptor"], args["descriptor"], args["source"]
    outer = EquivalencePlan.model_validate(op["plan"])
    inner = EquivalenceInnerPlan(**ip["plan"])
    orole, irole = ((sha256(b"synthetic outer evidence"), sha256(b"synthetic inner evidence"))
                    if proof is None else (proof.outer_role_evidence_sha256, proof.inner_role_evidence_sha256))
    binding = EquivalenceIntakeBinding(s, d.descriptor_sha256, outer.plan_sha256, inner.plan_sha256, orole, irole)
    full = b"sensor,switch,result\n" + b"".join(f"{i},{j},{i+j}\n".encode() for j in range(2) for i in range(100))
    ps = derive_equivalence_partitions(full, outer, publisher_descriptor=p, descriptor=d,
        expected_source_sha256=sha256(full), expected_plan_sha256=outer.plan_sha256,
        expected_descriptor_sha256=d.descriptor_sha256, source_binding_sha256=s.binding_sha256, role_evidence_sha256=orole)
    ns = build_nested_equivalence_partitions(ps.development_csv, inner, outer_derivation=ps.derivation,
        outer_sidecar=ps.sidecar, expected_outer_derivation_sha256=ps.derivation.derivation_sha256,
        expected_inner_plan_sha256=inner.plan_sha256, inner_role_evidence_sha256=irole)
    return binding, dict(retrieved_locator=s.locator, raw_sha256=sha256(b"synthetic header\n" + full),
        normalized_sha256=sha256(full), custody_artifact_sha256=sha256(b"synthetic seal"),
        outer=ps.derivation, nested=ns.receipt)


def test_exact_metadata_receipt_no_groups_or_bytes_replay_only(tmp_path):
    _, registry, ledger, *_ = provision(tmp_path)
    b, args = source_case()
    assert ledger.state_equivalence(b).status == "unattempted"
    attempt = reserve_equivalence_source(registry, b)
    with pytest.raises(ValueError):
        ledger.reserve(b.source)
    with pytest.raises(ValueError):
        ledger.reserve_equivalence(replace(b, inner_role_evidence_sha256="0"*64))
    for k, v in (("outer", replace(args["outer"], sidecar_sha256="1"*64)),
                 ("nested", replace(args["nested"], development_sha256="4"*64)),
                 ("nested", replace(args["nested"], search_sha256=args["nested"].confirmation_sha256)),
                 ("nested", replace(args["nested"], inner_role_evidence_sha256="7"*64)),
                 ("retrieved_locator", "https://another.invalid/same")):
        with pytest.raises(ValueError):
            ledger.commit_equivalence(b, attempt, **(args | {k: v}))
    receipt = ledger.commit_equivalence(b, attempt, **args)
    assert len(receipt.content_digests) == 6
    serialized = equivalence_source_receipt_json(receipt)
    assert equivalence_source_receipt_from_json(serialized) == receipt
    assert all(key not in serialized for key in (b'group_ids', b'ordinals', b'search_indices', b'search_csv', b'sensor,switch'))
    with pytest.raises(ValueError):
        equivalence_source_receipt_from_json(serialized + b' ')
    assert ledger.verify_equivalence_receipt(receipt) == receipt.receipt_sha256
    assert ledger.commit_equivalence(b, attempt, **args) == receipt
    for action in (lambda: ledger.reserve_equivalence(b), lambda: ledger.close_equivalence_without_receipt(b, attempt),
                   lambda: ledger.verify_combined_receipt(receipt),
                   lambda: ledger.commit_equivalence(b, attempt, **(args | {"raw_sha256":"b"*64})),
                   lambda: ledger.verify_equivalence_receipt(replace(receipt, raw_sha256="b"*64))):
        with pytest.raises(ValueError):
            action()


@pytest.mark.parametrize("part", ["raw", "normalized", "development", "search", "confirmation", "holdout"])
@pytest.mark.parametrize("v1_first", [False, True])
def test_global_intake_identity_across_separated_source_and_every_equivalence_population(tmp_path, part, v1_first):
    _, registry, ledger, *_ = provision(tmp_path)
    b, args = source_case()
    s = replace(b.source, family="synthetic:other", locator="https://other.invalid/separate")
    digest = {"raw":args["raw_sha256"], "normalized":args["normalized_sha256"],
              "development":args["outer"].development_sha256, "search":args["nested"].search_sha256,
              "confirmation":args["nested"].confirmation_sha256, "holdout":args["outer"].holdout_sha256}[part]
    def old():
        return ledger.commit(s, ledger.reserve(s), retrieved_locator=s.locator, raw_sha256=digest,
                             normalized_sha256=digest, custody_artifact_sha256=sha256(b"other envelope"))
    def new():
        return ledger.commit_equivalence(b, reserve_equivalence_source(registry, b), **args)
    if v1_first:
        receipt = old()
        with pytest.raises(ValueError, match="spent"):
            new()
        assert ledger.state_equivalence(b).status == "closed_without_receipt"
        assert ledger.verify_receipt(receipt) == receipt.receipt_sha256
    else:
        receipt = new()
        with pytest.raises(ValueError, match="spent"):
            old()
        assert ledger.state(s).status == "closed_without_receipt"
        assert ledger.verify_equivalence_receipt(receipt) == receipt.receipt_sha256


def test_prebody_checks_both_score_stores_and_one_racing_fetch_permit(tmp_path):
    _, registry, ledger, c, f = provision(tmp_path)
    b, _ = source_case()
    for i, store in enumerate((c, f)):
        other = replace(b.source, family=f"synthetic:other{i}", aliases=(f"synthetic:alias{i}",))
        frozen = FrozenEvaluation(f"synthetic:prior{i}", other.edition, other.aliases, *[str(n)*64 for n in range(5)])
        store.reserve(frozen)
        with pytest.raises(ValueError, match="Prior evaluation"):
            reserve_equivalence_source(registry, replace(b, source=other))
        assert ledger.state_equivalence(replace(b, source=other)).status == "unattempted"
    def try_reserve(_):
        try:
            return reserve_equivalence_source(registry, b)
        except ValueError:
            return None
    with ThreadPoolExecutor(2) as pool:
        ids = list(pool.map(try_reserve, range(2)))
    assert sum(v is not None for v in ids) == 1
    attempt = next(v for v in ids if v is not None)
    with pytest.raises(ValueError):
        ledger.close_equivalence_without_receipt(b, "a"*32)
    assert ledger.close_equivalence_without_receipt(b, attempt).status == "closed_without_receipt"
    with pytest.raises(ValueError):
        reserve_equivalence_source(registry, b)


def _native_source(registry, tmp_path):
    # Native app-authored mailbox transport with two *synthetic* replies. No
    # real provider, external source, or actual result is claimed by this test.
    import json
    from threading import Thread
    from time import monotonic, sleep
    from harness._artifact_io import json_bytes, write_atomic_bytes
    from harness.broker.dot_equivalence_transport import DotEquivalenceTransport, EquivalencePlanningScope
    args, a, b = arrange()
    scope = EquivalencePlanningScope(**(asdict(args["scope"]) | {"max_calls":7, "model":"gpt-6.2-astra","effort":"ultra"}))
    mail = tmp_path / "native-two-plan"
    relay = DotEquivalenceTransport(mail, **(args | {"scope":scope, "expected_planning_sha256":scope.planning_sha256}))
    answers = dict(EquivalenceNativeOuterProposal=a, EquivalenceNativeInnerProposal=b)
    def respond():
        until = monotonic()+8
        while monotonic()<until:
            for path in mail.glob("*/request.json"):
                req = json.loads(path.read_bytes())
                if req["schema_name"] not in answers:
                    continue
                raw = json_bytes(answers.pop(req["schema_name"])).decode()
                write_atomic_bytes(path.parent/"response.json", json_bytes({
                    "request_id":req["request_id"], "request_sha256":req["request_sha256"], "raw_response":raw}))
            if not answers:
                return
            sleep(.01)
    responder = Thread(target=respond,daemon=True)
    responder.start()
    binding = relay.run_planning()
    responder.join(1)
    assert not answers and not responder.is_alive()
    b, params = source_case(binding)
    assert b == EquivalenceIntakeBinding.from_planning(relay.source, binding)
    intake = registry._intake
    receipt = intake.commit_equivalence(b, reserve_equivalence_source(registry,b), **params)
    return receipt, dict(draft_id="e"*32, project_id="e"*32, receipt=receipt, planning_session=relay,
                         expected_binding_sha256=binding.binding_sha256)


def _legacy_registration(registry, receipt, *, dev, aliases=()):
    from harness.evaluator_reservation import CustodyContext
    s = receipt.source
    return registry.register(receipt=receipt,custody=CustodyContext(registry._final,s.family,s.edition,s.aliases,aliases),
        draft_id="0"*32,project_id="0"*32,upload_sha256=dev,development_sha256=dev,approved_scope_sha256="d"*64,
        model="gpt-6.2-astra",effort="ultra",max_calls=12,max_seconds=500,max_response_bytes=16384,final_capable=True)


def _separate(intake, source):
    s = replace(source, family="synthetic:unrelated", locator="https://other.invalid/payload")
    return intake.commit(s, intake.reserve(s), retrieved_locator=s.locator, raw_sha256=sha256(b"unrelated v1"),
                         normalized_sha256=sha256(b"unrelated v1"), custody_artifact_sha256=sha256(b"unrelated sealed"))


@pytest.mark.parametrize("eq_first", [True, False])
def test_bidirectional_registry_only_content_alias_overlap(tmp_path, eq_first):
    from harness.model_lab.declarative_equivalence_registry import register_equivalence
    _, repo, intake, *_ = provision(tmp_path)
    eq, kwargs = _native_source(repo, tmp_path)
    v1 = _separate(intake,eq.source)
    if eq_first:
        register_equivalence(repo, **kwargs)
        with pytest.raises(ValueError, match="existing host authority"):
            _legacy_registration(repo,v1,dev=sha256(b"other dev"),aliases=(eq.nested.search_sha256,))
        assert _legacy_registration(repo,v1,dev=sha256(b"other dev"))["status"] == "registered"
    else:
        _legacy_registration(repo,v1,dev=eq.nested.confirmation_sha256)
        with pytest.raises(ValueError, match="existing host authority"):
            register_equivalence(repo, **kwargs)


def test_mixed_registry_typed_claim_and_restart_is_read_only(tmp_path):
    from harness.model_lab.declarative_equivalence_registry import (
        register_equivalence, claim_equivalence, verify_equivalence_claim, equivalence_claimed_for_publication,
        equivalence_authority_json, equivalence_authority_from_json)
    from test_declarative_archive_contracts import _old_v1, _unrelated_v2, _unrelated_v3, _archive, _claim
    from harness.model_lab.declarative_archive_contracts import register_archive
    _, registry, intake, c, f = provision(tmp_path)
    old, oldclaim, oldfrozen, oldoutcome = _old_v1(registry)
    receipt, args = _native_source(registry,tmp_path)
    with pytest.raises(ValueError):
        register_equivalence(registry, **(args | {"expected_binding_sha256":"0"*64}))
    h = register_equivalence(registry, **args)["handle"]
    with pytest.raises(ValueError):
        register_equivalence(registry, **args)
    args2 = dict(draft_id=args["draft_id"],project_id=args["project_id"],search_sha256=receipt.search_sha256,
                 approved_scope_sha256=args["planning_session"].scope.approved_scope_sha256)
    with pytest.raises(ValueError):
        claim_equivalence(registry,h,**(args2 | {"search_sha256":receipt.development_sha256}))
    with pytest.raises(ValueError):
        registry.claimed_for_publication(args["project_id"])
    claim = claim_equivalence(registry,h,**args2)
    with pytest.raises(ValueError):
        claim_equivalence(registry,h,**args2)
    assert claim.verify_source() == receipt.receipt_sha256
    assert equivalence_authority_from_json(equivalence_authority_json(claim.authority)) == claim.authority
    with pytest.raises(ValueError, match="planning scope"):
        replace(claim.authority, original_max_calls=24)
    restarted = AssessmentHostRegistry(registry.path, registry.store_id, intake_ledger=intake, confirmation_ledger=c, final_ledger=f)
    assert verify_equivalence_claim(restarted,h,claim.claim_id,claim.authority_sha256) == claim.authority
    pub = equivalence_claimed_for_publication(restarted,args["project_id"])
    assert (pub.authority,pub.claim_id) == (claim.authority,claim.claim_id)
    # Later native v2/v3/v4 registrations in the same shared registry can
    # parse the new typed record without treating it as their own.
    _unrelated_v2(restarted)
    _unrelated_v3(restarted)
    aa, arga, _ = _archive(restarted,tmp_path)
    _claim(restarted,aa,register_archive(restarted,aa,**arga)["handle"])
    assert restarted.verify_claim(oldclaim.handle,oldclaim.claim_id,old.authority_sha256) == old
    assert f.state(oldfrozen).result_sha256 == oldoutcome
    assert equivalence_claimed_for_publication(restarted,args["project_id"]) == pub
    assert args["planning_session"].calls_consumed == 2


def test_spent_confirmation_after_registration_prevents_claim(tmp_path):
    from harness.model_lab.declarative_equivalence_registry import register_equivalence, claim_equivalence
    _, registry, intake, c, f = provision(tmp_path)
    receipt, args = _native_source(registry,tmp_path)
    h = register_equivalence(registry, **args)["handle"]
    frozen = FrozenEvaluation("synthetic:different", receipt.source.edition, (), receipt.search_sha256,
                              *[str(n)*64 for n in range(4)])
    c.reserve(frozen)
    with pytest.raises(ValueError, match="Prior evaluation"):
        claim_equivalence(registry,h,draft_id=args["draft_id"],project_id=args["project_id"],
            search_sha256=receipt.search_sha256,approved_scope_sha256=args["planning_session"].scope.approved_scope_sha256)


@pytest.mark.parametrize("which", ["registry_dev", "confirmation", "final"])
def test_postfetch_unknown_name_overlap_prevents_even_search_frame(tmp_path, which):
    from harness.model_lab.declarative_equivalence_registry import equivalence_search_release_guard
    _, registry, intake, c, f = provision(tmp_path)
    b, args = source_case()
    # Before source reading there is no evidence these different aliases overlap.
    data_pin = args["nested"].search_sha256
    if which == "registry_dev":
        v1 = _separate(intake, b.source)
        _legacy_registration(registry, v1, dev=data_pin)
    else:
        (c if which == "confirmation" else f).reserve(FrozenEvaluation("synthetic:unrelated",
            "synthetic:other-edition", (), data_pin, *[str(n)*64 for n in range(4)]))
    attempt = reserve_equivalence_source(registry, b)
    eq = intake.commit_equivalence(b, attempt, **args)
    with pytest.raises(ValueError, match="Prior"):
        with equivalence_search_release_guard(registry, eq):
            pytest.fail("No Search frame may be emitted")
    assert intake.state_equivalence(b).status == "committed"
    with pytest.raises(ValueError):
        reserve_equivalence_source(registry, b)
