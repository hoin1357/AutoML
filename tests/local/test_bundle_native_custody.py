"""Synthetic-only source identity, atomicity and cross-kind reuse barriers on fresh stores."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from harness._artifact_io import sha256
from harness.evaluator_reservation import FrozenEvaluation
from harness.source_intake_reservation import ApprovedSource
from harness.model_lab import declarative_bundle_actual_custody as c, declarative_bundle_actual_registry as r
from harness.model_lab.declarative_bundle_custody import bundle_normalization_sha256
from test_app_evaluator_process import provision
from test_equivalence_native_custody import _legacy_registration


def pin(label):
    return sha256(label.encode())


def invented(promised=None):
    s=ApprovedSource("synthetic:bundle","synthetic:edition",("synthetic:fact","synthetic:lookup"),
          "https://bundle.invalid/original",pin("dictionary"),bundle_normalization_sha256())
    roster=(c.BundleConstituent("fact.csv",("synthetic:fact",),None),
            c.BundleConstituent("lookup.csv",("synthetic:lookup",),promised))
    return c.BundleIntakeBinding(s,roster,(),*(pin(str(i)) for i in range(12)))


def separate(s, label):
    return replace(s,family="synthetic:"+label,aliases=(),locator="https://other.invalid/"+label)


def put_separate(ledger,s,raw):
    return ledger.commit(s,ledger.reserve(s),retrieved_locator=s.locator,raw_sha256=raw,normalized_sha256=raw,
                         custody_artifact_sha256=pin("other seal"))


def test_atomic_one_use_and_every_constituent_identity(tmp_path):
    _,reg,ledger,*_=provision(tmp_path)
    b=invented(pin("publisher attested lookup"))
    def raced(_):
        try: return r.reserve_bundle_source(reg,b)
        except ValueError: return None
    with ThreadPoolExecutor(2) as pool: ids=list(pool.map(raced,range(2)))
    assert sum(i is not None for i in ids)==1
    a=next(i for i in ids if i is not None)
    for old in (b.source, replace(separate(b.source,"other"),family=b.source.aliases[0]),
                replace(separate(b.source,"other"),family=b.source.aliases[1]),
                replace(separate(b.source,"other"),locator=b.source.locator)):
        with pytest.raises(ValueError): ledger.reserve(old)
    with pytest.raises(ValueError): put_separate(ledger,separate(b.source,"otherbytes"),next(iter(b.promised)))
    assert c.close_bundle(ledger,b,a).status=="closed_without_receipt"
    assert c.close_bundle(ledger,b,a).status=="closed_without_receipt"
    with pytest.raises(ValueError): r.reserve_bundle_source(reg,b)
    with pytest.raises(ValueError): c.observe_bundle_content(ledger,b,a,{pin("late")})


def test_member_conflict_does_not_restore_siblings_or_original(tmp_path):
    _,reg,ledger,*_=provision(tmp_path)
    b=invented(); previous=put_separate(ledger,separate(b.source,"past"),pin("lookup LF"))
    a=r.reserve_bundle_source(reg,b)
    c.observe_bundle_content(ledger,b,a,{pin("archive"),pin("fact")})
    with pytest.raises(ValueError,match="spent"):
        c.observe_bundle_content(ledger,b,a,{pin("fresh"),pin("lookup LF")})
    assert c.bundle_state(ledger,b).status=="closed_without_receipt"
    assert ledger.verify_receipt(previous)==previous.receipt_sha256
    for label in ("archive","fresh","fact"):
        with pytest.raises(ValueError): put_separate(ledger,separate(b.source,label),pin(label))


@pytest.mark.parametrize("place",("confirmation","final","registry","intake"))
def test_attested_member_checked_before_fetch_against_all_stores(tmp_path,place):
    _,reg,intake,conf,final=provision(tmp_path)
    digest=pin("published member checksum"); b=invented(digest)
    if place in {"confirmation","final"}:
        (conf if place=="confirmation" else final).reserve(FrozenEvaluation("synthetic:old","v",(),digest,
                *(pin("x"+str(i)) for i in range(4))))
    else:
        stored=put_separate(intake,separate(b.source,"prior"),digest if place=="intake" else pin("other"))
        if place=="registry": _legacy_registration(reg,stored,dev=digest)
    with pytest.raises(ValueError): r.reserve_bundle_source(reg,b)
    assert c.bundle_state(intake,b).status=="unattempted"


def test_known_individual_member_locator_and_edition_identity(tmp_path):
    _,reg,intake,*_=provision(tmp_path)
    original=invented()
    # Locator in an explicitly reviewed alias (only), matched against the
    # older standalone source's exact HTTPS locator, before any retrieval.
    link="https://old.invalid/ref"
    s=replace(original.source,aliases=(*original.source.aliases,link))
    member=replace(original.constituents[1],aliases=tuple(sorted(("synthetic:lookup",link))))
    b=replace(original,source=s,constituents=(original.constituents[0],member))
    put_separate(intake,replace(separate(s,"old"),locator=link),pin("past"))
    with pytest.raises(ValueError): r.reserve_bundle_source(reg,b)


@pytest.fixture(scope="module")
def materialized(tmp_path_factory):
    from test_dot_bundle_native_transport import arrange,probe_for
    from test_declarative_bundle_actual_materialize import dataset,zipped
    from harness.model_lab.declarative_bundle_actual_materialize import materialize_bundle_exact
    mail=tmp_path_factory.mktemp("bundle-planning")/"mail"
    relay,args,replies=arrange(mail)
    with probe_for(mail,replies): proof=relay.run_planning()
    member_aliases={"facts.csv":("synthetic:fact",),"reference/areas.csv":("synthetic:ref",)}
    b=c.BundleIntakeBinding.from_planning(args["source"],proof,member_aliases=member_aliases)
    observed=[]
    result=materialize_bundle_exact(zipped(dataset()),binding=proof,expected_binding_sha256=proof.binding_sha256,
                                    observe=lambda ids:observed.append(ids))
    commit=dict(retrieved_locator=b.source.locator,raw_sha256=result.archive_sha256,normalized_sha256=result.join.output_sha256,
                custody_artifact_sha256=pin("invented sealed artifact"),outer=result.outer.derivation,nested=result.nested.receipt,
                join=result.join,members=result.members,population_lf_sha256=result.population_lf_sha256,
                prediction_contract_sha256=result.prediction_contract.contract_sha256)
    return relay,proof,b,commit,observed


def register_args(materialized,receipt):
    relay,proof,*_=materialized
    return dict(draft_id="6"*32,project_id="6"*32,receipt=receipt,planning_session=relay,expected_binding_sha256=proof.binding_sha256)


def commit(reg,data):
    relay,proof,b,args,observed=data
    a=r.reserve_bundle_source(reg,b)
    for ids in observed: c.observe_bundle_content(reg._intake,b,a,ids)
    return c.commit_bundle(reg._intake,b,a,**args)


def test_receipt_binds_every_committed_body_and_true_lookup_lineage(tmp_path,materialized):
    _,reg,intake,*_=provision(tmp_path)
    relay,proof,b,args,observed=materialized
    receipt=commit(reg,materialized)
    assert c.verify_bundle_receipt(intake,receipt)==receipt.receipt_sha256
    assert receipt.content_digests==set.union(*observed)
    assert c.bundle_source_receipt_from_json(c.bundle_source_receipt_json(receipt))==receipt
    # An opaque metadata pin is not a substitute for a validated join receipt
    # or a live transport, and cannot be passed into the separated route.
    with pytest.raises(ValueError): c.bundle_source_receipt_from_json(c.bundle_source_receipt_json(receipt)+b" ")
    with pytest.raises(ValueError): intake.verify_receipt(receipt)
    with pytest.raises(ValueError): intake.verify_equivalence_receipt(receipt)
    with pytest.raises(ValueError): c.verify_bundle_receipt(intake,replace(receipt,prediction_contract_sha256=pin("swapped contract")))
    with pytest.raises(ValueError): c.verify_bundle_planning_lineage(replace(receipt,prediction_contract_sha256=pin("other")),b.source,proof)
    with pytest.raises(ValueError): replace(receipt, members=receipt.members[::-1])
    with pytest.raises(ValueError): replace(receipt, nested=replace(receipt.nested,development_sha256=pin("another population")))
    with pytest.raises(ValueError): c.close_bundle(intake,b,receipt.attempt_id)
    assert c.commit_bundle(intake,b,receipt.attempt_id,**args)==receipt
    for i,digest in enumerate(sorted(receipt.content_digests)):
        with pytest.raises(ValueError): put_separate(intake,separate(b.source,"separate"+str(i)),digest)


@pytest.mark.parametrize("place",("confirmation","final","registry"))
@pytest.mark.parametrize("field",("member_raw","member_lf","member_canonical","joined","dev","search","confirm","holdout","archive",
                                  "joined_lf","dev_lf","search_lf","confirm_lf","holdout_lf"))
def test_unknown_body_overlap_blocks_search_frame_before_emission(tmp_path,materialized,place,field):
    _,reg,intake,conf,final=provision(tmp_path)
    _,_,b,params,_=materialized
    m,o,n=params["members"][1],params["outer"],params["nested"]
    digest=dict(**dict(zip(("joined_lf","dev_lf","search_lf","confirm_lf","holdout_lf"),params["population_lf_sha256"],strict=True)),
                member_raw=m.raw_sha256,member_lf=m.normalized_lf_sha256,member_canonical=m.normalized_sha256,
                joined=params["normalized_sha256"],dev=o.development_sha256,search=n.search_sha256,
                confirm=n.confirmation_sha256,holdout=o.holdout_sha256,archive=params["raw_sha256"])[field]
    if place=="registry":
        other=put_separate(intake,separate(b.source,"other"),pin("prior other"))
        _legacy_registration(reg,other,dev=digest)
    else:
        (conf if place=="confirmation" else final).reserve(FrozenEvaluation("synthetic:old","v",(),digest,
                *(pin("x"+str(i)) for i in range(4))))
    receipt=commit(reg,materialized)
    with pytest.raises(ValueError,match="Prior"):
        with r.bundle_search_release_guard(reg,receipt):
            pytest.fail("A Search byte cannot be transferred")
    with pytest.raises(ValueError): r.register_bundle(reg,**register_args(materialized,receipt))
    assert c.bundle_state(intake,b).status=="committed"  # no fresh reservation, no refetch


def test_atomic_claim_and_readonly_restart_not_cross_kind_authority(tmp_path,materialized):
    from harness.assessment_host import AssessmentHostRegistry
    from harness.model_lab.declarative_archive_contracts import register_archive
    from test_declarative_archive_contracts import _old_v1,_unrelated_v2,_unrelated_v3,_archive,_claim
    from test_equivalence_native_custody import _native_source
    from harness.model_lab.declarative_equivalence_registry import register_equivalence
    _,reg,intake,conf,final=provision(tmp_path)
    old,oldclaim,oldfrozen,oldoutcome=_old_v1(reg)
    receipt=commit(reg,materialized)
    with r.bundle_search_release_guard(reg,receipt) as pin: assert pin==receipt.receipt_sha256
    args=register_args(materialized,receipt)
    h=r.register_bundle(reg,**args)["handle"]
    with pytest.raises(ValueError): r.register_bundle(reg,**args)
    kw=dict(draft_id=args["draft_id"],project_id=args["project_id"],search_sha256=receipt.search_sha256,
            approved_scope_sha256=materialized[0].scope.approved_scope_sha256)
    with pytest.raises(ValueError): r.claim_bundle(reg,h,**(kw|{"search_sha256":receipt.development_sha256}))
    def race(_):
        try: return r.claim_bundle(reg,h,**kw)
        except ValueError: return None
    with ThreadPoolExecutor(2) as pool: claims=list(pool.map(race,range(2)))
    assert sum(v is not None for v in claims)==1
    claim=next(v for v in claims if v is not None)
    reopened=AssessmentHostRegistry(reg.path,reg.store_id,intake_ledger=intake,confirmation_ledger=conf,final_ledger=final)
    assert r.verify_bundle_claim(reopened,h,claim.claim_id,claim.authority_sha256)==claim.authority
    assert r.bundle_claimed_for_publication(reopened,args["project_id"]).authority==claim.authority
    assert claim.verify_source()==receipt.receipt_sha256
    with pytest.raises(ValueError): reopened.claimed_for_publication(args["project_id"])
    with pytest.raises(ValueError): r.claim_bundle(reopened,h,**kw)
    # Existing publication verifies on the original endpoint. Other source
    # kinds can scan this row for overlap but cannot dispatch it to a judge.
    assert reopened.verify_claim(oldclaim.handle,oldclaim.claim_id,old.authority_sha256)==old
    assert final.state(oldfrozen).result_sha256==oldoutcome
    _unrelated_v2(reopened); _unrelated_v3(reopened)
    aa,arch_args,_=_archive(reopened,tmp_path)
    _claim(reopened,aa,register_archive(reopened,aa,**arch_args)["handle"])
    eq,eq_args=_native_source(reopened,tmp_path)
    register_equivalence(reopened,**eq_args)
    # Inverse direction: older v1 host sees a native-only lookup alias.
    other=put_separate(intake,separate(receipt.source,"different"),sha256(b"v1 other"))
    with pytest.raises(ValueError): _legacy_registration(reopened,other,dev=receipt.members[1].normalized_lf_sha256)
