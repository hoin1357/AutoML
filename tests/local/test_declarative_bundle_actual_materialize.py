"""Stage 15: invented multi-table records, tmp mailbox, no network, data, store or scoring authority."""
import csv
from dataclasses import replace
import hashlib
import io
import pickle
import zipfile

import pytest

from harness.model_lab import declarative_bundle_actual_materialize as m


FACT, REF = "facts.csv", "reference/areas.csv"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def table(rows, *, newline="\r\n"):
    f = io.StringIO(newline="")
    w = csv.writer(f, lineterminator=newline)
    w.writerows(rows)
    return f.getvalue().encode()


def rows(raw):
    return list(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True))


def zipped(items):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_STORED) as z:
        for name, raw in items.items():
            z.writestr(name, raw)
    return b.getvalue()


def dataset():
    # Different fact keys AND conflicting labels can deliberately have
    # identical predictor tuples. Output keeps all 280 and lets no such pair
    # cross Search/Confirmation/Final or any Search train/validation fold.
    fact_rows = [["unit", "area_code", "weather", "yield_value"]]
    lookup_rows = [["code", "height", "note"]]
    for i in range(140):
        for j, tag in enumerate(("A", "B")):
            lookup_rows.append([f"{tag}{i:03}", str(i//7), 'literal,"a\r\nb"'])
            fact_rows.append([f"u{i}-{tag}", f"{tag}{i:03}", str(i%7), str(2*i+j)])
    return {FACT: b"\xef\xbb\xbf"+table(fact_rows, newline="\n"), REF: table(lookup_rows)}


def binding_for(path, **new_step):
    # Real parser/relay semantics; these are TEST ROLE SETTLEMENTS ONLY.
    from test_dot_bundle_native_transport import arrange
    from test_dot_equivalence_transport import MailboxProbe
    relay, _, plans = arrange(path)
    plans["join"]["plan"]["joins"][0].update(new_step)
    probe = MailboxProbe(path, plans["outer"], plans["inner"])
    probe.plans["join"] = plans["join"]
    with probe:
        return relay.run_planning()


@pytest.fixture(scope="module")
def lock(tmp_path_factory):
    return binding_for(tmp_path_factory.mktemp("bundle")/"mail")


@pytest.fixture(scope="module")
def run(lock):
    members = dataset()
    z = zipped(members)
    observed = []
    p = m.materialize_bundle_exact(z, binding=lock, expected_binding_sha256=lock.binding_sha256,
                                  observe=lambda h: observed.append(h.copy()))
    return z, members, p, observed


def test_every_raw_canonical_and_projection_binding(lock, run):
    archive, members, p, observed = run
    assert p.archive_sha256 == sha(archive) and observed[0] == {sha(archive)}
    assert observed[1] == set(map(sha, members.values()))
    assert set.union(*observed) == p.content_sha256
    for ident in p.members:
        raw = members[ident.member]
        assert ident.raw_sha256 == sha(raw) and ident.normalized_sha256 == sha(table(rows(raw)))
        # CRLF inside the quoted lookup note is part of its value, not a record delimiter.
        assert ident.normalized_lf_sha256 == sha(table(rows(raw), newline="\n"))
    assert p.join.fact_rows == p.join.steps[0].matched == 280
    assert p.join.steps[0].unmatched == 0
    assert p.join.output_sha256 == sha(p.joined_csv) == p.outer.derivation.full_normalized_sha256
    assert p.prediction_contract == m.prediction_contract_for(lock, expected_binding_sha256=lock.binding_sha256,
        members=p.members, archive_sha256=p.archive_sha256)
    assert set(p.prediction_contract.origins) == {("weather", FACT, "weather"), ("area_height", REF, "height")}
    assert p.prediction_contract.fact_header == ("unit", "area_code", "weather")
    with pytest.raises(TypeError):
        pickle.dumps(p)


def test_complete_tuple_disjoint_not_fact_key_grouping_no_loss_or_reordering(run):
    _, members, p, _ = run
    source_order = {row[0]: i for i, row in enumerate(rows(members[FACT])[1:])}
    populations = tuple(rows(x) for x in (p.nested.search_view.search_csv, p.nested.confirmation_csv, p.outer.holdout_csv))
    def units(data):
        return {(r[2], r[4]) for r in data}
    records = [r for pop in populations for r in pop[1:]]
    assert len(records) == len(set(r[0] for r in records)) == p.join.fact_rows == len(source_order)
    for pop in populations:
        assert pop[0] == ["unit", "area_code", "weather", "yield_value", "area_height", "area_note"]
        assert [source_order[r[0]] for r in pop[1:]] == sorted(source_order[r[0]] for r in pop[1:])
        for unit, code, weather, label, height, note in pop[1:]:
            i = int(code[1:])
            assert weather == str(i%7) and height == str(i//7) and label == str(2*i + (code[0] == "B"))
            assert note == 'literal,"a\r\nb"'
    us, uc, uf = map(lambda pop: units(pop[1:]), populations)
    assert not (us & uc or us & uf or uc & uf)
    assert len(us|uc|uf) == p.outer.derivation.full_units == 140
    s = populations[0][1:]
    for fold in p.nested.search_view.folds:
        assert not (units([s[i] for i in fold.train_indices]) & units([s[i] for i in fold.validation_indices]))
        assert set(fold.train_indices) | set(fold.validation_indices) == set(range(len(s)))


def test_new_unlabeled_bundle_independent_flat_oracle_reordered_and_subset(lock, run):
    _, members, p, _ = run
    fresh = b"unit,area_code,weather\nnew1,B007,003.0\nnew2,A000,-1\nnew3,A000,3\n"
    bundle = zipped({REF:members[REF], FACT:fresh})
    kwargs = dict(binding=lock, expected_binding_sha256=lock.binding_sha256, prediction_contract=p.prediction_contract,
                  expected_contract_sha256=p.prediction_contract.contract_sha256)
    assert m.predict_bundle_features(bundle, **kwargs, feature_cols=["area_height","weather"]) == \
           b"area_height,weather\r\n1,003.0\r\n0,-1\r\n0,3\r\n"
    assert m.predict_bundle_features(bundle, **kwargs, feature_cols=["weather"]) == \
           b"weather\r\n003.0\r\n-1\r\n3\r\n"


@pytest.mark.parametrize("bad", ["archive", "training_fact", "target", "header_order", "omit", "extra",
                                 "unmatched", "blank", "lookup_edition", "lookup_format",
                                 "not_projectable", "unverified_pin", "contract_drift", "role_pin"])
def test_targetless_fail_closed_without_fallback(lock, run, bad):
    archive, members, p, _ = run
    fresh = {FACT:b"unit,area_code,weather\nn,A000,3\n", REF:members[REF]}
    pc = p.prediction_contract
    kw = dict(binding=lock, expected_binding_sha256=lock.binding_sha256, prediction_contract=pc,
              expected_contract_sha256=pc.contract_sha256, feature_cols=["area_height","weather"])
    if bad == "target": fresh[FACT] = b"unit,area_code,weather,yield_value\nn,A000,3,99\n"
    if bad == "training_fact": fresh[FACT] = members[FACT]
    if bad == "header_order": fresh[FACT] = b"weather,unit,area_code\n3,n,A000\n"
    if bad == "omit": del fresh[REF]
    if bad == "extra": fresh["other.csv"] = b"code,height\nA000,9\n"
    if bad == "unmatched": fresh[FACT] = fresh[FACT].replace(b"A000",b"A0")
    if bad == "blank": fresh[FACT] = fresh[FACT].replace(b"A000",b" ")
    if bad == "lookup_edition": fresh[REF] = fresh[REF].replace(b"A000,0",b"A000,9")
    if bad == "lookup_format": fresh[REF] = b"\xef\xbb\xbf"+fresh[REF]
    if bad == "not_projectable": kw["feature_cols"] = ["area_note"]
    if bad == "unverified_pin": kw["expected_contract_sha256"] = "a"*64
    if bad == "contract_drift": kw["prediction_contract"] = replace(pc, source_edition_sha256="e"*64)
    if bad == "role_pin": kw["expected_binding_sha256"] = "f"*64
    with pytest.raises(m.BundleExactRejected, match="bundle_target_free_prediction"):
        m.predict_bundle_features(archive if bad=="archive" else zipped(fresh), **kw)


def test_rejected_join_records_provenance_before_failure(lock):
    members = dataset()
    members[REF] += members[REF].split(b"\r\n", 1)[1]  # repeat exact keys in a parseable lookup
    observed = []
    with pytest.raises(m.BundleExactRejected) as exc:
        m.materialize_bundle_exact(zipped(members), binding=lock, expected_binding_sha256=lock.binding_sha256,
                                   observe=lambda digests: observed.append(digests))
    assert "A000" not in str(exc.value)
    assert {sha(raw) for raw in members.values()} <= set.union(*observed)
    assert sha(table(rows(members[REF]))) in set.union(*observed)


def test_keep_retains_new_rows_and_one_to_one_is_enforced_on_prediction(tmp_path):
    lock = binding_for(tmp_path/"mail", unmatched="keep", cardinality="1:1")
    members = dataset()
    # One unmapped fact row; all keys remain distinct, so 1:1 can be satisfied.
    members[FACT] += b"u_missing,absent,710,712\n"
    p = m.materialize_bundle_exact(zipped(members), binding=lock, expected_binding_sha256=lock.binding_sha256)
    assert p.join.steps[0].matched == 280 and p.join.steps[0].unmatched == 1
    assert rows(p.joined_csv)[-1] == ["u_missing","absent","710","712","",""]
    kw = dict(binding=lock, expected_binding_sha256=lock.binding_sha256, prediction_contract=p.prediction_contract,
              expected_contract_sha256=p.prediction_contract.contract_sha256, feature_cols=["weather","area_height"])
    new = b"unit,area_code,weather\nnew,absent,8\nnewer,A000,9\n"
    assert rows(m.predict_bundle_features(zipped({FACT:new, REF:members[REF]}), **kw)) == \
           [["weather","area_height"],["8",""],["9","0"]]
    with pytest.raises(m.BundleExactRejected):
        m.predict_bundle_features(zipped({FACT:new+b"again,A000,10\n", REF:members[REF]}), **kw)


def test_too_few_units_is_not_silently_reseeded_or_reverted_to_row_split(lock):
    members = dataset()
    # Every observation has the same selected predictor tuple.
    members[FACT] = b"unit,area_code,weather,yield_value\n"+b"".join(f"{i},A000,1,{i}\n".encode() for i in range(90))
    with pytest.raises(m.BundleExactRejected):
        m.materialize_bundle_exact(zipped(members), binding=lock, expected_binding_sha256=lock.binding_sha256)


def test_two_lookups_reversed_and_secondary_outcome_removed(tmp_path):
    """Role order != publisher roster; projection order != input/header order."""
    from copy import deepcopy
    from harness.broker import dot_bundle_native_transport as native
    from harness.contracts.common import canonical_sha256
    from harness.model_lab.declarative_bundle_native_metadata import project_bundle_origins
    from harness.model_lab.declarative_bundle_plan import BundleJoinPlan
    from test_dot_bundle_native_transport import arrange, probe_for

    path = tmp_path/"mail"
    _, args, plans = arrange(tmp_path/"other")
    md = args["metadata"].model_dump(mode="json")
    d = md["publisher"]
    d["fact"]["descriptor"]["columns"].insert(0, dict(name="other_outcome", role="outcome",data_type="number",unit=None))
    alternate = deepcopy(d["lookups"][0])
    second = alternate["member"] = "reference/roughness.csv"
    alternate["columns"] = [alternate["columns"][0], dict(name="index",role="input",data_type="number",unit=None)]
    alternate["eligible_attributes"] = ["index"]
    alternate["static_evidence_sha256"] = "3"*64
    d["lookups"].append(alternate)
    md["numeric_origins"].append({"member":second,"column":"index"})
    meta = native.BundleNativeMetadata.model_validate(md)
    source = replace(args["source"], descriptor_sha256=meta.publisher.descriptor_sha256,
                     aliases=("synthetic:fact","synthetic:ref","synthetic:roughness"))
    scope = replace(args["scope"],source_binding_sha256=source.binding_sha256,descriptor_sha256=meta.descriptor_sha256)
    args.update(source=source,scope=scope,expected_planning_sha256=scope.planning_sha256,metadata=meta)
    join = plans["join"]["plan"]
    join["joins"].insert(0,dict(lookup_member=second,fact_key="area_code",lookup_key="code",
                                 cardinality="N:1",unmatched="reject",
                                 outputs=[dict(column="index",alias="roughness",role="input")]))
    _, _, flat = project_bundle_origins(meta,BundleJoinPlan.model_validate(join),source.binding_sha256)
    outer = plans["outer"]["plan"]
    outer.update(descriptor_sha256=flat.descriptor_sha256,tuple_cols=["roughness","weather","area_height"])
    plans["inner"]["plan"]["outer_plan_sha256"] = canonical_sha256(outer)
    relay = native.DotBundleNativeTransport(path, **args)
    with probe_for(path,plans):
        b = relay.run_planning()
    members = dataset()
    rrows = rows(members[REF])
    members[second] = table([["code","index"]]+[[r[0],str(99+int(r[1]))] for r in rrows[1:]])
    frows = rows(members[FACT])
    members[FACT] = table([["other_outcome", *frows[0]]]+[["777",*r] for r in frows[1:]])
    p = m.materialize_bundle_exact(zipped(members),binding=b,expected_binding_sha256=b.binding_sha256)
    assert [mi.member for mi in p.members] == [FACT,second,REF]
    pc = p.prediction_contract
    assert [pair[0] for pair in pc.member_digests] == [FACT,second,REF]
    assert pc.fact_header == ("unit","area_code","weather")
    assert pc.origins == (("roughness",second,"index"),("weather",FACT,"weather"),("area_height",REF,"height"))
    header = rows(p.joined_csv)[0]
    assert header == ["other_outcome","unit","area_code","weather","yield_value","roughness","area_height","area_note"]
    kw = dict(binding=b,expected_binding_sha256=b.binding_sha256,prediction_contract=pc,expected_contract_sha256=pc.contract_sha256,
              feature_cols=["weather","area_height","roughness"])
    new = b"unit,area_code,weather\nnew,B007,44.01\n"
    assert rows(m.predict_bundle_features(zipped(members|{FACT:new}),**kw)) == \
           [["weather","area_height","roughness"],["44.01","1","100"]]
    with pytest.raises(m.BundleExactRejected):
        m.predict_bundle_features(zipped(members|{FACT:b"other_outcome,unit,area_code,weather\n777,new,B007,44.01\n"}),**kw)


def test_lf_content_aliases_for_all_five_populations_retain_literal_multiline_fields(run):
    _, _, p, batches = run
    blobs = (p.joined_csv, p.outer.development_csv, p.nested.search_view.search_csv, p.nested.confirmation_csv,
             p.outer.holdout_csv)
    # Compute an independent oracle by writing rows individually, replacing
    # ONLY the terminal sequence produced for each logical record.
    expected = tuple(sha(b"".join(table([r])[:-2]+b"\n" for r in rows(blob))) for blob in blobs)
    assert p.population_lf_sha256 == expected and set(expected) <= p.content_sha256
    assert all(sha(blob.replace(b"\r\n",b"\n")) != pin for blob, pin in zip(blobs, expected, strict=True))
    def stage(h):
        return next(i for i, ids in enumerate(batches) if h in ids)
    o, n = p.outer.derivation, p.nested.receipt
    assert stage(p.join.output_sha256) < stage(expected[0]) < stage(o.development_sha256)
    assert max(stage(expected[1]),stage(expected[-1])) < stage(n.search_sha256)
    assert all(stage(raw) <= stage(norm) for raw,norm in zip(map(sha,blobs),expected,strict=True))
