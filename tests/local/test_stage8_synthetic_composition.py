"""Independent Stage 8 contract composition, using invented documents and bytes only.

Nothing here contacts a provider, starts a Studio mailbox, or authorizes scoring.
Only the test oracle has access to every invented canary; production roles must not.
"""
import csv
import hashlib
import io
import json
import warnings
import zipfile

import pytest

from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from harness.model_lab import declarative_bundle_join as pure
from harness.model_lab import declarative_bundle_zip as envelope
from harness.model_lab.declarative_combined_plan import verify_combined_admission_evidence
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
from test_declarative_bundle_join import fixture as legacy_join_fixture
from test_declarative_combined_evidence import _relay_packet as outer_packet
from test_declarative_combined_plan import propose as outer_response

pytestmark = pytest.mark.local_contract
FACT, LOOKUP = "obs.csv", "reference/catalog.csv"
GOAL = "Compare same-observation outcomes using documented static reference information."
MODEL, EFFORT = "gpt-6.2-astra", "ultra"


def h(raw):
    return hashlib.sha256(raw).hexdigest()


def csv_bytes(rows):
    out = io.StringIO(newline="")
    csv.writer(out, lineterminator="\r\n").writerows(rows)
    return out.getvalue().encode()


def read_rows(raw):
    return list(csv.reader(io.StringIO(raw.decode(), newline=""), strict=True))


def column(name, role, dtype):
    return {"name": name, "role": role, "data_type": dtype, "unit": None}


def documents():
    fact_descriptor = {"schema_version": "combined-publisher-descriptor.v2", "table_id": "input",
        "columns": [column("obs_id", "key", "text"), column("site", "group", "text"),
                    column("measured", "input", "number"), column("result", "outcome", "number")],
        "documented_grain_keys": [["obs_id"]], "documented_group_keys": [["site"]],
        "observation_description": "Each row records one invented observation at a known site.",
        "documented_independence_basis": {"kind": "group_dependence_documented",
            "description": "Repeated observations from the same site must stay together."}}
    descriptor = {"schema_version": "bundle-publisher-descriptor.v1",
        "source_edition_sha256": h(b"invented edition evidence"),
        "fact": {"member": FACT, "publisher_sha256": None, "descriptor": fact_descriptor},
        "lookups": [{"member": LOOKUP, "publisher_sha256": None, "kind": "static_exogenous_immutable",
            "columns": [column("site_code", "key", "text"), column("elevation", "input", "number"),
                        column("reference_note", "metadata", "text")],
            "static_evidence_sha256": h(b"invented documentary evidence for immutable lookup"),
            "static_evidence_description": "Surveyed site elevation was fixed before all observations.",
            "permitted_pairs": [{"fact_key": "site", "lookup_key": "site_code"}],
            "eligible_attributes": ["elevation"]}]}
    plan = {"schema_version": "bundle-join-plan.v1", "fact_member": FACT, "target_col": "result",
        "joins": [{"lookup_member": LOOKUP, "fact_key": "site", "lookup_key": "site_code",
                   "cardinality": "N:1", "unmatched": "reject",
                   "outputs": [{"column": "elevation", "alias": "site_height", "role": "input"}]}]}
    return descriptor, plan


def members(*, omit=None, reverse=False):
    # "01" is intentionally distinct from "1", and no role sees these keys when planning.
    keys = ["01", "1", *[f"zone_{i:02d}" for i in range(2, 20)]]
    fact = [["obs_id", "site", "measured", "result"],
            *[[f"OBS_CANARY_{i:04d}", keys[i % 20], str(i * 3 % 13), str(i * 2 + 7)]
              for i in range(120)]]
    lookup = [[k, str(i + 100), "LOOKUP_ONLY_MARKER"] for i, k in enumerate(keys) if k != omit]
    if reverse:
        lookup.reverse()
    return {FACT: csv_bytes(fact), LOOKUP: csv_bytes([["site_code", "elevation", "reference_note"], *lookup])}


def archive(entries):
    # Stable bytes independently of order/clock; no extraction to OS paths.
    out = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(out, "w") as stream:
        warnings.simplefilter("ignore", UserWarning)
        for name, value in entries:
            info = zipfile.ZipInfo(name, date_time=(2000, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            stream.writestr(info, value)
    return out.getvalue()


def legacy_source():
    a, p, m = legacy_join_fixture()
    return pure.apply_bundle_join(a, p, m, expected_join_sha256=pure.validate_bundle_join(a, p))


def test_legacy_pure_join_and_native_outer_wire_remain_separate_exact_contracts():
    # Golden v1 bytes and receipt from the pre-bundle checkout's invented test case.
    old = legacy_source()
    assert old.csv_bytes == (b"id,zone,dept,target,region_name\r\n001,k,A,0,north\r\n"
                             b"1,j,B,1,south\r\n001,j,A,2,south\r\n")
    assert old.receipt.receipt_sha256 == "eabac4bb1af6bcf5da501a47f78521588be33cca28b537e405bf77facd287b33"
    packet = outer_packet()
    req = json.loads(packet["request_json"])
    assert req["relay_scope"] == "combined_source_planning_only"
    assert not any(k.startswith("bundle") for k in req)
    evidence = verify_combined_admission_evidence(**packet)
    assert evidence.receipt["schema_version"] == "combined-admission-role-evidence.v1"
    assert evidence.receipt["provider_verified"] is False
    assert evidence.receipt["plan_sha256"] == "8bf9bc923d6f8d26f2f40ba9ae602c3f98975fd3bc33847c930eb5c680080a93"


def exact_join(descriptor, plan, body):
    from harness.model_lab import declarative_bundle_plan as meta
    prepared = meta.prepare_bundle_join(descriptor, plan)
    x = envelope.extract_bundle_zip(body, fact_member=FACT, lookup_members=(LOOKUP,))
    assert x.archive_sha256 == h(body)
    assert x.member_sha256 == {name: h(value) for name, value in x.members.items()}
    a, p, pin = meta.bind_bundle_members(descriptor, plan, x.member_sha256,
                                         expected_prebody_sha256=prepared.prebody_sha256)
    return prepared, pure.apply_bundle_join(a, p, x.members, expected_join_sha256=pin)


def test_member_order_is_not_row_lineage_and_equal_output_does_not_erase_origin():
    descriptor, plan = documents()
    m = members()
    ordered = archive(m.items())
    reordered = archive(reversed(m.items()))
    assert ordered != reordered
    prepared, before = exact_join(descriptor, plan, ordered)
    _, again = exact_join(descriptor, plan, reordered)
    _, changed_lookup = exact_join(descriptor, plan, archive(members(reverse=True).items()))
    assert before.csv_bytes == again.csv_bytes == changed_lookup.csv_bytes
    assert before.receipt == again.receipt
    assert before.receipt.receipt_sha256 != changed_lookup.receipt.receipt_sha256
    assert before.receipt.lineage_sha256 != changed_lookup.receipt.lineage_sha256
    assert [c.name for c in prepared.derived_descriptor.columns] == read_rows(before.csv_bytes)[0]
    assert b"LOOKUP_ONLY_MARKER" not in before.csv_bytes
    expected = [[*row, str(100 + i % 20)] for i, row in enumerate(read_rows(m[FACT])[1:])]
    assert read_rows(before.csv_bytes)[1:] == expected
    ordinals = b"".join(i.to_bytes(8, "big") for n in range(120) for i in (n + 1, 1 + n % 20))
    assert before.receipt.lineage_sha256 == h(b"bundle-join-lineage.v1\0" +
                                              bytes.fromhex(before.receipt.join_sha256) + ordinals)


def test_approved_keep_missing_materializes_only_explicit_alias_without_imputing():
    descriptor, plan = documents()
    m = members(omit="1")
    with pytest.raises(pure.BundleJoinError, match="^unmatched_fact_key$"):
        exact_join(descriptor, plan, archive(m.items()))
    plan["joins"][0]["unmatched"] = "keep"
    _, joined = exact_join(descriptor, plan, archive(m.items()))
    rows = read_rows(joined.csv_bytes)
    assert len(rows) == 121
    assert rows[1][-1] == "100" and rows[2][-1] == ""
    assert (joined.receipt.steps[0].matched, joined.receipt.steps[0].unmatched) == (114, 6)
    assert all((r[-1] == "") == (r[1] == "1") for r in rows[1:])


def bound_case(*, label="batch", descriptor=None, plan=None, alias_map=None):
    from harness.model_lab import declarative_bundle_bridge as bridge
    from harness.model_lab import declarative_bundle_plan as meta
    from harness.model_lab import declarative_bundle_custody as custody
    from harness.studio import assessment_scope_sha256
    default_descriptor, default_plan = documents()
    dd = meta.BundlePublisherDescriptor.model_validate(default_descriptor if descriptor is None else descriptor)
    plan = default_plan if plan is None else plan
    aliases = alias_map or {FACT: (f"synthetic:{label}:observations",), LOOKUP: (f"synthetic:{label}:sites",)}
    source = ApprovedSource(f"synthetic:{label}:archive", "synthetic:edition", tuple(a for group in aliases.values() for a in group),
        f"https://example.invalid/{label}.zip", dd.descriptor_sha256, custody.bundle_normalization_sha256())
    scope = bridge.BundlePlanningScope(source.binding_sha256, dd.descriptor_sha256, canonical_sha256(GOAL),
        assessment_scope_sha256(GOAL, "team"), MODEL, EFFORT, 12, 90, 16384)
    join_context = meta.build_bundle_admission_role_context(descriptor=dd, accepted_goal=GOAL)
    req = meta.build_bundle_relay_request(join_context, request_id="b" * 32,
        planning_authority_sha256=scope.planning_sha256, model=MODEL, effort=EFFORT)
    raw_response = json.dumps({"action": "propose", "plan": plan, "reason": "Use this explicit static join."})
    resp = {"request_id": req["request_id"], "request_sha256": req["request_sha256"], "raw_response": raw_response}
    diag = meta.build_bundle_relay_diagnostic(req, raw_response)
    join = bridge.RelayWire(json_bytes(req), json_bytes(resp), json_bytes(diag))
    args = dict(scope=scope, expected_planning_sha256=scope.planning_sha256, source=source, descriptor=dd,
                accepted_goal=GOAL, research_mode="team", join_wire=join)
    request2 = bridge.prepare_bundle_outer_request(**args)
    output2 = outer_response(target_col="result", grain_columns=["obs_id"], row_grain_table=None,
                             strategy="group_hash", group_cols=["site"], fraction_numerator=1,
                             fraction_denominator=5, seed=817)
    outer = outer_packet(descriptor_doc=request2.derived_descriptor, accepted_goal=GOAL,
                         raw_response=json.dumps(output2), authority=request2.planning_sha256)
    outer_wire = bridge.RelayWire(outer["request_json"], outer["response_json"], outer["diagnostic_json"])
    binding = bridge.bind_bundle_outer_plan(**args, outer_wire=outer_wire)
    lock = custody.prepare_bundle_custody(source=source, binding=binding, expected_binding_sha256=binding.binding_sha256,
                                         member_aliases=aliases)
    return lock


def private_store(tmp_path):
    directory = tmp_path / "invented-evaluator"
    directory.mkdir(mode=0o700)
    return SourceIntakeLedger.initialize(directory/"intake.db"), directory


def state_from_disk(ledger, source):
    # Independent read-only oracle inside the synthetic evaluator's temp directory.
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(ledger.path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT status FROM intakes WHERE family=?", (source.family,)).fetchone()
        return None if row is None else row[0]


def do_acquire(lock, ledger, destination, supplier, **overrides):
    from harness.model_lab.declarative_bundle_custody import acquire_synthetic_bundle
    return acquire_synthetic_bundle(**(dict(custody=lock, expected_custody_sha256=lock.custody_sha256,
        intake_ledger=ledger, pinned_store_id=ledger.store_id, evaluator_key=b"x"*32, sealed_path=destination,
        read_fixture=supplier) | overrides))


def checked_inner_recipe(lock, dev_sha, rows, held_sha):
    """Compile the explicit inner contract and validate it against both outer wires."""
    from harness.model_lab.declarative_bundle_bridge import validate_bundle_inner_recipe
    from harness.model_lab.design_package import (
        build_design_package, build_execution_contract, execution_contract_to_referee_recipe,
    )
    from harness.service_ontology.catalog import ServiceOntology
    feature_names = ["site_height", "measured"]
    columns = lock.binding.derived_descriptor.columns
    props = [dict(name=c.name, data_type=c.data_type, meaning="Invented field.",
                  role=("metadata" if c.role == "group" else c.role), sources=[dict(table_id="input",column=c.name)],
                  availability="after_outcome" if c.role == "outcome" else "static") for c in columns]
    ontology = ServiceOntology.model_validate(dict(service_id="synthetic-bundle", service_name="Invented bundle",
        scope="Respond within the invented observation.",
        inventory=[dict(table_id="input",source_url="urn:invented",asset="derived.csv",table="input",
                        status="profiled",grain="observation",rows=rows,sha256=dev_sha,
                        columns=[dict(name=c.name, data_type=c.data_type, meaning="Invented field.") for c in columns])],
        entities=[dict(entity_id="observations",description="Invented observations",grain="one observation",
                       status="materialized",key=["obs_id"],properties=props)]))
    terms = dict(original_option="Observation prediction",keep_original=True,action="Predict an observation",
                 decision_time="At the observation before the result.",comparison="Compare a static baseline.",
                 grain_columns=[dict(table_id="input",column="obs_id")],row_grain_table=None,
                 signal_columns=[dict(table_id="input",column=x) for x in feature_names],
                 outcome_columns=[dict(table_id="input",column="result")], accepted_external_tables=[],
                 rejected_external_tables=[],prediction_kind="quantity",prediction_horizon="Same observation.")
    agreement = dict(recommended_track="predictive_modeling",decision_grain="one observation",
                     decision_time=terms["decision_time"],accepted_terms=[],decision_terms=terms)
    package = build_design_package(ontology=ontology,design_agreement=agreement)
    contract = build_execution_contract(package,dict(task="regression",target_col="result",
        target_source=dict(table_id="input",column="result"),feature_cols=feature_names,
        row_id_col="obs_id",group_col="site",split_mode="group_kfold",n_splits=3,confirmation_fraction=.2,
        screen_fold_ids=["fold-1"],holdout_sha256=held_sha,objective_spec=dict(metric_id="mae"),seed=817))
    recipe = execution_contract_to_referee_recipe(contract)
    flags = dict(expected_binding_sha256=lock.binding.binding_sha256,source=lock.source,
                 package=package,contract=contract)
    validate_bundle_inner_recipe(lock.binding,recipe_document=recipe,**flags)
    with pytest.raises(ValueError):
        validate_bundle_inner_recipe(lock.binding,recipe_document={**recipe,"group_col":"obs_id"},**flags)
    return recipe


def test_synthetic_chain_proves_group_splits_and_only_search_materialization(tmp_path):
    from harness.model_lab.declarative_partition import materialize_static_dev_partitions
    lock = bound_case()
    store, directory = private_store(tmp_path)
    source = lock.source
    supplied = []
    def only_after_reserve():
        assert state_from_disk(store, source) == "reserved"
        supplied.append(True)
        return archive(members().items())
    acquired = do_acquire(lock, store, directory/"one.sealed", only_after_reserve)
    assert supplied == [True] and state_from_disk(store, source) == "committed"
    assert set(vars(acquired)) == {"development_csv", "receipt"}
    dev = read_rows(acquired.development_csv)
    assert len(dev) == 97 and len({row[1] for row in dev[1:]}) == 16
    assert dev[0] == ["obs_id", "site", "measured", "result", "site_height"]
    assert b"LOOKUP_ONLY_MARKER" not in acquired.development_csv
    private_receipt = acquired.receipt
    # DEV here belongs to a trusted host, NOT to a research role. It still
    # contains Confirmation. Use the real static partition tool on that DEV.
    doc = checked_inner_recipe(lock, h(acquired.development_csv), len(dev)-1,
                               private_receipt.materialization.derivation.holdout_sha256)
    inner = materialize_static_dev_partitions(acquired.development_csv, json.dumps(doc).encode(),
        expected_development_sha256=h(acquired.development_csv), expected_recipe_sha256=canonical_sha256(doc))
    dev_names = {row[0] for row in dev[1:]}
    training, confirmation = read_rows(inner.training_csv)[1:], read_rows(inner.confirmation_csv)[1:]
    search_ids = {r[0] for r in training}
    confirm_ids = {r[0] for r in confirmation}
    full = read_rows(members()[FACT])[1:]
    hold_ids = {r[0] for r in full} - dev_names
    search_groups, confirm_groups = ({r[1] for r in population} for population in (training, confirmation))
    hold_groups = {r[1] for r in full if r[0] in hold_ids}
    assert len(hold_ids) == 24 and confirm_ids and search_ids
    assert search_ids | confirm_ids == dev_names and search_ids.isdisjoint(confirm_ids)
    assert len(hold_groups) == 4 and search_groups.isdisjoint(confirm_groups)
    assert hold_groups.isdisjoint(search_groups | confirm_groups)
    assert not any(key.encode() in inner.training_csv for key in (confirm_ids | hold_ids))
    assert inner.receipt["official_holdout_read"] is inner.receipt["scored"] is False
    assert isinstance(private_receipt.materialization.join, pure.BundleReceipt)
    _, expected = exact_join(*documents(), archive(members().items()))
    assert private_receipt.materialization.join == expected.receipt
    assert private_receipt.materialization.derivation.role_evidence_sha256 == lock.binding.role_evidence_sha256
    # Closed old namespaces cannot reinterpret a bundle as a native intake.
    with pytest.raises(ValueError):
        store.state(source)
    with pytest.raises(ValueError):
        store.state_combined(source, plan_sha256=lock.binding.outer_plan.plan_sha256,
                             role_evidence_sha256=lock.binding.role_evidence_sha256)
    with pytest.raises(ValueError):
        do_acquire(lock, store, directory/"retry.sealed", lambda: pytest.fail("Replay reread body"))
    assert not (directory/"retry.sealed").exists()


@pytest.mark.parametrize("bad", ["extra", "missing", "duplicate-name", "collision", "duplicated-lookup-key",
                                  "blank-fact-key", "missing-fact-match", "one-to-one", "member-pin"])
def test_invalid_envelope_or_relations_spend_only_once_without_release(tmp_path, bad):
    dd, plan = documents()
    if bad == "one-to-one":
        plan["joins"][0]["cardinality"] = "1:1"
    if bad == "member-pin":
        dd["lookups"][0]["publisher_sha256"] = h(b"declared different edition")
    lock = bound_case(descriptor=dd, plan=plan)
    store, output = private_store(tmp_path)
    entered = []
    def wrong_archive():
        assert state_from_disk(store, lock.source) == "reserved"
        entered.append(True)
        m = members(omit="01" if bad == "missing-fact-match" else None)
        if bad == "duplicated-lookup-key":
            m[LOOKUP] += b"01,100,SECOND_LOOKUP_ONLY_MARKER\r\n"
        elif bad == "blank-fact-key":
            m[FACT] = m[FACT].replace(b",01,", b",,", 1)
        entries = list(m.items())
        if bad == "extra":
            entries.append(("outside.txt", b"NOT_AN_ADMITTED_MEMBER"))
        elif bad == "duplicate-name":
            entries[-1] = (FACT, m[LOOKUP])
        elif bad == "missing":
            entries.pop()
        elif bad == "collision":
            entries[-1] = (FACT.upper(), m[LOOKUP])
        return archive(entries)
    with pytest.raises(ValueError) as failure:
        do_acquire(lock, store, output/"bad.sealed", wrong_archive)
    assert "MARKER" not in str(failure.value) and "CANARY" not in str(failure.value)
    assert entered == [True] and state_from_disk(store, lock.source) == "closed_without_receipt"
    with pytest.raises(ValueError):
        do_acquire(lock, store, output/"retry.sealed", lambda: pytest.fail("Spent body reread"))


def test_known_constituent_alias_and_wrong_role_chain_pin_do_not_enter_supplier(tmp_path):
    lock = bound_case()
    store, output = private_store(tmp_path)
    blocker = ApprovedSource("synthetic:earlier", "synthetic:edition", (lock.source.aliases[0],),
        "https://example.invalid/single.csv", h(b"descriptor"), h(b"normalization"))
    def forbidden():
        pytest.fail("Missing authority was discovered only after a body read")
    with pytest.raises(ValueError):
        do_acquire(lock, store, output/"one.sealed", forbidden, expected_custody_sha256="0"*64)
    assert state_from_disk(store, lock.source) is None
    store.reserve(blocker)
    with pytest.raises(ValueError):
        do_acquire(lock, store, output/"two.sealed", forbidden)
    assert state_from_disk(store, lock.source) is None
    assert state_from_disk(store, blocker) == "reserved"


def test_changed_role_wire_with_the_same_plan_cannot_inherit_approved_outer_lock():
    from dataclasses import replace
    from harness.model_lab.declarative_bundle_bridge import verify_bundle_outer_binding
    lock = bound_case()
    b = lock.binding
    for field in ("join_wire","outer_wire"):
        original = getattr(b, field)
        # Same JSON values; different transcript bytes. These are not the
        # previously approved records, even though plan and goal are unchanged.
        edited = replace(original, response_json=original.response_json + b" ")
        changed = replace(b, **{field: edited})
        with pytest.raises(ValueError):
            verify_bundle_outer_binding(changed, expected_binding_sha256=b.binding_sha256, source=lock.source)


def test_unknown_alias_same_normalized_constituent_is_spent_but_never_released_again(tmp_path):
    first, second = bound_case(label="first"), bound_case(label="second")
    assert not set(first.source.aliases) & set(second.source.aliases)
    store, directory = private_store(tmp_path)
    original = members()
    r = do_acquire(first, store, directory/"first.sealed", lambda: archive(original.items()))
    observed = []
    def renamed_copy():
        # No body pins or overlapping aliases were known before this reserve.
        assert state_from_disk(store, second.source) == "reserved"
        observed.append(True)
        alt = dict(original)
        alt[FACT] = alt[FACT].replace(b"OBS_CANARY_", b"UNSEEN_CANARY_")
        alt[LOOKUP] = b"\xef\xbb\xbf" + alt[LOOKUP].replace(b"\r\n", b"\n")
        assert h(alt[LOOKUP]) != r.receipt.materialization.members[1].raw_sha256
        assert csv_bytes(read_rows(alt[LOOKUP][3:])) == original[LOOKUP]
        return archive(alt.items())
    with pytest.raises(ValueError):
        do_acquire(second, store, directory/"second.sealed", renamed_copy)
    assert observed == [True] and state_from_disk(store, second.source) == "closed_without_receipt"
    assert state_from_disk(store, first.source) == "committed"
    with pytest.raises(ValueError):
        do_acquire(second, store, directory/"third.sealed", lambda: pytest.fail("Second population reread"))
