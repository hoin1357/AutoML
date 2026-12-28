"""Synthetic-only role boundary; no external data, files, authority or worker."""
import csv
from dataclasses import replace
from hashlib import sha256
import io

import pytest

from harness.contracts.common import canonical_json
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from harness.model_lab.declarative_equivalence_nested import EquivalenceInnerPlan, build_nested_equivalence_partitions
from harness.model_lab.declarative_equivalence_partition import derive_equivalence_partitions
from harness.model_lab.declarative_equivalence_plan import EquivalenceDescriptor, EquivalencePlan
from harness.model_lab.declarative_equivalence_search_view import (
    build_equivalence_documentary_view, build_equivalence_search_profile,
)


def docs():
    fields = [("mark", "input", "text"), ("serial", "key", "text"), ("band", "input", "categorical"),
              ("outcome", "outcome", "categorical"), ("private_note", "metadata", "text")]
    publisher = CombinedPublisherDescriptor(
        schema_version="combined-publisher-descriptor.v2", table_id="input",
        columns=[{"name": name, "role": role, "data_type": kind, "unit": None} for name, role, kind in fields],
        documented_grain_keys=[["serial"]], documented_group_keys=[], observation_description=None,
        documented_independence_basis={"kind": "unknown", "description": None},
    )
    binding = "a" * 64
    descriptor = EquivalenceDescriptor(schema_version="equivalence-descriptor.v1",
        publisher_descriptor_sha256=publisher.descriptor_sha256, source_binding_sha256=binding,
        approved_predictor_cols=["mark", "band"], comparison="exact_csv_lexical",
        scope="unseen_full_predictor_tuples_only")
    return dict(publisher_descriptor=publisher, descriptor=descriptor, source_binding_sha256=binding,
                expected_descriptor_sha256=descriptor.descriptor_sha256)


def plans(d):
    plan = EquivalencePlan(schema_version="equivalence-plan.v1", descriptor_sha256=d["expected_descriptor_sha256"],
        task="multiclass", target_col="outcome", tuple_cols=["band", "mark"], fraction_numerator=1,
        fraction_denominator=5, seed=82, conflict_policy="retain_all_rows")
    inner = EquivalenceInnerPlan("equivalence-inner-plan.v1", plan.plan_sha256, 1, 4, 9, 3, 73)
    return plan, inner


def records():
    tokens = ("", " ", "NA", "1", "1.0", "001")
    return [[tokens[g % len(tokens)], f"fixture-key-{g}-{j}", f"fixture-band-{g}",
             f"fixture-outcome-{(g+j)%3}", f"fixture-note-{g}-{j}"] for g in range(120) for j in range(2)]


def wire(rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["mark", "serial", "band", "outcome", "private_note"])
    writer.writerows(rows)
    return buf.getvalue().encode()


def derive(d, rows):
    plan, inner = plans(d)
    raw = wire(rows)
    outer = derive_equivalence_partitions(raw, plan, **d, expected_plan_sha256=plan.plan_sha256,
        expected_source_sha256=sha256(raw).hexdigest(), role_evidence_sha256="b"*64)
    nested = build_nested_equivalence_partitions(outer.development_csv, inner, outer_derivation=outer.derivation,
        outer_sidecar=outer.sidecar, expected_outer_derivation_sha256=outer.derivation.derivation_sha256,
        expected_inner_plan_sha256=inner.plan_sha256, inner_role_evidence_sha256="c"*64)
    return outer, nested, dict(**d, plan=plan, expected_plan_sha256=plan.plan_sha256,
        search_view=nested.search_view, expected_inner_plan_sha256=inner.plan_sha256,
        expected_projection_sha256=nested.receipt.search_projection_sha256)


def test_documentary_view_precedes_plan_and_source_and_cannot_accept_row_artifacts():
    d = docs()
    view = build_equivalence_documentary_view(**d)
    assert view == {
        "schema_version": "synthetic-equivalence-documentary-view.v1", "fixture_only": True,
        "table_id": "input", "split_claim": "unseen_full_predictor_tuples_only", "comparison": "exact_csv_lexical",
        "approved_inputs": [{"name":"mark", "documented_type":"text"}, {"name":"band", "documented_type":"categorical"}],
        "documented_outcomes": [{"name":"outcome", "documented_type":"categorical"}],
    }
    with pytest.raises(TypeError):
        build_equivalence_documentary_view(**d, development_csv=b"invalid even as metadata")
    with pytest.raises(ValueError):
        build_equivalence_documentary_view(**{**d, "source_binding_sha256": "f"*64})
    bad = d["descriptor"].model_copy(update={"approved_predictor_cols": ("serial", "mark")})
    with pytest.raises(ValueError):
        build_equivalence_documentary_view(**{**d, "descriptor": bad, "expected_descriptor_sha256":bad.descriptor_sha256})


def test_only_approved_lexical_search_counts_not_ids_outcomes_stats_fold_maps_pins_or_choices():
    d, rows = docs(), records()
    outer, nested, args = derive(d, rows)
    idx = [outer.sidecar.development_ordinals[i] for i in nested.search_indices]
    marks = [rows[i][0] for i in idx]
    assert set(marks) == {"", " ", "NA", "1", "1.0", "001"}
    assert build_equivalence_search_profile(**args) == {
        "schema_version":"synthetic-equivalence-search-profile.v1", "fixture_only":True, "population":"search_only",
        "split_claim":"unseen_full_predictor_tuples_only", "task":"multiclass", "target_col":"outcome",
        "row_count":len(idx),
        "approved_inputs":[{"name":"band", "documented_type":"categorical", "empty_string_rows":0,
                            "distinct_nonempty_strings":len({rows[i][2] for i in idx})},
                           {"name":"mark", "documented_type":"text", "empty_string_rows":marks.count(""),
                            "distinct_nonempty_strings":5}],
    }


@pytest.mark.parametrize("where", ["confirmation", "final", "search"])
def test_fixed_memberships_only_search_features_can_change_profile(where):
    d, rows = docs(), records()
    outer, nested, args = derive(d, rows)
    if where == "final":
        indices = outer.sidecar.holdout_ordinals
    else:
        member = nested.confirmation_indices if where == "confirmation" else nested.search_indices
        indices = [outer.sidecar.development_ordinals[i] for i in member]
    # Move one repeated row to a different *existing* tuple within this same
    # compartment. No group is lost/gained, so the complete membership is
    # unchanged; the eligible feature's empty count DOES change in that slice.
    source = next(i for i in indices if rows[i][0] != "")
    to = next(i for i in indices if rows[i][0] == "")
    changed = [r.copy() for r in rows]
    changed[source][0], changed[source][2] = changed[to][0], changed[to][2]
    for i in indices:
        changed[i][3] = f"changed-synthetic-label-{i%7}"
    o2, n2, args2 = derive(d, changed)
    assert outer.sidecar.holdout_ordinals == o2.sidecar.holdout_ordinals
    assert nested.confirmation_indices == n2.confirmation_indices
    assert nested.search_indices == n2.search_indices
    profile1, profile2 = build_equivalence_search_profile(**args), build_equivalence_search_profile(**args2)
    if where == "search":
        assert profile2["approved_inputs"][1]["empty_string_rows"] == profile1["approved_inputs"][1]["empty_string_rows"] + 1
    else:
        # Private provenance pins can legitimately change. None is returned to the role.
        assert nested.search_view.search_csv == n2.search_view.search_csv
        assert canonical_json(profile1) == canonical_json(profile2)
    if where == "confirmation":
        assert nested.receipt.confirmation_sha256 != n2.receipt.confirmation_sha256
    elif where == "final":
        assert outer.derivation.holdout_sha256 != o2.derivation.holdout_sha256


def test_search_label_values_alone_do_not_affect_returned_bytes_or_release_hashes_to_role():
    d, rows = docs(), records()
    _, _, args = derive(d, rows)
    for i, row in enumerate(rows):
        row[3] = f"new-private-outcome-{i}"
    _, _, args2 = derive(d, rows)
    assert args["expected_projection_sha256"] != args2["expected_projection_sha256"]
    assert canonical_json(build_equivalence_search_profile(**args)) == canonical_json(build_equivalence_search_profile(**args2))


def test_rejects_nonsearch_objects_cross_scope_stale_plan_or_projection_even_with_matching_shape():
    outer, nested, args = derive(docs(), records())
    v = nested.search_view
    for bad in (outer, outer.development_csv, outer.holdout_csv, nested, nested.confirmation_csv, v.search_csv):
        with pytest.raises(ValueError):
            build_equivalence_search_profile(**{**args, "search_view": bad})
    for name in ("expected_descriptor_sha256", "source_binding_sha256", "expected_plan_sha256",
                 "expected_inner_plan_sha256", "expected_projection_sha256"):
        with pytest.raises(ValueError):
            build_equivalence_search_profile(**{**args, name: "f"*64})
    for name in ("inner_plan_sha256", "outer_plan_sha256", "source_binding_sha256", "descriptor_sha256"):
        # Even if a projection from a DIFFERENT valid slot arrives with its valid
        # projection pin, its source/outer/inner contract must match this context.
        crossed = replace(v, **{name: "f"*64})
        with pytest.raises(ValueError, match="equivalence_search_scope_mismatch"):
            build_equivalence_search_profile(**{**args, "search_view": crossed,
                                                "expected_projection_sha256": crossed.projection_sha256})
    malformed = replace(v, search_csv=v.search_csv.replace(b"mark,serial,band", b"mark,noteid,band", 1))
    with pytest.raises(ValueError):
        build_equivalence_search_profile(**{**args, "search_view": malformed})
    with pytest.raises(ValueError, match="equivalence_search_header_mismatch"):
        build_equivalence_search_profile(**{**args, "search_view": malformed,
                                            "expected_projection_sha256":malformed.projection_sha256})
