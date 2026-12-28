"""Pre-body opt-in metadata contract using invented columns; no source access."""
import copy

import pytest

from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from harness.model_lab.declarative_equivalence_plan import (
    EquivalenceDescriptor, EquivalencePlan, EquivalencePlanRejected,
    describe_equivalence_feature_scope, validate_equivalence_descriptor, validate_equivalence_plan,
)
from harness.source_intake_reservation import ApprovedSource


def publisher():
    return {"schema_version": "combined-publisher-descriptor.v2", "table_id": "input", "columns": [
        {"name": name, "role": role, "data_type": kind, "unit": None}
        for name, role, kind in (
            ("sensor", "input", "number"), ("switch", "input", "boolean"),
            ("unused", "input", "number"), ("batch", "group", "text"),
            ("clock", "clock", "date"), ("note", "metadata", "text"),
            ("untyped", "unknown", "unknown"), ("result", "outcome", "integer"))],
        "documented_grain_keys": [], "documented_group_keys": [["batch"]],
        "observation_description": "One measurement; unit identity is not available.",
        "documented_independence_basis": {"kind": "unknown", "description": None}}


def original_source(publisher_doc):
    return ApprovedSource(family="fixture", edition="edition-A", aliases=(),
                          locator="https://publisher.invalid/edition-a.csv",
                          descriptor_sha256=canonical_sha256(publisher_doc), normalization_sha256="3" * 64)


def args(publisher_doc=None, descriptor_changes=None, plan_changes=None):
    pub = publisher() if publisher_doc is None else publisher_doc
    source = original_source(pub).binding_sha256
    d = {"schema_version": "equivalence-descriptor.v1", "publisher_descriptor_sha256": canonical_sha256(pub),
         "source_binding_sha256": source, "approved_predictor_cols": ["sensor", "switch"],
         "comparison": "exact_csv_lexical", "scope": "unseen_full_predictor_tuples_only",
         **(descriptor_changes or {})}
    p = {"schema_version": "equivalence-plan.v1", "descriptor_sha256": canonical_sha256(d),
         "task": "binary", "target_col": "result", "tuple_cols": ["switch", "sensor"],
         "fraction_numerator": 20, "fraction_denominator": 100, "seed": 307,
         "conflict_policy": "retain_all_rows", **(plan_changes or {})}
    return dict(publisher_descriptor=pub, descriptor=d, plan=p, source_binding_sha256=source,
                expected_descriptor_sha256=canonical_sha256(d), expected_plan_sha256=canonical_sha256(p))


def test_round_trip_uses_independent_metadata_only_pins_and_freezes_both_arrays():
    data = args()
    d_args = {key: v for key, v in data.items() if key not in {"plan", "expected_plan_sha256"}}
    d = validate_equivalence_descriptor(**d_args)
    p = validate_equivalence_plan(**data)
    assert p.plan_sha256 == canonical_sha256(data["plan"]) and d.descriptor_sha256 == p.descriptor_sha256
    assert p.tuple_cols == ("switch", "sensor") and d.approved_predictor_cols == ("sensor", "switch")
    assert p.model_dump(mode="json") == data["plan"] and d.model_dump(mode="json") == data["descriptor"]
    assert p.fraction_numerator == 20 and p.fraction_denominator == 100  # no simplification
    assert p.conflict_policy == "retain_all_rows" and d.scope == "unseen_full_predictor_tuples_only"
    with pytest.raises(ValueError):
        p.seed = 55
    with pytest.raises(TypeError):
        d.approved_predictor_cols[0] = "other"
    data["descriptor"]["approved_predictor_cols"][0] = "other"
    data["plan"]["tuple_cols"].reverse()
    assert d.descriptor_sha256 == data["expected_descriptor_sha256"] and p.plan_sha256 == data["expected_plan_sha256"]


@pytest.mark.parametrize("patch", [
    {"tuple_cols": ["sensor"]}, {"tuple_cols": ["sensor", "switch", "unused"]},
    {"tuple_cols": ["sensor", "missing"]}, {"tuple_cols": ["sensor", "sensor"]},
    {"tuple_cols": []}, {"tuple_cols": ["sensor", "result"]},
    {"tuple_cols": ["sensor", "Sensor"]}, {"tuple_cols": "sensor"}, {"tuple_cols": list(map(str, range(65)))},
    {"task": "guess"}, {"schema_version": "combined-outer-split-plan.v1"}, {"target_col": "untyped"},
    {"target_col": "batch"}, {"target_col": "absent"}, {"extra": "protected-value"},
    {"conflict_policy": "majority_outcome"}, {"conflict_policy": "drop_conflicts"},
    {"seed": -1}, {"seed": 2**32}, {"seed": False}, {"seed": "4"}, {"fraction_numerator": True},
    {"fraction_numerator": 1, "fraction_denominator": 11}, {"fraction_numerator": 41},
    {"fraction_denominator": 0}, {"fraction_denominator": 1_000_001}, {"fraction_denominator": 100.0},
])
def test_plan_rejects_mismatched_or_unapproved_choices_even_when_rehashed(patch):
    with pytest.raises(EquivalencePlanRejected) as exc:
        validate_equivalence_plan(**args(plan_changes=patch))
    assert "protected-value" not in str(exc.value)


@pytest.mark.parametrize("name", ["untyped", "batch", "clock", "note", "result", "missing", "Sensor"])
def test_only_reviewed_physical_inputs_are_eligible(name):
    data = args(descriptor_changes={"approved_predictor_cols": ["sensor", name]},
                plan_changes={"tuple_cols": ["sensor", name]})
    with pytest.raises(EquivalencePlanRejected, match="equivalence_ineligible_predictor"):
        validate_equivalence_plan(**data)


def test_structural_key_excluded_even_if_documentary_role_is_input():
    pub = publisher()
    pub["documented_grain_keys"] = [["sensor"]]
    with pytest.raises(EquivalencePlanRejected, match="equivalence_ineligible_predictor"):
        validate_equivalence_plan(**args(pub))


def test_ambiguous_case_distinct_header_rejected_not_standardized():
    pub = publisher()
    pub["columns"].append(dict(pub["columns"][1], name="Sensor"))
    with pytest.raises(EquivalencePlanRejected, match="equivalence_ambiguous_columns"):
        validate_equivalence_plan(**args(pub))


@pytest.mark.parametrize("patch", [
    {"schema_version": "combined-publisher-descriptor.v2"}, {"comparison": "numeric"},
    {"scope": "unseen_people"}, {"approved_predictor_cols": ["sensor", "sensor"]},
    {"row_count": 55}, {"source_binding_sha256": "a" * 63 + "Z"},
])
def test_descriptor_rejects_wrong_versions_claims_extras_even_when_rehashed(patch):
    with pytest.raises(EquivalencePlanRejected):
        validate_equivalence_plan(**args(descriptor_changes=patch))


@pytest.mark.parametrize("key", ["source_binding_sha256", "expected_plan_sha256", "expected_descriptor_sha256"])
def test_separately_supplied_pin_must_match(key):
    data = args()
    data[key] = "e" * 64
    with pytest.raises(EquivalencePlanRejected, match="equivalence_binding_mismatch"):
        validate_equivalence_plan(**data)


def test_no_cross_edition_plan_replay_or_mutable_publisher_replay():
    data = args()
    alt = ApprovedSource("fixture", "edition-B", (), "https://publisher.invalid/edition-b.csv",
                         data["descriptor"]["publisher_descriptor_sha256"], "3" * 64)
    d2 = args(descriptor_changes={"source_binding_sha256": alt.binding_sha256})
    d2.update(source_binding_sha256=alt.binding_sha256, plan=data["plan"], expected_plan_sha256=data["expected_plan_sha256"])
    with pytest.raises(EquivalencePlanRejected, match="equivalence_binding_mismatch"):
        validate_equivalence_plan(**d2)
    data["publisher_descriptor"]["columns"][0]["data_type"] = "text"
    with pytest.raises(EquivalencePlanRejected, match="equivalence_binding_mismatch"):
        validate_equivalence_plan(**data)


def test_sanitizes_publisher_rejection_and_revalidates_dtos():
    data = args()
    pub = CombinedPublisherDescriptor.model_validate(data["publisher_descriptor"])
    d = EquivalenceDescriptor.model_validate(data["descriptor"])
    p = EquivalencePlan.model_validate(data["plan"])
    assert validate_equivalence_plan(**(data | {"publisher_descriptor": pub, "descriptor": d, "plan": p})) == p
    with pytest.raises(EquivalencePlanRejected, match="equivalence_plan_invalid"):
        validate_equivalence_plan(**(data | {"plan": p.model_copy(update={"tuple_cols": ("result",)})}))
    data["publisher_descriptor"]["columns"][0]["sample"] = "secret-value"
    with pytest.raises(EquivalencePlanRejected) as err:
        validate_equivalence_plan(**data)
    assert "secret-value" not in str(err.value)


def test_every_choice_is_explicit_and_closed_schema():
    data = args()
    for key, cls in (("descriptor", EquivalenceDescriptor), ("plan", EquivalencePlan)):
        schema = cls.model_json_schema()
        assert schema["additionalProperties"] is False and set(schema["required"]) == set(data[key])
        for field in data[key]:
            missing = copy.deepcopy(data)
            del missing[key][field]
            with pytest.raises(EquivalencePlanRejected):
                validate_equivalence_plan(**missing)


@pytest.mark.parametrize("ratio,seed,task", [((1, 10), 0, "multiclass"),
                                            ((400_000, 1_000_000), 2**32-1, "regression")])
def test_fraction_boundaries_explicit_task_no_storage_type_inference(ratio, seed, task):
    p = validate_equivalence_plan(**args(plan_changes={"fraction_numerator": ratio[0],
          "fraction_denominator": ratio[1], "seed": seed, "task": task}))
    assert (p.fraction_numerator, p.fraction_denominator, p.seed, p.task) == (*ratio, seed, task)


def test_feature_subset_valid_but_never_claims_that_model_vectors_are_disjoint():
    data = args()
    p = validate_equivalence_plan(**data)
    scope = lambda cols: describe_equivalence_feature_scope(p, cols, expected_plan_sha256=data["expected_plan_sha256"])
    full, part = scope(["sensor", "switch"]), scope(["switch"])
    assert full.uses_all_tuple_columns and not part.uses_all_tuple_columns
    assert full.physical_feature_cols == ("sensor", "switch") and part.physical_feature_cols == ("switch",)
    assert full.split_claim == part.split_claim == "unseen_full_predictor_tuples_only"
    for invalid in ([], ["result"], ["unused"], ["switch", "switch"], ["synthetic_unit_id"], {"switch"}):
        with pytest.raises(EquivalencePlanRejected, match="equivalence_feature_out_of_scope"):
            scope(invalid)
    with pytest.raises(EquivalencePlanRejected, match="equivalence_binding_mismatch"):
        describe_equivalence_feature_scope(p, ["switch"], expected_plan_sha256="a" * 64)
