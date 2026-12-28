"""Synthetic documentary contracts only; no source access, body or evaluation."""
import json
from datetime import date, datetime, timezone

import pytest
from jsonschema import Draft202012Validator

from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_temporal_plan import (
    TemporalFinalSplitPlan, TemporalPlanRejected, TemporalPublisherDescriptor,
    build_temporal_admission_role_context, decode_temporal_final_plan_proposal,
    parse_temporal_clock, temporal_admission_schema, validate_temporal_plan_against_descriptor,
)


def descriptor(**updates):
    return {
        "schema_version": "temporal-publisher-descriptor.v1", "table_id": "input",
        "columns": [
            {"name": "obs_id", "data_type": "text", "role": "key", "unit": None},
            {"name": "origin", "data_type": "date", "role": "clock", "unit": None},
            {"name": "settled", "data_type": "date", "role": "clock", "unit": None},
            {"name": "published", "data_type": "date", "role": "clock", "unit": None},
            {"name": "x_available_on", "data_type": "date", "role": "clock", "unit": None},
            {"name": "x", "data_type": "number", "role": "input", "unit": "m/s"},
            {"name": "z", "data_type": "integer", "role": "input", "unit": None},
            {"name": "label", "data_type": "number", "role": "outcome", "unit": None},
        ],
        "clock_format": "iso-day",
        "development_origin_coverage": {"start": "2020-01-01", "end": "2020-07-01"},
        "final_origin_coverage": {"start": "2020-07-01", "end": "2020-08-01"},
        "documented_origin_clocks": [{"origin_col": "origin", "description": "Recorded daily decision boundary."}],
        "documented_target_clocks": [{"target_col": "label", "target_on_col": "settled",
            "label_available_on_col": "published", "description": "Publisher distinguishes outcome completion and release day."}],
        "documented_feature_availability": [
            {"feature_col": "x", "available_on_col": "x_available_on",
             "description": "Release day marks first decision-day usability."},
            {"feature_col": "z", "available_on_col": "origin",
             "description": "Publisher documents this measure as fixed and usable at the decision boundary."},
        ],
        "documented_grain_keys": [["obs_id"]],
        "observation_description": "One documented measurement per observation record.",
        "documented_row_grain": {"kind": "one_observation_per_origin",
            "description": "Publisher documents one observation per daily origin."},
        **updates,
    }


def plan(**updates):
    return {
        "schema_version": "temporal-separated-final-plan.v1", "task": "regression",
        "target_col": "label", "feature_cols": ["x"], "grain_columns": ["obs_id"], "row_grain_table": None,
        "origin_col": "origin", "target_on_col": "settled", "label_available_on_col": "published",
        "clock_format": "iso-day", "feature_available_on": {"x": "x_available_on"},
        "search_windows": [
            {"fold_id": "fold-1", "train_cutoff": "2020-02-01", "validation_start": "2020-02-01", "validation_end": "2020-03-01"},
            {"fold_id": "fold-2", "train_cutoff": "2020-03-01", "validation_start": "2020-03-01", "validation_end": "2020-04-01"},
        ],
        "confirmation_start": "2020-05-01", "confirmation_end": "2020-06-01",
        "freeze_cutoff": "2020-05-01", "embargo_days": 1,
        "final_start": "2020-07-01", "final_end": "2020-08-01", "evaluation_cutoff": "2020-09-01",
        "decision_time": "Start of documented decision day", "prediction_horizon": "One observation result",
        "rationale": "Use expanding earlier windows and a separate later source.", **updates,
    }


def propose(**updates):
    return {"action": "propose", "plan": plan(**updates), "reason": "Evaluate the documented numeric goal."}


def test_exact_temporal_role_and_semantic_decoder_no_inferred_choice():
    doc = descriptor()
    reviewed = TemporalPublisherDescriptor.model_validate(doc)
    req = build_temporal_admission_role_context(descriptor=reviewed, accepted_goal="Compare future measured quantities.")
    assert (req.role, req.schema_name) == ("split_designer", "TemporalFinalPlanProposal")
    user = json.loads(req.messages[1][1])
    assert user["publisher_descriptor"] == doc
    assert user["capabilities"]["source_access_authorized"] is False
    assert user["capabilities"]["official_evaluation_authorized"] is False
    assert user["capabilities"]["rolling_history_supported"] is False
    assert "plan" not in user
    assert "settlement and publication < freeze_cutoff minus embargo_days" not in user
    assert "Frozen fit uses exactly the union" in req.messages[0][1]
    schema = json.loads(req.schema_json)
    assert schema == temporal_admission_schema(doc)
    fields = schema["$defs"]["TemporalFinalSplitPlan"]["properties"]
    assert fields["clock_format"]["enum"] == ["iso-day"]
    assert fields["origin_col"]["enum"] == ["origin"]
    assert fields["feature_available_on"]["additionalProperties"] is False
    assert fields["feature_available_on"]["properties"]["x"]["enum"] == ["x_available_on"]
    assert schema["$defs"]["TemporalSearchWindow"]["properties"]["fold_id"]["enum"] == ["fold-1","fold-2","fold-3","fold-4","fold-5"]
    assert set(schema["$defs"]["TemporalFinalSplitPlan"]["required"]) == set(plan())
    assert Draft202012Validator(schema).is_valid(propose())
    value = decode_temporal_final_plan_proposal(propose(), doc)
    assert value.model_dump(mode="json") == propose()
    assert value.plan.plan_sha256 == canonical_sha256(plan())
    assert reviewed.descriptor_sha256 == canonical_sha256(doc)


@pytest.mark.parametrize("value,fmt,expected", [
    ("2020-02-29", "iso-day", date(2020, 2, 29)),
    ("2020-02-29T04:05:06Z", "rfc3339-utc", datetime(2020, 2, 29, 4, 5, 6, tzinfo=timezone.utc)),
])
def test_declared_clock_exact_and_no_timezone_guess(value, fmt, expected):
    assert parse_temporal_clock(value, fmt) == expected


@pytest.mark.parametrize("value,fmt", [
    ("2020-2-01", "iso-day"), ("2020-02-30", "iso-day"), (" 2020-01-01", "iso-day"),
    ("2020/01/01", "iso-day"), ("2020-01-01T00:00:00Z", "iso-day"),
    ("2020-01-01T00:00:00", "rfc3339-utc"), ("2020-01-01T00:00:00+00:00", "rfc3339-utc"),
    ("2020-01-01T00:00:00.00Z", "rfc3339-utc"), ("2020-01-01", "rfc3339-utc"),
    ("2020-01-01T00:00:60Z", "rfc3339-utc"), ("2020-01-01t00:00:00z", "rfc3339-utc"),
])
def test_noncanonical_invalid_or_undeclared_clock_rejected(value, fmt):
    with pytest.raises(ValueError):
        parse_temporal_clock(value, fmt)


def test_utc_same_explicit_intervals_are_accepted_without_day_conversion():
    def as_utc(value):
        return value + "T12:00:00Z"
    doc = descriptor(clock_format="rfc3339-utc")
    for field in ("development_origin_coverage", "final_origin_coverage"):
        doc[field] = {key: as_utc(val) for key, val in doc[field].items()}
    chosen = plan(clock_format="rfc3339-utc")
    for field in ("confirmation_start", "confirmation_end", "freeze_cutoff", "final_start", "final_end", "evaluation_cutoff"):
        chosen[field] = as_utc(chosen[field])
    for window in chosen["search_windows"]:
        for field in ("train_cutoff","validation_start","validation_end"):
            window[field] = as_utc(window[field])
    value = decode_temporal_final_plan_proposal({"action":"propose","plan":chosen,"reason":"Documented UTC."}, doc)
    assert value.plan.model_dump(mode="json") == chosen


@pytest.mark.parametrize("changes", [
    {"task":"binary"}, {"embargo_days":True}, {"embargo_days":-1},
    {"feature_available_on":{}}, {"feature_available_on":{"x":"published"}},
    {"feature_cols":["label"],"feature_available_on":{"label":"origin"}},
    {"feature_cols":["obs_id"],"feature_available_on":{"obs_id":"origin"}},
    {"feature_cols":["x","x"]}, {"grain_columns":["label"]},
    {"grain_columns":[],"row_grain_table":None}, {"row_grain_table":"input"},
    {"label_available_on_col":"x"}, {"origin_col":"x"}, {"confirmation_start":"2020-04-01"},
    {"final_start":"2020-05-15"}, {"evaluation_cutoff":"2020-07-31"}, {"history_policy":"rolling_observed"},
])
def test_invalid_scope_or_unfixed_fields_fail_closed(changes):
    with pytest.raises(TemporalPlanRejected, match="invalid_temporal_plan_schema"):
        decode_temporal_final_plan_proposal(propose(**changes), descriptor())


@pytest.mark.parametrize("folds", [
    [], [{"fold_id":"fold-1","train_cutoff":"2020-02-01","validation_start":"2020-02-01","validation_end":"2020-03-01"}],
    [dict(plan()["search_windows"][0], fold_id="fold_1"), plan()["search_windows"][1]],
    [plan()["search_windows"][0], dict(plan()["search_windows"][1], train_cutoff="2020-02-01")],
    [plan()["search_windows"][0], dict(plan()["search_windows"][1], validation_start="2020-02-20")],
    [plan()["search_windows"][0], dict(plan()["search_windows"][1], validation_end="2020-05-02")],
])
def test_incomplete_nonexpanding_overlapping_or_unregistered_windows_rejected(folds):
    with pytest.raises(TemporalPlanRejected, match="invalid_temporal_plan_schema"):
        decode_temporal_final_plan_proposal(propose(search_windows=folds), descriptor())


@pytest.mark.parametrize("field", list(plan()))
def test_every_plan_field_requires_explicit_selection(field):
    answer = propose()
    del answer["plan"][field]
    with pytest.raises(TemporalPlanRejected):
        decode_temporal_final_plan_proposal(answer, descriptor())


@pytest.mark.parametrize("changes,code", [
    ({"origin_col":"x_available_on"}, "temporal_undocumented_clock"),
        ({"target_on_col":"unregistered_clock"}, "temporal_undocumented_clock"),
    ({"feature_available_on":{"x":"origin"}}, "temporal_undocumented_feature"),
    ({"grain_columns":["origin"]}, "temporal_undocumented_grain"),
    ({"final_start":"2020-07-02"}, "temporal_window_outside_coverage"),
    ({"final_end":"2020-07-30"}, "temporal_window_outside_coverage"),
])
def test_documentary_binding_disallows_substitutions(changes, code):
    with pytest.raises(TemporalPlanRejected, match=code):
        decode_temporal_final_plan_proposal(propose(**changes), descriptor())


def test_explicit_origin_availability_and_documented_row_grain():
    chosen = propose(feature_cols=["z"], feature_available_on={"z":"origin"},
                    grain_columns=[], row_grain_table="input")
    value = decode_temporal_final_plan_proposal(chosen, descriptor())
    assert value.model_dump(mode="json") == chosen
    source = descriptor(documented_row_grain={"kind":"unknown", "description":None})
    with pytest.raises(TemporalPlanRejected, match="temporal_undocumented_grain"):
        decode_temporal_final_plan_proposal(chosen, source)
    source = descriptor(documented_feature_availability=[descriptor()["documented_feature_availability"][0]])
    with pytest.raises(TemporalPlanRejected, match="temporal_undocumented_feature"):
        decode_temporal_final_plan_proposal(chosen, source)


def test_missing_coverage_and_clock_metadata_allow_defer_not_inference():
    unknown = descriptor(development_origin_coverage=None, final_origin_coverage=None)
    with pytest.raises(TemporalPlanRejected, match="temporal_coverage_unavailable"):
        decode_temporal_final_plan_proposal(propose(), unknown)
    defer = {"action":"defer","plan":None,"reason":"Documented coverage unresolved."}
    assert decode_temporal_final_plan_proposal(defer, unknown).model_dump(mode="json") == defer
    unknown_clock = descriptor(clock_format=None, development_origin_coverage=None, final_origin_coverage=None)
    assert decode_temporal_final_plan_proposal(defer, unknown_clock).action == "defer"
    assert json.loads(build_temporal_admission_role_context(
        descriptor=unknown_clock, accepted_goal="Documented chronological goal.").messages[1][1])["publisher_descriptor"]["clock_format"] is None


@pytest.mark.parametrize("bad", [
    {"locator":"https://example.invalid/file"}, {"samples":[["hidden"]]}, {"row_count":99},
    {"observation_description":"file:///workspace/private/raw"}, {"schema_version":"combined-publisher-descriptor.v2"},
    {"documented_grain_keys":[["label"]]}, {"development_origin_coverage":{"start":"2020-01-1","end":"2020-07-01"}},
    {"documented_feature_availability":[{"feature_col":"x","available_on_col":"invented","description":"No."}]},
])
def test_descriptor_never_forwards_body_or_invalid_metadata(bad):
    with pytest.raises(TemporalPlanRejected, match="invalid_temporal_descriptor"):
        build_temporal_admission_role_context(descriptor=descriptor(**bad), accepted_goal="Chronological goal.")


def test_typed_validator_reuses_exact_choices_and_bounded_recovery():
    parsed = TemporalFinalSplitPlan.model_validate(plan())
    reviewed = TemporalPublisherDescriptor.model_validate(descriptor())
    assert validate_temporal_plan_against_descriptor(parsed, reviewed) == parsed
    retry = build_temporal_admission_role_context(descriptor=reviewed, accepted_goal="Chronological goal.",
        attempt_ordinal=2, previous_validation_error="temporal_undocumented_feature")
    assert retry.is_recovery
    body = json.loads(retry.messages[1][1])
    assert body["previous_validation_error"]["approved_scope_unchanged"] is True
    for bad in ("temporal_plan_boundary_violation", "invented", {"reason":"temporal_undocumented_feature"}):
        with pytest.raises(TemporalPlanRejected, match="invalid_temporal_recovery"):
            build_temporal_admission_role_context(descriptor=reviewed, accepted_goal="Chronological goal.",
                attempt_ordinal=2, previous_validation_error=bad)
