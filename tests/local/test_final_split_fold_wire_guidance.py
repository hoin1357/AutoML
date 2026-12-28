"""Synthetic contract tests of exact registered fold ID vocabulary."""
import json

import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from harness.assessment_worker import _worker_plan_context
from harness.broker.transport import wire_schema_json
from harness.model_lab.declarative_dev import MAX_FOLDS
from harness.model_lab.declarative_final_plan import (
    build_final_split_role_context, decode_final_split_plan, final_split_plan_schema,
)

from test_declarative_final_plan import case, proposal


def test_wire_enumerates_exact_bounded_fold_ids_and_no_aliases():
    schema = final_split_plan_schema()
    field = schema["properties"]["screen_fold_ids"]
    assert field["items"] == {"type": "string", "enum": [f"fold-{i}" for i in range(1, MAX_FOLDS + 1)]}
    assert field["minItems"] == 1 and field["maxItems"] == MAX_FOLDS
    assert "With n_splits=N, only fold-1 through fold-N are valid" in field["description"]
    assert "hyphen (not an underscore)" in field["description"]
    validator = Draft202012Validator(schema)
    assert validator.is_valid(proposal(screen_fold_ids=["fold-1"]))
    for bad in ("fold_1", "fold-0", f"fold-{MAX_FOLDS + 1}", "fold-01", " fold-1", "Fold-1"):
        doc = proposal(screen_fold_ids=[bad])
        assert not validator.is_valid(doc)
        with pytest.raises(ValueError):
            decode_final_split_plan(doc)
    assert not validator.is_valid(proposal(screen_fold_ids=[]))


@pytest.mark.parametrize("n_splits", range(2, MAX_FOLDS + 1))
def test_decoder_enforces_relation_to_chosen_n_splits_and_uniqueness(n_splits):
    # The schema advertises the complete bounded vocabulary; the app still
    # checks the exact relation to the role's own chosen n_splits.
    doc = proposal(n_splits=n_splits, screen_fold_ids=[f"fold-{n_splits}", "fold-1"])
    parsed = decode_final_split_plan(doc)
    assert parsed.screen_fold_ids == doc["screen_fold_ids"]  # preserve role ordering
    assert parsed.model_dump(mode="json") == doc
    with pytest.raises(ValueError):
        decode_final_split_plan(proposal(n_splits=n_splits, screen_fold_ids=[f"fold-{n_splits + 1}"]))
    with pytest.raises(ValueError):
        decode_final_split_plan(proposal(n_splits=n_splits, screen_fold_ids=["fold-1", "fold-1"]))


@pytest.mark.parametrize("capability,value", [
    ("fixture_evaluator_capability", "synthetic_named_baseline_v1"),
    ("app_evaluator_capability", "app_owned_named_baseline_v1"),
])
def test_both_app_wire_builders_publish_identical_fold_vocabulary_and_instruction(capability, value):
    package, base, authority = case(
        outcome_columns=[{"table_id": "source", "column": "outcome"}],
        grain_columns=[{"table_id": "source", "column": "row_id"}],
        prediction_kind="quantity")
    authority = authority.model_copy(update={capability: value})
    generic = build_final_split_role_context(
        package=package, base_config=base, authority=authority, metadata={"total_rows": 3})
    worker, *_ = _worker_plan_context(package, "source",
        pd.DataFrame({"row_id": [1, 2, 3], "x": [3, 4, 5], "outcome": [10, 20, 30]}),
        authority, "a" * 64)
    expected = final_split_plan_schema()["properties"]["screen_fold_ids"]
    for req in (generic, worker):
        assert req.role == "split_designer" and req.schema_name == "FinalSplitPlanProposal"
        field = json.loads(req.schema_json)["properties"]["screen_fold_ids"]
        assert field == expected
        assert field["description"] in req.messages[0][1]
        wire = json.loads(wire_schema_json(req, req.messages[0][1]))
        assert wire["properties"]["screen_fold_ids"]["items"] == field["items"]
        assert wire["properties"]["screen_fold_ids"]["description"] == field["description"]
