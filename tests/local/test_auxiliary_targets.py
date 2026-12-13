"""Auxiliary outcomes enter approved fit calls only, never the predictor schema."""

import pandas as pd
import pytest

from harness._pipeline_partition import partition_dataset
from harness.model_lab import kitchen, referee
from harness.model_lab._referee_data import training_boundary_replay
from harness.model_lab.candidates import assemble_candidate
from harness.model_lab.components import ModularPipeline, tune_estimator
from harness.model_lab.design_package import (
    build_design_package, build_execution_contract, execution_contract_to_referee_recipe,
)
from harness.model_lab.orchestration.context import runtime_column_visibility, search_workspace_columns
from harness.model_lab.prediction import _columns
from harness.service_ontology.catalog import ServiceOntology
from test_candidates_assembly import compose, execute, turn
from test_design_package import agreement, config, ontology

pytestmark = pytest.mark.local_contract


def _package(**overrides):
    source = ontology().model_dump(mode="json")
    props = {prop["name"]: prop for prop in source["entities"][0]["properties"]}
    props["late"].update(role="outcome", **overrides)
    terms = dict(agreement(), approved_inputs=["x"], outcome_columns=["outcome", "late"])
    return build_design_package(ontology=ServiceOntology.model_validate(source), design_agreement=terms)


def _contract():
    return build_execution_contract(_package(), dict(config("binary"), auxiliary_target_cols=["late"]))


def test_auxiliary_approval_and_legacy_contract_shape():
    package = _package()
    previous = build_execution_contract(package, config())
    assert "auxiliary_target_cols" not in previous.model_dump(mode="json")
    assert build_execution_contract(package, dict(config(), auxiliary_target_cols=[])) == previous
    for columns in (["outcome"], ["x"], ["leaky_alias"], ["late", "late"], ["unknown"], ["row_id"]):
        with pytest.raises(ValueError, match="auxiliary_target_cols"):
            build_execution_contract(package, dict(config(), auxiliary_target_cols=columns))
    approved = _contract()
    assert build_execution_contract(package, approved.model_dump(mode="json")) == approved
    assert approved.column_types["late"] == "number"


@pytest.mark.parametrize("overrides", [{"data_type": "category"}, {"availability": "static"}])
def test_only_numeric_observed_outcomes_are_eligible(overrides):
    with pytest.raises(ValueError, match="auxiliary_target_cols"):
        build_execution_contract(_package(**overrides), dict(config(), auxiliary_target_cols=["late"]))


@pytest.mark.parametrize("overrides", [
    {"feature_cols": ["x", "late"]}, {"rule_baselines": ["late"]},
    {"categorical_rule_baselines": ["late"]}, {"row_id_col": "late"},
    {"group_col": "late"}, {"target_col": "late"},
    {"split_mode": "chronological", "origin_col": "date", "target_on_col": "settled",
     "holdout_start": "2025-02-01", "folds": [{"train_end": "2025-01-10",
      "validation_start": "2025-01-11", "validation_end": "2025-01-31"}]},
])
def test_recipe_blocks_conflicting_or_unsettled_outcomes(overrides):
    recipe = execution_contract_to_referee_recipe(_contract())
    recipe.pop("confirmation_fraction")
    with pytest.raises(ValueError, match="auxiliary_target_cols"):
        referee.parse_recipe({**recipe, **overrides})


def test_auxiliary_outcome_is_train_only_through_fold_and_custom_boundary():
    contract = _contract()
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    data = pd.DataFrame({"x": range(30), "outcome": ["no", "yes"] * 15, "late": list(range(-15, 15))})
    frame = referee.prepare_frame(data, recipe, search_only=True)
    fold = referee.make_folds(frame, recipe)[0]
    train, context = referee._candidate_fit_inputs(fold.train, recipe, recipe.feature_cols, None)
    assert train["late"].tolist() == fold.train["late"].tolist()
    assert context["auxiliary_target_cols"] == ["late"]
    visibility = runtime_column_visibility(recipe)
    assert "late" in visibility["fit_visible_columns"] and "late" not in visibility["predict_visible_columns"]
    assert "late" not in search_workspace_columns(recipe)
    assert "late" not in _columns(recipe, recipe.feature_cols)
    assert list(referee.search_prediction_view(frame, recipe)) == ["x"]
    batches, _ = referee.candidate_batches(fold.evaluation, frame, recipe, recipe.feature_cols)
    assert list(batches[0][0]) == ["x"]
    assert list(kitchen._batches([(fold.evaluation, context)], recipe.target_col)[0][0]) == ["x"]
    changed_train, changed = training_boundary_replay(frame, fold, recipe)
    assert not changed.loc[fold.evaluation.index, "late"].equals(fold.evaluation["late"])
    pd.testing.assert_frame_equal(changed_train, fold.train)
    source = """
def fit(train_df, target_col, context):
    return float(train_df[context['auxiliary_target_cols'][0]].mean())
def predict(eval_df, model_state, context):
    return [0.5 if list(eval_df.columns) == ['x'] else 0.0] * len(eval_df)
"""
    bundle = assemble_candidate(turn(contract, action="submit_candidate", source_code=source), contract)
    candidate = execute(bundle)
    state = candidate["fit"](train, recipe.target_col, context)
    assert state == fold.train["late"].mean()
    assert candidate["predict"](fold.evaluation, state, {}) == [0.5] * len(fold.evaluation)
    standard = execute(compose(contract))
    standard["_candidate_fit"] = lambda frame, target, context: list(frame)
    assert standard["fit"](train, recipe.target_col, context) == ["x", "outcome"]
    with pytest.raises(ValueError, match="numeric"):
        referee.prepare_frame(data.assign(late="invalid"), recipe)
    projected = data.drop(columns=["late"])
    pd.testing.assert_frame_equal(referee.prepare_frame(data.assign(late=None), recipe, holdout=True), projected)
    pd.testing.assert_frame_equal(referee.prepare_frame(projected, recipe, holdout=True), projected)


def test_auxiliary_columns_are_not_partition_keys_or_predictor_overlap_inputs(tmp_path):
    source = tmp_path / "games.csv"
    source.write_text("x,y,margin\n" + "".join(f"{i % 2},{i % 2},{i}\n" for i in range(40)))
    with pytest.raises(ValueError, match="duplicate_group_columns"):
        partition_dataset(source, tmp_path / "invalid", target="y", auxiliary_target_cols=["margin"],
                          duplicate_group_columns=["margin"])
    split = partition_dataset(source, tmp_path / "valid", target="y", auxiliary_target_cols=["margin"])
    assert split.metadata["overlap_columns"] == ["x"]
    held = tmp_path / "held.csv"
    held.write_text("y,x\n1,2\n")
    partition_dataset(source, tmp_path / "supplied", target="y", auxiliary_target_cols=["margin"], holdout_path=held)
    held.write_text("y,x\n1,1\n")
    with pytest.raises(ValueError, match="share CSV rows"):
        partition_dataset(source, tmp_path / "duplicate", target="y", auxiliary_target_cols=["margin"], holdout_path=held)


@pytest.mark.parametrize("label", ["outcome", "margin"])
def test_modular_pipeline_hides_both_labels_from_training_and_replay_hooks(label):
    frame = pd.DataFrame({"x": range(32), "outcome": [0, 1] * 16, "margin": [-5, 5] * 16})
    context = {"target_col": "outcome", "auxiliary_target_cols": ["margin"]}
    calls = []

    def feature_hook(row, context):
        assert list(row) == ["x"]
        assert context.get("history_df") is None
        calls.append(len(row))
        return pd.DataFrame({"squared": row.x ** 2})

    model = ModularPipeline("regression", ["x"], estimator_id="linear_regularized", param_grid=[{}],
                            feature_hook=feature_hook)
    state = model.fit(frame, label, context)
    assert len(calls) > len(frame)  # Includes the inner split.
    assert model.predict(frame, state).tolist() == model.predict(frame[["x"]], state).tolist()
    other = "outcome" if label == "margin" else "margin"
    with pytest.raises(ValueError, match="target"):
        ModularPipeline("regression", ["x", other]).fit(frame, label, context)
    with pytest.raises(ValueError, match="target"):
        ModularPipeline("regression", ["x"], anchor_col=other).fit(frame, label, context)
    with pytest.raises(ValueError, match="split key"):
        ModularPipeline("regression", ["x"], split_options={"group_col": other}).fit(frame, label, context)


def test_raw_tuning_frame_excludes_all_outcomes_before_inner_preprocessing():
    frame = pd.DataFrame({"x": range(24), "outcome": [0, 1] * 12, "margin": [-5, 5] * 12})
    options = dict(estimator_id="linear_regularized", split=(range(16), range(16, 24)),
                   context={"target_col": "outcome", "auxiliary_target_cols": ["margin"]})
    raw = tune_estimator(frame, frame.outcome, **options)
    projected = tune_estimator(frame[["x"]], frame.outcome, **options)
    assert raw["validation_predictions_original"] == pytest.approx(projected["validation_predictions_original"])
    with pytest.raises(ValueError, match="split key"):
        tune_estimator(frame, frame.outcome, group_col="margin", **options)
