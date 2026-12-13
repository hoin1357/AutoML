"""Candidate assembly runs on synthetic local frames; no WSL or live data."""

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from harness.broker.dto import CandidateDesignTurn as BrokerCandidateDesignTurn
from harness.model_lab import kitchen
from harness.model_lab.candidates import (
    CandidateDesignTurn, DesignAction, assemble_candidate, load_bundle, save_bundle,
    validate_library_request, validate_slot_signature,
)
from harness.model_lab.components.objectives import ESTIMATOR_IDS
from harness.model_lab.design_package import build_design_package, build_execution_contract
from test_design_package import agreement, config, ontology


pytestmark = pytest.mark.local_contract

MINIMAL = '''
def fit(train_df, target_col, context):
    return {}
def predict(eval_df, model_state, context):
    return [0.] * len(eval_df)
'''


@pytest.fixture
def contract():
    return build_execution_contract(build_design_package(ontology=ontology(), design_agreement=agreement()), config())


def turn(contract, **action):
    return CandidateDesignTurn(execution_contract_id=contract.contract_id,
                               hypothesis="Nonlinear effects improve forecasts", target_weakness="Peak error",
                               expected_gain_note="Compare on development folds", **action)


def compose(contract, family="linear_regularized", **options):
    return assemble_candidate(turn(contract, action="submit_candidate", implementation_kind="compose",
                                   compose={"estimator_id": family, **options}), contract)


def test_history_none_allowed_but_unapproved_frame_rejected(contract):
    assert contract.history_feature_cols is None
    bundle = compose(contract)
    namespace = {}
    exec(bundle.source_code, namespace)
    assert namespace['_checked_context']({'history_df': None})['history_df'] is None
    with pytest.raises(ValueError, match='Execution contract does not approve history access'):
        namespace['_checked_context']({'history_df': pd.DataFrame({'x': [1.]})})


def patch(contract, parent, *patches, **kwargs):
    proposal = turn(contract, action="submit_candidate", implementation_kind="patch", patch={
        "parent_bundle_id": parent.bundle_id, "parent_source_sha256": parent.source_sha256,
        "patches": [{"slot": name, "source_code": source} for name, source in patches], **kwargs,
    })
    return assemble_candidate(proposal, contract, parent_bundle=parent)


def frames():
    x = np.linspace(0, 8, 72)
    train = pd.DataFrame({"x": x, "outcome": np.where(x < 2, 0, 2 * x + 1),
                          "group": np.arange(len(x)) // 6, "unapproved": 123.})
    return train, train.iloc[::7].drop(columns="outcome").copy()


def execute(bundle):
    # Deliberately trusted synthetic test sources only; production uses kitchen.
    namespace = {}
    exec(compile(bundle.source_code, "candidate_pipeline.py", "exec"), namespace)
    return namespace


def run_and_reload(bundle, *, context=None):
    train, evaluation = frames()
    context = {} if context is None else context
    namespace = execute(bundle)
    state = namespace["fit"](train, "outcome", context)
    expected = np.asarray(namespace["predict"](evaluation, state, context))
    assert expected.shape == (len(evaluation),)
    assert np.isfinite(expected).all()
    artifact = io.BytesIO()
    joblib.dump(state, artifact)
    artifact.seek(0)
    # Recreate all source functions so serialized hooks cannot mask replay errors.
    replay = execute(bundle)["predict"](evaluation, joblib.load(artifact), context)
    np.testing.assert_allclose(expected, replay, atol=1e-12, rtol=0)
    return state, expected


@pytest.mark.parametrize("module", ["optuna", "statsforecast", "shap", "mapie", "category_encoders"])
def test_new_library_imports(module):
    kitchen.validate_candidate(f"import {module}\n" + MINIMAL)


def test_explicit_extra_library_approval_is_per_call():
    kitchen.validate_candidate("import torch\n" + MINIMAL, extra_allowed_modules=(name for name in ["torch"]))
    kitchen.validate_candidate("from torch.nn import Linear\n" + MINIMAL, extra_allowed_modules=("torch",))
    with pytest.raises(kitchen.KitchenSecurityError):
        kitchen.validate_candidate("import torch\n" + MINIMAL)
    with pytest.raises(kitchen.KitchenSecurityError):
        kitchen.validate_candidate("import torch._C\n" + MINIMAL, extra_allowed_modules=("torch",))


@pytest.mark.parametrize("name", ["os", "subprocess", "socket", "requests", "ctypes", "pathlib", "sys",
                                 "importlib", "builtins", "harness.broker", "harness", "harness_extra",
                                 "_private", "torch.nn", "a-b", "", "a b", "for", "torch;os", 42,
                                 "OS", "Subprocess", "HarnessExtra", "tempfile", "multiprocessing"])
def test_unsafe_extra_names_rejected_even_without_import(name):
    with pytest.raises(kitchen.KitchenSecurityError):
        kitchen.validate_candidate(MINIMAL, extra_allowed_modules=(name,))


@pytest.mark.parametrize("value", ["torch", None])
def test_extra_modules_requires_iterable_of_names(value):
    with pytest.raises(kitchen.KitchenSecurityError):
        kitchen.validate_candidate(MINIMAL, extra_allowed_modules=value)


def test_kitchen_run_and_frozen_paths_forward_approval(monkeypatch):
    calls = []

    def request(payload, timeout):
        calls.append(payload["mode"])
        predictions = [np.zeros(len(frame)) for frame, _ in payload["batches"]]
        return predictions, b"serialized" if payload["mode"] == "fit" else b"", None

    monkeypatch.setattr(kitchen, "_request", request)
    train, evaluation = frames()
    source = "import torch\n" + MINIMAL
    result = kitchen.run_candidate(source, train, evaluation, "outcome", {}, extra_allowed_modules=("torch",))
    assert result.parity_max_error == 0
    kitchen.run_candidate_batches(source, train, [(evaluation, {})], "outcome", {}, extra_allowed_modules=("torch",))
    kitchen.predict_frozen(source, result.model_bytes, evaluation, "outcome", {}, extra_allowed_modules=("torch",))
    assert calls == ["fit", "predict", "fit", "predict", "predict"]
    for operation in (
        lambda: kitchen.run_candidate(MINIMAL, train, evaluation, "outcome", {}, extra_allowed_modules=("os",)),
        lambda: kitchen.run_candidate_batches(MINIMAL, train, [(evaluation, {})], "outcome", {}, extra_allowed_modules=("subprocess",)),
    ):
        with pytest.raises(kitchen.KitchenSecurityError):
            operation()
    assert len(calls) == 5


@pytest.mark.parametrize("family", ESTIMATOR_IDS)
def test_compose_five_families_run_and_joblib_reload(contract, family, tmp_path):
    params = {"hist_gbdt": {"max_iter": 3}, "catboost": {"iterations": 3},
              "lightgbm": {"n_estimators": 3}, "xgboost": {"n_estimators": 3}}.get(family, {})
    bundle = compose(contract, family, params=params)
    assert bundle.family_id == family
    assert bundle.component_ids == ["ModularPipeline", "make_standard_estimator"]
    assert "from harness.model_lab.components import ModularPipeline" in bundle.source_code
    run_and_reload(bundle)
    save_bundle(bundle, tmp_path)
    assert load_bundle(tmp_path) == bundle
    assert compose(contract, family, params=params) == bundle


def test_compose_inner_tuning_calibration_and_target_transform(contract):
    bundle = compose(contract, param_grid=[{"alpha": .1}, {"alpha": 2.}],
                     target_transform="log1p", postprocess="residual_mean")
    state, _ = run_and_reload(bundle)
    assert len(state["tuning"]["trials"]) == 2
    assert state["config"]["target_transform"] == "log1p"
    assert state["postprocessor"]["mode"] == "residual_mean"


FEATURE = '''def feature_transform(frame, context):
    import pandas as pd
    assert 'unapproved' not in frame
    assert 'outcome' not in frame
    return pd.DataFrame({'square': frame.x.to_numpy() ** 2}, index=frame.index)
'''
FACTORY = '''def estimator_factory(estimator_id, *, task, objective=None, seed=42, params=None):
    from sklearn.dummy import DummyRegressor
    return DummyRegressor(strategy='constant', constant=3.)
'''
POSTPROCESSOR = '''def postprocessor(prediction, postprocess_state, context):
    return prediction + 7.
'''


def test_patch_feature_factory_postprocessor_and_chain(contract):
    parent = compose(contract)
    first = patch(contract, parent, ("feature_transform", FEATURE), ("estimator_factory", FACTORY))
    state, predictions = run_and_reload(first)
    assert state["feature_columns"] == ["x", "square"]
    np.testing.assert_array_equal(predictions, 3.)
    second = patch(contract, first, ("postprocessor", POSTPROCESSOR))
    _, predictions = run_and_reload(second)
    np.testing.assert_array_equal(predictions, 10.)
    assert first.parent_bundle_id == parent.bundle_id
    assert second.parent_bundle_id == first.bundle_id
    assert parent.source_code != first.source_code != second.source_code


def test_patch_objective_and_target_transform_selectors(contract):
    parent = compose(contract, "hist_gbdt", params={"max_iter": 3})
    child = patch(contract, parent,
                  ("objective", "def objective(task, estimator_id, context):\n    return 'mae'\n"),
                  ("target_transform", "def target_transform(task, context):\n    return 'log1p'\n"))
    state, _ = run_and_reload(child)
    assert state["config"]["objective"] == "mae"
    assert state["config"]["target_transform"] == "log1p"


def test_patch_parent_binding_and_manifest_source_consistency(contract):
    parent = compose(contract)
    with pytest.raises(ValueError, match="parent_source_sha256"):
        patch(contract, parent, ("postprocessor", POSTPROCESSOR), parent_source_sha256="0" * 64)
    with pytest.raises(ValueError, match="parent_bundle_id"):
        patch(contract, parent, ("postprocessor", POSTPROCESSOR), parent_bundle_id="other")
    parent.design["pipeline_spec"]["params"] = {"alpha": 100}
    with pytest.raises(ValueError, match="declared pipeline"):
        patch(contract, parent, ("postprocessor", POSTPROCESSOR))


@pytest.mark.parametrize("source", [
    "def postprocessor(prediction):\n    return prediction",
    "async def postprocessor(prediction, postprocess_state, context):\n    return prediction",
    "@decorator\ndef postprocessor(prediction, postprocess_state, context):\n    return prediction",
    "import numpy\ndef postprocessor(prediction, postprocess_state, context):\n    return prediction",
    "def postprocessor(prediction, postprocess_state, context=open('file')):\n    return prediction",
    "def postprocessor(prediction, postprocess_state, context):\n    global fit\n    fit = None\n    return prediction",
])
def test_bad_slot_signatures_and_module_code_rejected(source):
    with pytest.raises(ValueError):
        validate_slot_signature("postprocessor", source)


def test_patch_final_static_security_scan(contract):
    with pytest.raises(kitchen.KitchenSecurityError):
        patch(contract, compose(contract), ("postprocessor",
              "def postprocessor(prediction, postprocess_state, context):\n    import os\n    return prediction\n"))


def test_patch_requires_current_host_library_approval(contract):
    parent = compose(contract)
    proposal = turn(contract, action="submit_candidate", implementation_kind="patch", patch={
        "parent_bundle_id": parent.bundle_id, "parent_source_sha256": parent.source_sha256,
        "patches": [{"slot": "postprocessor", "source_code":
                     "def postprocessor(prediction, postprocess_state, context):\n    import torch\n    return prediction\n"}],
    })
    with pytest.raises(kitchen.KitchenSecurityError):
        assemble_candidate(proposal, contract, parent_bundle=parent)
    child = assemble_candidate(proposal, contract, parent_bundle=parent, extra_allowed_modules=("torch",))
    assert child.extra_allowed_modules == ["torch"]
    with pytest.raises(kitchen.KitchenSecurityError):
        patch(contract, child, ("feature_transform", FEATURE))


CUSTOM = '''import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from harness.model_lab.components import TabularPreprocessor

def fit(train_df, target_col, context):
    assert list(train_df.columns) == ['x', 'group', 'outcome']
    processor = TabularPreprocessor().fit(train_df[['x']])
    values = processor.transform(train_df[['x']])
    y = train_df[target_col].to_numpy()
    positive = y > 0
    classifier = LogisticRegression(random_state=0).fit(values, positive)
    regressor = Ridge(alpha=0.1).fit(values[positive], y[positive])
    return {'preprocessor': processor.state_, 'classifier': classifier, 'regressor': regressor}

def predict(eval_df, model_state, context):
    assert 'unapproved' not in eval_df and 'outcome' not in eval_df
    values = TabularPreprocessor.from_state(model_state['preprocessor']).transform(eval_df[['x']])
    probability = model_state['classifier'].predict_proba(values)[:, 1]
    magnitude = np.maximum(model_state['regressor'].predict(values), 0)
    return probability * magnitude
'''


def test_custom_two_stage_model_and_replay(contract):
    bundle = assemble_candidate(turn(contract, action="submit_candidate", implementation_kind="custom",
                                    custom={"reason": "Separate zero probability and positive magnitude",
                                            "source_code": CUSTOM, "required_libraries": ["scikit-learn"]}), contract)
    assert bundle.family_id == "custom"
    assert bundle.component_ids == ["TabularPreprocessor"]
    assert bundle.required_libraries == ["scikit-learn"]
    run_and_reload(bundle)


def test_custom_library_requests_never_self_approve(contract):
    proposal = turn(contract, action="submit_candidate", implementation_kind="custom",
                    custom={"reason": "Try neural model", "source_code": "import torch\n" + MINIMAL,
                            "required_libraries": ["torch"]})
    with pytest.raises(kitchen.KitchenSecurityError):
        assemble_candidate(proposal, contract)
    bundle = assemble_candidate(proposal, contract, extra_allowed_modules=("torch",))
    assert bundle.extra_allowed_modules == ["torch"]


@pytest.mark.parametrize("source", [MINIMAL.replace("model_state", "state"),
                                    MINIMAL.replace("def fit", "async def fit"),
                                    MINIMAL + "\ndef fit(train_df, target_col, context):\n    return {}\n",
                                    "import os\n" + MINIMAL])
def test_custom_invalid_entrypoints_and_security(contract, source):
    with pytest.raises(ValueError):
        assemble_candidate(turn(contract, action="submit_candidate", implementation_kind="custom",
                                custom={"reason": "Invalid", "source_code": source}), contract)


def test_custom_declaration_whitespace_is_preserved_and_runs(contract):
    source = CUSTOM.replace("def fit", "def   fit").replace("def predict", "def\tpredict")
    bundle = assemble_candidate(turn(contract, action="submit_candidate", implementation_kind="custom",
                                    custom={"reason": "Whitespace", "source_code": source}), contract)
    run_and_reload(bundle)


@pytest.mark.parametrize("options", [
    {"task": "binary"}, {"target_col": "other"}, {"feature_cols": ["outcome"]},
    {"feature_cols": ["unapproved"]}, {"feature_cols": ["x", "x"]}, {"anchor_col": "outcome"},
    {"objective": "logloss"}, {"postprocess": "binary_threshold"},
    {"split_options": {"group_col": "unapproved"}}, {"split_options": {"task": "binary"}},
    {"params": {"task": "binary"}}, {"param_grid": [{"feature_cols": ["unapproved"]}]},
    {"preprocessing": {"nested": {"target_col": "other"}}},
    {"history_config": {"history_feature_cols": ["unapproved"]}},
])
def test_contract_and_combination_overrides_rejected(contract, options):
    with pytest.raises(ValueError):
        compose(contract, **options)


def test_runtime_contract_override_rejected(contract):
    namespace = execute(compose(contract))
    train, _ = frames()
    with pytest.raises(ValueError, match="target_col"):
        namespace["fit"](train, "other", {})
    for context in ({"task": "binary"}, {"feature_cols": ["unapproved"]}, {"group_col": None}):
        with pytest.raises(ValueError, match="contract override"):
            namespace["fit"](train, "outcome", context)
    with pytest.raises(ValueError, match="history access"):
        namespace["fit"](train, "outcome", {"history_df": train})


def history_contract():
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    settings = config()
    settings.pop("confirmation_fraction")
    settings.update(split_mode="chronological", origin_col="origin", target_on_col="target_on",
                    available_on_col="released", history_policy="rolling_observed",
                    history_feature_cols=["x"], holdout_start="2025-01-10",
                    folds=[dict(fold_id="search", train_end="2025-01-02", validation_start="2025-01-03", validation_end="2025-01-04")],
                    confirmation_folds=[dict(fold_id="confirm", train_end="2025-01-05", validation_start="2025-01-06", validation_end="2025-01-07")])
    return build_execution_contract(package, settings)


def test_compose_history_is_bound_to_contract_and_runs():
    contract = history_contract()
    bundle = compose(contract, history_config={"lags": [1], "windows": [3], "same_weekday_windows": []})
    train, evaluation = frames()
    train["origin"] = pd.date_range("2024-01-01", periods=len(train))
    train["target_on"] = train.origin
    train["released"] = train.origin
    evaluation = train.iloc[::7].drop(columns="outcome")
    namespace = execute(bundle)
    state = namespace["fit"](train, "outcome", {})
    assert "outcome_lag_1" in state["feature_columns"]
    assert "x_rolling_mean_3" in state["feature_columns"]
    expected = namespace["predict"](evaluation, state, {})
    artifact = io.BytesIO()
    joblib.dump(state, artifact)
    artifact.seek(0)
    np.testing.assert_allclose(execute(bundle)["predict"](evaluation, joblib.load(artifact), {}), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("history", [
    {"target_col": "x"}, {"origin_col": "other"}, {"group_col": None},
    {"available_on_col": None}, {"feature_available_on": {"x": "other"}},
    {"history_feature_cols": ["unapproved"]}, {"rolling_observed": "false"}, {"lags": [0]},
])
def test_history_contract_overrides_fail_at_assembly(history):
    with pytest.raises(ValueError):
        compose(history_contract(), history_config=history)


def test_history_config_accepts_matching_subset_of_publication_clocks():
    contract = history_contract().model_copy(update={
        "feature_cols": ["x", "other"],
        "feature_available_on": {"x": "released", "other": "other_clock"},
    })
    bundle = compose(contract, history_config={"feature_available_on": {"x": "released"}, "lags": [1], "windows": [3], "same_weekday_windows": []})
    assert bundle.family_id == "linear_regularized"


def test_execution_contract_binding_and_missing_patch_parent(contract):
    proposal = turn(contract, action="submit_candidate", implementation_kind="compose", compose={"estimator_id": "hist_gbdt"})
    proposal.execution_contract_id = "other"
    with pytest.raises(ValueError, match="execution_contract_id"):
        assemble_candidate(proposal, contract)
    parent = compose(contract)
    proposal = turn(contract, action="submit_candidate", implementation_kind="patch", patch={
        "parent_bundle_id": parent.bundle_id, "parent_source_sha256": parent.source_sha256,
        "patches": [{"slot": "postprocessor", "source_code": POSTPROCESSOR}],
    })
    with pytest.raises(ValueError, match="parent_bundle"):
        assemble_candidate(proposal, contract)
    # Even an identically named contract cannot silently change its contents.
    changed = contract.model_copy(update={"seed": contract.seed + 1})
    with pytest.raises(ValueError, match="execution contract mismatch"):
        assemble_candidate(proposal, changed, parent_bundle=parent)


def test_duplicate_patch_slots_rejected(contract):
    with pytest.raises(ValueError, match="unique"):
        patch(contract, compose(contract), ("postprocessor", POSTPROCESSOR), ("postprocessor", POSTPROCESSOR))


@pytest.mark.parametrize("action", [
    {"action": "inspect_candidate", "bundle_ids": ["candidate-earlier"]},
    {"action": "inspect_component", "component_ids": ["ModularPipeline"]},
    {"action": "request_library", "package_name": "imbalanced-learn", "import_name": "imblearn",
     "reason": "Rare positives", "expected_gain": "Higher recall"},
    {"action": "needs_enrichment", "missing_signals": ["inventory"], "reason": "Purchases do not show stock"},
    {"action": "stop_and_promote", "reason": "Budget exhausted", "recommended_bundle_id": "candidate-best"},
])
def test_non_submission_turns_validate_but_do_not_assemble(contract, action):
    proposal = turn(contract, **action)
    assert CandidateDesignTurn.model_validate_json(proposal.model_dump_json()) == proposal
    assert DesignAction.model_validate(action).action == action["action"]
    with pytest.raises(ValueError, match="Only submit_candidate"):
        assemble_candidate(proposal, contract)


@pytest.mark.parametrize("action", [
    {"action": "inspect_candidate", "bundle_ids": []},
    {"action": "inspect_candidate", "bundle_ids": ["candidate-earlier"], "reason": "unused"},
    {"action": "screen_candidate", "implementation_kind": "compose"},
    {"action": "screen_candidate", "implementation_kind": "custom", "compose": {"estimator_id": "hist_gbdt"}},
    {"action": "screen_candidate", "implementation_kind": "compose", "compose": {"estimator_id": "hist_gbdt"}, "bundle_ids": ["unused"]},
    {"action": "submit_candidate", "implementation_kind": "compose"},
    {"action": "inspect_component", "component_ids": ["ModularPipeline"], "reason": "unexpected"},
    {"action": "needs_enrichment", "missing_signals": [], "reason": "empty"},
    {"action": "stop_and_promote", "reason": "missing id"},
    {"action": "inspect_component", "component_ids": ["x"], "implementation_kind": "custom"},
    {"action": "inspect_component", "component_ids": ["x"], "extra": True},
])
def test_action_payloads_are_strict(contract, action):
    with pytest.raises(ValidationError):
        turn(contract, **action)


@pytest.mark.parametrize("package,module", [("torch", "torch"), ("imbalanced-learn", "imblearn"),
                                           ("skrub", "skrub"), ("prophet", "prophet")])
def test_safe_library_request_names(package, module):
    validate_library_request(package, module)


@pytest.mark.parametrize("package,module", [("os", "torch"), ("torch", "os"), ("torch", "harness.broker"),
                                           ("--index-url", "torch"), ("https://example.org/pkg", "torch"),
                                           ("../pkg", "torch"), ("torch==2", "torch"), ("torch", "_hidden")])
def test_unsafe_library_request_names(package, module):
    with pytest.raises(kitchen.KitchenSecurityError):
        validate_library_request(package, module)


def test_bundle_source_and_hash_tampering(contract, tmp_path):
    bundle = compose(contract)
    save_bundle(bundle, tmp_path)
    source = tmp_path / "candidate_pipeline.py"
    source.write_bytes(source.read_bytes() + b"\n# tampered\n")
    with pytest.raises(ValueError, match="source_sha256"):
        load_bundle(tmp_path)
    save_bundle(bundle, tmp_path)
    manifest_path = tmp_path / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="source_sha256"):
        load_bundle(tmp_path)


def test_committed_schema_matches_dto():
    assert BrokerCandidateDesignTurn is CandidateDesignTurn
    path = Path(__file__).resolve().parents[2] / "schemas/llm/CandidateDesignTurn.schema.json"
    assert json.loads(path.read_text(encoding="utf-8")) == CandidateDesignTurn.model_json_schema()
    assert CandidateDesignTurn.model_json_schema()["additionalProperties"] is False


@pytest.mark.parametrize("kind", ["compose", "patch", "custom"])
def test_screen_assembly_uses_same_validation_and_source_as_submission(contract, kind):
    parent = compose(contract)
    payload = {"compose": {"estimator_id": "linear_regularized"},
               "custom": {"reason": "Different architecture", "source_code": MINIMAL},
               "patch": {"parent_bundle_id": parent.bundle_id, "parent_source_sha256": parent.source_sha256,
                         "patches": [{"slot": "postprocessor", "source_code": POSTPROCESSOR}]}}[kind]
    kwargs = {"implementation_kind": kind, kind: payload}
    screened = assemble_candidate(turn(contract, action="screen_candidate", **kwargs), contract, parent_bundle=parent)
    submitted = assemble_candidate(turn(contract, action="submit_candidate", **kwargs), contract, parent_bundle=parent)
    assert screened.source_code == submitted.source_code
    assert screened.source_sha256 == submitted.source_sha256


def test_screen_custom_cannot_bypass_security(contract):
    with pytest.raises(kitchen.KitchenSecurityError):
        assemble_candidate(turn(contract, action="screen_candidate", implementation_kind="custom",
                                custom={"reason": "test", "source_code": "import os\n" + MINIMAL}), contract)


@pytest.mark.parametrize('mode', ['anchor_residual', 'anchor_log_ratio'])
def test_phase3_derived_anchor_and_conservative_history_assembly(mode):
    contract = history_contract()
    bundle = compose(contract, target_transform=mode, anchor_col='outcome_same_weekday_mean_4',
                     history_config={'rolling_observed': False, 'stats': ['median', 'std', 'ewma', 'trend'],
                                     'same_weekday_stats': ['mean', 'median', 'std']},
                     postprocess_steps=[{'mode': 'residual_median'}, {'mode': 'clip_bounds', 'lower': 0.}],
                     recency_decay=.95, selection_metric='mae', split_options={'n_inner_folds': 2})
    frame, _ = frames()
    frame['origin'] = pd.date_range('2024-01-01', periods=len(frame))
    frame['target_on'] = frame.origin
    frame['released'] = frame.origin
    namespace = execute(bundle)
    state = namespace['fit'](frame, 'outcome', {})
    assert state['config']['history_config']['rolling_observed'] is False
    assert state['config']['postprocess_steps'][1]['mode'] == 'clip_bounds'
    evaluation = frame.iloc[::9].drop(columns='outcome')
    prediction = namespace['predict'](evaluation, state, {})
    artifact = io.BytesIO()
    joblib.dump(state, artifact)
    artifact.seek(0)
    np.testing.assert_array_equal(prediction, execute(bundle)['predict'](evaluation, joblib.load(artifact), {}))


@pytest.mark.parametrize('options', [
    {'anchor_col': 'outcome'}, {'anchor_col': 'unapproved'},
    {'anchor_col': 'outcome_rolling_median_99', 'history_config': {'windows': [3], 'stats': ['median']}},
    {'anchor_col': 'unapproved_rolling_mean_7', 'history_config': {}},
    {'history_config': {'stats': ['sum']}}, {'history_config': {'same_weekday_stats': ['trend']}},
    {'history_config': {'stats': ['mean', 'mean']}}, {'split_options': {'n_inner_folds': 0}},
    {'postprocess_steps': [{'mode': 'sigmoid'}]}, {'recency_decay': 0.},
])
def test_phase3_unapproved_anchors_and_invalid_options_rejected(options):
    with pytest.raises(ValueError):
        compose(history_contract(), **options)


@pytest.mark.parametrize('encoded', ['items', 'list', 'native'])
def test_phase3_postprocess_steps_wire_decode(contract, encoded):
    from harness.model_lab.orchestration.schema import candidate_design_schema, decode_candidate_turn
    steps = [{'mode': 'residual_median'}, {'mode': 'clip_bounds', 'lower': 0.}]
    payload = json.dumps(steps) if encoded == 'list' else [json.dumps(step) for step in steps] if encoded == 'items' else steps
    raw = turn(contract, action='submit_candidate', implementation_kind='compose',
               compose={'estimator_id': 'linear_regularized'}).model_dump()
    raw['compose']['postprocess_steps'] = payload
    decoded = CandidateDesignTurn.model_validate(decode_candidate_turn(raw))
    assert decoded.compose.postprocess_steps == steps
    run_and_reload(assemble_candidate(decoded, contract))
    assert 'compose' not in candidate_design_schema()['properties']


@pytest.mark.parametrize('action', ['submit_candidate', 'screen_candidate'])
def test_free_python_submission_uses_mlkit_and_binds_active_contract(contract, action):
    from harness.model_lab.orchestration.schema import decode_candidate_turn

    legacy_import = 'from harness.model_lab.components import TabularPreprocessor'
    if action == 'submit_candidate':
        source = CUSTOM.replace(legacy_import, 'import mlkit as kit')
        source = source.replace('TabularPreprocessor', 'kit.TabularPreprocessor')
    else:
        source = CUSTOM.replace(legacy_import, 'from mlkit import TabularPreprocessor')
    raw = {'action': action, 'source_code': source, 'family_id': 'two-stage',
           'required_libraries': ['scikit-learn']}
    proposal = CandidateDesignTurn.model_validate(decode_candidate_turn(raw, execution_contract_id=contract.contract_id))
    bundle = assemble_candidate(proposal, contract)
    assert proposal.execution_contract_id == bundle.execution_contract_id == contract.contract_id
    assert bundle.family_id == 'two-stage'
    assert bundle.component_ids == ['TabularPreprocessor']
    assert bundle.required_libraries == ['scikit-learn']
    assert bundle.design['turn']['source_code'] == source
    run_and_reload(bundle)


def test_provider_contract_and_source_bindings():
    from harness.model_lab.orchestration.schema import candidate_design_schema, decode_candidate_turn

    fields = candidate_design_schema()['properties']
    assert {'source_code', 'family_id', 'required_libraries'} <= fields.keys()
    assert not {'compose', 'patch', 'custom', 'implementation_kind', 'execution_contract_id', 'schema_version'} & fields.keys()

    raw = {'action': 'deploy_rule'}
    decoded = decode_candidate_turn(raw, execution_contract_id='contract-1')
    assert raw == {'action': 'deploy_rule'}
    assert CandidateDesignTurn.model_validate(decoded).hypothesis is None
    with pytest.raises(ValueError, match='Execution contract mismatch'):
        decode_candidate_turn({**raw, 'execution_contract_id': 'old'}, execution_contract_id='contract-1')
    with pytest.raises(ValidationError):
        CandidateDesignTurn.model_validate({**decoded, 'schema_version': 'unsupported'})
    with pytest.raises(ValidationError):
        CandidateDesignTurn.model_validate({**decoded, 'source_code': MINIMAL})


def test_compact_feature_can_use_numpy_in_saved_and_revised_experiment(contract, tmp_path):
    feature = """def feature_transform(frame, context):
    out = pd.DataFrame(index=frame.index)
    out['ratio'] = np.divide(frame['x'], np.maximum(1., frame['x']))
    return out
"""
    parent = assemble_candidate(turn(contract, action="screen_candidate", experiment={
        "estimator_id": "linear_regularized", "feature_transform": feature,
    }), contract)
    save_bundle(parent, tmp_path)
    child = assemble_candidate(turn(contract, action="submit_candidate", experiment={
        "parent_bundle_id": parent.bundle_id, "feature_cols": ["x"],
    }), contract, parent_bundle=load_bundle(tmp_path))
    state, _ = run_and_reload(child)
    assert state["feature_columns"] == ["x", "ratio"]


def test_compact_experiment_retains_features_and_merges_parameters(contract, tmp_path):
    from harness.model_lab.orchestration.schema import candidate_design_schema, decode_candidate_turn

    assert "experiment" in candidate_design_schema()["properties"]
    raw = {"action": "screen_candidate", "experiment": json.dumps({
        "estimator_id": "hist_gbdt", "params": {"max_iter": 3, "learning_rate": .2},
        "feature_transform": FEATURE,
    })}
    parent = assemble_candidate(CandidateDesignTurn.model_validate(decode_candidate_turn(raw)), contract)
    save_bundle(parent, tmp_path)
    revision = turn(contract, action="submit_candidate", experiment={
        "parent_bundle_id": parent.bundle_id, "params": {"learning_rate": .1}, "feature_cols": ["x"],
    })
    child = assemble_candidate(revision, contract, parent_bundle=load_bundle(tmp_path))
    assert child.parent_bundle_id == parent.bundle_id
    state, _ = run_and_reload(child)
    assert state["feature_columns"] == ["x", "square"]
    assert state["best_params"] == {"max_iter": 3, "learning_rate": .1}
    assert parent.design["pipeline_spec"]["params"]["learning_rate"] == .2


def test_batch_expansion_preserves_inner_tuning_and_bundle_identity(contract):
    from harness.model_lab.orchestration.schema import batch_candidate, decode_candidate_turn

    shared = {"estimator_id": "hist_gbdt", "params": {"learning_rate": .1, "max_iter": 3}}
    grid = [{"max_depth": 1}, {"max_depth": 2}]
    raw = {"action": "screen_candidate", "research_note": "Check depth.",
           "experiment": json.dumps({"shared": shared, "experiments": [
               {"params": {"learning_rate": .2}, "feature_cols": ["x"], "param_grid": grid},
               {"params": {"max_iter": 4}},
           ]})}
    decoded = decode_candidate_turn(raw, execution_contract_id=contract.contract_id)
    proposal = CandidateDesignTurn.model_validate(decoded)
    first = batch_candidate(decoded, 0)
    assert first.experiment == {**shared, "feature_cols": ["x"], "param_grid": grid,
                                "params": {"learning_rate": .2, "max_iter": 3}}
    assert batch_candidate(decoded, 1).experiment["params"] == {"learning_rate": .1, "max_iter": 4}
    assert proposal.experiment["shared"] == shared
    bundle = assemble_candidate(first, contract)
    assert bundle.design["pipeline_spec"]["param_grid"] == grid
    assert assemble_candidate(first.model_copy(update={"research_note": None}), contract) == bundle


@pytest.mark.parametrize("experiment", [
    {"experiments": []}, {"experiments": {}}, {"experiments": [{}], "shared": []},
    {"experiments": [{}], "estimator_id": "hist_gbdt"},
])
def test_batch_envelope_requires_explicit_items(experiment):
    with pytest.raises(ValidationError):
        CandidateDesignTurn(action="submit_candidate", experiment=experiment)


def test_remove_features_revises_current_direct_inputs_only():
    approved = agreement()
    approved["approved_inputs"].append("published")
    package = build_design_package(ontology=ontology(), design_agreement=approved)
    contract = build_execution_contract(package, config())
    parent = compose(contract)
    child = assemble_candidate(turn(contract, action="screen_candidate", experiment={
        "parent_bundle_id": parent.bundle_id, "remove_features": ["published"], "params": {"alpha": .1},
    }), contract, parent_bundle=parent)
    assert child.design["pipeline_spec"]["feature_cols"] == ["x"]
    assert child.design["pipeline_spec"]["params"] == {"alpha": .1}
    assert parent.design["pipeline_spec"]["feature_cols"] is None
    for changes in ({"remove_features": ["published"]}, {"remove_features": ["x"]},
                    {"remove_features": ["outcome"]}, {"feature_cols": ["x"], "remove_features": ["x"]}):
        with pytest.raises(ValueError):
            assemble_candidate(turn(contract, action="submit_candidate", experiment={
                "parent_bundle_id": child.bundle_id, **changes,
            }), contract, parent_bundle=child)


@pytest.mark.parametrize("options", [{"source_code": MINIMAL}, {"experiment": {"estimator_id": "hist_gbdt"}}])
def test_full_evaluation_reuses_exact_screened_module(contract, options):
    parent = assemble_candidate(turn(contract, action="screen_candidate", **options), contract)
    reuse = turn(contract, action="submit_candidate", experiment={"parent_bundle_id": parent.bundle_id})
    child = assemble_candidate(reuse, contract, parent_bundle=parent)
    assert child.source_code == parent.source_code
    assert child.parent_bundle_id == parent.bundle_id
    with pytest.raises(ValueError, match="requires parent_bundle"):
        assemble_candidate(reuse, contract)
    parent.design["turn"]["family_id"] = "changed"
    with pytest.raises(ValueError, match="bundle ID"):
        assemble_candidate(reuse, contract, parent_bundle=parent)


def test_custom_edits_rebuild_the_authored_module_only_and_can_be_chained(contract, tmp_path):
    module = "# 실험\n" + MINIMAL.replace("def fit(", "def   fit (").replace("return {}", "return {'a': 2}")
    first = assemble_candidate(turn(contract, action="screen_candidate", source_code=module,
                                    family_id="test", required_libraries=["numpy"]), contract)
    promote = turn(contract, action="submit_candidate", experiment={"parent_bundle_id": first.bundle_id})
    parent = assemble_candidate(promote, contract, parent_bundle=first)
    save_bundle(parent, tmp_path)

    def revise(bundle, edits):
        request = turn(contract, action="screen_candidate",
                       experiment={"parent_bundle_id": bundle.bundle_id, "edits": edits})
        return assemble_candidate(request, contract, parent_bundle=bundle)

    # The second match is resolved on the original, even when the first edit inserts that text.
    child = revise(load_bundle(tmp_path), [["'a': 2", "'a': [0.]"], ["[0.]", "[1.]"]])
    expected = module.replace("[0.]", "[1.]").replace("'a': 2", "'a': [0.]")
    direct = assemble_candidate(turn(contract, action="screen_candidate", source_code=expected), contract)
    assert child.source_code == direct.source_code and child.source_sha256 == direct.source_sha256
    assert child.parent_bundle_id == parent.bundle_id and child.family_id == "test"
    assert child.required_libraries == ["numpy"] and parent.source_code == first.source_code
    grandchild = revise(child, [["[1.]", "[2.]"]])
    assert grandchild.source_code == child.source_code.replace("[1.]", "[2.]")


@pytest.mark.parametrize("edits", [
    [], "bad", [["", "x"]], [["x", 1]], [["return", "pass"]], [["missing", "x"]],
    [["return {}", "pass"], ["{}", "None"]], [["_checked_context", "unknown"]],
    [["def predict(", "def renamed("]], [["return {}", "import os\n    return {}"]],
])
def test_custom_edits_reject_invalid_ambiguous_or_protected_targets(contract, edits):
    parent = assemble_candidate(turn(contract, action="screen_candidate", source_code=MINIMAL), contract)
    change = turn(contract, action="submit_candidate", experiment={"parent_bundle_id": parent.bundle_id,
                                                                   "edits": edits})
    with pytest.raises(ValueError):
        assemble_candidate(change, contract, parent_bundle=parent)


def test_edit_metadata_can_change_but_never_grants_imports(contract):
    parent = assemble_candidate(turn(contract, action="submit_candidate", source_code=MINIMAL), contract)

    def revise(**spec):
        request = turn(contract, action="screen_candidate", experiment={
            "parent_bundle_id": parent.bundle_id, "family_id": "alternate",
            "required_libraries": ["numpy"], "edits": [["[0.]", "[1.]"]], **spec})
        return assemble_candidate(request, contract, parent_bundle=parent)

    child = revise()
    assert child.family_id == "alternate" and child.required_libraries == ["numpy"]
    with pytest.raises(kitchen.KitchenSecurityError):
        revise(required_libraries=["torch"], edits=[["return {}", "import torch\n    return {}"]])
    with pytest.raises(ValueError):
        revise(target_col="other")
    with pytest.raises(ValueError):
        revise(edits=None)


def test_experiment_keeps_contract_and_module_boundaries(contract):
    parent = compose(contract)
    for changes in ({"feature_cols": ["outcome"]}, {"params": {"target_col": "x"}},
                    {"feature_transform": "def predict(frame, context): return frame"}):
        proposal = turn(contract, action="submit_candidate", experiment={"parent_bundle_id": parent.bundle_id, **changes})
        with pytest.raises(ValueError):
            assemble_candidate(proposal, contract, parent_bundle=parent)
    with pytest.raises(ValidationError):
        turn(contract, action="screen_candidate", source_code=MINIMAL, experiment={"estimator_id": "hist_gbdt"})
    with pytest.raises(ValidationError):
        turn(contract, action="deploy_rule", experiment={"estimator_id": "hist_gbdt"})


def test_free_python_dependencies_do_not_grant_import_access(contract):
    candidate = CandidateDesignTurn(action='submit_candidate', source_code='import torch\n' + MINIMAL,
                                    required_libraries=['torch'])
    with pytest.raises(kitchen.KitchenSecurityError):
        assemble_candidate(candidate, contract)
    bundle = assemble_candidate(candidate, contract, extra_allowed_modules=('torch',))
    assert bundle.family_id == 'custom'
    assert bundle.execution_contract_id == contract.contract_id
    assert bundle.extra_allowed_modules == ['torch']
