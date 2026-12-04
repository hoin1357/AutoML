from dataclasses import replace
from textwrap import dedent

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from harness.model_lab import kitchen
from harness.model_lab._kitchen_sandbox import SandboxError, installed_runtime_modules
from harness.model_lab._referee_data import parse_recipe
from harness.model_lab._standard_families import build_wildcard_source, wildcard_kind


@pytest.fixture
def regression_recipe():
    return parse_recipe({
        "task": "regression", "target_col": "target", "seed": 13,
        "split_mode": "group_kfold", "group_col": "batch", "n_splits": 2,
        "feature_cols": ["signal"], "holdout_sha256": "a" * 64,
        "gate": {"mean_max": 10, "worst_max": 10, "min_gain": 0},
    })


@pytest.fixture(scope="module")
def kitchen_libraries():
    try:
        return installed_runtime_modules(("sklearn", "scipy", "statsmodels", "catboost"))
    except SandboxError as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize(("library", "kind", "proposal"), [
    ("sklearn", "non_tree", """
        import sklearn.pipeline as pipeline
        from scipy.special import expit
        from sklearn.linear_model import HuberRegressor as Robust, LinearRegression
        from sklearn.preprocessing import FunctionTransformer

        def make_estimator(context):
            def build(learner):
                squash = FunctionTransformer(expit)
                return pipeline.make_pipeline(squash, learner())

            if context["seed"] == 13:
                return build(Robust)
            return build(LinearRegression)
    """),
    ("statsmodels", "non_tree", """
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from statsmodels import api as sm

        def make_estimator(context):
            regression = sm.GLS()
            return Pipeline([("scale", StandardScaler()), ("regression", regression)])
    """),
    ("catboost", "tree", """
        from catboost import CatBoostRanker as Ranker
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import PolynomialFeatures

        def make_estimator(context):
            return make_pipeline(PolynomialFeatures(degree=2), Ranker(iterations=8, depth=3, verbose=False))
    """),
])
def test_wildcard_models_run_in_kitchen_and_replay_exactly(
    regression_recipe, kitchen_libraries, library, kind, proposal,
):
    if library not in kitchen_libraries:
        pytest.skip(f"{library} is unavailable in the Kitchen runtime.")
    proposal = dedent(proposal)
    recipe = replace(regression_recipe, task="ranking") if kind == "tree" else regression_recipe
    assert wildcard_kind(proposal) == kind
    source = build_wildcard_source(proposal, recipe, installed_libraries=kitchen_libraries)
    signal = np.tile(np.arange(6, dtype=float), 9)
    frame = pd.DataFrame({
        "signal": signal,
        "batch": np.arange(len(signal)) // 6,
        "target": 2 * signal + 8,
    })
    train, evaluate = frame.iloc[:42], frame.iloc[42:]
    result = kitchen.run_candidate(
        source, train, evaluate, recipe.target_col, {"seed": recipe.seed, "task": recipe.task},
    )
    assert result.parity_max_error == 0.0
    assert np.isfinite(result.predictions).all()
    assert result.predictions[5] > result.predictions[0]
    if library == "statsmodels":
        np.testing.assert_allclose(result.predictions, evaluate["target"], atol=1e-10, rtol=0)


@pytest.mark.parametrize("proposal", [
    """
        from sklearn.linear_model import Ridge as DifferentName
        def make_estimator(context):
            return DifferentName(alpha=12)
    """,
    """
        import sklearn.linear_model as lm
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import FunctionTransformer
        def make_estimator(context):
            identity = FunctionTransformer(func=None)
            return make_pipeline(identity, lm.RidgeCV())
    """,
    """
        from sklearn.linear_model import RidgeCV
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        def make_estimator(context):
            enabled = False
            return make_pipeline(StandardScaler(with_mean=enabled, with_std=False), RidgeCV())
    """,
    """
        from sklearn.linear_model import HuberRegressor, RidgeCV
        def make_estimator(context):
            if context["seed"] < 10:
                model = HuberRegressor()
            else:
                model = RidgeCV()
            return model
    """,
    """
        from lightgbm import LGBMRegressor
        from sklearn.model_selection import RandomizedSearchCV
        def make_estimator(context):
            return RandomizedSearchCV(LGBMRegressor(), {"num_leaves": [7, 31]})
    """,
])
def test_wildcard_rejects_standard_estimators_under_aliases_and_wrappers(regression_recipe, proposal):
    with pytest.raises(kitchen.KitchenSecurityError, match="distinct"):
        build_wildcard_source(dedent(proposal), regression_recipe)


def test_wildcard_still_requires_kitchen_safe_code_and_available_libraries(regression_recipe):
    proposal = dedent("""
        import pandas as pd
        from sklearn.linear_model import HuberRegressor
        def make_estimator(context):
            attempted_input = pd.read_csv("unapproved.csv")
            return HuberRegressor()
    """)
    with pytest.raises(kitchen.KitchenSecurityError, match="read_csv"):
        build_wildcard_source(proposal, regression_recipe)

    proposal = dedent("""
        from statsmodels.api import OLS
        def make_estimator(context):
            return statsmodels_estimator(OLS, fit_options={"method": "pinv"})
    """)
    with pytest.raises(kitchen.KitchenSecurityError, match="not installed.*statsmodels"):
        build_wildcard_source(proposal, regression_recipe, installed_libraries=("sklearn",))
