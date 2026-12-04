from textwrap import dedent

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from harness.model_lab import kitchen, referee
from harness.model_lab._standard_families import build_convex_blend_source


def _blend(*, grouped=True, policy="empirical_calibration"):
    recipe = referee.parse_recipe({
        "task": "binary", "target_col": "y", "classes": [0, 1], "seed": 19,
        "threshold_policy": policy, "feature_cols": ["left", "right"],
        "split_mode": "group_kfold" if grouped else "stratified_kfold",
        **({"group_col": "panel"} if grouped else {}),
        "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0}, "holdout_sha256": "a" * 64,
    })
    components = [
        dedent(f"""
            def fit(train_df, target_col, context):
                group = context["group_col"]
                return tuple(train_df[group].unique()) if group else ()

            def predict(eval_df, model_state, context):
                assert context["target_col"] not in eval_df
                group = context["group_col"]
                if group:
                    assert set(model_state).isdisjoint(eval_df[group])
                return eval_df[{feature!r}].to_numpy()
        """)
        for feature in recipe.feature_cols
    ]
    source = build_convex_blend_source(components, recipe)
    namespace = {}
    exec(source, namespace)
    return namespace, source, referee.candidate_context(recipe)


def _frame():
    y = np.tile([0, 1], 18)
    return pd.DataFrame({"left": 0.1 + 0.8 * y, "right": 0.9 - 0.8 * y,
                         "panel": np.repeat(np.arange(12), 3), "y": y})


@pytest.mark.parametrize("grouped", [True, False])
def test_static_weight_holdout_is_one_deterministic_split_and_full_refit(grouped):
    frame = _frame()
    namespace, _, context = _blend(grouped=grouped)
    split = namespace["internal_splits"]
    (train, valid, cutoff), = split(frame, "y", context["seed"])
    (train_again, valid_again, _), = split(frame, "y", context["seed"])
    assert cutoff is None
    np.testing.assert_array_equal(train, train_again)
    np.testing.assert_array_equal(valid, valid_again)
    np.testing.assert_array_equal(np.sort(np.r_[train, valid]), np.arange(len(frame)))
    assert set(frame.y.iloc[train]) == set(frame.y.iloc[valid]) == {0, 1}
    if grouped:
        assert set(frame.panel.iloc[train]).isdisjoint(frame.panel.iloc[valid])

    fit_sizes = []

    def track(fit):
        def record(training, target, settings):
            fit_sizes.append(len(training))
            return fit(training, target, settings)
        return record

    namespace["COMPONENTS"] = [(track(fit), predict) for fit, predict in namespace["COMPONENTS"]]
    state = namespace["fit"](frame, "y", context)
    assert fit_sizes == [len(train), len(train), len(frame), len(frame)]
    assert state["blend_weights"] == pytest.approx([1.0, 0.0])

    other, _, _ = _blend(grouped=grouped, policy="bayes_cost")
    assert len(list(other["internal_splits"](frame, "y", context["seed"]))) == 3


def test_binary_group_holdout_keeps_rare_classes_on_both_sides():
    frame = _frame()
    # Put both positive groups in the same size-balanced fold.
    _, held = next(GroupKFold(3).split(frame, groups=frame.panel))
    namespace, _, context = _blend()
    frame["y"] = frame.panel.isin(frame.panel.iloc[held].unique()[:2]).astype(int)
    (train, valid, _), = namespace["internal_splits"](frame, "y", context["seed"])
    assert set(frame.y.iloc[train]) == set(frame.y.iloc[valid]) == {0, 1}
    assert set(frame.panel.iloc[train]).isdisjoint(frame.panel.iloc[valid])


@pytest.mark.parametrize("grouped", [True, False])
def test_unavailable_static_weight_holdout_has_a_dedicated_reason(grouped):
    frame = _frame()
    frame["y"] = (frame.panel == 0 if grouped else frame.index == 0).astype(int)
    namespace, _, context = _blend(grouped=grouped)
    with pytest.raises(namespace["BlendValidationSplitUnavailable"]):
        namespace["fit"](frame, "y", context)


def test_static_blend_has_exact_reload_parity_in_separate_worker():
    _, source, context = _blend()
    frame = _frame()
    evaluation = frame.iloc[:4].drop(columns="y").assign(panel=100)
    result = kitchen.run_candidate_batches(source, frame, [(evaluation, context)], "y", context)
    assert result.parity_max_error == 0.0
    assert result.blend_weights == pytest.approx((1.0, 0.0))
    np.testing.assert_allclose(result.predictions[0], evaluation.left, atol=1e-12)
