import numpy as np
import pandas as pd
import pytest
from scipy.sparse import isspmatrix_csr

from harness.model_lab._referee_data import parse_recipe
from harness.model_lab._standard_families import build_standard_family_source, build_wildcard_source


def recipe_for(task):
    return parse_recipe({
        "task": task, "target_col": "target", "feature_cols": ["category", "value"],
        "split_mode": "group_kfold", "group_col": "group", "n_splits": 2,
        "holdout_sha256": "a" * 64, "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
    })


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_sparse_linear_fit_keeps_training_categories_and_handles_unseen(task):
    namespace = {}
    exec(build_standard_family_source("linear_regularized", recipe_for(task)), namespace)
    classes = [0, 1, 2] if task == "multiclass" else [0, 1]
    context = {"task": task, "seed": 17, "classes": classes}
    categories = [f"level-{i}" for i in range(80)] * 2 + ["singleton", None]
    train = pd.DataFrame({
        "category": pd.Categorical(categories), "value": 0.0, "group": 0,
        "target": np.resize(classes, len(categories)),
    })
    state = namespace["fit"](train, "target", context)
    preprocessing = state["preprocessing"]
    matrix = namespace["transform_preprocessing"](train, preprocessing)
    # Two numeric columns (value + missing), 82 category levels and a missing indicator.
    assert isspmatrix_csr(matrix) and matrix.shape == (len(train), 85)
    assert matrix.nnz == len(train) + 1
    assert (matrix[0] != matrix[79]).nnz == 2
    assert (matrix[0] != matrix[80]).nnz == 0

    evaluation = pd.DataFrame({"category": ["singleton", "unseen", None], "value": 0.0, "group": 1})
    projected = namespace["transform_preprocessing"](evaluation, preprocessing)
    assert projected.shape[1] == matrix.shape[1]
    assert projected.getnnz(axis=1).tolist() == [1, 0, 2]
    predictions = namespace["predict"](evaluation, state, context)
    assert np.isfinite(predictions).all()
    singles = [namespace["predict"](evaluation.iloc[[i]], state, context) for i in range(len(evaluation))]
    np.testing.assert_array_equal(predictions, np.concatenate(singles))


@pytest.mark.parametrize("family", ["hist_gbdt", "wildcard"])
def test_tree_and_wildcard_keep_dense_capped_encoding(family):
    recipe = recipe_for("regression")
    if family == "wildcard":
        source = build_wildcard_source(
            "from sklearn.linear_model import HuberRegressor\n"
            "def make_estimator(context):\n    return HuberRegressor()\n", recipe,
        )
    else:
        source = build_standard_family_source(family, recipe)
    namespace = {}
    exec(source, namespace)
    features = pd.DataFrame({"category": [f"level-{i}" for i in range(80)], "value": 0.0})
    preprocessing = namespace["fit_preprocessing"](features)
    matrix = namespace["transform_preprocessing"](features, preprocessing)
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (len(features), 2 + 64 + 1)
