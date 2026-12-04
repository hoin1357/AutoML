"""Ranking blends train on the swaps that change DCG at the registered capacity."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import referee
from harness.model_lab._standard_families import build_convex_blend_source


@pytest.fixture(scope="module")
def ranking_blend():
    recipe = referee.parse_recipe({
        "task": "ranking", "target_col": "target", "split_mode": "group_kfold",
        "group_col": "query", "n_splits": 2, "capacity": 1, "feature_cols": ["left", "right"],
        "gate": {"mean_min": 0, "worst_min": 0, "min_gain": 0}, "holdout_sha256": "a" * 64,
    })
    components = [
        "def fit(train_df, target_col, context):\n    return None\n\n"
        f"def predict(eval_df, model_state, context):\n    return eval_df['{name}'].to_numpy()\n"
        for name in recipe.feature_cols
    ]
    namespace = {}
    exec(build_convex_blend_source(components, recipe), namespace)
    return namespace, referee.candidate_context(recipe)


@pytest.mark.parametrize("capacity", [1, 2, 10])
def test_small_queries_cover_every_dcg_changing_swap(ranking_blend, capacity):
    namespace, _ = ranking_blend
    relevance = np.array([8.0, 4.0, 4.0, 1.0])
    rows = np.arange(len(relevance))
    differences, weights = namespace["ranking_differences"](
        np.eye(len(rows)), relevance, np.zeros(len(rows)), capacity,
    )
    actual = {(d.argmax(), d.argmin()): w for d, w in zip(differences, weights, strict=True)}
    discount = np.where(rows < capacity, 1.0 / np.log2(rows + 2), 0.0)
    expected = {
        (i, j): (relevance[i] - relevance[j]) * (discount[i] - discount[j])
        for i, j in combinations(rows, 2) if i < capacity and relevance[i] > relevance[j]
    }
    assert actual == pytest.approx({pair: delta / sum(expected.values()) for pair, delta in expected.items()})


def test_large_queries_keep_boundary_and_equal_query_influence(ranking_blend):
    namespace, _ = ranking_blend
    size, capacity = 100, 70
    relevance = np.arange(size, 0, -1, dtype=float)
    scores = np.eye(size)
    differences, weights = namespace["ranking_differences"](
        np.tile(scores, (2, 1)), np.r_[relevance, 1e20 * relevance], np.repeat([0, 1], size), capacity,
    )
    count = len(differences) // 2
    assert count <= 64
    pairs = {(row.argmax(), row.argmin()) for row in differences[:count]}
    assert {(0, 1), (capacity - 1, capacity)} <= pairs
    np.testing.assert_array_equal(differences[:count], differences[count:])
    np.testing.assert_allclose(weights[:count], weights[count:])
    assert weights[:count].sum() == pytest.approx(1.0)


def test_fit_uses_oof_top_pair_and_handles_uninformative_queries(ranking_blend):
    namespace, context = ranking_blend
    frame = pd.DataFrame({
        "query": np.repeat([0, 1, 2], 4), "target": np.tile([4.0, 3.0, 1.0, 0.0], 3),
        "left": np.tile([3.0, 4.0, 1.0, 0.0], 3), "right": np.tile([4.0, 3.0, 1.0, 0.0], 3),
    })
    fitted = namespace["fit"](frame, "target", context)
    assert fitted["blend_weights"] == pytest.approx([0.0, 1.0], abs=1e-6)
    tied = namespace["fit"](frame.assign(target=1.0), "target", context)
    assert tied["blend_weights"] == pytest.approx([0.5, 0.5])
