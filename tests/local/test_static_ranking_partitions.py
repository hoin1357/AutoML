import hashlib
import pickle

import pandas as pd
import pytest

from harness._pipeline_partition import partition_dataset
from harness.model_lab import _referee_data, referee


def _recipe(**overrides):
    return {
        "task": "ranking", "target_col": "relevance", "split_mode": "group_kfold", "group_col": "query",
        "feature_cols": ["x"], "holdout_sha256": "a" * 64, "confirmation_fraction": .25, "n_splits": 2,
        **overrides,
    }


def _rows():
    query_sizes = {"001": 2, "01": 3, "1": 4, "NA": 2, "A": 4, "B": 3, "C": 2, "D": 3}
    return pd.DataFrame([
        {"query": query, "x": item, "relevance": item}
        for item in range(4)
        for query, count in query_sizes.items()
        if item < count
    ])


@pytest.mark.parametrize("overrides", [
    {"split_mode": "kfold"}, {"split_mode": "stratified_kfold"}, {"group_col": None},
])
def test_static_ranking_needs_group_kfold_and_a_query_column(overrides):
    with pytest.raises(ValueError, match="Static ranking requires.*group_kfold.*group_col"):
        referee.parse_recipe(_recipe(**overrides))


@pytest.mark.parametrize("query", [None, " "])
def test_search_rejects_missing_query_ids_before_partitioning(query):
    frame = _rows()
    frame.loc[0, "query"] = query
    recipe = referee.parse_recipe(_recipe())
    with pytest.raises(ValueError, match="present query identifiers"):
        _referee_data.prepare_frame(frame.to_csv(index=False).encode(), recipe, search_only=True)


def test_static_ranking_partitions_keep_every_query_list_complete(tmp_path):
    frame = _rows()
    all_rows = tmp_path / "all.csv"
    frame.to_csv(all_rows, index=False)
    with pytest.raises(ValueError, match="Static ranking requires.*group_kfold"):
        partition_dataset(all_rows, tmp_path / "row-split", task="ranking", split_mode="kfold", group_column="query")
    partition = partition_dataset(all_rows, tmp_path / "group-split", task="ranking", split_mode="group_kfold",
                                  group_column="query")
    recipe = referee.parse_recipe(_recipe())
    development = _referee_data.prepare_frame(partition.development_path, recipe)
    holdout = _referee_data.prepare_frame(partition.holdout_path, recipe, holdout=True)
    confirmation, = _referee_data.make_confirmation_folds(development, recipe)
    search = _referee_data.prepare_frame(partition.development_path, recipe, search_only=True)
    pd.testing.assert_frame_equal(search, confirmation.train.reset_index(drop=True))

    source_sizes = frame.groupby("query").size().to_dict()
    partitions = [search, confirmation.evaluation, holdout]
    assert sum(part["query"].nunique() for part in partitions) == len(source_sizes)
    assert set(pd.concat(partitions)["query"]) == set(source_sizes)
    for part in partitions:
        assert part.groupby("query").size().to_dict() == {key: source_sizes[key] for key in part["query"]}
    folds = _referee_data.make_folds(search, recipe)
    for fold in folds:
        assert set(fold.train["query"]).isdisjoint(fold.evaluation["query"])
        assert fold.evaluation.groupby("query").size().to_dict() == {
            key: source_sizes[key] for key in fold.evaluation["query"]
        }
    assert pd.concat([fold.evaluation for fold in folds]).index.sort_values().equals(search.index)


def test_supplied_ranking_holdout_cannot_share_a_query_with_development(tmp_path):
    development = tmp_path / "development.csv"
    holdout = tmp_path / "holdout.csv"
    development.write_text("query,relevance\n001,1\n1,0\n", encoding="utf-8")
    holdout.write_text("query,relevance\n001,2\nA,1\n", encoding="utf-8")
    run = tmp_path / "run"
    with pytest.raises(ValueError, match="Development and Holdout must have disjoint ranking queries"):
        partition_dataset(development, run, task="ranking", group_column="query", holdout_path=holdout)
    assert not run.exists()


def test_search_rejects_missing_contender_from_a_query_list(monkeypatch):
    frame = pd.DataFrame({"query": ["A", "A", "B", "B"], "relevance": [1, 0, 1, 0]})

    class BrokenGroupKFold:
        def __init__(self, **kwargs):
            pass

        def split(self, frame, *, groups):
            yield [0, 1], [2]

    monkeypatch.setattr(_referee_data, "GroupKFold", BrokenGroupKFold)
    with pytest.raises(ValueError, match="complete ranking query list"):
        _referee_data.make_folds(frame, referee.parse_recipe(_recipe()))


@pytest.mark.parametrize("overlap", [True, False])
def test_frozen_search_rule_checks_holdout_against_confirmation_queries(tmp_path, monkeypatch, overlap):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    frame = _rows()
    confirmation, = _referee_data.make_confirmation_folds(frame, referee.parse_recipe(_recipe()))
    sealed_query = confirmation.evaluation["query"].iloc[0]
    holdout = tmp_path / "holdout.csv"
    holdout_rows = frame.loc[frame["query"].eq(sealed_query)].copy()
    holdout_rows["query"] = sealed_query if overlap else "new-query"
    holdout_rows.to_csv(holdout, index=False)
    recipe = _recipe(holdout_sha256=hashlib.sha256(holdout.read_bytes()).hexdigest())

    # Corrupt locked outcomes to verify that the rule freeze only uses their query keys.
    frame["relevance"] = frame["relevance"].astype(object)
    frame.loc[confirmation.evaluation.index, "relevance"] = "sealed"
    development = tmp_path / "development.csv"
    frame.to_csv(development, index=False)
    run = tmp_path / "run"
    recommendation = referee.evaluate_search_rules(recipe, development)
    referee.freeze_search_rule(recipe, development, run, expected_recommendation=recommendation)
    frozen = pickle.loads((run / "development.pkl").read_bytes())
    assert sealed_query not in set(frozen["query"])

    if overlap:
        with pytest.raises(ValueError, match="Development and sealed Holdout must have disjoint ranking queries"):
            referee.freeze_and_evaluate_holdout(run, holdout, approve_rule=True)
        assert not (run / "holdout.json").exists()
    else:
        result = referee.freeze_and_evaluate_holdout(run, holdout, approve_rule=True)
        assert result["status"] == "OFFICIAL_HOLDOUT_SCORED"
