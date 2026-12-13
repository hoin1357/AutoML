from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from harness.model_lab._referee_temporal_rules import parse_temporal_rules, predict_temporal_rules


@pytest.mark.parametrize(
    ("value", "chronological", "task"),
    [
        ([], True, "regression"),
        ({"one": {"operation": "lag", "periods": 1}}, False, "regression"),
        ({"one": {"operation": "lag", "periods": 1}}, True, "binary"),
        ({"one": {"operation": "lag", "periods": True}}, True, "regression"),
        ({"one": {"operation": "unknown", "periods": 1}}, True, "regression"),
    ],
)
def test_temporal_rules_validate_scope_and_operations(value, chronological, task):
    with pytest.raises(ValueError):
        parse_temporal_rules(value, chronological=chronological, task=task)


def _clocked(rows):
    frame = pd.DataFrame(rows, columns=["series", "issue", "target_day", "publication", "value"])
    for column in ("issue", "target_day", "publication"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


@pytest.mark.parametrize("out_of_order", [False, True])
def test_month_lag_uses_the_actual_calendar_month_even_across_leap_days(out_of_order):
    rules = parse_temporal_rules({
        "a": {"operation": "month_lag", "periods": 12},
        "b": {"operation": "month_lag", "periods": 1},
    }, chronological=True, task="regression")
    recipe = SimpleNamespace(temporal_rule_baselines=rules, target_col="value", origin_col="issue",
                             target_on_col="target_day", available_on_col="publication", group_col="series",
                             history_policy="rolling_observed")
    source = _clocked([
        ("x", "2019-02-28", "2019-02-28", "2019-02-28", 7),
        ("x", "2020-02-29", "2020-02-29", "2020-02-29", 12),
        ("x", "2020-03-31", "2020-03-31", "2021-03-31" if out_of_order else "2020-03-31", 23),
        ("x", "2021-02-28", "2021-02-28", "2021-02-28", 26),
        ("y", "2020-02-29", "2020-02-29", "2020-02-29", 50),
    ])
    evaluation = _clocked([("x", date, date, date, 999)
                           for date in ("2021-03-31", "2021-02-28", "2020-02-29")])
    result = predict_temporal_rules(recipe, source, evaluation, fallback=-1)
    np.testing.assert_array_equal(result["temporal:a"], [-1 if out_of_order else 23, 12, 7])
    np.testing.assert_array_equal(result["temporal:b"], [26, -1, -1])


def test_temporal_rules_use_only_mature_prior_same_series_outcomes():
    rules = parse_temporal_rules({
        "previous": {"operation": "lag", "periods": 1},
        "recent": {"operation": "trailing_mean", "periods": 3},
        "aligned": {"operation": "same_weekday_mean", "periods": 2},
    }, chronological=True, task="regression")
    recipe = SimpleNamespace(
        temporal_rule_baselines=rules, target_col="value", origin_col="issue",
        target_on_col="target_day", available_on_col="publication", group_col="series",
        history_policy="rolling_observed",
    )
    source = _clocked([
        ("a", "2026-01-05", "2026-01-06", "2026-01-06", 8),
        ("a", "2026-01-08", "2026-01-09", "2026-01-12", 900),
        ("a", "2026-01-10", "2026-01-11", "2026-01-11", 12),
        ("a", "2026-01-11", "2026-01-12", "2026-01-11", 900),
        ("a", "2026-01-12", "2026-01-13", "2026-01-11", 900),
        ("b", "2026-01-10", "2026-01-11", "2026-01-11", 4),
    ])
    evaluation = _clocked([
        ("b", "2026-01-12", "2026-01-13", "2026-01-12", 999),
        ("a", "2026-01-12", "2026-01-13", "2026-01-12", 999),
        ("c", "2026-01-12", "2026-01-13", "2026-01-12", 999),
    ])
    result = predict_temporal_rules(recipe, source, evaluation, fallback=3.0)
    np.testing.assert_allclose(result["temporal:previous"], [4, 12, 3])
    np.testing.assert_allclose(result["temporal:recent"], [4, 10, 3])
    np.testing.assert_allclose(result["temporal:aligned"], [3, 8, 3])


@pytest.mark.parametrize(("strict", "policy", "first_day"), [
    (False, None, 6), (True, None, 4), (False, "rolling_observed", 4),
])
def test_ordered_series_respect_calendar_gaps_partial_releases_and_source_order(strict, policy, first_day):
    recipe = SimpleNamespace(
        temporal_rule_baselines={"week": {"operation": "lag", "periods": 7},
                                 "last": {"operation": "trailing_mean", "periods": 2},
                                 "aligned": {"operation": "same_weekday_mean", "periods": 2}},
        target_col="value", origin_col="issue", target_on_col="target_day",
        available_on_col="publication", group_col="series", history_policy=policy,
    )
    source = _clocked([
        ("a", "2026-01-14", "2026-01-14", "2026-01-14", 999),
        ("a", "2026-01-05", "2026-01-05", "2026-01-05", 4),
        ("b", "2026-01-05", "2026-01-05", "2026-01-05", 55),
        ("a", "2026-01-05", "2026-01-05", "2026-01-12", 8),
        ("a", "2026-01-07", "2026-01-07", "2026-01-13", 20),
    ])
    evaluation = _clocked([
        ("a", "2026-01-14", "2026-01-14", "2026-01-14", 0),
        ("a", "2026-01-12", "2026-01-12", "2026-01-12", 0),
        ("b", "2026-01-12", "2026-01-12", "2026-01-12", 0),
        ("a", "2026-01-13", "2026-01-13", "2026-01-13", 0),
        ("a", "2026-01-01", "2026-01-01", "2026-01-01", 0),
    ])
    outputs = predict_temporal_rules(recipe, source, evaluation, fallback=-1, strict_history=strict)
    np.testing.assert_array_equal(outputs["temporal:week"], [20, first_day, 55, -1, -1])
    np.testing.assert_array_equal(outputs["temporal:last"], [14, first_day, 55, 6 if first_day == 4 else 14, -1])
    np.testing.assert_array_equal(outputs["temporal:aligned"], [20, first_day, 55, -1, -1])


def test_chronological_group_uses_only_the_agreed_verified_entity_key(tmp_path):
    from harness.pipeline import _execution_config

    data = tmp_path / "sales.csv"
    data.write_text("store,day,region,weekday,sales\n1,2026-01-05,2,1,12\n1,2026-01-06,2,2,16\n"
                    "2,2026-01-06,2,2,20\n", encoding="utf-8")
    column = {"name": "store", "column_profile": {"distinct_count": 2}}
    profile = {"tables": [{"table_id": "main", "rows": 3, "columns": [column]}]}
    target = {"table_id": "main", "column": "sales"}
    grain = [{"table_id": "main", "column": name} for name in ("day", "store")]
    entity = {"status": "materialized", "key": ["store", "day"], "properties": [{"sources": [target]}]}
    package = SimpleNamespace(
        decision_terms={"grain_columns": grain}, ontology={"entities": [entity]},
        agreement={"consultation_receipt": {}, "handoff": {}},
        approved_inputs=["weekday"], feature_available_on={},
    )
    partition = SimpleNamespace(holdout_start="2026-01-10", holdout_sha256="unread", metadata={
        "strategy": "chronological", "outcome_sources": {"sales": target}, "origin_column": "day",
        "target_on_column": None, "target_maturity_days": 0,
    })

    def config(**options):
        return _execution_config(dict(task="regression", **options), package, partition, data, profile=profile)

    automatic = config()
    assert automatic["group_col"] == "store" and automatic["feature_cols"] == ["weekday"]
    assert "group_column" not in partition.metadata
    assert config(group_col="region")["group_col"] == "region"
    assert config(group_col=None)["group_col"] is None
    column["column_profile"]["distinct_count"] = 3
    assert "group_col" not in config()
    column["column_profile"]["distinct_count"] = 2
    assert "group_col" not in config(row_id_col="store")
    package.agreement["handoff"]["excluded_inputs"] = ["main.Store"]
    assert "group_col" not in config()
    package.agreement["handoff"].clear()
    grain[1]["table_id"] = "other"
    assert "group_col" not in config()
    grain[1]["table_id"] = "main"
    entity["key"].append("region")
    assert "group_col" not in config()
