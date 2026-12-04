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
