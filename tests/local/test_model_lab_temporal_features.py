from datetime import date, timedelta
import math
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from harness.model_lab.transforms import OutcomeHistory, TemporalFeature, add_temporal


def _recipe(features, *, history=None, cutoff="2024-02-01"):
    return SimpleNamespace(
        observation_table="ledger",
        origin="origin",
        available_on="available",
        target_on="target_date",
        target="outcome",
        holdout_start=cutoff,
        temporal_features=[TemporalFeature.model_validate(feature) for feature in features],
        outcome_history=OutcomeHistory.model_validate(history) if history else None,
    )


def _row(target, value):
    origin = date.fromisoformat(target) - timedelta(days=1)
    return {
        ("ledger", "origin"): origin.isoformat(),
        ("ledger", "available"): origin.isoformat(),
        ("ledger", "target_date"): target,
        ("ledger", "outcome"): value,
    }


def test_calendar_cycles_and_elapsed_time_use_scheduled_dates_and_leap_year():
    recipe = _recipe([
        {"column": field, "operation": f"calendar_{field}", "calendar_from": "target_on"}
        for field in ("week_sin", "week_cos", "year_sin", "year_cos")
    ] + [{
        "column": "elapsed", "operation": "calendar_elapsed_days",
        "calendar_from": "target_on", "anchor": "2023-12-31",
    }])
    new_year, leap_day = [_row(day, None) for day in ("2024-01-01", "2024-02-29")]
    add_temporal(recipe, [leap_day, new_year], [])
    assert new_year["model_input", "week_sin"] == 0
    assert new_year["model_input", "week_cos"] == 1
    assert new_year["model_input", "year_sin"] == 0
    assert new_year["model_input", "year_cos"] == 1
    assert leap_day["model_input", "week_sin"] == pytest.approx(math.sin(math.tau * 3 / 7))
    assert leap_day["model_input", "year_cos"] == pytest.approx(math.cos(math.tau * 59 / 366))
    assert leap_day["model_input", "elapsed"] == 60


@pytest.mark.parametrize("feature", [
    {"operation": "calendar_elapsed_days"},
    {"operation": "calendar_week_cos", "anchor": "2024-01-01"},
    {"operation": "date_lag", "source": "outcome"},
    {"operation": "rolling_diff", "source": "outcome", "lag": 1, "window": 2},
])
def test_new_temporal_operations_require_only_their_declared_parameters(feature):
    with pytest.raises(ValidationError):
        TemporalFeature.model_validate({"column": "derived", **feature})


def test_rolling_trend_features_use_two_closed_windows_or_fixed_warmup():
    recipe = _recipe([
        {"column": "diff", "operation": "rolling_diff", "window": 2, "source": "outcome", "fill_value": 0},
        {"column": "ratio", "operation": "rolling_ratio", "window": 2, "source": "outcome", "fill_value": 1},
        {"column": "smooth", "operation": "rolling_ewma", "window": 2, "source": "outcome", "fill_value": 0},
    ], history={"origin_close_basis": "The source closes before the nightly issue."})
    records = [_row(f"2024-01-{i:02}", value) for i, value in enumerate([2, 4, 8, 12, 9999], start=2)]
    add_temporal(recipe, records, [])
    assert records[3]["model_input", "diff"] == 0
    assert records[3]["model_input", "ratio"] == 1
    assert records[4]["model_input", "diff"] == 7
    assert records[4]["model_input", "ratio"] == pytest.approx(10 / 3)
    assert records[4]["model_input", "smooth"] == pytest.approx(8 + (2 / 3) * 4)


def test_exact_lag_and_released_final_history_require_separate_opt_ins():
    features = [
        {"column": "prior_date", "operation": "date_lag", "source": "outcome",
         "lag": 1, "calendar_from": "target_on", "fill_value": -1},
        {"column": "prior_observation", "operation": "lag", "source": "outcome", "lag": 1, "fill_value": -1},
    ]
    outcomes = [("2024-01-02", 10), ("2024-01-03", 20), ("2024-01-05", 40),
                ("2024-01-06", 1000), ("2024-01-07", 5000)]
    declared = {"origin_close_basis": "Daily close before issue", "final_mode": "rolling"}
    for history, release, expected_exact, expected_latest in (
        (None, False, [-1, -1, -1, -1, -1], [-1, -1, 20, 20, 40]),
        (declared, False, [-1, 10, -1, 40, -1], [-1, 10, 20, 40, 40]),
        (declared, True, [-1, 10, -1, 40, 1000], [-1, 10, 20, 40, 1000]),
    ):
        records = [_row(*item) for item in outcomes]
        recipe = _recipe(features, history=history, cutoff="2024-01-06")
        add_temporal(recipe, records, [], include_final_history=release)
        assert [r["model_input", "prior_date"] for r in records] == expected_exact
        assert [r["model_input", "prior_observation"] for r in records] == expected_latest

