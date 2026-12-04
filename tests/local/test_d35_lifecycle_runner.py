from datetime import date, datetime, time, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from harness.model_lab._referee_data import candidate_batches, parse_recipe, prepare_frame
from scripts import run_d35_lifecycle as runner


def day_rows(start, end):
    return pd.DataFrame([
        {"service_date": day.isoformat(), "origin": runner.origin(day).isoformat(),
         "target_on": datetime.combine(day + timedelta(days=3), time(), runner.ZONE).isoformat()}
        for day in pd.date_range(start, end).date
    ])


@pytest.mark.parametrize("wave,expected_dev", [(1, 608), (2, 974), (3, 1339)])
def test_recipe_partitions_on_service_day_and_uses_registered_gates(wave, expected_dev):
    doc = runner.build_recipe(wave, "a" * 64, runner.TERMS)
    recipe = parse_recipe(doc)
    year = 2022 + wave
    boundary = date(year, 9, 1)
    assert recipe.holdout_start == runner.origin(boundary)
    assert (boundary - runner.FIRST_DATE).days == expected_dev
    assert (date(year, 12, 31) - boundary).days + 1 == 122
    assert recipe.min_promotion_gain == runner.TERMS["min_promotion_gain"]
    assert set(recipe.secondary_gates) == {"rmse_max", "max_prediction_bin_abs_bias"}
    assert len(recipe.folds) == 3
    assert len(recipe.confirmation_folds) == 2
    assert recipe.folds[-1].validation_end < recipe.confirmation_folds[0].validation_start
    assert not ({"total_rides", "day_type", "rail_boardings"} & set(recipe.feature_cols))
    assert recipe.history_feature_cols == (() if wave == 1 else ("bus",))
    assert ("bus" in recipe.feature_cols) == (wave > 1)


@pytest.mark.parametrize("start,end", [
    ("2023-03-10", "2023-03-14"), ("2024-02-27", "2024-03-02"), ("2025-10-31", "2025-11-05"),
])
def test_service_clock_survives_dst_and_leap_day(start, end):
    rows = day_rows(start, end)
    runner.verify_days(rows, start, end)


@pytest.mark.parametrize("kind", ["missing", "duplicate", "reordered", "origin", "settlement"])
def test_service_clock_rejects_date_or_availability_changes(kind):
    rows = day_rows("2024-03-08", "2024-03-12")
    if kind in {"missing", "duplicate", "reordered"}:
        rows = rows.iloc[{"missing": [0, 1, 2, 4], "duplicate": [0, 1, 2, 2, 4],
                          "reordered": [0, 1, 2, 4, 3]}[kind]]
    else:
        column = "target_on" if kind == "settlement" else "origin"
        rows.loc[0, column] = "2024-03-08T01:00:00+00:00"
    with pytest.raises(ValueError, match="Rows must cover exactly|settlement clock differs"):
        runner.verify_days(rows, "2024-03-08", "2024-03-12")


@pytest.mark.parametrize("wave", [2, 3])
def test_bus_is_visible_only_in_strictly_settled_candidate_history(wave):
    recipe = parse_recipe(runner.build_recipe(wave, "a" * 64, runner.TERMS))
    year = 2022 + wave
    rows = day_rows(f"{year}-09-01", f"{year}-09-07")
    for name in recipe.feature_cols:
        rows[name] = range(1, len(rows) + 1)
    rows["bus_published_at"] = rows["target_on"]
    rows["holiday_published_at"] = "2021-01-01T00:00:00+00:00"
    rows["weather_issued_at"] = pd.to_datetime(rows["origin"], utc=True) - pd.Timedelta(hours=1)
    rows["rail_boardings"] = 1000
    rows["total_rides"] = 1500
    prepared = prepare_frame(rows, recipe, holdout=True)
    batches, _ = candidate_batches(prepared, prepared, recipe, recipe.feature_cols)
    for with_prediction, context in batches:
        assert with_prediction["bus"].isna().all()
        assert not {"total_rides", "rail_boardings", "target_on"} & set(with_prediction)
        visible = context["history_df"]
        as_of = with_prediction["origin"].iat[0]
        assert visible["target_on"].lt(as_of).all()
        assert visible["bus_published_at"].lt(as_of).all()
        assert "total_rides" not in visible
    assert batches[4][1]["history_df"]["bus"].tolist() == [1]


def test_immutable_promotion_policy_is_reused_and_never_changed(tmp_path):
    policy = tmp_path / "promotion-policy.json"
    runner.write_once(policy, runner.TERMS)
    digest = runner.sha256(policy)
    runner.write_once(policy, runner.TERMS)
    with pytest.raises(ValueError, match="artifact changed"):
        runner.write_once(policy, {**runner.TERMS, "min_promotion_gain": 0})
    assert runner.sha256(policy) == digest


@pytest.mark.parametrize("code,message,accepted", [
    (2, "This holdout has already been claimed for its one-time official evaluation.", True),
    (2, "Another error.", False), (1, "This holdout has already been claimed for its one-time official evaluation.", False),
])
def test_duplicate_proof_requires_exact_refusal_and_exit_two(tmp_path, monkeypatch, code, message, accepted):
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=code, stderr=message, stdout="")

    monkeypatch.setattr(runner.subprocess, "run", execute)
    for _ in range(2):
        if accepted:
            assert runner.verify_duplicate_refusal(tmp_path, "run", "holdout.csv")["exit_code"] == 2
        else:
            with pytest.raises(ValueError, match="Expected a one-time"):
                runner.verify_duplicate_refusal(tmp_path, "run", "holdout.csv")
    assert len(calls) == 1


def test_metadata_projection_does_not_load_outcome_columns(tmp_path):
    data = tmp_path / "development.csv"
    rows = day_rows("2024-01-01", "2024-01-02").assign(rail_boardings="opaque until referee")
    rows.to_csv(data, index=False)
    metadata = {"sha256": runner.sha256(data), "rows": 2}
    projected = runner.verified_csv(data, metadata, "2024-01-01", "2024-01-02", metadata_only=True)
    assert projected.columns.tolist() == ["service_date", "origin", "target_on"]
    with pytest.raises(ValueError, match="sealed input changed"):
        runner.verified_csv(data, {**metadata, "sha256": "0" * 64}, "2024-01-01", "2024-01-02", metadata_only=True)
