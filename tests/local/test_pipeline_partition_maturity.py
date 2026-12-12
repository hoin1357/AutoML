import csv

import pytest

from harness._pipeline_partition import partition_dataset
from harness.model_lab._referee_data import parse_recipe, prepare_frame


pytestmark = pytest.mark.local_contract


def test_duplicate_inputs_keep_all_labels_on_one_side_and_ignore_outcome_changes(tmp_path):
    source = tmp_path / "source.csv"
    rows = [f"{i},{i % 5},{i % 2},{i}" for i in range(20)]
    options = dict(target="y", row_id_column="id", duplicate_group_columns=["x"])
    source.write_text("id,x,y,post\n" + "\n".join(rows), encoding="utf-8")
    result = partition_dataset(source, tmp_path / "run", **options)
    held = list(csv.DictReader(result.holdout_path.read_text(encoding="utf-8").splitlines()))
    assert len(held) == 4 and {r["y"] for r in held} == {"0", "1"}
    assert len({r["x"] for r in held}) == 1
    assert result.metadata["overlap_columns"] == ["x"]
    assert result.metadata["overlapping_holdout_rows"] == 0

    changed = [f"{i},{i % 5},0,changed" for i in reversed(range(20))]
    source.write_text("id,x,y,post\n" + "\n".join(changed), encoding="utf-8")
    rerun = partition_dataset(source, tmp_path / "rerun", **options)
    other = csv.DictReader(rerun.holdout_path.read_text(encoding="utf-8").splitlines())
    assert {r["id"] for r in held} == {r["id"] for r in other}


def test_repeated_inputs_reported_by_default_and_rejected_for_registered_groups(tmp_path):
    source, holdout = tmp_path / "dev.csv", tmp_path / "held.csv"
    source.write_text("id,x,y\n1,A,1\n2,B,0\n", encoding="utf-8")
    holdout.write_text("y,id,x\n0,3,A\n0,4,A\n1,5,C\n", encoding="utf-8")
    options = dict(target="y", row_id_column="id", holdout_path=holdout)
    result = partition_dataset(source, tmp_path / "run", **options)
    assert result.metadata["overlapping_holdout_rows"] == 2
    assert result.holdout_path.read_bytes() == holdout.read_bytes()
    with pytest.raises(ValueError, match="share inputs"):
        partition_dataset(source, tmp_path / "rejected", **options, duplicate_group_columns=["x"])
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("columns", [[], ["x", "x"], ["y"], ["id"], ["absent"], "x"])
def test_duplicate_grouping_requires_unique_predictor_names(tmp_path, columns):
    source = tmp_path / "source.csv"
    source.write_text("id,x,y\n1,A,1\n2,B,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate_group_columns"):
        partition_dataset(source, tmp_path / "run", target="y", row_id_column="id", duplicate_group_columns=columns)


@pytest.mark.parametrize("forged_column", [False, True])
def test_chronological_reservation_rejects_undeclared_settlement(tmp_path, forged_column):
    source = tmp_path / "source.csv"
    source.write_text(
        "origin,y,_harness_target_on\n2025-01-01,99,2025-01-01\n2025-01-02,1,2025-01-02\n"
        if forged_column else "origin,y\n2025-01-01,99\n2025-01-02,1\n",
        encoding="utf-8",
    )
    run = tmp_path / "run"
    options = {"target_on_column": "_harness_target_on"} if forged_column else {}
    message = "reserved outcome clock" if forged_column else "explicit target_maturity_days"
    with pytest.raises(ValueError, match=message):
        partition_dataset(source, run, target="y", **options)
    assert not run.exists()


@pytest.mark.parametrize(("days", "excluded", "eligible"), [(0, 0, 3), (2, 1, 2)])
def test_partition_maturity_is_relative_to_decision_origin(tmp_path, days, excluded, eligible):
    source = tmp_path / "source.csv"
    source.write_text(
        "origin,cohort,y\n"
        "2025-01-01,2025-01-02,1\n2025-01-02,2025-01-03,2\n"
        "2025-01-03,2025-01-04,99\n2025-01-04,2025-01-05,100\n",
        encoding="utf-8",
    )
    result = partition_dataset(
        source, tmp_path / "run", target="y", origin_column="origin", time_column="cohort",
        target_maturity_days=days, holdout_start="2025-01-05",
    )
    assert result.metadata["target_maturity_days"] == days
    assert result.metadata["crossing_rows_excluded"] == excluded
    assert result.metadata["development_rows"] == eligible
    assert result.development_path.read_text(encoding="utf-8").splitlines()[0] == "origin,cohort,y"


def test_referee_rejects_untrusted_legacy_settlement_clock():
    document = {
        "task": "regression", "target_col": "y", "split_mode": "chronological",
        "origin_col": "origin", "target_on_col": "_harness_target_on",
        "holdout_start": "2025-01-05", "holdout_sha256": "a" * 64,
        "folds": [{
            "fold_id": "search", "train_end": "2025-01-02",
            "validation_start": "2025-01-03", "validation_end": "2025-01-04",
        }],
    }
    with pytest.raises(ValueError, match="real target_on_col or explicit target_maturity_days"):
        parse_recipe(document)

    del document["target_on_col"]
    document["target_maturity_days"] = 2
    recipe = parse_recipe(document)
    with pytest.raises(ValueError, match="reserved outcome clock"):
        prepare_frame(b"origin,y,_harness_target_on\n2025-01-03,99,2025-01-03\n", recipe)
    prepared = prepare_frame(b"origin,y\n2025-01-03,99\n", recipe)
    assert prepared["y"].isna().all()
