import csv
from hashlib import sha256
from pathlib import Path

import pytest

from harness._pipeline_partition import partition_dataset
from harness.model_lab._referee_data import parse_recipe, prepare_frame


pytestmark = pytest.mark.local_contract


def test_deferred_external_partition_requires_preexisting_distinct_file_and_hash(tmp_path, monkeypatch):
    data, held = tmp_path / "dev.csv", tmp_path / "sealed.csv"
    data.write_bytes(b"x,y\n1,10\n")
    held.write_bytes(b"x,y\n2,20\n")
    digest = sha256(held.read_bytes()).hexdigest()
    original = Path.open

    def no_open(path, *args, **kwargs):
        if path == held:
            pytest.fail("Deferred registration opened the sealed CSV")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_open)
    options = dict(target="y", split_mode="kfold", defer_external_holdout=True)
    with pytest.raises(ValueError, match="registered SHA-256"):
        partition_dataset(data, tmp_path / "missing-sha", holdout_path=held, **options)
    with pytest.raises(ValueError, match="matches the sealed holdout"):
        partition_dataset(held, tmp_path / "same-file", holdout_path=held, holdout_sha256=digest, **options)
    part = partition_dataset(data, tmp_path / "run", holdout_path=held, holdout_sha256=digest, **options)
    assert part.holdout_path == held and part.holdout_sha256 == digest
    assert part.metadata["external_holdout_deferred"] is True and part.metadata["holdout_rows"] is None
    assert part.development_path.read_bytes() == data.read_bytes()
    assert not (tmp_path / "run" / "private").exists()


@pytest.mark.parametrize(("mode", "row_id_col", "group_col", "match"), [
    ("kfold", None, None, "share CSV rows"),
    ("kfold", "id", None, "share registered row IDs"),
    ("group_kfold", None, "group", "share registered groups"),
])
def test_deferred_validation_checks_full_raw_development_against_holdout(mode, row_id_col, group_col, match):
    from harness._pipeline_partition import _validate_deferred_external
    from types import SimpleNamespace

    # These raw rows could include Confirmation even if only Search was frozen
    # for a rule. Compare the entire original development ledger.
    development = b"id,group,x,y\n1,a,1,1\n2,b,2,2\n"
    held = b"id,group,x,y\n2,b,2,2\n"
    recipe = SimpleNamespace(auxiliary_target_cols=[], row_id_col=row_id_col, group_col=group_col,
                             split_mode=mode, chronological=False, static_ranking=False, cohort_column=None,
                             holdout_start=None, origin_col=None, target_on_col=None, target_maturity_days=None)
    with pytest.raises(ValueError, match=match):
        _validate_deferred_external(development, held, recipe)


def test_split_clock_uses_values_and_requires_registration_for_ambiguity(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("origin,logged,y\nN,2025-01-01,1\nS,2025-01-02,2\n", encoding="utf-8")
    result = partition_dataset(source, tmp_path / "run", target="y", target_maturity_days=0)
    assert result.time_column == "logged"
    source.write_text("origin,target_on,y\n2025-01-01,2025-01-01,1\n2025-01-02,2025-01-02,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="multiple date"):
        partition_dataset(source, tmp_path / "ambiguous", target="y")
    with pytest.raises(ValueError, match="explicit target_maturity_days"):
        partition_dataset(source, tmp_path / "undeclared", time_column="origin", target="y")


@pytest.mark.parametrize("mode", ["kfold", "stratified_kfold"])
def test_studio_repeated_records_stay_together_in_every_split(tmp_path, mode):
    from harness._pipeline_partition import group_development_copies, index_observations
    from harness.model_lab._referee_data import make_confirmation_folds, make_folds

    source = tmp_path / "source.csv"
    rows = [f"{i},{i % 3},{i}" for i in range(120) for _ in range(1 + i % 4)]
    source.write_text("x,y,duplicate_unit\n" + "\n".join(rows), encoding="utf-8")
    part = index_observations(partition_dataset(source, tmp_path / "run", split_mode="kfold"))
    grouped = group_development_copies(part)
    unit = grouped.metadata["duplicate_unit_col"]
    assert unit == "auto_duplicate_unit" and grouped.metadata["development_duplicate_rows"] > 0
    assert part.holdout_sha256 == grouped.holdout_sha256
    document = dict(task="multiclass", target_col="y", feature_cols=["x"], split_mode=mode, n_splits=3,
                    duplicate_unit_col=unit, holdout_sha256=grouped.holdout_sha256, confirmation_fraction=.2)
    recipe = parse_recipe(document)
    all_rows = prepare_frame(grouped.development_path, recipe)
    assert len(all_rows) == grouped.metadata["development_rows"]
    confirmation = make_confirmation_folds(all_rows, recipe)[0]
    search = prepare_frame(grouped.development_path, recipe, search_only=True, preserve_source_rows=True)
    assert search.equals(confirmation.train)
    for fold in [confirmation, *make_folds(search, recipe)]:
        assert set(fold.train.x).isdisjoint(fold.evaluation.x)
    assert sum(len(f.evaluation) for f in make_folds(search, recipe)) == len(search)
    with pytest.raises(ValueError, match="Duplicate units"):
        parse_recipe({**document, "feature_cols": ["x", unit]})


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


@pytest.mark.parametrize("file_type", ["csv", "parquet"])
@pytest.mark.parametrize("declared", [False, True])
def test_supplied_row_ids_do_not_split_duplicate_units_or_break_official_scoring(
    tmp_path, monkeypatch, file_type, declared,
):
    from harness._pipeline_partition import group_development_copies
    from harness.model_lab import referee
    from harness.studio_parquet import prepare_parquet

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    source = tmp_path / "data.csv"
    source.write_text("key,x,y\n" + "".join(
        f"{i:04}-{copy},{i},{(copy if declared else i) % 2}\n"
        for i in range(48) for copy in range(3)
    ))
    if file_type == "parquet":
        disk = tmp_path / "data.parquet"
        prepare_parquet([source], disk)
        source = disk
    options = dict(target="y", duplicate_group_columns=["x"]) if declared else {}
    part = partition_dataset(source, tmp_path / "run", row_id_column="key", split_mode="kfold", **options)
    grouped = group_development_copies(part)
    unit = grouped.metadata["duplicate_unit_col"]
    assert grouped.metadata["development_duplicate_rows"] > 0
    document = dict(task="binary", classes=[0, 1], target_col="y", feature_cols=["x"], row_id_col="key",
                    split_mode="stratified_kfold", confirmation_fraction=.2, n_splits=3,
                    duplicate_unit_col=unit, holdout_sha256=grouped.holdout_sha256)
    recipe = parse_recipe(document)
    development = prepare_frame(grouped.development_path, recipe)
    sealed = prepare_frame(grouped.holdout_path, recipe, holdout=True)
    assert unit not in sealed
    assert set(development.x).isdisjoint(sealed.x)
    confirmation, = referee.make_confirmation_folds(development, recipe)
    search = prepare_frame(grouped.development_path, recipe, search_only=True, preserve_source_rows=True)
    assert search.equals(confirmation.train)
    calibration = referee._calibration_folds(search, recipe)
    assert calibration
    for fold in [confirmation, *referee.make_folds(search, recipe), *calibration]:
        assert set(fold.train.x).isdisjoint(fold.evaluation.x)
        assert unit not in referee.candidate_train(fold.train, recipe, ("x",))
        assert set(fold.train.y) == {0, 1}
    run = tmp_path / "rule"
    recommendation = referee.evaluate_search_rules(document, grouped.development_path)
    referee.freeze_search_rule(document, grouped.development_path, run, expected_recommendation=recommendation)
    receipt = referee.freeze_and_evaluate_holdout(run, grouped.holdout_path, approve_rule=True)
    assert receipt["status"] == "OFFICIAL_HOLDOUT_SCORED"
    with pytest.raises(ValueError, match="explicitly approved"):
        referee.recover_holdout_receipt(run)
    assert referee.recover_holdout_receipt(run, approve_rule=True) == receipt
