from datetime import date

import pytest

from harness.model_lab.folds import draft_folds


pytest.importorskip("sklearn")


def test_draft_folds_groups_duplicate_origins_and_uses_inclusive_boundaries():
    origins = ["2026-01-29", "2026-01-01", "2026-01-22", "2026-01-15", "2026-02-05", "2026-01-08", "2026-01-15"]

    folds = draft_folds(origins, n_splits=2, test_size=2)

    assert folds == [
        {
            "fold_id": "fold-1", "train_end": "2026-01-14",
            "validation_start": "2026-01-15", "validation_end": "2026-01-22",
        },
        {
            "fold_id": "fold-2", "train_end": "2026-01-28",
            "validation_start": "2026-01-29", "validation_end": "2026-02-05",
        },
    ]
    assert sum(folds[0]["validation_start"] <= origin <= folds[0]["validation_end"] for origin in origins) == 3


def test_draft_folds_embargo_counts_calendar_days_for_irregular_origins():
    origins = [date(2026, 1, 1), "2026-01-07", "2026-01-20", "2026-02-06", "2026-02-08"]

    folds = draft_folds(origins, n_splits=2, test_size=1, embargo_days=4)

    assert [(fold["train_end"], fold["validation_start"], fold["validation_end"]) for fold in folds] == [
        ("2026-02-01", "2026-02-06", "2026-02-06"),
        ("2026-02-03", "2026-02-08", "2026-02-08"),
    ]


def test_draft_folds_rejects_dates_without_maturable_training_labels():
    with pytest.raises(ValueError, match="No training outcome can mature before fold 1"):
        draft_folds(["2026-01-01", "2026-01-02", "2026-01-03"], n_splits=2, test_size=1)


def test_draft_folds_rejects_noncanonical_date():
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        draft_folds(["2026-01-01T00:00:00"], n_splits=2, test_size=1)
