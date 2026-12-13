"""Exercise the desktop learner without an AI service or a CUDA dependency."""

import csv
import json
from pathlib import Path

import duckdb
import pytest

from harness import studio_large_model as large


pytestmark = pytest.mark.local_contract


@pytest.fixture
def tables(tmp_path, monkeypatch):
    monkeypatch.setattr(large, "_ROUNDS", 12)
    monkeypatch.setattr(large, "_resources", lambda width: (2**30, 2, 1))
    monkeypatch.setattr(large, "_gpu_memory", lambda: 0)
    train = tmp_path / "train.parquet"
    test = tmp_path / "test.parquet"
    with duckdb.connect() as db:
        for path, start, end, flag in [(train, 0, 9500, ", i >= 7000 AS __studio_valid"),
                                       (test, 9500, 12000, "")]:
            db.execute(f"""
                COPY (SELECT (i % 50)::varchar AS "구매 수량", (3 * (i % 50))::varchar AS sales,
                             ((i % 50 >= 25)::int)::varchar AS approved,
                             CASE WHEN i % 3 = 0 THEN 'NY' ELSE '0' END AS city,
                             CASE WHEN i % 10 = 0 THEN NULL ELSE '2024-07-31' END AS day
                             {flag} FROM range({start}, {end}) t(i))
                TO ? (FORMAT PARQUET)""", [str(path)])
    return train, test, tmp_path / "모델"


def fit(tables, binary=False, progress=lambda msg: None):
    return large.fit_large(*tables, target="approved" if binary else "sales",
                           features=["구매 수량", "city", "day"],
                           task="binary" if binary else "regression", progress=progress)


def test_screen_refit_and_predict_order(tables, tmp_path):
    train, test, output = tables
    messages = []
    result = fit(tables, progress=messages.append)
    assert result["train_rows"] == 9500 and result["holdout_rows"] == 2500
    assert result["screening_rows"] == 2048 and result["validation_rows"] == 512
    assert result["device"] == "cpu" and result["metric"] == "mae"
    assert result["score"] < result["baseline_score"] == pytest.approx(37.5)
    assert len(result["candidates"]) == 2
    assert {p.name for p in output.iterdir()} == {"encoder.json", "model.ubj"}
    assert json.loads((output / "encoder.json").read_text("utf8"))["kinds"] == ["number", "category", "date"]
    assert sum(m.startswith("독립 평가") for m in messages) == 2
    data = tmp_path / "to_predict.csv"
    dest = tmp_path / "results.csv"
    data.write_text("day,구매 수량,city\n,45,서울\n2024-07-31,2,NY\n", encoding="utf-8-sig")
    assert large.predict_large(output, data, dest) == 2
    a, b = csv.DictReader(dest.read_text().splitlines())
    assert float(a["prediction"]) > float(b["prediction"])
    previous = dest.read_bytes()
    data.write_text("day,구매 수량,city,sales\n,45,NY,12\n", encoding="utf8")
    with pytest.raises(ValueError):
        large.predict_large(output, data, dest)
    assert dest.read_bytes() == previous


def test_binary_cuda_failure_retries_cpu(tables, monkeypatch):
    train = large.xgb.train
    attempted = []

    def limited(params, *args, **kwargs):
        attempted.append(params["device"])
        if params["device"] == "cuda":
            raise large.xgb.core.XGBoostError("insufficient memory")
        return train(params, *args, **kwargs)

    monkeypatch.setattr(large, "_gpu_memory", lambda: 2**33)
    monkeypatch.setattr(large.xgb, "train", limited)
    result = fit(tables, binary=True)
    assert attempted[-2:] == ["cuda", "cpu"] and result["device"] == "cpu"
    assert result["metric"] == "log_loss" and result["score"] < result["baseline_score"]


def test_cpu_external_memory_cleans_pages(tables, monkeypatch):
    monkeypatch.setattr(large, "_resources", lambda width: (2**20, 2, 1))
    original = Path.cwd()
    result = fit(tables)
    assert result["storage"] == "external" and result["train_rows"] == 9500
    assert result["score"] < result["baseline_score"]
    assert Path.cwd() == original
    assert {p.name for p in tables[2].iterdir()} == {"encoder.json", "model.ubj"}


@pytest.mark.parametrize("external", [False, True])
def test_cancel_training_does_not_publish_model(tables, monkeypatch, external):
    if external:
        monkeypatch.setattr(large, "_resources", lambda width: (2**20, 2, 1))
    def stop(message):
        if message.startswith("전체 학습 중"):
            raise RuntimeError("cancel")

    with pytest.raises(RuntimeError, match="cancel"):
        fit(tables, progress=stop)
    assert not list(tables[2].iterdir())


def test_refuse_target_leakage_or_invalid_binary_labels(tables):
    with pytest.raises(ValueError, match="대상"):
        large.fit_large(*tables, target="sales", features=["Sales"], task="regression", progress=print)
    with pytest.raises(ValueError, match="이진"):
        large.fit_large(*tables, target="sales", features=["city"], task="binary", progress=print)
    with pytest.raises(ValueError, match="분리"):
        fit((tables[0], tables[0], tables[2]))
