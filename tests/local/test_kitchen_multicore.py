from textwrap import dedent

import pytest


pd = pytest.importorskip("pandas")

from harness.model_lab import kitchen


def _run_native_official_search(tmp_path, monkeypatch, estimator_id, *, batch_dependent=False):
    pytest.importorskip(estimator_id)
    import numpy as np

    from harness.model_lab import referee
    from harness.model_lab.runtime.common import worker_thread_environment

    monkeypatch.setenv("HARNESS_WORKER_THREADS", "2")
    if worker_thread_environment()["MODEL_LAB_NUM_THREADS"] != "2":
        pytest.skip("The official multi-core regression requires two available CPUs")
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))

    catboost = estimator_id == "catboost"
    params = {"iterations" if catboost else "n_estimators": 12, "depth" if catboost else "max_depth": 4}
    native_threads = "model.get_param('thread_count')" if catboost else "model.n_jobs"
    batch_adjustment = " + eval_df['x'].mean()" if batch_dependent else ""
    source = dedent(f"""
        from mlkit import fit_estimator, make_standard_estimator, predict_estimator

        def fit(train_df, target_col, context):
            model = make_standard_estimator({estimator_id!r}, task='regression', params={params!r},
                                            execution_profile='official_reproducible')
            model = fit_estimator(model, train_df[['x', 'z']], train_df[target_col], task='regression',
                                  execution_profile='official_reproducible')
            assert {native_threads} == 2
            return model

        def predict(eval_df, model_state, context):
            assert context['target_col'] not in eval_df.columns
            predictions = predict_estimator(model_state, eval_df[['x', 'z']], task='regression',
                                            execution_profile='official_reproducible')
            return predictions{batch_adjustment}
        """)
    candidate = tmp_path / "candidate.py"
    candidate.write_text(source, encoding="utf-8")
    days = pd.date_range("2025-01-01", periods=16).repeat(32)
    x, z = np.random.default_rng(4).normal(size=(2, len(days)))
    development = pd.DataFrame({"origin": days, "target_on": days, "x": x, "z": z, "y": 4 * x + z ** 2})
    recipe = {
        "task": "regression", "target_col": "y", "split_mode": "chronological",
        "origin_col": "origin", "target_on_col": "target_on", "holdout_start": "2025-01-17",
        "holdout_sha256": "f" * 64, "feature_cols": ["x", "z"],
        "folds": [{"train_end": "2025-01-12", "validation_start": "2025-01-13", "validation_end": "2025-01-14"}],
    }
    return referee.run_development(
        candidate, recipe, development.to_csv(index=False).encode(), tmp_path / "run",
        evaluate_confirmation=False,
    )


@pytest.mark.parametrize("estimator_id", ["lightgbm", "xgboost", "catboost"])
def test_native_multicore_official_search_passes_replay_and_leakage_checks(tmp_path, monkeypatch, estimator_id):
    report = _run_native_official_search(tmp_path, monkeypatch, estimator_id)
    checks = {check["check"]: check for check in report["leakage_checks"]["checks"]}

    assert report["status"] == "QUALIFIED"
    assert report["reproducibility"]["passed"]
    assert report["reproducibility"]["max_error"] <= kitchen.PARITY_TOLERANCE
    assert report["leakage_checks"]["passed"]
    assert checks["repeatability_baseline"]["passed"]
    assert checks["future_mutation"]["applicable"]
    assert checks["batch_and_other_row_mutation"]["applicable"]
    boundary = checks["training_boundary_mutation"]
    assert boundary["model_state_equal"]
    assert boundary["prediction_max_error"] <= kitchen.PARITY_TOLERANCE


def test_native_multicore_official_search_rejects_batch_dependent_predictions(tmp_path, monkeypatch):
    report = _run_native_official_search(tmp_path, monkeypatch, "xgboost", batch_dependent=True)
    checks = {check["check"]: check for check in report["leakage_checks"]["checks"]}

    assert report["status"] == "DISQUALIFIED_LEAKAGE"
    assert report["reproducibility"]["passed"]
    assert checks["training_boundary_mutation"]["passed"]
    assert checks["batch_and_other_row_mutation"]["max_error"] > kitchen.PARITY_TOLERANCE
    assert checks["future_mutation"]["max_error"] > kitchen.PARITY_TOLERANCE
