import io

import numpy as np
import pytest

from harness.model_lab._kitchen_worker import _model_artifact


def test_grid_search_state_fingerprint_keeps_scores_params_and_candidate_state():
    joblib = pytest.importorskip("joblib")
    model_selection = pytest.importorskip("sklearn.model_selection")
    linear_model = pytest.importorskip("sklearn.linear_model")
    x = np.arange(12).reshape(-1, 1)
    search = model_selection.GridSearchCV(linear_model.Ridge(), {"alpha": [.1, 1.]}, cv=2).fit(x, 3 * x[:, 0])
    candidate_state = {"model": search, "mean_fit_time": 1.}
    raw, original = _model_artifact(candidate_state)
    search.cv_results_["mean_fit_time"] += 10
    search.refit_time_ += 10
    changed, same = _model_artifact(candidate_state)

    assert raw != changed and original == same
    reloaded = joblib.load(io.BytesIO(changed))["model"]
    np.testing.assert_array_equal(reloaded.cv_results_["mean_fit_time"], search.cv_results_["mean_fit_time"])
    assert reloaded.refit_time_ == search.refit_time_

    scores = search.cv_results_["mean_test_score"]
    search.cv_results_["mean_test_score"] = scores + 1.
    assert _model_artifact(candidate_state)[1] != original
    search.cv_results_["mean_test_score"] = scores
    params = search.best_params_
    search.best_params_ = {"alpha": 5.}
    assert _model_artifact(candidate_state)[1] != original
    search.best_params_ = params
    assert _model_artifact(candidate_state)[1] == original
    candidate_state["mean_fit_time"] = 999.
    assert _model_artifact(candidate_state)[1] != original


def test_catboost_state_fingerprint_ignores_only_volatile_model_metadata():
    catboost = pytest.importorskip("catboost")
    joblib = pytest.importorskip("joblib")
    x = np.arange(12).reshape(-1, 1)
    model = catboost.CatBoostRegressor(iterations=5, verbose=False, allow_writing_files=False,
                                     thread_count=1).fit(x, 3 * x[:, 0])
    raw, original = _model_artifact([model])
    model.get_metadata()["model_guid"] = "different-model-guid"
    model.get_metadata()["train_finish_time"] = "different-train-finish-time"
    changed, same = _model_artifact([model])

    assert raw != changed and original == same
    assert model.get_metadata()["model_guid"] == "different-model-guid"
    assert joblib.load(io.BytesIO(changed))[0].get_metadata()["model_guid"] == "different-model-guid"
    model.set_scale_and_bias(1., 9.)
    assert _model_artifact([model])[1] != original
