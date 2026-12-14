"""Session-specific fitting budgets and safe feedback for the model designer."""

from contextvars import Context
import io
import pickle
import struct
from types import SimpleNamespace

import pytest

from harness import _resources
from harness.model_lab import _kitchen_worker, kitchen
from harness.model_lab.runtime import common, windows


pytestmark = pytest.mark.local_contract


def test_memory_budget_bounds_batches_and_keeps_ordinary_folds(monkeypatch):
    monkeypatch.setattr(_resources.psutil, "cpu_count", lambda logical: 16)
    monkeypatch.setattr(_resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=16_000_000_000))
    normal = _resources.plan_resources(300_000, 10, size_bytes=30_000_000)
    assert not normal.use_disk and normal.screen_rows == 300_000
    assert _resources.plan_resources(500_001, 2).use_disk
    assert _resources.plan_resources(1_000, 5, size_bytes=70_000_001).use_disk
    monkeypatch.setattr(_resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=400_000_000))
    tight = _resources.plan_resources(300_000, 10, size_bytes=30_000_000)
    wide = _resources.plan_resources(300_000, 200)
    assert tight.use_disk and 1 <= tight.threads < normal.threads
    assert 0 < wide.batch_rows < tight.batch_rows < normal.batch_rows
    assert 0 < wide.screen_rows < tight.screen_rows < normal.screen_rows


@pytest.mark.parametrize("profile", [common.OFFICIAL_REPRODUCIBLE, common.SCREEN_FAST])
def test_worker_cap_is_local_and_keeps_stricter_limits(monkeypatch, tmp_path, profile):
    monkeypatch.setattr(common.os, "process_cpu_count", lambda: 12, raising=False)
    monkeypatch.setenv("HARNESS_WORKER_THREADS", "7")
    with common.worker_thread_budget(3):
        assert set(common.worker_thread_environment(profile).values()) == {"3"}
        assert windows._worker_environment(tmp_path, profile)["MODEL_LAB_NUM_THREADS"] == "3"
        assert set(Context().run(common.worker_thread_environment, profile).values()) == {"7"}
        with common.worker_thread_budget(5):
            assert set(common.worker_thread_environment(profile).values()) == {"3"}
        with pytest.raises(RuntimeError), common.worker_thread_budget(1):
            assert set(common.worker_thread_environment(profile).values()) == {"1"}
            raise RuntimeError("failed run")
        assert set(common.worker_thread_environment(profile).values()) == {"3"}
        monkeypatch.setenv("HARNESS_WORKER_THREADS", "2")
        assert set(common.worker_thread_environment(profile).values()) == {"2"}
        monkeypatch.setenv("HARNESS_WORKER_THREADS", "7")
    assert set(common.worker_thread_environment(profile).values()) == {"7"}


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_worker_cap_rejected(limit):
    with pytest.raises(ValueError), common.worker_thread_budget(limit):
        pass


@pytest.mark.parametrize("source,error,hint", [
    ("raise MemoryError('private_data')", MemoryError, "ran out of memory"),
    ("from mlkit import make_standard_estimator\n"
     "make_standard_estimator('xgboost', task='regression', params={'device': 'private_data'})",
     ValueError, "CPU estimators"),
])
def test_resource_feedback_is_fixed_and_only_for_research(source, error, hint):
    with pytest.raises(error) as failure:
        exec(compile(source, "candidate_pipeline.py", "exec"), {})
    for stage in ("search", "quick_screen"):
        report = _kitchen_worker._failure_metadata(failure.value, stage, source)
        message = report["candidate_error_message"]
        assert hint in message and "private_data" not in message
        assert _kitchen_worker.safe_exception_message(report["error"], message, source=source) == message
    for stage in ("confirmation", "holdout"):
        assert _kitchen_worker._failure_metadata(failure.value, stage, source) == {"error": "Exception"}


def test_fit_keeps_evaluation_batches_in_a_separate_pickle(monkeypatch):
    shared = ["data"]
    payload = {"mode": "fit", "train": shared, "batches": [shared, ["evaluation"]]}

    def inspect_wire(data, timeout):
        stream = io.BytesIO(data)
        head = pickle.load(stream)
        assert head == {"mode": "fit", "train": shared, "diagnostic_stage": None}
        assert pickle.load(stream) == payload["batches"]
        assert not stream.read()
        response = b'{"predictions":[]}'
        return struct.pack("!Q", len(response)) + response

    monkeypatch.setattr(kitchen, "run_worker", inspect_wire)
    kitchen._request(payload, 1)


def test_worker_releases_owned_training_frame_before_evaluation(monkeypatch):
    import pandas as pd
    from harness.model_lab.components import _importance

    source = """
def fit(train_df, target_col, context):
    return {"mean": train_df[target_col].mean()}
def predict(eval_df, model_state, context):
    return eval_df["x"] + model_state["mean"]
"""
    request = {
        "source": source, "mode": "fit", "target_col": "y", "collect_feature_importance": True,
        "context": {"auxiliary_target_cols": ["aux"]},
        "train": pd.DataFrame({"x": [1, 2], "aux": [4, 5], "y": [1, 3]}),
    }

    class EvaluationStream(io.BytesIO):
        def read(self, size=-1):
            assert "train" not in request
            return super().read(size)

    monkeypatch.setattr(_importance, "native_feature_importance", lambda state, cols: list(cols))
    stream = EvaluationStream(pickle.dumps([(pd.DataFrame({"x": [4, 9]}), {})]))
    result, model = _kitchen_worker.execute(request, stream, release_train=True)
    assert model and result["predictions"] == [[6., 11.]]
    assert result["feature_importance"] == ["x"]
