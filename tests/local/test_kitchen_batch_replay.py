import json
import struct
from textwrap import dedent

import pytest


pd = pytest.importorskip("pandas")

from harness.model_lab import kitchen


def test_replay_keeps_candidate_globals_and_model_state_batch_local():
    source = dedent("""
        import numpy as np

        calls = []

        class State:
            def __init__(self, score):
                self.score = score

        def fit(train_df, target_col, context):
            return State(train_df[target_col].mean())

        def predict(eval_df, model_state, context):
            score = model_state.score + len(calls)
            calls.append(1)
            model_state.score += 10
            return np.full(len(eval_df), score)
        """)
    train = pd.DataFrame({"x": [2, 4], "y": [0.0, 1.0]})
    batches = [(pd.DataFrame({"x": values}), {}) for values in ([5, 6], [7], [8])]

    result = kitchen.run_candidate_batches(source, train, batches, "y", {})

    assert [values.tolist() for values in result.predictions] == [[0.5, 0.5], [0.5], [0.5]]
    assert result.parity_max_error == 0.0


def test_prediction_tolerance_does_not_relax_worker_blend_weight_validation(monkeypatch):
    source = dedent("""
        def fit(train_df, target_col, context):
            return None

        def predict(eval_df, model_state, context):
            return [0.] * len(eval_df)
        """)
    response = json.dumps({"predictions": [[0.0]], "blend_weights": [0.5, 0.500001]}).encode()
    monkeypatch.setattr(kitchen, "run_worker", lambda *_args: struct.pack("!Q", len(response)) + response)
    train = pd.DataFrame({"x": [0.0], "y": [0.0]})

    with pytest.raises(kitchen.KitchenExecutionError, match="invalid response"):
        kitchen.run_candidate_batches(source, train, [(train[["x"]], {})], "y", {}, verify_parity=False)
