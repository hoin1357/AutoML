from textwrap import dedent

import pytest


pd = pytest.importorskip("pandas")

from harness.model_lab.kitchen import run_candidate_batches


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

    result = run_candidate_batches(source, train, batches, "y", {})

    assert [values.tolist() for values in result.predictions] == [[0.5, 0.5], [0.5], [0.5]]
    assert result.parity_max_error == 0.0
