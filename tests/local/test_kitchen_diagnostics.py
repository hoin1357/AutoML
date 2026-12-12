"""Exercise safe kitchen failures across the worker and design feedback boundaries."""

import hashlib
import io
import json
import pickle
import struct
import subprocess
import sys
from types import ModuleType

import pandas as pd
import pytest

from harness.model_lab import _kitchen_sandbox, _kitchen_worker, kitchen, referee
from harness.model_lab.orchestration import DesignBudget, IterativeDesignController
from harness.model_lab.orchestration.context import safe_error_fields
from harness.model_lab.runtime import linux
from harness.model_lab.runtime.common import SandboxError
from test_design_controller import PROMPTS, Transport, inputs, turn


pytestmark = pytest.mark.local_contract

TIMEOUT = "The candidate exceeded its kitchen timeout."
RESPONSE_LIMIT = "The kitchen response exceeded its size limit."
LIGHTGBM_SUMMARY = "LightGBM reported an error during candidate execution."
PRIVATE_ROW = "private_customer_row"
PRIVATE_PATH = "C:/private/workers/lightgbm-test.py"
PRIVATE_TOKEN = "test_credential_value"
PRIVATE_DETAILS = f"{PRIVATE_ROW} {PRIVATE_PATH} {PRIVATE_TOKEN}"
SOURCE = """\
def fit(train_df, target_col, context):
    return {}

def predict(eval_df, model_state, context):
    return eval_df['x']
"""
FRAMEWORK_SOURCE = """\
from lightgbm.basic import fit_model

def fit(train_df, target_col, context):
    return fit_model(train_df, 'candidate_literal_to_redact')

def predict(eval_df, model_state, context):
    return fit_model(eval_df, 'candidate_literal_to_redact')
"""


@pytest.fixture
def design_inputs(inputs, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(inputs[3].parent / "diagnostics-ledger"))
    monkeypatch.setattr(_kitchen_sandbox, "installed_runtime_modules", lambda modules: tuple(modules))
    monkeypatch.setattr(kitchen, "run_worker", linux.run_worker)
    monkeypatch.setattr(linux, "_runtime", lambda: ((), "/usr/bin/python3"))
    monkeypatch.setattr(linux, "_sandbox_command", lambda *args, **kwargs: ("bwrap",))
    pd.DataFrame({"x": range(60), "outcome": range(60), "group": [i // 3 for i in range(60)]}).to_csv(
        inputs[2], index=False,
    )
    return inputs


def candidate_feedback(inputs, action, source):
    contract = inputs[1]
    request = turn(contract, action, implementation_kind="custom", custom={"reason": "test", "source_code": source})
    transport = Transport([request, turn(contract, "stop_and_promote")])
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, budget=DesignBudget(max_turns=2))
    result = controller.run(*inputs)
    assert result["failed_attempts"] == 1
    return transport.contexts[1]["feedback"][-1]


def assert_private_details_absent(record):
    text = json.dumps(record)
    for private in (PRIVATE_ROW, PRIVATE_PATH, PRIVATE_TOKEN, "candidate_literal_to_redact"):
        assert private not in text


def frame_response(metadata):
    data = json.dumps(metadata).encode()
    return struct.pack("!Q", len(data)) + data


@pytest.mark.parametrize(("action", "stage", "phase"), [
    ("submit_candidate", "search", "official_fit"),
    ("screen_candidate", "quick_screen", "anchor_fit"),
])
@pytest.mark.parametrize(("failure", "reason", "message"), [
    pytest.param("timeout", "kitchen_timeout", TIMEOUT, id="timeout"),
    pytest.param("runtime_response_limit", "kitchen_response_too_large", RESPONSE_LIMIT, id="runtime-response-limit"),
    pytest.param("worker_response_limit", "kitchen_response_too_large", RESPONSE_LIMIT, id="worker-response-limit"),
])
def test_runtime_failures_reach_design_feedback(design_inputs, monkeypatch, action, stage, phase,
                                                failure, reason, message):
    stages = []

    def subprocess_run(command, *, input, stdout, timeout, **kwargs):
        stages.append(pickle.loads(input)["diagnostic_stage"])
        if failure == "timeout":
            raise subprocess.TimeoutExpired([*command, PRIVATE_PATH], timeout, output=PRIVATE_DETAILS)
        if failure == "worker_response_limit":
            stdout.write(frame_response({"error": "ResponseTooLarge"}))
        else:
            stdout.write(PRIVATE_DETAILS.encode())
        return subprocess.CompletedProcess(command, 0)

    if failure == "runtime_response_limit":
        monkeypatch.setattr(linux, "MAX_RESPONSE_BYTES", 8)
    monkeypatch.setattr(linux.subprocess, "run", subprocess_run)
    feedback = candidate_feedback(design_inputs, action, SOURCE)

    assert stages == [stage]
    assert feedback["action"] == action and feedback["status"] == "rejected"
    assert feedback["code"] == "candidate_execution_failed"
    assert feedback["reason_code"] == reason and feedback["candidate_error_message"] == message
    assert feedback["phase"] == phase and feedback["fold_id"] == "fold-1"
    assert feedback["worker_mode"] == "fit"
    assert "candidate_traceback" not in feedback and "traceback" not in feedback
    assert_private_details_absent(feedback)


@pytest.fixture
def lightgbm_worker(monkeypatch):
    package = ModuleType("lightgbm")
    package.__path__ = []
    basic = ModuleType("lightgbm.basic")
    basic.details = PRIVATE_DETAILS
    package.basic = basic
    exec(compile("class LightGBMError(Exception): pass\n"
                 "def fit_model(frame, setting):\n"
                 "    raise LightGBMError(details)\n", PRIVATE_PATH, "exec"), basic.__dict__)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, basic.__name__, basic)
    monkeypatch.setitem(sys.modules, "candidate_pipeline", ModuleType("candidate_pipeline"))

    def worker(payload, timeout, **kwargs):
        pipe = io.BytesIO(payload)
        request = pickle.load(pipe)
        stage = request["diagnostic_stage"]
        with pytest.raises(basic.LightGBMError) as caught:
            _kitchen_worker.execute(request, pipe)
        metadata = _kitchen_worker._failure_metadata(caught.value, stage, request["source"])
        assert_private_details_absent(metadata)
        if stage in ("search", "quick_screen"):
            assert metadata["candidate_error_message"] == LIGHTGBM_SUMMARY
        else:
            assert "candidate_error_message" not in metadata
        return frame_response(metadata)

    monkeypatch.setattr(kitchen, "run_worker", worker)


@pytest.mark.parametrize(("action", "phase"), [
    ("submit_candidate", "official_fit"), ("screen_candidate", "anchor_fit"),
])
def test_framework_failure_reaches_design_feedback(design_inputs, lightgbm_worker, action, phase):
    feedback = candidate_feedback(design_inputs, action, FRAMEWORK_SOURCE)

    assert feedback["code"] == "candidate_execution_failed"
    assert feedback["phase"] == phase and feedback["fold_id"] == "fold-1"
    assert feedback["error_type"] == feedback["candidate_error_type"] == "LightGBMError"
    assert feedback["candidate_error_message"] == LIGHTGBM_SUMMARY
    trace = feedback["candidate_traceback"]
    assert trace == feedback["traceback"]
    frames = [line for line in trace.splitlines() if line.startswith("  File ")]
    assert any(line.endswith(", in fit") for line in frames)
    assert all(line.startswith('  File "candidate_pipeline.py", line ') for line in frames)
    assert "return fit_model(train_df, '<redacted>')" in trace
    assert trace.endswith(f"LightGBMError: {LIGHTGBM_SUMMARY}")
    assert_private_details_absent(feedback)


@pytest.mark.parametrize("stage", ["confirmation", "holdout"])
@pytest.mark.parametrize("failure", ["kitchen_timeout", "kitchen_response_too_large", "framework"])
def test_private_stages_export_no_kitchen_diagnostics(monkeypatch, request, stage, failure):
    if failure == "framework":
        request.getfixturevalue("lightgbm_worker")
        source = FRAMEWORK_SOURCE
    else:
        def worker(*args, **kwargs):
            raise SandboxError(PRIVATE_DETAILS, reason_code=failure)

        monkeypatch.setattr(kitchen, "run_worker", worker)
        source = SOURCE
    frame = pd.DataFrame({"x": [1., 2.], "y": [2., 4.]})

    with kitchen._exception_diagnostics(stage), pytest.raises(kitchen.KitchenExecutionError) as caught:
        if stage == "confirmation":
            kitchen.run_candidate(source, frame, frame[["x"]], "y", {})
        else:
            kitchen.predict_frozen(source, pickle.dumps({}), frame[["x"]], "y", {})

    assert safe_error_fields(caught.value, source) == {}
    assert str(caught.value) == "Candidate execution failed."
    assert caught.value.reason_code is None
    assert caught.value.candidate_error_type is None
    assert caught.value.candidate_error_message is None
    assert caught.value.candidate_traceback is None


@pytest.mark.parametrize("stage", ["confirmation", "holdout"])
def test_referee_keeps_sandbox_failure_private(tmp_path, monkeypatch, stage):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    candidate = tmp_path / "candidate.py"
    candidate.write_text(SOURCE, encoding="utf-8")
    development, holdout = tmp_path / "development.csv", tmp_path / "holdout.csv"
    pd.DataFrame({"x": range(60), "y": range(60), "group": [i // 3 for i in range(60)]}).to_csv(
        development, index=False,
    )
    pd.DataFrame({"x": [60, 61, 62], "y": [60, 61, 62], "group": [100] * 3}).to_csv(holdout, index=False)
    recipe = {
        "task": "regression", "target_col": "y", "feature_cols": ["x"],
        "split_mode": "group_kfold", "group_col": "group", "n_splits": 3, "confirmation_fraction": .2,
        "gate": {"mean_max": 1., "worst_max": 2., "min_gain": 0.},
        "holdout_sha256": hashlib.sha256(holdout.read_bytes()).hexdigest(),
    }

    def worker(payload, timeout, **kwargs):
        pipe = io.BytesIO(payload)
        request = pickle.load(pipe)
        if request["diagnostic_stage"] == stage:
            raise SandboxError(PRIVATE_DETAILS, reason_code="kitchen_timeout")
        if request["mode"] == "fit":
            batches, model = pickle.load(pipe), b"synthetic-model"
        else:
            batches, model = request["batches"], b""
        return frame_response({"predictions": [batch["x"].tolist() for batch, _ in batches]}) + model

    monkeypatch.setattr(kitchen, "run_worker", worker)
    search, confirmation = tmp_path / "search", tmp_path / "confirmation"
    result = referee.run_development(candidate, recipe, development, search, evaluate_confirmation=False)
    assert result["search_qualified"]
    result = referee.run_development(candidate, recipe, development, confirmation, search_run_dir=search)
    if stage == "confirmation":
        assert result["confirmation"]["status"] == "CANDIDATE_EVALUATION_FAILED"
        assert result["confirmation"]["passed"] is False
        assert_private_details_absent(result["confirmation"])
        assert TIMEOUT not in json.dumps(result["confirmation"])
    else:
        assert result["confirmation"]["passed"] is True
        with pytest.raises(kitchen.KitchenExecutionError, match="^Candidate execution failed\\.$") as caught:
            referee.freeze_and_evaluate_holdout(confirmation, holdout)
        assert safe_error_fields(caught.value, SOURCE) == {}
