"""Real Windows Python integration; no WSL, Bubblewrap, live data or API calls."""

import ctypes
from pathlib import Path
import sys
import subprocess
from textwrap import dedent
import time
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import kitchen
from harness.model_lab.runtime import backend_info, select_backend, SandboxError
from harness.model_lab.runtime import backend, windows, windows_job
from harness.model_lab.candidates import assemble_candidate
from harness.model_lab.design_package import build_design_package, build_execution_contract
from test_candidates_assembly import CUSTOM, POSTPROCESSOR, compose, frames, patch, turn
from test_design_package import agreement, config, ontology


pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Real Windows Job Objects required")


@pytest.fixture(autouse=True)
def native_backend(monkeypatch):
    monkeypatch.setenv("HARNESS_KITCHEN_BACKEND", "windows_guarded")


def test_backend_info_and_selection(monkeypatch):
    info = backend_info()
    assert info["backend"] == "windows_guarded" and info["os"] == "win32"
    assert "멀티테넌트 샌드박스가 아님" in info["security_limitations"]
    assert any("Job Object" in item for item in info["protections"])
    monkeypatch.delenv("HARNESS_KITCHEN_BACKEND")
    assert select_backend() == "windows_guarded"
    monkeypatch.setenv("HARNESS_KITCHEN_BACKEND", "auto")
    assert select_backend() == "windows_guarded"
    monkeypatch.setattr(backend.sys, "platform", "linux")
    assert select_backend() == "linux_bwrap"
    monkeypatch.setenv("HARNESS_KITCHEN_BACKEND", "invalid")
    with pytest.raises(SandboxError):
        select_backend()


def test_estimator_helpers_import_and_training_telemetry_native_worker():
    source = '''
from harness.model_lab.components import fit_estimator, predict_estimator, make_standard_estimator
def fit(train_df, target_col, context):
    model = make_standard_estimator('linear_regularized', task='regression')
    fit_estimator(model, train_df[['x']].to_numpy(), train_df[target_col].to_numpy(), task='regression')
    return {'model': model, 'best_params': {'alpha': 1.0}, 'feature_columns': ['x'],
            'tuning': {'trials': [{'params': {'alpha': 1.0}, 'score': 0.2}]},
            'diagnostics': {'loss': 0.2, 'raw_rows': ['private_category']}}
def predict(eval_df, model_state, context):
    return predict_estimator(model_state['model'], eval_df[['x']].to_numpy(), task='regression')
'''
    train = pd.DataFrame({'x': [1., 2., 3., 4.], 'y': [2., 4., 6., 8.]})
    result = kitchen.run_candidate_batches(source, train, [(train.drop(columns='y'), {})], 'y', {})
    assert result.parity_max_error <= 1e-12
    assert result.training_diagnostics == {'best_params': {'alpha': 1.}, 'feature_count': 1,
                                           'tuning': [{'params': {'alpha': 1.}, 'score': .2}],
                                           'diagnostics': {'loss': .2}}


@pytest.mark.parametrize("level", ["compose", "patch", "custom"])
def test_three_levels_train_predict_and_fresh_process_reload(level):
    contract = build_execution_contract(build_design_package(ontology=ontology(), design_agreement=agreement()), config())
    bundle = compose(contract)
    if level == "patch":
        bundle = patch(contract, bundle, ("postprocessor", POSTPROCESSOR))
    elif level == "custom":
        bundle = assemble_candidate(turn(contract, action="submit_candidate", implementation_kind="custom",
                                         custom={"reason": "Two stage model", "source_code": CUSTOM,
                                                 "required_libraries": ["scikit-learn"]}), contract)
    train, evaluation = frames()
    result = kitchen.run_candidate(bundle.source_code, train, evaluation, "outcome", {})
    replay = kitchen.predict_frozen(bundle.source_code, result.model_bytes, evaluation, "outcome", {})
    assert result.model_bytes and result.parity_max_error <= 1e-12
    np.testing.assert_allclose(result.predictions, replay, atol=1e-12, rtol=0)


def test_optuna_category_encoders_execute_and_stdout_is_not_protocol():
    assert windows.installed_windows_modules(["optuna", "category_encoders", "missing_kitchen_library"]) == (
        "optuna", "category_encoders")
    source = '''
import optuna
import category_encoders as ce
from sklearn.linear_model import Ridge
def fit(train_df, target_col, context):
    print('한글 출력\\r\\n프로토콜과 분리')
    encoder = ce.OrdinalEncoder(cols=['category'])
    values = encoder.fit_transform(train_df[['category', 'x']])
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(lambda trial: trial.suggest_float('alpha', 0.1, 1.0), n_trials=2)
    return encoder, Ridge(alpha=study.best_params['alpha']).fit(values, train_df[target_col])
def predict(eval_df, model_state, context):
    print('candidate noise')
    encoder, model = model_state
    return model.predict(encoder.transform(eval_df[['category', 'x']]))
'''
    train = pd.DataFrame({"x": [1., 2., 3., 4.], "category": ["가", "나", "가", "나"], "y": [2., 4., 6., 8.]})
    result = kitchen.run_candidate(source, train, train.drop(columns="y"), "y", {})
    assert result.parity_max_error <= 1e-12


def _raw_candidate(source, timeout=30):
    # Deliberately bypass AST ONLY to exercise the independent runtime guards.
    train = pd.DataFrame({"x": [1., 2.], "y": [2., 4.]})
    return kitchen._request({"mode": "fit", "source": source, "train": train, "target_col": "y",
                             "context": {}, "batches": [(train.drop(columns="y"), {})]}, timeout)


def _source(body):
    return "def fit(train_df, target_col, context):\n" + "\n".join(
        "    " + line for line in dedent(body).strip().splitlines()
    ) + "\n    return {}\ndef predict(eval_df, model_state, context):\n    return [1.] * len(eval_df)\n"


@pytest.mark.parametrize("body", [
    "import subprocess\nsubprocess.Popen(['cmd.exe', '/c', 'exit'])",
    "import os\nos.system('echo forbidden')",
    "import socket\nsocket.socket()",
    "import winreg\nwinreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Software')",
    "import os\nos.startfile('forbidden.txt')",
])
def test_ast_and_audit_both_block_external_access(body):
    source = _source(body)
    with pytest.raises(kitchen.KitchenSecurityError):
        kitchen.validate_candidate(source)
    with pytest.raises(kitchen.KitchenExecutionError) as error:
        _raw_candidate(source)
    assert error.value.candidate_error_type == "PermissionError"


def test_actual_worker_environment_paths_and_component_files(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-secret-never-in-worker")
    monkeypatch.setenv("HARNESS_PRIVATE_SECRET", "private-test-value")
    monkeypatch.setenv("PYTHONPATH", str(Path.cwd() / "src"))
    _raw_candidate(_source('''
        import os, sys, importlib, pathlib
        assert 'OPENAI_API_KEY' not in os.environ
        assert not any(key.startswith('HARNESS_') for key in os.environ)
        assert 'PYTHONPATH' not in os.environ
        assert os.environ['OMP_NUM_THREADS'] == '1'
        assert os.environ['PYTHONHASHSEED'] == '0'
        assert sys.flags.isolated and sys.flags.no_site and sys.flags.safe_path
        assert all(pathlib.Path(p).name != 'src' for p in sys.path)
        assert pathlib.Path(sys.path[0]).name == 'mlkit'
        root = pathlib.Path(sys.path[0])
        names = {p.stem for p in (root / 'harness/model_lab/components').glob('*.py')}
        assert names == {'__init__', 'contracts', 'features', 'preprocessing', 'targets',
                         'objectives', 'estimators', 'tuning', 'postprocessing', 'pipeline', 'ensembles'}
        assert len(list(root.rglob('*.py'))) == 13
        assert pathlib.Path.cwd().name == 'work'
        assert 'OneDrive' not in str(pathlib.Path.cwd())
        for name in ('harness.broker', 'harness.model_lab.referee', 'harness.model_lab.registry',
                     'harness.model_lab.components.registry'):
            try:
                importlib.import_module(name)
            except ModuleNotFoundError:
                pass
            else:
                raise AssertionError(name)
    '''))


def _pid_exited(pid):
    kernel = windows_job._kernel32()
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.WaitForSingleObject.restype = ctypes.c_ulong
    handle = kernel.OpenProcess(0x100000, False, pid)
    if not handle:
        return True
    try:
        return kernel.WaitForSingleObject(handle, 0) == 0
    finally:
        kernel.CloseHandle(handle)


@pytest.mark.parametrize("entrypoint", ["worker", "candidate"])
def test_timeout_kills_worker_and_cleans_temp(monkeypatch, entrypoint):
    pids, roots = [], []
    assign, copy = windows_job.WindowsJob.assign_pid, windows._copy_components
    def track_assign(self, pid):
        pids.append(pid)
        return assign(self, pid)
    def track_copy(root):
        roots.append(root)
        return copy(root)
    monkeypatch.setattr(windows_job.WindowsJob, "assign_pid", track_assign)
    monkeypatch.setattr(windows, "_copy_components", track_copy)
    started = time.monotonic()
    if entrypoint == "worker":
        with pytest.raises(SandboxError, match="timeout"):
            windows._run("while True: pass", b"", 1, 4 * 1024**3)
    else:
        train = pd.DataFrame({"x": [1., 2.], "y": [2., 4.]})
        with pytest.raises(kitchen.KitchenExecutionError, match="timeout"):
            kitchen.run_candidate(_source("while True: pass"), train, train.drop(columns="y"), "y", {}, timeout=1)
    assert time.monotonic() - started < 8
    assert pids and all(_pid_exited(pid) for pid in pids)
    assert roots and all(not root.exists() for root in roots)


def test_job_object_blocks_child_even_without_audit_hook():
    result = windows._run('''
import subprocess, sys
try:
    subprocess.Popen([sys.executable, '-c', 'pass'])
except OSError:
    print('blocked')
else:
    print('UNGUARDED')
''', b"", 15, 4 * 1024**3)
    assert result.strip() == b"blocked"


def test_job_memory_limit_is_enforced():
    result = windows._run("try:\n    value = bytearray(256 * 1024**2)\nexcept MemoryError:\n    print('limited')",
                          b"", 15, 128 * 1024**2)
    assert result.strip() == b"limited"


def test_last_job_handle_close_kills_attached_process():
    # Use the base executable here so the PID belongs to Python, not the venv
    # redirector. Closing the last handle also models abrupt parent exit.
    process = subprocess.Popen([sys._base_executable, "-I", "-S", "-c", "import time; time.sleep(60)"],
                               creationflags=subprocess.CREATE_NO_WINDOW)
    job = windows_job.WindowsJob()
    try:
        job.assign_pid(process.pid)
        assert process.poll() is None
        job.close()
        # KILL_ON_JOB_CLOSE may report exit code 0; termination, not its code,
        # proves cleanup of a process that otherwise sleeps for 60 seconds.
        process.wait(timeout=5)
        assert _pid_exited(process.pid)
    finally:
        job.close()
        if process.poll() is None:
            process.kill()
        process.wait()


@pytest.mark.parametrize("failure", ["create", "configure", "assign"])
def test_job_errors_fail_closed(monkeypatch, failure):
    kernel = Mock()
    kernel.CreateJobObjectW.return_value = 0 if failure == "create" else 123
    kernel.SetInformationJobObject.return_value = failure != "configure"
    kernel.OpenProcess.return_value = 456
    kernel.AssignProcessToJobObject.return_value = failure != "assign"
    monkeypatch.setattr(windows_job, "_kernel32", lambda: kernel)
    with pytest.raises(SandboxError):
        with windows_job.WindowsJob() as job:
            job.assign_pid(42)
    if failure != "create":
        kernel.CloseHandle.assert_any_call(123)


def test_assignment_failure_never_releases_candidate_gate(monkeypatch):
    pids = []
    def fail(self, pid):
        pids.append(pid)
        raise SandboxError("AssignProcessToJobObject failed.")
    monkeypatch.setattr(windows_job.WindowsJob, "assign_pid", fail)
    with pytest.raises(SandboxError, match="AssignProcess"):
        windows._run("while True: pass", b"", 10, 4 * 1024**3)
    assert pids and all(_pid_exited(pid) for pid in pids)


def test_pipe_limit_terminates_immediately(monkeypatch):
    monkeypatch.setattr(windows, "MAX_RESPONSE_BYTES", 1024)
    with pytest.raises(SandboxError, match="size limit"):
        windows._run("import os\nwhile True: os.write(1, b'x' * 65536)", b"", 10, 4 * 1024**3)


def test_korean_space_working_directory(tmp_path, monkeypatch):
    directory = tmp_path / "서울대공원 테스트"
    directory.mkdir()
    monkeypatch.chdir(directory)
    source = _source("print('서울대공원 테스트')")
    train = pd.DataFrame({"x": [1., 2.], "y": [2., 4.]})
    assert kitchen.run_candidate(source, train, train.drop(columns="y"), "y", {}).parity_max_error <= 1e-12


def test_referee_development_four_mutations_and_reproducibility(tmp_path, monkeypatch):
    from harness.model_lab.referee import run_development
    from test_hybrid_referee import _temporal_data, LINEAR_CANDIDATE
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    development, _, recipe = _temporal_data()
    recipe.update(holdout_sha256="f" * 64, confirmation_folds=[recipe["folds"].pop()])
    data = tmp_path / "development.csv"
    candidate = tmp_path / "candidate.py"
    development.to_csv(data, index=False)
    candidate.write_text(dedent(LINEAR_CANDIDATE), encoding="utf-8")
    report = run_development(candidate, {"target_col": "y", "seed": 29, **recipe}, data, tmp_path / "run")
    assert report["leakage_checks"]["passed"]
    required = {"repeatability_baseline", "future_mutation", "batch_and_other_row_mutation", "training_boundary_mutation"}
    for fold in report["folds"]:
        checks = {check["check"]: check for check in report["leakage_checks"]["checks"]
                  if check["fold_id"] == fold["fold_id"]}
        assert required <= checks.keys()
        assert all(checks[name]["max_diff"] <= 1e-12 for name in required)
    assert report["reproducibility"]["passed"]
    assert report["reproducibility"]["max_error"] <= 1e-12
