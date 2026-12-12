"""Search partition isolation, exploration security and prediction snapshots."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from harness.broker.injection_guard import validate_output
from harness.model_lab import referee
from harness.model_lab.candidates.contracts import WorkspaceAction
from harness.model_lab.design_package import build_design_package, build_execution_contract, execution_contract_to_referee_recipe
from harness.model_lab.orchestration.workspace import SearchWorkspace
from test_design_package import ontology, agreement, config


pytestmark = pytest.mark.local_contract


@pytest.fixture
def workspace(tmp_path):
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    contract = build_execution_contract(package, config())
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    data = pd.DataFrame({"x": np.arange(60), "outcome": np.arange(60) * 2, "group": np.arange(60) // 3,
                         "excluded": "unapproved_feature"})
    search, hidden = referee.static_confirmation_indices(data, recipe)
    data.loc[hidden, ["x", "outcome"]] = 987654321
    path = tmp_path / "development.csv"
    data.to_csv(path, index=False)
    instance = SearchWorkspace(tmp_path / "search_workspace", path, package, contract)
    return instance, package, contract, data.iloc[search], path


def test_workspace_contains_only_search_partition(workspace):
    w, _, _, expected, _ = workspace
    actual = pd.read_csv(w.workspace_dir / "search_data.csv")
    pd.testing.assert_frame_equal(actual, expected[["x", "outcome", "group"]].reset_index(drop=True))
    assert "987654321" not in w.read_file("search_data.csv")["content"]
    public = w.read_file("execution_contract.json")["content"]
    assert all(key not in public for key in ("confirmation_fraction", "confirmation_folds", "holdout_start"))
    assert "classes:" in w.read_file("ontology.yaml")["content"]
    result = w.run_python("import pandas as pd\nprint(pd.read_csv('search_data.csv').to_string(index=False))")
    assert result["exit_code"] == 0, result
    assert "987654321" not in result["stdout"]
    validate_output(result, "")


def test_pandas_duckdb_notes_and_slices(workspace):
    w = workspace[0]
    result = w.run_python('''import pandas as pd
import duckdb
from pathlib import Path
data = pd.read_csv('search_data.csv')
print(duckdb.sql("SELECT COUNT(*) AS n FROM 'search_data.csv'").df())
print(duckdb.sql("SELECT COUNT(*) FROM read_csv('search_data.csv')").fetchall())
print(duckdb.connect(':memory:').sql('SELECT 42').fetchall())
data.head(3).to_csv('notes/summary.csv', index=False)
Path('notes/summary.txt').write_text('one\\ntwo\\nthree\\n', encoding='utf-8')
''')
    assert result["exit_code"] == 0, result
    assert "48" in result["stdout"] and "42" in result["stdout"]
    assert "notes/summary.csv" in result["notes_files"]
    sliced = w.read_file("notes/summary.txt", 2, 3)
    assert sliced == {"path": "notes/summary.txt", "start_line": 2, "end_line": 3,
                      "total_lines": 3, "truncated": False, "content": "two\nthree\n"}


def test_stdout_overflow_remains_readable(workspace):
    w = workspace[0]
    result = w.run_python("for i in range(900):\n    print(str(i) + ':' + 'x' * 50)")
    assert result["exit_code"] == 0, result
    assert result["truncated"] and len(result["stdout"]) == 24576
    assert result["overflow_file"] == "notes/last_eda_output.txt"
    assert result["total_output_lines"] == 900
    assert "899:" in w.read_file(result["overflow_file"], 890, 900)["content"]
    assert w.read_file(result["overflow_file"], 1, 900)["end_line"] == 400


@pytest.mark.parametrize("path", ["../development.csv", "/etc/passwd", "C:/Windows/win.ini", "..\\development.csv"])
def test_read_file_rejects_external_paths(workspace, path):
    with pytest.raises(ValueError):
        workspace[0].read_file(path)


@pytest.mark.parametrize("code", [
    "open('../development.csv').read()",
    "open('/etc/passwd').read()",
    "open('C:/Windows/win.ini').read()",
    "from pathlib import Path\nPath('../development.csv').read_text()",
    "from pathlib import Path\nPath('../development.csv').stat()",
    "import pandas as pd\npd.read_csv('../development.csv')",
    "import pandas as pd\npd.read_csv('https://example.invalid/data.csv')",
    "import pandas as pd\npd.read_parquet('../private.parquet')",
    "import pandas as pd\npd.DataFrame({'x':[1]}).to_parquet('../private.parquet')",
    "import statsmodels.api as sm\nsm.OLS.from_formula('outcome ~ x', data={})",
    "from statsmodels.iolib.smpickle import load_pickle\nload_pickle('notes/untrusted.pkl')",
    "open('search_data.csv', 'w').write('changed')",
    "import pandas as pd\npd.DataFrame({'x':[1]}).to_csv('outside.csv')",
    "import socket\nsocket.socket().connect(('example.com',80))",
    "import subprocess\nsubprocess.run(['whoami'])",
    "import os\nos.system('whoami')",
    "import urllib.request\nurllib.request.urlopen('https://example.com')",
    "import duckdb\nduckdb.sql(\"SELECT * FROM '../development.csv'\").df()",
    "import duckdb\nduckdb.sql(\"SELECT * FROM read_text('C:/Windows/win.ini')\").df()",
    "import duckdb\nduckdb.sql(\"SET enable_external_access=true\")",
    "import duckdb\nduckdb.sql(\"COPY (SELECT 1) TO '../escaped.csv'\")",
    "import duckdb\nduckdb.connect('../external.db')",
    "import pandas as pd\npd.DataFrame({'x':[1]}).query('@pd.io.common.os.system(\"whoami\")')",
])
def test_python_blocks_escape_routes(workspace, code):
    result = workspace[0].run_python(code)
    assert result["exit_code"] != 0, result
    assert "987654321" not in result["stdout"]
    validate_output(result, "")


@pytest.mark.parametrize(("blocked_source", "reason_code", "line", "diagnostics"), [
    ("import os", "disallowed_import", 3, {"blocked_module": "os"}),
    ("import os.path", "disallowed_import", 3, {"blocked_module": "os.path"}),
    ("from math import (\n    sqrt as _alias,\n)", "disallowed_import", 4, {"blocked_symbol": "_alias"}),
    ("print('private_marker'.__doc__)", "unsafe_attribute_access", 3, {"blocked_attribute": "__doc__"}),
    ("(x\n .__class__)", "unsafe_attribute_access", 4, {"blocked_attribute": "__class__"}),
    ("x.value = 1", "unsafe_attribute_access", 3, {"blocked_attribute": "value"}),
    ("getattr('private_marker', 'upper')", "unsafe_call", 3, {"blocked_symbol": "getattr"}),
    ("value = memoryview", "unsafe_name", 3, {"blocked_symbol": "memoryview"}),
    ("print(_local)", "unsafe_name", 3, {"blocked_symbol": "_local"}),
    ("import " + "a" * 64, "disallowed_import", 3, {"blocked_module": "a" * 64}),
    ("import " + "a" * 65, "disallowed_import", 3, {}),
    ("import \uAE08\uC9C0\uD328\uD0A4\uC9C0", "disallowed_import", 3, {}),
    ("import holdout.csv", "disallowed_import", 3, {}),
    ("from . import item", "disallowed_import", 3, {}),
])
def test_python_static_denial_reports_safe_diagnostics(tmp_path, blocked_source, reason_code, line, diagnostics):
    workspace = SearchWorkspace(tmp_path)
    (tmp_path / "notes" / "private_marker.txt").touch()
    result = workspace.run_python(f"print('private_marker', 'C:/private/path_canary.csv')\n\n{blocked_source}")

    assert result["exit_code"] != 0
    assert result["reason_code"] == reason_code
    assert result["line"] == line
    assert result["allowed_modules"] == [
        "collections", "csv", "datetime", "duckdb", "io", "itertools", "json", "math",
        "numpy", "pandas", "pathlib", "re", "scipy", "sklearn", "statistics", "statsmodels",
    ]
    assert {key: value for key, value in result.items() if key.startswith("blocked_")} == diagnostics
    assert result["stdout"] == result["stderr"] == ""
    assert "private_marker" not in json.dumps(result)
    assert "path_canary" not in json.dumps(result)
    validate_output(result, "")


def test_symlink_escape(workspace, tmp_path):
    w = workspace[0]
    link = w.workspace_dir / "escape.csv"
    try:
        link.symlink_to(workspace[-1])
    except OSError:
        pytest.skip("Creating symlinks is unavailable for this Windows account")
    with pytest.raises(ValueError):
        w.read_file("escape.csv")
    assert "escape.csv" not in [f["path"] for f in w.list_files()["files"]]
    assert w.run_python("open('escape.csv').read()")["exit_code"] != 0


def test_directory_link_escape_including_windows_junction(workspace, tmp_path):
    import os
    w = workspace[0]
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "secret.txt").write_text("987654321")
    link = w.workspace_dir / "escape"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(ValueError):
            w.read_file("escape/secret.txt")
        assert w.run_python("open('escape/secret.txt').read()")["exit_code"] != 0
        assert all(not f["path"].startswith("escape/") for f in w.list_files()["files"])
    finally:
        if os.name == "nt":
            os.rmdir(link)
        else:
            link.unlink()


def test_analysis_libraries(workspace):
    result = workspace[0].run_python('''import numpy as np
from scipy import stats
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
import json, csv, re, datetime, collections, itertools, io, math, statistics
data = np.arange(10.).reshape(-1, 1)
print(StandardScaler().fit_transform(data).shape)
print(stats.pearsonr(data[:, 0], data[:, 0]).statistic)
print(sm.OLS(data[:, 0], sm.add_constant(data)).fit().params)
''')
    assert result["exit_code"] == 0, result


def test_tiny_invalid_input_is_empty_not_unsplit(workspace):
    w, package, contract, _, path = workspace
    path.write_text("x,outcome,group\n123456789,987654321,private\n")
    w.initialize(path, package, contract)
    assert pd.read_csv(w.workspace_dir / "search_data.csv").empty


def test_unavailable_prediction_projection_leaves_only_header(workspace, monkeypatch):
    w, package, contract, _, path = workspace

    def fail(*args):
        raise ValueError("prediction view unavailable")

    monkeypatch.setattr(referee, "search_prediction_view", fail)
    w.initialize(path, package, contract)
    assert pd.read_csv(w.workspace_dir / "search_data.csv").empty


def test_sanitization_and_read_byte_cap(workspace):
    w = workspace[0]
    code = "print(" + repr(str(w.workspace_dir)) + ")\nraise ValueError('C:/Windows/private.txt')"
    result = w.run_python(code)
    assert result["exit_code"] != 0
    assert str(w.workspace_dir) not in result["stdout"]
    validate_output(result, "")
    (w.workspace_dir / "notes" / "long.txt").write_text("한" * 20000, encoding="utf-8")
    read = w.read_file("notes/long.txt")
    assert len(read["content"].encode("utf-8")) <= 32768 and read["truncated"]


@pytest.mark.parametrize("payload", [
    {"operation": "list_files", "path": "search_data.csv"},
    {"operation": "read_file"},
    {"operation": "read_file", "path": "search_data.csv", "start_line": 3, "end_line": 1},
    {"operation": "run_python", "code": "print(1)", "path": "notes/a"},
])
def test_invalid_workspace_action(payload):
    with pytest.raises(ValueError):
        WorkspaceAction.model_validate(payload)


def test_chronological_workspace_excludes_confirmation_and_holdout(workspace):
    w, package, _, _, path = workspace
    settings = config()
    settings.pop("confirmation_fraction")
    settings.update(split_mode="chronological", origin_col="origin", target_on_col="target_on",
        holdout_start="2025-01-10",
        folds=[dict(fold_id="search", train_end="2025-01-02", validation_start="2025-01-03", validation_end="2025-01-04")],
        confirmation_folds=[dict(fold_id="confirm", train_end="2025-01-05", validation_start="2025-01-06", validation_end="2025-01-07")])
    contract = build_execution_contract(package, settings)
    dates = pd.date_range("2025-01-01", periods=9)
    frame = pd.DataFrame({"origin": dates, "target_on": dates, "group": 1,
                         "x": [1] * 5 + [987654321] * 4, "outcome": [2] * 5 + [987654321] * 4})
    frame.to_csv(path, index=False)
    w.initialize(path, package, contract)
    data = pd.read_csv(w.workspace_dir / "search_data.csv")
    assert len(data) == 5 and data.x.max() == 1
    assert "987654321" not in w.read_file("search_data.csv")["content"]
    # The referee rejects development input crossing the Holdout boundary;
    # workspace initialization must fail closed, never fall back to raw rows.
    frame.loc[8, ["origin", "target_on"]] = pd.Timestamp("2025-01-10")
    frame.to_csv(path, index=False)
    w.initialize(path, package, contract)
    assert pd.read_csv(w.workspace_dir / "search_data.csv").empty


def test_workspace_and_design_context_report_actual_worker_columns(tmp_path, monkeypatch):
    from harness.model_lab import kitchen
    from harness.model_lab._kitchen_worker import _materialize_history
    from harness.model_lab.orchestration.context import build_model_design_context

    terms = agreement()
    terms["approved_inputs"].append("published")
    terms["feature_available_on"] = {"x": "late"}
    package = build_design_package(ontology=ontology(), design_agreement=terms)
    settings = config()
    settings.pop("confirmation_fraction")
    settings.update(
        split_mode="chronological", origin_col="origin", target_on_col="target_on", row_id_col="row_id",
        available_on_col="available_on", holdout_start="2025-01-12", feature_cols=["x", "published"],
        feature_subsets={"all_features": ["published", "x"], "x_only": ["x"]},
        history_policy="rolling_observed", history_feature_cols=["x"],
        folds=[dict(fold_id="search", train_end="2025-01-03", validation_start="2025-01-04",
                    validation_end="2025-01-05")],
        confirmation_folds=[dict(fold_id="confirm", train_end="2025-01-07", validation_start="2025-01-08",
                                 validation_end="2025-01-09")],
    )
    contract = build_execution_contract(package, settings)
    dates = pd.date_range("2025-01-01", periods=10)
    data = pd.DataFrame({"origin": dates, "target_on": dates + pd.Timedelta(days=1), "available_on": dates,
                         "late": dates, "group": 1, "row_id": np.arange(10), "x": np.arange(10), "published": 1,
                         "outcome": np.arange(10) * 2})
    path = tmp_path / "development.csv"
    data.to_csv(path, index=False)
    w = SearchWorkspace(tmp_path / "search_workspace", path, package, contract)
    search = pd.read_csv(w.workspace_dir / "search_data.csv")
    assert not search.empty
    public = json.loads((w.workspace_dir / "execution_contract.json").read_text(encoding="utf-8"))
    context = build_model_design_context(package, contract)["execution_contract"]

    request_columns = []

    def request(payload, _timeout):
        batches = payload["batches"]
        request_columns.append((
            list(payload["train"].columns), [list(frame.columns) for frame, _, _ in batches],
            [list(payload["context"]["history_df"].columns),
             *(list(_materialize_history(*history).columns) for _, _, history in batches)],
        ))
        return [frame["x"].to_numpy() for frame, _, _ in batches], b"", None

    monkeypatch.setattr(kitchen, "_request", request)
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def fit(train_df, target_col, context):\n    return None\n"
                         "def predict(eval_df, model_state, context):\n    return eval_df['x']\n", encoding="utf-8")
    referee.quick_screen_candidate(candidate, execution_contract_to_referee_recipe(contract), path)
    (fit_columns, predict_batches, histories), = request_columns
    assert fit_columns == ["published", "x", "origin", "group", "outcome", "target_on", "available_on"]
    assert predict_batches and all(columns == ["published", "x", "origin", "group"] for columns in predict_batches)
    for columns in histories:
        assert columns == [*fit_columns[1:], "late"]
    for projection in (public, context):
        assert projection["fit_visible_columns"] == fit_columns
        assert projection["predict_visible_columns"] == predict_batches[0]
        assert projection["history_visible_columns"] == histories[0]
        assert set(projection["search_only_columns"]) == set(search).difference(fit_columns, predict_batches[0], histories[0])
        assert projection["search_only_columns"] == ["row_id"]
        subset = projection["runtime_columns_by_feature_subset"]["x_only"]
        assert subset["fit_visible_columns"] == fit_columns[1:]
        assert subset["predict_visible_columns"] == predict_batches[0][1:]


@pytest.mark.parametrize("task,prediction_column", [
    ("regression", "predicted"), ("binary", "predicted_prob"),
    ("multiclass", "predicted_class"), ("ranking", "predicted_score"),
])
@pytest.mark.parametrize("confirmation", [False, True])
def test_predictions_snapshot_only_for_search(tmp_path, monkeypatch, task, prediction_column, confirmation):
    from types import SimpleNamespace
    from harness.model_lab.candidates import CandidateDesignTurn, assemble_candidate

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    contract = build_execution_contract(package, config(task))
    recipe = execution_contract_to_referee_recipe(contract)
    parsed = referee.parse_recipe(recipe)
    data = pd.DataFrame({"x": np.arange(90, dtype=float), "outcome": np.arange(90, dtype=float),
                         "group": np.arange(90) // 3})
    if task in {"binary", "multiclass"}:
        data["outcome"] = [contract.classes[i % len(contract.classes)] for i in range(90)]
    _, hidden = referee.static_confirmation_indices(data, parsed)
    data.loc[hidden, "x"] = 987654321
    development = tmp_path / "development.csv"
    data.to_csv(development, index=False)
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def fit(train_df, target_col, context):\n    return None\n"
                         "def predict(eval_df, model_state, context):\n    return [0.] * len(eval_df)\n")
    def fit(source, inputs, batches, recipe, **kwargs):
        predictions = []
        for frame, context in batches:
            if task == "multiclass":
                predictions.append(np.full((len(frame), 3), 1 / 3))
            elif task == "binary":
                predictions.append(np.full(len(frame), .5))
            else:
                predictions.append(frame["x"].to_numpy() + 1.)
        return SimpleNamespace(predictions=predictions, blend_weights=None, max_serialization_error=0.,
                               serialization_max_error=0., parity_max_error=0.)
    monkeypatch.setattr(referee, "_fit_candidate", fit)
    monkeypatch.setattr(referee, "_parity", lambda fitted: 0.)
    check = {"passed": True, "max_error": 0.}
    monkeypatch.setattr(referee, "_repeat_and_boundary_checks", lambda *args: (check, check, 0.))
    monkeypatch.setattr(referee, "_future_mutation_checks", lambda *args: (check, [], 0.))
    monkeypatch.setattr(referee, "_batch_mutation_checks", lambda *args: (check, []))
    monkeypatch.setattr(referee, "_candidate_calibration", lambda *args, **kwargs: (.5, 0., None, None))
    def finalize(*args, **kwargs):
        assert referee._SEARCH_PREDICTIONS.get() is None
        return {}
    monkeypatch.setattr(referee, "_finalize_development", finalize)
    output = tmp_path / "evaluation"
    report = referee.run_development(candidate, recipe, development, output, evaluate_confirmation=confirmation)
    artifact = output / "search_predictions.csv"
    assert artifact.exists() is (not confirmation)
    assert referee._SEARCH_PREDICTIONS.get() is None
    if not confirmation:
        predictions = pd.read_csv(artifact)
        assert set(predictions.fold_id) == {"fold-1", "fold-2", "fold-3"}
        assert predictions.x.max() < 90 and prediction_column in predictions
        assert "actual" in predictions
        if task == "regression":
            np.testing.assert_allclose(predictions.residual, predictions.actual - predictions.predicted)
            np.testing.assert_allclose(predictions.abs_error, np.abs(predictions.residual))
        if task == "multiclass":
            np.testing.assert_allclose(predictions[[f"prob_{label}" for label in contract.classes]], 1 / 3)
        manifest = json.loads((output / "manifest.json").read_text())
        assert "search_predictions.csv" in manifest["files"]
        bundle = assemble_candidate(CandidateDesignTurn.model_validate({
            "execution_contract_id": contract.contract_id, "action": "submit_candidate",
            "implementation_kind": "compose", "compose": {"estimator_id": "lightgbm" if task == "ranking" else "hist_gbdt"},
            "hypothesis": "test", "target_weakness": "test", "expected_gain_note": "test",
        }), contract)
        workspace = SearchWorkspace(tmp_path / "workspace", development, package, contract)
        workspace.sync_candidate(bundle, report, recipe, output)
        copied = workspace.workspace_dir / "candidates" / bundle.bundle_id / "search_predictions.csv"
        assert copied.read_bytes() == artifact.read_bytes()


def test_python_timeout(workspace):
    result = workspace[0].run_python("while True:\n    pass", timeout_seconds=3)
    assert result["exit_code"] == 124
    validate_output(result, "")


def test_list_files_is_relative_sorted_and_capped(workspace):
    w = workspace[0]
    for i in range(220):
        (w.workspace_dir / "notes" / f"{i:03}.txt").write_text("x")
    files = w.list_files()["files"]
    assert len(files) == 200 and files == sorted(files, key=lambda f: f["path"])
    assert all(not Path(f["path"]).is_absolute() and f["size_bytes"] >= 0 for f in files)
