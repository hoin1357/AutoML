"""Regression coverage for Search execution and row-consumption evidence."""

import json
import math

import pytest

from harness.model_lab.orchestration.workspace import SearchWorkspace


pytestmark = pytest.mark.local_contract


@pytest.fixture
def workspace(tmp_path):
    workspace = SearchWorkspace(tmp_path)
    (tmp_path / "search_data.csv").write_text("code,x\n001,10\n002,20\n", encoding="utf-8")
    (tmp_path / "notes" / "other.csv").write_text("x\n10\n", encoding="utf-8")
    return workspace


def test_duckdb_uses_structural_csv_references_and_preserves_strings(workspace):
    result = workspace.run_python('''import duckdb as db
statement = """WITH matched AS (
    SELECT s.x FROM /* path: 'unused.csv' */ 'search_data.csv' AS s
    JOIN read_csv_auto('notes/other.csv') AS o ON s.x = o.x
)
SELECT '\uac00.csv', 'it''s.csv', $$FROM 'not-a-file.csv'$$, m.x
FROM matched AS m, "search_data.csv" AS s
WHERE s.code = 1 AND 'unused.csv' = 'unused.csv'"""
print(db.query(statement).fetchall())
''', track_search_reads=True)
    assert result["exit_code"] == 0, result
    assert result["search_rows_consumed"]
    assert "\uac00.csv" in result["stdout"]
    assert "it's.csv" in result["stdout"]
    assert "FROM 'not-a-file.csv'" in result["stdout"]
    assert "10)" in result["stdout"]


def test_lazy_analysis_bindings_are_fresh_and_reads_are_real(workspace):
    workspace.aggregate_only = True
    unused = workspace.run_python("if False: a = df\nemit(8, used=0)", track_search_reads=True)
    assert unused["exit_code"] == 0 and not unused["search_rows_consumed"]
    result = workspace.run_python(
        "a = pd.to_numeric(df['x'])\nemit(len(df), average=np.mean(a))", track_search_reads=True,
    )
    assert result["exit_code"] == 0 and result["search_rows_consumed"], result
    assert json.loads(result["stdout"]) == {"n": 2, "average": 15.}
    separate = workspace.run_python("emit(5, previous=len(a))")
    assert separate["exit_code"] and separate["reason_code"] == "NameError"


def test_imports_run_in_python_control_flow(workspace):
    result = workspace.run_python('''if False:
    import math.not_installed
try:
    import math.not_installed
except ModuleNotFoundError:
    print('caught import')
def use_json():
    import json as codec
    from pathlib import Path
    with Path('notes/roundtrip.json').open('w') as stream:
        codec.dump({'a': 1}, stream)
    with open('notes/roundtrip.json') as stream:
        print(codec.load(stream))
    from json import load, dump as write_json
    with open('notes/second.json', 'w') as stream:
        write_json({'b': 2}, stream)
    with open('notes/second.json') as stream:
        print(load(stream))
use_json()
''')

    assert result["exit_code"] == 0, result
    assert result["stdout"] == "caught import\n{'a': 1}\n{'b': 2}\n"


def test_workspace_allows_ordinary_local_names_and_dataframe_columns(workspace):
    result = workspace.run_python('''import pandas as pd
def query(requests):
    group, _ = requests
    return group, _

df = pd.read_csv('search_data.csv', nrows=0)
requests = df.columns
print(query(requests))
''', track_search_reads=True)

    assert result["exit_code"] == 0, result
    assert result["stdout"] == "('code', 'x')\n"
    assert not result["search_rows_consumed"]


def test_local_test_frame_allows_column_labels_and_numeric_scalars(workspace):
    workspace.aggregate_only = True
    result = workspace.run_python("""import pandas as pd
test = pd.read_csv('search_data.csv')
test.columns = ['a', 'b']
emit(len(test), total=test.b.sum(), mean=test.b.mean())
""", track_search_reads=True)
    assert result["search_rows_consumed"]
    assert json.loads(result["stdout"]) == {"n": 2, "total": 30, "mean": 15}


def test_search_date_bounds_support_timestamp_and_date_strftime(workspace):
    workspace.aggregate_only = True
    (workspace.workspace_dir / "search_data.csv").write_text(
        "Date\n2014-09-30\n2013-01-01\n", encoding="utf-8")
    result = workspace.run_python("""import pandas as pd
dates = pd.to_datetime(pd.read_csv('search_data.csv').Date)
emit(len(dates), first=int(dates.min().strftime('%Y%m%d')),
     last=int(dates.max().date().strftime('%Y%m%d')))
""", track_search_reads=True)
    assert result["exit_code"] == 0 and result["search_rows_consumed"], result
    assert json.loads(result["stdout"]) == {"n": 2, "first": 20130101, "last": 20140930}


def test_duckdb_result_labels_without_pandas_import(workspace):
    result = workspace.run_python("""import duckdb
df = duckdb.sql('SELECT 1 AS value').df()
df.columns = ['metric']
print(df.metric.sum())
""")
    assert result["exit_code"] == 0 and result["stdout"].strip() == "1", result


@pytest.mark.parametrize("source", [
    "import time",
    "from time import strftime",
    "import pandas as test",
    "from numpy import test",
    "import pandas as pd\npd.test()",
    "import pandas as pd\npd.columns = []",
    "import pandas as pd\ndel pd.columns",
    "import pandas as pd\npd.DataFrame.columns = []",
    "import pandas as pd\ndf=pd.DataFrame()\ndf.columns = df.index = []",
    "error_summary('../secret')",
])
def test_normal_analysis_names_do_not_open_module_or_path_access(workspace, source):
    result = workspace.run_python(source)
    assert result["exit_code"] != 0


def test_live_repeat_static_denial_skips_launch_and_preserves_boundary(workspace, monkeypatch):
    workspace.aggregate_only = True
    first = workspace.run_python("import os")
    monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: pytest.fail("Redundant worker launch"))
    second = workspace.run_python("import os", track_search_reads=True)
    assert first["reason_code"] == second["reason_code"] == "disallowed_import"
    assert not second["search_rows_consumed"] and "Repeated" in second["hint"]


@pytest.mark.parametrize(("code", "issue"), [
    ("print({'n':3, 'v':2})", None),
    ("emit(1, v=314159)", "multiple_rows_required_for_metrics"),
    ("""print('{"n":3.0,"v":NaN}')""", None),
    ("""print('{"n":3.5}')""", "nonnegative_integer_n_required"),
    ("""print('{"n":3,"v":Infinity}')""", "finite_numeric_scalars_or_null_required"),
    ("""print('{"n":3,"v":"private"}')""", "finite_numeric_scalars_or_null_required"),
    ("""print('{"n":3,"private-1":2}')""", "invalid_metric_name"),
    ("""print('{"n":3,"n":4}')""", "single_json_object_required"),
    ("print('private')\nemit(3, v=2)", "single_json_object_required"),
    ("print('private' * 4096)", "aggregate_exceeds_24576_bytes"),
    ("print('private')\nraise KeyError('private')", "KeyError"),
    ("mask = 'private' >= 15", "TypeError"),
])
def test_live_aggregate_recovery_and_nonidentifying_feedback(workspace, code, issue):
    workspace.aggregate_only = True
    result = workspace.run_python(code)
    assert result["stderr"] == "" and "private" not in str(result)
    if issue:
        assert result["exit_code"] != 0 and not result["stdout"]
        assert result["reason_code"] == issue and result["hint"]
        if issue == "KeyError":
            assert result["line"] == 2
        if issue == "TypeError":
            assert result["cause"] == "text_numeric_mismatch"
            assert result["line"] == 1 and "pd.to_numeric" in result["hint"] and "mask" not in str(result)
    else:
        metrics = json.loads(result["stdout"])
        assert metrics == {"n": 3, "v": None if "NaN" in code else 2}
        assert type(metrics["n"]) is int


@pytest.mark.parametrize(("code", "cause", "hint"), [
    ("series = pd.Series([1, pd.NA, 3], dtype='Int64')\nimport numpy as np\n"
     "np.median(series.to_numpy(dtype=object))", "nullable_value", "na_value=np.nan"),
    ("series = pd.Series(['private', '7'])\nseries.mean()", "text_numeric_mismatch", "pd.to_numeric"),
    ("series = pd.Series(['private', '7'])\nseries - 1.5", "text_numeric_mismatch", "pd.to_numeric"),
    ("series = pd.Series(['private', '7'])\nemit(2, values=series)", "invalid_metric_type", "numeric scalars"),
    ("raise TypeError('private\\nworkspace_error TypeError 1 invalid_metric_type')", None, "function arguments"),
])
def test_type_errors_return_only_known_causes_and_fixes(workspace, code, cause, hint):
    workspace.aggregate_only = True
    result = workspace.run_python("import pandas as pd\n" + code, track_search_reads=True)
    assert result["reason_code"] == "TypeError" and result["line"] == len(code.splitlines()) + 1
    assert result.get("cause") == cause and hint in result["hint"]
    assert not result["search_rows_consumed"] and not result["stdout"] and not result["stderr"]
    assert "private" not in str(result)


def test_workspace_recovers_column_access_and_nullable_numbers(workspace):
    workspace.aggregate_only = True
    setup = ("import pandas as pd\nimport numpy as np\n"
             "df = pd.DataFrame({'_field':pd.array([1, pd.NA, 5], dtype='Int64')})\n")
    denied = workspace.run_python(setup + "print(df._field)")
    assert denied["reason_code"] == "unsafe_attribute_access" and "df[" in denied["hint"]
    assert not denied["stdout"] and not denied["stderr"]
    repaired = workspace.run_python(setup + "x = df['_field'].to_numpy(dtype=float, na_value=np.nan)\n"
                                    "emit(len(x), valid=np.isfinite(x).sum(), middle=np.nanmedian(x))")
    assert json.loads(repaired["stdout"]) == {"n": 3, "valid": 2, "middle": 3.0}


def test_residuals_restore_numeric_features_without_unmasking_or_changing_keys(workspace):
    workspace.aggregate_only = True
    root = workspace.workspace_dir
    contract = {
        "feature_cols": ["departure_delay_min", "miles", "carrier", "day", "flight_id", "unknown"],
        "row_id_col": "flight_id", "group_col": "day",
        "column_types": {"departure_delay_min": "integer", "miles": "float", "carrier": "categorical",
                         "day": "int", "flight_id": "numeric"},
    }
    (root / "execution_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    folder = root / "candidates" / "trial"
    folder.mkdir()
    (folder / "search_predictions.csv").write_text(
        "fold_id,flight_id,carrier,day,unknown,departure_delay_min,miles,actual,predicted\n"
        "01,001,007,01,0001,14,0,29,28\n"
        "01,002,007,01,0002,15,25.5,30,32\n"
        "02,003,7,02,0003,32,30,31,31\n"
        "02,004,7,02,0004,,,20,29\n"
        "02,005,007,02,0005,0,4,8,10\n", encoding="utf-8")
    result = workspace.run_python("""df = lab.residuals('trial')
late = df.departure_delay_min >= 15
emit(len(df), late=late.sum(), late_mae=df.loc[late, 'abs_error'].mean(),
     missing=df.departure_delay_min.isna().sum(), zero=(df.departure_delay_min == 0).sum(),
     miles=df.miles.sum(), miles_missing=df.miles.isna().sum(), carrier=(df.carrier == '007').sum(),
     day=(df.day == '01').sum(), ids=(df.flight_id == '001').sum(), other=(df.unknown == '0001').sum())
""", track_search_reads=True)
    assert result["exit_code"] == 0 and not result["search_rows_consumed"], result
    assert json.loads(result["stdout"]) == {
        "n": 5, "late": 2, "late_mae": 1, "missing": 1, "zero": 1, "miles": 59.5,
        "miles_missing": 1, "carrier": 3, "day": 2, "ids": 1, "other": 1,
    }


@pytest.mark.parametrize(("prediction", "first", "second", "delta"), [
    ("predicted", "5,3", "2,3", 2),
    ("predicted_prob", "1,0.5", "0,0.25", .5),
])
def test_error_summary_uses_only_search_predictions_and_anonymous_groups(
        workspace, prediction, first, second, delta):
    workspace.aggregate_only = True
    folder = workspace.workspace_dir / "candidates" / "trial"
    folder.mkdir()
    (folder / "search_predictions.csv").write_text(
        f"code,actual,{prediction}\n" + f"001,{first}\n" * 5 + f"1,{second}\n" * 5 + f"private,{second}\n",
        encoding="utf-8")
    result = workspace.run_python("error_summary('trial', by='code')", track_search_reads=True)
    assert not result["search_rows_consumed"] and "private" not in str(result)
    metrics = json.loads(result["stdout"])
    assert metrics["n"] == 11 and metrics["groups"] == 3 and metrics["eligible_groups"] == 2
    assert metrics["g1_n"] == 5 and metrics["g1_mae"] == delta
    assert metrics["g2_mean_residual"] == -delta / 2 and "g3_n" not in metrics
    assert metrics["rmse"] == pytest.approx(delta * math.sqrt(6.5 / 11))


@pytest.mark.parametrize("use_id", [True, False])
def test_paired_multiclass_accuracy_never_discloses_labels_or_pairs_conflicting_rows(workspace, use_id):
    workspace.aggregate_only = True
    root = workspace.workspace_dir
    contract = {"task": "multiclass", "row_id_col": "code" if use_id else None, "feature_cols": ["code"]}
    (root / "execution_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    labels = ["private", "other", "private", "last", "last"]
    files = {}
    for name, guesses in [("one", [*labels[:2], "other", "other", "last"]),
                          ("two", [*labels[:4], "other"])]:
        folder = root / "candidates" / name
        folder.mkdir()
        files[name] = path = folder / "search_predictions.csv"
        rows = [f"f,0{i},{label},{guess},0.{i}" for i, (label, guess) in enumerate(zip(labels, guesses))]
        if use_id:
            rows[-1] = "g" + rows[-1][1:]
        else:
            rows.append(rows[0])
        path.write_text("fold_id,code,actual,predicted_class,prob_private\n" +
                        "\n".join(rows[::-1] if use_id and name == "two" else rows), encoding="utf-8")
    code = "lab.compare_features('one','two')"
    result = workspace.run_python(code)
    assert result["exit_code"] == 0 and "private" not in str(result), result
    values = json.loads(result["stdout"])
    total = 5 if use_id else 6
    assert values["n"] == total and values["accuracy_gain"] == pytest.approx(1 / total)
    assert values["first_accuracy"] == pytest.approx((total - 2) / total)
    assert values["second_accuracy"] == pytest.approx((total - 1) / total)
    assert values["first_fold_mean_accuracy"] == pytest.approx(.75 if use_id else 4 / 6)
    assert values["second_fold_mean_accuracy"] == pytest.approx(.5 if use_id else 5 / 6)
    assert values["improved_rate"] == pytest.approx(2 / total)
    assert values["worsened_rate"] == pytest.approx(1 / total)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("f,00,private,private", "f,00,other,private" if use_id else
                                "f,00,private,other", 1), encoding="utf-8")
    rejected = workspace.run_python(code)
    assert rejected["exit_code"] != 0 and not rejected["stdout"]


@pytest.mark.parametrize("row_id", ["code", None])
def test_lab_compares_only_aligned_search_rows(workspace, row_id):
    workspace.aggregate_only = True
    root = workspace.workspace_dir
    (root / "execution_contract.json").write_text(json.dumps({"row_id_col": row_id}), encoding="utf-8")
    first = ["f,001,5,3", "f,1,3,4", "f,private,4,4", "g,2,5,3", "g,3,3,4", "g,4,4,4"]
    second = ["f,001,5,4", "f,1,3,4", "f,private,4,7", "g,2,5,4", "g,3,3,4", "g,4,4,7"]
    for name, rows in [("one", first), ("two", second[::-1] if row_id else second)]:
        folder = root / "candidates" / name
        folder.mkdir()
        path = folder / "search_predictions.csv"
        path.write_text("fold_id,code,actual,predicted\n" + "\n".join(rows), encoding="utf-8")
    code = "lab.compare_features('one', 'two')"
    result = workspace.run_python(code)
    assert "private" not in str(result)
    metrics = json.loads(result["stdout"])
    assert metrics["n"] == 6 and metrics["mae_gain"] == pytest.approx(-2 / 3)
    assert metrics["improved_rate"] == metrics["worsened_rate"] == metrics["tied_rate"] == 1 / 3
    path.write_text(path.read_text(encoding="utf-8").replace("private", "other"), encoding="utf-8")
    result = workspace.run_python(code)
    assert result["exit_code"] and not result["stdout"] and "other" not in str(result)


@pytest.mark.parametrize("code", ["error_summary('trial', by=None)", "lab.compare_features('trial', 'trial')"])
def test_small_sample_helpers_emit_counts_only(workspace, code):
    workspace.aggregate_only = True
    root = workspace.workspace_dir
    (root / "execution_contract.json").write_text('{"row_id_col":"code"}', encoding="utf-8")
    folder = root / "candidates" / "trial"
    folder.mkdir()
    (folder / "search_predictions.csv").write_text("fold_id,code,actual,predicted\nf,private,3,5\n",
                                                    encoding="utf-8")
    result = workspace.run_python(code)
    assert json.loads(result["stdout"]) == {"n": 1}


@pytest.mark.parametrize("source", [
    "import pandas as pd\nprint(pd.DataFrame({'x':[1]}).query('x == 1'))",
    "import json as codec\nimport numpy as np\ncodec = np\ncodec.load('notes/test.npy')",
    "import duckdb as db\nimport pandas as pd\ndb = pd.DataFrame({'x':[1]})\ndb.query('x == 1')",
    "import numpy as np\nfrom numpy import load",
])
def test_guarded_members_cannot_be_used_through_other_objects(workspace, source):
    result = workspace.run_python(source)
    assert result["exit_code"] != 0, result


@pytest.mark.parametrize(("source", "consumed"), [
    ("with open('search_data.csv') as stream:\n    print('opened')", False),
    ("with open('search_data.csv') as stream:\n    print(stream.readline())", False),
    ("with open('search_data.csv') as stream:\n    print(stream.read(6))", False),
    ("with open('search_data.csv') as stream:\n    print(stream.read())", True),
    ("import csv\nwith open('search_data.csv') as stream:\n    print(list(csv.DictReader(stream)))", True),
    ("from pathlib import Path\nprint(Path('search_data.csv').read_bytes())", True),
    ("import pandas as pd\nprint(pd.read_csv('search_data.csv', nrows=0))", False),
    ("import pandas as pd\nprint(pd.read_csv('search_data.csv', nrows=1, header=None))", False),
    ("import pandas as pd\nwith open('search_data.csv') as stream:\n    print(pd.read_csv(stream, nrows=0))", False),
    ("import pandas as pd\nreader = pd.read_csv('search_data.csv', chunksize=1)\nprint('ready')", False),
    ("import pandas as pd\nreader = pd.read_csv('search_data.csv', chunksize=1)\nprint(next(reader))", True),
    ("import pandas as pd\nprint(pd.read_csv(filepath_or_buffer='search_data.csv', nrows=1))", True),
    ("import pandas as pd\nprint(pd.read_csv('notes/other.csv'))", False),
    ("from duckdb import query\nprint(query(\"SELECT 'search_data.csv'\").fetchall())", False),
    ("import duckdb\nprint(duckdb.sql(\"SELECT * FROM 'search_data.csv'\").columns)", False),
    ("import duckdb\nprint(duckdb.sql(\"SELECT * FROM 'search_data.csv' LIMIT 0\").fetchall())", False),
    ("import duckdb\nprint(duckdb.sql(\"WITH ignored AS (FROM 'search_data.csv') SELECT 42\").fetchall())", False),
    ("import duckdb\nprint(duckdb.sql(\"SELECT COUNT(*) FROM 'search_data.csv'\").fetchall())", True),
    ("import duckdb\nprint(duckdb.read_csv('search_data.csv').fetchall())", True),
    ("import duckdb\nprint(duckdb.read_csv('search_data.csv', nrows=1, header=None).fetchall())", False),
])
def test_search_read_marker_tracks_consumed_rows(workspace, source, consumed):
    result = workspace.run_python(source, track_search_reads=True)

    assert result["exit_code"] == 0, result
    assert result["search_rows_consumed"] is consumed, result


def test_multiline_csv_header_does_not_count_as_a_search_row(workspace):
    (workspace.workspace_dir / "search_data.csv").write_text('"multi\nline",x\n1,2\n', encoding="utf-8")
    source = "import csv\nwith open('search_data.csv') as stream:\n    print(next(csv.reader(stream)))"
    result = workspace.run_python(source, track_search_reads=True)

    assert result["exit_code"] == 0, result
    assert not result["search_rows_consumed"]
