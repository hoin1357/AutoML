"""Regression coverage for Search execution and row-consumption evidence."""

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
