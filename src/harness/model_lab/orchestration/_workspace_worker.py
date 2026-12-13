"""Trusted worker bootstrap; user code runs only after static and runtime guards.

Native SQL external access is disabled independently of Python audit events.
Scientific imports may read installed runtime code, never arbitrary host data.
"""

import ast
import builtins
import csv
import io
import json
import math
import numbers
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import time
import types


ALLOWED = {"pandas", "numpy", "scipy", "statsmodels", "sklearn", "duckdb", "math", "statistics",
           "json", "csv", "re", "datetime", "collections", "itertools", "pathlib", "io"}
STATIC_DENIAL_EXIT_CODE = 2
STATIC_DENIAL_FIELDS = {
    "disallowed_import": ("blocked_module", "blocked_symbol"),
    "unsafe_attribute_access": ("blocked_attribute",),
    "unsafe_call": ("blocked_symbol",),
    "unsafe_name": ("blocked_symbol",),
}
_IDENTIFIER = r"[A-Za-z_][A-Za-z_0-9]*"
_STATIC_TOKEN_PATTERNS = {
    "blocked_module": re.compile(rf"{_IDENTIFIER}(?:\.{_IDENTIFIER})*"),
    "blocked_attribute": re.compile(_IDENTIFIER),
    "blocked_symbol": re.compile(_IDENTIFIER),
}
BLOCKED = {
    "os", "sys", "subprocess", "socket", "urllib", "http", "requests", "ctypes", "ctypeslib",
    "importlib", "builtins", "inspect", "pickle", "joblib", "dill", "cloudpickle", "marshal",
    "eval", "exec", "compile", "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr",
    "type", "super", "breakpoint", "help", "input", "exit", "quit", "format", "format_map",
    "attrgetter", "methodcaller", "f_globals", "f_locals", "f_back", "gi_frame", "cr_frame", "tb_frame",
    "system", "popen", "spawn", "fork", "mmap", "memmap", "memoryview", "load", "dump", "save", "savez",
    "savez_compressed", "load_library", "fromfile", "tofile", "loadtxt", "genfromtxt",
    "load_model", "save_model", "load_extension", "install_extension", "register_filesystem",
    "read_pickle", "read_hdf", "to_pickle", "to_hdf", "read_sql", "to_sql", "read_html", "read_xml",
    # Arrow/HDF/native readers can bypass CPython's open audit event. EDA file
    # exchange uses audited CSV/text IO instead of exposing native file APIs.
    "read_parquet", "read_feather", "read_orc", "read_sas", "read_stata", "read_excel",
    "to_parquet", "to_feather", "to_orc", "to_stata", "to_excel", "read_spss",
    "read_json", "load_pickle", "from_formula", "formula", "computation", "core", "f2py",
    "read_clipboard", "to_clipboard", "ExcelFile", "ExcelWriter", "HDFStore", "DataSource",
    "symlink_to", "hardlink_to", "link_to", "chmod", "lchmod", "owner", "group",
    "testing", "tests", "test", "examples", "compat", "externals", "lib", "utils",
    "add_note", "with_traceback", "settrace", "setprofile", "set_option", "setoptions", "query",
}
# Bare identifiers can name ordinary values. Keep import paths, import aliases,
# attribute access, and the builtin namespace under the full policy.
_ALLOWED_LOCAL_NAMES = {"requests", "group", "query", "test", "_"}


class _StaticDenial(PermissionError):
    def __init__(self, reason_code, line, **details):
        super().__init__(reason_code)
        self.diagnostics = {"reason_code": reason_code, "line": line,
                            **static_denial_tokens(reason_code, details)}


def static_denial_tokens(reason_code, details):
    return {
        field: token for field in STATIC_DENIAL_FIELDS[reason_code]
        if isinstance(token := details.get(field), str) and len(token) <= 64
        and _STATIC_TOKEN_PATTERNS[field].fullmatch(token)
    }


def _unsafe_name(name):
    return name.startswith("_") or name in BLOCKED or name == "*"


def _unsafe_local_name(name):
    return name not in _ALLOWED_LOCAL_NAMES and _unsafe_name(name)


_GUARDED_MEMBERS = {"duckdb": {"query"}, "json": {"load", "dump"}}


def _validate_import(node):
    reason_code = "disallowed_import"
    if isinstance(node, ast.ImportFrom):
        if node.level or not node.module:
            raise _StaticDenial(reason_code, node.lineno, blocked_module=node.module)
        modules = [(node.module, node.lineno)]
    else:
        modules = [(alias.name, alias.lineno) for alias in node.names]
    for module, line in modules:
        if module.split(".")[0] not in ALLOWED:
            raise _StaticDenial(reason_code, line, blocked_module=module)
    for module, line in modules:
        if any(_unsafe_name(part) for part in module.split(".")):
            raise _StaticDenial(reason_code, line, blocked_module=module)
    for alias in node.names:
        if (isinstance(node, ast.ImportFrom) and _unsafe_name(alias.name)
                and alias.name not in _GUARDED_MEMBERS.get(node.module, ())):
            raise _StaticDenial(reason_code, alias.lineno, blocked_symbol=alias.name)
        if alias.asname and _unsafe_name(alias.asname):
            raise _StaticDenial(reason_code, alias.end_lineno, blocked_symbol=alias.asname)


def validate(source):
    tree = ast.parse(source, filename="workspace_code.py")
    nodes = list(ast.walk(tree))
    receivers = {}
    members = set()
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _validate_import(node)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in _GUARDED_MEMBERS:
                        receivers.setdefault(alias.asname or alias.name, set()).update(_GUARDED_MEMBERS[alias.name])
            else:
                members.update(alias.name for alias in node.names if alias.asname is None
                               and alias.name in _GUARDED_MEMBERS.get(node.module, ()))

    column_writes = set()
    for node in nodes:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(target := node.targets[0], ast.Attribute)
                and isinstance(target.value, ast.Name) and target.attr == "columns"):
            column_writes.add(target)
        if isinstance(node, ast.Attribute):
            # Prevent tampering with imported modules and guard objects.
            guarded = isinstance(node.value, ast.Name) and node.attr in receivers.get(node.value.id, ())
            if ((isinstance(node.ctx, (ast.Store, ast.Del)) and node not in column_writes)
                    or (_unsafe_name(node.attr) and not guarded)):
                raise _StaticDenial("unsafe_attribute_access", node.end_lineno, blocked_attribute=node.attr)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and _unsafe_local_name(node.func.id) and node.func.id not in members):
            raise _StaticDenial("unsafe_call", node.func.lineno, blocked_symbol=node.func.id)
        elif isinstance(node, ast.Name) and _unsafe_local_name(node.id) and node.id not in members:
            raise _StaticDenial("unsafe_name", node.lineno, blocked_symbol=node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and _unsafe_local_name(node.name):
            raise _StaticDenial("unsafe_name", node.lineno, blocked_symbol=node.name)
    class GuardMembers(ast.NodeTransformer):
        def visit_Assign(self, node):
            if node.targets[0] in column_writes:
                target = node.targets[0]
                call = ast.Call(ast.Name("_set_columns", ast.Load()), [self.visit(node.value), target.value], [])
                return ast.copy_location(ast.Expr(call), node)
            return self.generic_visit(node)

        def visit_Attribute(self, node):
            if _unsafe_name(node.attr):
                return ast.copy_location(ast.Call(ast.Name("_guarded_member", ast.Load()),
                                                  [node.value, ast.Constant(node.attr)], []), node)
            return self.generic_visit(node)

    return ast.fix_missing_locations(GuardMembers().visit(tree))


_QUOTED_SQL_PATH = re.compile(rb"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")
_SIMPLE_CSV_SCAN = re.compile(rb"read_csv(?:_auto)?\s*\(\s*'(?:[^']|'')*'\s*\)", re.I)


def _rewrite_csv_tables(connection, query, register):
    """Replace CSV sources at DuckDB's parsed table locations only."""
    if ".csv" not in query.lower():
        return query
    parsed = json.loads(connection.execute("SELECT json_serialize_sql(?)", [query]).fetchone()[0])
    if parsed["error"]:
        return query
    source = query.encode("utf-8")
    replacements = []
    pending = [parsed["statements"]]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
        if not isinstance(node, dict):
            continue
        pending.extend(node.values())
        if node.get("type") == "BASE_TABLE" and not (node["schema_name"] or node["catalog_name"]):
            path = node["table_name"]
            expression = _QUOTED_SQL_PATH
        elif node.get("type") == "TABLE_FUNCTION":
            function = node["function"]
            if (function.get("function_name") not in {"read_csv", "read_csv_auto"} or function["schema"]
                    or len(function["children"]) != 1 or function["children"][0]["type"] != "VALUE_CONSTANT"):
                continue
            path = function["children"][0]["value"].get("value")
            expression = _SIMPLE_CSV_SCAN
        else:
            continue
        if not isinstance(path, str) or not path.lower().endswith(".csv"):
            continue
        start = node["query_location"]
        if isinstance(start, int) and 0 <= start < len(source) and (match := expression.match(source, start)):
            replacements.append((start, match.end(), f'"{register(path)}"'.encode("ascii")))
    for start, end, table in sorted(replacements, reverse=True):
        source = source[:start] + table + source[end:]
    return source.decode("utf-8")


class _SearchStream:
    def __init__(self, stream, header_end, consume):
        self._stream = stream
        self._header_end = header_end
        self._consume = consume

    def __getattr__(self, name):
        operation = getattr(self._stream, name)
        if name not in {"read", "readline", "readlines", "read1", "readinto", "readinto1"}:
            return operation

        def read(*args, **kwargs):
            value = operation(*args, **kwargs)
            if value and self._stream.tell() > self._header_end:
                self._consume()
            return value
        return read

    def __iter__(self):
        return self

    def __next__(self):
        value = self.readline()
        if not value:
            raise StopIteration
        return value

    def __enter__(self):
        self._stream.__enter__()
        return self

    def __exit__(self, *args):
        return self._stream.__exit__(*args)


def _header_as_row(options):
    skipped = options.get("skiprows")
    if isinstance(skipped, int) and skipped > 0:
        return 0
    header = options.get("header", "infer")
    return int(header is None or (header == "infer" and options.get("names") is not None))


_INVALID_METRIC_TYPE = "Expected numeric aggregates."


def _type_error_cause(error):
    # pandas may quote the entire input series. Never format or forward its message.
    if type(error) is not TypeError or len(error.args) != 1 or type(error.args[0]) is not str:
        return ""
    message = error.args[0]
    if message == _INVALID_METRIC_TYPE:
        return "invalid_metric_type"
    if message == "boolean value of NA is ambiguous":
        return "nullable_value"
    if (re.fullmatch(r"(?:'[<>]=?' not supported between instances of |unsupported operand type\(s\) for [^:]+: )"
                     r"(?:'str' and '(?:int|float)'|'(?:int|float)' and 'str')", message)
            or message in ('can only concatenate str (not "int") to str', 'can only concatenate str (not "float") to str')
            or message.startswith("Could not convert string ") and message.endswith(" to numeric")
            or message.startswith("Cannot perform reduction ") and message.endswith(" with string dtype")):
        return "text_numeric_mismatch"
    return ""


def emit(n, **metrics):
    """Print one numeric summary, including numpy scalar results."""
    def scalar(value):
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            return int(value)
        if value is None or isinstance(value, numbers.Real) and not isinstance(value, bool):
            return None if value is None or math.isnan(value) else float(value)
        raise TypeError(_INVALID_METRIC_TYPE)

    print(json.dumps({key: scalar(value) for key, value in dict(n=n, **metrics).items()}, allow_nan=False))


def main(payload):
    source = payload["code"]
    try:
        tree = validate(source)
    except _StaticDenial as error:
        # This status is reserved for policy denials before any user code runs.
        print(json.dumps(error.diagnostics), file=sys.stderr)
        return STATIC_DENIAL_EXIT_CODE
    root = Path.cwd().resolve()
    notes = (root / "notes").resolve()
    runtime = [Path(p).resolve() for p in sys.path if p]
    realpath = os.path.realpath
    resolving = False
    search_read_marker = payload.get("search_read_marker")
    search_rows_consumed = False

    def checked(path, write=False, relative=False):
        nonlocal resolving
        if isinstance(path, int):
            raise PermissionError("Raw file descriptors are blocked.")
        value = os.fsdecode(path)
        if (".." in value.replace("\\", "/").split("/") or
                relative and (Path(value).is_absolute() or PureWindowsPath(value).drive)):
            raise PermissionError("Path traversal is blocked.")
        resolving = True
        try:
            resolved = Path(realpath(value))
        finally:
            resolving = False
        if not resolved.is_relative_to(notes if write else root):
            raise PermissionError("File access outside the allowed workspace is blocked.")
        # Alternate data streams and device names are not workspace files.
        relative_name = resolved.relative_to(root).as_posix()
        if ":" in relative_name or any(part.upper().split(".")[0] in
                {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)),
                 *(f"LPT{i}" for i in range(10))} for part in resolved.relative_to(root).parts):
            raise PermissionError("Special paths are blocked.")
        return resolved

    def consume():
        nonlocal search_rows_consumed
        search_rows_consumed = True

    def is_search_path(path):
        if search_read_marker and isinstance(path, (str, bytes, os.PathLike)):
            try:
                return checked(path, relative=True) == root / "search_data.csv"
            except PermissionError:
                pass
        return False

    def observe_frame(frame):
        if len(frame.index):
            consume()
        return frame

    def track_pandas_reads(module):
        def read_csv(filepath_or_buffer, *args, **kwargs):
            tracked_stream = isinstance(filepath_or_buffer, _SearchStream)
            parse_source = filepath_or_buffer._stream if tracked_stream else filepath_or_buffer
            result = pandas_read_csv(parse_source, *args, **kwargs)
            if tracked_stream or is_search_path(filepath_or_buffer):
                header_rows = _header_as_row(kwargs)
                rows_returned = 0

                def observe_rows(frame):
                    nonlocal rows_returned
                    rows_returned += len(frame.index)
                    if rows_returned > header_rows:
                        consume()
                    return frame

                if isinstance(result, module.io.parsers.TextFileReader):
                    read = result.read
                    result.read = lambda *args, **kwargs: observe_rows(read(*args, **kwargs))
                else:
                    observe_rows(result)
            return result

        nonlocal pandas_read_csv
        if pandas_read_csv is None:
            pandas_read_csv = module.read_csv
            if search_read_marker:
                module.read_csv = module.io.parsers.read_csv = read_csv

    def create_duckdb_api():
        duckdb = original_import("duckdb")
        connection = duckdb.connect(":memory:", config={"enable_external_access": "false",
            "autoinstall_known_extensions": "false", "autoload_known_extensions": "false", "threads": "1"})
        connection.execute("SET lock_configuration=true")
        tables = []
        table_prefix = "workspace_csv_" + os.urandom(8).hex()

        def read_csv(path, **kwargs):
            relative_path = checked(path, relative=True).relative_to(root)
            approved_import("pandas")
            frame = pandas_read_csv(relative_path, **kwargs)
            relation = connection.from_df(frame)
            # DuckDB infers the map schema using an empty frame and passes real
            # rows during execution. Binding the relation alone records nothing.
            header_rows = _header_as_row(kwargs)
            if is_search_path(relative_path) and len(frame.index) > header_rows:
                return relation.map(observe_frame)
            return relation

        def csv_table(path):
            table = f"{table_prefix}_{len(tables)}"
            relation = read_csv(path)
            relation.create_view(table)
            tables.append(relation)
            return table

        def sql(query, *args, **kwargs):
            if not isinstance(query, str):
                raise ValueError("SQL must be text.")
            return connection.sql(_rewrite_csv_tables(connection, query, csv_table), *args, **kwargs)

        def connect(database=":memory:", **kwargs):
            if database != ":memory:" or kwargs:
                raise PermissionError("Only the guarded in-memory database is available.")
            return sql_api

        return types.SimpleNamespace(sql=sql, query=sql, execute=sql, connect=connect,
                                     read_csv=read_csv, from_df=connection.from_df)

    def import_in_progress():
        frame = sys._getframe(2)
        while frame:
            if frame.f_code.co_filename.startswith("<frozen importlib"):
                return True
            if frame.f_code.co_filename == "workspace_code.py":
                break
            frame = frame.f_back
        return False

    def runtime_import(path):
        nonlocal resolving
        try:
            resolving = True
            try:
                resolved = Path(realpath(os.fsdecode(path)))
            finally:
                resolving = False
            if not any(resolved.is_relative_to(base) for base in runtime):
                return False
            return import_in_progress()
        except (TypeError, ValueError):
            pass
        return False

    def audit(event, args):
        # Installed native libraries initialize inside their import statements.
        # Keep their setup probes scoped to importlib and the trusted runtime.
        if event == "ctypes.dlopen" and import_in_progress():
            library = args[0]
            if library in (None, "kernel32", "kernel32.dll") or runtime_import(library):
                return
        if event == "ctypes.dlsym" and import_in_progress():
            return
        if event in {"winreg.OpenKey", "winreg.QueryValue", "winreg.EnumKey", "winreg.EnumValue"} and import_in_progress():
            return
        if event == "winreg.ConnectRegistry" and args[0] is None and import_in_progress():
            return
        if event.startswith(("subprocess.", "socket.", "urllib.", "http.", "ctypes.", "winreg.")):
            raise PermissionError(f"Network and process access are blocked ({event}).")
        if event == "open":
            path, mode, flags = args
            write = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if not write and runtime_import(path):
                return
            checked(path, write, relative=True)
        elif event.startswith("os."):
            operation = event[3:]
            if operation in {"putenv", "unsetenv"} and import_in_progress():
                return
            if (operation in {"listdir", "scandir", "add_dll_directory"} and args[0] is not None
                    and runtime_import(args[0])):
                return
            if operation in {"listdir", "scandir"}:
                checked(args[0] if args[0] is not None else ".")
            elif operation in {"remove", "rmdir", "mkdir", "truncate", "utime"}:
                checked(args[0], True)
                if any(isinstance(arg, int) and arg >= 0 for arg in args[2:]):
                    raise PermissionError("Directory descriptors are blocked.")
            elif operation in {"rename"}:
                checked(args[0], True)
                checked(args[1], True)
                if any(arg != -1 for arg in args[2:]):
                    raise PermissionError("Directory descriptors are blocked.")
            else:
                raise PermissionError(f"OS operation is blocked ({operation}).")
        elif event in {"sys.settrace", "sys.setprofile", "sys.addaudithook", "code.__new__", "function.__new__"}:
            if event in {"code.__new__", "function.__new__"} and import_in_progress():
                return
            raise PermissionError(f"Runtime modification is blocked ({event}).")

    # stat/access/readlink lack CPython audit events; guard those explicitly.
    def guard_metadata(function):
        def guarded(path, *args, **kwargs):
            if not resolving and not runtime_import(path):
                checked(path)
            if kwargs.get("dir_fd") is not None:
                raise PermissionError("Directory descriptors are blocked.")
            return function(path, *args, **kwargs)
        return guarded
    for name in ("stat", "lstat", "access", "readlink"):
        setattr(os, name, guard_metadata(getattr(os, name)))
    sys.addaudithook(audit)
    original_import = builtins.__import__
    pandas_read_csv = None
    sql_api = None

    def approved_import(name, globals=None, locals=None, fromlist=(), level=0):
        nonlocal sql_api
        # CPython's datetime.strftime (also used by pandas Timestamp) asks the
        # calling frame for time with an empty list. Keep source imports blocked.
        if name == "time" and not level and fromlist == []:
            return types.SimpleNamespace(strftime=time.strftime)
        # DuckDB's native query execution looks up sys through the frame's
        # import hook. Source imports of sys still fail AST validation.
        if sql_api is not None and not level and name == "sys":
            return sys
        if level or name.split(".")[0] not in ALLOWED:
            raise PermissionError("Import is blocked.")
        if name == "duckdb":
            if sql_api is None:
                sql_api = create_duckdb_api()
            return sql_api
        if name.startswith("duckdb."):
            raise PermissionError("DuckDB submodules are blocked.")
        module = original_import(name, globals, locals, fromlist, level)
        if name.split(".")[0] == "pandas":
            track_pandas_reads(sys.modules["pandas"])
        return module

    def guarded_member(module, name):
        if module is json and name in _GUARDED_MEMBERS["json"]:
            return getattr(json, name)
        if sql_api is not None and module is sql_api and name in _GUARDED_MEMBERS["duckdb"]:
            return getattr(sql_api, name)
        raise PermissionError("Unsafe attribute access is blocked.")

    def set_columns(labels, frame):
        pandas = sys.modules.get("pandas")
        if pandas is None or type(frame) is not pandas.DataFrame:
            raise PermissionError("Only DataFrame column labels can be assigned.")
        frame.columns = labels

    def aggregate_print(*args, **kwargs):
        # A bare print(metrics) can be serialized without evaluating Python reprs.
        if not kwargs and len(args) == 1 and type(args[0]) is dict and "n" in args[0]:
            emit(**args[0])
        else:
            print(*args, **kwargs)

    def _prediction_table(bundle_id):
        if type(bundle_id) is not str or not re.fullmatch(r"[A-Za-z0-9_-]+", bundle_id):
            raise ValueError("Expected a candidate ID.")
        pd = approved_import("pandas")
        path = f"candidates/{bundle_id}/search_predictions.csv"
        return pd.read_csv(path, dtype=str, keep_default_na=False)

    def prediction_rows(bundle_id):
        data = _prediction_table(bundle_id)
        prediction_columns = {"predicted", "predicted_prob"}.intersection(data)
        if len(prediction_columns) != 1 or {"predicted_class", "predicted_score"}.intersection(data):
            raise ValueError("Expected regression predictions or binary probabilities.")
        column = prediction_columns.pop()
        actual = data["actual"] = data["actual"].astype(float)
        prediction = data[column] = data[column].astype(float)
        if column == "predicted_prob" and (not actual.isin([0, 1]).all() or not prediction.between(0, 1).all()):
            raise ValueError("Expected binary labels and probabilities.")
        residual = actual - prediction
        if not len(residual) or not residual.abs().lt(math.inf).all():
            raise ValueError("Expected finite prediction errors.")
        data["residual"], data["abs_error"] = residual, residual.abs()
        return data

    def residuals(bundle_id):
        data = prediction_rows(bundle_id)
        with open("execution_contract.json", encoding="utf-8") as stream:
            contract = json.load(stream)
        # Convert only declared measurements in the already masked Search snapshot.
        # Keep the exact CSV keys for grouping and paired row checks in the other helpers.
        pd = approved_import("pandas")
        numeric = {"integer", "int", "int32", "int64", "float", "float32", "float64", "double",
                   "decimal", "number", "numeric", "ratio", "count"}
        keys = {"fold_id", contract.get("group_col"), contract.get("row_id_col")}
        types = contract.get("column_types", {})
        for name in contract.get("feature_cols", []):
            if name in data and name not in keys and types.get(name) in numeric:
                data[name] = pd.to_numeric(data[name].replace("", float("nan")), errors="raise")
        return data

    def _paired_rows(left, right, row_id, outputs):
        if len(left) != len(right) or ("predicted" in left) != ("predicted" in right):
            raise ValueError("Search row counts or prediction types differ.")
        if row_id:
            keys = ["fold_id", row_id]
            if left[keys].eq("").any().any() or right[keys].eq("").any().any():
                raise ValueError("Expected complete Search keys.")
            left = left.set_index(keys, verify_integrity=True)
            right = right.set_index(keys, verify_integrity=True).reindex(left.index)
        else:
            # Without an ID only unambiguous, identical public rows in the same order qualify.
            rows = left.drop(columns=outputs)
            if ("fold_id" not in rows or len(rows.columns) <= 2
                    or not rows.equals(right.drop(columns=outputs))):
                raise ValueError("Expected identical Search rows.")
            if rows.duplicated().any():
                # Copies can be paired only if permuting them cannot change
                # any reported comparison. Never resolve ambiguity by row order.
                for data in (left, right):
                    if not rows.duplicated().equals(data.duplicated()):
                        raise ValueError("Ambiguous repeated Search rows.")
        if not left.actual.equals(right.actual):
            raise ValueError("Search rows or labels differ.")
        return left, right

    def compare_features(first, second, min_n=5):
        if type(min_n) is not int or min_n < 5:
            raise ValueError("Expected min_n >= 5.")
        with open("execution_contract.json", encoding="utf-8") as stream:
            contract = json.load(stream)
        row_id = contract.get("row_id_col")
        if contract.get("task") == "multiclass":
            left, right = _prediction_table(first), _prediction_table(second)
            features = set(contract.get("feature_cols", ()))
            outputs = ["predicted_class", *(key for key in left if key.startswith("prob_") and key not in features)]
            left, right = _paired_rows(left, right, row_id, outputs)
            if len(left) < min_n:
                return emit(len(left))
            correct = left.actual == left.predicted_class
            other = right.actual == right.predicted_class
            folds = left.index.get_level_values("fold_id") if row_id else left["fold_id"]
            return emit(len(left), first_accuracy=correct.mean(), second_accuracy=other.mean(),
                        first_fold_mean_accuracy=correct.groupby(folds, sort=False).mean().mean(),
                        second_fold_mean_accuracy=other.groupby(folds, sort=False).mean().mean(),
                        accuracy_gain=other.mean() - correct.mean(), improved_rate=(~correct & other).mean(),
                        worsened_rate=(correct & ~other).mean(), tied_rate=(correct == other).mean(),
                        both_wrong_rate=(~correct & ~other).mean(),
                        disagreement_rate=(left.predicted_class != right.predicted_class).mean())
        left, right = prediction_rows(first), prediction_rows(second)
        outputs = ["predicted" if "predicted" in left else "predicted_prob", "residual", "abs_error"]
        left, right = _paired_rows(left, right, row_id, outputs)
        if len(left) < min_n:
            return emit(len(left))
        gain = left.abs_error - right.abs_error
        emit(len(left), first_mae=left.abs_error.mean(), second_mae=right.abs_error.mean(), mae_gain=gain.mean(),
             first_mean_residual=left.residual.mean(), second_mean_residual=right.residual.mean(),
             improved_rate=(gain > 0).mean(), tied_rate=(gain == 0).mean(), worsened_rate=(gain < 0).mean(),
             both_under_rate=((left.residual > 0) & (right.residual > 0)).mean(),
             both_over_rate=((left.residual < 0) & (right.residual < 0)).mean())

    def error_summary(bundle_id, by="fold_id", min_n=5):
        if (by is not None and type(by) is not str) or type(min_n) is not int or min_n < 5:
            raise ValueError("Expected a column name or None, and min_n >= 5.")
        data = prediction_rows(bundle_id)
        if len(data) < min_n:
            return emit(len(data))
        pd = approved_import("pandas")
        residual = data.residual
        errors = pd.DataFrame({"mean_residual": residual, "mae": residual.abs(), "mse": residual ** 2})
        metrics = {"mean_residual": residual.mean(), "mae": errors.mae.mean(), "rmse": math.sqrt(errors.mse.mean())}
        if by is not None:
            grouped = errors.groupby(data[by], sort=False)
            stats = grouped.mean()
            stats["n"] = grouped.size()
            eligible = stats[stats.n >= min_n]
            metrics.update(groups=len(stats), eligible_groups=len(eligible))
            # Rank only. Never use category values or IDs as output keys.
            for rank, row in enumerate(eligible.nlargest(8, "mae").itertuples(index=False), 1):
                metrics.update({f"g{rank}_n": row.n, f"g{rank}_mean_residual": row.mean_residual,
                                f"g{rank}_mae": row.mae, f"g{rank}_rmse": math.sqrt(row.mse)})
        emit(len(errors), **metrics)

    original_open = io.open
    header_end = None

    def tracked_open(file, *args, **kwargs):
        nonlocal header_end
        stream = original_open(file, *args, **kwargs)
        opener = kwargs.get("opener", args[6] if len(args) > 6 else None)
        if opener is not None or not is_search_path(file):
            return stream
        if header_end is None:
            with original_open("search_data.csv", encoding="utf-8", newline="") as header:
                next(csv.reader(iter(header.readline, "")), None)
                header_end = header.tell()
        return _SearchStream(stream, header_end, consume)

    safe_builtins = {name: value for name, value in vars(builtins).items()
                     if name not in BLOCKED and not name.startswith("_")}
    safe_builtins["__import__"] = approved_import
    if payload.get("aggregate_only"):
        safe_builtins["print"] = aggregate_print
    if search_read_marker:
        safe_builtins["open"] = io.open = tracked_open
    lab = types.SimpleNamespace(residuals=residuals, error_summary=error_summary, compare_features=compare_features)
    class WorkspaceScope(dict):
        def __missing__(self, name):
            # Each call starts fresh. Load the masked Search table only when
            # code actually uses it, via the normal tracked import and reader.
            if name in ("pd", "np"):
                value = approved_import("pandas" if name == "pd" else "numpy")
            elif name == "df":
                value = approved_import("pandas").read_csv("search_data.csv")
            else:
                raise KeyError(name)
            self[name] = value
            return value

    scope = WorkspaceScope(__builtins__=safe_builtins, __name__="workspace", _guarded_member=guarded_member,
                           lab=lab, _set_columns=set_columns, emit=emit, error_summary=error_summary)
    exec(compile(tree, "workspace_code.py", "exec"), scope, scope)
    if search_rows_consumed:
        print(search_read_marker, file=sys.stderr)


if __name__ == "__main__":
    payload = json.loads(sys.stdin.read())
    try:
        exit_code = main(payload)
    except BaseException as error:
        # Do not invoke traceback/linecache: those would read runtime source files.
        trace = error.__traceback__
        lines = []
        while trace:
            if trace.tb_frame.f_code.co_filename == "workspace_code.py":
                lines.append(trace.tb_lineno)
            trace = trace.tb_next
        if payload.get("aggregate_only"):
            line = lines[-1] if lines else error.lineno if isinstance(error, SyntaxError) else 0
            cause = _type_error_cause(error)
            print(f"\nworkspace_error {type(error).__name__} {line} {cause}", file=sys.stderr)
        else:
            locations = [f'  File "workspace_code.py", line {line}' for line in lines]
            print("\n".join([*locations, type(error).__name__ + ": " + str(error)]), file=sys.stderr)
        sys.exit(1)
    sys.exit(exit_code)
