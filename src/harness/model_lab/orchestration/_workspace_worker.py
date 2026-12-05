"""Trusted worker bootstrap; user code runs only after static and runtime guards.

Native SQL external access is disabled independently of Python audit events.
Scientific imports may read installed runtime code, never arbitrary host data.
"""

import ast
import builtins
import importlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import types


ALLOWED = {"pandas", "numpy", "scipy", "statsmodels", "sklearn", "duckdb", "math", "statistics",
           "json", "csv", "re", "datetime", "collections", "itertools", "pathlib", "io"}
BLOCKED = {
    "os", "sys", "subprocess", "socket", "urllib", "http", "requests", "ctypes", "ctypeslib",
    "importlib", "builtins", "inspect", "pickle", "joblib", "dill", "cloudpickle", "marshal",
    "eval", "exec", "compile", "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr",
    "type", "super", "breakpoint", "help", "input", "exit", "quit", "format", "format_map",
    "attrgetter", "methodcaller", "f_globals", "f_locals", "f_back", "gi_frame", "cr_frame", "tb_frame",
    "system", "popen", "spawn", "fork", "mmap", "memmap", "load", "dump", "save", "savez",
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


def validate(source):
    tree = ast.parse(source, filename="workspace_code.py")
    for node in ast.walk(tree):
        names = []
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom):
                if node.level or not node.module:
                    raise PermissionError("Relative imports are blocked.")
                modules = [node.module]
            else:
                modules = [alias.name for alias in node.names]
            for module in modules:
                if module.split(".")[0] not in ALLOWED:
                    raise PermissionError("Module is not allowed in workspace exploration.")
                names.extend(module.split("."))
            for alias in node.names:
                names.extend(alias.name.split("."))
                if alias.asname:
                    names.append(alias.asname)
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
            # Prevent tampering with imported modules and guard objects.
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise PermissionError("Attribute assignment is blocked.")
        elif isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        if any(name.startswith("_") or name in BLOCKED or name == "*" for name in names):
            raise PermissionError("Unsafe Python access is blocked.")
    return tree


def main():
    payload = json.loads(sys.stdin.read())
    source = payload["code"]
    tree = validate(source)
    root = Path.cwd().resolve()
    notes = (root / "notes").resolve()
    runtime = [Path(p).resolve() for p in sys.path if p]
    realpath = os.path.realpath
    resolving = False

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

    # Trusted imports happen before guards; user imports only retrieve approved
    # modules. Lazy imports later may read runtime code through importlib only.
    modules = {name: importlib.import_module(name) for name in ALLOWED}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] != "duckdb":
                    importlib.import_module(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module.split(".")[0] != "duckdb":
            importlib.import_module(node.module)
    pd, duckdb = modules["pandas"], modules["duckdb"]
    connection = duckdb.connect(":memory:", config={"enable_external_access": "false",
        "autoinstall_known_extensions": "false", "autoload_known_extensions": "false", "threads": "1"})
    connection.execute("SET lock_configuration=true")

    def sql(query, *args, **kwargs):
        if not isinstance(query, str):
            raise ValueError("SQL must be text.")
        def csv_table(match):
            path = checked(match.group(1), relative=True)
            table = "workspace_csv_" + str(len(tables))
            frame = pd.read_csv(path.relative_to(root))
            tables.append(frame)
            connection.register(table, frame)
            return '"' + table + '"'
        # Only quoted relative CSV paths gain access. Every other native DuckDB
        # reader remains disabled, including ATTACH, COPY, URLs and extensions.
        query = re.sub(r"\bread_csv(?:_auto)?\(\s*'([^']+\.[cC][sS][vV])'\s*\)", csv_table, query, flags=re.I)
        query = re.sub(r"'([^']+\.[cC][sS][vV])'", csv_table, query)
        return connection.sql(query, *args, **kwargs)

    tables = []
    def connect(database=":memory:", **kwargs):
        if database != ":memory:" or kwargs:
            raise PermissionError("Only the guarded in-memory database is available.")
        return sql_api
    def read_csv(path, **kwargs):
        frame = pd.read_csv(checked(path, relative=True).relative_to(root), **kwargs)
        return connection.from_df(frame)
    sql_api = types.SimpleNamespace(sql=sql, query=sql, execute=sql, connect=connect,
                                    read_csv=read_csv, from_df=connection.from_df)
    modules["duckdb"] = sql_api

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
            frame = sys._getframe(2)
            while frame:
                if frame.f_code.co_filename.startswith("<frozen importlib"):
                    return True
                if frame.f_code.co_filename == "workspace_code.py":
                    break
                frame = frame.f_back
        except (TypeError, ValueError):
            pass
        return False

    def audit(event, args):
        if event.startswith(("subprocess.", "socket.", "urllib.", "http.", "ctypes.", "winreg.")):
            raise PermissionError("Network and process access are blocked.")
        if event == "open":
            path, mode, flags = args
            write = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if not write and runtime_import(path):
                return
            checked(path, write, relative=True)
        elif event.startswith("os."):
            operation = event[3:]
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
                raise PermissionError("OS operation is blocked.")
        elif event in {"sys.settrace", "sys.setprofile", "sys.addaudithook", "code.__new__", "function.__new__"}:
            raise PermissionError("Runtime modification is blocked.")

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
    def approved_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in ALLOWED:
            raise PermissionError("Import is blocked.")
        if name.split(".")[0] == "duckdb":
            return sql_api
        return original_import(name, globals, locals, fromlist, level)
    safe_builtins = {name: value for name, value in vars(builtins).items()
                     if name not in BLOCKED and not name.startswith("_")}
    safe_builtins["__import__"] = approved_import
    scope = {"__builtins__": safe_builtins, "__name__": "workspace"}
    exec(compile(tree, "workspace_code.py", "exec"), scope, scope)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        # Do not invoke traceback/linecache: those would read runtime source files.
        trace = error.__traceback__
        lines = []
        while trace:
            if trace.tb_frame.f_code.co_filename == "workspace_code.py":
                lines.append(f'  File "workspace_code.py", line {trace.tb_lineno}')
            trace = trace.tb_next
        print("\n".join([*lines, type(error).__name__ + ": " + str(error)]), file=sys.stderr)
        sys.exit(1)
