"""Validate and run open model pipelines in a fresh isolated worker."""

import ast
from collections.abc import Iterable
from dataclasses import dataclass
import json
import keyword
import math
import pickle
import struct
import sys

import numpy as np
import pandas as pd

from ._kitchen_sandbox import COMPONENT_EXPORTS, SandboxError, run_worker


PARITY_TOLERANCE = 1e-12
_MAX_SOURCE_BYTES = 128 * 1024
_MAX_MODEL_BYTES = 256 * 1024 * 1024
DEFAULT_WORKER_TIMEOUT_SECONDS = 600
_ALLOWED_MODULES = frozenset({
    "math", "statistics", "datetime", "collections", "itertools", "functools",
    "re", "json", "numbers", "typing", "numpy", "pandas", "scipy", "sklearn",
    "lightgbm", "xgboost", "catboost", "statsmodels",
    "optuna", "statsforecast", "shap", "mapie", "category_encoders",
    "warnings", "copy", "dataclasses", "enum", "bisect", "heapq", "operator", "decimal", "fractions",
})
_BLOCKED_NAMES = frozenset({
    "subprocess", "socket", "urllib", "http", "requests", "ftplib", "smtplib",
    "ctypes", "ctypeslib", "shutil", "pathlib", "os", "sys", "importlib",
    "inspect", "builtins", "pickle", "dill", "cloudpickle", "joblib", "marshal",
    "eval", "exec", "compile", "open", "input", "breakpoint", "help", "exit", "quit",
    "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr", "type",
    "attrgetter", "methodcaller",  # String-based attribute traversal bypasses the AST checks.
    "format", "format_map", "f_globals", "f_locals", "f_back", "gi_frame", "cr_frame", "tb_frame",
    "system", "popen", "spawn", "fork", "mmap", "memmap", "load_library",
    "load", "dump", "save", "savez", "savez_compressed", "loadtxt",
    "genfromtxt", "fromfile", "tofile", "load_model", "save_model", "load_extension",
    "install_extension", "register_filesystem", "get_file", "set_eng_float_format",
    "to_csv", "to_excel", "to_parquet", "to_pickle", "to_hdf", "to_feather",
    "to_sql", "to_stata", "to_json", "to_xml", "to_orc", "to_clipboard",
    "ExcelFile", "ExcelWriter", "HDFStore", "DataSource", "query",
})
_BLOCKED_MODULE_PARTS = frozenset({
    "examples", "testing", "tests", "compat", "externals", "ctypeslib", "io", "lib",
})
_ALLOWED_DUNDER_DEFINITIONS = frozenset({
    "__init__", "__call__", "__len__", "__repr__", "__str__", "__getitem__", "__eq__",
})
_HOST_ONLY_COMPONENT_ACCESS = frozenset({
    'registry', 'inspect_component', 'get_component', 'list_components',
    'broker', 'referee', 'kitchen', 'paths',
})


class KitchenSecurityError(ValueError):
    """The candidate source violates the kitchen's static contract."""


class KitchenExecutionError(RuntimeError):
    """A validated candidate failed inside the isolated worker."""

    def __init__(self, *args, candidate_traceback=None, candidate_error_type=None, worker_mode=None):
        super().__init__(*args)
        self.candidate_traceback = candidate_traceback
        self.candidate_error_type = candidate_error_type
        self.worker_mode = worker_mode


@dataclass(frozen=True)
class KitchenResult:
    predictions: np.ndarray
    model_bytes: bytes
    parity_max_error: float


@dataclass(frozen=True)
class KitchenBatchResult:
    predictions: list[np.ndarray]
    model_bytes: bytes
    parity_max_error: float
    blend_weights: tuple[float, ...] | None = None
    training_diagnostics: dict | None = None


def validate_extra_allowed_modules(modules: Iterable[str] = ()) -> tuple[str, ...]:
    """Validate host approvals; a package request never grants import access.

    Only top-level public Python module names are accepted. This is a static
    import policy, not a replacement for the worker's OS isolation.
    """
    if isinstance(modules, (str, bytes)):
        raise KitchenSecurityError("extra_allowed_modules must be an iterable of module names.")
    try:
        names = tuple(modules)
    except TypeError as exc:
        raise KitchenSecurityError("Invalid extra_allowed_modules.") from exc
    for name in names:
        if (not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name)
                or name.casefold().startswith(("_", "harness")) or name in _BLOCKED_NAMES
                or name.casefold() in _BLOCKED_NAMES
                or name.casefold() in _BLOCKED_MODULE_PARTS
                or name.casefold() in sys.stdlib_module_names and name not in _ALLOWED_MODULES):
            raise KitchenSecurityError(f"Extra allowed module {name!r} is blocked.")
    return tuple(sorted(set(names)))


def _import_name(path, node, *, from_import=False, allowed_modules=_ALLOWED_MODULES):
    if path == 'harness' or path.startswith('harness.'):
        base = 'harness.model_lab.components'
        allowed = {base, *(f'{base}.{module}' for module in COMPONENT_EXPORTS)}
        if from_import:
            allowed.update(f'{base}.{name}' for names in COMPONENT_EXPORTS.values() for name in names)
            allowed.update(f'{base}.{module}.{name}' for module, names in COMPONENT_EXPORTS.items() for name in names)
        if path not in allowed:
            raise KitchenSecurityError(f"Candidate import {path!r} is blocked (line {node.lineno}).")
        return
    root, *parts = path.split(".")
    if root not in allowed_modules or any(
        part.startswith("_") or part in _BLOCKED_NAMES or part in _BLOCKED_MODULE_PARTS
        for part in parts
    ):
        raise KitchenSecurityError(f"Candidate import {path!r} is blocked (line {node.lineno}).")


def _blocked_access(name):
    return name.startswith(("__", "read_", "fetch_")) or name in _BLOCKED_NAMES


def validate_candidate(source: str, *, extra_allowed_modules: Iterable[str] = ()) -> None:
    """Reject external access, reflection and code-generation primitives before launch."""
    allowed_modules = _ALLOWED_MODULES | set(validate_extra_allowed_modules(extra_allowed_modules))
    if not isinstance(source, str) or not 0 < len(source.encode("utf-8")) <= _MAX_SOURCE_BYTES:
        raise KitchenSecurityError("Candidate source must be nonempty UTF-8 within the size limit.")
    try:
        tree = ast.parse(source, filename="candidate_pipeline.py")
    except (SyntaxError, UnicodeError, RecursionError) as exc:
        raise KitchenSecurityError("Candidate source could not be parsed.") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                _import_name(name.name, node, allowed_modules=allowed_modules)
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module is None:
                raise KitchenSecurityError(f"Relative candidate imports are blocked (line {node.lineno}).")
            if node.module != "__future__" or [name.name for name in node.names] != ["annotations"]:
                for name in node.names:
                    if name.name == "*":
                        raise KitchenSecurityError(f"Wildcard candidate imports are blocked (line {node.lineno}).")
                    # Importing the parent harness/model_lab packages is never allowed.
                    if node.module in {'harness', 'harness.model_lab'}:
                        raise KitchenSecurityError(f"Candidate import {node.module!r} is blocked (line {node.lineno}).")
                    _import_name(f"{node.module}.{name.name}", node, from_import=True, allowed_modules=allowed_modules)
        elif isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if _blocked_access(name) or isinstance(node, ast.Attribute) and (
                name.startswith("_") or name in _HOST_ONLY_COMPONENT_ACCESS
            ):
                raise KitchenSecurityError(f"Candidate access {name!r} is blocked (line {node.lineno}).")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if _blocked_access(node.name) and node.name not in _ALLOWED_DUNDER_DEFINITIONS:
                raise KitchenSecurityError(f"Candidate definition {node.name!r} is blocked (line {node.lineno}).")

    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    if not {"fit", "predict"}.issubset(functions):
        raise KitchenSecurityError("Candidate source must define top-level fit and predict functions.")


def _frame(data, *, target_col=None):
    if not isinstance(data, pd.DataFrame) or not len(data) or not data.columns.is_unique:
        raise ValueError("The kitchen needs a nonempty DataFrame with unique columns.")
    safe = pd.DataFrame(data).reset_index(drop=True)
    if target_col is not None:
        safe = safe.drop(columns=[target_col], errors="ignore")
    return safe


def _batches(batches, target_col):
    prepared = [(_frame(frame, target_col=target_col), dict(context)) for frame, context in batches]
    if not prepared:
        raise ValueError("The kitchen needs at least one prediction batch.")
    return prepared


def _candidate_traceback(source, error, frames):
    if error not in {
        'IndexError', 'KeyError', 'ValueError', 'TypeError', 'AttributeError',
        'ZeroDivisionError', 'RuntimeError', 'ImportError', 'NameError',
        'FloatingPointError', 'MemoryError', 'LinAlgError', 'NotFittedError',
    } or frames is None:
        return None
    if not isinstance(frames, list) or not 0 < len(frames) <= 16:
        raise ValueError("Invalid candidate traceback.")
    source_lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    safe_lines = _safe_source_lines('\n'.join(source_lines))
    formatted = ["Traceback (most recent call last):"]
    for frame in frames:
        if not isinstance(frame, list) or len(frame) != 2:
            raise ValueError("Invalid candidate traceback frame.")
        line, name = frame
        if type(line) is not int or not 1 <= line <= len(source_lines):
            raise ValueError("Invalid candidate traceback line.")
        if not isinstance(name, str) or not (name.isidentifier() or name in {
            "<module>", "<lambda>", "<listcomp>", "<dictcomp>", "<setcomp>", "<genexpr>",
        }):
            raise ValueError("Invalid candidate traceback function.")
        formatted.append(f'  File "candidate_pipeline.py", line {line}, in {name}')
        formatted.append(f"    {safe_lines[line - 1].strip()[:240]}")
    formatted.append(error)
    return "\n".join(formatted)


def _safe_source_lines(source):
    # Strip literal contents/comments: candidate literals can themselves contain
    # secrets or paths. Never interpolate exception text or evaluated values.
    import io
    import tokenize
    try:
        lines = source.split('\n')
        spans = []
        fstring_start, nesting = None, 0
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == getattr(tokenize, 'FSTRING_START', -1):
                if not nesting:
                    fstring_start = token.start
                nesting += 1
            elif token.type == getattr(tokenize, 'FSTRING_END', -1):
                nesting -= 1
                if not nesting:
                    spans.append((fstring_start, token.end))
            elif not nesting and token.type in (tokenize.STRING, tokenize.COMMENT):
                spans.append((token.start, token.end))
        for (start_row, start_col), (end_row, end_col) in reversed(spans):
            if start_row == end_row:
                lines[start_row - 1] = lines[start_row - 1][:start_col] + "'<redacted>'" + lines[end_row - 1][end_col:]
            else:
                lines[start_row - 1] = lines[start_row - 1][:start_col] + "'<redacted>'"
                for row in range(start_row, end_row - 1):
                    lines[row] = '<source omitted>'
                lines[end_row - 1] = '<source omitted>' + lines[end_row - 1][end_col:]
        return lines
    except (tokenize.TokenError, IndentationError):
        return ['<source omitted>'] * len(source.split('\n'))


class _WorkerResponse(tuple):
    """Keep legacy three-value unpacking while adding optional host metadata."""

    def __new__(cls, predictions, model, weights, diagnostics):
        result = super().__new__(cls, (predictions, model, weights))
        result.training_diagnostics = diagnostics
        return result


def _request(payload, timeout):
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("The kitchen timeout must be a positive finite number.")
    try:
        if payload["mode"] == "fit":
            head = {key: value for key, value in payload.items() if key != "batches"}
            request = pickle.dumps(head, protocol=4) + pickle.dumps(payload["batches"], protocol=4)
        else:
            request = pickle.dumps(payload, protocol=4)
        answer = run_worker(request, timeout)
        size, = struct.unpack("!Q", answer[:8])
        if not 0 < size <= len(answer) - 8:
            raise ValueError("Invalid response framing.")
        metadata = json.loads(answer[8:8 + size])
        if "error" in metadata:
            error = metadata["error"]
            if not isinstance(error, str) or not error.isidentifier() or len(error) > 64:
                raise ValueError("Invalid response error.")
            raise KitchenExecutionError(
                f"Candidate {payload['mode']} failed inside the kitchen ({error}).",
                candidate_traceback=_candidate_traceback(payload["source"], error, metadata.get("candidate_traceback")),
                candidate_error_type=error, worker_mode=payload["mode"],
            )
        weights = metadata.get("blend_weights")
        if weights is not None:
            if not isinstance(weights, list) or not 2 <= len(weights) <= 16 or any(
                type(value) not in {int, float} or not 0.0 <= value <= 1.0 for value in weights
            ) or not math.isclose(sum(weights), 1.0, abs_tol=PARITY_TOLERANCE, rel_tol=0):
                raise ValueError("Invalid blend weights.")
            weights = tuple(weights)
        from .components.contracts import _training_diagnostics
        return _WorkerResponse([np.asarray(values, dtype=float) for values in metadata["predictions"]],
                               answer[8 + size:], weights, _training_diagnostics(metadata.get('training_diagnostics')))
    except SandboxError as exc:
        raise KitchenExecutionError(str(exc), worker_mode=payload["mode"]) from exc
    except (IndexError, KeyError, TypeError, ValueError, struct.error) as exc:
        raise KitchenExecutionError("The kitchen returned an invalid response.", worker_mode=payload["mode"]) from exc


def _validate_predictions(predictions, batches):
    if len(predictions) != len(batches) or any(
        values.ndim not in (1, 2) or values.shape[0] != len(frame) or not np.isfinite(values).all()
        for values, (frame, _context) in zip(predictions, batches)
    ):
        raise KitchenExecutionError("The kitchen returned invalid prediction values or dimensions.")


def run_candidate_batches(source, train_df, batches, target_col, context, *,
                          timeout=DEFAULT_WORKER_TIMEOUT_SECONDS, verify_parity=True,
                          extra_allowed_modules: Iterable[str] = ()):
    """Fit once, predict in memory, then replay each batch in a fresh process."""
    validate_candidate(source, extra_allowed_modules=extra_allowed_modules)
    train = _frame(train_df)
    if target_col not in train:
        raise ValueError("The training target is missing from the kitchen input.")
    prepared = _batches(batches, target_col)
    payload = {"source": source, "batches": prepared, "target_col": target_col}
    response = _request({
        **payload, "mode": "fit", "train": train, "context": dict(context),
    }, timeout)
    predictions, model, weights = response
    diagnostics = getattr(response, 'training_diagnostics', {})
    _validate_predictions(predictions, prepared)
    if not verify_parity:
        return KitchenBatchResult(predictions, model, 0.0, weights, diagnostics)
    replay = _predict_prepared(payload, model, timeout)
    if any(before.shape != after.shape for before, after in zip(predictions, replay)):
        raise KitchenExecutionError("Serialized model replay changed the prediction shape.")
    with np.errstate(over="ignore"):
        max_error = max(float(np.max(np.abs(before - after))) for before, after in zip(predictions, replay))
    return KitchenBatchResult(predictions, model, max_error, weights, diagnostics)


def run_candidate(source, train_df, eval_df, target_col, context, *,
                  timeout=DEFAULT_WORKER_TIMEOUT_SECONDS, predict_context=None,
                  extra_allowed_modules: Iterable[str] = ()):
    """Run one evaluation batch and replay it from its serialized model."""
    batch_context = context if predict_context is None else predict_context
    result = run_candidate_batches(source, train_df, [(eval_df, batch_context)], target_col, context,
                                   timeout=timeout, extra_allowed_modules=extra_allowed_modules)
    return KitchenResult(result.predictions[0], result.model_bytes, result.parity_max_error)


def _predict_prepared(payload, model, timeout):
    if not isinstance(model, bytes) or not 0 < len(model) <= _MAX_MODEL_BYTES:
        raise ValueError("The frozen model artifact is empty or exceeds its size limit.")
    predictions, unexpected_artifact, _weights = _request({**payload, "mode": "predict", "model": model}, timeout)
    if unexpected_artifact:
        raise KitchenExecutionError("Inference updated the frozen model artifact.")
    _validate_predictions(predictions, payload["batches"])
    return predictions


def predict_frozen_batches(source, model_bytes, batches, target_col, *, timeout=DEFAULT_WORKER_TIMEOUT_SECONDS,
                           extra_allowed_modules: Iterable[str] = ()):
    """Load the frozen model only inside the isolated inference process."""
    validate_candidate(source, extra_allowed_modules=extra_allowed_modules)
    prepared = _batches(batches, target_col)
    return _predict_prepared({"source": source, "batches": prepared}, model_bytes, timeout)


def predict_frozen(source, model_bytes, eval_df, target_col, context, *, timeout=DEFAULT_WORKER_TIMEOUT_SECONDS,
                   extra_allowed_modules: Iterable[str] = ()):
    """Predict one batch from a frozen artifact."""
    return predict_frozen_batches(source, model_bytes, [(eval_df, context)], target_col,
                                  timeout=timeout, extra_allowed_modules=extra_allowed_modules)[0]
