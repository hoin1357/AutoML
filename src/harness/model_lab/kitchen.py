"""Validate and run open model pipelines in a fresh isolated worker."""

import ast
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import io
import json
import keyword
import math
import pickle
import struct
import sys
import time

import numpy as np
import pandas as pd

from ._kitchen_sandbox import COMPONENT_EXPORTS, SandboxError, run_worker
from ._kitchen_worker import DIAGNOSTIC_STAGES, TRACEBACK_ERROR_TYPES, _HistoryContext, safe_exception_message
from .runtime.common import DEFAULT_WORKER_TIMEOUT_SECONDS, OFFICIAL_REPRODUCIBLE, SCREEN_FAST


PARITY_TOLERANCE = 1e-5
_BLEND_WEIGHT_SUM_TOLERANCE = 1e-12
_MAX_SOURCE_BYTES = 128 * 1024
_MAX_MODEL_BYTES = 256 * 1024 * 1024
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
    "system", "popen", "spawn", "fork", "mmap", "memmap", "memoryview", "load_library",
    "load", "dump", "save", "savez", "savez_compressed", "loadtxt",
    "genfromtxt", "fromfile", "tofile", "load_model", "save_model", "load_extension",
    "install_extension", "register_filesystem", "get_file", "set_eng_float_format",
    "to_csv", "to_excel", "to_parquet", "to_pickle", "to_hdf", "to_feather",
    "to_sql", "to_stata", "to_json", "to_xml", "to_orc", "to_clipboard",
    "ExcelFile", "ExcelWriter", "HDFStore", "DataSource", "query",
})
# These identifiers name ordinary values in candidate code. Module paths and
# attribute access still use the full policy above.
_ALLOWED_LOCAL_NAMES = frozenset({"requests", "query"})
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
_IMPORT_SECURITY_REASONS = frozenset({"disallowed_import", "invalid_extra_allowed_modules"})
_SECURITY_REASONS = _IMPORT_SECURITY_REASONS | {
    "security_policy_denied", "invalid_source", "invalid_python_syntax", "missing_entrypoints",
    "unsafe_name", "unsafe_attribute_access", "unsafe_definition",
}


def _security_identifier(value, *, dotted=False):
    if type(value) is not str or len(value) > 64 or not value.isascii():
        return None
    parts = value.split(".") if dotted else (value,)
    return value if all(part.isidentifier() for part in parts) else None


class KitchenSecurityError(ValueError):
    """The candidate source violates the kitchen's static contract."""

    def __init__(self, *args, reason_code="security_policy_denied", line=None,
                 blocked_module=None, blocked_symbol=None, blocked_attribute=None,
                 allowed_modules=_ALLOWED_MODULES):
        super().__init__(*args)
        self.reason_code = (reason_code if type(reason_code) is str and reason_code in _SECURITY_REASONS
                            else "security_policy_denied")
        self.line = line if type(line) is int and 1 <= line <= _MAX_SOURCE_BYTES else None
        self.blocked_module = _security_identifier(blocked_module, dotted=True)
        self.blocked_symbol = _security_identifier(blocked_symbol)
        self.blocked_attribute = _security_identifier(blocked_attribute)
        self.allowed_modules = None
        if self.reason_code in _IMPORT_SECURITY_REASONS:
            self.allowed_modules = tuple(sorted({name for name in allowed_modules if _security_identifier(name)}))

    def feedback_fields(self):
        """Project only host policy codes and bounded identifiers from the candidate AST."""
        fields = {"reason_code": self.reason_code}
        for key in ("line", "blocked_module", "blocked_symbol", "blocked_attribute"):
            value = getattr(self, key)
            if value is not None:
                fields[key] = value
        if self.allowed_modules is not None:
            fields["allowed_modules"] = list(self.allowed_modules)
        return fields


class KitchenExecutionError(RuntimeError):
    """A validated candidate failed inside the isolated worker."""

    def __init__(self, *args, candidate_traceback=None, candidate_error_type=None, worker_mode=None,
                 candidate_error_message=None, diagnostic_stage=None, reason_code=None):
        if diagnostic_stage is None:
            diagnostic_stage = _DIAGNOSTIC_STAGE.get()
        if diagnostic_stage is not None and diagnostic_stage not in DIAGNOSTIC_STAGES:
            args = ("Candidate execution failed.",)
            candidate_traceback = candidate_error_type = candidate_error_message = reason_code = None
        super().__init__(*args)
        self.candidate_traceback = candidate_traceback
        self.candidate_error_type = candidate_error_type
        self.worker_mode = worker_mode
        self.candidate_error_message = candidate_error_message
        self.diagnostic_stage = diagnostic_stage
        self.reason_code = reason_code


_DIAGNOSTIC_STAGE = ContextVar("kitchen_diagnostic_stage", default=None)


@contextmanager
def _exception_diagnostics(stage):
    """Carry the host stage so reserved evaluation can suppress diagnostics."""
    token = _DIAGNOSTIC_STAGE.set(stage)
    try:
        yield
    finally:
        _DIAGNOSTIC_STAGE.reset(token)


@dataclass(frozen=True)
class KitchenResult:
    predictions: np.ndarray
    model_bytes: bytes
    parity_max_error: float | None
    execution_profile: str = OFFICIAL_REPRODUCIBLE


@dataclass(frozen=True)
class KitchenBatchResult:
    predictions: list[np.ndarray]
    model_bytes: bytes
    parity_max_error: float | None
    blend_weights: tuple[float, ...] | None = None
    training_diagnostics: dict | None = None
    execution_profile: str = OFFICIAL_REPRODUCIBLE
    feature_importance: dict | None = None
    semantic_state_sha256: str | None = None


def validate_extra_allowed_modules(modules: Iterable[str] = ()) -> tuple[str, ...]:
    """Validate host approvals; a package request never grants import access.

    Only top-level public Python module names are accepted. This is a static
    import policy, not a replacement for the worker's OS isolation.
    """
    if isinstance(modules, (str, bytes)):
        raise KitchenSecurityError("extra_allowed_modules must be an iterable of module names.",
                                   reason_code="invalid_extra_allowed_modules")
    try:
        names = tuple(modules)
    except TypeError:
        raise KitchenSecurityError("Invalid extra_allowed_modules.",
                                   reason_code="invalid_extra_allowed_modules") from None
    for name in names:
        if (not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name)
                or name.casefold().startswith(("_", "harness")) or name in _BLOCKED_NAMES
                or name.casefold() in _BLOCKED_NAMES
                or name.casefold() in _BLOCKED_MODULE_PARTS
                or name.casefold() in sys.stdlib_module_names and name not in _ALLOWED_MODULES):
            raise KitchenSecurityError("Extra allowed module is blocked.",
                                       reason_code="invalid_extra_allowed_modules")
    return tuple(sorted(set(names)))


def _import_denial(message, node, allowed_modules, *, blocked_module=None, blocked_symbol=None):
    return KitchenSecurityError(f"{message} (line {node.lineno}).", reason_code="disallowed_import",
                               line=node.lineno, blocked_module=blocked_module, blocked_symbol=blocked_symbol,
                               allowed_modules=allowed_modules)


def _import_name(path, node, *, from_import=False, allowed_modules=_ALLOWED_MODULES):
    if path == 'mlkit' or path.startswith('mlkit.'):
        if path == 'mlkit' or (from_import and any(
            path == f'mlkit.{name}' for names in COMPONENT_EXPORTS.values() for name in names
        )):
            return
    elif path == 'harness' or path.startswith('harness.'):
        base = 'harness.model_lab.components'
        allowed = {base, *(f'{base}.{module}' for module in COMPONENT_EXPORTS)}
        if from_import:
            allowed.update(f'{base}.{name}' for names in COMPONENT_EXPORTS.values() for name in names)
            allowed.update(f'{base}.{module}.{name}' for module, names in COMPONENT_EXPORTS.items() for name in names)
        if path in allowed:
            return
    else:
        root, *parts = path.split(".")
        if root in allowed_modules and not any(
            part.startswith("_") or part in _BLOCKED_NAMES or part in _BLOCKED_MODULE_PARTS
            for part in parts
        ):
            return
    module, _, symbol = path.rpartition(".") if from_import else (path, "", None)
    raise _import_denial("Candidate import is blocked", node, allowed_modules,
                         blocked_module=module, blocked_symbol=symbol)


def _blocked_access(name):
    return name.startswith(("__", "read_", "fetch_")) or name in _BLOCKED_NAMES


def _blocked_local_name(name):
    return name not in _ALLOWED_LOCAL_NAMES and _blocked_access(name)


def validate_candidate(source: str, *, extra_allowed_modules: Iterable[str] = ()) -> None:
    """Reject external access, reflection and code-generation primitives before launch."""
    allowed_modules = _ALLOWED_MODULES | set(validate_extra_allowed_modules(extra_allowed_modules))
    try:
        source_size = len(source.encode("utf-8")) if isinstance(source, str) else 0
    except UnicodeError:
        source_size = 0
    if not 0 < source_size <= _MAX_SOURCE_BYTES:
        raise KitchenSecurityError("Candidate source must be nonempty UTF-8 within the size limit.",
                                   reason_code="invalid_source")
    try:
        tree = ast.parse(source, filename="candidate_pipeline.py")
    except (SyntaxError, UnicodeError, RecursionError) as exc:
        raise KitchenSecurityError("Candidate source could not be parsed.", reason_code="invalid_python_syntax",
                                   line=getattr(exc, "lineno", None)) from None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                _import_name(name.name, node, allowed_modules=allowed_modules)
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module is None:
                raise _import_denial("Relative candidate imports are blocked", node, allowed_modules,
                                     blocked_module=node.module)
            if node.module != "__future__" or [name.name for name in node.names] != ["annotations"]:
                for name in node.names:
                    if name.name == "*":
                        raise _import_denial("Wildcard candidate imports are blocked", node, allowed_modules,
                                             blocked_module=node.module)
                    # Importing the parent harness/model_lab packages is never allowed.
                    if node.module in {'harness', 'harness.model_lab'}:
                        raise _import_denial("Candidate import is blocked", node, allowed_modules,
                                             blocked_module=node.module)
                    _import_name(f"{node.module}.{name.name}", node, from_import=True, allowed_modules=allowed_modules)
        elif isinstance(node, ast.Name) and _blocked_local_name(node.id):
            raise KitchenSecurityError(f"Candidate access is blocked (line {node.lineno}).",
                                       reason_code="unsafe_name", blocked_symbol=node.id, line=node.lineno)
        elif isinstance(node, ast.Attribute) and (_blocked_access(node.attr) or node.attr.startswith("_")
                                                  or node.attr in _HOST_ONLY_COMPONENT_ACCESS):
            raise KitchenSecurityError(f"Candidate access is blocked (line {node.lineno}).",
                                       reason_code="unsafe_attribute_access", blocked_attribute=node.attr,
                                       line=node.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if _blocked_local_name(node.name) and node.name not in _ALLOWED_DUNDER_DEFINITIONS:
                raise KitchenSecurityError(f"Candidate definition is blocked (line {node.lineno}).",
                                           reason_code="unsafe_definition", blocked_symbol=node.name, line=node.lineno)

    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    if not {"fit", "predict"}.issubset(functions):
        raise KitchenSecurityError("Candidate source must define top-level fit and predict functions.",
                                   reason_code="missing_entrypoints")


def _frame(data, *, target_col=None, auxiliary_target_cols=()):
    if not isinstance(data, pd.DataFrame) or not len(data) or not data.columns.is_unique:
        raise ValueError("The kitchen needs a nonempty DataFrame with unique columns.")
    safe = pd.DataFrame(data).reset_index(drop=True)
    if target_col is not None:
        safe = safe.drop(columns=[target_col, *auxiliary_target_cols], errors="ignore")
    return safe


def _batches(batches, target_col, auxiliary_target_cols=()):
    prepared = []
    for frame, context in batches:
        metadata = context.metadata if isinstance(context, _HistoryContext) else context
        hidden = auxiliary_target_cols or metadata.get("auxiliary_target_cols", ())
        evaluation = _frame(frame, target_col=target_col, auxiliary_target_cols=hidden)
        if isinstance(context, _HistoryContext):
            # A single pickle memo keeps the shared history table once per request.
            prepared.append((evaluation, context.metadata, context.history))
        else:
            prepared.append((evaluation, dict(context)))
    if not prepared:
        raise ValueError("The kitchen needs at least one prediction batch.")
    return prepared


def _candidate_traceback(source, error, frames):
    if error not in TRACEBACK_ERROR_TYPES or frames is None:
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
    # Candidate literals and comments can contain raw values, secrets or paths.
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
            elif not nesting and token.type in (tokenize.STRING, tokenize.NUMBER, tokenize.COMMENT):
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

    def __new__(cls, predictions, model, weights, diagnostics, importance=None, semantic_state_sha256=None):
        result = super().__new__(cls, (predictions, model, weights))
        result.training_diagnostics = diagnostics
        result.feature_importance = importance
        result.semantic_state_sha256 = semantic_state_sha256
        return result


_WORKER_DEADLINES = ContextVar("model_lab_worker_deadlines", default=())


@contextmanager
def worker_deadline(deadline):
    """Bound each worker of a multi-fold experiment by the same monotonic deadline."""
    # Studio can pause its clock for a customer reply. Resolve its deadline
    # at dispatch, independently of any shorter experiment budget.
    token = _WORKER_DEADLINES.set((*_WORKER_DEADLINES.get(), deadline))
    try:
        yield
    finally:
        _WORKER_DEADLINES.reset(token)


def _worker_timeout(timeout):
    for source in _WORKER_DEADLINES.get():
        deadline = source() if callable(source) else source
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise SandboxError(reason_code="kitchen_timeout")
    return timeout


def _batch_timeout(batches, timeout):
    """Scale the default worker deadline for repeated, independently isolated predictions."""
    if timeout != DEFAULT_WORKER_TIMEOUT_SECONDS or len(batches) < 2:
        return timeout
    # One serialized table may be replayed hundreds of times. Count the rows
    # actually exposed at each cutoff, without materializing any history here.
    rows = 0
    for batch in batches:
        if len(batch) == 3:
            shared, _, bounds = batch[2]
            rows += len(shared["table"]) if bounds is None else bounds[1] - bounds[0]
    # Allow for a fresh model state per batch and the work to project and
    # transform its history. Keep a finite watchdog even on very large jobs.
    estimate = len(batches) * 0.5 + rows / 500_000
    return min(timeout * 10, max(timeout, estimate))


def _request(payload, timeout):
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("The kitchen timeout must be a positive finite number.")
    timeout = _batch_timeout(payload.get("batches", ()), timeout)
    try:
        stage = _DIAGNOSTIC_STAGE.get()
        _worker_timeout(timeout)  # Avoid serializing more batches after expiry.
        payload = {**payload, "diagnostic_stage": stage}
        if payload["mode"] == "fit":
            head = {key: value for key, value in payload.items() if key != "batches"}
            # Two independent pickles keep evaluation data out of fit. Write them
            # into one buffer to avoid a second full-sized copy during concatenation.
            with io.BytesIO() as stream:
                pickle.dump(head, stream, protocol=4)
                pickle.dump(payload["batches"], stream, protocol=4)
                request = stream.getvalue()
        else:
            request = pickle.dumps(payload, protocol=4)
        execution_profile = payload.get("execution_profile", OFFICIAL_REPRODUCIBLE)
        timeout = _worker_timeout(timeout)
        if execution_profile == OFFICIAL_REPRODUCIBLE:
            answer = run_worker(request, timeout)
        else:
            answer = run_worker(request, timeout, execution_profile=execution_profile)
        del request
        size, = struct.unpack("!Q", answer[:8])
        if not 0 < size <= len(answer) - 8:
            raise ValueError("Invalid response framing.")
        metadata = json.loads(answer[8:8 + size])
        if "error" in metadata:
            error = metadata["error"]
            if not isinstance(error, str) or not error.isidentifier() or len(error) > 64:
                raise ValueError("Invalid response error.")
            if error == "ResponseTooLarge":
                raise SandboxError(reason_code="kitchen_response_too_large")
            if error not in TRACEBACK_ERROR_TYPES:
                error = "Exception"
            frames = metadata.get("candidate_traceback")
            trace = _candidate_traceback(payload["source"], error, frames)
            message = None
            if trace and stage in DIAGNOSTIC_STAGES:
                message = safe_exception_message(error, metadata.get("candidate_error_message"),
                                                 source=payload["source"], candidate_line=frames[-1][0])
            raise KitchenExecutionError(
                f"Candidate {payload['mode']} failed inside the kitchen ({error}).",
                candidate_traceback=f"{trace}: {message}" if message else trace,
                candidate_error_type=error, worker_mode=payload["mode"],
                candidate_error_message=message,
            )
        weights = metadata.get("blend_weights")
        if weights is not None:
            if not isinstance(weights, list) or not 2 <= len(weights) <= 16 or any(
                type(value) not in {int, float} or not 0.0 <= value <= 1.0 for value in weights
            ) or not math.isclose(sum(weights), 1.0, abs_tol=_BLEND_WEIGHT_SUM_TOLERANCE, rel_tol=0):
                raise ValueError("Invalid blend weights.")
            weights = tuple(weights)
        from .components.contracts import _training_diagnostics
        importance = None
        if payload.get('collect_feature_importance') and metadata.get('feature_importance') is not None:
            from .components._importance import sanitize_native_importance

            outcomes = [payload['target_col'], *payload['context'].get('auxiliary_target_cols', ())]
            visible = payload['train'].columns.drop(outcomes)
            importance = sanitize_native_importance(metadata['feature_importance'], visible)
        semantic_state_sha256 = metadata.get("semantic_state_sha256")
        if semantic_state_sha256 is not None and (
            type(semantic_state_sha256) is not str or len(semantic_state_sha256) != 64
            or any(digit not in "0123456789abcdef" for digit in semantic_state_sha256)
        ):
            raise ValueError("Invalid semantic state digest.")
        return _WorkerResponse([np.asarray(values, dtype=float) for values in metadata["predictions"]],
                               answer[8 + size:], weights, _training_diagnostics(metadata.get('training_diagnostics')),
                               importance, semantic_state_sha256)
    except SandboxError as exc:
        raise KitchenExecutionError(
            exc.safe_message, worker_mode=payload["mode"], reason_code=exc.reason_code,
            candidate_error_message=exc.safe_message if stage in DIAGNOSTIC_STAGES else None,
        ) from exc
    except (IndexError, KeyError, TypeError, ValueError, struct.error) as exc:
        raise KitchenExecutionError("The kitchen returned an invalid response.", worker_mode=payload["mode"],
                                    reason_code="kitchen_worker_failed") from exc


def _validate_predictions(predictions, batches):
    if len(predictions) != len(batches) or any(
        values.ndim not in (1, 2) or values.shape[0] != len(batch[0]) or not np.isfinite(values).all()
        for values, batch in zip(predictions, batches)
    ):
        raise KitchenExecutionError("The kitchen returned invalid prediction values or dimensions.")


def run_candidate_batches(source, train_df, batches, target_col, context, *,
                          timeout=DEFAULT_WORKER_TIMEOUT_SECONDS, verify_parity=True,
                          extra_allowed_modules: Iterable[str] = (),
                          execution_profile=OFFICIAL_REPRODUCIBLE, collect_feature_importance=False):
    """Fit and predict, with serialization and optional replay for official runs."""
    if execution_profile not in (OFFICIAL_REPRODUCIBLE, SCREEN_FAST):
        raise ValueError("execution_profile must be official_reproducible or screen_fast.")
    validate_candidate(source, extra_allowed_modules=extra_allowed_modules)
    train = _frame(train_df)
    if target_col not in train:
        raise ValueError("The training target is missing from the kitchen input.")
    prepared = _batches(batches, target_col, context.get("auxiliary_target_cols", ()))
    payload = {"source": source, "batches": prepared, "target_col": target_col}
    request = {
        **payload, "mode": "fit", "train": train, "context": dict(context), "execution_profile": execution_profile,
    }
    if collect_feature_importance and execution_profile == OFFICIAL_REPRODUCIBLE:
        request['collect_feature_importance'] = True
    response = _request(request, timeout)
    del request, train
    predictions, model, weights = response
    diagnostics = getattr(response, 'training_diagnostics', {})
    importance = getattr(response, 'feature_importance', None)
    semantic_state_sha256 = getattr(response, "semantic_state_sha256", None)
    _validate_predictions(predictions, prepared)
    if execution_profile == SCREEN_FAST:
        if model:
            raise KitchenExecutionError("The screening worker returned a model artifact.")
        return KitchenBatchResult(predictions, b"", None, weights, diagnostics, execution_profile)
    if not verify_parity:
        return KitchenBatchResult(
            predictions, model, 0.0, weights, diagnostics,
            feature_importance=importance, semantic_state_sha256=semantic_state_sha256,
        )
    replay = _predict_prepared(payload, model, timeout)
    if any(before.shape != after.shape for before, after in zip(predictions, replay)):
        raise KitchenExecutionError("Serialized model replay changed the prediction shape.")
    with np.errstate(over="ignore"):
        max_error = max(float(np.max(np.abs(before - after))) for before, after in zip(predictions, replay))
    return KitchenBatchResult(
        predictions, model, max_error, weights, diagnostics,
        feature_importance=importance, semantic_state_sha256=semantic_state_sha256,
    )


def run_candidate(source, train_df, eval_df, target_col, context, *,
                  timeout=DEFAULT_WORKER_TIMEOUT_SECONDS, predict_context=None,
                  extra_allowed_modules: Iterable[str] = (),
                  execution_profile=OFFICIAL_REPRODUCIBLE):
    """Run one evaluation batch under the selected execution profile."""
    batch_context = context if predict_context is None else predict_context
    result = run_candidate_batches(source, train_df, [(eval_df, batch_context)], target_col, context,
                                   timeout=timeout, extra_allowed_modules=extra_allowed_modules,
                                   execution_profile=execution_profile)
    return KitchenResult(result.predictions[0], result.model_bytes, result.parity_max_error, result.execution_profile)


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
