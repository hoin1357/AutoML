"""Private worker. Launched only after the OS sandbox is in place."""

import ast
import builtins
from collections.abc import Mapping
import copy
import hashlib
import io
import json
import os
import pickle
import re
import struct
import sys
import traceback
import types

_MAX_MODEL_BYTES = 256 * 1024 * 1024
MAX_RESPONSE_BYTES = 384 * 1024 * 1024
DIAGNOSTIC_STAGES = frozenset({"search", "quick_screen"})
_FRAMEWORK_ERROR_MESSAGES = {
    "CatBoostError": "CatBoost reported an error during candidate execution.",
    "LightGBMError": "LightGBM reported an error during candidate execution.",
    "XGBoostError": "XGBoost reported an error during candidate execution.",
    "MemoryError": "The candidate ran out of memory. Reduce feature expansion, model depth or ensemble size.",
    "ConvergenceWarning": "An estimator did not converge.",
}
TRACEBACK_ERROR_TYPES = frozenset({
    "Exception", "AssertionError", "SyntaxError", "PermissionError", "ModuleNotFoundError",
    "OverflowError", "TimeoutError", "RecursionError",
    "IndexError", "KeyError", "ValueError", "TypeError", "AttributeError",
    "ZeroDivisionError", "RuntimeError", "ImportError", "NameError", "FloatingPointError",
    "LinAlgError", "NotFittedError", "InvalidParameterError", *_FRAMEWORK_ERROR_MESSAGES,
})
_IDENTIFIER = r"[A-Za-z_][A-Za-z_0-9]{0,63}"
_CALLABLE = rf"{_IDENTIFIER}(?:\.{_IDENTIFIER}){{0,2}}"
_API_NAMES = frozenset({
    "fit_modular_pipeline", "predict_modular_pipeline", "make_standard_estimator",
    "ModularPipeline", "__init__", "fit", "predict", "fit_transform", "set_params", "Callable",
    "regression", "binary", "multiclass", "ranking", "mse", "mae", "huber", "quantile", "logloss",
    "lightgbm", "hist_gbdt", "linear_regularized", "catboost", "xgboost",
})
_DEVICE_HINT = "mlkit uses seeded CPU estimators. Remove device overrides from estimator parameters."
_API_MESSAGES = frozenset({
    _DEVICE_HINT,
    "Prediction feature columns differ from training.",
    "Input X contains NaN.", "Input y contains NaN.",
    "Cannot set different distribution kind to the same parameter name.",
    "Cannot set different log configuration to the same parameter name.",
    "quantile must be between 0 and 1.", "huber_alpha must be between 0 and 1.",
    "LightGBM Huber uses huber_alpha (a residual quantile), not delta.",
    "Huber delta must be positive and finite.", "Linear Huber delta must be >= 1.",
})
_API_MESSAGE_TYPES = frozenset({"TypeError", "ValueError", "KeyError", "InvalidParameterError"})
_FRAMEWORK_MODULES = ("harness.model_lab.components.", "sklearn.", "numpy.", "pandas.",
                      "scipy.", "optuna.", "lightgbm.", "catboost.", "xgboost.", "statsmodels.")

if sys.platform.startswith("linux"):
    import resource


def restrict_resources():
    if not sys.platform.startswith("linux"):
        return  # Windows resource limits are mandatory in the parent Job Object.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_RESPONSE_BYTES,) * 2)
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))


def restrict_process_access(event, _arguments):
    if event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn", "os.fork", "winreg.", "os.startfile")) or event in {
        "os.system", "os.posix_spawn", "os.kill", "os.killpg", "pty.spawn",
    }:
        raise PermissionError("The kitchen disallows process and network access.")


def prepare_platform():
    if sys.platform == "win32":
        # dateutil reads Windows timezone registry keys at import time. Warm only
        # this trusted dependency before the hook; candidate registry access stays
        # blocked. The parent has already attached the Job Object at this point.
        import dateutil.tz


def limit_linux_cpu_affinity():
    if sys.platform.startswith("linux"):
        limit = int(os.environ.get("MODEL_LAB_NUM_THREADS", "1"))
        available_cpus = sorted(os.sched_getaffinity(0))
        start = int(os.environ.get("MODEL_LAB_CPU_OFFSET", "0")) % len(available_cpus)
        ordered = available_cpus[start:] + available_cpus[:start]
        os.sched_setaffinity(0, ordered[:limit])


def _submitted_nodes(source):
    try:
        return ast.walk(ast.parse(source))
    except (SyntaxError, ValueError, RecursionError):
        return ()


def _literal_token(node):
    if isinstance(node, ast.Constant) and type(node.value) is str and re.fullmatch(_IDENTIFIER, node.value):
        if not re.search(r"[0-9]{8,}", node.value):
            return node.value
    return None


def _submitted_tokens(source):
    tokens = set()
    for node in _submitted_nodes(source):
        if isinstance(node, ast.Name):
            tokens.add(node.id)
        elif isinstance(node, ast.Attribute):
            tokens.add(node.attr)
        elif isinstance(node, ast.keyword):
            tokens.add(node.arg)
            if node.arg in {"task", "estimator_id", "objective"}:
                tokens.add(_literal_token(node.value))
        elif isinstance(node, ast.alias):
            tokens.update(node.name.split("."))
        elif isinstance(node, ast.Dict):
            tokens.update(_literal_token(key) for key in node.keys)
        elif isinstance(node, ast.Call) and node.args and (
            isinstance(node.func, ast.Name) and node.func.id == "make_standard_estimator"
            or isinstance(node.func, ast.Attribute) and node.func.attr == "make_standard_estimator"
        ):
            tokens.add(_literal_token(node.args[0]))
    return {token for token in tokens if token and not re.search(r"[0-9]{8,}", token)}


def _submitted_key_error(source, line, key):
    statements = [node for node in _submitted_nodes(source)
                  if isinstance(node, (ast.Return, ast.Assign, ast.AnnAssign, ast.Expr, ast.Raise))
                  and node.lineno <= line <= node.end_lineno]
    if len(statements) != 1:
        return False
    statement = statements[0]
    if isinstance(statement, ast.Raise):
        call = statement.exc
        return (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "KeyError"
                and len(call.args) == 1 and _literal_token(call.args[0]) == key)
    access = statement.value
    return isinstance(access, ast.Subscript) and isinstance(access.value, ast.Name) and _literal_token(access.slice) == key


def safe_exception_message(exc_type, raw_message, *, source="", candidate_line=None):
    """Summarize known API errors with fixed text and tokens present in the submitted code.

    A denylist of paths, containers and long numbers alone would still let row values
    through (for example a short string in a KeyError). Never return arbitrary text,
    exception notes, estimator reprs, data dumps, or text from later lines.
    """
    if exc_type in _FRAMEWORK_ERROR_MESSAGES:
        return _FRAMEWORK_ERROR_MESSAGES[exc_type]
    if type(raw_message) is not str or exc_type not in _API_MESSAGE_TYPES:
        return None
    if exc_type == "KeyError":
        if candidate_line is None or len(raw_message) > 66:
            return None
        key = raw_message.strip("'")
        if raw_message in {key, repr(key)} and _submitted_key_error(source, candidate_line, key):
            return repr(key)
        return None
    lines = raw_message[:4096].splitlines()
    if not lines:
        return None
    line = lines[0].strip()
    tokens = _submitted_tokens(source)

    if exc_type == "TypeError":
        match = re.fullmatch(rf"({_CALLABLE})\(\) got an unexpected keyword argument (?:'({_IDENTIFIER})'|<redacted>)", line)
        if match:
            api, parameter = match.groups()
            owner_known = all(part in tokens or part in _API_NAMES for part in api.split("."))
            api = api if owner_known and len(api) <= 120 else "Callable"
            parameter = repr(parameter) if parameter in tokens else "<redacted>"
            return f"{api}() got an unexpected keyword argument {parameter}"
        return None

    if line in _API_MESSAGES:
        return line
    if line == "Optuna requires `low <= high`." or line.startswith("`low <= high` must hold, but got ("):
        return "Optuna requires `low <= high`."
    if match := re.match(r"Found array with 0 (sample|feature)\(s\)(?:$| )", line):
        return f"Found array with 0 {match[1]}(s)"

    if match := re.match(rf"Invalid parameter '({_IDENTIFIER})' for estimator(?:[ .]|$)", line):
        if match[1] in tokens:
            return f"Invalid parameter {match[1]!r} for estimator."
    if match := re.match(rf"The '({_IDENTIFIER})' parameter of {_IDENTIFIER} must be ", line):
        return f"Invalid parameter {match[1]!r} for estimator." if match[1] in tokens else "Invalid estimator parameter."
    if line == "Invalid estimator parameter.":
        return line

    for label in ("Unsupported LightGBM parameters/aliases", "Factory-controlled parameters cannot be overridden"):
        if line == label + "." or line.startswith(label + ":"):
            # Only use a short, complete list of source-proven parameter names.
            details = line.removeprefix(label + ": ").removesuffix(".")
            if len(details) <= 40 and re.fullmatch(rf"\['{_IDENTIFIER}'(?:, '{_IDENTIFIER}')*\]", details):
                params = re.findall(_IDENTIFIER, details)
                if all(param in tokens for param in params):
                    if label.startswith("Factory-controlled") and set(params).issubset(
                        {"device", "device_type", "gpu_id", "task_type"}
                    ):
                        return _DEVICE_HINT
                    return f"{label}: {details}."
            return label + "."

    if line.startswith("Unsupported estimator_id:"):
        key = line.partition(":")[2].strip().removesuffix(".").strip("'")
        if re.fullmatch(_IDENTIFIER, key) and key in tokens:
            return f"Unsupported estimator_id: {key!r}"
        return "Unsupported estimator_id: <redacted>"
    if line.startswith("Unsupported objective combination"):
        match = re.fullmatch(rf"Unsupported objective combination: task=({_IDENTIFIER}), "
                             rf"estimator=({_IDENTIFIER}), objective=({_IDENTIFIER})\.", line)
        if match:
            task, estimator, objective = (value if value in tokens or value in _API_NAMES else "<redacted>"
                                          for value in match.groups())
            if "<redacted>" not in (task, estimator, objective):
                message = f"Unsupported objective combination: task={task}, estimator={estimator}, objective={objective}."
                if len(message) <= 240:
                    return message
        return "Unsupported objective combination."
    return None


def _api_error_argument(exc, name, origin):
    if name not in _API_MESSAGE_TYPES:
        return None
    module = origin.f_globals.get("__name__")
    framework = type(module) is str and module.startswith(_FRAMEWORK_MODULES)
    candidate_api_error = type(exc) in (TypeError, KeyError) and origin.f_code.co_filename == "candidate_pipeline.py"
    if not (framework or candidate_api_error):
        return None
    args = BaseException.args.__get__(exc)
    return args[0] if len(args) == 1 else None


def _failure_metadata(exc, stage=None, source=""):
    if stage is not None and stage not in DIAGNOSTIC_STAGES:
        return {"error": "Exception"}
    name = next((base.__name__ for base in type(exc).__mro__ if base.__name__ in TRACEBACK_ERROR_TYPES), "Exception")
    metadata = {"error": name}
    calls = list(traceback.walk_tb(exc.__traceback__))
    frames = [(line, frame.f_code.co_name) for frame, line in calls
              if frame.f_code.co_filename == "candidate_pipeline.py"]
    if frames:
        metadata["candidate_traceback"] = frames[-16:]
        if stage in DIAGNOSTIC_STAGES:
            raw_message = _api_error_argument(exc, name, calls[-1][0])
            message = safe_exception_message(name, raw_message, source=source, candidate_line=frames[-1][0])
            if message is not None:
                metadata["candidate_error_message"] = message
    return metadata


def load_candidate(code):
    module = types.ModuleType("candidate_pipeline")
    module.__dict__["__builtins__"] = vars(builtins)
    sys.modules[module.__name__] = module
    exec(code, module.__dict__)
    return module


def _eligible_history_rows(table, cutoff, origin_col, target_on_col, available_on_col, target_col, strictly_prior):
    available = table[available_on_col or origin_col]
    published = available.lt(cutoff) & table[target_col].notna() if strictly_prior else available.le(cutoff)
    return published & table[origin_col].lt(cutoff) & table[target_on_col].lt(cutoff)


def _materialize_history(shared, cutoff, bounds):
    table = shared["table"]
    eligibility = shared["eligibility"]
    if bounds is None:
        table = table.loc[_eligible_history_rows(table, cutoff, **eligibility)]
        if shared["limit"] is not None:
            origin = table[eligibility["origin_col"]]
            recent = origin.drop_duplicates().nlargest(shared["limit"])
            table = table.loc[origin.isin(recent)]
    else:
        start, end = bounds
        order = shared["order"]
        # Preserve input row order, including peers at a shared origin.
        selected = slice(start, end)
        if order is not None:
            selected = order[selected].copy()
            selected.sort()
        table = table.iloc[selected]
    # Own the data so pandas views cannot expose any other rows or share mutations.
    selected = table if list(table.columns) == shared["columns"] else table.loc[:, shared["columns"]]
    history = selected.copy(deep=True)
    history.columns = history.columns.copy(deep=True)
    history.reset_index(drop=True, inplace=True)
    for column, publication in shared["publications"].items():
        clock = table[publication]
        known = clock.lt(cutoff) if eligibility["strictly_prior"] else clock.le(cutoff)
        if not known.all():
            history[column] = history[column].where(known.to_numpy())
    for column in shared["history_clocks"]:
        clock = history[column]
        known = clock.lt(cutoff)
        if not known.all():
            history[column] = clock.where(known)
    return history


class _HistoryContext(Mapping):
    """Expose ordinary context keys to the judge and keep history lazy until needed."""

    def __init__(self, metadata, history):
        self.metadata = metadata
        self.history = history

    def __getitem__(self, key):
        if key == "history_df":
            return _materialize_history(*self.history)
        return self.metadata[key]

    def __iter__(self):
        return iter(self.metadata)

    def __len__(self):
        return len(self.metadata)


def predict_batches(prepare, batches, numpy):
    predictions = []
    cached_history = None
    for index, batch in enumerate(batches):
        eval_df, context, *history = batch
        candidate, state = prepare(index)
        if history:
            # Consecutive mutation probes share the exact same history tuple.
            # Keep only its masked projection and give each candidate private data.
            projected = cached_history if cached_history is not None else _materialize_history(*history[0])
            following = batches[index + 1] if index + 1 < len(batches) else ()
            if len(following) == 3 and following[2] is history[0]:
                cached_history = projected
                projected = projected.copy(deep=True)
                projected.columns = projected.columns.copy(deep=True)
            else:
                cached_history = None
            context = {**context, "history_df": projected}
            del projected
        values = numpy.asarray(candidate.predict(eval_df, state, context), dtype=float)
        if (
            values.ndim not in (1, 2)
            or values.shape[0] != len(eval_df)
            or not values.size
            or (values.ndim == 2 and values.shape[1] > 4096)
            or not numpy.isfinite(values).all()
        ):
            raise ValueError("The candidate must return finite predictions for all input rows.")
        predictions.append(values.tolist())
    return predictions


_CV_TIMING_KEYS = frozenset({"mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time"})
_CATBOOST_VOLATILE_METADATA = {"model_guid": "deterministic", "train_finish_time": "1970-01-01T00:00:00Z"}


def _model_artifact(state):
    """Serialize the original state and fingerprint its decision state separately."""
    from joblib.numpy_pickle import NumpyPickler

    search = sys.modules.get("sklearn.model_selection")
    search_types = (search.GridSearchCV, search.RandomizedSearchCV) if search is not None else ()
    catboost = sys.modules.get("catboost")
    catboost_types = (
        catboost.CatBoost, catboost.CatBoostRegressor, catboost.CatBoostClassifier, catboost.CatBoostRanker,
    ) if catboost is not None else ()

    class DecisionStatePickler(NumpyPickler):
        """Match joblib's format while projecting timing fields on known library objects."""

        normalize = False
        has_volatile_state = False

        def reducer_override(self, value):
            if type(value) in search_types:
                results = getattr(value, "cv_results_", None)
                if type(results) is dict and (_CV_TIMING_KEYS.intersection(results) or hasattr(value, "refit_time_")):
                    self.has_volatile_state = True
                    if self.normalize:
                        args = value.__reduce_ex__(self.proto)
                        projected = dict(args[2])
                        projected.pop("refit_time_", None)
                        projected["cv_results_"] = {key: item for key, item in results.items()
                                                    if key not in _CV_TIMING_KEYS}
                        return (*args[:2], projected, *args[3:])
            elif type(value) in catboost_types and value.is_fitted():
                self.has_volatile_state = True
                if self.normalize:
                    normalized = value.copy()
                    metadata = normalized.get_metadata()
                    for key, replacement in _CATBOOST_VOLATILE_METADATA.items():
                        if key in metadata:
                            metadata[key] = replacement
                    return normalized.__reduce_ex__(self.proto)
            return NotImplemented

    artifact = io.BytesIO()
    pickler = DecisionStatePickler(artifact)
    pickler.dump(state)
    model = artifact.getvalue()
    if len(model) > _MAX_MODEL_BYTES:
        raise ValueError("The candidate model exceeds the kitchen artifact size limit.")
    if not pickler.has_volatile_state:
        return model, hashlib.sha256(model).hexdigest()

    # Match joblib's array alignment without keeping a second serialized model.
    class DigestStream:
        digest = hashlib.sha256()
        position = 0

        def write(self, chunk):
            self.digest.update(chunk)
            self.position += len(chunk)

        def tell(self):
            return self.position

    stream = DigestStream()
    pickler = DecisionStatePickler(stream)
    pickler.normalize = True
    pickler.dump(state)
    return model, stream.digest.hexdigest()


def execute(request, request_pipe, *, release_train=False):
    import numpy

    # The compiled code is immutable. Recreate the module and its state for each batch.
    code = compile(request["source"], "candidate_pipeline.py", "exec")
    if request["mode"] == "fit":
        candidate = load_candidate(code)
        state = candidate.fit(request["train"], request["target_col"], request["context"])
        visible = None
        if request.get('collect_feature_importance') and request.get('execution_profile') != 'screen_fast':
            outcomes = [request['target_col'], *request['context'].get('auxiliary_target_cols', ())]
            visible = request['train'].columns.drop(outcomes)
        if release_train:
            # The isolated process owns this request. Drop its reference before
            # serializing the model and loading the evaluation data.
            del request["train"]
        model, semantic_state_sha256 = b"", None
        if request.get("execution_profile", "official_reproducible") != "screen_fast":
            model, semantic_state_sha256 = _model_artifact(state)
        batches = pickle.load(request_pipe)
        fitted_definitions = {
            name: value for name, value in vars(candidate).items()
            if isinstance(value, (type, types.FunctionType))
            and getattr(value, "__module__", None) == candidate.__name__
        }

        def prepare(index):
            if index == 0:
                return candidate, copy.deepcopy(state)
            fresh = load_candidate(code)
            # Remap candidate-defined state classes and callables to the new module.
            definitions = {
                id(value): vars(fresh)[name]
                for name, value in fitted_definitions.items() if name in vars(fresh)
            }
            return fresh, copy.deepcopy(state, definitions)

        predictions = predict_batches(prepare, batches, numpy)
        metadata = {"predictions": predictions}
        if semantic_state_sha256 is not None:
            metadata["semantic_state_sha256"] = semantic_state_sha256
        from harness.model_lab.components.contracts import _training_diagnostics
        metadata['training_diagnostics'] = _training_diagnostics(state)
        if visible is not None:
            from harness.model_lab.components._importance import native_feature_importance

            metadata['feature_importance'] = native_feature_importance(state, visible)
        if isinstance(state, dict) and "blend_weights" in state:
            weights = numpy.asarray(state["blend_weights"], dtype=float)
            if (weights.ndim != 1 or not 2 <= len(weights) <= 16 or not numpy.isfinite(weights).all()
                    or (weights < 0).any() or abs(float(weights.sum()) - 1.0) > 1e-12):
                raise ValueError("Blend weights must contain 2..16 nonnegative finite values summing to 1.")
            metadata["blend_weights"] = weights.tolist()
        return metadata, model

    import joblib

    def reload_state(_index):
        return load_candidate(code), joblib.load(io.BytesIO(request["model"]))

    return {"predictions": predict_batches(reload_state, request["batches"], numpy)}, b""


def main():
    restrict_resources()
    limit_linux_cpu_affinity()
    sys.path.extend(sys.argv[1:])
    if sys.platform == "win32":
        import msvcrt
        msvcrt.setmode(sys.stdin.buffer.fileno(), os.O_BINARY)
        msvcrt.setmode(sys.stdout.buffer.fileno(), os.O_BINARY)
    with (
        os.fdopen(os.dup(sys.stdout.fileno()), "wb") as result_pipe,
        os.fdopen(os.dup(sys.stdin.fileno()), "rb") as request_pipe,
    ):
        request = None
        try:
            with open(os.devnull, "r+b") as null:
                for fd in (0, 1, 2):
                    os.dup2(null.fileno(), fd)
            prepare_platform()
            sys.addaudithook(restrict_process_access)
            request = pickle.load(request_pipe)
            metadata, model = execute(request, request_pipe, release_train=True)
        except Exception as exc:
            stage = request.get("diagnostic_stage") if type(request) is dict else None
            source = request.get("source", "") if stage in DIAGNOSTIC_STAGES else ""
            metadata = _failure_metadata(exc, stage, source)
            model = b""
        data = json.dumps(metadata, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(data) + len(model) + 8 > MAX_RESPONSE_BYTES:
            data = b'{"error":"ResponseTooLarge"}'
            model = b""
        result_pipe.write(struct.pack("!Q", len(data)))
        result_pipe.write(data)
        result_pipe.write(model)


if __name__ == "__main__":
    main()
