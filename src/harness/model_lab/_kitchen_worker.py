"""Private worker. Launched only after the OS sandbox is in place."""

import builtins
import copy
import io
import json
import os
import pickle
import struct
import sys
import traceback
import types

_MAX_MODEL_BYTES = 256 * 1024 * 1024
MAX_RESPONSE_BYTES = 384 * 1024 * 1024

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


def _failure_metadata(exc):
    error = type(exc)
    metadata = {"error": error.__name__}
    if error.__name__ in {
        'IndexError', 'KeyError', 'ValueError', 'TypeError', 'AttributeError',
        'ZeroDivisionError', 'RuntimeError', 'ImportError', 'NameError',
        'FloatingPointError', 'MemoryError', 'LinAlgError', 'NotFittedError',
    }:
        # Exception messages can contain values from training or evaluation rows.
        frames = [
            (line, frame.f_code.co_name)
            for frame, line in traceback.walk_tb(exc.__traceback__)
            if frame.f_code.co_filename == "candidate_pipeline.py"
        ]
        if frames:
            metadata["candidate_traceback"] = frames[-16:]
    return metadata


def load_candidate(code):
    module = types.ModuleType("candidate_pipeline")
    module.__dict__["__builtins__"] = vars(builtins)
    sys.modules[module.__name__] = module
    exec(code, module.__dict__)
    return module


def predict_batches(prepare, batches, numpy):
    predictions = []
    for index, (eval_df, context) in enumerate(batches):
        candidate, state = prepare(index)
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


def _normalize_deterministic_state(value, seen=None):
    """Strip non-semantic random IDs (such as CatBoost model_guid) before hashing."""
    if seen is None:
        seen = set()
    obj_id = id(value)
    if obj_id in seen:
        return
    if type(value).__module__.startswith("catboost.") and hasattr(value, "get_metadata"):
        try:
            meta = value.get_metadata()
            if "model_guid" in meta:
                meta["model_guid"] = "deterministic"
            if "train_finish_time" in meta:
                meta["train_finish_time"] = "1970-01-01T00:00:00Z"
        except Exception:
            pass
        return
    if isinstance(value, dict):
        seen.add(obj_id)
        for item in value.values():
            _normalize_deterministic_state(item, seen)
    elif isinstance(value, (list, tuple)):
        seen.add(obj_id)
        for item in value:
            _normalize_deterministic_state(item, seen)


def execute(request, request_pipe):
    import joblib
    import numpy

    # The compiled code is immutable. Recreate the module and its state for each batch.
    code = compile(request["source"], "candidate_pipeline.py", "exec")
    if request["mode"] == "fit":
        candidate = load_candidate(code)
        state = candidate.fit(request["train"], request["target_col"], request["context"])
        _normalize_deterministic_state(state)
        artifact = io.BytesIO()
        joblib.dump(state, artifact)
        model = artifact.getvalue()
        if len(model) > _MAX_MODEL_BYTES:
            raise ValueError("The candidate model exceeds the kitchen artifact size limit.")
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
        from harness.model_lab.components.contracts import _training_diagnostics
        metadata['training_diagnostics'] = _training_diagnostics(state)
        if isinstance(state, dict) and "blend_weights" in state:
            weights = numpy.asarray(state["blend_weights"], dtype=float)
            if (weights.ndim != 1 or not 2 <= len(weights) <= 16 or not numpy.isfinite(weights).all()
                    or (weights < 0).any() or abs(float(weights.sum()) - 1.0) > 1e-12):
                raise ValueError("Blend weights must contain 2..16 nonnegative finite values summing to 1.")
            metadata["blend_weights"] = weights.tolist()
        return metadata, model

    def reload_state(_index):
        return load_candidate(code), joblib.load(io.BytesIO(request["model"]))

    return {"predictions": predict_batches(reload_state, request["batches"], numpy)}, b""


def main():
    restrict_resources()
    sys.path.extend(sys.argv[1:])
    if sys.platform == "win32":
        import msvcrt
        msvcrt.setmode(sys.stdin.buffer.fileno(), os.O_BINARY)
        msvcrt.setmode(sys.stdout.buffer.fileno(), os.O_BINARY)
    with (
        os.fdopen(os.dup(sys.stdout.fileno()), "wb") as result_pipe,
        os.fdopen(os.dup(sys.stdin.fileno()), "rb") as request_pipe,
    ):
        try:
            with open(os.devnull, "r+b") as null:
                for fd in (0, 1, 2):
                    os.dup2(null.fileno(), fd)
            prepare_platform()
            sys.addaudithook(restrict_process_access)
            request = pickle.load(request_pipe)
            metadata, model = execute(request, request_pipe)
        except Exception as exc:
            metadata = _failure_metadata(exc)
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
