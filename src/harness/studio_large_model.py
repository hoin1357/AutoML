"""Desktop worker for bounded XGBoost training on a pre-split local Parquet table."""
from __future__ import annotations

import csv
from contextlib import chdir, nullcontext
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import traceback

import duckdb
import numpy as np
import psutil
import xgboost as xgb

from ._artifact_io import json_bytes, read_json, write_atomic_bytes, write_atomic_chunks


_ROUNDS = 64
_BINS = 128
_VALID = "__studio_valid"


def _gpu_memory():
    """Report free bytes on the first visible NVIDIA device, or use the CPU."""
    if not xgb.build_info().get("USE_CUDA"):
        return 0
    smi = (str(Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe")
           if os.name == "nt" else shutil.which("nvidia-smi"))
    if not smi:
        return 0
    try:
        result = subprocess.run(
            [smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits", "--id=0"],
            check=True, timeout=5, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return int(result.stdout.strip()) * 1024**2
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def _resources(width):
    free = psutil.virtual_memory().available
    threads = max(1, min(8, (psutil.cpu_count(logical=False) or 2) - 1, free // 1_000_000_000))
    # Reserve memory for the OS, concurrent Studio UI and the learner's internal buffers.
    vectors = max(1, min(64, free // (32 * duckdb.__standard_vector_size__ * (width + 1) * 16)))
    return free, threads, vectors


def _connection(paths, work, free, threads):
    db = duckdb.connect(config={
        "threads": threads, "memory_limit": f"{max(128, min(1024, free // 8_000_000))}MB",
        "temp_directory": str(work), "autoinstall_known_extensions": False,
    })
    db.execute("SET allowed_paths = ?", [[str(p) for p in paths]])
    db.execute("SET enable_external_access = false")
    return db


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _text(name):
    return f"nullif(trim(cast({_quote(name)} as varchar)), '')"


def _encoder(db, train, target, features, binary):
    # Only the inner fitting split determines feature types. No categories are enumerated.
    types = []
    for name in features:
        value = _text(name)
        types.append(f"""CASE
            WHEN bool_and(coalesce(isfinite(try_cast({value} AS FLOAT)), false)
                          AND NOT regexp_matches({value}, '^0[0-9]+$'))
                FILTER (WHERE NOT {_VALID} AND {value} IS NOT NULL)
                THEN 'number'
            WHEN bool_and(try_cast({value} AS DATE) IS NOT NULL)
                FILTER (WHERE NOT {_VALID} AND {value} IS NOT NULL) THEN 'date'
            ELSE 'category' END""")
    y = f"try_cast({_quote(target)} AS DOUBLE)"
    valid = f"{y} IN (0, 1)" if binary else f"isfinite(try_cast({y} AS FLOAT))"
    count, validation, usable, mean, *kinds = db.execute(f"""
        SELECT count(*), countif({_VALID}), countif(({valid}) AND {_VALID} IS NOT NULL),
               avg({y}), {', '.join(types)} FROM read_parquet(?)
    """, [str(train)]).fetchone()
    if not count or not validation or validation >= count:
        raise ValueError("학습용과 검증용 자료가 모두 필요합니다.")
    if usable != count or (binary and not 0 < mean < 1):
        raise ValueError("예측 대상에 유효한 수치가 필요합니다. 이진 분류는 0과 1이 모두 있어야 합니다.")
    return count, mean, kinds


def _projection(features, kinds, target=None):
    columns = []
    for name, kind in zip(features, kinds, strict=True):
        value = _text(name)
        if kind == "number":
            expr = f"cast({value} AS FLOAT)"
        elif kind == "date":
            expr = f"date_diff('day', DATE '1970-01-01', cast({value} AS DATE))"
        else:
            # A stable 24-bit category code fits a float32 and needs no growing dictionary.
            expr = f"md5_number_lower({value}) % 16777216"
        columns.append(f"cast(({expr}) AS FLOAT)")
    if target:
        columns.append(f"cast({_quote(target)} AS FLOAT)")
    return ", ".join(columns)


def _batches(db, path, projection, vectors, *, csv_input=False):
    source = ("read_csv(?, header=true, all_varchar=true, delim=',', strict_mode=true)"
              if csv_input else "read_parquet(?)")
    cursor = db.execute(f"SELECT {projection} FROM {source}", [str(path)])
    while True:
        chunk = cursor.fetch_df_chunk(vectors)
        if chunk.empty:
            return
        yield chunk.to_numpy(dtype=np.float32)


def _loss(y, prediction, binary):
    y = y.astype(np.float64)
    if not binary:
        return np.abs(y - prediction).sum()
    prob = np.clip(np.asarray(prediction, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -(y * np.log(prob) + (1 - y) * np.log1p(-prob)).sum()


def _screen(db, train, projection, params, binary, limit, progress):
    def sample(where, size):
        return db.execute(f"""
            SELECT * FROM (SELECT {projection} FROM read_parquet(?) WHERE {where})
            USING SAMPLE reservoir({size} ROWS) REPEATABLE(42)
        """, [str(train)]).fetchnumpy()

    # Single-threaded reservoir sampling makes the candidate comparison repeatable.
    db.execute("SET threads = 1")
    try:
        fit = np.column_stack([np.ma.filled(a, np.nan) for a in sample("NOT " + _VALID, limit).values()])
        valid = np.column_stack([np.ma.filled(a, np.nan) for a in sample(_VALID, limit // 4).values()])
    finally:
        db.execute(f"SET threads = {params['nthread']}")
    matrix = xgb.QuantileDMatrix(fit[:, :-1], label=fit[:, -1], max_bin=_BINS, nthread=params["nthread"])
    candidates = []
    for depth in (4, 8):
        progress(f"학습 자료 안에서 후보 비교 중 · 트리 깊이 {depth}")
        model = xgb.train({**params, "max_depth": depth}, matrix, num_boost_round=_ROUNDS)
        score = _loss(valid[:, -1], model.inplace_predict(valid[:, :-1]), binary) / len(valid)
        candidates.append({"max_depth": depth, "score": float(score)})
    return candidates, len(fit), len(valid)


class _Batches(xgb.DataIter):
    def __init__(self, batches, external, progress):
        self.batches, self.progress, self.scan = batches, progress, 0
        super().__init__(cache_prefix="pages" if external else None, on_host=False)

    def reset(self):
        self.iterator = self.batches()
        self.count = 0

    def next(self, input_data):
        chunk = next(self.iterator, None)
        if chunk is None:
            return False
        if not self.count:
            self.scan += 1
        self.count += len(chunk)
        self.progress(f"전체 학습 자료 변환 중 · {self.scan}번째 읽기 · {self.count:,}행")
        input_data(data=np.ascontiguousarray(chunk[:, :-1]), label=chunk[:, -1])
        return True


class _TrainingProgress(xgb.callback.TrainingCallback):
    def __init__(self, progress):
        self.progress = progress

    def after_iteration(self, model, epoch, evals_log):
        if epoch % 4 == 0 or epoch + 1 == _ROUNDS:
            self.progress(f"전체 학습 중 · {epoch + 1}/{_ROUNDS}회")
        return False


def _fit(batches, params, count, free, width, work, progress):
    estimate = count * (width * 16 + 64)
    external = estimate > free // 4
    device = "cuda" if not external and estimate + 512_000_000 < _gpu_memory() // 2 else "cpu"
    # XGBoost's Windows external cache needs an ASCII prefix. The Studio worker has its own process.
    with chdir(work) if external else nullcontext():
        matrix_class = xgb.ExtMemQuantileDMatrix if external else xgb.QuantileDMatrix
        matrix = None
        try:
            matrix = matrix_class(_Batches(batches, external, progress), max_bin=_BINS, nthread=params["nthread"])
            if matrix.num_row() != count:
                raise ValueError("학습 자료의 행 수가 달라졌습니다.")
            try:
                model = xgb.train({**params, "device": device}, matrix, num_boost_round=_ROUNDS,
                                  callbacks=[_TrainingProgress(progress)])
            except (xgb.core.XGBoostError, MemoryError):
                if device != "cuda":
                    raise
                progress("GPU 학습을 계속할 수 없어 CPU로 다시 학습합니다.")
                model = xgb.train(params, matrix, num_boost_round=_ROUNDS, callbacks=[_TrainingProgress(progress)])
        except Exception as exc:
            # XGBoost frames retain open cache pages on cancellation. Release them before leaving the directory.
            if external:
                traceback.clear_frames(exc.__traceback__)
            raise
        finally:
            del matrix
    actual = json.loads(model.save_config())["learner"]["generic_param"]["device"].split(":")[0]
    model.set_param({"device": "cpu"})
    return model, actual, "external" if external else "memory"


def fit_large(train: Path, holdout: Path, output: Path, *, target: str, features: list[str], task: str,
              progress) -> dict:
    """Select on the development split, refit all training rows, then evaluate once."""
    names = [target, _VALID, *features]
    if (not features or not all(names) or task not in ("binary", "regression")
            or len({name.casefold() for name in names}) != len(names)):
        raise ValueError("예측 대상과 사용할 열을 확인하세요.")
    train, holdout, output = train.resolve(), holdout.resolve(), output.resolve()
    if train.samefile(holdout):
        raise ValueError("평가 자료는 학습 자료와 분리해야 합니다.")
    output.mkdir(exist_ok=True, parents=True)
    binary = task == "binary"
    free, threads, vectors = _resources(len(features))
    batch_rows = vectors * duckdb.__standard_vector_size__
    params = dict(objective="binary:logistic" if binary else "reg:squarederror", tree_method="hist",
                  max_bin=_BINS, nthread=threads, device="cpu", seed=42, eta=0.12)
    if binary:
        params["base_score"] = 0.5
    with TemporaryDirectory(dir=output) as tmp, _connection([train, holdout], tmp, free, threads) as db:
        progress("학습 자료의 열 형식과 예측 대상 확인 중")
        count, mean, kinds = _encoder(db, train, target, features, binary)
        columns = _projection(features, kinds, target)
        candidates, screening, validation = _screen(
            db, train, columns, params, binary, min(batch_rows, 100_000), progress)
        depth = min(candidates, key=lambda c: c["score"])["max_depth"]
        model, device, storage = _fit(
            lambda: _batches(db, train, columns, vectors), {**params, "max_depth": depth},
            count, free, len(features), tmp, progress)
        score = baseline = 0.0
        evaluated = 0
        for chunk in _batches(db, holdout, columns, vectors):
            progress(f"독립 평가 중 · {evaluated + len(chunk):,}행")
            y = chunk[:, -1]
            if not np.isfinite(y).all() or (binary and not np.isin(y, (0, 1)).all()):
                raise ValueError("평가 자료의 예측 대상에 유효하지 않은 값이 있습니다.")
            score += _loss(y, model.inplace_predict(chunk[:, :-1]), binary)
            baseline += _loss(y, mean, binary)
            evaluated += len(y)
        if not evaluated or not np.isfinite(score):
            raise ValueError("독립 평가 결과를 계산할 수 없습니다.")
    write_atomic_bytes(output / "model.ubj", model.save_raw(raw_format="ubj"))
    write_atomic_bytes(output / "encoder.json", json_bytes(dict(features=features, kinds=kinds, task=task)))
    return dict(task=task, target=target, features=features, metric="log_loss" if binary else "mae",
                score=float(score / evaluated), baseline_score=float(baseline / evaluated),
                baseline="prevalence" if binary else "mean", train_rows=count, holdout_rows=evaluated,
                device=device, threads=threads, batch_rows=batch_rows, storage=storage,
                model="XGBoost", candidates=candidates, max_depth=depth, rounds=_ROUNDS,
                screening_rows=screening, validation_rows=validation)


def predict_large(model_dir: Path, data: Path, dest: Path) -> int:
    """Predict one row per input in source order using the saved feature encoding."""
    encoder = read_json(model_dir / "encoder.json")
    features = encoder["features"]
    data = data.resolve()
    parquet = data.suffix.lower() == ".parquet"
    if parquet:
        from pyarrow.parquet import read_schema
        header = read_schema(data).names
    else:
        with data.open("r", newline="", encoding="utf-8-sig") as stream:
            header = next(csv.reader(stream), [])
    if sorted(header) != sorted(features) or data == dest.resolve():
        raise ValueError("예측 양식에 맞춰 입력 열을 확인하세요.")
    free, threads, vectors = _resources(len(features))
    model = xgb.Booster()
    model.load_model(bytearray((model_dir / "model.ubj").read_bytes()))
    model.set_param({"device": "cpu", "nthread": threads})
    columns = _projection(features, encoder["kinds"])
    count = 0

    def chunks():
        nonlocal count
        yield b"prediction\n"
        for chunk in _batches(db, data, columns, vectors, csv_input=not parquet):
            values = model.inplace_predict(chunk)
            if not np.isfinite(values).all():
                raise ValueError("예측값을 계산할 수 없는 행이 있습니다.")
            count += len(values)
            yield "".join(f"{v:.9g}\n" for v in values).encode()
        if not count:
            raise ValueError("예측할 자료가 없습니다.")

    with TemporaryDirectory(dir=dest.parent) as tmp, _connection([data], tmp, free, threads) as db:
        write_atomic_chunks(dest, chunks())
    return count
