"""Stream Studio's normalized tables through the same approved model used for CSV."""

import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

from .model_lab import prediction
from .model_lab._referee_data import _target_maturity_times
from ._artifact_io import read_json, require_plain
from ._resources import plan_resources
from .service_ontology.prediction_review import (calendar_values, daily_inputs, next_observation,
                                                   observation_interval, reviewed_run)
from .studio_parquet import _quote, prepare_parquet


_BATCH_ROWS = 32_768


def _observed_history(source, recipe, development, *, search_only=False):
    """After scoring, use the customer's dated observations as history, never as new training data."""
    require_plain(source)
    features = prediction.all_feature_subsets(development, recipe)["all_features"]
    columns = [*prediction._columns(recipe, features), recipe.target_col]
    if recipe.target_maturity_days is None:
        columns.append(recipe.target_on_col)
    receipt = source.parent / "run/05_splits/data_partition.json"
    calendar = read_json(receipt).get("calendar_inputs", {}) if receipt.is_file() else {}
    physical = [name for name in columns if name not in calendar]
    if source.suffix == ".parquet":
        # Match the frozen CSV parser, especially for identifiers with leading zeros.
        with TemporaryDirectory(dir=source.parent) as tmp, pq.ParquetFile(source) as table:
            path = Path(tmp) / "observations.csv"
            schema = pa.schema([table.schema_arrow.field(c) for c in physical])
            with path.open("wb") as stream, arrow_csv.CSVWriter(stream, schema) as writer:
                for batch in table.iter_batches(columns=physical, use_threads=False):
                    writer.write_batch(batch)
            frame = prediction._read_frame(path, recipe)
    else:
        frame = prediction._read_frame(source, recipe)[physical]
    # Normalize month labels and timestamps exactly as in development before
    # deriving any calendar features from the customer's observation clock.
    prediction._normalize_input_types(frame, recipe)
    if calendar:
        values = calendar_values(frame[recipe.origin_col])
        for name in set(columns).intersection(calendar):
            if calendar[name] not in values:
                raise ValueError("Unknown calendar input.")
            # Indexed CSV fields are read as int64. pandas date components can be int32.
            frame[name] = values[calendar[name]].astype("int64")
    if recipe.target_maturity_days is not None:
        frame[recipe.target_on_col] = _target_maturity_times(frame[recipe.origin_col], recipe.target_maturity_days)
        columns.append(recipe.target_on_col)
    if frame[recipe.target_on_col].lt(frame[recipe.origin_col]).any():
        raise ValueError("Observed outcomes cannot precede their decision.")
    if recipe.cohort_on_col:
        lead = frame[recipe.cohort_column] - frame[recipe.origin_col]
        if lead.lt(pd.Timedelta(0)).any():
            raise ValueError("Observed cohorts cannot precede their decision.")
        frame = frame.loc[lead.le(pd.Timedelta(days=recipe.cohort_max_lead_days))].copy()

    # Reproduce the reservation purge. Search-only rules did not see Confirmation;
    # don't silently add it to their history at prediction time.
    later = frame[recipe.cohort_column].ge(recipe.holdout_start)
    past = frame.loc[~later & frame[recipe.target_on_col].lt(recipe.holdout_start)]
    if search_only:
        past = prediction.referee._search_development(past, recipe)
    try:
        pd.testing.assert_frame_equal(past[columns].reset_index(drop=True),
                                      development[columns].reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
    except AssertionError:
        raise ValueError("Observed history differs from the frozen development input.") from None
    recent = frame.loc[later, columns].copy()
    if recipe.task in {"regression", "ranking"}:
        target = pd.to_numeric(recent[recipe.target_col], errors="raise")
        if not np.isfinite(target).all() or (recipe.task == "ranking" and target.lt(0).any()):
            raise ValueError("Complete settled observations are required.")
        recent[recipe.target_col] = target
    elif not recent[recipe.target_col].isin(recipe.classes).all():
        raise ValueError("Observed labels differ from the approved classes.")
    return pd.concat([development[columns], recent], ignore_index=True)


def forecast_next_period(run_dir, source, output):
    """Advance by one verified observation period, without recursive extrapolation."""
    summary = read_json(run_dir / "pipeline_summary.json")
    run = reviewed_run(run_dir, summary)
    review = summary["prediction_review"]
    recipe = run.recipe
    if review["mode"] not in {"next_period", "next_day"} or not review["daily_inputs"]:
        raise ValueError("A reviewed forecast interval is required.")
    development = pickle.loads(run.read("development.pkl"))
    rules = daily_inputs(recipe, development)
    if not rules or rules != review["daily_inputs"]:
        raise ValueError("Forecast fields changed after review.")
    policy = pickle.loads(run.read("policy.pkl"))
    subsets = prediction.all_feature_subsets(development, recipe)
    history = _observed_history(source, recipe, development)
    interval = observation_interval(development[recipe.origin_col])
    if (not interval or interval != review["interval"] or observation_interval(history[recipe.origin_col]) != interval
            or daily_inputs(recipe, history) != rules):
        raise ValueError("Latest observations no longer support the reviewed assumptions.")
    origin, group = recipe.origin_col, recipe.group_col
    last = history[origin].max()
    columns = prediction._columns(recipe, recipe.feature_cols)
    future = history.loc[history[origin].eq(last), columns].reset_index(drop=True)
    future[origin] = next_observation(last, interval)
    calendar = calendar_values(future[origin])
    for name, rule in rules.items():
        if rule != "constant":
            future[name] = calendar[rule]
    with TemporaryDirectory(dir=source.parent) as tmp:
        path = Path(tmp) / "next.csv"
        future.to_csv(path, index=False)
        rows = prediction._inputs(path, recipe, subsets["all_features"])
    scores, _ = prediction._predict(run, recipe, rows, history, subsets, policy)
    if len(scores) != len(future) or not np.isfinite(scores).all():
        raise ValueError("Incomplete forecast.")
    day = future[origin].iloc[0].date().isoformat()
    settled = history[recipe.target_on_col].max()
    result = pd.DataFrame({"예측일": day, "예측값": scores, "자료 기준일": settled.date().isoformat(), "용도": "참고용"})
    if group:
        result.insert(0, "대상", prediction._safe_text(rows[group]))
    prediction.referee._write_once(output, result.to_csv(index=False).encode("utf-8-sig"))
    return {"rows": len(result), "date": day, "reference_only": True}


def _blocks(cursor, batch_size):
    # Wide text can fill the budget long before the row limit is reached.
    parts = []
    size = count = 0
    for part in cursor.to_arrow_reader(batch_size=min(512, batch_size)):
        parts.append(part)
        count += len(part)
        size += part.nbytes
        if count >= batch_size or size >= 8_000_000:
            yield pa.Table.from_batches(parts)
            parts = []
            size = count = 0
    if parts:
        yield pa.Table.from_batches(parts)


def _batches(db, source, query, width):
    # Static ranking candidates may compare peers. Never cut a query in two.
    sql = "SELECT *, row_number() OVER () FROM read_parquet(?, hive_partitioning=false)"
    if query:
        sql += f" ORDER BY {_quote(query)}, row_number() OVER ()"
    batch_size = min(_BATCH_ROWS, plan_resources(0, width).batch_rows)
    pending = []
    with db.cursor() as reader:
        reader.execute(sql, [str(source)])
        for batch in _blocks(reader, batch_size):
            if not query:
                yield batch
                continue
            keys = batch.column(query).to_pylist()
            boundary = len(keys) - 1
            while boundary and keys[boundary - 1] == keys[-1]:
                boundary -= 1
            if not boundary and pending and pending[-1].column(query)[-1].as_py() != keys[0]:
                yield pa.concat_tables(pending)
                pending.clear()
            if boundary:
                yield pa.concat_tables([*pending, batch.slice(0, boundary)])
                pending.clear()
            pending.append(batch.slice(boundary))
        if pending:
            yield pa.concat_tables(pending)


def _score(db, source, scratch, run, recipe, development, subsets, policy):
    features = subsets["all_features"]
    query = recipe.query_col if recipe.static_ranking and run.qualified_ml else None
    count = 0
    for batch in _batches(db, source, query, len(features) + 1):
        # Reuse the frozen parser, including lexical IDs, availability and scope checks.
        arrow_csv.write_csv(batch.remove_column(batch.num_columns - 1), str(scratch))
        rows = prediction._inputs(scratch, recipe, features)
        if len(rows) != len(batch):
            raise ValueError("Prediction row count changed during validation.")
        scores, threshold = prediction._predict(run, recipe, rows, development, subsets, policy)
        result = pd.DataFrame({"row_number": batch.column(-1).to_numpy()})
        if recipe.row_id_col:
            result["raw_id"] = rows[recipe.row_id_col]
            result["row_id"] = prediction._safe_text(rows[recipe.row_id_col])
        if recipe.task == "multiclass":
            labels = pd.Series(recipe.classes).iloc[scores.argmax(axis=1)].reset_index(drop=True)
            result["prediction"] = prediction._safe_text(labels) if isinstance(recipe.classes[0], str) else labels
            result["probability"] = scores.max(axis=1)
        else:
            result["prediction"] = scores
        key = recipe.query_col if recipe.task == "ranking" else recipe.origin_col
        if key and recipe.task in {"ranking", "binary"}:
            result["scope"] = rows[key] if recipe.static_ranking else rows[key].map(lambda t: t.isoformat())
        db.register("chunk", result)
        db.execute(("INSERT INTO scored " if count else "CREATE TEMP TABLE scored AS ") + "SELECT * FROM chunk")
        db.unregister("chunk")
        count += len(rows)
    if not count:
        raise ValueError("Supply nonempty rows using only the prediction template columns, without outcomes.")
    if recipe.row_id_col and db.execute("SELECT 1 FROM scored GROUP BY raw_id HAVING count(*) > 1 LIMIT 1").fetchone():
        raise ValueError("Registered row IDs must be present and unique.")
    return count, threshold


def _export(db, recipe, threshold, summary, dest):
    columns = "row_number, " + ("row_id, " if recipe.row_id_col else "") + "prediction"
    sql = f"SELECT {columns} FROM scored"
    if recipe.task == "multiclass":
        sql = f"SELECT {columns}, probability FROM scored"
    if summary.get("reference_only"):
        if recipe.task == "binary":
            # A reference score is uninterpretable without the class it refers to.
            label = prediction._safe_text(pd.Series([recipe.classes[1]])).iloc[0]
            db.execute("CREATE TEMP TABLE labelled AS SELECT *, ? AS positive_class FROM scored", [str(label)])
            sql = f"SELECT {columns}, positive_class FROM labelled"
        sql = f"SELECT *, '참고용' AS prediction_use FROM ({sql})"
    elif recipe.task in {"binary", "ranking"}:
        # Apply capacity once over each complete decision scope, never per chunk.
        scope = "PARTITION BY scope" if recipe.origin_col or recipe.task == "ranking" else ""
        tie = "raw_id" if recipe.row_id_col else "row_number"
        rank = f"row_number() OVER ({scope} ORDER BY prediction DESC, {tie})"
        action = "priority <= $capacity" if recipe.capacity else "true"
        params = {"capacity": recipe.capacity} if recipe.capacity else {}
        if recipe.task == "binary":
            action += " AND prediction >= $threshold"
            params["threshold"] = threshold
            summary.update(positive_class=recipe.classes[1], threshold=threshold)
        db.execute(f"""CREATE TEMP TABLE ranked AS
                       SELECT *, cast(({action}) AS INTEGER) AS action
                       FROM (SELECT {columns}, {rank} AS priority FROM scored)""", params)
        summary.update(capacity=recipe.capacity, actions=db.execute("SELECT sum(action) FROM ranked").fetchone()[0])
        sql = "SELECT * FROM ranked"
    written = db.execute(f"COPY ({sql} ORDER BY row_number) TO ? (FORMAT CSV, HEADER)", [str(dest)]).fetchone()[0]
    if written != summary["rows"]:
        raise ValueError("Prediction row count changed during export.")


def predict_new_data(run_dir, data, output, *, observed_source=None):
    """Preserve the original CSV contract and publish disk-backed results only on success."""
    study = read_json(Path(run_dir) / "pipeline_summary.json")
    reference = study.get("status") == "pending_operations"
    if Path(data).suffix.lower() != ".parquet":
        if not reference and observed_source is None:
            return prediction.predict_new_data(run_dir, data, output)
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.parquet"
            prepare_parquet([Path(data).resolve()], source)
            return predict_new_data(run_dir, source, output, observed_source=observed_source)
    run = reviewed_run(Path(run_dir), study) if reference else prediction._approved_run(Path(run_dir))
    development = pickle.loads(run.read("development.pkl"))
    policy = pickle.loads(run.read("policy.pkl"))
    recipe = prediction.referee._frozen_recipe(run.recipe, policy, development)
    subsets = prediction.all_feature_subsets(development, recipe)
    # Both reviewed and deployed predictions use the same observed prefix.
    # The frozen predictor filters settlement and publication strictly per origin.
    if observed_source is not None and recipe.history_policy == "rolling_observed":
        development = _observed_history(Path(observed_source), recipe, development,
                                        search_only="rule_recommendation.json" in run.files)
    source, target = Path(data).resolve(strict=True), Path(output).absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp) / "predictions.csv"
        memory_mb = plan_resources(0, len(subsets["all_features"])).memory_mb
        config = dict(threads=1, memory_limit=f"{memory_mb}MB", temp_directory=tmp,
                      autoload_known_extensions=False, autoinstall_known_extensions=False)
        with duckdb.connect(config=config) as db:
            db.execute("SET allowed_paths = ?", [[str(source), str(dest)]])
            db.execute("SET enable_external_access = false")
            count, threshold = _score(db, source, Path(tmp) / "part.csv", run, recipe, development, subsets, policy)
            summary = dict(status="predicted", task=recipe.task, rows=count, output=str(output),
                           deployment_recommendation=None if reference else run.pre_holdout_recommendation)
            if reference:
                summary["reference_only"] = True
            _export(db, recipe, threshold, summary, dest)
        try:
            # Both operations fail atomically if the output name is already taken.
            if os.name == "nt":
                dest.rename(target)
            else:
                os.link(dest, target)
        except FileExistsError:
            raise ValueError(f"Prediction output already exists: {output}") from None
    return summary
