"""Stream Studio's normalized tables through the same approved model used for CSV."""

import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.csv as arrow_csv

from .model_lab import prediction
from .studio_parquet import _quote


_BATCH_ROWS = 32_768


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
    batch_size = min(_BATCH_ROWS, max(256, 500_000 // width))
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
    if recipe.task in {"binary", "ranking"}:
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


def predict_new_data(run_dir, data, output):
    """Preserve the original CSV contract and publish disk-backed results only on success."""
    if Path(data).suffix.lower() != ".parquet":
        return prediction.predict_new_data(run_dir, data, output)
    run = prediction._approved_run(Path(run_dir))
    development = pickle.loads(run.read("development.pkl"))
    policy = pickle.loads(run.read("policy.pkl"))
    recipe = prediction.referee._frozen_recipe(run.recipe, policy, development)
    subsets = prediction.all_feature_subsets(development, recipe)
    source, target = Path(data).resolve(strict=True), Path(output).absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp) / "predictions.csv"
        config = dict(threads=1, memory_limit="512MB", temp_directory=tmp,
                      autoload_known_extensions=False, autoinstall_known_extensions=False)
        with duckdb.connect(config=config) as db:
            db.execute("SET allowed_paths = ?", [[str(source), str(dest)]])
            db.execute("SET enable_external_access = false")
            count, threshold = _score(db, source, Path(tmp) / "part.csv", run, recipe, development, subsets, policy)
            summary = dict(status="predicted", task=recipe.task, rows=count, output=str(output),
                           deployment_recommendation=run.pre_holdout_recommendation)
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
