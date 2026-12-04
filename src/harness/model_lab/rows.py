"""Read approved numeric model data without host-only dependencies."""

import csv
from datetime import date
import io
import math
import re


MAX_BYTES = 70_000_000
MAX_ROWS = 500_000
MAX_FEATURES = 96
NUMERIC_BOUND = 1e12
METADATA = ("row_id", "origin", "available_on", "target_on")
LABEL = "target"
FEATURE_COLUMN = re.compile(r"[a-z][a-z0-9_]{0,63}", re.ASCII)
ROW_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", re.ASCII)


def columns_for(spec, scope):
    if scope not in {"development", "final", "prediction"}:
        raise ValueError("Unrecognized model-lab data scope.")
    features = tuple(item["column"] for item in spec["features"])
    if (
        not 1 <= len(features) <= MAX_FEATURES
        or len(set(features)) != len(features)
        or any(not FEATURE_COLUMN.fullmatch(name) or name in (*METADATA, LABEL) for name in features)
    ):
        raise ValueError("Feature columns must be distinct approved numeric input names.")
    if scope == "prediction":
        return (*METADATA, *features)
    return (*METADATA, LABEL, *features)


def _date(raw):
    try:
        result = date.fromisoformat(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Model-lab dates must use YYYY-MM-DD.") from exc
    if result.isoformat() != raw:
        raise ValueError("Model-lab dates must use YYYY-MM-DD.")
    return result


def _number(raw):
    try:
        result = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Model-lab inputs and targets must be finite bounded numbers.") from exc
    if not math.isfinite(result) or abs(result) > NUMERIC_BOUND:
        raise ValueError("Model-lab inputs and targets must be finite bounded numbers.")
    return result


def read_rows(data: bytes, spec: dict, *, scope="development") -> list[dict]:
    """Validate exact CSV columns, row identities, label domains and as-of dates."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Invalid model-lab CSV size.")
    header = columns_for(spec, scope)
    task = spec["task"]
    if task not in {"regression", "binary", "ranking"}:
        raise ValueError("Unrecognized model-lab task.")
    cutoff = _date(spec["holdout_start"])
    baseline = spec.get("baseline_feature")
    rules = set(spec.get("rule_baselines") or []) | ({baseline} if baseline else set())
    baseline_indices = [header.index(rule) - len(METADATA) for rule in rules] if task == "binary" else []
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    rows = []
    seen = set()
    ranking_ends = {}
    try:
        if tuple(next(reader, ())) != header:
            raise ValueError("CSV must contain exactly the registered columns in order.")
        for raw in reader:
            if len(raw) != len(header) or len(rows) >= MAX_ROWS or not ROW_ID.fullmatch(raw[0]) or raw[0] in seen:
                raise ValueError("Model-lab CSV row ID or column count is invalid or duplicated.")
            origin, available_on, target_on = map(_date, raw[1:4])
            if not available_on <= origin < target_on:
                raise ValueError("Model-lab rows need inputs available by origin and outcomes dated after origin.")
            if scope == "development" and target_on >= cutoff:
                raise ValueError("Development labels must resolve before the locked final period.")
            boundary = target_on if spec.get("holdout_boundary") == "target_on" else origin
            if scope == "final" and boundary < cutoff:
                raise ValueError("Final evaluation rows must be in the locked final period.")
            if task == "ranking" and ranking_ends.setdefault(origin, target_on) != target_on:
                raise ValueError("All candidates in an origin need the same ranking outcome date.")
            numeric = tuple(map(_number, raw[4:]))
            if scope != "prediction":
                if task == "binary" and numeric[0] not in (0.0, 1.0):
                    raise ValueError("Binary model-lab targets must be 0 or 1.")
                if task == "ranking" and numeric[0] < 0:
                    raise ValueError("Ranking model-lab targets must be nonnegative.")
            if any(not 0 <= numeric[index] <= 1 for index in baseline_indices):
                raise ValueError("Binary model-lab baseline values must be probabilities in [0,1].")
            rows.append(dict(zip(header, (raw[0], origin, available_on, target_on, *numeric), strict=True)))
            seen.add(raw[0])
    except csv.Error as exc:
        raise ValueError("Malformed model-lab CSV.") from exc
    if not rows:
        raise ValueError("Model-lab CSV must contain data rows.")
    return rows
