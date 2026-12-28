"""Inert, explicitly chosen transforms for bounded static tabular experiments.

Rows are *ordered raw CSV lexemes* projected by the caller onto exactly the
selected columns. The caller, not this module, establishes which rows are
training rows and binds the spec/state to the experiment and frozen model.
No file, target, data-frame type inference, label, or fitting fallback here.
"""
import hashlib
import json
import re
from statistics import median

import numpy as np

from .declarative_limits import MAX_FEATURES, MAX_ROWS


TRANSFORM_VERSION = "static-feature-transform.v1"
STATE_VERSION = "static-feature-transform-state.v1"
MAX_ENCODED = 256
MAX_CATEGORIES = 64  # Includes the reserved missing bucket when selected.
MAX_DENSE_CELLS = 3_200_000
MAX_STATE_BYTES = 1 << 20
MAX_ABS_VALUE = 10**12
MAX_LEXEME_CHARS = 1024
MAX_MISSING_TOKENS = 16
_NUMERIC_TYPES = frozenset({"number", "numeric", "integer", "int", "real", "float", "double", "decimal"})
_CATEGORY_TYPES = frozenset({"category", "categorical", "string", "str", "text", "enum", "code"})
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_INVALID = "Invalid explicit static feature transform."
_INVALID_STATE = "Invalid fitted static feature transform state."
_INVALID_ROWS = "Expected bounded ordered rows of original CSV lexemes."
_BAD_NUMBER = "Numeric feature requires a bounded finite decimal or a declared missing token."


def _keys(value, *keys):
    return type(value) is dict and len(value) == len(keys) and all(k in value for k in keys)


def _lexeme(value):
    if type(value) is not str or len(value) > MAX_LEXEME_CHARS:
        raise ValueError(_INVALID_ROWS)
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeError:
        raise ValueError(_INVALID_ROWS) from None
    return value


def _names(names):
    if type(names) not in (list, tuple) or not 1 <= len(names) <= MAX_FEATURES:
        raise ValueError(_INVALID)
    names = tuple(_lexeme(x) for x in names)
    if len(set(names)) != len(names) or not all(x.strip() for x in names):
        raise ValueError(_INVALID)
    return names


def _number(value):
    # Do not call float() on arbitrary objects or potentially unbounded ints.
    if type(value) not in (int, float) or not -MAX_ABS_VALUE <= value <= MAX_ABS_VALUE:
        raise ValueError(_BAD_NUMBER)
    return float(value)


def _numeric_lexeme(value):
    # Missing tokens and categorical vocabulary always use the unmodified
    # lexeme. Only a declared numeric cell admits decimal syntax.
    if _DECIMAL.fullmatch(value) is None:
        raise ValueError(_BAD_NUMBER)
    return _number(float(value))


def _choice(value, choices):
    return type(value) is str and value in choices


def _json_bytes(document):
    return json.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _spec(spec, names, types=None):
    if (not _keys(spec, "version", "features") or spec["version"] != TRANSFORM_VERSION
            or type(spec["features"]) is not dict or len(spec["features"]) != len(names)
            or any(name not in spec["features"] for name in names)):
        raise ValueError(_INVALID)
    result = {}
    for name in names:
        src = spec["features"][name]
        if type(src) is not dict:
            raise ValueError(_INVALID)
        kind = src.get("kind")
        if kind == "numeric":
            if (not _keys(src, "kind", "missing_tokens", "impute", "constant")
                    or not _choice(src["impute"], ("reject", "median", "constant"))
                    or (src["impute"] != "constant" and src["constant"] is not None)):
                raise ValueError(_INVALID)
            if src["impute"] == "constant":
                _number(src["constant"])
            accepted_types = _NUMERIC_TYPES
        elif kind == "one_hot":
            if (not _keys(src, "kind", "missing_tokens", "missing", "unknown")
                    or not _choice(src["missing"], ("reject", "bucket"))
                    or not _choice(src["unknown"], ("reject", "all_zero"))):
                raise ValueError(_INVALID)
            accepted_types = _CATEGORY_TYPES
        else:
            raise ValueError(_INVALID)
        if types is not None and (type(types.get(name)) is not str or types[name] not in accepted_types):
            raise ValueError("Declared feature type does not match the chosen transformation.")
        tokens = src["missing_tokens"]
        if type(tokens) is not list or len(tokens) > MAX_MISSING_TOKENS:
            raise ValueError(_INVALID)
        tokens = [_lexeme(x) for x in tokens]
        if len(set(tokens)) != len(tokens):
            raise ValueError(_INVALID)
        result[name] = {**src, "missing_tokens": tokens}
    return {"version": TRANSFORM_VERSION, "features": result}


def validate_preprocessing(spec, feature_cols, column_types):
    """Return a detached, checked policy; no implicit policies or ontology types."""
    if type(column_types) is not dict:
        raise ValueError("Explicit ontology column types are required.")
    return _spec(spec, _names(feature_cols), column_types)


def _check_rows(rows, ncols):
    if (type(rows) not in (tuple, list) or not 1 <= len(rows) <= MAX_ROWS
            or len(rows) * ncols > MAX_DENSE_CELLS
            or any(type(row) not in (list, tuple) or len(row) != ncols for row in rows)):
        raise ValueError(_INVALID_ROWS)


def _budget(width, row_count):
    if not 1 <= width <= MAX_ENCODED or width * row_count > MAX_DENSE_CELLS:
        raise ValueError("Encoded static feature dimensions exceed the registered bounds.")


def fit_transform_state(spec, feature_cols, column_types, train_rows):
    """Fit only on the caller's exact training split. Never accept validation rows as a second input."""
    names = _names(feature_cols)
    policy = validate_preprocessing(spec, names, column_types)
    _check_rows(train_rows, len(names))
    columns, width = [], 0
    for i, name in enumerate(names):
        rule = policy["features"][name]
        missing = frozenset(rule["missing_tokens"])
        if rule["kind"] == "numeric":
            # One column's median workspace at a time, never an independent
            # object matrix of every training cell in addition to the input.
            observed = []
            for row in train_rows:
                raw = _lexeme(row[i])
                if raw in missing:
                    if rule["impute"] == "reject":
                        raise ValueError("A feature contains a rejected missing value.")
                    continue
                number = _numeric_lexeme(raw)
                if rule["impute"] == "median":
                    observed.append(number)
            fill = None
            if rule["impute"] == "median":
                if not observed:
                    raise ValueError("Median imputation requires observed training values.")
                fill = float(median(observed))
            elif rule["impute"] == "constant":
                fill = _number(rule["constant"])
            columns.append({"kind": "numeric", "fill": fill})
            width += 1
        else:
            bucket = rule["missing"] == "bucket"
            values = set()
            for row in train_rows:
                raw = _lexeme(row[i])
                if raw in missing:
                    if not bucket:
                        raise ValueError("A feature contains a rejected missing value.")
                    continue
                values.add(raw)
                if len(values) + int(bucket) > MAX_CATEGORIES:
                    raise ValueError("Categorical width exceeds the registered bound.")
            vocabulary = [{"tag": "value", "value": val} for val in sorted(values)]
            if bucket:  # Never encode a missing bucket as a magic lexical value.
                vocabulary.append({"tag": "missing"})
            columns.append({"kind": "one_hot", "vocabulary": vocabulary})
            width += len(vocabulary)
        _budget(width, len(train_rows))
    state = {"version": STATE_VERSION, "spec": policy, "feature_cols": list(names),
             "columns": columns, "encoded_width": width}
    validate_transform_state(state)
    return state


def validate_transform_state(state, *, expected_spec=None, expected_feature_cols=None):
    """Validate a closed JSON state and optional external bindings; return its encoded width.

    Structural checks are not a custody or authenticity check. The frozen
    artifact's digest/identity must also be verified by the app.
    """
    if (not _keys(state, "version", "spec", "feature_cols", "columns", "encoded_width")
            or state["version"] != STATE_VERSION or type(state["feature_cols"]) is not list
            or type(state["encoded_width"]) is not int):
        raise ValueError(_INVALID_STATE)
    names = _names(state["feature_cols"])
    if expected_feature_cols is not None and names != _names(expected_feature_cols):
        raise ValueError(_INVALID_STATE)
    spec = _spec(state["spec"], names)
    if expected_spec is not None and _json_bytes(_spec(expected_spec, names)) != _json_bytes(spec):
        raise ValueError(_INVALID_STATE)
    columns = state["columns"]
    if type(columns) is not list or len(columns) != len(names):
        raise ValueError(_INVALID_STATE)
    width = 0
    for name, fitted in zip(names, columns):
        rule = spec["features"][name]
        if rule["kind"] == "numeric":
            if not _keys(fitted, "kind", "fill") or fitted["kind"] != "numeric":
                raise ValueError(_INVALID_STATE)
            if rule["impute"] == "reject":
                if fitted["fill"] is not None:
                    raise ValueError(_INVALID_STATE)
            else:
                number = _number(fitted["fill"])
                if rule["impute"] == "constant" and number != _number(rule["constant"]):
                    raise ValueError(_INVALID_STATE)
            width += 1
        else:
            if not _keys(fitted, "kind", "vocabulary") or fitted["kind"] != "one_hot":
                raise ValueError(_INVALID_STATE)
            vocab = fitted["vocabulary"]
            if type(vocab) is not list or not 1 <= len(vocab) <= MAX_CATEGORIES:
                raise ValueError(_INVALID_STATE)
            bucket = rule["missing"] == "bucket"
            if bucket and not (_keys(vocab[-1], "tag") and vocab[-1]["tag"] == "missing"):
                raise ValueError(_INVALID_STATE)
            previous = None
            for entry in (vocab[:-1] if bucket else vocab):
                if not _keys(entry, "tag", "value") or entry["tag"] != "value":
                    raise ValueError(_INVALID_STATE)
                value = _lexeme(entry["value"])
                if value in rule["missing_tokens"] or (previous is not None and previous >= value):
                    raise ValueError(_INVALID_STATE)
                previous = value
            width += len(vocab)
    _budget(width, 1)
    if width != state["encoded_width"] or len(_json_bytes(state)) > MAX_STATE_BYTES:
        raise ValueError(_INVALID_STATE)
    return width


def transform_state_sha256(state):
    """Stable checksum of validated, inert state bytes; does not authenticate the caller."""
    validate_transform_state(state)
    return hashlib.sha256(_json_bytes(state)).hexdigest()


def apply_transform_state(state, rows):
    """Apply existing statistics/vocabulary without mutating or refitting; return finite float64."""
    width = validate_transform_state(state)
    names = state["feature_cols"]
    _check_rows(rows, len(names))
    _budget(width, len(rows))  # Before allocating even when scoring unknown or malformed input.
    output = np.zeros((len(rows), width), dtype=np.float64)
    offset = 0
    for i, (name, fitted) in enumerate(zip(names, state["columns"])):
        rule = state["spec"]["features"][name]
        missing = frozenset(rule["missing_tokens"])
        if rule["kind"] == "numeric":
            for j, row in enumerate(rows):
                raw = _lexeme(row[i])
                if raw not in missing:
                    output[j, offset] = _numeric_lexeme(raw)
                elif fitted["fill"] is not None:
                    output[j, offset] = fitted["fill"]
                else:
                    raise ValueError("A feature contains a rejected missing value.")
            offset += 1
        else:
            vocab = fitted["vocabulary"]
            positions = {entry["value"]: offset + k for k, entry in enumerate(vocab) if entry["tag"] == "value"}
            for j, row in enumerate(rows):
                raw = _lexeme(row[i])
                if raw in missing:
                    if rule["missing"] == "reject":
                        raise ValueError("A feature contains a rejected missing value.")
                    output[j, offset + len(vocab) - 1] = 1
                elif raw in positions:
                    output[j, positions[raw]] = 1
                elif rule["unknown"] == "reject":
                    raise ValueError("A feature contains a category outside the frozen vocabulary.")
            offset += len(vocab)
    return output
