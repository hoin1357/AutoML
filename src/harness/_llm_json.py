"""Decode provider JSON consistently, including JSON strings embedded in a typed turn."""

import json
import math


# Existing role contracts use shallow objects/arrays. Bound nesting before
# the decoder, independently of the process recursion limit.
MAX_JSON_NESTING = 128


class InvalidResponseJSON(ValueError):
    """Never include user data, model text, or unexpected keys in retry feedback."""


def _unique_object(entries):
    result = {}
    for key, value in entries:
        if key in result:
            raise InvalidResponseJSON("Duplicate JSON property.")
        result[key] = value
    return result


def _finite_number(token):
    # Reject nonstandard NaN/Infinity *and* valid exponents such as 1e9999
    # that overflow to an infinity before nested parameter validation.
    value = float(token)
    if not math.isfinite(value):
        raise InvalidResponseJSON("Unsupported JSON number.")
    return value


def _check_nesting(raw):
    # Use exactly the standard JSON decoder's encoding detection for bytes,
    # including UTF-8/16/32 and BOMs. Leave syntax, duplicate keys and numeric
    # validation to json.loads; this scan only limits actual containers.
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode(json.detect_encoding(raw), "surrogatepass")
    elif isinstance(raw, str):
        text = raw
    else:
        raise TypeError("Expected JSON text or bytes.")

    depth = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_JSON_NESTING:
                raise InvalidResponseJSON("Unsupported JSON nesting.")
        elif char in "]}":
            depth -= 1
            if depth < 0:
                raise InvalidResponseJSON("Invalid JSON nesting.")


def loads(raw):
    try:
        _check_nesting(raw)
        return json.loads(raw, object_pairs_hook=_unique_object, parse_float=_finite_number,
                          parse_constant=_finite_number)
    except (ValueError, TypeError, RecursionError):
        raise InvalidResponseJSON("Invalid response JSON.") from None
