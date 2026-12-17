"""Decode provider JSON consistently, including JSON strings embedded in a typed turn."""

import json
import math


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


def loads(raw):
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_float=_finite_number,
                          parse_constant=_finite_number)
    except (ValueError, TypeError, RecursionError):
        raise InvalidResponseJSON("Invalid response JSON.") from None
