"""Checks shared by Studio resume and the external, read-only acceptance runner."""


def settled_usage(state: dict, attempts: list[dict]) -> bool:
    """Never interpret missing usage as zero or accept a reordered/duplicate receipt."""
    if state.get("llm_in_flight") or state.get("usage_missing"):
        return False
    count = state.get("llm_calls", len(attempts))
    if type(state.get("tokens")) is not int or type(count) is not int or count != len(attempts):
        return False
    total = 0
    sessions = set()
    for number, row in enumerate(attempts, 1):
        if type(row.get("call")) is not int or row["call"] != number:
            return False
        if "provider_request_sha256" in row:
            request = row["provider_request_sha256"]
            if (not isinstance(request, str) or len(request) != 64 or request in sessions
                    or any(char not in "0123456789abcdef" for char in request)):
                return False
            sessions.add(request)
        for field in ("input_tokens", "output_tokens"):
            value = row.get(field)
            if type(value) is not int or not 0 <= value <= 2**31 - 1:
                return False
            total += value
    return state["tokens"] == total
