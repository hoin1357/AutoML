"""Strict provider wire schema for CandidateDesignTurn's open parameter maps.

Structured Outputs requires closed objects and cannot express the DTO's free
JSON parameter dictionaries or its conditional oneOf. Encode only those maps as
JSON strings on the wire, then apply the complete original DTO on the host.
Native dictionaries remain accepted for APITransport adapters and replay tools.
"""

import json

from ..candidates import CandidateDesignTurn


_MAP_FIELDS = ("params", "preprocessing", "postprocess_params", "history_config", "split_options")
_ACTION_FIELD_DESCRIPTIONS = {
    "action": "Choose explore_workspace for Search-only data analysis, screen_candidate for fast multi-fold Search exploration (never promotion eligible), submit_candidate for full Search, inspect_candidate for saved source, inspect_component, request_library, needs_enrichment, or stop_and_promote. The host selects an eligible full Search candidate within the configured near-tie band.",
    "workspace": "Required ONLY for explore_workspace: list_files, read_file with a relative path and optional line range, or run_python with code. MUST be null otherwise.",
    "implementation_kind": "Required ONLY for submit_candidate or screen_candidate ('compose', 'patch', or 'custom'); MUST be null otherwise.",
    "compose": "Required ONLY for submit_candidate or screen_candidate with implementation_kind='compose'; MUST be null otherwise.",
    "patch": "Required ONLY for submit_candidate or screen_candidate with implementation_kind='patch'; MUST be null otherwise.",
    "custom": "Required ONLY for submit_candidate or screen_candidate with implementation_kind='custom'; MUST be null otherwise.",
    "bundle_ids": "Required ONLY when action='inspect_candidate': a nonempty list of this run's saved full Search or screened bundle IDs; MUST be null otherwise.",
    "component_ids": "Required ONLY when action='inspect_component'; MUST be null otherwise.",
    "package_name": "Required ONLY when action='request_library'; MUST be null otherwise.",
    "import_name": "Required ONLY when action='request_library'; MUST be null otherwise.",
    "expected_gain": "Required ONLY when action='request_library'; MUST be null otherwise.",
    "missing_signals": "Required ONLY when action='needs_enrichment'; MUST be null otherwise.",
    "recommended_bundle_id": "Required ONLY when action='stop_and_promote'; MUST be null otherwise.",
    "reason": "Required ONLY when action is 'request_library', 'needs_enrichment', or 'stop_and_promote'; MUST be null for all other actions.",
}


def candidate_design_schema() -> dict:
    schema = CandidateDesignTurn.model_json_schema()

    def normalize(node):
        node.pop("default", None)
        node.pop("oneOf", None)  # Conditional action checks remain mandatory in the DTO.
        if "const" in node:
            node["enum"] = [node.pop("const")]
        if node.get("type") == "object":
            if node.get("additionalProperties") is not False:
                node.clear()
                node.update(type="string", description="JSON-encoded object. Use {} for an empty parameter map.")
                return
            node["required"] = list(node["properties"])
        for key in ("properties", "$defs"):
            for child in node.get(key, {}).values():
                normalize(child)
        for child in node.get("anyOf", []):
            normalize(child)
        if "items" in node:
            normalize(node["items"])

    normalize(schema)
    for field, hint in _ACTION_FIELD_DESCRIPTIONS.items():
        if field in schema.get("properties", {}):
            schema["properties"][field]["description"] = hint
    schema.get("$defs", {}).pop("JsonValue", None)
    return schema


def decode_candidate_turn(raw: dict) -> dict:
    """Decode bounded provider strings before injection checks and DTO validation."""
    compose = raw.get("compose")
    if isinstance(compose, dict):
        compose = dict(compose)
        for field in _MAP_FIELDS:
            if isinstance(compose.get(field), str):
                compose[field] = json.loads(compose[field])
        for field in ('param_grid', 'postprocess_steps'):
            if isinstance(compose.get(field), str):
                compose[field] = json.loads(compose[field])
            if isinstance(compose.get(field), list):
                compose[field] = [json.loads(value) if isinstance(value, str) else value for value in compose[field]]
        raw = {**raw, "compose": compose}
    return raw
