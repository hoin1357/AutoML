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
    "implementation_kind": "Required ONLY when action='submit_candidate' ('compose', 'patch', or 'custom'); MUST be null for all other actions.",
    "compose": "Required ONLY when action='submit_candidate' and implementation_kind='compose'; MUST be null otherwise.",
    "patch": "Required ONLY when action='submit_candidate' and implementation_kind='patch'; MUST be null otherwise.",
    "custom": "Required ONLY when action='submit_candidate' and implementation_kind='custom'; MUST be null otherwise.",
    "component_ids": "Required ONLY when action='inspect_component'; MUST be null otherwise.",
    "package_name": "Required ONLY when action='request_library'; MUST be null otherwise.",
    "import_name": "Required ONLY when action='request_library'; MUST be null otherwise.",
    "expected_gain": "Required ONLY when action='request_library'; MUST be null otherwise.",
    "missing_signals": "Required ONLY when action='needs_enrichment'; MUST be null otherwise.",
    "recommended_bundle_id": "Required ONLY when action='stop_and_promote'; MUST be null otherwise.",
    "reason": "Required ONLY when action is 'request_library', 'needs_enrichment', or 'stop_and_promote'; MUST be null for 'inspect_component' and 'submit_candidate'.",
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
        if isinstance(compose.get("param_grid"), list):
            compose["param_grid"] = [json.loads(value) if isinstance(value, str) else value
                                     for value in compose["param_grid"]]
        raw = {**raw, "compose": compose}
    return raw
