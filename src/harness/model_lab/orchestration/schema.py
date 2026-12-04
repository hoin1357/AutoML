"""Strict provider wire schema for CandidateDesignTurn's open parameter maps.

Structured Outputs requires closed objects and cannot express the DTO's free
JSON parameter dictionaries or its conditional oneOf. Encode only those maps as
JSON strings on the wire, then apply the complete original DTO on the host.
Native dictionaries remain accepted for APITransport adapters and replay tools.
"""

import json

from ..candidates import CandidateDesignTurn


_MAP_FIELDS = ("params", "preprocessing", "postprocess_params", "history_config", "split_options")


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
