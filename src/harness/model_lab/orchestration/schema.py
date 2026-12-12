"""Strict provider schema and host binding for candidate turns."""

import json

from ..candidates import CandidateDesignTurn
from ..candidates.contracts import SCHEMA_VERSION


_MAP_FIELDS = ("params", "preprocessing", "postprocess_params", "history_config", "split_options")
_ACTION_FIELD_DESCRIPTIONS = {
    "action": (
        "Use screen_candidate for fast Search and submit_candidate for full Search. Use stop_and_promote "
        "for an eligible full Search candidate once gains stall and promising distinct approaches have been tested."
    ),
    "workspace": "Required ONLY for explore_workspace: list_files, read_file with a relative path and optional line range, or run_python with code. MUST be null otherwise.",
    "source_code": "Required for submit_candidate and screen_candidate. Full Python module with fit(train_df, target_col, context) and predict(eval_df, model_state, context). Public tools can be imported from mlkit. Null for other actions.",
    "family_id": "Optional model-family label for submit_candidate and screen_candidate. Null for other actions.",
    "required_libraries": "Optional list of Python distribution names for submit_candidate and screen_candidate. This records dependencies. Use request_library for an import that needs host approval.",
    "bundle_ids": "Required ONLY when action='inspect_candidate': a nonempty list of this run's saved full Search or screened bundle IDs; MUST be null otherwise.",
    "component_ids": "Required ONLY when action='inspect_component'; MUST be null otherwise.",
    "package_name": "Required ONLY when action='request_library'; MUST be null otherwise.",
    "import_name": "Required ONLY when action='request_library'; MUST be null otherwise.",
    "expected_gain": "Required ONLY when action='request_library'; MUST be null otherwise.",
    "missing_signals": (
        "Required only for needs_enrichment. Must be null otherwise. Name the missing signals and the "
        "promotion gate or critical-slice operational goal they prevent the best model from meeting. "
        "An agreed data_limitations caveat alone is insufficient."
    ),
    "recommended_bundle_id": "Required ONLY when action='stop_and_promote'; MUST be null otherwise.",
    "reason": (
        "Required for request_library, needs_enrichment, and stop_and_promote. For stop_and_promote, "
        "cite recent results and tested approaches to explain why further Search is unlikely to beat "
        "the current best score. Optional for deploy_rule. Null otherwise."
    ),
}


def candidate_design_schema() -> dict:
    schema = CandidateDesignTurn.model_json_schema()
    for field in ('execution_contract_id', 'schema_version'):
        schema['properties'].pop(field)

    def normalize(node):
        node.pop("default", None)
        node.pop("oneOf", None)  # Conditional action checks remain mandatory in the DTO.
        if "const" in node:
            node["enum"] = [node.pop("const")]
        if node.get("type") == "object":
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
    return schema


def decode_candidate_turn(raw: dict, *, execution_contract_id: str | None = None) -> dict:
    """Bind the active contract and decode old transport adapters and replay data."""
    raw = dict(raw)
    raw.setdefault('schema_version', SCHEMA_VERSION)
    if execution_contract_id is not None:
        supplied_id = raw.get('execution_contract_id')
        if supplied_id is not None and supplied_id != execution_contract_id:
            raise ValueError('Execution contract mismatch.')
        raw['execution_contract_id'] = execution_contract_id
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
        raw["compose"] = compose
    return raw
