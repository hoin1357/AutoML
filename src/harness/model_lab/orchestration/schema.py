"""Strict provider schema and host binding for candidate turns."""

from harness import _llm_json

from ..candidates import CandidateDesignTurn
from ..candidates.contracts import SCHEMA_VERSION, _PUBLIC_BRANCHES, _SUBMISSION_ACTIONS, _optional_fields


def _payload_hint(action, required):
    # The wire schema cannot express the DTO's conditional oneOf. Use its
    # public branches for both initial instructions and safe retry messages.
    fields = sorted(required) + [f"{name} (optional)" for name in sorted(_optional_fields(action))]
    signature = f"{action}({', '.join(fields)})"
    if action in _SUBMISSION_ACTIONS:
        signature += f" OR {action}(experiment as a JSON string)"
    return signature


_ACTION_PAYLOAD_HINTS = {name: _payload_hint(name, fields) for name, fields in _PUBLIC_BRANCHES.items()}
_MAP_FIELDS = ("params", "preprocessing", "postprocess_params", "history_config", "split_options")
_ACTION_FIELD_DESCRIPTIONS = {
    "action": (
        "Set all unused fields to null. screen_candidate (fast) and submit_candidate (full) require exactly one "
        "of source_code or experiment. Use these payload fields for each action.\n"
        + "\n".join(_ACTION_PAYLOAD_HINTS.values())
    ),
    "workspace": (
        "Only explore_workspace. Use list_files(), read_file(relative path, optional start_line and end_line) "
        "or run_python(code)."
    ),
    "source_code": "Full Python module: fit(train_df, target_col, context), predict(eval_df, model_state, context).",
    "experiment": (
        "JSON string. Use estimator_id, parent_bundle_id, or members (1–3 Search IDs with weighting and calibration). "
        "Standard: params, param_grid, feature_cols, "
        "remove_features, preprocessing, target_transform, feature_transform(frame, context) returning only new "
        "columns as a one-row DataFrame or dict of Series with the original row index. pd and np are available. "
        "Custom parent: edits=[[old,new],...] on original Python. Batch: {shared,experiments:[...]}."
    ),
    "research_note": "Optional short replacement note on hypotheses, failures and next steps. Null keeps it.",
    "family_id": "Optional with source_code.",
    "required_libraries": "Optional distribution names with source_code. Approval requires request_library.",
    "bundle_ids": "Only inspect_candidate. Provide a non-empty list of saved screen or full IDs from this run.",
    "component_ids": "Only inspect_component. Provide a non-empty list of component names and leave reason null.",
    "package_name": "Only request_library.",
    "import_name": "Only request_library.",
    "expected_gain": "Only request_library.",
    "missing_signals": (
        "Only needs_enrichment: missing signals and blocked gate or critical-slice goal. A caveat alone is insufficient."
    ),
    "recommended_bundle_id": "Only stop_and_promote: eligible full Search ID.",
    "reason": (
        "Required for request_library, needs_enrichment, stop_and_promote (results, expected gain, budget). Optional for deploy_rule."
    ),
}


def action_repair_hint(action):
    hint = _ACTION_PAYLOAD_HINTS.get(action)
    if not hint:
        return ""
    details = [_ACTION_FIELD_DESCRIPTIONS[name] for name in sorted(_PUBLIC_BRANCHES[action])
               if name in {"workspace", "bundle_ids", "component_ids"}]
    return " ".join([f" Use {hint}. Set all unused fields to null.", *details])


def candidate_design_schema() -> dict:
    schema = CandidateDesignTurn.model_json_schema()
    for field in ('execution_contract_id', 'schema_version'):
        schema['properties'].pop(field)
    # Keep arbitrary estimator parameter maps out of the provider's closed schema.
    schema["properties"]["experiment"] = {"type": ["string", "null"]}
    schema["$defs"].pop("JsonValue", None)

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
    if isinstance(raw.get("experiment"), str):
        experiment = _llm_json.loads(raw["experiment"])
        if not isinstance(experiment, dict):
            raise ValueError("Experiment must encode an object.")
        raw["experiment"] = experiment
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
                compose[field] = _llm_json.loads(compose[field])
        for field in ('param_grid', 'postprocess_steps'):
            if isinstance(compose.get(field), str):
                compose[field] = _llm_json.loads(compose[field])
            if isinstance(compose.get(field), list):
                compose[field] = [_llm_json.loads(value) if isinstance(value, str) else value for value in compose[field]]
        raw["compose"] = compose
    return raw


def batch_candidate(turn: dict, index: int) -> CandidateDesignTurn:
    """Expand only the admitted item. Never let it override the action or contract."""
    experiment = turn["experiment"]
    shared = experiment.get("shared", {})
    item = experiment["experiments"][index]
    if not isinstance(item, dict) or "experiments" in item or "experiments" in shared:
        raise ValueError("Expected one experiment object per item.")
    spec = {**shared, **item}
    if isinstance(shared.get("params"), dict) and isinstance(item.get("params"), dict):
        spec["params"] = {**shared["params"], **item["params"]}
    return CandidateDesignTurn.model_validate({**turn, "experiment": spec})
