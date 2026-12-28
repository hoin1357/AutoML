"""Strict provider schema and host binding for candidate turns."""

import re

from harness import _llm_json

from ..static_feature_profile import VERSION as STATIC_FEATURE_TRANSFORM, checked_version
from ..candidates import CandidateDesignTurn
from ..candidates.contracts import SCHEMA_VERSION, PipelineSpec, _PUBLIC_BRANCHES, _SUBMISSION_ACTIONS, _optional_fields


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


_DEV_ACTIONS = ("screen_candidate", "submit_candidate", "measure_baseline", "report_dev_results", "needs_enrichment")
_DEV_EXPERIMENT_KEYS = frozenset({"estimator_id", "objective", "feature_cols", "params", "task", "target_col"})
_DEV_EXPERIMENT_REQUIRED = _DEV_EXPERIMENT_KEYS - {"task", "target_col"}
_DEV_ID = re.compile(r"decl-[0-9a-f]{24}\Z")
ASSESSMENT_SEARCH_FINISH_ACTION = "finish_search_for_assessment"
ASSESSMENT_SEARCH_FINISH_GUIDANCE = (
    "finish_search_for_assessment ends Search when you determine the measured evidence is sufficient. "
    "The app checks for a measured model and the exact registered comparison, if required. "
    "It selects no candidate or baseline, freezes nothing and authorizes no evaluation. "
    "If requested by a separate model-design role choice specifying an already measured candidate "
    "(and the agreed comparator, if required), the app may freeze it and run Confirmation. "
    "Any later independent final evaluation requires a separate explicit post-Confirmation role choice "
    "and the app's gates. report_dev_results ends with a development-only report instead."
)


def declarative_dev_schema() -> dict:
    """A separate, closed tool schema. Never offer Python or promotion in this mode."""
    fields = {
        "action": {"type": "string", "enum": list(_DEV_ACTIONS),
                   "description": "Measure one exact experiment, report the observed DEV results, or hold for missing inputs."},
        "experiment": {"type": ["string", "null"], "description": (
            "Only for screen_candidate or submit_candidate. A JSON object encoded as a string: "
            "estimator_id, objective, feature_cols (nonempty approved names), params (explicit numeric map, "
            "or {} to request the factory constants). Optional task and target_col assert the existing contract. "
            "For measure_baseline, encode exactly {\"rule_id\": \"<advertised reference ID>\"} instead. "
            "No code, transformations, batches, parent candidates or unlisted parameters."
        )},
        "reason": {"type": ["string", "null"], "maxLength": 500,
                   "description": "Required for report_dev_results or needs_enrichment; optional experiment rationale."},
        "recommended_bundle_id": {"type": ["string", "null"], "pattern": r"^decl-[0-9a-f]{24}$",
                                  "description": "Optional only for report_dev_results, exact measured experiment ID. Never promotion."},
        "missing_signals": {"type": ["array", "null"], "minItems": 1, "maxItems": 16,
                            "items": {"type": "string", "minLength": 1, "maxLength": 200},
                            "description": "Only needs_enrichment: explain what is missing; no collection or external call."},
    }
    return {"type": "object", "additionalProperties": False, "required": list(fields), "properties": fields}


TRANSFORMED_SEARCH_SCHEMA = "DeclarativeTransformedAssessmentSearchTurn"


def assessment_search_schema_name(feature_transform_version=None):
    return "DeclarativeAssessmentSearchTurn" if checked_version(feature_transform_version) is None else TRANSFORMED_SEARCH_SCHEMA


def declarative_assessment_search_schema(*, feature_transform_version=None) -> dict:
    """Prospective-only Search action; the normal DEV wire is unchanged."""
    schema = declarative_dev_schema()
    schema["properties"]["action"]["enum"].append(ASSESSMENT_SEARCH_FINISH_ACTION)
    schema["properties"]["action"]["description"] += (
        " For either a prospective fixture or a prospective app-owned assessment, "
        + ASSESSMENT_SEARCH_FINISH_GUIDANCE
    )
    schema["properties"]["reason"]["description"] += " Required for finish_search_for_assessment."
    if assessment_search_schema_name(feature_transform_version) == TRANSFORMED_SEARCH_SCHEMA:
        field = schema["properties"]["experiment"]
        field["description"] = field["description"].replace(
            "No code, transformations, batches, parent candidates or unlisted parameters.",
            "Model experiments also require preprocessing with version static-feature-transform.v1 and a features "
            "map specifying an explicit policy for every selected feature. Use only the policy fields and choices "
            "advertised in tool_capabilities. Baselines remain rule-only. No code or unlisted transformations.")
    return schema


def decode_declarative_assessment_search_turn(raw: dict, *, execution_contract_id: str | None = None,
                                              feature_transform_version=None, column_types=None) -> dict:
    assessment_search_schema_name(feature_transform_version)
    if isinstance(raw, dict) and raw.get("action") == "finish_search_for_assessment":
        if (set(raw) != set(declarative_assessment_search_schema()["required"])
                or raw.get("experiment") is not None or raw.get("recommended_bundle_id") is not None
                or raw.get("missing_signals") is not None or type(raw.get("reason")) is not str
                or not 0 < len(raw["reason"].strip()) <= 500 or len(raw["reason"]) > 500):
            raise ValueError("Finish Search only; no model selection or evaluation authority here.")
        return dict(raw)
    return _decode_declarative_turn(raw, execution_contract_id=execution_contract_id,
                                    feature_transform_version=feature_transform_version, column_types=column_types)


def decode_declarative_dev_turn(raw: dict, *, execution_contract_id: str | None = None) -> dict:
    """Decode one narrow experiment or report request; no arbitrary candidate code."""
    return _decode_declarative_turn(raw, execution_contract_id=execution_contract_id)


def _decode_declarative_turn(raw, *, execution_contract_id, feature_transform_version=None, column_types=None):
    fields = declarative_dev_schema()["properties"]
    if type(raw) is not dict or set(raw) - (set(fields) | {"execution_contract_id"}):
        raise ValueError("Unsupported declarative DEV response fields.")
    if "execution_contract_id" in raw and (
        execution_contract_id is None or raw["execution_contract_id"] != execution_contract_id
    ):
        raise ValueError("Execution contract mismatch.")
    action, experiment, reason, recommendation, missing = (raw.get(k) for k in fields)
    if action not in _DEV_ACTIONS:
        raise ValueError("Unsupported declarative DEV action.")
    if reason is not None and (type(reason) is not str or not reason.strip() or len(reason) > 500):
        raise ValueError("Invalid declarative DEV reason.")
    if action in _SUBMISSION_ACTIONS:
        if recommendation is not None or missing is not None:
            raise ValueError("A measurement requests exactly one experiment.")
        if isinstance(experiment, str):
            experiment = _llm_json.loads(experiment)
        extra = {"preprocessing"} if feature_transform_version is not None else set()
        if (type(experiment) is not dict or set(experiment) - (_DEV_EXPERIMENT_KEYS | extra)
                or not (_DEV_EXPERIMENT_REQUIRED | extra) <= set(experiment)
                or type(experiment["params"]) is not dict
                or any(type(value) not in (int, float) for value in experiment["params"].values())):
            raise ValueError("Choose an explicit declarative experiment with numeric parameters.")
        spec = PipelineSpec.model_validate(experiment)
        from ..declarative_dev import training_objectives
        # The wire may omit task, but cannot omit the loss. The executor
        # checks the actual registered task before any training.
        tasks = (spec.task,) if spec.task is not None else ("regression", "binary", "multiclass")
        if (not any(spec.objective in training_objectives(task, spec.estimator_id) for task in tasks)
                or not spec.feature_cols
                or any(not name.strip() for name in spec.feature_cols)):
            raise ValueError("Unsupported declarative DEV experiment.")
        if feature_transform_version is not None:
            from ..declarative_feature_transform import validate_preprocessing
            validate_preprocessing(experiment["preprocessing"], spec.feature_cols, column_types)
    elif action == "measure_baseline":
        if recommendation is not None or missing is not None:
            raise ValueError("A comparison measurement requests exactly one rule.")
        if isinstance(experiment, str):
            experiment = _llm_json.loads(experiment)
        from ..declarative_dev import baseline_rule_ids
        if (type(experiment) is not dict or set(experiment) != {"rule_id"}
                or type(experiment["rule_id"]) is not str
                or experiment["rule_id"] not in {*baseline_rule_ids("regression"), *baseline_rule_ids("multiclass")}):
            raise ValueError("Select one exact supported DEV comparison rule ID.")
    elif experiment is not None or reason is None:
        raise ValueError("A report or hold must not request a model experiment.")
    elif action == "report_dev_results":
        if missing is not None or (recommendation is not None and (
            type(recommendation) is not str or not _DEV_ID.fullmatch(recommendation)
        )):
            raise ValueError("Only an exact DEV experiment ID may be recommended.")
    elif (recommendation is not None or type(missing) is not list or not 1 <= len(missing) <= 16
          or any(type(value) is not str or not value.strip() or len(value) > 200 for value in missing)):
        raise ValueError("A hold needs explicit missing signals.")
    return dict(action=action, experiment=experiment, reason=reason, recommended_bundle_id=recommendation,
                missing_signals=missing)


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
