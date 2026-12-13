"""Strict, provider-facing candidate turns. Requests do not execute host actions."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class CandidateDTO(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class PipelineSpec(CandidateDTO):
    """Declarative ModularPipeline options; contract fields are assertions only.

    param_grid lists concrete hyperparameter trials, evaluated on an inner split.
    History clocks and input names must agree with the execution contract.
    """

    estimator_id: Literal["linear_regularized", "hist_gbdt", "lightgbm", "catboost", "xgboost"]
    task: Literal["regression", "binary", "multiclass", "ranking"] | None = None
    feature_cols: list[str] | None = Field(default=None, min_length=1)
    target_col: str | None = None
    objective: str | None = None
    target_transform: Literal["identity", "log1p", "sqrt1p", "anchor_residual", "anchor_log_ratio"] = "identity"
    postprocess: str = "none"
    params: dict[str, JsonValue] = Field(default_factory=dict)
    param_grid: list[dict[str, JsonValue]] | None = Field(default=None, min_length=1)
    preprocessing: dict[str, JsonValue] = Field(default_factory=dict)
    postprocess_params: dict[str, JsonValue] = Field(default_factory=dict)
    postprocess_steps: list[dict[str, JsonValue]] | None = None
    recency_decay: float | None = Field(default=None, gt=0, le=1)
    selection_metric: Literal["mae", "mse", "huber", "quantile", "brier", "logloss", "ndcg"] | None = None
    early_stopping_rounds: int | None = Field(default=None, ge=1)
    history_config: dict[str, JsonValue] | None = None
    anchor_col: str | None = None
    split_options: dict[str, JsonValue] = Field(default_factory=dict)


SlotName = Literal["feature_transform", "estimator_factory", "objective", "target_transform", "postprocessor"]


class SlotPatch(CandidateDTO):
    """One function, with imports inside it. No module-level side effects.

    feature_transform(frame, context) -> extra feature DataFrame
    estimator_factory(estimator_id, *, task, objective=None, seed=42, params=None)
    objective(task, estimator_id, context) -> supported training loss name
    target_transform(task, context) -> reversible target transform name
    postprocessor(prediction, postprocess_state, context) -> predictions

    Loss and target selectors preserve ModularPipeline's tuning, calibration and
    inverse-transform semantics. Arbitrary loss/transform algorithms use custom.
    """

    slot: SlotName
    source_code: str = Field(min_length=1, max_length=32768)


class PatchSubmission(CandidateDTO):
    parent_bundle_id: str = Field(min_length=1)
    parent_source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    patches: list[SlotPatch] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def unique_slots(self):
        if len({patch.slot for patch in self.patches}) != len(self.patches):
            raise ValueError("Patch slots must be unique.")
        return self


class CustomSubmission(CandidateDTO):
    reason: str = Field(min_length=1)
    source_code: str = Field(min_length=1, max_length=131072)
    required_libraries: list[str] = Field(default_factory=list)


class WorkspaceAction(CandidateDTO):
    operation: Literal["list_files", "read_file", "run_python"]
    path: str | None = Field(default=None, min_length=1)
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    code: str | None = Field(default=None, min_length=1, max_length=65536)

    @model_validator(mode="after")
    def check_operation(self):
        if self.operation == "list_files":
            valid = all(value is None for value in (self.path, self.start_line, self.end_line, self.code))
        elif self.operation == "read_file":
            valid = (self.path is not None and self.code is None
                     and (self.start_line is None or self.end_line is None or self.end_line >= self.start_line))
        else:
            valid = (self.code is not None
                     and all(value is None for value in (self.path, self.start_line, self.end_line)))
        if not valid:
            raise ValueError("Invalid workspace operation payload.")
        return self


_SUBMISSION_ACTIONS = {"submit_candidate", "screen_candidate"}
_SOURCE_OPTIONS = {"family_id", "required_libraries"}
_LEGACY_PAYLOAD_FIELDS = {"implementation_kind", "compose", "patch", "custom"}
_PUBLIC_BRANCHES = {
    "explore_workspace": {"workspace"},
    "submit_candidate": {"source_code"},
    "screen_candidate": {"source_code"},
    "inspect_candidate": {"bundle_ids"},
    "inspect_component": {"component_ids"},
    "request_library": {"package_name", "import_name", "reason", "expected_gain"},
    "needs_enrichment": {"missing_signals", "reason"},
    "stop_and_promote": {"reason", "recommended_bundle_id"},
    "deploy_rule": set(),
}
_LEGACY_BRANCHES = {
    ("submit_candidate", "compose"): {"compose"},
    ("submit_candidate", "patch"): {"patch"},
    ("submit_candidate", "custom"): {"custom"},
    ("screen_candidate", "compose"): {"compose"},
    ("screen_candidate", "patch"): {"patch"},
    ("screen_candidate", "custom"): {"custom"},
}
_PUBLIC_PAYLOAD_FIELDS = set().union(*_PUBLIC_BRANCHES.values(), _SOURCE_OPTIONS, {"experiment"})
_PAYLOAD_FIELDS = _PUBLIC_PAYLOAD_FIELDS | (_LEGACY_PAYLOAD_FIELDS - {"implementation_kind"})
SCHEMA_VERSION = "candidate-design-turn.v1"


def _optional_fields(action):
    if action in _SUBMISSION_ACTIONS:
        return _SOURCE_OPTIONS
    if action == "deploy_rule":
        return {"reason"}
    return set()


def _action_schema(schema):
    """Advertise Python and short experiments; old shapes remain valid for replay."""
    for field in _LEGACY_PAYLOAD_FIELDS:
        schema["properties"].pop(field, None)
    schema["oneOf"] = []
    branches = list(_PUBLIC_BRANCHES.items())
    branches.extend((action, {"experiment"}) for action in sorted(_SUBMISSION_ACTIONS))
    for action, required in branches:
        properties = {"action": {"const": action}}
        optional = set() if "experiment" in required else _optional_fields(action)
        disallowed = _PUBLIC_PAYLOAD_FIELDS - required - optional
        properties.update({name: {"type": "null"} for name in sorted(disallowed)})
        properties.update({name: {"not": {"type": "null"}} for name in sorted(required)})
        schema["oneOf"].append({"properties": properties, "required": sorted({"action", *required})})


class DesignAction(CandidateDTO):
    model_config = ConfigDict(json_schema_extra=_action_schema)

    action: Literal["submit_candidate", "screen_candidate", "inspect_candidate", "inspect_component",
                    "request_library", "needs_enrichment", "stop_and_promote", "explore_workspace", "deploy_rule"]
    workspace: WorkspaceAction | None = None
    source_code: str | None = Field(default=None, min_length=1, max_length=131072)
    experiment: dict[str, JsonValue] | None = Field(default=None, min_length=1)
    family_id: str | None = Field(default=None, min_length=1, max_length=128)
    required_libraries: list[str] | None = None
    implementation_kind: Literal["compose", "patch", "custom"] | None = None
    compose: PipelineSpec | None = None
    patch: PatchSubmission | None = None
    custom: CustomSubmission | None = None
    component_ids: list[str] | None = Field(default=None, min_length=1)
    bundle_ids: list[str] | None = Field(default=None, min_length=1)
    package_name: str | None = Field(default=None, min_length=1)
    import_name: str | None = Field(default=None, min_length=1)
    reason: str | None = Field(default=None, min_length=1)
    expected_gain: str | None = Field(default=None, min_length=1)
    missing_signals: list[str] | None = Field(default=None, min_length=1)
    recommended_bundle_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_action(self):
        if self.implementation_kind is None and self.action in _SUBMISSION_ACTIONS and self.experiment is not None:
            required, optional = {"experiment"}, set()
            if "experiments" in self.experiment:
                # Validate individual proposals only when their evaluation is admitted.
                items = self.experiment["experiments"]
                if (set(self.experiment) - {"shared", "experiments"}
                        or not isinstance(self.experiment.get("shared", {}), dict)
                        or not isinstance(items, list) or not items):
                    raise ValueError("Use a nonempty experiments list with an optional shared object.")
            elif "members" in self.experiment:
                members = self.experiment["members"]
                if (set(self.experiment) - {"members", "calibration", "weighting"}
                        or not isinstance(members, list) or not 1 <= len(members) <= 3
                        or not all(isinstance(item, str) and item.strip() for item in members)
                        or len(set(members)) != len(members)
                        or self.experiment.get("weighting", "equal") not in ("equal", "learned")
                        or self.experiment.get("calibration", "none") not in (
                            "none", "sigmoid", "isotonic", "temperature",
                            "linear_affine", "residual_mean", "residual_median")):
                    raise ValueError("Specify 1 to 3 distinct Search members and valid combination options.")
            elif "parent_bundle_id" in self.experiment:
                parent_id = self.experiment["parent_bundle_id"]
                if not isinstance(parent_id, str) or not parent_id.strip():
                    raise ValueError("Experiment parent_bundle_id must identify a saved candidate.")
            elif "estimator_id" not in self.experiment:
                raise ValueError("New experiments require estimator_id.")
        elif self.implementation_kind is None:
            required = _PUBLIC_BRANCHES[self.action]
            optional = _optional_fields(self.action)
        else:
            required = _LEGACY_BRANCHES.get((self.action, self.implementation_kind))
            optional = set()
        provided = {name for name in _PAYLOAD_FIELDS if getattr(self, name) is not None}
        if required is None or not required <= provided <= required | optional:
            raise ValueError("Action must contain exactly its required payload fields.")
        if self.action == "request_library":
            from .validation import validate_library_request

            validate_library_request(self.package_name, self.import_name)
        return self


class CandidateDesignTurn(DesignAction):
    schema_version: Literal["candidate-design-turn.v1"] = SCHEMA_VERSION
    execution_contract_id: str | None = Field(default=None, min_length=1)
    hypothesis: str | None = Field(default=None, min_length=1)
    target_weakness: str | None = Field(default=None, min_length=1)
    expected_gain_note: str | None = Field(default=None, min_length=1)
    research_note: str | None = Field(default=None, min_length=1, max_length=1200)
