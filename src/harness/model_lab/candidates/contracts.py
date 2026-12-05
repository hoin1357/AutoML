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


_BRANCHES = {
    ("explore_workspace", None): {"workspace"},
    ("submit_candidate", "compose"): {"compose"},
    ("submit_candidate", "patch"): {"patch"},
    ("submit_candidate", "custom"): {"custom"},
    ("screen_candidate", "compose"): {"compose"},
    ("screen_candidate", "patch"): {"patch"},
    ("screen_candidate", "custom"): {"custom"},
    ("inspect_candidate", None): {"bundle_ids"},
    ("inspect_component", None): {"component_ids"},
    ("request_library", None): {"package_name", "import_name", "reason", "expected_gain"},
    ("needs_enrichment", None): {"missing_signals", "reason"},
    ("stop_and_promote", None): {"reason", "recommended_bundle_id"},
}
_PAYLOAD_FIELDS = set().union(*_BRANCHES.values())


def _action_schema(schema):
    """Keep JSON Schema's conditional payload rules identical to Pydantic's."""
    schema["oneOf"] = []
    for (action, kind), required in _BRANCHES.items():
        properties = {"action": {"const": action}, "implementation_kind": {"const": kind}}
        properties.update({name: {"type": "null"} for name in _PAYLOAD_FIELDS - required})
        properties.update({name: {"not": {"type": "null"}} for name in required})
        schema["oneOf"].append({"properties": properties,
                                "required": sorted({"action", *required} | ({"implementation_kind"} if kind else set()))})


class DesignAction(CandidateDTO):
    model_config = ConfigDict(json_schema_extra=_action_schema)

    action: Literal["submit_candidate", "screen_candidate", "inspect_candidate", "inspect_component", "request_library", "needs_enrichment", "stop_and_promote", "explore_workspace"]
    workspace: WorkspaceAction | None = None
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
        required = _BRANCHES.get((self.action, self.implementation_kind))
        provided = {name for name in _PAYLOAD_FIELDS if getattr(self, name) is not None}
        if required is None or provided != required:
            raise ValueError("Action must contain exactly its required payload fields.")
        if self.action == "request_library":
            from .validation import validate_library_request

            validate_library_request(self.package_name, self.import_name)
        return self


class CandidateDesignTurn(DesignAction):
    schema_version: Literal["candidate-design-turn.v1"] = "candidate-design-turn.v1"
    execution_contract_id: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    target_weakness: str = Field(min_length=1)
    expected_gain_note: str = Field(min_length=1)
