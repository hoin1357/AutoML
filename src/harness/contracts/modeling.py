"""Shared prediction and final-fit contracts for all supervised tasks."""

from math import isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TaskType = Literal["regression", "binary", "multiclass", "ranking"]
FinalFitScope = Literal["search_only", "development_excluding_confirmation", "full_development_before_holdout"]
ClassLabel = str | bool | int | float


class ObjectiveSpec(BaseModel):
    """The metric and its registered parameters used for model selection."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    metric_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    params: dict[str, int | float] = Field(default_factory=dict)


class PredictionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task: TaskType
    output_kind: Literal["value", "probability", "probabilities", "score"]
    classes: list[ClassLabel] | None = None
    capacity: int | None = Field(default=None, ge=1)
    primary_metric: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_prediction(self):
        kinds = {"regression": "value", "binary": "probability",
                 "multiclass": "probabilities", "ranking": "score"}
        if self.output_kind != kinds[self.task]:
            raise ValueError("output_kind must match task.")
        if self.classes is not None:
            count = len(self.classes)
            if (any(isinstance(label, str) and not label or isinstance(label, float) and not isfinite(label)
                    for label in self.classes)
                    or len({isinstance(label, str) for label in self.classes}) > 1
                    or len(set(self.classes)) != count
                    or self.task not in {"binary", "multiclass"}
                    or self.task == "binary" and count != 2
                    or self.task == "multiclass" and count < 3):
                raise ValueError("classes require two binary or at least three multiclass finite labels of one kind.")
        return self
