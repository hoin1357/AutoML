"""Closed wire description of the exact declarative static estimator/loss combinations.

Only the research role selects an experiment. Scoring metrics and Confirmation
criteria are not inputs to these capability and schema builders.
"""
from . import declarative_dev as dev
from .declarative_feature_transform import TRANSFORM_VERSION

ESTIMATORS = ("linear_regularized", "hist_gbdt")


def loss_parameter_limits(task):
    return {
        eid: {loss: {
            key: {"kind": "integer" if kinds == (int,) else "number", "min": lo, "max": hi}
            for key, (kinds, lo, hi) in dev.parameter_limits(task, eid, loss).items()
        } for loss in dev.training_objectives(task, eid)}
        for eid in ESTIMATORS
    }


def _obj(properties):
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


def experiment_schema(task, *, numeric_only=False):
    """One branch per loss, including its own parameter names/types/bounds."""
    missing = {"type": "array", "items": {"type": "string"}, "uniqueItems": True, "maxItems": 16}
    numeric = _obj(dict(kind={"const": "numeric"}, missing_tokens=missing, impute={"enum": ["reject","median","constant"]},
                        constant={"type": ["number","null"]}))
    cat = _obj(dict(kind={"const": "one_hot"}, missing_tokens=missing, missing={"enum": ["reject","bucket"]},
                    unknown={"enum": ["reject","all_zero"]}))
    policy = numeric if numeric_only else {"oneOf": [numeric,cat]}
    preprocessing = _obj(dict(version={"const": TRANSFORM_VERSION}, features={"type": "object", "additionalProperties": policy}))
    options = []
    for eid, objectives in loss_parameter_limits(task).items():
        for loss, limits in objectives.items():
            params = {k: {"type": v["kind"], "minimum": v["min"], "maximum": v["max"]} for k,v in limits.items()}
            options.append(_obj(dict(estimator_id={"const": eid}, objective={"const": loss},
                feature_cols={"type": "array", "minItems": 1, "maxItems": dev.MAX_FEATURES, "uniqueItems": True,
                              "items": {"type": "string"}},
                params={"type": "object", "properties": params, "additionalProperties": False}, preprocessing=preprocessing)))
    return {"oneOf": options}
