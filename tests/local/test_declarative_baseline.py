"""Actual target-only frozen Search rule replay, wholly invented data."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from harness._artifact_io import json_bytes
from harness.model_lab import declarative_baseline as baseline
from harness.model_lab._referee_data import prepare_frame
from harness.model_lab._referee_metrics import fit_baselines, predict_baselines
from test_declarative_frozen import _case


def _sha(raw): return sha256(raw).hexdigest()
_DECISION = _sha(b"invented trusted host selected exact rule")


@pytest.mark.parametrize("task,rule", [("regression","constant_mean"), ("regression","constant_median"),
    ("binary","majority_class"), ("binary","class_prior"), ("multiclass","majority_class"),
    ("multiclass","class_prior")])
def test_matches_stock_selected_target_only_rule_on_exact_search_bytes(task, rule, monkeypatch):
    _, training, recipe_json, binding, recipe, _, classes, _ = _case(task=task)
    frame = prepare_frame(training, recipe)
    expected = predict_baselines(fit_baselines(task, frame[["target"]], "target", classes=classes),
                                 pd.DataFrame(index=range(19)))[rule]
    observed = []
    stock_fit = baseline.fit_baselines
    def target_only(task, frame, target, **kwargs):
        assert list(frame.columns) == [target] and target == "target" and len(frame) == 144
        observed.append(True)
        return stock_fit(task, frame, target, **kwargs)
    monkeypatch.setattr(baseline, "fit_baselines", target_only)
    artifact = baseline.freeze_target_baseline(rule, _DECISION, training, recipe_json, binding)
    info = baseline.read_baseline_manifest(artifact, _sha(artifact), binding, rule, _DECISION)
    assert info["rule_id"] == rule and info["classes"] == classes and info["training_rows"] == 144
    assert "prediction" not in info and observed == [True]
    def no_fit(*a, **kw): pytest.fail("Frozen rule must not fit on evaluation rows")
    monkeypatch.setattr(baseline, "fit_baselines", no_fit)
    actual = baseline.predict_target_baseline(artifact, _sha(artifact), binding, rule, _DECISION, 19)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("bad", ["unknown-rule", "wrong-task-rule", "wrong-training", "source-binding", "wrong-recipe", "decision-pin"])
def test_only_exact_admitted_selection_and_sealed_search_training(bad, monkeypatch):
    _, training, recipe_json, binding, *_ = _case(task="regression")
    rule, decision = "constant_mean", _DECISION
    if bad == "unknown-rule": rule = "automatic_strongest"
    elif bad == "wrong-task-rule": rule = "majority_class"
    elif bad == "wrong-training": training += b"\n"
    elif bad == "source-binding": binding = replace(binding, training_sha256=binding.source_sha256)
    elif bad == "wrong-recipe": recipe_json = b'{}'
    else: decision = "not a digest"
    monkeypatch.setattr(baseline, "fit_baselines", lambda *a, **kw: pytest.fail("Must reject before fit"))
    with pytest.raises(ValueError):
        baseline.freeze_target_baseline(rule, decision, training, recipe_json, binding)


@pytest.mark.parametrize("damage", ["source", "wrong-task", "bad-vector", "wrong-class-order", "other-rule", "nonfinite", "other-decision"])
def test_artifact_rejects_noninert_or_inconsistent_state_even_with_matching_sha(damage):
    _, training, recipe_json, binding, *_ = _case(task="multiclass")
    raw = baseline.freeze_target_baseline("class_prior", _DECISION, training, recipe_json, binding)
    data = json.loads(raw)
    if damage == "source": data["source_code"] = "arbitrary source"
    elif damage == "wrong-task": data["task"] = []
    elif damage == "bad-vector": data["prediction"] = [1, 0, 0]
    elif damage == "wrong-class-order": data["classes"] = list(reversed(data["classes"]))
    elif damage == "other-rule": data["rule_id"] = "majority_class"
    elif damage == "nonfinite": data["prediction"] = [10**200, 0, 0]
    else: data["decision_sha256"] = "0" * 64
    raw = json_bytes(data)
    with pytest.raises(ValueError):
        baseline.predict_target_baseline(raw, _sha(raw), binding, "class_prior", _DECISION, 3)


def test_prediction_count_only_and_external_baseline_digest_binding():
    _, training, recipe_json, binding, *_ = _case(task="regression")
    raw = baseline.freeze_target_baseline("constant_mean", _DECISION, training, recipe_json, binding)
    for rows in (0, -1, 999999, True, b"label\n42\n"):
        with pytest.raises(ValueError):
            baseline.predict_target_baseline(raw, _sha(raw), binding, "constant_mean", _DECISION, rows)
    with pytest.raises(ValueError):
        baseline.predict_target_baseline(raw, "0" * 64, binding, "constant_mean", _DECISION, 2)
    with pytest.raises(ValueError):
        baseline.predict_target_baseline(raw, _sha(raw), binding, "constant_median", _DECISION, 2)
