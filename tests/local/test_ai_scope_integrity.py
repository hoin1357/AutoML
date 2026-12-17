"""The role chooses the next step; the app enforces wire and scope integrity."""

import json
import pickle
from types import SimpleNamespace

import pandas as pd
import pytest

from harness import _llm_json
from harness.model_lab import prediction
from harness.model_lab.orchestration.schema import decode_candidate_turn
from harness.model_lab.split_designer import decode_split_plan
from harness.reporting.customer_report import DecisionOverview
from harness.service_ontology.prediction_review import (
    _matches_interval, automatic_forecast, review_prediction, reviewed_run,
)
from test_ontology_search_eda import RecordingTransport
from test_split_designer import chronological_plan, wire


pytestmark = pytest.mark.local_contract


@pytest.mark.parametrize("bad", [r'{"k":1,"\u006b":2}', "NaN", "-Infinity", "Infinity", "1e9999",
                                 "[" * 2000 + "]" * 2000])
def test_invalid_json_never_reaches_nested_experiment_or_split(bad):
    raw = '{"confidential":' + bad + '}'
    with pytest.raises(_llm_json.InvalidResponseJSON, match=r"^Invalid response JSON\.$"):
        _llm_json.loads(raw)
    for proposal in ({"experiment": raw}, {"compose": {"params": raw}}, {"compose": {"param_grid": [raw]}}):
        with pytest.raises(_llm_json.InvalidResponseJSON):
            decode_candidate_turn(proposal)
    for field in ("temporal_rule_baselines", "objective_spec"):
        with pytest.raises(_llm_json.InvalidResponseJSON):
            decode_split_plan({**wire(chronological_plan()), field: raw})
    assert _llm_json.loads('{"k":["NaN",1e3]}') == {"k": ["NaN", 1000.]}


@pytest.mark.parametrize(("lead", "cadence", "allowed"), [
    ("다음 날", "D", True), ("내일", "D", True), ("2일 후", "2D", True), ("7일 뒤", "W-THU", True),
    ("1 week ahead", "W-SUN", True), ("다음 달", "MS", True), ("1개월 후", "ME", True),
    ("2개월 후", "2 calendar months", True), ("다음 분기", "QS-JAN", True), ("12개월 후", "YE-DEC", True),
    ("1일 후", "B", False), ("30일 후", "MS", False), ("7일간", "W-SUN", False),
    ("2일 후", "D", False), ("4일 후", "2D", False), ("내일 또는 다음 주", "D", False),
    ("", "D", False), (None, "D", False), ("내일", None, False), ("2026년 1월", "MS", False),
])
def test_only_one_confirmed_calendar_lead_is_automatic(lead, cadence, allowed):
    assert _matches_interval(lead, cadence) is allowed


def test_legacy_or_non_daily_shortcut_cannot_relabel_the_forecast():
    review = {"daily_inputs": {"x": "constant"}, "mode": "next_day", "interval": "D"}
    assert not automatic_forecast(review)
    assert automatic_forecast(dict(review, prediction_horizon="내일"))
    assert not automatic_forecast(dict(review, prediction_horizon="7일 후", interval="W-MON"))


@pytest.mark.parametrize(("frozen_lead", "changed", "allowed"), [
    ("1일 후", {}, True), ("4일 후", {}, False), ("4일 후", {"prediction_horizon": "1일 후"}, False),
    ("1일 후", {"target": "다른 목표"}, False), ("1일 후", {"decision_time": "오후"}, False),
])
def test_role_can_choose_a_safe_alternative_before_any_template_is_issued(tmp_path, monkeypatch,
                                                                         frozen_lead, changed, allowed):
    terms = {"prediction_target": "수요", "prediction_horizon": frozen_lead, "decision_time": "오전"}
    package = tmp_path / "04_package/design_package.json"
    package.parent.mkdir()
    package.write_text(json.dumps({"decision_terms": terms}), encoding="utf-8")
    recipe = SimpleNamespace(chronological=True, contract_id="test", target_col="demand", origin_col="date",
                             group_col=None, task="regression", history_policy="rolling_observed",
                             feature_cols=["weekday"], row_id_col=None, target_maturity_days=0,
                             cohort_on_col=None, available_on_col=None, feature_available_on=None)
    dates = pd.date_range("2024-01-01", periods=10)
    history = pd.DataFrame({"date": dates, "weekday": dates.weekday, "demand": [7192336] * 10})
    run = SimpleNamespace(recipe=recipe, manifest_sha256="abc", read=lambda _: pickle.dumps(history))
    monkeypatch.setattr(prediction, "_approved_run", lambda *_: run)
    monkeypatch.setattr(prediction, "prediction_columns", lambda *_: ["date", "weekday"])
    overview = DecisionOverview(target="수요", prediction_horizon=frozen_lead, decision_time="오전",
                                objective_explanation="목표").model_copy(update=changed)
    report = SimpleNamespace(recommendation_code="pending_operations", pre_holdout_recommendation="deploy_rule",
                             deployment_conditions=["운영 전 확인 필요"], holdout_scored=True,
                             decision_overview=overview, prediction_template=None)
    summary = dict(status="pending_operations", deployment_conditions=report.deployment_conditions,
                   pre_holdout_recommendation="deploy_rule", llm_usage={"total": {"unknown_usage_calls": 0}},
                   holdout=dict(status="OFFICIAL_HOLDOUT_SCORED", deployment_recommendation="deploy_rule",
                                official_gate_results={"primary_metric_available": True}))
    service = RecordingTransport([{"mode": mode, "reason": "예측할 시점의 입력을 확인하세요."}
                                  for mode in ("next_period", "new_rows")])
    service.live = True
    args = service, tmp_path, summary, report, tmp_path
    status = review_prediction(*args)
    context = service.contexts[0]
    modes = json.loads(context.schema_json)["properties"]["mode"]["enum"]
    assert ("next_period" in modes) is allowed and ("next_day" in modes) is allowed
    assert "new_rows" in modes and "needs_data" in modes
    assert json.loads(context.messages[1][1])["automatic_period_allowed"] is allowed
    assert "7192336" not in context.messages[1][1]
    if allowed:
        assert status == "completed"
        assert automatic_forecast(summary["prediction_review"])
        assert reviewed_run(tmp_path, summary) is run
        summary["prediction_review"]["prediction_horizon"] = "4일 후"
        with pytest.raises(ValueError, match="reviewed scope"):
            reviewed_run(tmp_path, summary)
    else:
        assert status == "invalid" and "prediction_review" not in summary
        assert not (tmp_path / "input_template.csv").exists()
        assert review_prediction(*args) == "completed"
        assert summary["prediction_review"]["mode"] == "new_rows"
        assert not automatic_forecast(summary["prediction_review"])
