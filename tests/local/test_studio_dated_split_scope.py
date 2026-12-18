"""Factual date constraints before approval, never an automatic split."""

import json

import pytest

from harness._pipeline_split_scope import dated_input_constraints, has_fixed_dated_input_conflict
from harness.broker.transport import TransportResult
from harness.studio_overview import review_tables

pytestmark = pytest.mark.local_contract


class Overview:
    live = False
    first_message = "Describe a relationship in historical observations."

    def __init__(self, profile):
        self.meta = {"profile": profile}
        self.contexts = []

    def send(self, context):
        self.contexts.append(context)
        # A test-only response demonstrates the app does not automatically choose time.
        return TransportResult("completed", json.dumps(dict(
            direction="Choose a scope before research.", question="", strategy="single",
            suggested=[1], roles=["main"], mode="static", origin="", settled="",
            group="", lag=None, id="", composite=None,
        )))


@pytest.mark.parametrize("dates", [[], ["Day"]])
def test_preview_supplies_date_limit_before_scope_without_choosing(dates):
    profile = {"filename": "observations.csv", "columns": ["Day", "Count", "Outcome"],
               "dates": dates, "ids": []}
    role = Overview(profile)
    review = review_tables(role, [profile])
    assert review["options"]["mode"] == "static"  # No replacement, even with a date available.
    assert "config" not in role.meta
    request = json.loads(role.contexts[0].messages[1][1])
    if dates:
        assert request["evaluation_constraints"] == {
            "date_shaped_columns": ["Day"],
            "active_date_values_require_split_mode": "chronological",
            "chronological_requires_known_outcome_timing": True,
        }
    else:
        assert "evaluation_constraints" not in request


def test_consultation_fact_names_are_bounded_and_locked_modes_are_explicit():
    facts = dated_input_constraints(["Day", "private/archive/labels", "Day"],
                                    registered_mode="kfold")
    assert facts == {"date_shaped_columns": ["Day"],
                     "active_date_values_require_split_mode": "chronological",
                     "chronological_requires_known_outcome_timing": True,
                     "registered_split_mode": "kfold",
                     "registered_split_cannot_change_in_current_study": True}


@pytest.mark.parametrize("mode", ["kfold", "group_kfold", "stratified_kfold"])
def test_prelocked_non_time_scope_rejects_only_an_active_observed_date(tmp_path, mode):
    src = tmp_path / "development.csv"
    raw = b"Day,Count,Outcome\n2026-01-01,1,3\n2026-01-02,2,7\n"
    src.write_bytes(raw)
    base = {"split_mode": mode, "feature_cols": ["Day", "Count"], "target_col": "Outcome"}
    assert has_fixed_dated_input_conflict(src, base, ["Day"])
    assert base == {"split_mode": mode, "feature_cols": ["Day", "Count"], "target_col": "Outcome"}
    assert not has_fixed_dated_input_conflict(src, dict(base, feature_cols=["Count"]), ["Day"])
    assert not has_fixed_dated_input_conflict(src, base, [])
    assert not has_fixed_dated_input_conflict(src, dict(base, split_mode="chronological"), ["Day"])
    assert src.read_bytes() == raw


def test_unconfirmed_date_shape_does_not_require_a_new_split(tmp_path):
    src = tmp_path / "development.csv"
    src.write_text("Choice,Outcome\nMonday,1\nTuesday,2\n", encoding="utf-8")
    assert not has_fixed_dated_input_conflict(src, {"split_mode": "kfold", "feature_cols": ["Choice"],
                                                   "target_col": "Outcome"}, ["Choice"])


def test_pipeline_reports_registered_date_conflict_before_split_role(tmp_path, monkeypatch):
    """Real setup/consultation receipt, one synthetic ontology response, and no model fit."""
    import csv

    from harness.pipeline import run_pipeline
    from test_consultation_design_binding import evidence
    from test_step5_run_pipeline import RecordingTransport, _ontology_response, _write_dataset

    source = tmp_path / "events.csv"
    _write_dataset(source, model=False)
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        names, rows = reader.fieldnames, list(reader)
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows({**row, "count": row["day"]} for row in rows)

    response = _ontology_response()
    response["payload"]["entities"][0]["properties"][0]["data_type"] = "text"
    service = RecordingTransport([response])
    output = tmp_path / "run"
    ledger = tmp_path / "fresh-ledger"
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(ledger))
    summary = run_pipeline(data=source, agreement=evidence(), output_dir=output, service_client=service,
                           config={"task": "regression", "split_mode": "kfold", "feature_cols": ["count"]},
                           dated_candidate_columns=("count",), offline=True, evaluate_holdout=False)
    assert [context.role for context in service.contexts] == ["ontology"]
    assert summary["status"] == summary["stages"]["design_splits"]["outcome"] == "evaluation_criteria_unresolved"
    assert summary["stages"]["design_splits"]["reason_code"] == "static_active_date_inputs"
    assert summary["holdout"] == {"status": "skipped", "reason": "evaluation_criteria_unresolved"}
    report = json.loads((output / "08_report/customer_report.json").read_bytes())
    assert report["recommendation_code"] == "evaluation_criteria_unresolved"
    assert not report["holdout_scored"] and not report["deployment_recommendation"]
    assert "결과 확정 시점" in " ".join(report["limitations"])
    assert not (output / "07_design_run").exists()
    assert not (output / "08_report/input_template.csv").exists()
    assert not (ledger / "preregistrations").exists() and not (ledger / "holdouts").exists()
