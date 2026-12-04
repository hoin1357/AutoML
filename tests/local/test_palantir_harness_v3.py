"""Decision-grain onboarding, enrichment, forward evaluation, and advisory feedback together."""

import csv
from copy import deepcopy
from datetime import date, timedelta
import json
from pathlib import Path
import random

import pytest

from harness.broker import (
    AutoMessageBroker,
    BrokerError,
    PromptRelease,
    RoleArtifact,
    RoleScope,
    ScriptedTransport,
    build_data_capability_summary,
    provider_schema,
)
from harness.model_lab import model_design, onboard, onboard_agent

ROOT = Path(__file__).resolve().parents[2]
FIRST = date(2024, 1, 1)


def day(index):
    return (FIRST + timedelta(days=index)).isoformat()


def csv_file(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def payload(path):
    return json.loads(path.read_bytes())


def sources(tmp_path, *, direct_rule=False):
    events, releases = [], []
    rng = random.Random(492)
    for i in range(80):
        scheduled_site, weather_site = rng.randrange(2), rng.randrange(2)
        schedule_weight = rng.choice((0.08, 0.46))
        for site in range(2):
            scheduled = 0.5 + (schedule_weight if site == scheduled_site else -schedule_weight)
            outlook = 0.5 + (0.28 if site == weather_site else -0.28)
            # Two independently available signals. In A they can disagree; their relative strength matters.
            marked = int(scheduled + outlook > 1)
            if direct_rule:
                # A different service for C: a registered yes/no indicator fully determines the action.
                marked = int(site == weather_site)
                outlook = float(marked)
            for ticket in range(2):
                events.append(
                    dict(
                        ticket=f"{i}-{site}-{ticket}",
                        site=str(site),
                        day=day(i),
                        closed=day(i - 1),
                        due=day(i + 1),
                        work=2 + 10 * marked,
                        ordinary=scheduled,
                    )
                )
            releases.append(dict(site=str(site), effective=day(i), issued=day(i - 1), forecast=outlook))
            # Later revisions deliberately reverse the signal; they must not enter the morning row.
            releases.append(dict(site=str(site), effective=day(i), issued=day(i + 1), forecast=1 - outlook))
    paths = {"events": tmp_path / "events.csv", "weather": tmp_path / "weather.csv"}
    csv_file(paths["events"], events)
    csv_file(paths["weather"], releases)
    return paths, events, releases


def meaning(clock):
    return {
        "meaning": "Reviewed physical field",
        "availability": clock,
        "availability_basis": "Source edition and clock documented.",
    }


def recipe():
    internal = [
        "ordinary",
        "lag_work",
        "window_avg",
        "weekday",
        "month",
        "dow",
        "weekend",
        "month_day",
        "window_sum",
        "window_max",
        "window_std",
        "zero_rate",
    ]
    temporal = [dict(column="lag_work", operation="lag", source="work", lag=1, fill_value=0)]
    for name, op in (
        ("window_avg", "rolling_mean"),
        ("window_sum", "rolling_sum"),
        ("window_max", "rolling_max"),
        ("window_std", "rolling_std"),
        ("zero_rate", "rolling_zero_rate"),
        ("weekday", "same_weekday_mean"),
    ):
        temporal.append(dict(column=name, operation=op, source="work", window=4, fill_value=0))
    temporal.extend(
        dict(column=k, operation=v, calendar_from="target_on" if k == "month" else "origin")
        for k, v in (
            ("month", "calendar_month"),
            ("dow", "calendar_dow"),
            ("weekend", "calendar_is_weekend"),
            ("month_day", "calendar_day_of_month"),
        )
    )
    obs = {
        k: meaning("static" if k in {"site", "ticket"} else "known_in_advance")
        for k in ("site", "ticket", "day", "closed", "due", "ordinary")
    }
    obs["work"] = meaning("after_outcome")
    return {
        "service_id": "generic",
        "service_name": "Operations",
        "scope": "Decide which locations to review for the next shift.",
        "task_id": "peak",
        "task": "binary",
        "observation_table": "events",
        "identity": ["ticket"],
        "origin": "day",
        "available_on": "closed",
        "target_on": "due",
        "target": "work",
        "sources": {
            "events": {"grain": "event", "source_url": "urn:test:events", "columns": obs},
            "weather": {
                "grain": "edition per location and date",
                "source_url": "urn:test:forecast",
                "license": "CC0-1.0",
                "columns": {
                    "site": meaning("static"),
                    "effective": meaning("known_in_advance"),
                    "issued": meaning("known_in_advance"),
                    "forecast": meaning("after_close"),
                },
            },
        },
        "grain_aggregation": {
            "group_by": ["site"],
            "date_column": "day",
            "aggregations": {"work": "sum", "ordinary": "mean"},
        },
        "asof_joins": [
            {
                "table_id": "weather",
                "left_on": ["site", "day"],
                "right_on": ["site", "effective"],
                "availability_column": "issued",
            }
        ],
        "features": [
            {"column": k, "meaning": k, "inputs": [{"table_id": t, "column": k}]}
            for k, t in (("ordinary", "events"), ("forecast", "weather"))
        ],
        "temporal_features": temporal,
        "target_transform": {"mode": "threshold_exceeded", "train_quantile": 0.5},
        "feature_groups": {"internal": internal, "external": ["forecast"]},
        "rule_baselines": ["ordinary", "forecast"],
        "decision_policy": {"threshold": None, "miss_cost": 4.0, "false_alarm_cost": 1.0},
        "folds": [
            {
                "fold_id": f"f{i}",
                "train_end": day(start - 1),
                "validation_start": day(start),
                "validation_end": day(start + 13),
            }
            for i, start in enumerate((36, 50))
        ],
        "holdout_start": day(68),
        "gate": {"mean": 0.12, "worst": 0.23, "min_gain": 0.045},
        "families": ["logistic", "random_forest"],
        "trials": 2,
    }


def test_operational_signals_keys_and_enrichment_only_from_visible_schema():
    # Same published canonical column names, including on checkouts without the archived local dataset.
    measures = [
        name + unit
        for name in ("production", "distributor_order", "factory_issue", "distributor_dispatch")
        for unit in ("_tonnes", "_units")
    ]
    source = {"tables": [{"table_id": "ledger", "columns": ["day", "product_code", *measures]}]}
    summary = build_data_capability_summary(source)
    for category in ("production", "factory_issue", "dispatch", "delivery"):
        assert summary["signals"][category]["status"] == "observed_column"
        assert not summary["signals"][category]["known_in_advance"]
    assert {"date", "item"} <= {k["dimension"] for k in summary["joinable_keys"]}
    assert "calendar" in {v["category"] for v in summary["enrichment_opportunities"]}
    assert any(["date"] in v["rollup_candidates"] for v in summary["supported_grains"])
    assert build_data_capability_summary(summary) == summary
    enriched = build_data_capability_summary(
        {"columns": ["date", "city", "category", "store_id", "session_id", "returns"]}
    )
    assert {"weather_forecast", "traffic_mobility", "category_price_index"} <= {
        op["category"] for op in enriched["enrichment_opportunities"]
    }
    assert all(
        enriched["signals"][k]["status"] == "observed_column" for k in ("returns", "customer_behavior")
    )


def test_rollup_through_auxiliary_keys_is_a_candidate_until_mapping_is_verified():
    profile = {"tables": [
        {"table_id": "observations", "columns": ["business_date", "site_id", "quantity"]},
        {"table_id": "locations", "columns": ["site_id", "city_code"]},
        {"table_id": "different_keys", "columns": ["branch_id", "category_id"]},
    ]}
    summary = build_data_capability_summary(profile)
    grain = next(g for g in summary["supported_grains"] if g["table_id"] == "observations")
    assert "region" not in grain["observed_dimensions"] and ["region", "date"] in grain["rollup_candidates"]
    assert ["category", "date"] not in grain["rollup_candidates"]
    weather = next(v for v in summary["enrichment_opportunities"] if v["category"] == "weather_forecast")
    assert weather["status"] == "candidate_via_lookup" and weather["via"]["lookup_table"] == "locations"
    assert build_data_capability_summary(summary) == summary


@pytest.mark.parametrize("track", ["rule_first", "blocked_needs_data"])
def test_no_go_broker_roundtrip_and_invalid_advice(track):
    release = PromptRelease.load(ROOT / "prompts")
    assert release.version == "2.4.0" and "실시간" in release.for_role("consultation").instruction
    assert provider_schema("consultation") == payload(ROOT / "schemas/llm/ConsultationStep.schema.json")
    scope = RoleScope("case", "ep", "consultation", "CONSULTING")
    transcript = [dict(role="customer", turn_id="u1", text="오늘 어디에 사람을 보내야 할까요?")]

    def inputs():
        return tuple(
            RoleArtifact.freeze(name, kind, "case", "ep", frozenset({"consultation"}), value)
            for name, kind, value in [
                ("log", "transcript", {"turns": transcript}),
                ("meta", "data_profile", {"columns": ["date", "site_id"]}),
            ]
        )

    fields = {
        "source_turn_ids": ["u1"],
        "questions": ["먼저 현황을 확인해도 될까요?"],
        "customer_brief": None,
        "ready_for_ontology": None,
        "ready_for_training": None,
        "open_questions": [],
        "recommended_track": track,
        "infeasible_requests": ["실시간 대기 상태와 최초 수신 시각이 없다."],
        "proposed_direction": "담당자가 현재 상태를 확인한다.",
        "required_additional_data": ["원점 당시 상태 원장과 수신 시각"],
        "data_evidence_ids": ["meta"],
        "proposed_grain": "현장별 근무일",
        "enrichment_suggestions": ["지역별 공개 달력의 발행 시각 확인"],
    }
    step = {"action": "propose_scope_adjustment", "payload": fields}
    state = {"case_id": "case", "episode_id": "ep", "workflow_state": "CONSULTING"}
    empty = AutoMessageBroker(release, ScriptedTransport([step | {"payload": fields | {"enrichment_suggestions": []}}]))
    assert empty.dispatch(scope, state, inputs()).envelope["payload"]["enrichment_suggestions"] == []
    for change in (
        {"proposed_grain": " "},
        {"enrichment_suggestions": ["x", " X "]},
        {"enrichment_suggestions": [""]},
    ):
        bad = AutoMessageBroker(release, ScriptedTransport([{**step, "payload": fields | change}]))
        with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID"):
            bad.dispatch(scope, state, inputs())
    final = {
        "action": "submit_consultation_handoff",
        "payload": fields
        | {
            "questions": None,
            "source_turn_ids": ["u2"],
            "customer_brief": "현황 대조 후 담당자가 결정",
            "ready_for_ontology": False,
            "ready_for_training": False,
        },
    }
    broker = AutoMessageBroker(release, ScriptedTransport([step, final]))
    assert (
        broker.dispatch(scope, state, inputs()).envelope["payload"]["proposed_grain"]
        == fields["proposed_grain"]
    )
    transcript.extend(
        [
            dict(role="consultation", turn_id="q1", text=fields["proposed_direction"]),
            dict(role="customer", turn_id="u2", text="네, 현황부터 확인할게요."),
        ]
    )
    assert (
        broker.dispatch(scope, state | {"last_turn_id": "u2"}, inputs()).envelope["payload"][
            "recommended_track"
        ]
        == track
    )


@pytest.mark.parametrize(
    "fault",
    [
        "future_vintage",
        "missing_clock",
        "future_lag",
        "false_label_clock",
        "future_rollup",
        "unknown_target_date",
        "duplicate_publication",
        "duplicate_event",
    ],
)
def test_b_reject_leakage_before_materializing(tmp_path, fault):
    paths, events, forecasts = sources(tmp_path)
    spec = recipe()
    if fault == "future_vintage":
        forecasts[0]["issued"] = day(3)
        csv_file(paths["weather"], forecasts)
    elif fault == "missing_clock":
        spec["asof_joins"][0].pop("availability_column")
    elif fault == "future_lag":
        spec["temporal_features"][0]["lag"] = -1
    elif fault == "false_label_clock":
        spec["temporal_features"][0]["clock"] = "available_on"
    elif fault == "future_rollup":
        events[0]["closed"] = day(2)
        csv_file(paths["events"], events)
    elif fault == "duplicate_publication":
        csv_file(paths["weather"], [*forecasts, forecasts[0]])
    elif fault == "duplicate_event":
        csv_file(paths["events"], [*events, events[0]])
    else:
        spec["sources"]["events"]["columns"]["due"]["availability"] = "after_outcome"
    with pytest.raises(ValueError):
        onboard.onboard(paths, spec, tmp_path / "unsafe")
    assert not (tmp_path / "unsafe").exists()


def test_b_future_outcomes_cannot_change_early_features_or_fitted_quantile(tmp_path):
    paths, events, _ = sources(tmp_path)
    config = recipe()
    first = onboard.onboard(paths, config, tmp_path / "first")
    for record in events:
        if record["due"] > day(35):
            record["work"] = 99999
    csv_file(paths["events"], events)
    second = onboard.onboard(paths, config, tmp_path / "second")
    assert first["target_transform"] == second["target_transform"]

    def inputs(folder):
        with (folder / "development.csv").open() as stream:
            return [
                {k: v for k, v in r.items() if k != "target"}
                for r in csv.DictReader(stream)
                if r["origin"] <= day(36)
            ]

    assert inputs(tmp_path / "first") == inputs(tmp_path / "second")


@pytest.mark.parametrize("minutes, allowed", [(0, True), (1, False)])
def test_same_business_day_requires_actual_release_by_decision(tmp_path, minutes, allowed):
    paths, events, forecasts = sources(tmp_path)
    for event in events:
        event["meeting"] = event["day"] + "T09:00:00+09:00"
    for row in forecasts:
        if row["issued"] < row["effective"]:
            row["issued"] = row["effective"] + f"T00:{minutes:02}:00Z"
        else:
            row["issued"] += "T00:00:00Z"
    csv_file(paths["events"], events)
    csv_file(paths["weather"], forecasts)
    config = recipe()
    config["sources"]["events"]["columns"]["meeting"] = meaning("known_in_advance")
    config["sources"]["weather"]["columns"]["forecast"] = meaning("at_event")
    config["asof_joins"][0]["origin_time_column"] = "meeting"
    if allowed:
        assert onboard.onboard(paths, config, tmp_path / "ready")["development_rows"] == 134
        for event in events:
            event["closed"] = event["day"]
        csv_file(paths["events"], events)
        config["sources"]["events"]["columns"]["ordinary"] = meaning("after_close")
        with pytest.raises(ValueError, match="same-day close"):
            onboard.onboard(paths, config, tmp_path / "unresolved")
    else:
        with pytest.raises(ValueError, match="after origin"):
            onboard.onboard(paths, config, tmp_path / "late")
    del config["asof_joins"][0]["origin_time_column"]
    with pytest.raises(ValueError, match="precision"):
        onboard.onboard(paths, config, tmp_path / "unclocked")


def test_declared_advance_calendar_and_independent_grain_date(tmp_path):
    paths, events, editions = sources(tmp_path)
    for event in events:
        event["accounting_day"] = event["day"]
    csv_file(paths["events"], events)
    csv_file(paths["weather"], [row for row in editions if row["issued"] < row["effective"]])
    config = recipe()
    config["grain_aggregation"]["date_column"] = "accounting_day"
    config["grain_aggregation"]["aggregations"]["ordinary"] = "count"
    config["rule_baselines"] = ["forecast"]  # The counted measure is no longer a probability rule.
    config["sources"]["events"]["columns"]["accounting_day"] = meaning("known_in_advance")
    config["target_transform"] = {"mode": "threshold_exceeded", "threshold": 14}
    link = config["asof_joins"][0]
    del link["availability_column"]
    link["known_in_advance"] = True
    with pytest.raises(ValueError, match="prior availability"):
        onboard.onboard(paths, config, tmp_path / "no-proof")
    config["sources"]["weather"]["columns"]["forecast"] = meaning("known_in_advance")
    folder = tmp_path / "approved"
    assert onboard.onboard(paths, config, folder)["target_transform"] == {"mode": "fixed", "threshold": 14}
    with (folder / "development.csv").open() as stream:
        assert {float(row["ordinary"]) for row in csv.DictReader(stream)} == {2}
    config["sources"]["events"]["columns"]["site"] = meaning("after_outcome")
    config["identity"] = ["ticket", "site"]
    with pytest.raises(ValueError, match="Grain keys"):
        onboard.onboard(paths, config, tmp_path / "late-dimension")


def test_ranking_empty_origins():
    from harness.model_lab import decisions

    scores = decisions.ranking_metrics(
        [[0, 1, 2], [3]], [{"target": 0}, {"target": 0}, {"target": 0}, {"target": 4}], 2
    )
    assert scores == {"zero_outcome_origins": 1, "false_alerts_on_zero_origins": 2}


def test_threshold_learned_from_training_population():
    from harness.model_lab import decisions

    labels = [{"target": 0}, {"target": 0}, {"target": 1}, {"target": 1}]
    scores = [0.1, 0.8, 0.3, 0.9]
    assert (
        decisions.threshold(labels, scores, {"threshold": None, "miss_cost": 4, "false_alarm_cost": 1}) == 0.3
    )
    assert (
        decisions.threshold(labels, scores, {"threshold": None, "miss_cost": 1, "false_alarm_cost": 4}) == 0.9
    )
