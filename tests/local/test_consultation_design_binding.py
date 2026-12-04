import copy
from argparse import ArgumentParser

import pytest

from harness.contracts.common import canonical_sha256
from harness.model_lab import cli, onboard_agent
from harness.model_lab.design_agreement import (
    _clock_matches, bind_customer_decision, prepare_design_agreement, validate_broker_agreement, validate_design_package,
)
from harness.model_lab.onboard import OnboardRecipe, _lab_spec


def ref(column):
    return {"table_id": "events", "column": column}


def evidence():
    terms = dict(original_option="original count", keep_original=True, action="inspect queue",
                 decision_time="07:00 Asia/Seoul", comparison="known-count rule", capacity=3,
                 miss_cost=4.0, false_alarm_cost=1.0, grain_columns=[ref("item"), ref("day")],
                 signal_columns=[ref("count")], outcome_columns=[ref("resolved")],
                 accepted_external_tables=[], rejected_external_tables=["unverified-calendar"])
    common = dict(recommended_track="reframed_prediction", proposed_direction="Inspect the queue.",
                  proposed_grain="item and day", decision_terms=terms, adjustment_reason="added_value")
    handoff = dict(common, customer_brief="Queue review", source_turn_ids=["u2"], ready_for_training=False,
                   ready_for_ontology=True, open_questions=[])
    turns = [{"turn_id": "u1", "role": "customer", "text": "Keep the count."},
             {"turn_id": "c1", "role": "consultation", "text": "Inspect the queue. Accept these terms?"},
             {"turn_id": "u2", "role": "customer", "text": "Yes.",
              "scope_response": {"proposal_turn_id": "c1", "choice": "accept"}},
             {"turn_id": "c2", "role": "consultation", "text": "Agreed."}]
    offers = [("c1", "propose_scope_adjustment", common), ("c2", "submit_consultation_handoff", handoff)]
    calls = []
    for c, action, body in offers:
        msg = {"actor": "consultation", "action": action, "payload": copy.deepcopy(body)}
        calls.append({"envelope": msg, "envelope_sha256": canonical_sha256(msg), "consultation_turn_id": c})
    receipt = {"calls": calls, "handoff_accepted": True, "transcript_prefix_sha256": canonical_sha256(turns)}
    cols = {"item": "text", "day": "date", "known_on": "date", "done_on": "date", "count": "number", "resolved": "number"}
    profile = {"schema_version": "model-lab-source-profile.v1", "tables": [
        {"table_id": "events", "rows": 11, "sha256": "a" * 64,
         "columns": [{"name": k, "data_type": v, "nullable": False} for k, v in cols.items()]}]}
    provenance = {"source_url": "urn:dataset:events", "license": None}
    register = {"schema_version": "consultation-design-sources.v1", "source_profile_sha256": canonical_sha256(profile),
                "physical_sources": {"events": {**provenance, "external": False, "columns": list(cols),
                    "availability": "unverified", "availability_column": None, "evidence": None}},
                "tables": {"events": {**provenance, "kind": "logical_projection", "decision_time": terms["decision_time"],
                    "review_conditions": ["Receipt time still requires field verification."],
                    "roles": {"identity": ["item"], "origin": "day", "available_on": "known_on", "target_on": "done_on",
                              "inputs": ["count"], "outcomes": ["resolved"]}, "lineage": {k: [ref(k)] for k in cols}}}}
    return dict(handoff=handoff, consultation_receipt=receipt, transcript=turns, source_profile=profile, source_register=register)


def package(e):
    terms = e["handoff"]["decision_terms"]
    profile = e["source_profile"]["tables"][0]
    spec_fields = dict(service_id="team", service_name="Queue", scope="Queue review", task_id="prioritize",
                       task="binary", folds=[
                           {"fold_id": "a", "train_end": "2024-01-01", "validation_start": "2024-01-02", "validation_end": "2024-01-03"},
                           {"fold_id": "b", "train_end": "2024-01-03", "validation_start": "2024-01-04", "validation_end": "2024-01-05"}],
                       holdout_start="2024-02-01", capacity=3, baseline_feature="prior", gate={"mean": .3, "worst": .5, "min_gain": .01},
                       families=["logistic", "random_forest"], decision_policy={"miss_cost": 4.0, "false_alarm_cost": 1.0})
    cols = {"count": {"meaning": "known count", "availability": "known_in_advance"},
            "resolved": {"meaning": "later outcome", "availability": "after_outcome"}}
    recipe = {**spec_fields, "observation_table": "events", "identity": ["item"], "origin": "day",
              "available_on": "known_on", "target_on": "done_on", "target": "resolved", "sources": {
                  "events": {"grain": "item and day", "source_url": "urn:dataset:events", "columns": cols}},
              "features": [{"column": "prior", "meaning": "known count", "inputs": [ref("count")]}]}
    table = dict(table_id="events", source_url="urn:dataset:events", asset="logical", table="events", status="profiled",
                 grain="item and day", rows=profile["rows"], sha256=profile["sha256"],
                 columns=[dict(c, meaning=c["name"]) for c in profile["columns"]])
    physical = [dict(name=c["name"], data_type=c["data_type"], meaning=c["name"],
                     availability=cols.get(c["name"], {}).get("availability", "static"), sources=[ref(c["name"])])
                for c in profile["columns"]]
    ontology = {"service_id": "team", "service_name": "Queue", "scope": "Queue review", "inventory": [table],
                "entities": [
                    {"entity_id": "events", "description": "registered events", "grain": "item and day",
                     "status": "materialized", "key": ["item", "day"], "properties": physical},
                    {"entity_id": "model_input", "description": "approved inputs", "grain": "item and day",
                     "status": "materialized", "key": ["row_id"], "properties": [
                         {"name": "row_id", "data_type": "text", "meaning": "key", "availability": "static",
                          "derived_from": [{"entity_id": "events", "property": "item"}], "transformation": "stable key"},
                         {"name": "prior", "data_type": "number", "meaning": "known count", "availability": "known_in_advance",
                          "derived_from": [{"entity_id": "events", "property": "count"}], "transformation": "copy count"}]}]}
    spec = _lab_spec(OnboardRecipe.model_validate(recipe)).model_dump(mode="json")
    proposal = {k: spec[k] for k in ("task", "target", "features", "families")}
    proposal["rationale"] = "Compare with the existing count."
    blocks = [{"block_id": name, "settings": [], "input_block_ids": []} for name in proposal["families"]]
    choices = ("decision_time", "original_option", "keep_original", "comparison", "capacity", "miss_cost", "false_alarm_cost")
    blocks.append({"block_id": "decision_agreement", "settings": [{"name": k, "value": terms[k]} for k in choices],
                   "input_block_ids": []})
    broker = {"action": "propose_plan", "payload": {"target": "resolved", "grain": "item and day", "horizon": "next day",
              "proposed_action": "inspect queue", "rationale": "Use the approved comparison.", "evidence_ids": ["handoff"], "blocks": blocks}}
    return dict(recipe=recipe, spec=spec, ontology=ontology, proposal=proposal, broker_proposal=broker)


def test_real_service_cli_checks_the_complete_metadata_package(tmp_path):
    import json
    e = evidence()
    p = package(e)
    parser = ArgumentParser()
    cli.add_parser(parser.add_subparsers())
    args = ["model-lab", "validate-design"]
    for name, value in {**e, **p}.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        args += ["--" + name.replace("_", "-"), str(path)]
    result = cli.handle(parser.parse_args(args), tmp_path)
    assert result["status"] == "review_required"
    assert result["logical_tables"] == ["events"] and result["execution_ready"] is False
    assert result["lab_spec_sha256"] == canonical_sha256(p["spec"])


def test_regression_comparison_can_use_only_completed_outcome_history():
    e = evidence()
    agreement = prepare_design_agreement(**e)
    p = package(e)
    recipe = p["recipe"]
    recipe.pop("decision_policy")
    recipe["sources"]["events"]["columns"]["done_on"] = {
        "meaning": "Scheduled date", "availability": "known_in_advance", "availability_basis": "Published calendar",
    }
    recipe.update(task="regression", families=["ridge", "random_forest"], baseline_feature="past_outcome",
                  temporal_features=[{"column": "past_outcome", "operation": "date_lag", "lag": 7,
                                      "source": "resolved", "clock": "target_on", "calendar_from": "target_on"}])
    p["ontology"]["entities"][1]["properties"].append({
        "name": "past_outcome", "data_type": "number", "meaning": "Prior outcome", "availability": "after_close",
        "availability_basis": "Prior dated close only", "sources": [ref("resolved")], "transformation": "date_lag",
    })
    p["spec"] = _lab_spec(OnboardRecipe.model_validate(recipe)).model_dump(mode="json")
    p["proposal"].update({key: p["spec"][key] for key in ("task", "target", "features", "families")})
    p["broker_proposal"]["payload"]["blocks"][0]["block_id"] = "ridge"
    assert validate_design_package(agreement, **p)["lab_spec_sha256"] == canonical_sha256(p["spec"])
    recipe["temporal_features"][0]["clock"] = "available_on"
    with pytest.raises(ValueError, match="Future target history"):
        validate_design_package(agreement, **p)


def test_relative_decision_day_uses_target_date_as_reference():
    registered = "D-1 23:59 America/New_York"
    assert _clock_matches("대상일 전날(D-1) 23:59 America/New_York", registered, -1)
    assert not _clock_matches("대상일 당일(D-1) 23:59 America/New_York", registered, -1)


@pytest.mark.parametrize("changed", ["action", "grain", "cost", "time", "external", "ongoing_original", "comparison"])
def test_broker_compares_live_block_settings_with_the_accepted_offer(changed):
    e = evidence()
    agreement = prepare_design_agreement(**e)
    p = package(e)["broker_proposal"]["payload"]
    if changed in ("action", "grain"):
        p[{"action": "proposed_action", "grain": "grain"}[changed]] = "different"
    else:
        name, value = {"cost": ("miss_cost", 1), "external": ("features", "unverified-calendar.value"),
                       "time": ("decision_time", "17:00 Asia/Seoul"), "ongoing_original": ("keep_original", False),
                       "comparison": ("comparison", "new rule")}[changed]
        p["blocks"][0]["settings"].append({"name": name, "value": value})
    with pytest.raises(ValueError):
        validate_broker_agreement("propose_plan", p, [{"kind": "business_requirements", "content": agreement.business_requirements()}])


def test_source_provenance_compares_real_profile_and_blocks_model_self_approval():
    e = evidence()
    bound = prepare_design_agreement(**e)
    p = package(e)
    context = onboard_agent.build_onboard_context(e["source_profile"], brief="Queue review", agreement=bound)
    with pytest.raises(ValueError, match="original accepted"):
        onboard_agent.validate_recipe(context, p["recipe"])
    with pytest.raises(ValueError, match="no executable source binding"):
        onboard_agent.validate_recipe_with_sources(context, p["recipe"], agreement=bound)
    p["recipe"]["sources"]["events"]["source_url"] = "urn:invented"
    with pytest.raises(ValueError, match="provenance"):
        onboard_agent.validate_recipe(context, p["recipe"], agreement=bound)
    new = copy.deepcopy(e["handoff"])
    new["decision_terms"]["capacity"] = 999
    with pytest.raises(ValueError, match="differs"):
        bind_customer_decision(new, consultation_receipt=e["consultation_receipt"], transcript=e["transcript"])
    with pytest.raises(ValueError, match="own customer"):
        validate_broker_agreement("propose_plan", p["broker_proposal"]["payload"], [{"kind": "business_requirements", "content": new}])


@pytest.mark.parametrize(("kind", "license_id", "error"), [
    ("physical", "CC0-1.0", None),
    ("physical", None, "physical provenance"),
    ("logical_projection", "CC0-1.0", "no executable source binding"),
])
def test_conditional_preregistered_replay_needs_verified_physical_source(kind, license_id, error):
    supplied = evidence()
    register = supplied["source_register"]
    register["tables"]["events"].update(kind=kind, license=license_id)
    register["physical_sources"]["events"]["license"] = license_id
    agreement = prepare_design_agreement(**supplied)
    package_value = package(supplied)
    recipe = package_value["recipe"]
    recipe["sources"]["events"]["license"] = license_id
    relevant = ("task", "folds", "holdout_start", "gate", "baseline_feature", "rule_baselines")
    preregistration = {name: package_value["spec"].get(name) for name in relevant}
    preregistration["holdout_sha256"] = "b" * 64
    context = onboard_agent.build_onboard_context(supplied["source_profile"], brief="Queue review", agreement=agreement)
    if error:
        with pytest.raises(ValueError, match=error):
            onboard_agent.validate_recipe_with_sources(context, recipe, agreement=agreement,
                                                      development_preregistration=preregistration)
    else:
        with pytest.raises(ValueError, match="no executable source binding"):
            onboard_agent.validate_recipe_with_sources(context, recipe, agreement=agreement)
        _, digests = onboard_agent.validate_recipe_with_sources(context, recipe, agreement=agreement,
                                                                 development_preregistration=preregistration)
        assert digests == {"events": "a" * 64}


def test_changed_native_labspec_or_outcome_cannot_hide_behind_matching_broker_text():
    e = evidence()
    bound = prepare_design_agreement(**e)
    p = package(e)
    p["spec"]["capacity"] = 9
    with pytest.raises(ValueError, match="LabSpec differs"):
        validate_design_package(bound, **p)
    p = package(e)
    p["ontology"]["entities"][1]["properties"][1]["derived_from"][0]["property"] = "day"
    with pytest.raises(ValueError, match="lineage"):
        validate_design_package(bound, **p)


@pytest.mark.parametrize("track", ["rule_first", "blocked_needs_data"])
def test_terminal_track_cannot_create_model_design(track):
    e = evidence()
    for call in e["consultation_receipt"]["calls"]:
        call["envelope"]["payload"]["recommended_track"] = track
        call["envelope_sha256"] = canonical_sha256(call["envelope"])
    e["handoff"]["recommended_track"] = track
    with pytest.raises(ValueError, match="No model"):
        prepare_design_agreement(**e)


@pytest.mark.parametrize("accepted,registered,day,result", [
    ("전날 16:00", "16:00 Asia/Seoul", -1, True),
    ("전날 오후 4시", "16:00 Asia/Seoul", -1, True),
    ("오전 8시 40분", "08:40 Asia/Shanghai", 0, True),
    ("target day 16:00", "previous day 16:00", None, False),
    ("D-1 16:00 Asia/Seoul", "16:00 Asia/Seoul", -1, True),
    ("당일 16:00", "16:00 Asia/Seoul", -1, False),
    ("16:00 Asia/Shanghai", "16:00 Asia/Seoul", 0, False),
    ("16:00 UTC+08:00", "16:00 UTC+09:00", 0, False),
    ("16:00", "17:00", None, False),
])
def test_match_the_actual_relative_day_and_timezone(accepted, registered, day, result):
    assert _clock_matches(accepted, registered, day) is result


def test_rehashed_business_packet_cannot_approve_extra_columns():
    e = evidence()
    req = prepare_design_agreement(**e).business_requirements()
    req["input_aliases"].append("invented.value")
    p = package(e)["broker_proposal"]
    with pytest.raises(ValueError, match="not issued"):
        validate_broker_agreement(p["action"], p["payload"], [{"kind": "business_requirements", "content": req}])


def test_registered_feature_derived_from_outcome_needs_separate_historical_evidence():
    e = evidence()
    table = e["source_register"]["tables"]["events"]
    table["lineage"]["count"].append(ref("resolved"))
    p = package(e)
    with pytest.raises(ValueError, match="positive lag"):
        validate_design_package(prepare_design_agreement(**e), **p)
    table["historical_inputs"] = {"count": {"min_lag_days": 1, "availability": "receipt_required",
                                           "evidence": "Prior closed count; actual receipt is not available."}}
    result = validate_design_package(prepare_design_agreement(**e), **p)
    assert result["execution_ready"] is False
    assert any("historical-input release" in msg for msg in result["review_conditions"])
