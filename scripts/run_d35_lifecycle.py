"""Run the roles, frozen monitoring, model release, and customer delivery for D35."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
FIRST_DATE = date(2022, 1, 1)
ZONE = ZoneInfo("America/Chicago")
TARGET = "rail_boardings"
CALENDAR_FEATURES = ("weekday", "month", "day_of_year_sin", "day_of_year_cos", "is_weekend")
HOLIDAY_FEATURES = ("is_public_holiday", "days_since_public_holiday", "days_until_public_holiday")
WEATHER_FEATURES = ("temp_max_forecast", "temp_min_forecast", "precip_sum_forecast", "wind_max_forecast")
ASSUMPTION = (
    "사후 정정 이력 미보유 — 보수적 시점 가정 기반 검증. Decision origin is 17:00 America/Chicago on the "
    "preceding service date. Daily outcomes and historic bus totals settle at 00:00 America/Chicago on "
    "service date plus three calendar days. Only rows settled strictly before each origin enter history."
)
TERMS = {
    "unit": "boardings/day",
    "primary_metric": "mae",
    "gate": {"mean_max": 35000, "worst_max": 45000, "min_gain": 2000},
    "secondary_gates": {"rmse_max": 55000, "max_prediction_bin_abs_bias": 38000},
    "min_promotion_gain": 1500,
    "warning_ratio": 1.20,
    "degraded_ratio": 1.50,
    "regression_large_shortfall_threshold": 45000,
    "temporal_rule_baselines": {
        "same_weekday_previous": {"operation": "same_weekday_mean", "periods": 1},
        "same_weekday_four_weeks": {"operation": "same_weekday_mean", "periods": 4},
        "same_weekday_eight_weeks": {"operation": "same_weekday_mean", "periods": 8},
        "trailing_seven_eligible_days": {"operation": "trailing_mean", "periods": 7},
    },
    "rationale": (
        "Historical decision-support pilot. These preregistered operational tolerances govern manual next-day "
        "review. CTA has not supplied or endorsed the thresholds. MAE gain is absolute boardings per day, "
        "measured against the strongest registered simple rule and independently against the incumbent."
    ),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
    except FileExistsError:
        if read_json(path) != data:
            raise ValueError(f"The recorded artifact changed: {path}") from None


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wave_path(root, wave):
    return root / f"wave-{wave}"


def origin(service_date):
    return datetime.combine(service_date - timedelta(days=1), time(17), ZONE).astimezone(UTC)


def fold(kind, index, start, end):
    # Training uses the latest calendar origin before validation, but only outcomes settled by that cutoff.
    return {
        "fold_id": f"{kind}-{index}",
        "train_end": origin(start - timedelta(days=1)).isoformat(),
        "validation_start": origin(start).isoformat(),
        "validation_end": origin(end).isoformat(),
    }


def build_recipe(wave, holdout_sha256, terms):
    from harness.model_lab.referee import parse_recipe

    year = 2022 + wave
    first_holdout = date(year, 9, 1)
    search = (
        (date(year - 1, 11, 1), date(year - 1, 12, 31)),
        (date(year, 1, 1), date(year, 2, 29 if year == 2024 else 28)),
        (date(year, 3, 1), date(year, 4, 30)),
    )
    confirmation = (
        (date(year, 5, 1), date(year, 6, 30)),
        (date(year, 7, 1), date(year, 8, 31)),
    )
    features = [*CALENDAR_FEATURES, *HOLIDAY_FEATURES]
    publications = dict.fromkeys(HOLIDAY_FEATURES, "holiday_published_at")
    history = []
    if wave > 1:
        features.extend((*WEATHER_FEATURES, "bus"))
        publications.update(dict.fromkeys(WEATHER_FEATURES, "weather_issued_at"), bus="bus_published_at")
        history.append("bus")
    recipe = {
        "task": "regression", "target_col": TARGET, "split_mode": "chronological", "seed": 35,
        "row_id_col": "service_date", "origin_col": "origin", "target_on_col": "target_on",
        "timestamp_trust": "tier_2_csv_conservative_lag", "conservative_lag_assumption": ASSUMPTION,
        "history_policy": "rolling_observed", "history_max_origins": 400, "history_feature_cols": history,
        "feature_cols": features, "feature_available_on": publications,
        "categorical_rule_baselines": ["weekday", "is_public_holiday"],
        "gate": terms["gate"], "secondary_gates": terms["secondary_gates"],
        "min_promotion_gain": terms["min_promotion_gain"],
        "temporal_rule_baselines": terms["temporal_rule_baselines"],
        "regression_large_shortfall_threshold": terms["regression_large_shortfall_threshold"],
        "folds": [fold("search", index, *dates) for index, dates in enumerate(search, 1)],
        "confirmation_folds": [fold("confirmation", index, *dates) for index, dates in enumerate(confirmation, 1)],
        "holdout_start": origin(first_holdout).isoformat(), "holdout_sha256": holdout_sha256,
        "release_regression_holdout_rows": True, "timeout": 420,
    }
    parse_recipe(recipe)
    return recipe


def verify_days(frame, start, end):
    expected = pd.date_range(start, end).strftime("%Y-%m-%d").tolist()
    if frame["service_date"].tolist() != expected:
        raise ValueError(f"Rows must cover exactly {start} through {end} once, in service-day order.")
    actual = pd.to_datetime(frame["origin"], utc=True)
    settlements = pd.to_datetime(frame["target_on"], utc=True)
    dates = [date.fromisoformat(value) for value in expected]
    expected_origins = pd.DatetimeIndex([origin(day) for day in dates])
    expected_targets = pd.DatetimeIndex([
        datetime.combine(day + timedelta(days=3), time(), ZONE).astimezone(UTC) for day in dates
    ])
    if not pd.DatetimeIndex(actual).equals(expected_origins) or not pd.DatetimeIndex(settlements).equals(expected_targets):
        raise ValueError("The service-day origin or D+3 settlement clock differs from the preregistration.")


def verified_csv(path, seal, start, end, *, metadata_only=False):
    if sha256(path) != seal["sha256"]:
        raise ValueError(f"The sealed input changed: {path.name}")
    columns = ["service_date", "origin", "target_on"] if metadata_only else None
    frame = pd.read_csv(path, usecols=columns, dtype={"service_date": str})
    verify_days(frame, start, end)
    if "rows" in seal and seal["rows"] != len(frame):
        raise ValueError(f"The sealed row count changed: {path.name}")
    return frame


def previous_result(root, wave):
    if wave == 1:
        return {"active_run_dir": None, "active_wave": None}
    return read_json(wave_path(root, wave - 1) / "wave-result.json")


def supplemental_history(root, active_wave, wave, *, fresh_development=False):
    active_dir = wave_path(root, active_wave)
    year = 2022 + active_wave
    slices = [verified_csv(
        active_dir / "private" / "holdout.csv", read_json(active_dir / "input-seal.json")["sealed_holdout"],
        date(year, 9, 1), date(year, 12, 31),
    )]
    for intervening in range(active_wave + 1, wave):
        path = wave_path(root, intervening)
        year = 2022 + intervening
        slices.append(verified_csv(
            path / "private" / "incoming.csv", read_json(path / "input-seal.json")["incoming"],
            date(year, 1, 1), date(year, 12, 31),
        ))
    if fresh_development:
        path = wave_path(root, wave)
        year = 2022 + wave
        development = verified_csv(
            path / "development.csv", read_json(path / "input-seal.json")["development"],
            FIRST_DATE, date(year, 8, 31),
        )
        # The official Challenger's frozen Development omits labels still unsettled at its holdout boundary.
        current = development.loc[
            development["service_date"].ge(date(year, 1, 1).isoformat())
            & pd.to_datetime(development["target_on"], utc=True).lt(origin(date(year, 9, 1)))
        ]
        slices.append(current)
    return pd.concat(slices, ignore_index=True)


def monitor(root, wave, terms):
    from harness.model_lab.champion_challenger import monitor_champion_on_wave

    if wave not in (2, 3):
        raise ValueError("Monitoring needs an incoming wave after the initial deployment.")
    path = wave_path(root, wave)
    output = path / "private" / "champion-monitor.json"
    if output.exists():
        return read_json(output)
    previous = previous_result(root, wave)
    active = previous["active_run_dir"]
    if active is None:
        report = {"status": "not_applicable", "reason": "No deployed ML Champion in the preceding wave."}
    else:
        year = 2022 + wave
        actuals = verified_csv(
            path / "private" / "incoming.csv", read_json(path / "input-seal.json")["incoming"],
            date(year, 1, 1), date(year, 12, 31),
        )
        report = monitor_champion_on_wave(
            active, actuals, history_actuals=supplemental_history(root, previous["active_wave"], wave),
            warning_ratio=terms["warning_ratio"], degraded_ratio=terms["degraded_ratio"],
        )
    # This includes dates in the forward holdout and is kept outside all candidate-design inputs.
    write_once(output, report)
    return report


def register_ontology(root, wave, recipe, monitoring):
    from harness.service_ontology.catalog import PropertyRef, ServiceOntology
    from harness.service_ontology.lifecycle import OntologyRegistry

    path = wave_path(root, wave)
    source = path / "ontology-enriched.json"
    if sha256(source) != read_json(path / "input-seal.json")["ontology"]["sha256"]:
        raise ValueError("The enriched ontology differs from the wave input seal.")
    ontology = ServiceOntology.model_validate_json(source.read_bytes())
    bindings = []
    for name in recipe["feature_cols"]:
        properties = [(entity.entity_id, prop) for entity in ontology.entities
                      for prop in entity.properties if prop.name == name]
        if len(properties) != 1:
            raise ValueError(f"Predictive input must have one ontology binding: {name}")
        entity_id, prop = properties[0]
        if name in recipe["history_feature_cols"]:
            clock = recipe["feature_available_on"][name]
            linked = {item.name for entity in ontology.entities if entity.entity_id == entity_id for item in entity.properties}
            if prop.availability != "after_outcome" or clock not in linked:
                raise ValueError(f"History-only input requires an outcome property and publication clock: {name}")
            continue
        bindings.append(PropertyRef(entity_id=entity_id, property=name))
    registry = OntologyRegistry(root)
    ledger = registry.verify()
    if len(ledger) >= wave:
        existing = ledger[wave - 1]
        if registry.load(wave) != ontology:
            raise ValueError("The already registered ontology snapshot differs from the wave input.")
        return existing
    annotations = {"phase": f"wave-{wave}", "coverage_end": f"{2022 + wave}-12-31"}
    if recipe["history_feature_cols"]:
        annotations["history_only_inputs"] = ", ".join(
            f"{name} via {recipe['feature_available_on'][name]} strictly before origin"
            for name in recipe["history_feature_cols"]
        )
    if monitoring:
        annotations["drift_monitoring_evidence"] = f"wave-{wave}/private/champion-monitor.json"
    return registry.register(ontology, predictive_inputs=bindings, annotations=annotations,
                             expected_parent_version=wave - 1)


def role_model(executable, evidence_dir):
    from harness.broker import PromptRelease

    if __package__:
        from .d35_roles import AuditedCodexTransport
    else:
        from d35_roles import AuditedCodexTransport

    class ProductionTransport(AuditedCodexTransport):
        call_count = 0

        def send(self, context):
            self.call_count += 1
            result = super().send(context)
            write_once(evidence_dir / f"call-{self.call_count:02}.json", {
                "provider_status": result.status, "thread_id": result.provider_request_id,
                "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                "invocation": self.evidence,
            })
            return result

    transport = ProductionTransport("gpt-6.2-sol", executable=executable, reasoning_effort="ultra", timeout_seconds=420)
    release = PromptRelease.load(REPO / "prompts", version="2.4.0", revision="prompt-compression.1",
                                 model_config=transport.run_spec())
    return transport, release


def run_production(root, wave, executable, recipe, ontology_version):
    from harness.broker import APITransport
    from harness.model_lab.production_orchestrator import ProductionOrchestrator

    path = wave_path(root, wave)
    transport, release = role_model(executable, path / "model-role-calls")
    api_transport: APITransport = transport
    output = path / "orchestration"
    summary_path = output / "orchestration_summary.json"
    prereg = path / "preregistration.json"
    recipe_path = path / "recipe.json"
    ontology_path = root / ontology_version.snapshot
    profile_path = path / "model-profile.json"
    agreement_path = wave_path(root, 1) / "design-agreement.json"
    development_path = path / "development.csv"
    write_once(recipe_path, recipe)
    preregistration = {
        "inputs": {entry.relative_to(root).as_posix(): sha256(entry) for entry in (
            recipe_path, development_path, profile_path, ontology_path, agreement_path, root / "promotion-policy.json",
        )},
        "prompt_release": {"version": release.version, "revision": release.revision, "id": release.release_id},
        "requested_transport": api_transport.run_spec(),
        "first_holdout_service_date": f"{2022 + wave}-09-01",
        "last_holdout_service_date": f"{2022 + wave}-12-31",
        "sealed_holdout_sha256": recipe["holdout_sha256"],
        "judge_only_monitoring": "No monitoring scores, previous candidate suggestions, or fresh holdout rows reach the model designer.",
        "design_limits": {"max_wildcard_attempts": 2, "max_repair_rounds": 2, "retry_runtime_errors": True},
    }
    write_once(prereg, preregistration)
    if summary_path.exists():
        summary = read_json(summary_path)
        if summary.get("status") != "completed":
            raise ValueError(f"Production run is incomplete. Preserve its orchestration evidence: {output}")
        return summary
    runner = ProductionOrchestrator(
        api_transport, prompts_dir=REPO / "prompts", max_repair_rounds=2, max_wildcard_calls=2,
        retry_runtime_errors=True,
    )
    return runner.run(
        recipe_path, development_path, output, data_profile=read_json(profile_path),
        service_ontology=read_json(ontology_path), design_agreement=read_json(agreement_path),
    )


def verify_duplicate_refusal(path, challenger, holdout):
    receipt = path / "duplicate-claim-refusal.json"
    if receipt.exists():
        result = read_json(receipt)
    else:
        command = [sys.executable, "-m", "harness", "model-lab", "referee-evaluate",
                   "--run-dir", str(challenger), "--holdout", str(holdout)]
        scored = subprocess.run(command, cwd=REPO, check=False, capture_output=True, encoding="utf-8", errors="replace",
                                env={**os.environ, "PYTHONUTF8": "1"})
        result = {"command": command, "exit_code": scored.returncode, "stdout": scored.stdout, "stderr": scored.stderr}
        write_once(receipt, result)
    message = "This holdout has already been claimed for its one-time official evaluation."
    if result["exit_code"] != 2 or message not in result["stderr"] + result["stdout"]:
        raise ValueError("Expected a one-time official holdout claim refusal with exit 2.")
    return result


def evaluate(root, wave, executable, terms):
    from harness.model_lab.champion_challenger import decide_promotion

    path = wave_path(root, wave)
    outcome_path = path / "wave-result.json"
    if outcome_path.exists():
        return read_json(outcome_path)
    previous = previous_result(root, wave)
    active = previous["active_run_dir"]
    monitoring = monitor(root, wave, terms) if wave > 1 else None
    seal = read_json(path / "input-seal.json")
    sealed = seal["sealed_holdout"]
    if sealed.get("rows", 122) != 122:
        raise ValueError("Every preregistered D35 holdout must contain exactly 122 daily rows.")
    verified_csv(path / "development.csv", seal["development"], FIRST_DATE, date(2022 + wave, 8, 31),
                 metadata_only=True)
    recipe = build_recipe(wave, sealed["sha256"], terms)
    ontology = register_ontology(root, wave, recipe, monitoring)
    summary = run_production(root, wave, executable, recipe, ontology)
    ready = summary.get("ready_for_holdout")
    challenger = Path(ready["run_dir"]) if ready else None
    holdout = path / "private" / "holdout.csv"
    history = None
    if challenger:
        if challenger.resolve() != path / "orchestration" / "confirmation" or ready["sealed_holdout_sha256"] != sealed["sha256"]:
            raise ValueError("The Challenger is not the preregistered production Confirmation run.")
        if active:
            history = supplemental_history(root, previous["active_wave"], wave, fresh_development=True)
    ledger = root / "promotion_ledger.jsonl"
    existing = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
    prior = [entry for entry in existing if entry["wave_id"] == f"wave-{wave}"]
    if prior:
        decision = prior[0]
    else:
        decision = decide_promotion(
            ledger, wave_id=f"wave-{wave}", challenger_run_dir=challenger, holdout_path=holdout if challenger else None,
            champion_run_dir=active, champion_history=history, champion_monitor=monitoring if active else None,
            min_promotion_gain=terms["min_promotion_gain"], warning_ratio=terms["warning_ratio"],
            degraded_ratio=terms["degraded_ratio"],
        )
    officially_scored = decision["official_holdout_seal"] is not None
    if officially_scored:
        verified_csv(holdout, sealed, date(2022 + wave, 9, 1), date(2022 + wave, 12, 31), metadata_only=True)
    duplicate = verify_duplicate_refusal(path, challenger, holdout) if officially_scored else None
    active_wave = wave if decision["decision"] == "promote_challenger" else previous["active_wave"]
    if decision["active_run_dir"] is None:
        active_wave = None
    outcome = {
        "wave": wave, "release_date_end": f"{2022 + wave}-12-31", "active_wave": active_wave,
        "active_run_dir": decision["active_run_dir"], "promotion": decision,
        "confirmation": summary["confirmation_promotion"],
        "holdout_evaluated": officially_scored, "duplicate_claim_exit": duplicate["exit_code"] if duplicate else None,
        "ontology": ontology.model_dump(mode="json"),
    }
    write_once(outcome_path, outcome)
    return outcome


def public_scores(evidence):
    fields = ("status", "drift_status", "drift_ratio", "validation_score", "primary_metric", "primary_score", "metrics",
              "strongest_baseline", "strongest_baseline_metrics", "secondary_gate_results", "rows", "window",
              "failed_forward_gates", "safety_failures", "reason", "reload_parity_max_abs_delta", "reload_parity_passed")
    return {key: evidence[key] for key in fields if key in evidence} if evidence else None


def largest_scored_errors(decision):
    if not decision["official_holdout_seal"]:
        return []
    run = Path(decision["challenger_run_dir"])
    receipt = read_json(run / "evaluation.json")["holdout_row_report"]
    path = run / receipt["file"]
    if sha256(path) != receipt["sha256"]:
        raise ValueError("Released holdout row report does not match the official receipt.")
    rows = pd.read_csv(path)
    columns = ["row_id", "actual", "prediction", "absolute_error", "strongest_baseline_absolute_error"]
    if len(rows) != receipt["row_count"]:
        raise ValueError("Released holdout row report has a different row count from the official receipt.")
    largest = rows.sort_values(["absolute_error", "row_id"], ascending=[False, True]).head(5)
    return largest[columns].rename(columns={"row_id": "service_date"}).to_dict("records")


def delivery_packet(root, wave, terms):
    trajectory = []
    for index in range(1, wave + 1):
        path = wave_path(root, index)
        outcome = read_json(path / "wave-result.json")
        decision = outcome["promotion"]
        monitor_path = path / "private" / "champion-monitor.json"
        tested_model = outcome["confirmation"].get("winner_id") if outcome["holdout_evaluated"] else None
        active_wave = outcome["active_wave"]
        active_model = (None if active_wave is None else tested_model if active_wave == index
                        else trajectory[active_wave - 1]["officially_tested_challenger_model"])
        trajectory.append({
            "wave": index, "observed_through": outcome["release_date_end"], "active_model_wave": outcome["active_wave"],
            "active_model": active_model, "officially_tested_challenger_model": tested_model,
            "decision": decision["decision"], "decision_reasons": decision.get("reasons"),
            "minimum_gain": decision["min_promotion_gain"], "observed_gain": decision.get("promotion_gain"),
            "tested_incumbent": public_scores(decision.get("champion")),
            "tested_challenger": public_scores(decision.get("challenger")),
            "largest_challenger_holdout_errors": largest_scored_errors(decision),
            "incoming_monitoring": public_scores(read_json(monitor_path)) if monitor_path.exists() else None,
            "fresh_holdout_was_scored": outcome["holdout_evaluated"],
            "second_claim_exit_code": outcome["duplicate_claim_exit"],
            "ontology_version": outcome["ontology"]["version"],
            "parent_ontology_sha256": outcome["ontology"]["parent_ontology_sha256"],
            "ontology_sha256": outcome["ontology"]["ontology_sha256"], "ontology_diff": outcome["ontology"]["diff"],
        })
    packet = {"scope": "Historical next-day rail boardings forecast. Human staff make operational decisions.",
              "timing_assumption": ASSUMPTION, "registered_terms": terms, "wave_trajectory": trajectory}
    if wave > 1:
        comparisons = []
        for index in range(1, wave + 1):
            summary = read_json(wave_path(root, index) / "orchestration" / "orchestration_summary.json")
            candidate = summary.get("convex_blend", {}).get("best_single")
            if candidate and candidate.get("metrics"):
                metrics = candidate["metrics"]
                comparisons.append({"wave": index, "scope": "development_search", "candidate": candidate["candidate_id"],
                    "mae": metrics.get("mae"), "rmse": metrics.get("rmse"),
                    "max_prediction_bin_abs_bias": metrics.get("max_prediction_bin_abs_bias"),
                    "mae_gain_vs_strongest_rule": metrics.get("baseline_gain"),
                    "search_qualified": candidate["search_qualified"]})
        packet["development_search_best_single_diagnostics"] = comparisons
    return packet


def default_codex():
    if os.name == "nt":
        command = "(Get-AppxPackage -Name OpenAI.Codex).InstallLocation"
        package = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True,
                                 check=False).stdout.strip()
        if package:
            active = Path(package) / "app" / "resources" / "codex.exe"
            if active.is_file():
                return str(active)
    return shutil.which("codex") or "codex"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "var" / "service-ontology" / "D35")
    parser.add_argument("--codex-executable")
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("freeze-policy", help="Register thresholds before any outcomes or model designs are inspected")
    commands.add_parser("roles", help="Run the first-wave consultation, customer acceptance, and ontology proposal")
    commands.add_parser("monitor", help="Score the frozen incumbent in a judge-only audit").add_argument(
        "--wave", type=int, required=True, choices=(2, 3),
    )
    for stage in ("evaluate", "feedback", "feedback-correction"):
        commands.add_parser(stage).add_argument("--wave", type=int, required=True, choices=(1, 2, 3))
    args = parser.parse_args()
    root = args.root.resolve()
    policy = root / "promotion-policy.json"
    if args.stage == "freeze-policy":
        write_once(policy, TERMS)
        print(f"Registered policy SHA-256 {sha256(policy)}")
        return
    terms = read_json(policy)
    if terms != TERMS:
        raise ValueError("Run policy differs from the frozen lifecycle policy.")
    if args.stage == "monitor":
        monitor(root, args.wave, terms)
        print(f"Wave {args.wave} judge-only monitoring recorded.")
        return
    executable = args.codex_executable or default_codex()
    if args.stage == "roles":
        if __package__:
            from .d35_roles import run_wave1_roles
        else:
            from d35_roles import run_wave1_roles

        run_wave1_roles(wave_path(root, 1), executable, terms)
    elif args.stage == "evaluate":
        outcome = evaluate(root, args.wave, executable, terms)
        print(f"Wave {args.wave}: {outcome['promotion']['decision']}")
    else:
        if __package__:
            from .d35_roles import assess_wave
        else:
            from d35_roles import assess_wave

        path = wave_path(root, args.wave)
        correction = args.stage == "feedback-correction"
        packet_path = path / ("customer-packet-corrected.json" if correction else "customer-packet.json")
        packet = read_json(packet_path) if packet_path.exists() else delivery_packet(root, args.wave, terms)
        write_once(packet_path, packet)
        assess_wave(path, executable, packet, correction=correction)


if __name__ == "__main__":
    main()
