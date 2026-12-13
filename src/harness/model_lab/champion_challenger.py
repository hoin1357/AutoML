"""Score chronological actuals with frozen artifacts and preserve model promotion history."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from harness._append_ledger import append_jsonl, ledger_lock, read_jsonl

from . import kitchen, referee
from ._referee_data import ROLLING_OBSERVED, _view, candidate_batches, final_training, prepare_frame
from ._referee_metrics import directed_score, lower_is_better, objective_for, predict_baselines
from ._referee_temporal_rules import predict_temporal_rules


_REQUIRED_PROBES = frozenset({
    "repeatability_baseline", "future_mutation", "batch_and_other_row_mutation", "training_boundary_mutation",
})


def _gate_gaps(recipe, metrics):
    gain_limit, _ = referee._gain_gate_spec(recipe)
    specs = {
        **referee._quality_gate_specs(recipe),
        "min_gain": ("baseline_gain", "min", gain_limit),
    }
    gaps = {}
    for gate, (metric, direction, limit) in specs.items():
        value = metrics.get(metric)
        gap = None if value is None or not math.isfinite(value) else (
            value - limit if direction == "max" else limit - value
        )
        gaps[gate] = {"metric": metric, "value": value, "limit": limit, "gap": gap}
    return gaps


def _within_replay_tolerance(value):
    return value is not None and 0 <= value <= kitchen.PARITY_TOLERANCE


def _leakage_and_parity_passed(report):
    leakage = report.get("leakage_check", {})
    replay = report.get("reproducibility", {})
    if (leakage.get("passed") is not True or not _within_replay_tolerance(leakage.get("max_error"))
            or replay.get("passed") is not True or not _within_replay_tolerance(replay.get("max_error"))):
        return False
    observed = {}
    for check in leakage.get("checks", ()):
        if check.get("passed") is not True or not _within_replay_tolerance(check.get("max_error")):
            return False
        observed.setdefault(check["fold_id"], set()).add(check["check"])
    folds = {fold["fold_id"] for fold in report.get("folds", ())}
    return bool(folds) and all(_REQUIRED_PROBES <= observed.get(fold, set()) for fold in folds)


@dataclass(frozen=True)
class _Run:
    path: Path
    files: dict
    manifest_sha256: str
    recipe: object
    report: dict

    def read(self, name):
        return referee._snapshot(self.path, self.files, name)

    @property
    def pre_holdout_recommendation(self):
        return self.report.get("pre_holdout_recommendation", self.report.get("deployment_recommendation"))

    @property
    def qualified_ml(self):
        return self.report["status"] == "QUALIFIED" and self.pre_holdout_recommendation == "deploy_ml"


def _open_run(path):
    path = Path(path).resolve()
    files, manifest = referee._open_run(path, check_engine=True)
    recipe = referee.parse_recipe(json.loads(referee._snapshot(path, files, "recipe.json")))
    if not recipe.chronological:
        raise ValueError("Living model promotion requires a chronological referee recipe.")
    report = json.loads(referee._snapshot(path, files, "report.json"))
    return _Run(path, files, manifest, recipe, report)


def _prepare(actuals, recipe, columns):
    if isinstance(actuals, (str, Path)):
        actuals = Path(actuals).read_bytes()
    frame = prepare_frame(actuals, recipe, holdout=True)
    if not set(columns) <= set(frame.columns):
        missing = ", ".join(sorted(set(columns) - set(frame.columns)))
        raise ValueError(f"Prospective actuals lack frozen columns: {missing}.")
    return frame.loc[:, columns]


def _identity_columns(recipe):
    return list(dict.fromkeys(column for column in (
        recipe.row_id_col, recipe.origin_col, recipe.cohort_column, recipe.target_on_col, recipe.group_col,
    ) if column is not None))


def _row_keys(frame, recipe):
    columns = [recipe.row_id_col] if recipe.row_id_col else _identity_columns(recipe)
    return list(frame.loc[:, columns].itertuples(index=False, name=None))


def _check_distinct(first, second, recipe):
    old_keys = _row_keys(first, recipe)
    new_keys = _row_keys(second, recipe)
    if len(set(new_keys)) != len(new_keys) or set(old_keys) & set(new_keys):
        raise ValueError("Prospective rows must be unique and disjoint from already observed rows.")


def _window(frame, recipe):
    """Bind a comparable population independently of row order and feature schema."""
    columns = _identity_columns(recipe)
    outcomes = frame[recipe.target_col]
    if recipe.task in {"regression", "ranking"}:
        outcomes = outcomes.map(lambda value: float(value).hex())
    frame = frame.assign(**{recipe.target_col: outcomes})
    row_records = frame.loc[:, [*columns, recipe.target_col]].itertuples(index=False, name=None)
    canonical_rows = sorted(referee._json_bytes([
        value.isoformat() if isinstance(value, pd.Timestamp) else value.item() if isinstance(value, np.generic) else value
        for value in row
    ]) for row in row_records)
    cohort = frame[recipe.cohort_column]
    origin = frame[recipe.origin_col]
    return {
        "rows": len(frame), "start": cohort.min().isoformat(), "end": cohort.max().isoformat(),
        "first_origin": origin.min().isoformat(), "last_origin": origin.max().isoformat(),
        "population_sha256": referee._digest(b"\n".join(canonical_rows)),
    }


def _compare_recipes(incumbent, challenger):
    fields = ("task", "target_col", "classes", "miss_cost", "false_alarm_cost", "capacity", "primary_slice")

    def scoring_semantics(recipe):
        objective = objective_for(recipe)
        params = dict(objective.params)
        if objective.metric_id == "avg_decision_cost":
            params.update(miss_cost=recipe.miss_cost, false_alarm_cost=recipe.false_alarm_cost)
        if recipe.task == "ranking":
            params["k"] = recipe.capacity
        return objective.metric_id, params

    if (any(getattr(incumbent, name) != getattr(challenger, name) for name in fields)
            or scoring_semantics(incumbent) != scoring_semantics(challenger)):
        raise ValueError("Frozen runs use different outcome or primary scoring semantics.")


def _require_new_wave(run, evaluation, development, recipe):
    _check_distinct(development, evaluation, recipe)
    origin = evaluation[recipe.origin_col].min()
    training = final_training(development, recipe)
    if (origin < recipe.deployment_start or not training[recipe.target_on_col].lt(origin).all()
            or not training[recipe.origin_col].lt(origin).all()
            or (recipe.available_on_col and not training[recipe.available_on_col].lt(origin).all())):
        raise ValueError("Prospective forecast origins must follow all frozen training outcomes and publications.")
    receipt_path = run.path / "evaluation.json"
    if receipt_path.is_file():
        prior = json.loads(receipt_path.read_bytes()).get("forward_evidence", {}).get("window")
        if prior and evaluation[recipe.cohort_column].min() <= pd.Timestamp(prior["end"]):
            raise ValueError("Prospective actuals overlap or precede this model's official evaluation window.")


def _thresholds(warning_ratio, degraded_ratio):
    if (not math.isfinite(warning_ratio) or not math.isfinite(degraded_ratio)
            or not 1 < warning_ratio < degraded_ratio):
        raise ValueError("Drift thresholds must satisfy 1 < warning_ratio < degraded_ratio.")


def _drift(score, reference, objective, warning_ratio, degraded_ratio):
    if score is None or reference is None:
        return None, "degraded"
    if not all(math.isfinite(value) and value >= 0 for value in (score, reference)):
        raise ValueError("Drift needs finite nonnegative primary scores.")
    worse, better = (score, reference) if lower_is_better(objective) else (reference, score)
    if not better:
        return (None, "degraded") if worse else (1.0, "healthy")
    ratio = worse / better
    if not math.isfinite(ratio):
        return None, "degraded"
    if ratio >= degraded_ratio:
        return ratio, "degraded"
    return ratio, "drift_warning" if ratio >= warning_ratio else "healthy"


def _gate_failures(recipe, metrics):
    return {
        name: entry for name, entry in _gate_gaps(recipe, metrics).items()
        if (not referee._passes_gain(recipe, metrics) if name == "min_gain"
            else entry["gap"] is None or entry["gap"] > 0)
    }


def _frozen_predictions(run, recipe, evaluation, source, features, previous):
    batches, positions = candidate_batches(evaluation, source, recipe, features, strict_history=True)
    pipeline = run.read("candidate_pipeline.py").decode("utf-8-sig")
    artifact = run.read("model.joblib")
    approved = referee._run_module_approvals(run.manifest_sha256)

    def predict():
        output = kitchen.predict_frozen_batches(
            pipeline, artifact, batches, recipe.target_col, timeout=recipe.timeout,
            **({"extra_allowed_modules": approved} if approved else {}),
        )
        return referee._restore_order(output, positions, recipe)

    predictions = predict() if previous is None else previous
    return predictions, referee._max_delta(predictions, predict())


def _score_frozen(run, actuals, history_actuals, validation_score, warning_ratio, degraded_ratio, *, previous=None):
    if not run.qualified_ml:
        raise ValueError("Prospective scoring requires a qualified, frozen ML run.")
    development = pickle.loads(run.read("development.pkl"))
    policy = pickle.loads(run.read("policy.pkl"))
    recipe = referee._frozen_recipe(run.recipe, policy, development)
    evaluation = _prepare(actuals, recipe, development.columns)
    _require_new_wave(run, evaluation, development, recipe)
    fixed_history = development
    if history_actuals is not None:
        if recipe.history_policy != ROLLING_OBSERVED:
            raise ValueError("Supplemental history requires a frozen rolling_observed policy.")
        supplemental = _prepare(history_actuals, recipe, development.columns)
        if supplemental[recipe.cohort_column].max() >= evaluation[recipe.cohort_column].min():
            raise ValueError("Supplemental actuals must precede the scored window.")
        _check_distinct(development, supplemental, recipe)
        _check_distinct(supplemental, evaluation, recipe)
        fixed_history = pd.concat([development, supplemental], ignore_index=True)
    history = referee._evaluation_history(recipe, fixed_history, evaluation)
    subsets = referee.all_feature_subsets(development, recipe)
    projected = _view(evaluation, recipe, subsets["all_features"], include_target=False)
    rules = predict_baselines(policy.get("monitoring_rules", policy["rules"]), projected)
    if recipe.temporal_rule_baselines and "temporal_rule_fallback" in policy:
        temporal = predict_temporal_rules(
            recipe, history, evaluation, fallback=policy["temporal_rule_fallback"], strict_history=True,
        )
        if "monitoring_rules" not in policy:
            temporal = {name: temporal[name] for name in policy.get("temporal_rules", ())}
        rules.update(temporal)
    thresholds = policy.get("monitoring_rule_thresholds", policy["rule_thresholds"])
    scored, mask = referee.scoring_population(recipe, evaluation)
    rule_scores = {name: referee._score(recipe, scored, values[mask], thresholds.get(name)) for name, values in rules.items()}
    primary = referee._primary_metric(recipe)
    objective = objective_for(recipe)
    strongest = min(rule_scores, key=lambda name: (directed_score(objective, rule_scores[name][primary]), name))
    rule = rule_scores[strongest]
    predictions, parity = _frozen_predictions(
        run, recipe, evaluation, history, subsets[run.report["selected_feature_subset"]], previous,
    )
    current = referee._score(recipe, scored, predictions[mask], policy.get("ml_threshold"), rule.get("avg_decision_cost"))
    metrics = referee._aggregate(recipe, [{**current, **referee._shortfall_gains(recipe, current, rule)}])
    metrics["baseline_gain"] = referee._gain(recipe, rule, current)
    registered_baselines = {
        name: referee._aggregate(recipe, [{**score, **referee._shortfall_gains(recipe, score, rule)}])
        for name, score in rule_scores.items()
    }
    confirmation = run.report.get("confirmation", {})
    source = "confirmation" if confirmation.get("passed") else "search"
    if validation_score is None:
        validation_score = (confirmation if source == "confirmation" else run.report)["metrics"][primary]
    else:
        source = "supplied_validation"
    ratio, status = _drift(metrics[primary], validation_score, objective, warning_ratio, degraded_ratio)
    gate_failures = _gate_failures(recipe, metrics)
    safety_failures = sorted(gate_failures.keys() - {"min_gain"})
    if parity > referee.TOLERANCE:
        safety_failures.append("joblib_reload_parity")
    if status == "degraded":
        safety_failures.append("degraded_drift_ratio")
    # Keep overlap protection over the full sealed window, including rows
    # outside the primary population that could contribute to rolling history.
    window = _window(evaluation, recipe)
    if recipe.primary_slice_id is not None:
        window.update(primary_slice_id=recipe.primary_slice_id, scored_rows=len(scored),
                      scored_population_sha256=_window(scored, recipe)["population_sha256"])
    return {
        "run_dir": str(run.path), "manifest_sha256": run.manifest_sha256,
        "window": window, "task": recipe.task, "primary_metric": primary,
        "metrics": metrics, "strongest_baseline": strongest, "strongest_baseline_metrics": registered_baselines[strongest],
        "registered_baseline_metrics": registered_baselines, "all_registered_rules_frozen": "monitoring_rules" in policy,
        "validation_score": validation_score, "validation_score_source": source, "drift_ratio": ratio,
        "drift_status": status, "warning_ratio": warning_ratio, "degraded_ratio": degraded_ratio,
        "reload_parity_max_abs_delta": parity, "reload_parity_passed": parity <= referee.TOLERANCE,
        "failed_forward_gates": gate_failures, "safety_failures": safety_failures, "retrained": False,
    }


def monitor_champion_on_wave(
    run_dir, wave_actuals, *, history_actuals=None, validation_score=None, warning_ratio=1.2, degraded_ratio=1.5,
):
    """Score newly arrived actuals, using the original model's historical availability contract.

    Actuals accept a CSV path, CSV bytes, or DataFrame. Optional history covers
    outcomes between the frozen development and the scored wave. It must use the
    frozen recipe's columns and must be disjoint from the development and wave.
    """
    _thresholds(warning_ratio, degraded_ratio)
    return _score_frozen(_open_run(run_dir), wave_actuals, history_actuals, validation_score, warning_ratio, degraded_ratio)


def assess_retrain_trigger(
    monitor_report, *, days_since_last_review=None, scheduled_cadence_days=30, trigger_on_warning=True,
):
    """Recommend a review from frozen monitor evidence. The caller owns scheduling and training."""
    if not isinstance(monitor_report, dict):
        raise ValueError("monitor_report must be a monitor report dictionary.")
    status = monitor_report.get("drift_status")
    if not isinstance(status, str) or status not in ("healthy", "drift_warning", "degraded"):
        raise ValueError("monitor_report requires a valid drift_status.")
    failures = monitor_report.get("safety_failures")
    if not isinstance(failures, list) or any(not isinstance(item, str) or not item.strip() for item in failures):
        raise ValueError("monitor_report requires a safety_failures list of nonempty strings.")
    if not isinstance(trigger_on_warning, bool):
        raise ValueError("trigger_on_warning must be boolean.")

    def finite_days(value):
        return (isinstance(value, int) and not isinstance(value, bool)
                or isinstance(value, float) and math.isfinite(value))

    if not finite_days(scheduled_cadence_days) or scheduled_cadence_days <= 0:
        raise ValueError("scheduled_cadence_days must be a finite positive number.")
    if days_since_last_review is not None and (not finite_days(days_since_last_review) or days_since_last_review < 0):
        raise ValueError("days_since_last_review must be a finite nonnegative number or None.")

    reasons = []
    if failures:
        reasons.append("safety_failures_present")
    if status == "degraded" or (status == "drift_warning" and trigger_on_warning):
        reasons.append(status)
    if reasons:
        action = "retrain_immediate"
    elif days_since_last_review is not None and days_since_last_review >= scheduled_cadence_days:
        action = "retrain_scheduled"
        reasons.append("scheduled_review_due")
    else:
        action = "monitor_only"
        reasons.append("no_retrain_trigger")
    return {
        "action": action, "reasons": reasons, "drift_status": status, "safety_failures": list(failures),
        "days_since_last_review": days_since_last_review, "scheduled_cadence_days": scheduled_cadence_days,
    }


def _development_failures(run):
    if run is None or not run.qualified_ml:
        return ["challenger_has_no_qualified_deploy_ml"]
    report, recipe = run.report, run.recipe
    stages = {"search": report}
    if recipe.confirmation_folds:
        stages["confirmation"] = report.get("confirmation", {})
    failures = []
    for name, stage in stages.items():
        if name == "confirmation" and (stage.get("evaluated") is not True or stage.get("passed") is not True):
            failures.append("confirmation_not_passed")
        if not _leakage_and_parity_passed(stage):
            failures.append(f"{name}_leakage_or_reload_parity")
        failures.extend(f"{name}_{gate}" for gate in sorted(_gate_failures(recipe, stage.get("metrics", {}))))
    return failures


def _ledger_records(path):
    records = read_jsonl(path)
    previous = None
    for sequence, record in enumerate(records, 1):
        contents = {key: value for key, value in record.items() if key != "record_sha256"}
        if (contents.get("sequence") != sequence or contents.get("parent_record_sha256") != previous
                or record.get("record_sha256") != referee._digest(referee._json_bytes(contents))):
            raise ValueError("Promotion ledger hash chain is invalid.")
        previous = record["record_sha256"]
    return records


def _record_forward(
    challenger, incumbent, holdout, champion_holdout, champion_history, warning_ratio, degraded_ratio, gain_threshold,
):
    binding = {
        "champion_manifest_sha256": incumbent.manifest_sha256 if incumbent else None,
        "min_promotion_gain": gain_threshold, "warning_ratio": warning_ratio, "degraded_ratio": degraded_ratio,
    }

    def compare(evaluation, predictions, held):
        challenger_live = _score_frozen(challenger, evaluation, None, None, warning_ratio, degraded_ratio,
                                        previous=predictions)
        result = {"binding": binding, "window": challenger_live["window"], "challenger": challenger_live, "champion": None}
        if incumbent is not None:
            try:
                _compare_recipes(incumbent.recipe, challenger.recipe)
                actuals = held if champion_holdout is None else champion_holdout
                champion_live = _score_frozen(incumbent, actuals, champion_history, None, warning_ratio, degraded_ratio)
                if champion_live["window"] != challenger_live["window"]:
                    raise ValueError("Incumbent and Challenger did not score exactly the same forward rows, clocks and actuals.")
                result["champion"] = champion_live
            except (ValueError, OSError, kitchen.KitchenExecutionError) as exc:
                result["comparison_error"] = str(exc)
        return result

    return referee.freeze_and_evaluate_holdout(
        challenger.path, holdout, _forward_evidence=compare, _forward_binding=binding, _reuse_committed=True,
    )


def _gain_threshold(challenger, supplied):
    registered = challenger.recipe.min_promotion_gain if challenger else None
    if registered is not None and supplied is not None and supplied != registered:
        raise ValueError("The promotion gain changes the frozen preregistered minimum.")
    gain = registered if registered is not None else supplied if supplied is not None else 0.0
    if not math.isfinite(gain) or gain < 0:
        raise ValueError("Minimum promotion gain must be finite and nonnegative.")
    return gain


def _choose(champion, challenger, incumbent, failures, comparison_error, min_gain):
    if comparison_error is not None:
        return "retain_champion", None, [f"head_to_head_unverified: {comparison_error}", *failures]
    if failures:
        if incumbent is None or (champion and champion["safety_failures"]):
            return "fallback_to_rule", None, [*failures, *(
                [f"champion_{reason}" for reason in champion["safety_failures"]] if champion else ["no_active_ml_champion"]
            )]
        return "retain_champion", None, failures
    if incumbent is None:
        return "promote_challenger", None, ["first_qualified_ml_passed_forward_gates"]
    primary = challenger["primary_metric"]
    before, after = champion["metrics"][primary], challenger["metrics"][primary]
    gain = None if before is None or after is None else (
        directed_score(challenger["task"], before, primary) - directed_score(challenger["task"], after, primary)
    )
    if champion and champion["safety_failures"]:
        return "promote_challenger", gain, [
            "incumbent_failed_forward_safety_gates",
            *(f"champion_{reason}" for reason in champion["safety_failures"]),
        ]
    if gain is not None and gain > 0 and gain >= min_gain:
        return "promote_challenger", gain, ["strict_forward_improvement_meets_min_promotion_gain"]
    return "retain_champion", gain, ["forward_improvement_below_min_promotion_gain_or_tied"]


def _validate_champion_monitor(champion_monitor, incumbent, incumbent_sha, warning_ratio, degraded_ratio, prior_windows):
    if (not isinstance(champion_monitor, dict)
            or incumbent is None
            or champion_monitor.get("manifest_sha256") != incumbent_sha
            or champion_monitor.get("warning_ratio") != warning_ratio
            or champion_monitor.get("degraded_ratio") != degraded_ratio
            or champion_monitor.get("retrained") is not False
            or champion_monitor.get("validation_score_source") == "supplied_validation"):
        raise ValueError("The released-wave monitor does not match the frozen incumbent and drift policy.")
    mon_window = champion_monitor.get("window")
    if (not isinstance(mon_window, dict)
            or not all(isinstance(mon_window.get(k), str) and mon_window[k] for k in ("start", "end", "population_sha256"))
            or not isinstance(mon_window.get("rows"), int) or mon_window["rows"] <= 0
            or not isinstance(champion_monitor.get("safety_failures"), list)):
        raise ValueError("The released-wave monitor is missing required window or safety evidence.")
    if prior_windows and pd.Timestamp(mon_window["start"]) <= pd.Timestamp(prior_windows[-1]["end"]):
        raise ValueError("The released-wave monitor window must follow every previous official evaluation window.")
    return mon_window


def decide_promotion(
    ledger_path, *, wave_id, challenger_run_dir=None, holdout_path=None, champion_run_dir=None, champion_holdout=None,
    champion_history=None, champion_monitor=None, fallback_rule=None, min_promotion_gain=None,
    warning_ratio=1.2, degraded_ratio=1.5,
):
    """Score the official forward window once and append its release decision.

    A separate incumbent projection may supply its frozen features. Both winners
    must score the same row identities, forecast clocks and outcomes. With no
    qualified challenger, a released-wave monitor report can establish incumbent
    safety without opening the sealed challenger holdout.
    """
    if not isinstance(wave_id, str) or not wave_id.strip():
        raise ValueError("A nonempty wave_id is required.")
    if fallback_rule is not None and (not isinstance(fallback_rule, str) or not fallback_rule.strip()):
        raise ValueError("fallback_rule must be a nonempty string when supplied.")
    _thresholds(warning_ratio, degraded_ratio)
    path = Path(ledger_path)
    with ledger_lock(path):
        records = _ledger_records(path)
        if any(record["wave_id"] == wave_id for record in records):
            raise ValueError("This wave already has a promotion decision.")
        prior = records[-1] if records else None
        if champion_run_dir is None and prior:
            champion_run_dir = prior["active_run_dir"]
        incumbent = _open_run(champion_run_dir) if champion_run_dir else None
        challenger = _open_run(challenger_run_dir) if challenger_run_dir else None
        incumbent_sha = incumbent.manifest_sha256 if incumbent else None
        if prior and incumbent_sha != prior["active_manifest_sha256"]:
            raise ValueError("The proposed incumbent differs from the active promotion ledger record.")
        if incumbent and not incumbent.qualified_ml:
            raise ValueError("The active incumbent is not a qualified frozen ML model.")
        if challenger and incumbent and challenger.manifest_sha256 == incumbent_sha:
            raise ValueError("The frozen incumbent cannot be its own Challenger.")
        gain_threshold = _gain_threshold(challenger, min_promotion_gain)
        failures = _development_failures(challenger)
        official = None
        champion_live = challenger_live = comparison_error = window = None
        prior_windows = [record["window"] for record in records if record["window"] is not None]
        if not failures:
            if holdout_path is None:
                raise ValueError("A qualified Challenger requires its preregistered sealed forward holdout.")
            if prior_windows and challenger.recipe.holdout_start <= pd.Timestamp(prior_windows[-1]["end"]):
                raise ValueError("A new forward holdout must start after every previous official evaluation window.")
            official = _record_forward(challenger, incumbent, holdout_path, champion_holdout, champion_history,
                                       warning_ratio, degraded_ratio, gain_threshold)
            forward = official["forward_evidence"]
            champion_live = forward["champion"]
            challenger_live = forward["challenger"]
            window = forward["window"]
            comparison_error = forward.get("comparison_error")
            if official["deployment_recommendation"] != "deploy_ml":
                failures.append("official_holdout_did_not_qualify_ml")
            fail_names = challenger_live["failed_forward_gates"]
            failures.extend(f"forward_{name}" for name in sorted(fail_names))
            if not challenger_live["reload_parity_passed"]:
                failures.append("forward_joblib_reload_parity")
            if challenger_live.get("drift_status") == "degraded":
                failures.append("forward_degraded_drift_ratio")
        elif champion_monitor is not None:
            window = _validate_champion_monitor(
                champion_monitor, incumbent, incumbent_sha, warning_ratio, degraded_ratio, prior_windows,
            )
            champion_live = champion_monitor

        decision, gain, reasons = _choose(champion_live, challenger_live, incumbent, failures, comparison_error, gain_threshold)
        active = challenger if decision == "promote_challenger" else incumbent if decision == "retain_champion" else None
        if decision == "fallback_to_rule":
            fallback = (
                (champion_live or challenger_live or {}).get("strongest_baseline")
                or (challenger.report.get("strongest_baseline") if challenger else None)
                or (incumbent.report.get("strongest_baseline") if incumbent else None)
                or (fallback_rule.strip() if fallback_rule else None)
            )
        else:
            fallback = None
        record = {
            "sequence": len(records) + 1, "wave_id": wave_id, "recorded_at": datetime.now(timezone.utc).isoformat(),
            "parent_record_sha256": prior["record_sha256"] if prior else None,
            "decision": decision, "reasons": reasons, "window": window,
            "prior_active_manifest_sha256": incumbent_sha, "active_manifest_sha256": active.manifest_sha256 if active else None,
            "active_run_dir": str(active.path) if active else None, "fallback_rule": fallback,
            "challenger_run_dir": str(challenger.path) if challenger else None,
            "challenger_manifest_sha256": challenger.manifest_sha256 if challenger else None,
            "challenger_development_report": challenger.pre_holdout_recommendation if challenger else None,
            "official_holdout_seal": official["seal"] if official else None,
            "champion": champion_live, "challenger": challenger_live,
            "min_promotion_gain": gain_threshold, "promotion_gain": gain,
        }
        record["record_sha256"] = referee._digest(referee._json_bytes(record))
        append_jsonl(path, record)
        return record
