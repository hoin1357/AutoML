import hashlib
import io
import json
from pathlib import Path
import pickle

import joblib
import numpy as np
import pandas as pd
import pytest

from harness.model_lab import kitchen, referee
from harness.model_lab.champion_challenger import assess_retrain_trigger, decide_promotion, monitor_champion_on_wave


PIPELINE = """\
def fit(train_df, target_col, context):
    raise RuntimeError('frozen lifecycle must never call fit')

def predict(eval_df, model_state, context):
    if 'y' in eval_df.columns:
        raise ValueError('current outcomes were exposed')
    origin = eval_df['origin'].iloc[0]
    history = context['history_df']
    if not ((history['origin'] < origin).all() and (history['settled'] < origin).all()
            and (history['published'] < origin).all()):
        raise ValueError('unsettled history was exposed')
    return eval_df['x'].to_numpy() + model_state
"""


def _data():
    days = pd.date_range("2023-01-01", periods=65, tz="UTC")
    return pd.DataFrame({
        "row": [f"item-{index:02d}" for index in range(len(days))],
        "origin": days,
        "settled": days + pd.Timedelta(days=2),
        "published": days,
        "x": [10 + 10 * index % 70 for index in range(len(days))],
        "y": [10 + 10 * index % 70 for index in range(len(days))],
    })


@pytest.fixture
def frozen_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "trusted"))
    data = _data()

    def freeze(name, start, *, bias, actual_shift=0, validation=None, minimum_gain=0.5,
               recipe_overrides=None, approved=()):
        development = data.iloc[:start]
        forward = data.iloc[start:start + 5].copy()
        forward["y"] += actual_shift
        path = tmp_path / f"{name}-holdout.csv"
        forward.to_csv(path, index=False)
        recipe = {
            "task": "regression", "target_col": "y", "split_mode": "chronological",
            "origin_col": "origin", "target_on_col": "settled", "available_on_col": "published", "row_id_col": "row",
            "holdout_start": forward["origin"].iat[0].date().isoformat(),
            "holdout_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "folds": [{"fold_id": "search", "train_end": "2023-01-07", "validation_start": "2023-01-08",
                       "validation_end": "2023-01-14"}],
            "feature_cols": ["x"], "history_policy": "rolling_observed", "history_feature_cols": [],
            "gate": {"mean_max": 10, "worst_max": 10, "min_gain": 0.1},
            "secondary_gates": {"rmse_max": 10, "max_prediction_bin_abs_bias": 10},
            "min_promotion_gain": minimum_gain,
        }
        recipe.update(recipe_overrides or {})
        parsed = referee.parse_recipe(recipe)
        prepared = referee.prepare_frame(development, parsed)
        train = referee.candidate_train(referee.final_training(prepared, parsed), parsed, ("x",))
        rules = referee._fit_rules(parsed, train)
        policy = {
            "rules": {"constant_median": rules["constant_median"]}, "rule_thresholds": {},
            "monitoring_rules": rules, "monitoring_rule_thresholds": {},
        }
        state_bytes = io.BytesIO()
        joblib.dump(bias, state_bytes)
        score = abs(bias) if validation is None else validation
        report = {
            "status": "QUALIFIED", "deployment_recommendation": "deploy_ml", "primary_metric": "mae",
            "selected_feature_subset": "all_features", "strongest_baseline": "constant_median", "deployed_rule": None,
            "folds": [{"fold_id": "search"}], "metrics": {
                "mae": score, "worst_fold_mae": score, "baseline_gain": 15, "rmse": score,
                "max_prediction_bin_abs_bias": score,
            },
            "reproducibility": {"passed": True, "max_error": 0.0},
            "leakage_check": {"passed": True, "max_error": 0.0, "checks": [
                {"fold_id": "search", "check": check, "passed": True, "max_error": 0.0} for check in (
                    "repeatability_baseline", "future_mutation", "batch_and_other_row_mutation", "training_boundary_mutation",
                )
            ]},
        }
        run = tmp_path / name
        token = referee._EXTRA_MODULES.set(approved)
        try:
            referee._commit_run(run, {
                "candidate_pipeline.py": PIPELINE.encode(), "recipe.json": referee._json_bytes(recipe),
                "report.json": referee._json_bytes(report), "model.joblib": state_bytes.getvalue(),
                "development.pkl": pickle.dumps(prepared), "policy.pkl": pickle.dumps(policy),
            })
        finally:
            referee._EXTRA_MODULES.reset(token)
        return run, path, forward

    return freeze


def _frozen_predictions(_source, artifact, batches, _target, **_kwargs):
    bias = joblib.load(io.BytesIO(artifact))
    return [frame["x"].to_numpy(dtype=float) + bias for frame, _ in batches]


@pytest.mark.parametrize(("recipe_overrides", "failure"), [
    ({"gate": {"mean_max": 0, "min_gain": 0}}, "mean_max"),
    ({"secondary_gates": {"rmse_max": 0}}, "rmse_max"),
    ({"gate": {"mean_max": 100, "min_gain": 0}, "secondary_gates": {}}, "strict_baseline_improvement"),
])
def test_official_holdout_can_reject_a_qualified_candidate(frozen_runs, monkeypatch, recipe_overrides, failure):
    run, held, _ = frozen_runs("frozen", 20, bias=1, recipe_overrides=recipe_overrides)
    predict = _frozen_predictions
    if failure == "strict_baseline_improvement":
        policy = pickle.loads((run / "policy.pkl").read_bytes())
        constant = policy["rules"]["constant_median"]["prediction"]

        def predict(_source, _artifact, batches, _target, **_kwargs):
            return [np.full(len(frame), constant) for frame, _ in batches]

    monkeypatch.setattr(kitchen, "predict_frozen_batches", predict)
    result = referee.freeze_and_evaluate_holdout(run, held)
    assert result["pre_holdout_recommendation"] == "deploy_ml"
    assert result["deployment_recommendation"] == "hold_needs_data_or_enrichment"
    assert result["official_gate_results"][failure] is False
    if failure == "strict_baseline_improvement":
        assert result["official_gate_results"]["min_gain"] is True
        assert result["metrics"]["baseline_gain"] == 0


def test_holdout_validates_the_frozen_shape_before_reading_or_reserving(frozen_runs, monkeypatch, tmp_path):
    run, _, _ = frozen_runs("bad-predictions", 20, bias=1)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", lambda *args, **kwargs: [np.zeros((1, 3))])
    with pytest.raises(ValueError, match="one numeric prediction per evaluation row"):
        referee.freeze_and_evaluate_holdout(run, tmp_path / "holdout-must-not-be-read")
    assert not list((referee._ledger() / "holdouts").glob("*.json"))


def test_incomplete_holdout_claim_never_permits_a_second_scoring_attempt(frozen_runs, monkeypatch, tmp_path):
    run, held, _ = frozen_runs("frozen", 20, bias=1)
    other_model, _, _ = frozen_runs("other-model", 20, bias=2)
    other_recipe, _, _ = frozen_runs("other-recipe", 20, bias=1, minimum_gain=1)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _frozen_predictions)
    claim_path = referee._ledger() / "holdouts" / f"{hashlib.sha256(held.read_bytes()).hexdigest()}.json"
    score = referee._score_holdout
    calls = []

    def count_score(*args, **kwargs):
        calls.append(True)
        return score(*args, **kwargs)

    monkeypatch.setattr(referee, "_score_holdout", count_score)

    def fail(*args, **kwargs):
        raise OSError("simulated crash")

    monkeypatch.setattr(referee, "_save_holdout_result", fail)
    with pytest.raises(OSError, match="simulated crash"):
        referee.freeze_and_evaluate_holdout(run, held)
    assert json.loads(claim_path.read_bytes())["status"] == "pending"
    assert not (run / "holdout.json").exists()
    for other in (other_model, other_recipe):
        with pytest.raises(ValueError, match="already been claimed"):
            referee.freeze_and_evaluate_holdout(other, tmp_path / "holdout-must-not-be-read")

    monkeypatch.setattr(kitchen, "predict_frozen_batches", fail)
    with pytest.raises(ValueError, match="outcome is unknown"):
        referee.freeze_and_evaluate_holdout(run, tmp_path / "holdout-must-not-be-read")
    with pytest.raises(ValueError, match="outcome is unknown"):
        referee.recover_holdout_receipt(run)
    assert len(calls) == 1


def test_report_only_recovery_never_reopens_or_rescores_the_holdout(frozen_runs, monkeypatch, tmp_path):
    run, held, _ = frozen_runs("frozen", 20, bias=1)
    claim_path = referee._ledger() / "holdouts" / f"{hashlib.sha256(held.read_bytes()).hexdigest()}.json"
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _frozen_predictions)
    commit = referee.HoldoutTicket.commit

    def fail(*args, **kwargs):
        raise OSError("simulated crash")

    with pytest.raises(ValueError, match="no matching claim"):
        referee.recover_holdout_receipt(run)
    monkeypatch.setattr(referee.HoldoutTicket, "commit", fail)
    with pytest.raises(OSError, match="simulated crash"):
        referee.freeze_and_evaluate_holdout(run, held)
    saved = (run / "holdout.json").read_bytes()
    assert json.loads(claim_path.read_bytes())["status"] == "pending"

    monkeypatch.setattr(referee.HoldoutTicket, "commit", commit)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", fail)
    monkeypatch.setattr(referee, "_score_holdout", fail)
    held.unlink()
    (run / "holdout.json").unlink()
    assert referee.recover_holdout_receipt(run) == json.loads(saved)
    assert (run / "holdout.json").read_bytes() == saved
    assert json.loads(claim_path.read_bytes())["status"] == "committed"
    assert referee.recover_holdout_receipt(run) == json.loads(saved)
    assert saved == (run / "evaluation.json").read_bytes()
    with pytest.raises(ValueError, match="one-time official evaluation"):
        referee.freeze_and_evaluate_holdout(run, held)


@pytest.mark.parametrize(("failure", "error", "message"), [
    ("schema", ValueError, "development columns"), ("digest", ValueError, "SHA-256"),
    ("read", OSError, "simulated read failure"),
])
def test_first_open_consumes_the_ticket_even_if_no_score_is_produced(frozen_runs, monkeypatch, failure, error, message):
    rows = _data().iloc[20:25]
    if failure == "schema":
        rows = rows.assign(unregistered="unexpected")
    content = rows.to_csv(index=False, lineterminator="\n").encode()
    digest, identity = hashlib.sha256(content).hexdigest(), "e" * 64
    run, held, _ = frozen_runs("first-open", 20, bias=1, recipe_overrides={
        "holdout_sha256": digest, "holdout_identity_sha256": identity,
    })
    held.write_bytes(content if failure != "digest" else b"different synthetic input")
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _frozen_predictions)
    monkeypatch.setattr(referee, "_score_holdout", lambda *a, **k: pytest.fail("must not score"))
    ledger = referee._ledger() / "holdouts"
    read = Path.read_bytes
    opened = []

    def observe(path):
        if path == held:
            opened.append(True)
            claim = json.loads(read(ledger / f"{digest}.json"))
            assert claim["status"] == "pending" and claim["seal"]["holdout_identity_sha256"] == identity
            assert json.loads(read(ledger / f"{identity}.json")) == {"status": "alias", "holdout_sha256": digest}
            if failure == "read":
                raise OSError(message)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", observe)
    with pytest.raises(error, match=message):
        referee.freeze_and_evaluate_holdout(run, held)
    with pytest.raises(ValueError, match="outcome is unknown"):
        referee.freeze_and_evaluate_holdout(run, held)
    assert len(opened) == 1 and not (run / "holdout.json").exists()


@pytest.mark.parametrize("failure", ["write_error", "missing", "missing_alias", "wrong_alias"])
def test_unverified_reservation_never_opens_holdout(frozen_runs, monkeypatch, failure):
    identity = "e" * 64
    run, held, _ = frozen_runs("claim-failure", 20, bias=1, recipe_overrides={"holdout_identity_sha256": identity})
    ledger = referee._ledger() / "holdouts"
    write, read = referee.write_atomic_bytes, Path.read_bytes

    def faulty_write(path, content):
        if path.parent == ledger:
            if failure == "write_error":
                raise OSError("simulated claim failure")
            if failure == "missing" or (failure == "missing_alias" and path.stem == identity):
                return
            if failure == "wrong_alias" and path.stem == identity:
                content = b'{"status":"alias","holdout_sha256":"unrelated"}'
        return write(path, content)

    def no_open(path):
        if path == held:
            pytest.fail("opened Holdout without a verified reservation")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", no_open)
    monkeypatch.setattr(referee, "write_atomic_bytes", faulty_write)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _frozen_predictions)
    with pytest.raises((ValueError, OSError), match="claim|reservation"):
        referee.freeze_and_evaluate_holdout(run, held)
    assert not (run / "holdout.json").exists()


def test_pending_checkpoint_cannot_change_an_official_score(frozen_runs, monkeypatch):
    run, held, _ = frozen_runs("pending", 20, bias=1)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _frozen_predictions)

    def fail(*args, **kwargs):
        raise OSError("simulated publication crash")

    with monkeypatch.context() as m:
        m.setattr(referee, "_holdout_artifacts", fail)
        with pytest.raises(OSError, match="publication crash"):
            referee.freeze_and_evaluate_holdout(run, held)
    digest = hashlib.sha256(held.read_bytes()).hexdigest()
    saved = referee._ledger() / "holdouts/results" / digest / "holdout.json"
    saved.write_bytes(saved.read_bytes() + b" ")
    with pytest.raises(ValueError, match="no matching official receipt"):
        referee.recover_holdout_receipt(run)
    assert not (run / "holdout.json").exists()


def test_lifecycle_frozen_repredictions_use_each_runs_own_allowlist(frozen_runs, monkeypatch, tmp_path):
    champion, champion_holdout, _ = frozen_runs("first", 20, bias=2, approved=("first_optional",))
    challenger, challenger_holdout, _ = frozen_runs("second", 30, bias=1, approved=("second_optional",))
    approvals = []

    def predict(source, artifact, batches, target, *, extra_allowed_modules, **kwargs):
        approvals.append((joblib.load(io.BytesIO(artifact)), extra_allowed_modules))
        return _frozen_predictions(source, artifact, batches, target, **kwargs)

    monkeypatch.setattr(kitchen, "predict_frozen_batches", predict)
    ledger = tmp_path / "promotion.jsonl"
    assert decide_promotion(ledger, wave_id="first", challenger_run_dir=champion,
                            holdout_path=champion_holdout)["decision"] == "promote_challenger"
    approvals.clear()
    assert decide_promotion(ledger, wave_id="second", challenger_run_dir=challenger,
                            holdout_path=challenger_holdout)["decision"] == "promote_challenger"
    assert approvals.count((1, ("second_optional",))) == 3
    assert approvals.count((2, ("first_optional",))) == 2
    assert len(approvals) == 5


def test_frozen_champion_monitors_exact_drift_without_fit(frozen_runs, monkeypatch):
    run, _, _ = frozen_runs("incumbent", 20, bias=2)
    future = _data().iloc[25:33].copy()
    future["y"] += 6
    original = (run / "model.joblib").read_bytes()

    def no_fit(*args, **kwargs):
        pytest.fail("Monitoring must not fit a model or comparator.")

    monkeypatch.setattr(kitchen, "run_candidate_batches", no_fit)
    monkeypatch.setattr(referee, "_fit_rules", no_fit)
    observed = monitor_champion_on_wave(run, future, history_actuals=_data().iloc[20:25])
    assert observed["window"]["rows"] == 8
    assert observed["metrics"]["mae"] == observed["metrics"]["rmse"] == 4
    assert observed["validation_score"] == 2
    assert observed["drift_ratio"] == 2
    assert observed["drift_status"] == "degraded"
    assert observed["reload_parity_max_abs_delta"] == 0
    assert observed["registered_baseline_metrics"][observed["strongest_baseline"]] == observed["strongest_baseline_metrics"]
    assert not observed["retrained"]
    assert assess_retrain_trigger(observed)["action"] == "retrain_immediate"
    assert (run / "model.joblib").read_bytes() == original


def test_frozen_population_scores_only_registered_rows_without_shrinking_wave_boundaries(frozen_runs):
    run, _, _ = frozen_runs("incumbent", 20, bias=2, recipe_overrides={
        "primary_slice_id": "selected",
        "slice_specs": [{"slice_id": "selected", "column": "x", "op": "eq", "value": 10}],
    })
    future = _data().iloc[25:33].copy()
    future.loc[future.x != 10, "y"] += 100
    observed = monitor_champion_on_wave(run, future)
    window = observed["window"]
    assert window["primary_slice_id"] == "selected" and window["scored_rows"] == 1
    assert window["rows"] == len(future) and window["end"] == future.origin.max().isoformat()
    assert window["scored_population_sha256"] != window["population_sha256"]
    assert observed["metrics"]["mae"] == 2


@pytest.mark.parametrize("status, failures, days, warn, action, reasons", [
    ("healthy", [], None, True, "monitor_only", ["no_retrain_trigger"]),
    ("healthy", [], 0, True, "monitor_only", ["no_retrain_trigger"]),
    ("healthy", [], 29.9, True, "monitor_only", ["no_retrain_trigger"]),
    ("healthy", [], 30, True, "retrain_scheduled", ["scheduled_review_due"]),
    ("drift_warning", [], 1, False, "monitor_only", ["no_retrain_trigger"]),
    ("drift_warning", [], 31, False, "retrain_scheduled", ["scheduled_review_due"]),
    ("drift_warning", [], 30, True, "retrain_immediate", ["drift_warning"]),
    ("degraded", [], 30, False, "retrain_immediate", ["degraded"]),
    ("healthy", ["gate"], 30, False, "retrain_immediate", ["safety_failures_present"]),
    ("drift_warning", ["gate"], None, False, "retrain_immediate", ["safety_failures_present"]),
    ("degraded", ["gate"], 0, False, "retrain_immediate", ["safety_failures_present", "degraded"]),
])
def test_assess_retrain_trigger(status, failures, days, warn, action, reasons):
    monitor = {"drift_status": status, "safety_failures": failures}
    result = assess_retrain_trigger(monitor, days_since_last_review=days, trigger_on_warning=warn)
    assert result == {
        "action": action, "reasons": reasons, "drift_status": status, "safety_failures": failures,
        "days_since_last_review": days, "scheduled_cadence_days": 30,
    }
    assert result["safety_failures"] is not failures


def test_retrain_cadence_can_be_configured():
    healthy = {"drift_status": "healthy", "safety_failures": []}
    assert assess_retrain_trigger(healthy, days_since_last_review=89, scheduled_cadence_days=90)["action"] == "monitor_only"
    assert assess_retrain_trigger(healthy, days_since_last_review=90, scheduled_cadence_days=90)["action"] == "retrain_scheduled"
    warning = {"drift_status": "drift_warning", "safety_failures": []}
    assert assess_retrain_trigger(warning)["action"] == "retrain_immediate"


@pytest.mark.parametrize("report", [
    None, [], {}, {"safety_failures": []}, {"drift_status": "healthy"},
    {"drift_status": "unknown", "safety_failures": []}, {"drift_status": [], "safety_failures": []},
    *({"drift_status": "degraded", "safety_failures": value} for value in (None, "", {}, [1], [" "])),
])
def test_retrain_trigger_rejects_incomplete_monitor_evidence(report):
    with pytest.raises(ValueError, match="monitor_report"):
        assess_retrain_trigger(report)


@pytest.mark.parametrize("key, value", [
    *(("days_since_last_review", x) for x in (-1, float("inf"), float("nan"), True, "10")),
    *(("scheduled_cadence_days", x) for x in (0, -1, float("inf"), float("nan"), True, "30", None)),
    ("trigger_on_warning", 1), ("trigger_on_warning", None),
])
def test_retrain_trigger_rejects_invalid_policy_even_for_urgent_review(key, value):
    with pytest.raises(ValueError, match=key):
        assess_retrain_trigger({"drift_status": "degraded", "safety_failures": ["gate"]}, **{key: value})


def test_chronological_promotion_retention_and_fallback(frozen_runs, tmp_path):
    ledger = tmp_path / "promotion_ledger.jsonl"
    first, first_holdout, _ = frozen_runs("first", 20, bias=2)
    second, second_holdout, _ = frozen_runs("second", 30, bias=1)
    third, third_holdout, _ = frozen_runs("third", 40, bias=0.9)
    fourth, fourth_holdout, _ = frozen_runs("fourth", 50, bias=3, actual_shift=40)

    initial = decide_promotion(ledger, wave_id="initial", challenger_run_dir=first, holdout_path=first_holdout)
    assert initial["decision"] == "promote_challenger"
    assert initial["active_run_dir"] == str(first)
    previous_bytes = ledger.read_bytes()
    better = decide_promotion(ledger, wave_id="better", challenger_run_dir=second, holdout_path=second_holdout)
    assert better["decision"] == "promote_challenger"
    assert better["promotion_gain"] == 1
    assert better["champion"]["window"] == better["challenger"]["window"]
    assert better["parent_record_sha256"] == initial["record_sha256"]
    assert ledger.read_bytes().startswith(previous_bytes)
    retained = decide_promotion(ledger, wave_id="small_gain", challenger_run_dir=third, holdout_path=third_holdout)
    assert retained["decision"] == "retain_champion"
    assert retained["active_run_dir"] == str(second)
    assert retained["promotion_gain"] == pytest.approx(0.1)
    assert retained["challenger"]["failed_forward_gates"] == {}
    fallback = decide_promotion(ledger, wave_id="both_unsafe", challenger_run_dir=fourth, holdout_path=fourth_holdout)
    assert fallback["decision"] == "fallback_to_rule"
    assert fallback["active_run_dir"] is None
    assert fallback["champion"]["drift_status"] == "degraded"
    assert "forward_rmse_max" in fallback["reasons"]
    assert "champion_degraded_drift_ratio" in fallback["reasons"]
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 4
    with pytest.raises(ValueError, match="already has a promotion decision"):
        decide_promotion(ledger, wave_id="both_unsafe", challenger_run_dir=fourth, holdout_path=fourth_holdout)
    with pytest.raises(ValueError, match="already been claimed"):
        referee.freeze_and_evaluate_holdout(third, third_holdout)
    with pytest.raises(ValueError, match="overlap or precede"):
        monitor_champion_on_wave(second, second_holdout)


def test_same_dates_with_different_actuals_cannot_replace_incumbent(frozen_runs, tmp_path):
    ledger = tmp_path / "promotion_ledger.jsonl"
    champion, _, _ = frozen_runs("champion", 20, bias=2)
    challenger, held, coordinates = frozen_runs("challenger", 30, bias=1)
    coordinates["y"] += 1
    result = decide_promotion(
        ledger, wave_id="next", champion_run_dir=champion, champion_holdout=coordinates,
        challenger_run_dir=challenger, holdout_path=held,
    )
    assert result["decision"] == "retain_champion"
    assert result["active_run_dir"] == str(champion)
    receipt = json.loads((challenger / "holdout.json").read_text(encoding="utf-8"))
    assert "same forward rows, clocks and actuals" in receipt["forward_evidence"]["comparison_error"]


def test_safe_challenger_replaces_unsafe_incumbent_even_below_min_gain(frozen_runs, tmp_path):
    ledger = tmp_path / "promotion_ledger.jsonl"
    # Seed ledger with healthy incumbent (validation=2.0 matches initial forward MAE=2.0).
    healthy_inc, h1, _ = frozen_runs("seed_inc", 20, bias=2, validation=2.0, minimum_gain=5.0)
    assert decide_promotion(ledger, wave_id="w1", challenger_run_dir=healthy_inc, holdout_path=h1)["decision"] == "promote_challenger"
    # On w2 (actual_shift=-2): incumbent error = |+2 - (-2)| = 4.0 vs validation 2.0 -> drift_ratio=2.0 (degraded!),
    # while challenger error = |-1.9 - (-2)| = 0.1 vs validation 1.0 -> healthy, gain=3.9 < min_gain=5.0.
    safe_c, h2_neg, _ = frozen_runs("safe_w2_neg", 40, bias=-1.9, actual_shift=-2, validation=1.0, minimum_gain=5.0)
    promoted = decide_promotion(ledger, wave_id="w2", challenger_run_dir=safe_c, holdout_path=h2_neg)
    assert promoted["champion"]["drift_status"] == "degraded"
    assert "degraded_drift_ratio" in promoted["champion"]["safety_failures"]
    assert promoted["promotion_gain"] < 5.0
    assert promoted["decision"] == "promote_challenger"
    assert "incumbent_failed_forward_safety_gates" in promoted["reasons"]
    assert promoted["active_run_dir"] == str(safe_c)


def test_degraded_challenger_cannot_be_promoted(frozen_runs, tmp_path):
    ledger = tmp_path / "promotion_ledger.jsonl"
    # Challenger passes absolute MAE gate (2 <= 10), but validation was 1.0 -> drift_ratio=2.0 (degraded).
    degraded_c, holdout, _ = frozen_runs("degraded_c", 20, bias=2.0, validation=1.0)
    result = decide_promotion(ledger, wave_id="w1", challenger_run_dir=degraded_c, holdout_path=holdout)
    assert result["decision"] == "fallback_to_rule"
    assert "forward_degraded_drift_ratio" in result["reasons"]
    assert result["fallback_rule"] == "constant_median"


def test_fallback_rule_and_stale_monitor_rejection(frozen_runs, tmp_path):
    ledger = tmp_path / "promotion_ledger.jsonl"
    # Wave 1 fallback without a challenger run records explicit fallback_rule.
    w1 = decide_promotion(
        ledger, wave_id="w1", challenger_run_dir=None, fallback_rule="temporal:same_weekday_four_weeks",
    )
    assert w1["decision"] == "fallback_to_rule"
    assert w1["fallback_rule"] == "temporal:same_weekday_four_weeks"

    # Wave 2 promotes an incumbent.
    incumbent, h2, _ = frozen_runs("inc", 20, bias=2.0)
    w2 = decide_promotion(ledger, wave_id="w2", challenger_run_dir=incumbent, holdout_path=h2)
    assert w2["decision"] == "promote_challenger"

    # Stale monitor window overlapping w2 must be rejected.
    stale_monitor = dict(w2["challenger"])
    with pytest.raises(ValueError, match="must follow every previous official evaluation window"):
        decide_promotion(ledger, wave_id="w3_stale", champion_monitor=stale_monitor)

    # Fresh monitor window succeeds and propagates window into ledger record.
    fresh_monitor = monitor_champion_on_wave(incumbent, _data().iloc[30:35], history_actuals=_data().iloc[20:30])
    w3 = decide_promotion(ledger, wave_id="w3_fresh", champion_monitor=fresh_monitor)
    assert w3["decision"] == "retain_champion"
    assert w3["window"] == fresh_monitor["window"]
