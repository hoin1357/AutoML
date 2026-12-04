import hashlib
import json
from pathlib import Path
from textwrap import dedent

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from harness.broker.transport import ScriptedTransport
from harness.model_lab import kitchen, referee
from harness.model_lab import production_orchestrator as production
from harness.model_lab._referee_data import parse_recipe
from harness.model_lab._standard_families import (
    STANDARD_FAMILIES, build_convex_blend_source, build_standard_family_source,
)


PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
PRIVATE_CATEGORY = "private-calibration-marker"
PRIVATE_FOLD = "private-replay-window"
UNAPPROVED_METADATA = "not-approved-for-the-design-model"
NESTED_PROFILE_VALUES = ("table-value-not-approved", "column-value-not-approved")
FEATURES = ("signal", "channel", "noise")
LEAKAGE_PROBES = {
    "repeatability_baseline", "future_mutation",
    "batch_and_other_row_mutation", "training_boundary_mutation",
}


@pytest.fixture
def registered_case(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    days = pd.date_range("2025-01-01", periods=164, freq="D")
    positions = np.arange(len(days))
    signal = ((17 * positions) % 61 - 30) / 5
    frame = pd.DataFrame({
        "origin": days, "target_on": days, "available_on": days,
        "signal": signal,
        "channel": np.where(positions >= 133, PRIVATE_CATEGORY, np.where(positions % 2, "a", "b")),
        "noise": np.where(positions % 11 == 0, np.nan, (positions % 3).astype(float)),
        "excluded_after_outcome": signal * 5,
        "outcome": 40 + 5 * signal + 0.45 * np.sin(positions),
    })
    development = tmp_path / "development.csv"
    holdout = tmp_path / "held.csv"
    frame.iloc[:148].to_csv(development, index=False)
    frame.iloc[148:].to_csv(holdout, index=False)
    holdout_sha = hashlib.sha256(holdout.read_bytes()).hexdigest()

    def window(fold_id, train, start, end):
        return {
            "fold_id": fold_id, "train_end": days[train].date().isoformat(),
            "validation_start": days[start].date().isoformat(), "validation_end": days[end].date().isoformat(),
        }

    recipe = {
        "task": "regression", "target_col": "outcome", "seed": 19,
        "split_mode": "chronological", "origin_col": "origin",
        "target_on_col": "target_on", "available_on_col": "available_on",
        "holdout_start": days[148].date().isoformat(), "holdout_sha256": holdout_sha,
        "folds": [window("early", 59, 60, 71), window("middle", 89, 90, 101), window("late", 119, 120, 131)],
        "confirmation_folds": [window(PRIVATE_FOLD, 132, 133, 147)],
        "feature_cols": list(FEATURES), "feature_subsets": {"no_noise": ["signal", "channel"]},
        "gate": {"mean_max": 5, "worst_max": 6, "min_gain": 4},
        "secondary_gates": {"rmse_max": 7, "max_quantile_abs_bias": 6},
    }
    recipe_path = tmp_path / "registered.json"
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    property_types = {"signal": "number", "channel": "text", "noise": "number",
                      "origin": "date", "outcome": "number"}
    source_columns = [{"name": name, "data_type": kind, "meaning": name}
                      for name, kind in property_types.items()]
    table = {"table_id": "scheduled_events", "rows": 133, "sha256": "b" * 64,
             "columns": source_columns}
    source_table = {**table, "source_url": "urn:example:synthetic", "asset": "public_metadata",
                    "table": "scheduled_events", "status": "profiled", "grain": "day"}
    properties = [
        {**column, "availability": "after_outcome" if column["name"] == "outcome" else "known_in_advance",
         "availability_basis": "Registered fixture contract",
         "sources": [{"table_id": "scheduled_events", "column": column["name"]}]}
        for column in source_columns
    ]
    metadata = {
        "data_profile": {
            "tables": [{**table, "annotation": NESTED_PROFILE_VALUES[0],
                        "columns": [{**column, "opaque_data": NESTED_PROFILE_VALUES[1]}
                                    for column in source_columns]}],
            "unexpected_payload": UNAPPROVED_METADATA,
        },
        "service_ontology": {
            "service_id": "synthetic_schedule", "service_name": "Work schedule", "scope": "Daily estimate",
            "inventory": [source_table],
            "entities": [{"entity_id": "schedule", "description": "Scheduled events", "grain": "day",
                          "status": "materialized", "key": ["origin"], "properties": properties}],
        },
        "design_agreement": {"action": "Review the next daily workload",
                             "decision_time": "Before opening", "comparison": "Training median"},
    }
    return tmp_path, recipe_path, development, holdout, metadata


class RecordingTransport(ScriptedTransport):
    def __init__(self, responses):
        super().__init__(responses)
        self.contexts = []

    def send(self, context):
        self.contexts.append(context)
        return super().send(context)


def _design(family, source):
    return {
        "family_id": family, "hypothesis": "Fit the approved signal",
        "target_weakness": "Tail residuals", "candidate_pipeline_code": dedent(source),
        "expected_gain_note": "Measure improvement on the registered Search folds",
    }


def _wildcard():
    return _design("llm_wildcard", """
        from sklearn.linear_model import HuberRegressor

        def make_estimator(context):
            return HuberRegressor(alpha=10.0, max_iter=200)
    """)


def _repair(name, power, *, family="lightgbm"):
    return _design(family, f"""
        def fit(train_df, target_col, context):
            return float(train_df[target_col].median())

        def predict(eval_df, model_state, context):
            {name} = eval_df["signal"].to_numpy() ** {power}
            return model_state + {name}
    """)


def _causal_residual_repair(family):
    return _design(family, """
        import numpy as np
        from sklearn.linear_model import HuberRegressor

        def inputs(frame, context, target_col):
            history = context['history_df']
            anchors, differences = [], []
            for origin, signal in zip(frame['origin'], frame['signal'], strict=True):
                prior = history.loc[(history['origin'] < origin) & (history['target_on'] < origin)
                                    & (history['available_on'] < origin)]
                recent = prior.sort_values('origin').tail(7)
                anchors.append(recent[target_col].mean())
                differences.append(signal - recent['signal'].mean() if len(recent) else signal)
            return np.asarray(anchors), np.asarray(differences).reshape(-1, 1)

        def fit(train_df, target_col, context):
            anchors, features = inputs(train_df, context, target_col)
            valid = np.isfinite(anchors)
            age = (train_df['origin'].max() - train_df['origin']).dt.days.to_numpy()
            weights = np.exp2(-age / 21.0)
            residual = train_df[target_col].to_numpy()[valid] - anchors[valid]
            model = HuberRegressor(epsilon=1.35, alpha=0.1, max_iter=400)
            model.fit(features[valid], residual, sample_weight=weights[valid])
            return model, target_col

        def predict(eval_df, model_state, context):
            model, target_col = model_state
            anchors, features = inputs(eval_df, context, target_col)
            return np.nan_to_num(anchors) + model.predict(features)
    """)


def _run(case, transport, *, rounds=2, **budget):
    root, recipe, development, _, metadata = case
    runner = production.ProductionOrchestrator(transport, prompts_dir=PROMPTS, max_repair_rounds=rounds, **budget)
    result = runner.run(recipe, development, root / "production", **metadata)
    stored = (root / "production" / "orchestration_summary.json").read_text(encoding="utf-8")
    assert json.loads(stored) == result
    return result


def _guard_holdout(case, monkeypatch):
    holdout = case[3]
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.resolve() != holdout.resolve(), "Orchestration opened the sealed Holdout"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)


def _assert_clean_requests(transport, case):
    recipe = json.loads(case[1].read_text(encoding="utf-8"))
    metadata_keys = {"data_profile", "service_ontology", "design_agreement", "recipe", "installed_libraries"}
    repair_keys = {"approved_inputs", "repair_parent", "anchor_screen", "diversity_champions"}
    for index, context in enumerate(transport.contexts):
        assert context.schema_name == "KitchenCandidateDesign"
        assert [role for role, _ in context.messages] == ["system", "user"]
        payload = context.messages[-1][1]
        for marker in (PRIVATE_CATEGORY, PRIVATE_FOLD, UNAPPROVED_METADATA,
                       *NESTED_PROFILE_VALUES, recipe["holdout_sha256"]):
            assert marker not in payload
        request = json.loads(payload)
        keys = set(request)
        is_repair = "Production Stage 3 repair" in context.messages[0][1]
        assert keys == (metadata_keys | repair_keys if is_repair else metadata_keys)
        assert index != 0 or not is_repair
        assert "prediction_errors" not in payload
        if is_repair:
            parent = request["repair_parent"]
            parent_path = case[0] / "production" / "candidates" / parent["candidate_id"] / "candidate_pipeline.py"
            assert parent["candidate_pipeline_code"] == parent_path.read_text(encoding="utf-8")
            assert request["approved_inputs"]["feature_cols"] == recipe["feature_cols"]
            assert request["approved_inputs"]["feature_available_on"] == recipe.get("feature_available_on", {})
            assert request["approved_inputs"]["history_policy"] == recipe.get("history_policy")
            baseline = parent["strongest_baseline_detail"]
            assert baseline["id"] == parent["strongest_baseline"]
            assert baseline["metric"] == parent["primary_metric"]
            assert baseline["score"] - parent["metrics"][baseline["metric"]] == pytest.approx(
                parent["metrics"]["baseline_gain"],
            )
            assert baseline["formula"]
            assert parent["gate_gaps"].keys() == recipe["gate"].keys() | recipe["secondary_gates"].keys()
            assert parent["worst_fold"] in parent["error_diagnostics"]["by_fold"]
            for diagnosis in parent["error_diagnostics"]["by_fold"].values():
                assert "mean_residual" in diagnosis
                assert diagnosis["target_quantile_bias"]
            for row in request["anchor_screen"]["leaderboard"]:
                for fold in row.get("folds", ()):
                    assert fold["strongest_baseline_detail"]["score"] == fold["baseline_score"]
                    assert "mean_residual" in fold["error_diagnostics"]
                    assert fold["gate_gaps"]
            for row in request["diversity_champions"]["results"]:
                assert "candidate_pipeline_code" not in row
                assert row["gate_gaps"]


def _assert_full_search(report, folds):
    assert report["stage"] == "search"
    assert "confirmation" not in report
    assert [fold["fold_id"] for fold in report["folds"]] == folds
    assert report["selected_feature_subset"] == "all_features"
    assert report["reproducibility"]["max_error"] <= 1e-12
    for fold_id in folds:
        checks = {check["check"]: check["passed"] for check in report["leakage_checks"]["checks"]
                  if check["fold_id"] == fold_id}
        assert LEAKAGE_PROBES <= checks.keys()
        assert all(checks[probe] for probe in LEAKAGE_PROBES)


def test_scripted_real_screen_and_single_confirmation(registered_case, monkeypatch):
    _guard_holdout(registered_case, monkeypatch)
    quick_fits, searches, confirmed = [], [], []
    actual_batches = kitchen.run_candidate_batches
    actual_screen = referee.quick_screen_candidate
    actual_development = referee.run_development
    actual_confirmation_folds = referee.make_confirmation_folds
    private_fold_builds = []

    def observe_batches(source, train, batches, target, context, **kwargs):
        if kwargs.get("verify_parity") is False:
            assert tuple(train.columns[:len(FEATURES)]) == FEATURES
            assert PRIVATE_CATEGORY not in set(train["channel"])
            for evaluation, history_context in batches:
                assert tuple(evaluation.columns) == (*FEATURES, "origin")
                assert PRIVATE_CATEGORY not in set(evaluation["channel"])
                assert PRIVATE_CATEGORY not in set(history_context["history_df"]["channel"])
            quick_fits.append(len(batches))
        return actual_batches(source, train, batches, target, context, **kwargs)

    anchor_calls = []

    def observe_anchor(*args, **kwargs):
        anchor_calls.append((kwargs["family_id"], kwargs["fold_id"]))
        return actual_screen(*args, **kwargs)

    def observe_development(candidate_path, recipe, development, output_dir, **kwargs):
        assert bool(kwargs["evaluate_confirmation"]) == (kwargs.get("search_run_dir") is not None)
        report = actual_development(candidate_path, recipe, development, output_dir, **kwargs)
        if kwargs["evaluate_confirmation"]:
            confirmed.append((kwargs["search_run_dir"], report))
        else:
            searches.append((Path(output_dir), report))
        return report

    def observe_confirmation_folds(frame, recipe):
        assert PRIVATE_CATEGORY in set(frame["channel"])
        private_fold_builds.append(True)
        return actual_confirmation_folds(frame, recipe)

    monkeypatch.setattr(kitchen, "run_candidate_batches", observe_batches)
    monkeypatch.setattr(referee, "quick_screen_candidate", observe_anchor)
    monkeypatch.setattr(referee, "run_development", observe_development)
    monkeypatch.setattr(referee, "make_confirmation_folds", observe_confirmation_folds)
    transport = RecordingTransport([_wildcard()])
    result = _run(registered_case, transport, rounds=0)

    assert len(transport.contexts) == 1
    _assert_clean_requests(transport, registered_case)
    all_families = {*STANDARD_FAMILIES, "llm_wildcard"}
    assert result["anchor_screen"]["anchor_fold_ids"] == ["early", "late"]
    leaders = result["anchor_screen"]["leaderboard"]
    assert {row["family_id"] for row in leaders if row["status"] == "screened"} == all_families
    assert all(row["worst_fold"] in {"early", "late"} for row in leaders)
    assert all(row["folds"][0]["error_diagnostics"]["target_quantile_bias"] for row in leaders)
    correlations = result["anchor_screen"]["pairwise_error_correlations"]
    assert set(correlations) == all_families
    for family, row in correlations.items():
        assert set(row) == all_families
        assert row[family] == pytest.approx(1)
        for other, value in row.items():
            assert -1 <= value <= 1
            assert value == pytest.approx(correlations[other][family])
    assert len(anchor_calls) == len(quick_fits) == 12
    assert set(anchor_calls) == {(family, fold) for family in all_families for fold in ("early", "late")}
    for _, report in searches:
        _assert_full_search(report, ["early", "middle", "late"])
    blend, = [report for _, report in searches if "blend_weights" in report["folds"][0]]
    for fold in blend["folds"]:
        weights = fold["blend_weights"]
        values = list(weights.values()) if isinstance(weights, dict) else weights
        assert 2 <= len(values) <= 3
        assert all(0 <= weight <= 1 for weight in values)
        assert sum(values) == pytest.approx(1, abs=1e-12)

    assert private_fold_builds == [True]
    (selected_run, confirmation), = confirmed
    search_by_dir = dict(searches)
    qualified = [report["metrics"]["mae"] for _, report in searches if report["search_qualified"]]
    assert search_by_dir[Path(selected_run)]["metrics"]["mae"] == pytest.approx(min(qualified))
    assert confirmation["confirmation"]["passed"]
    assert confirmation["deployment_recommendation"] == "deploy_ml"
    assert result["ready_for_holdout"]
    ablations = result["search_ablations"]
    assert ablations["candidate_id"] == result["confirmation_promotion"]["winner_id"]
    assert ablations["all_features"] == search_by_dir[Path(selected_run)]["metrics"]
    without_noise = ablations["subsets"]["no_noise"]
    assert without_noise["status"] == "measured"
    assert without_noise["masked_feature_cols"] == ["noise"]
    _assert_full_search({**without_noise, "leakage_checks": without_noise["leakage_check"],
                         "stage": "search", "selected_feature_subset": "all_features"}, ["early", "middle", "late"])
    assert without_noise["all_features_gain"] == pytest.approx(
        without_noise["metrics"]["mae"] - ablations["all_features"]["mae"]
    )
    assert not (registered_case[0] / "ledger" / "holdouts").exists()


def test_stage_three_replaces_target_loss_and_weights_with_causal_pipeline(registered_case, monkeypatch):
    _guard_holdout(registered_case, monkeypatch)
    root, recipe_path, development, _, _ = registered_case
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe.update(history_policy="rolling_observed", history_max_origins=14,
                  feature_available_on={"noise": "noise_on"})
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    frame = pd.read_csv(development)
    frame["outcome"] += 0.9 * np.arange(len(frame))
    frame["noise_on"] = frame["origin"]
    frame.to_csv(development, index=False)
    fold_runner = referee._candidate_fold
    ablated_folds = []

    def observe_ablation(source, full, fold, parsed, features, baseline):
        if parsed.masked_feature_cols:
            assert parsed.masked_feature_cols == ("noise",)
            assert tuple(features) == FEATURES
            assert full[["noise", "noise_on"]].isna().all().all()
            assert PRIVATE_CATEGORY not in set(full["channel"])
            ablated_folds.append(fold.fold_id)
        return fold_runner(source, full, fold, parsed, features, baseline)

    monkeypatch.setattr(referee, "_candidate_fold", observe_ablation)

    def proposals():
        yield _wildcard()
        request = json.loads(transport.contexts[-1].messages[-1][1])
        yield _causal_residual_repair(request["repair_parent"]["family_id"])

    transport = RecordingTransport(proposals())
    result = _run(registered_case, transport, rounds=1)

    _assert_clean_requests(transport, registered_case)
    decision, = result["error_driven_repair"]["rounds"]
    assert (decision["decision"], decision["reason"]) == ("keep", "primary_improved")
    candidate_id = decision["result"]["candidate_id"]
    family_id = decision["result"]["family_id"]
    source = root / "production" / "candidates" / candidate_id / "candidate_pipeline.py"
    assert source.read_text(encoding="utf-8") == _causal_residual_repair(family_id)["candidate_pipeline_code"]
    report = json.loads((root / "production" / "search" / candidate_id / "report.json").read_text(encoding="utf-8"))
    _assert_full_search(report, ["early", "middle", "late"])
    assert report["metrics"]["mae"] < decision["parent_primary_score"]
    assert candidate_id in result["convex_blend"]["component_ids"]
    assert ablated_folds == ["early", "middle", "late"]
    assert not (root / "ledger" / "holdouts").exists()


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "ranking"])
def test_each_standard_family_emits_valid_source_for_every_task(registered_case, task):
    recipe = json.loads(registered_case[1].read_text(encoding="utf-8"))
    recipe["task"] = task
    recipe.pop("secondary_gates")
    if task == "ranking":
        recipe["gate"] = {"mean_min": 0.7, "worst_min": 0.5, "min_gain": 0.05}
    parsed = parse_recipe(recipe)
    for family in STANDARD_FAMILIES:
        kitchen.validate_candidate(build_standard_family_source(family, parsed, FEATURES))


@pytest.mark.parametrize("split_mode", ["chronological", "group_kfold"])
def test_convex_weights_are_fitted_on_internal_oof_predictions_only(split_mode):
    rows = np.arange(72)
    train = pd.DataFrame({"signal": 1.0 + (rows % 12), "outcome": 3.0 * (1 + rows % 12)})
    raw_recipe = {
        "task": "regression", "target_col": "outcome", "feature_cols": ["signal"],
        "holdout_sha256": "a" * 64, "gate": {"mean_max": 3, "worst_max": 4, "min_gain": 1},
        "split_mode": split_mode, "seed": 17,
    }
    if split_mode == "chronological":
        dates = pd.date_range("2025-01-01", periods=76, tz="UTC")
        train = train.assign(origin=dates[:72], available_on=dates[:72], target_on=dates[:72])
        evaluation = pd.DataFrame({"signal": [3.0, 4.0, 5.0, 6.0], "origin": dates[72:]})
        raw_recipe.update(
            origin_col="origin", target_on_col="target_on", available_on_col="available_on",
            holdout_start="2025-03-14",
            folds=[{"train_end": "2025-02-20", "validation_start": "2025-02-21",
                    "validation_end": "2025-02-28"}],
        )
        fit_boundary = "max(train_df['target_on'].max(), train_df['available_on'].max())"
        check_boundary = "model_state[1] < eval_df['origin'].min()"
    else:
        train["batch"] = rows // 6
        evaluation = pd.DataFrame({"signal": [3.0, 4.0, 5.0, 6.0], "batch": [12, 12, 13, 13]})
        raw_recipe.update(n_splits=3, group_col="batch")
        fit_boundary = "set(train_df['batch'])"
        check_boundary = "not model_state[1].intersection(eval_df['batch'])"
    parsed = parse_recipe(raw_recipe)

    def component(offset):
        return dedent(f"""
            def fit(train_df, target_col, context):
                center = float((train_df[target_col] - 3.0 * train_df["signal"]).mean())
                return center, {fit_boundary}

            def predict(eval_df, model_state, context):
                assert "outcome" not in eval_df.columns
                assert {check_boundary}
                return 3.0 * eval_df["signal"].to_numpy() + model_state[0] + {offset}
        """)

    source = build_convex_blend_source([component(-2.0), component(2.0)], parsed,
                                       component_ids=["undershoots", "overshoots"])
    result = kitchen.run_candidate(source, train, evaluation, "outcome", referee.candidate_context(parsed))
    assert result.parity_max_error <= 1e-12
    assert result.predictions == pytest.approx(3.0 * evaluation["signal"].to_numpy(), abs=1e-9)


def test_convex_history_supports_an_allowlisted_subset_with_a_shared_clock(registered_case):
    recipe = json.loads(registered_case[1].read_text(encoding="utf-8"))
    recipe.update(
        history_policy="rolling_observed", history_feature_cols=["signal"],
        feature_available_on={"signal": "published", "noise": "published"},
    )
    parsed = parse_recipe(recipe)
    sources = [_repair("square", 2)["candidate_pipeline_code"], _repair("cube", 3)["candidate_pipeline_code"]]
    namespace = {}
    exec(build_convex_blend_source(sources, parsed), namespace)

    date = pd.Timestamp("2025-01-01", tz="UTC")
    history = pd.DataFrame({
        "origin": [date], "target_on": [date], "available_on": [date],
        "published": [date], "signal": [1.0], "outcome": [2.0],
    })
    visible = namespace["blend_history_before"](history, date + pd.Timedelta(days=1), limited=False)
    pd.testing.assert_frame_equal(visible, history)
    standard = {}
    exec(build_standard_family_source("linear_regularized", parsed), standard)
    pd.testing.assert_frame_equal(standard["history_before"](history, date + pd.Timedelta(days=1)), history)


@pytest.mark.parametrize("limit", [-1, 6, True, 1.5])
def test_repair_round_limit_is_validated_before_any_api_call(limit):
    transport = RecordingTransport([])
    with pytest.raises(ValueError):
        production.ProductionOrchestrator(transport, prompts_dir=PROMPTS, max_repair_rounds=limit)
    assert transport.contexts == []


@pytest.mark.parametrize("cap", [-1, True, 1.5])
def test_total_design_cap_rejects_invalid_values_before_sending(cap):
    transport = RecordingTransport([])
    with pytest.raises(ValueError, match="max_total_design_calls"):
        production.ProductionOrchestrator(transport, prompts_dir=PROMPTS, max_total_design_calls=cap)
    assert transport.contexts == []


@pytest.fixture
def controlled_referee(monkeypatch):
    """Keep every orchestration decision real while controlling evaluator outcomes."""
    scores = {
        "lightgbm": 1.0, "xgboost": 1.2, "catboost": 1.8,
        "hist_gbdt": 2.0, "linear_regularized": 2.1, "llm_wildcard": 2.4,
    }
    outcomes = {
        "square_signal": (0.8, True), "cube_signal": (0.9, True),
        "convex_blend": (1.1, True), "confirmation": (1.2, False),
    }
    anchor_calls, full_calls, confirmation_calls = [], [], []

    def diagnostics(score):
        return {"mean_residual": -score, "target_quantile_bias": [
            {"interval": "lower_quartile", "mean_residual": score},
            {"interval": "upper_quartile", "mean_residual": -score},
        ]}

    def quick_screen(candidate_path, recipe, development, **kwargs):
        family_id = kwargs["family_id"]
        fold_id = kwargs["fold_id"]
        anchor_calls.append((family_id, fold_id))
        assert kwargs["include_prediction_errors"]
        score = scores[family_id]
        baseline = outcomes.get("baseline", 12.0)
        return {
            "stage": "quick_screen", "task": "regression", "fold_id": fold_id,
            "primary_metric": "mae", "primary_score": score,
            "strongest_baseline": "constant_median", "baseline_score": baseline,
            "gain": baseline - score, "elapsed_seconds": 0.01,
            "metrics": {"mae": score, "rmse": score + 0.1},
            "error_diagnostics": diagnostics(score),
            "prediction_errors": [-score, 0, score, 2 * score],
        }

    def full_evaluate(candidate_path, recipe, development, output_dir, **kwargs):
        source = Path(candidate_path).read_text(encoding="utf-8")
        registered = json.loads(Path(recipe).read_text(encoding="utf-8"))
        gate, secondary_gates = registered["gate"], registered["secondary_gates"]
        baseline = outcomes.get("baseline", 12.0)
        family_id = kwargs["family_id"]
        candidate_id = kwargs["candidate_id"]
        confirmation = kwargs["evaluate_confirmation"]
        repair = next((key for key in ("square_signal", "cube_signal") if key in source), None)
        if confirmation:
            confirmation_calls.append((candidate_id, kwargs["search_run_dir"]))
            key = "confirmation"
        elif family_id == "convex_blend":
            repair = None
            key = "convex_blend"
        else:
            key = repair or family_id
        score, rmse_passes = outcomes.get(key, (scores.get(family_id), True))
        if not confirmation:
            full_calls.append((candidate_id, family_id, repair))
        overrides = outcomes.get("overrides", {}).get(key, {})
        worst_mae = overrides.get("worst_fold_mae", score)
        other_mae = (3 * score - worst_mae) / 2
        rmse = overrides.get("rmse", score + 0.1 if rmse_passes else secondary_gates["rmse_max"] + 1)
        bias = overrides.get("max_quantile_abs_bias", score)
        gain = overrides.get("baseline_gain", baseline - score)
        fold_ids = (PRIVATE_FOLD,) if confirmation else ("early", "middle", "late")
        fold_mae = (score,) if confirmation else (other_mae, other_mae, worst_mae)
        folds = [{"fold_id": fold, "metrics": {"mae": value, "error_diagnostics": diagnostics(value)}}
                 for fold, value in zip(fold_ids, fold_mae, strict=True)]
        checks = [{"fold_id": fold, "check": probe, "passed": True, "max_error": 0.0}
                  for fold in fold_ids for probe in sorted(LEAKAGE_PROBES)
                  if probe != overrides.get("missing_probe")]
        leakage = {"passed": True, "max_error": 0.0, "checks": checks}
        parity = {"passed": True, "max_error": overrides.get("parity", 0.0)}
        secondary_results = {"rmse_max": rmse <= secondary_gates["rmse_max"],
                             "max_quantile_abs_bias": bias <= secondary_gates["max_quantile_abs_bias"]}
        qualifies = (score <= gate["mean_max"] and worst_mae <= gate["worst_max"]
                     and gain >= gate["min_gain"] and all(secondary_results.values()))
        report = {
            "stage": "confirmation" if confirmation else "search",
            "task": "regression", "status": "QUALIFIED", "primary_metric": "mae",
            "family_id": family_id, "strongest_baseline": "constant_median",
            "baselines": {"constant_median": {"mae": baseline}}, "gate": gate,
            "search_qualified": overrides.get("search_qualified", qualifies), "selected_feature_subset": "all_features",
            "metrics": {"mae": score, "rmse": rmse, "worst_fold_mae": worst_mae,
                        "max_quantile_abs_bias": bias, "baseline_gain": gain},
            "error_diagnostics": {"by_fold": {fold: diagnostics(value)
                                              for fold, value in zip(fold_ids, fold_mae, strict=True)}},
            "folds": folds, "worst_fold": fold_ids[-1],
            "secondary_gate_results": secondary_results,
            "leakage_check": leakage, "leakage_checks": leakage, "reproducibility": parity,
            "deployment_recommendation": "deploy_ml" if confirmation and qualifies
            else "hold_needs_data_or_enrichment",
        }
        if confirmation:
            report["confirmation"] = {**report, "evaluated": True, "passed": qualifies}
        else:
            assert kwargs.get("search_run_dir") is None and kwargs.get("shared_features_only") is True
        run_path = Path(output_dir)
        run_path.mkdir(parents=True)
        (run_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return report

    monkeypatch.setattr(referee, "quick_screen_candidate", quick_screen)
    monkeypatch.setattr(referee, "run_development", full_evaluate)
    monkeypatch.setattr(referee, "measure_search_ablations", lambda *_: {"subsets": {}})
    monkeypatch.setattr(production, "installed_runtime_modules", tuple)
    return scores, outcomes, anchor_calls, full_calls, confirmation_calls


@pytest.mark.parametrize(("second_outcome", "blend_score", "reason"), [
    ((2.2, True), 0.8, "primary_did_not_improve"),
    ((2.1, True), 0.8, "primary_did_not_improve"),
    ((0.7, False), 0.65, "broken_passed_secondary_gate"),
])
def test_diversity_and_repairs_use_measured_search_scores(
    registered_case, controlled_referee, second_outcome, blend_score, reason,
):
    _, outcomes, _, full_calls, confirmations = controlled_referee
    outcomes.update(cube_signal=second_outcome, convex_blend=(blend_score, True))
    transport = RecordingTransport([_wildcard(), _repair("square_signal", 2),
                                    _repair("cube_signal", 3, family="linear_regularized")])
    result = _run(registered_case, transport)

    _assert_clean_requests(transport, registered_case)
    assert len(transport.contexts) == 3
    base = [(family, repair) for _, family, repair in full_calls if family != "convex_blend"]
    assert base[:3] == [("lightgbm", None), ("xgboost", None), ("linear_regularized", None)]
    assert base[3:] == [("lightgbm", "square_signal"), ("linear_regularized", "cube_signal")]
    assert [round_result["decision"] for round_result in result["error_driven_repair"]["rounds"]] == ["keep", "drop"]
    assert result["error_driven_repair"]["rounds"][1]["reason"] == reason
    (winner_id, winning_search), = confirmations
    assert winner_id == result["confirmation_promotion"]["winner_id"]
    target = "convex_blend" if blend_score < 0.8 else next(
        candidate_id for candidate_id, _, repair in full_calls if repair == "square_signal"
    )
    assert winner_id == target
    assert winning_search is not None
    assert not result["ready_for_holdout"]


@pytest.mark.parametrize("rounds", range(6))
def test_requested_repair_rounds_run_within_their_call_budget(registered_case, controlled_referee, rounds):
    _, outcomes, _, _, _ = controlled_referee
    outcomes.update(square_signal=(3.0, True), cube_signal=(3.0, True))
    repair_families = ["lightgbm", "linear_regularized", "xgboost", "linear_regularized", "lightgbm"]
    transport = RecordingTransport([_wildcard(), *[
        _repair("square_signal", 2, family=family) for family in repair_families[:rounds]
    ]])

    result = _run(registered_case, transport, rounds=rounds)

    assert result["budget"]["max_repair_rounds"] == rounds
    assert result["budget"]["max_design_calls"] == max(3, 1 + rounds)
    assert result["budget"]["max_total_design_calls"] == result["budget"]["max_design_calls"]
    assert len(transport.contexts) == 1 + rounds
    assert [entry["decision"] for entry in result["error_driven_repair"]["rounds"]] == ["drop"] * rounds


@pytest.mark.parametrize(("exception_name", "opt_in", "retry"), [
    ("IndexError", True, True),
    ("KeyError", True, True),
    ("ValueError", True, True),
    ("ValueError", False, False),
    ("TypeError", True, False),
])
def test_repair_runtime_retry_uses_candidate_stack_without_row_values(
    registered_case, controlled_referee, monkeypatch, exception_name, opt_in, retry,
):
    private_value = "private-worker-fit-value"
    crash = _design("lightgbm", f"""
        def broken_lookup(train_df, target_col):
            raise {exception_name}(train_df[target_col].iloc[0])

        def fit(train_df, target_col, context):
            return broken_lookup(train_df, target_col)

        def predict(eval_df, model_state, context):
            return eval_df["signal"].to_numpy()
    """)
    original = referee.run_development

    def evaluate_candidate(candidate_path, *args, **kwargs):
        source = candidate_path.read_text(encoding="utf-8")
        if "broken_lookup" in source:
            # Use the isolated worker to exercise its protocol and capture the actual stack.
            train = pd.DataFrame({"signal": [1.0], "outcome": [private_value]})
            kitchen.run_candidate(source, train, train[["signal"]], "outcome", {})
        return original(candidate_path, *args, **kwargs)

    monkeypatch.setattr(referee, "run_development", evaluate_candidate)
    transport = RecordingTransport([_wildcard(), crash, _repair("square_signal", 2)])
    result = _run(registered_case, transport, rounds=1, retry_runtime_errors=opt_in)

    decision, = result["error_driven_repair"]["rounds"]
    assert len(transport.contexts) == (3 if retry else 2)
    assert decision["decision"] == ("keep" if retry else "drop")
    if retry:
        call_history = result["design_calls"]
        assert [(call["attempt"], call["status"]) for call in call_history[1:]] == [
            (1, "runtime_failed"), (2, "accepted"),
        ]
        request = json.loads(transport.contexts[-1].messages[-1][1])["runtime_failure"]
        assert request["candidate_pipeline_code"] == crash["candidate_pipeline_code"]
        trace = request["candidate_traceback"]
        assert 'File "candidate_pipeline.py", line 6, in fit' in trace
        assert 'File "candidate_pipeline.py", line 3, in broken_lookup' in trace
        assert f"raise {exception_name}(train_df[target_col].iloc[0])" in trace
        assert trace.endswith(exception_name)
        assert trace == decision["runtime_retry"]["failed_candidate"]["candidate_traceback"]
        assert private_value not in trace and private_value not in json.dumps(result)
    else:
        assert decision["reason"] == "search_failed"
        assert "runtime_retry" not in decision


@pytest.fixture
def controlled_runtime_failure(controlled_referee, monkeypatch):
    original = referee.run_development

    def evaluate_candidate(candidate_path, *args, **kwargs):
        if "crash_marker" in candidate_path.read_text(encoding="utf-8"):
            raise kitchen.KitchenExecutionError("Candidate failed inside the kitchen (ValueError).",
                                                candidate_traceback="Traceback (most recent call last):\nValueError")
        return original(candidate_path, *args, **kwargs)

    monkeypatch.setattr(referee, "run_development", evaluate_candidate)


@pytest.mark.parametrize(("cap", "rounds_finished", "stop_reason"), [
    (3, 1, "total_call_cap"),
    (4, 2, "completed"),
])
def test_total_design_cap_counts_a_runtime_retry_without_spending_a_repair_round(
    registered_case, controlled_runtime_failure, cap, rounds_finished, stop_reason,
):
    transport = RecordingTransport([
        _wildcard(), _repair("crash_marker", 2), _repair("square_signal", 2),
        _repair("cube_signal", 3, family="linear_regularized"),
    ])
    result = _run(registered_case, transport, rounds=2, max_wildcard_calls=1,
                  retry_runtime_errors=True, max_total_design_calls=cap)

    repair = result["error_driven_repair"]
    assert result["budget"]["max_total_design_calls"] == cap
    assert repair["requested_rounds"] == 2
    assert repair["completed_rounds"] == rounds_finished
    assert repair["retries_used"] == 1
    assert repair["stop_reason"] == stop_reason
    assert [item["round"] for item in repair["rounds"]] == list(range(1, rounds_finished + 1))
    assert [item["decision"] for item in repair["rounds"]] == ["keep"] * rounds_finished
    calls = result["design_calls"]
    assert len(transport.contexts) == len(calls) == cap
    assert [call.get("runtime_retry", False) for call in calls] == [False, False, True, False][:cap]
    assert calls[1]["status"] == "runtime_failed"


def test_total_design_cap_applies_before_a_reserved_runtime_retry(registered_case, controlled_runtime_failure):
    transport = RecordingTransport([_wildcard(), _repair("crash_marker", 2)])
    result = _run(registered_case, transport, rounds=2, retry_runtime_errors=True, max_total_design_calls=2)

    repair = result["error_driven_repair"]
    assert len(transport.contexts) == len(result["design_calls"]) == 2
    assert repair["retries_used"] == 0
    assert repair["completed_rounds"] == 1
    assert repair["stop_reason"] == "total_call_cap"


def test_only_one_runtime_retry_is_available_across_all_repair_rounds(
    registered_case, controlled_runtime_failure,
):
    crash = _repair("crash_marker", 2)
    transport = RecordingTransport([
        _wildcard(), crash, _repair("square_signal", 2), {**crash, "family_id": "linear_regularized"},
        _repair("cube_signal", 3, family="xgboost"), _repair("cube_signal", 3, family="linear_regularized"),
    ])
    result = _run(registered_case, transport, rounds=4, retry_runtime_errors=True)

    decisions = result["error_driven_repair"]["rounds"]
    assert [entry["round"] for entry in decisions] == [1, 2, 3, 4]
    assert ["runtime_retry" in entry for entry in decisions] == [True, False, False, False]
    assert decisions[1]["reason"] == "search_failed"
    assert len(transport.contexts) == result["budget"]["max_design_calls"] == 6


def test_reserved_runtime_call_can_retry_the_final_normal_repair(
    registered_case, controlled_runtime_failure,
):
    crash = _repair("crash_marker", 2, family="linear_regularized")
    transport = RecordingTransport([_wildcard(), _repair("square_signal", 2), crash,
                                    _repair("cube_signal", 3, family="linear_regularized")])
    result = _run(registered_case, transport, retry_runtime_errors=True)

    first, second = result["error_driven_repair"]["rounds"]
    assert first["decision"] == second["decision"] == "keep"
    assert len(transport.contexts) == result["budget"]["max_design_calls"] == 4
    assert [call.get("runtime_retry", False) for call in result["design_calls"]] == [False, False, False, True]
    assert second["runtime_retry"]["failed_candidate"]["status"] == "search_failed"


@pytest.mark.parametrize("runtime_retry", [False, True])
def test_repair_static_retry_spends_the_remaining_api_budget(registered_case, controlled_referee, runtime_retry):
    _, _, _, full_calls, _ = controlled_referee
    invalid_repair = _design("lightgbm", """
        import os

        def repair_features(features, frame, context):
            return features
    """)
    transport = RecordingTransport([_wildcard(), invalid_repair, _repair("square_signal", 2),
                                    _repair("cube_signal", 3, family="linear_regularized")])
    result = _run(registered_case, transport, retry_runtime_errors=runtime_retry)
    _assert_clean_requests(transport, registered_case)
    assert len(transport.contexts) == 3
    assert result["budget"]["max_design_calls"] == 3 + int(runtime_retry)
    assert [repair for _, _, repair in full_calls if repair] == ["square_signal"]
    assert [entry["decision"] for entry in result["error_driven_repair"]["rounds"]] == ["keep"]
    if runtime_retry:
        assert result["error_driven_repair"]["stop_reason"] == "repair_budget_exhausted"


def test_repair_with_better_mean_can_blend_but_cannot_promote_when_worst_fold_fails(
    registered_case, controlled_referee,
):
    scores, outcomes, _, _, confirmations = controlled_referee
    scores.update({family: score + 3.0 for family, score in scores.items()})
    outcomes.update(square_signal=(3.0, True), convex_blend=(3.9, True),
                    overrides={"square_signal": {"worst_fold_mae": 8.0}})
    result = _run(registered_case, RecordingTransport([_wildcard(), _repair("square_signal", 2)]), rounds=1)

    decision, = result["error_driven_repair"]["rounds"]
    assert decision["repair_primary_score"] < decision["parent_primary_score"]
    assert decision["decision"] == "keep"
    assert not decision["result"]["search_qualified"]
    assert decision["result"]["candidate_id"] in result["convex_blend"]["component_ids"]
    assert [candidate_id for candidate_id, _ in confirmations] == ["convex_blend"]


@pytest.mark.parametrize("repaired_rmse", [8.0, 9.0, 9.1])
def test_already_failed_rmse_gate_does_not_block_an_improving_repair(
    registered_case, controlled_referee, repaired_rmse,
):
    _, outcomes, _, _, confirmations = controlled_referee
    outcomes["overrides"] = {"lightgbm": {"rmse": 9.0}, "square_signal": {"rmse": repaired_rmse}}
    result = _run(registered_case, RecordingTransport([_wildcard(), _repair("square_signal", 2)]), rounds=1)

    repair, = result["error_driven_repair"]["rounds"]
    assert (repair["decision"], repair["reason"]) == ("keep", "primary_improved")
    assert repair["repair_primary_score"] < repair["parent_primary_score"]
    assert repair["result"]["secondary_gate_results"]["rmse_max"] is False
    assert result["convex_blend"]["component_ids"] == [repair["result"]["candidate_id"], "xgboost"]
    assert [candidate_id for candidate_id, _ in confirmations] == ["convex_blend"]


@pytest.fixture
def large_scale_case(registered_case, controlled_referee):
    recipe_path = registered_case[1]
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe["gate"] = {"mean_max": 200_000, "worst_max": 300_000, "min_gain": 100_000}
    recipe["secondary_gates"] = {"rmse_max": 300_000, "max_quantile_abs_bias": 400_000}
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    scores, outcomes, _, _, _ = controlled_referee
    scores.update({family: 265_000 + 1_000 * index for index, family in enumerate(scores)})
    scores["linear_regularized"] = 265_500  # The second repair occupies the complementary partner's slot.
    outcomes.update(baseline=500_000, square_signal=(194_000, True), cube_signal=(211_000, True),
                    convex_blend=(185_000, True), confirmation=(190_000, True))
    outcomes["overrides"] = {
        "lightgbm": {"rmse": 329_000}, "linear_regularized": {"rmse": 322_000},
        "square_signal": {"rmse": 342_000}, "cube_signal": {"rmse": 335_000},
        "convex_blend": {"rmse": 299_000},
    }
    return registered_case


def test_blend_builds_from_both_kept_repairs_that_still_miss_rmse(large_scale_case, controlled_referee, monkeypatch):
    _guard_holdout(large_scale_case, monkeypatch)
    _, _, _, _, confirmations = controlled_referee
    transport = RecordingTransport([_wildcard(), _repair("square_signal", 2),
                                    _repair("cube_signal", 3, family="linear_regularized")])
    result = _run(large_scale_case, transport)

    tree, non_tree = result["error_driven_repair"]["rounds"]
    assert tree["decision"] == non_tree["decision"] == "keep"
    assert (tree["parent_primary_score"], tree["repair_primary_score"]) == (265_000, 194_000)
    parent = next(row for row in result["diversity_champions"]["results"] if row["candidate_id"] == tree["parent_id"])
    assert parent["metrics"]["rmse"] == 329_000
    assert tree["result"]["metrics"]["rmse"] == 342_000
    assert all(not repair["result"]["search_qualified"] for repair in (tree, non_tree))
    blend = result["convex_blend"]
    assert blend["component_ids"] == [repair["result"]["candidate_id"] for repair in (tree, non_tree)]
    blend_source = (large_scale_case[0] / "production" / "candidates" / "convex_blend" /
                    "candidate_pipeline.py").read_text(encoding="utf-8")
    assert "square_signal" in blend_source and "cube_signal" in blend_source
    assert blend["result"]["metrics"]["mae"] == 185_000
    assert blend["result"]["metrics"]["rmse"] == 299_000
    assert blend["result"]["search_qualified"]
    assert [candidate_id for candidate_id, _ in confirmations] == ["convex_blend"]


def test_repair_cannot_break_an_already_passed_rmse_gate(large_scale_case, controlled_referee):
    _, outcomes, _, _, _ = controlled_referee
    outcomes["overrides"]["lightgbm"]["rmse"] = 280_000
    outcomes["overrides"]["square_signal"]["rmse"] = 315_000
    transport = RecordingTransport([_wildcard(), _repair("square_signal", 2)])
    result = _run(large_scale_case, transport, rounds=1)

    repair, = result["error_driven_repair"]["rounds"]
    assert (repair["parent_primary_score"], repair["repair_primary_score"]) == (265_000, 194_000)
    assert (repair["decision"], repair["reason"]) == ("drop", "broken_passed_secondary_gate")
    assert repair["broken_secondary_gates"] == ["rmse_max"]
    assert result["convex_blend"]["component_ids"] == ["lightgbm", "linear_regularized"]


def test_second_repair_uses_current_kept_source_when_no_other_champion_is_safe(
    registered_case, controlled_referee,
):
    _, outcomes, _, _, confirmations = controlled_referee
    outcomes["cube_signal"] = (0.7, False)
    outcomes["overrides"] = {
        "lightgbm": {"rmse": 9.0}, "square_signal": {"rmse": 8.5}, "cube_signal": {"rmse": 8.0},
        "xgboost": {"missing_probe": "future_mutation"}, "linear_regularized": {"parity": 2e-12},
    }
    transport = RecordingTransport([_wildcard(), _repair("square_signal", 2), _repair("cube_signal", 3)])
    result = _run(registered_case, transport)

    _assert_clean_requests(transport, registered_case)
    first, second = result["error_driven_repair"]["rounds"]
    assert first["decision"] == second["decision"] == "keep"
    assert second["parent_id"] == first["result"]["candidate_id"]
    posted_parent = json.loads(transport.contexts[-1].messages[-1][1])["repair_parent"]
    assert posted_parent["candidate_pipeline_code"] == _repair("square_signal", 2)["candidate_pipeline_code"]
    assert result["convex_blend"]["status"] == "insufficient_safe_components"
    assert confirmations == []


@pytest.mark.parametrize("rounds", [1, 2])
def test_qualified_champion_or_earlier_kept_repair_remains_eligible(
    registered_case, controlled_referee, rounds,
):
    _, outcomes, _, _, confirmations = controlled_referee
    outcomes.update(lightgbm=(4.1, True), square_signal=(3.8, True), cube_signal=(3.1, True))
    latest_repair = "square_signal" if rounds == 1 else "cube_signal"
    outcomes["overrides"] = {
        "xgboost": {"missing_probe": "future_mutation"},
        "linear_regularized": {"parity": 2e-12},
        latest_repair: {"worst_fold_mae": 7.0},
    }
    transport = RecordingTransport([_wildcard(), _repair("square_signal", 2), _repair("cube_signal", 3)])
    result = _run(registered_case, transport, rounds=rounds)

    decisions = result["error_driven_repair"]["rounds"]
    assert [decision["decision"] for decision in decisions] == ["keep"] * rounds
    assert not decisions[-1]["result"]["search_qualified"]
    active_id = decisions[-1]["result"]["candidate_id"]
    assert result["convex_blend"]["component_ids"] == [active_id]
    eligible_id = decisions[-1]["parent_id"]
    assert result["convex_blend"]["best_single"]["candidate_id"] == eligible_id
    assert [candidate_id for candidate_id, _ in confirmations] == [eligible_id]


@pytest.mark.parametrize(("parent_value", "repair_value", "breaks_passed_gate"), [
    (0.6, 0.65, False), (0.6, 0.59, False), (0.6, None, False),
    (0.7, 0.7 - 1e-14, True), (0.7, None, True), (0.8, 0.7, False), (None, 0.6, False),
])
def test_secondary_min_gate_comparison_preserves_qualification(parent_value, repair_value, breaks_passed_gate):
    recipe = parse_recipe({
        "task": "binary", "target_col": "outcome", "holdout_sha256": "a" * 64,
        "split_mode": "stratified_kfold", "n_splits": 3,
        "gate": {"mean_max": 0.3, "worst_max": 0.4, "min_gain": 0.05}, "secondary_gates": {"pr_auc_min": 0.7},
    })
    parent, repair = ({"metrics": {"pr_auc": value}} for value in (parent_value, repair_value))
    broken = production._broken_passed_secondary_gates(recipe, parent, repair)
    assert broken == (["pr_auc_min"] if breaks_passed_gate else [])


@pytest.mark.parametrize("failure", [
    {"missing_probe": "future_mutation"},
    {"parity": 2e-12},
])
def test_repair_needs_all_probes_and_parity(registered_case, controlled_referee, failure):
    _, outcomes, _, _, confirmations = controlled_referee
    outcomes["overrides"] = {"square_signal": failure}
    result = _run(registered_case, RecordingTransport([_wildcard(), _repair("square_signal", 2)]), rounds=1)

    repair, = result["error_driven_repair"]["rounds"]
    assert (repair["decision"], repair["reason"]) == ("drop", "guardrail_failed")
    assert result["convex_blend"]["component_ids"] == ["lightgbm", "xgboost"]
    assert [candidate_id for candidate_id, _ in confirmations] == ["lightgbm"]


@pytest.mark.parametrize(("score", "failure"), [
    (5.1, {}), (3.0, {"worst_fold_mae": 8.0}), (1.0, {"baseline_gain": 3.9}),
    (1.0, {"rmse": 7.1}), (1.0, {"max_quantile_abs_bias": 6.1}),
    (1.0, {"missing_probe": "training_boundary_mutation"}), (1.0, {"parity": 2e-12}),
])
def test_no_hidden_confirmation_when_any_search_requirement_fails(
    registered_case, controlled_referee, monkeypatch, score, failure,
):
    _guard_holdout(registered_case, monkeypatch)
    _, outcomes, _, _, confirmations = controlled_referee
    finalists = (*STANDARD_FAMILIES, "llm_wildcard", "convex_blend")
    outcomes.update({key: (score, True) for key in finalists})
    outcomes["overrides"] = {key: {**failure, "search_qualified": True} for key in finalists}
    result = _run(registered_case, RecordingTransport([_wildcard()]), rounds=0)

    assert confirmations == []
    assert result["confirmation_promotion"]["verdict"] == "no_search_qualified_winner"
    assert not result["ready_for_holdout"]
    assert not (registered_case[0] / "production" / "confirmation").exists()
    assert not (registered_case[0] / "ledger" / "holdouts").exists()


def test_safe_component_can_blend_when_its_individual_secondary_gate_fails(registered_case, controlled_referee):
    _, outcomes, _, _, confirmations = controlled_referee
    outcomes.update(xgboost=(1.2, False), convex_blend=(0.75, True))
    result = _run(registered_case, RecordingTransport([_wildcard()]), rounds=0)

    assert result["convex_blend"]["component_ids"] == ["lightgbm", "xgboost"]
    assert [candidate_id for candidate_id, _ in confirmations] == ["convex_blend"]


@pytest.mark.parametrize("history_policy, restricted_history", [
    (None, False), ("rolling_observed", False), ("rolling_observed", True),
])
def test_late_ontology_feature_requires_rolling_history_and_publication_clock(
    registered_case, monkeypatch, history_policy, restricted_history,
):
    metadata = registered_case[-1]
    ontology_properties = metadata["service_ontology"]["entities"][0]["properties"]
    late = next(prop for prop in ontology_properties if prop["name"] == "channel")
    late["availability"] = "after_outcome"
    recipe_path = registered_case[1]
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if history_policy:
        recipe["history_policy"] = history_policy
    if restricted_history:
        recipe.update(feature_available_on={"channel": "available_on"}, history_feature_cols=[])
    if history_policy:
        recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    monkeypatch.setattr(production, "installed_runtime_modules", tuple)
    transport = RecordingTransport([_wildcard()])
    expected = "registered history whitelist" if restricted_history else "rolling history and explicit publication clocks"
    with pytest.raises(ValueError, match=expected):
        _run(registered_case, transport, rounds=0)
    assert transport.contexts == []


def test_invalid_wildcard_retries_once_then_screens_all_five_on_the_single_anchor(
    registered_case, controlled_referee,
):
    _, _, anchor_calls, _, _ = controlled_referee
    recipe_path = registered_case[1]
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe["folds"] = recipe["folds"][:1]
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    invalid_wildcard = _design("llm_wildcard", """
        from sklearn.linear_model import Ridge

        def make_estimator(context):
            return Ridge()
    """)
    transport = RecordingTransport([invalid_wildcard, invalid_wildcard, _wildcard()])
    result = _run(registered_case, transport, rounds=0)

    assert len(transport.contexts) == 2
    assert result["anchor_screen"]["anchor_fold_ids"] == ["early"]
    assert [call["status"] for call in result["design_calls"]] == ["static_rejected", "static_rejected"]
    assert len(anchor_calls) == 5
    assert set(anchor_calls) == {(candidate, "early") for candidate in STANDARD_FAMILIES}


def test_wildcard_retry_leaves_only_one_api_attempt_for_repairs(registered_case, controlled_referee):
    invalid = _design("llm_wildcard", "def malformed_factory(context): return None")
    transport = RecordingTransport([
        invalid, _wildcard(), _repair("square_signal", 2), _repair("cube_signal", 3, family="linear_regularized"),
    ])
    result = _run(registered_case, transport)

    assert len(transport.contexts) == 3
    calls = result["design_calls"]
    assert [(call["stage"], call["status"]) for call in calls] == [
        ("anchor_screen", "static_rejected"), ("anchor_screen", "accepted"),
        ("error_driven_repair", "accepted"),
    ]
    assert [entry["decision"] for entry in result["error_driven_repair"]["rounds"]] == ["keep"]


def test_single_wildcard_call_preserves_two_repair_attempts(registered_case, controlled_referee):
    invalid = _design("llm_wildcard", "def malformed_factory(context): return None")
    transport = RecordingTransport([invalid, _repair("square_signal", 2),
                                    _repair("cube_signal", 3, family="linear_regularized")])
    result = _run(registered_case, transport, max_wildcard_calls=1)

    _assert_clean_requests(transport, registered_case)
    assert result["budget"]["max_wildcard_calls"] == 1
    assert [(call["stage"], call["status"]) for call in result["design_calls"]] == [
        ("anchor_screen", "static_rejected"), ("error_driven_repair", "accepted"),
        ("error_driven_repair", "accepted"),
    ]
    assert [entry["decision"] for entry in result["error_driven_repair"]["rounds"]] == ["keep", "keep"]


def test_measured_wildcard_winner_takes_the_non_tree_slot(registered_case, controlled_referee):
    scores, _, _, full_calls, confirmations = controlled_referee
    scores["llm_wildcard"] = 0.6
    _run(registered_case, RecordingTransport([_wildcard()]), rounds=0)

    champion_families = {family for _, family, _ in full_calls if family != "convex_blend"}
    assert champion_families == {"llm_wildcard", "lightgbm"}
    (winner_id, winning_search), = confirmations
    assert winner_id == "llm_wildcard"
    assert winning_search is not None
