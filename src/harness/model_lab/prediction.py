"""Apply an officially approved pipeline to unlabelled rows without fitting or scoring."""

import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from . import kitchen, referee
from ._referee_data import _normalize_input_types, _read_frame, _view, all_feature_subsets, candidate_batches
from ._referee_metrics import predict_baselines
from ._referee_temporal_rules import predict_temporal_rules
from .champion_challenger import _Run


def _approved_run(root, decision=None):
    if decision is None:
        summary = json.loads((root / "pipeline_summary.json").read_bytes())
        decision = summary.get("deployment_recommendation")
        if summary.get("status") != decision:
            raise ValueError("Prediction requires a completed deployment.")
    directories = {"deploy_ml": "confirmation", "deploy_rule": "rule_evaluation"}
    if decision not in directories:
        raise ValueError("Prediction requires an approved deployment.")
    path = root / "07_design_run" / directories[decision]
    files, digest = referee._open_run(path, check_engine=True)
    recipe = referee.parse_recipe(json.loads(referee._snapshot(path, files, "recipe.json")))
    report = json.loads(referee._snapshot(path, files, "report.json"))
    run = _Run(path, files, digest, recipe, report)
    if report["status"] != "QUALIFIED" or run.pre_holdout_recommendation != decision:
        raise ValueError("Deployment does not match the frozen recommendation.")
    ticket = referee.HoldoutTicket(
        digest, recipe.holdout_sha256, files.get("candidate_pipeline.py"), files["recipe.json"],
        files["model.joblib" if decision == "deploy_ml" else "policy.pkl"], recipe.holdout_identity_sha256,
    )
    if recipe.contract_id:
        from .._artifact_io import read_json
        from ..contracts.common import canonical_sha256
        from .design_package import ExecutionContract, execution_contract_to_referee_recipe

        contract = ExecutionContract.model_validate(read_json(root / "05_splits/execution_contract.json"))
        package = read_json(root / "04_package/design_package.json")
        if (canonical_sha256(package) != contract.package_sha256
                or execution_contract_to_referee_recipe(contract) != json.loads(run.read("recipe.json"))):
            raise ValueError("Prediction scope differs from the evaluated plan. Revalidate the study.")
    # Read only the signed-off decision. Never re-open the evaluation rows or reclaim the holdout.
    state = ticket.state(None)
    encoded = (path / "holdout.json").read_bytes()
    receipt = json.loads(encoded)
    if (not state or state["status"] != "committed" or state.get("result_sha256") != referee._digest(encoded)
            or (path / "evaluation.json").read_bytes() != encoded or receipt.get("seal") != ticket.seal
            or receipt.get("status") != "OFFICIAL_HOLDOUT_SCORED" or receipt.get("deployment_recommendation") != decision):
        raise ValueError("Prediction requires a matching official deployment receipt.")
    return run


def _columns(recipe, features):
    columns = [recipe.row_id_col, recipe.group_col, recipe.origin_col, recipe.cohort_on_col,
               recipe.available_on_col, *recipe.feature_available_on.values(), *features]
    return [c for c in dict.fromkeys(columns) if c is not None and c != recipe.target_on_col]


def prediction_columns(run_dir, decision=None):
    """Return the CSV template header, including required timestamps but no outcomes."""
    run = _approved_run(Path(run_dir), decision)
    features = run.recipe.feature_cols
    if features is None:
        features = all_feature_subsets(pickle.loads(run.read("development.pkl")), run.recipe)["all_features"]
    return _columns(run.recipe, features)


def _inputs(data, recipe, features):
    rows = _read_frame(Path(data), recipe)
    required = set(_columns(recipe, features))
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError("Missing prediction columns: " + ", ".join(sorted(missing)))
    if rows.empty or set(rows.columns) != required:
        raise ValueError("Supply nonempty rows using only the prediction template columns, without outcomes.")
    _normalize_input_types(rows, recipe)
    if recipe.chronological:
        origin, cohort = rows[recipe.origin_col], rows[recipe.cohort_column]
        if origin.min() < recipe.deployment_start or cohort.min() < recipe.holdout_start:
            raise ValueError("Prediction dates precede the frozen deployment boundary.")
        if recipe.cohort_on_col and not (cohort - origin).between(
            pd.Timedelta(0), pd.Timedelta(days=recipe.cohort_max_lead_days),
        ).all():
            raise ValueError("Every prediction must meet the registered cohort lead.")
        if recipe.target_on_col in recipe.feature_available_on.values():
            # A predictor published with the outcome cannot yet be known.
            rows[recipe.target_on_col] = pd.NaT
    if recipe.primary_slice_id is not None:
        eligible, _ = referee.scoring_population(recipe, rows, allow_empty=True)
        if len(eligible) != len(rows):
            raise ValueError("All prediction rows must belong to the approved primary evaluation slice.")
    return rows


def _predict(run, recipe, rows, development, subsets, policy):
    if run.qualified_ml:
        features = subsets[run.report["selected_feature_subset"]]
        batches, positions = candidate_batches(rows, development, recipe, features, strict_history=True)
        predictions = kitchen.predict_frozen_batches(
            run.read("candidate_pipeline.py").decode("utf-8-sig"), run.read("model.joblib"), batches,
            recipe.target_col, timeout=recipe.timeout,
            extra_allowed_modules=referee._run_module_approvals(run.manifest_sha256),
        )
        return referee._restore_order(predictions, positions, recipe), policy.get("ml_threshold")
    name = run.report["deployed_rule"]
    if name in policy.get("temporal_rules", ()):
        predictions = predict_temporal_rules(
            recipe, development, rows, fallback=policy["temporal_rule_fallback"], strict_history=True,
        )
    else:
        visible = _view(rows, recipe, subsets["all_features"], include_target=False)
        predictions = predict_baselines({name: policy["rules"][name]}, visible)
    return predictions[name], policy["rule_thresholds"].get(name)


def _safe_text(values):
    text = values.astype("string")
    return text.where(~text.str.match(r"^\s*[=+@-]"), "'" + text)


def predict_new_data(run_dir, data, output):
    """Write a new CSV in source order using only a frozen model or its approved rule."""
    run = _approved_run(Path(run_dir))
    development = pickle.loads(run.read("development.pkl"))
    policy = pickle.loads(run.read("policy.pkl"))
    recipe = referee._frozen_recipe(run.recipe, policy, development)
    subsets = all_feature_subsets(development, recipe)
    rows = _inputs(data, recipe, subsets["all_features"])
    scores, threshold = _predict(run, recipe, rows, development, subsets, policy)
    summary = {"status": "predicted", "task": recipe.task, "rows": len(rows), "output": str(output),
               "deployment_recommendation": run.pre_holdout_recommendation}
    result = pd.DataFrame({"row_number": np.arange(1, len(rows) + 1)})
    if recipe.row_id_col:
        result["row_id"] = _safe_text(rows[recipe.row_id_col])
    if recipe.task == "multiclass":
        labels = pd.Series(recipe.classes).iloc[scores.argmax(axis=1)].reset_index(drop=True)
        result["prediction"] = _safe_text(labels) if isinstance(recipe.classes[0], str) else labels
        result["probability"] = scores.max(axis=1)
    else:
        result["prediction"] = scores
    if recipe.task in {"binary", "ranking"}:
        # Match the referee's tie-break and scope exactly, retaining original row order.
        key = recipe.query_col if recipe.task == "ranking" else recipe.origin_col
        ids = rows[recipe.row_id_col].to_numpy(dtype=str) if recipe.row_id_col else np.arange(len(rows))
        order = np.lexsort((ids, -scores))
        priority = np.arange(1, len(rows) + 1)
        if key:
            groups = rows[key].iloc[order]
            priority = groups.groupby(groups, sort=False).cumcount().to_numpy() + 1
        ranks = np.empty_like(priority)
        ranks[order] = priority
        result["priority"] = ranks
        action = result["priority"] <= recipe.capacity if recipe.capacity else np.ones(len(rows), dtype=bool)
        if recipe.task == "binary":
            action &= scores >= threshold
            summary.update(positive_class=recipe.classes[1], threshold=threshold)
        result["action"] = action.astype(int)
        summary.update(capacity=recipe.capacity, actions=int(action.sum()))
    try:
        referee._write_once(Path(output), result.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    except FileExistsError:
        raise ValueError(f"Prediction output already exists: {output}") from None
    return summary
