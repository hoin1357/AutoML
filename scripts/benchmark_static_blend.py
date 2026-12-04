"""Run the production Stage 4 Search on 100,000 synthetic grouped rows, with real Kitchen workers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from harness.broker.transport import ScriptedTransport
from harness.model_lab import kitchen, referee
from harness.model_lab._kitchen_sandbox import _runtime
from harness.model_lab._standard_families import build_standard_family_source
from harness.model_lab.production_orchestrator import ProductionOrchestrator, _ProductionRun


SEED = 37
FEATURES = ("signal", "exposure", "channel")
COMPONENTS = ("hist_gbdt", "catboost")


def synthetic_case(folder):
    rng = np.random.default_rng(SEED)
    groups = np.repeat(np.arange(25_000), 4)
    rng.shuffle(groups)
    signal = rng.normal(size=len(groups))
    exposure = rng.normal(size=len(groups))
    channel = rng.integers(0, 8, size=len(groups))
    log_odds = -1.5 + 1.3 * signal - 0.6 * exposure + 0.4 * (channel < 3)
    labels = rng.binomial(1, 1 / (1 + np.exp(-(log_odds + rng.normal(0, 0.3, 25_000)[groups]))))
    frame = pd.DataFrame({"group": groups, "signal": signal, "exposure": exposure,
                          "channel": channel, "label": labels})
    csv = folder / "development.csv"
    frame.to_csv(csv, index=False)
    recipe = {
        "task": "binary", "target_col": "label", "group_col": "group", "split_mode": "group_kfold",
        "n_splits": 4, "seed": SEED, "classes": [0, 1], "feature_cols": list(FEATURES),
        "threshold_policy": "empirical_calibration", "gate_metric": "avg_decision_cost",
        "miss_cost": 5, "false_alarm_cost": 1, "timeout": 300,
        "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
        "holdout_sha256": hashlib.sha256(b"reserved synthetic holdout, no scoring").hexdigest(),
    }
    path = folder / "recipe.json"
    path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    return path, csv


def audit_groups(search, recipe, generated_source):
    # Execute only this benchmark's generated built-in families. Use the very same split
    # function serialized in the measured artifact; no independent weight-split approximation.
    namespace = {}
    exec(compile(generated_source, "<generated benchmark blend>", "exec"), namespace)
    result = []

    def record(fold_id, phase, training, validation):
        left = set(training[recipe.group_col])
        right = set(validation[recipe.group_col])
        row = {"fold": fold_id, "phase": phase, "train_rows": len(training), "validation_rows": len(validation),
               "train_groups": len(left), "validation_groups": len(right), "overlap": len(left & right)}
        if row["overlap"]:
            raise RuntimeError(f"Group overlap in {row}")
        result.append(row)

    def weight(fold_id, train):
        frame = referee.candidate_train(train, recipe, FEATURES)
        (left, right, _), = namespace["internal_splits"](frame, recipe.target_col, recipe.seed)
        record(fold_id, "weight_holdout", frame.iloc[left], frame.iloc[right])

    for outer in referee.make_folds(search, recipe):
        record(outer.fold_id, "search", outer.train, outer.evaluation)
        weight(outer.fold_id, outer.train)
        calibration = referee._calibration_folds(outer.train, recipe)
        if len(calibration) != 3:
            raise RuntimeError("Expected three group OOF calibration folds.")
        for inner in calibration:
            key = f"{outer.fold_id}/{inner.fold_id}"
            record(key, "threshold", inner.train, inner.evaluation)
            weight(key, inner.train)
    return result


def benchmark(folder, load_note=None):
    folder.mkdir(parents=True, exist_ok=False)
    os.environ["HARNESS_REFEREE_LEDGER"] = str(folder / "ledger")
    recipe_path, csv = synthetic_case(folder)
    recipe, search = referee.prepare_search_development(recipe_path, csv)
    actual_run = ProductionOrchestrator(ScriptedTransport([]), prompts_dir=Path(__file__).resolve().parents[1] / "prompts")
    metadata = {"data_profile": {}, "service_ontology": {}}
    run = _ProductionRun(actual_run, recipe, recipe_path, csv, folder, FEATURES, (), metadata)
    members = []
    for family in COMPONENTS:
        source = build_standard_family_source(family, recipe, FEATURES, categorical_feature_cols=("channel",))
        member = run._add_candidate(family, family, "tree", source, hypothesis="Standard benchmark component")
        print(f"Qualifying component {family}", flush=True)
        run._evaluate_search(member)
        if member.search is None or not member.search["leakage_check"]["passed"] or not member.search["reproducibility"]["passed"]:
            raise RuntimeError(f"Component failed: {family}")
        members.append(member)
    worker_calls, fits = [], []
    mode = None
    original_worker = kitchen.run_worker
    original_request = kitchen._request
    original_fit = kitchen.run_candidate_batches

    def observed_request(payload, timeout):
        nonlocal mode
        mode = payload["mode"]
        return original_request(payload, timeout)

    def observed_worker(payload, timeout):
        start = perf_counter()
        try:
            return original_worker(payload, timeout)
        finally:
            elapsed = perf_counter() - start
            worker_calls.append({"mode": mode, "elapsed_seconds": elapsed, "timeout": timeout})
            print(f"Stage 4 worker {len(worker_calls)} ({mode}) {elapsed:.3f}s", flush=True)

    def observed_fit(*args, **kwargs):
        result = original_fit(*args, **kwargs)
        fits.append({"verify_parity": kwargs.get("verify_parity", True), "max_error": result.parity_max_error})
        return result

    start = perf_counter()
    with patch.object(kitchen, "run_worker", observed_worker), patch.object(kitchen, "_request", observed_request), \
            patch.object(kitchen, "run_candidate_batches", observed_fit):
        candidate = run._blend(members, members)
    elapsed = perf_counter() - start
    run.summary.update(benchmark_scope="stage4_search_only",
                       status="completed" if candidate is not None and candidate.search is not None else "failed",
                       stage_elapsed_seconds={"convex_blend": elapsed})
    run._save()
    if candidate is None or candidate.search is None:
        raise RuntimeError(f"Blend failed: {run.summary['convex_blend']}")
    report = candidate.search
    audited = audit_groups(search, recipe, candidate.path.read_text(encoding="utf-8"))
    reloads = [fit["max_error"] for fit in fits if fit["verify_parity"]]
    prefix, interpreter = _runtime()
    result = {
        "rows": len(search), "groups": search["group"].nunique(), "features": list(FEATURES),
        "runtime": [*prefix, interpreter], "components": run.summary["convex_blend"]["component_ids"],
        "recipe": "recipe.json", "report": "search/convex_blend/report.json",
        "stage4_wall_seconds": elapsed, "max_worker_seconds": max(row["elapsed_seconds"] for row in worker_calls),
        "worker_calls": worker_calls, "fits": len(fits), "checked_joblib_reloads": len(reloads),
        "max_joblib_reload_error": max(reloads), "status": report["status"],
        "search_qualified": report["search_qualified"], "aggregate_max_error": report["reproducibility"]["max_error"],
        "max_group_overlap": max(row["overlap"] for row in audited), "split_audit": audited,
        "folds": [row["fold_id"] for row in report["folds"]],
    }
    if load_note:
        result["concurrent_load"] = load_note
    (folder / "timing-proof.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not (result["rows"] == 100_000 and len(result["folds"]) == 4 and result["components"] == list(COMPONENTS)
            and result["status"] == "QUALIFIED" and result["search_qualified"] and result["fits"] == 20
            and len(reloads) == 8 and max(reloads) == result["aggregate_max_error"] == 0.0
            and result["max_worker_seconds"] < recipe.timeout):
        raise RuntimeError(f"See {folder / 'timing-proof.json'} for failed acceptance criteria.")
    print(f"Stage 4 {elapsed:.3f}s; slowest worker {result['max_worker_seconds']:.3f}s; {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for benchmark evidence")
    parser.add_argument("--load-note", help="Other workloads present during this measurement")
    args = parser.parse_args()
    benchmark(args.output.resolve(), args.load_note)
