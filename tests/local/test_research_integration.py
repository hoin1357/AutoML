"""Exercise team research with synthetic data and real supervised workers."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import referee
from harness.model_lab.design_package import build_design_package, build_execution_contract
from harness.model_lab.orchestration import DesignBudget, DesignJournal, IterativeDesignController
from harness.model_lab.prediction import predict_new_data
from test_design_controller import PROMPTS, Transport, turn
from test_design_package import agreement, config, ontology


THRESHOLD = '''def fit(train_df, target_col, context):
    return {"threshold": float(train_df["x"].median())}

def predict(eval_df, model_state, context):
    return 0.2 + 0.6 * (eval_df["x"].to_numpy() > model_state["threshold"])
'''


def test_team_rotates_perspectives_on_shared_grouped_search_before_one_confirmation(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setenv("HARNESS_WORKER_THREADS", "1")
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    holdout = tmp_path / "sealed.csv"
    held = np.arange(40)
    pd.DataFrame({"x": held % 10 - 4.46, "group": 20 + held // 10,
                  "outcome": (held % 10 >= 5).astype(int)}).to_csv(holdout, index=False)
    settings = dict(config("binary"), classes=[0, 1], split_mode="group_kfold", group_col="group",
                    holdout_sha256=sha256(holdout.read_bytes()).hexdigest(),
                    n_splits=2, objective_spec={"metric_id": "brier", "params": {}})
    contract = build_execution_contract(package, settings)
    data, output = tmp_path / "development.csv", tmp_path / "07_design_run"
    rows = np.arange(180)
    groups = rows // 10
    x = rows % 10 - 4.5 + groups * .001
    pd.DataFrame({"x": x, "group": groups, "outcome": (x > 0).astype(int)}).to_csv(data, index=False)

    transport = Transport([
        turn(contract, source_code=THRESHOLD, family_id="domain_threshold"),
        turn(contract, experiment={"estimator_id": "linear_regularized"}),
        turn(contract, experiment={"estimator_id": "hist_gbdt", "params": {"max_iter": 10}}),
        turn(contract, "stop_and_promote"),
    ])
    budget = DesignBudget(research_mode="team", max_turns=5, max_candidates=7, allow_library_install=False)
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, budget=budget)
    result = controller.run(package, contract, data, output)
    state = DesignJournal(output).restore()
    assert result["status"] == "ready_for_holdout", (state.get("error"), result, state["feedback"])
    assert result["confirmation_attempts"] == 1
    assert result["candidate_attempts"] == 3 and result["failed_attempts"] == 0
    assert result["turns"] == len(transport.contexts) == 4
    research = result["research"]
    assert research["mode"] == "team" and "comparisons" not in research
    assert [view["research_plan"]["researcher"] for view in transport.contexts] == [
        "domain", "statistics", "machine_learning", "domain",
    ]
    for i, view in enumerate(transport.contexts):
        assert [candidate["bundle_id"] for candidate in view["exploration_status"]["recent_official_scores"]] == [
            candidate["bundle_id"] for candidate in state["candidates"][:i]
        ]
    assert research["search_evidence"]["measured_candidates"] == 3
    assert all(candidate.get("composition") is None for candidate in state["candidates"])
    folds = [tuple(f["fold_id"] for f in candidate["search"]["folds"]) for candidate in state["candidates"]]
    assert len(set(folds)) == 1 and len(folds[0]) == 2
    ready = json.loads((output / "ready_for_holdout.json").read_text(encoding="utf-8"))
    selected = transport.contexts[-1]["exploration_status"]["best_bundle_id"]
    assert research["decision"] == {"action": "stop_and_promote", "source": "researcher", "bundle_id": selected}
    assert ready["bundle_id"] == result["selected_bundle_id"] == selected
    receipt = referee.freeze_and_evaluate_holdout(output / "confirmation", holdout)
    assert receipt["deployment_recommendation"] == "deploy_ml"
    summary = {"status": "deploy_ml", "deployment_recommendation": "deploy_ml"}
    (tmp_path / "pipeline_summary.json").write_text(json.dumps(summary))
    (tmp_path / "04_package").mkdir()
    (tmp_path / "05_splits").mkdir()
    plan = tmp_path / "04_package/design_package.json"
    plan.write_text(package.model_dump_json(), encoding="utf-8")
    (tmp_path / "05_splits/execution_contract.json").write_text(contract.model_dump_json(), encoding="utf-8")
    future, prediction = tmp_path / "new.csv", tmp_path / "predicted.csv"
    future.write_text("x,group\n-3.4,31\n3.4,32\n")
    assert predict_new_data(tmp_path, future, prediction)["rows"] == 2
    low, high = pd.read_csv(prediction)["prediction"]
    assert 0 <= low < .5 < high <= 1
    altered = json.loads(plan.read_bytes())
    altered["prediction_horizon"] = "different period"
    plan.write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(ValueError, match="Prediction scope differs"):
        predict_new_data(tmp_path, future, tmp_path / "changed.csv")
