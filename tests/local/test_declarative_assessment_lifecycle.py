"""Integrated invented-data smoke: no live LLM, real fit, synthetic-only judge."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.model_lab import referee, declarative_judge as judge, declarative_frozen as frozen
from harness.model_lab.declarative_baseline import freeze_target_baseline
from harness.model_lab.declarative_partition import materialize_static_dev_partitions
from harness.model_lab.declarative_dev import (measure_declarative_baseline, measure_declarative_dev,
                                               resolve_declarative_search_layout)
from harness.model_lab.declarative_final_choice import build_freeze_choice, build_final_choice, decode_assessment_choice
from harness.model_lab._referee_data import parse_recipe


def _sha(value): return sha256(value).hexdigest()


def test_complete_static_assessment_fixture_preserves_frozen_choice_and_one_final(tmp_path, monkeypatch):
    def data(start, n):
        i=np.arange(start,start+n)
        return pd.DataFrame({"row_id":[f"fixture-{v}" for v in i],"x":i%3,"z":i%11,"y":i%3}).to_csv(index=False).encode()
    development=data(0,240); held=data(1000,90)
    doc={"task":"multiclass","target_col":"y","row_id_col":"row_id","feature_cols":["x","z"],
         "split_mode":"stratified_kfold","n_splits":3,"confirmation_fraction":.2,"seed":11,
         "holdout_sha256":_sha(held),"final_fit_scope":"development_excluding_confirmation",
         "gate":{"min_gain":.1},"objective_spec":{"metric_id":"accuracy"}}
    rec=json_bytes(doc); recipe=parse_recipe(doc)
    parts=materialize_static_dev_partitions(development,rec,expected_development_sha256=_sha(development),
                                            expected_recipe_sha256=canonical_sha256(doc))
    layout=resolve_declarative_search_layout(development,recipe)
    auth=_sha(b"invented prospective fixture authority")
    run_binding={"development":_sha(development),"recipe":canonical_sha256(doc),"engine":referee._engine_digest(),
                 "contract":_sha(b"invented contract"),"search_folds":layout["search_folds_sha256"],
                 "class_resolution":canonical_sha256(layout["class_resolution"]),
                 "assessment_authority":auth,"decision_policy":"trusted_declarative_assessment"}
    state={"execution_kind":"trusted_declarative_dev","status":"search_completed_for_assessment","binding":run_binding,
           "class_resolution":layout["class_resolution"],"declarative_measurements":[]}
    specs=[("screen_candidate",{"estimator_id":"linear_regularized","objective":"logloss","feature_cols":["x","z"],"params":{"C":100}}),
           ("screen_candidate",{"estimator_id":"hist_gbdt","objective":"logloss","feature_cols":["x","z"],"params":{"max_iter":20,"max_depth":3}}),
           ("measure_baseline",{"rule_id":"majority_class"})]
    for action,spec in specs:
        raw=json_bytes({"action":action,"experiment":spec})
        result=(measure_declarative_baseline if action=="measure_baseline" else measure_declarative_dev)(raw,development,recipe)
        binding={key+"_sha256":run_binding[key] for key in ("development","recipe","engine","contract","search_folds","class_resolution")}|{"spec_sha256":canonical_sha256(spec)}
        state["declarative_measurements"].append({"action":action,"experiment":spec,"binding":binding,
            "experiment_id":"decl-"+canonical_sha256(binding)[:24],"evaluation_status":"completed",
            "measurement":result,"measurement_sha256":canonical_sha256(result)})
    packet=build_freeze_choice(state,authority_sha256=auth,recipe_sha256=canonical_sha256(doc),comparison_rule_id="majority_class")
    selected, baseline=state["declarative_measurements"][1:]
    # Explicit scripted fixture choice. Real app activation requires an actual
    # model-role response; never label this a provider receipt or official run.
    choice=decode_assessment_choice(packet,json.dumps({"action":"freeze_for_confirmation","candidate_id":selected["experiment_id"],
        "baseline_id":baseline["experiment_id"],"reason":"Fixture chooses measured histogram model and exact baseline."}))
    decision_sha=canonical_sha256(choice)
    binding=frozen.FrozenTrainingBinding(parts.receipt["source_sha256"],parts.receipt["training_sha256"],parts.receipt["recipe_sha256"],
        referee._engine_digest(),canonical_sha256(selected["experiment"]),decision_sha,parts.receipt["class_order_sha256"])
    artifact=frozen.fit_frozen(json_bytes({"action":"submit_candidate","experiment":selected["experiment"]}),parts.training_csv,rec,binding)
    rule=freeze_target_baseline("majority_class",decision_sha,parts.training_csv,rec,binding)
    confirmation=CustodyLedger.initialize(tmp_path/"confirmation.db"); final=CustodyLedger.initialize(tmp_path/"final.db")
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID",final.store_id)
    custody=CustodyContext(final,"synthetic:lifecycle-family","synthetic:edition-one")
    manifest=judge.SyntheticJudgeManifest(custody.family,custody.edition,(),parts.receipt["confirmation_sha256"],_sha(held),(),
        _sha(rec),_sha(artifact),binding,confirmation.store_id,final.store_id,"majority_class",_sha(rule),decision_sha)
    common=dict(manifest=manifest,approved_manifest_sha256=manifest.digest(),custody=custody,confirmation_ledger=confirmation,
                recipe_bytes=rec,model_bytes=artifact,baseline_bytes=rule)
    cp=tmp_path/"confirmation.csv";cp.write_bytes(parts.confirmation_csv)
    hp=tmp_path/"holdout.csv";hp.write_bytes(held)
    cr=tmp_path/"confirmation.json";hr=tmp_path/"holdout.json"
    c=judge.evaluate_synthetic_confirmation(**common,confirmation_path=cp,result_path=cr)
    assert c["confirmation_passed"] and not c["official_evaluation"]
    assert final.state(manifest._frozen("holdout",manifest.digest()))==LedgerState("unattempted")
    final_packet=build_final_choice(authority_sha256=auth,frozen_manifest_sha256=manifest.digest(),confirmation_receipt_sha256=_sha(cr.read_bytes()),
                                   candidate_id=selected["experiment_id"],baseline_id=baseline["experiment_id"],confirmation_passed=c["confirmation_passed"])
    final_intent=decode_assessment_choice(final_packet,json.dumps({"action":"evaluate_frozen","candidate_id":selected["experiment_id"],
        "baseline_id":baseline["experiment_id"],"reason":"Fixture requests exactly one synthetic final."}))
    assert final_intent["decision"]["action"]=="evaluate_frozen" and not final_intent["official_access_authorized"]
    h=judge.evaluate_synthetic_holdout(**common,confirmation_receipt_path=cr,holdout_path=hp,result_path=hr)
    assert h["score"]>.9 and h["comparative_passed"] and h["official_evaluation"] is False
    assert final.state(manifest._frozen("holdout",manifest.digest())).status=="committed"
    with pytest.raises(ValueError): judge.evaluate_synthetic_holdout(**common,confirmation_receipt_path=cr,holdout_path=hp,result_path=tmp_path/"duplicate.json")
    pred=frozen.predict_frozen(artifact,_sha(artifact),binding,b"x,z\n0,1\n1,2\n2,3\n")
    assert pred.shape==(3,3) and list(pred.argmax(axis=1))==[0,1,2]
