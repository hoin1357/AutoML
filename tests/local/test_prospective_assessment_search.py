"""Fixture-only direct app Search relay; no production mode or protected data."""
import json
from pathlib import Path
from threading import Thread
from time import monotonic,sleep
import pytest

from harness._artifact_io import json_bytes,write_atomic_bytes
from harness.contracts.common import canonical_sha256
from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
from harness.model_lab.orchestration import IterativeDesignController,DesignBudget
from harness.model_lab.orchestration.declarative_controller import run_prospective_fixture_search
from harness.model_lab.orchestration.schema import declarative_dev_schema,decode_declarative_dev_turn
from harness.model_lab.declarative_final_plan import compile_final_split_plan
from harness.model_lab.declarative_final_choice import build_freeze_choice
from test_declarative_final_plan import case,proposal,relative

PROMPTS=Path(__file__).resolve().parents[2]/"prompts"


def test_prospective_search_bound_before_first_role_and_finish_not_eval(tmp_path):
    package,base,authority=case()
    authority=authority.model_copy(update={"fixture_evaluator_capability":"synthetic_named_baseline_v1"})
    compilation=compile_final_split_plan(proposal(assessment_criterion=relative()),package,base,authority)
    assert compilation.prototype_compatible
    source=tmp_path/"development.csv";source.write_text("x,outcome\n"+"".join(f"{i},{2*i+3}\n" for i in range(180)))
    mailbox=tmp_path/"mailbox"; host="b"*64
    transport=DotAssessmentResearchTransport(mailbox,model="gpt-6.2-astra",reasoning_effort="ultra",
         assessment_authority_sha256=host,max_calls=4,max_seconds=60,max_response_bytes=100000)
    budget=DesignBudget(search_only=True,max_turns=4,max_tokens=None,max_runtime_seconds=60,allow_library_install=False)
    controller=IterativeDesignController(transport,prompts_dir=PROMPTS,budget=budget,llm_owned_research=True)
    with pytest.raises(ValueError,match="separately authorized"):
        controller.run(package,compilation.contract,source,tmp_path/"old-route")
    output=tmp_path/"run";results=[];errors=[]
    observed=[]
    from harness.broker.transport import observe_attempts
    def run():
        try:
            with observe_attempts(lambda context, result, elapsed, sizes: observed.append((context.schema_name,result))):
                results.append(run_prospective_fixture_search(controller,package,compilation,source,output,
                    plan_receipt_sha256="c"*64,host_authority_sha256=host))
        except BaseException as e: errors.append(e)
    thread=Thread(target=run,daemon=True);thread.start();handled=set();deadline=monotonic()+30
    replies=[{"action":"submit_candidate","experiment":json.dumps({"estimator_id":"linear_regularized","objective":"mse","feature_cols":["x"],"params":{"alpha":1}}),"reason":None,"recommended_bundle_id":None,"missing_signals":None},
             {"action":"measure_baseline","experiment":json.dumps({"rule_id":"constant_median"}),"reason":None,"recommended_bundle_id":None,"missing_signals":None},
             {"action":"finish_search_for_assessment","experiment":None,"reason":"Fixture has measured model and exact comparator; request separate freeze choice.","recommended_bundle_id":None,"missing_signals":None}]
    while thread.is_alive() and monotonic()<deadline:
        for p in mailbox.glob("*/request.json"):
            if p in handled: continue
            r=json.loads(p.read_bytes()); i=len(handled);handled.add(p)
            assert r["schema_name"]=="DeclarativeAssessmentSearchTurn"
            state=json.loads((output/"orchestration_state.json").read_bytes())
            assert state["binding"]["decision_policy"]=="trusted_declarative_assessment" and state["fixture_only"]
            assert state["binding"]["assessment_plan"]==compilation.plan_sha256
            assert state["binding"]["assessment_plan_receipt"]=="c"*64
            assert len(state["declarative_measurements"])==i
            write_atomic_bytes(p.parent/"response.json",json_bytes({"request_id":r["request_id"],"request_sha256":r["request_sha256"],"raw_response":json.dumps(replies[i])}))
        sleep(.01)
    thread.join(.1)
    assert not thread.is_alive()
    if errors: raise errors[0]
    result,=results
    assert result["status"]=="search_completed_for_assessment" and result["official_evaluation"] is False
    assert len(observed)==3 and all(r.input_tokens is None and r.output_tokens is None for _,r in observed)
    state=json.loads((output/"orchestration_state.json").read_bytes());assert len(state["declarative_measurements"])==2
    assert state["selected_bundle_id"] is None and state["search_finish_receipt"]["official_access_authorized"] is False
    packet=build_freeze_choice(state,authority_sha256=compilation.authority_sha256,recipe_sha256=canonical_sha256(compilation.recipe),comparison_rule_id="constant_median")
    assert "freeze_for_confirmation" in packet.available_actions
    from harness.model_lab.declarative_finish_evidence import verify_prospective_search_finish
    finish_folder=next(p.parent for p in mailbox.glob("*/response.json") if json.loads(json.loads(p.read_bytes())["raw_response"])["action"]=="finish_search_for_assessment")
    evidence={"state":state,"request_json":(finish_folder/"request.json").read_bytes(),
        "response_json":(finish_folder/"response.json").read_bytes(),"diagnostic_json":(finish_folder/"diagnostic.json").read_bytes(),
        "expected_host_authority_sha256":host,"expected_model":"gpt-6.2-astra","expected_effort":"ultra"}
    assert len(verify_prospective_search_finish(**evidence))==64
    from copy import deepcopy
    altered=deepcopy(state);altered.pop("search_finish_receipt")
    with pytest.raises(ValueError):verify_prospective_search_finish(**(evidence|{"state":altered}))
    with pytest.raises(ValueError):verify_prospective_search_finish(**(evidence|{"expected_host_authority_sha256":"d"*64}))
    assert "finish_search_for_assessment" not in declarative_dev_schema()["properties"]["action"]["enum"]
    with pytest.raises(ValueError):decode_declarative_dev_turn(replies[-1])
