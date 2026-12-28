"""Combined structural context and early intake gates; synthetic fixtures only."""
import json
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace

import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from harness._artifact_io import json_bytes, write_atomic_bytes
from harness._pipeline_intake import run_intake
from harness.assessment_worker import _decode_worker_plan, _worker_plan_context
from harness.broker.release import digest
from harness.broker.service import AutoMessageBroker
from harness.model_lab.declarative_combined_plan import CombinedOuterSplitPlan, CombinedPublisherDescriptor
from harness.model_lab.declarative_combined_scope import (
    CombinedRoleScopeProjection, CombinedScopeRejected, CombinedScopeReason,
    validate_combined_accepted_terms, validate_combined_scope,
)
from harness.model_lab.declarative_final_plan import FinalPlanningAuthority
from harness.model_lab.design_package import build_design_package
from test_assessment_worker import ROOT, _launch, _offer, _ontology, _pad
from test_declarative_combined_scope import _descriptor, _package, _plan
from test_declarative_final_plan import proposal, relative


def _projection(plan, descriptor):
    return CombinedRoleScopeProjection(plan, descriptor, plan.plan_sha256, descriptor.descriptor_sha256)


def _intake_projection(mismatched):
    descriptor = CombinedPublisherDescriptor.model_validate({
        "schema_version":"combined-publisher-descriptor.v2", "table_id":"input",
        "columns":[{"name":name,"data_type":"number","role":role,"unit":None}
                   for name,role in (("row_id","key"),("x","input"),("outcome","outcome"))],
        "documented_grain_keys":[["row_id"]], "documented_group_keys":[],
        "observation_description":"Invented independently sampled observations.",
        "documented_independence_basis":{"kind":"separate_observations_documented",
                                         "description":"Synthetic reviewed independence."}})
    plan = CombinedOuterSplitPlan.model_validate({
        "schema_version":"combined-outer-split-plan.v1","task":"regression",
        "target_col":"x" if mismatched else "outcome","grain_columns":["row_id"],"row_grain_table":None,
        "strategy":"position_hash","group_cols":[],"fraction_numerator":1,"fraction_denominator":5,"seed":9,
        "decision_time":"측정 전","prediction_horizon":"같은 관측","rationale":"Invented test."})
    return _projection(plan, descriptor)


@pytest.mark.parametrize("mismatched", [True,False])
def test_exact_role_projection_and_accepted_scope_gate_before_ontology(tmp_path, monkeypatch, mismatched):
    # A disposable synthetic bounded research relay exercises the same
    # app-owned intake component. This is not a real or v2 source launch.
    project, claim, session, mailbox, raw = _launch(tmp_path)
    projection = _intake_projection(mismatched)
    source = tmp_path/"invented-development.csv"
    source.write_bytes(raw)
    output = project/"intake-only"
    output.mkdir()
    pending, errors, requests, audited = [], [], [], []
    original_prepare = AutoMessageBroker.prepare

    def observe(self, *args, **kwargs):
        request = original_prepare(self,*args,**kwargs)
        if request.scope.actor in {"consultation","ontology"}:
            assert request.rendered_context_hash == digest([request.context.messages, request.context.schema_json])
            assert json.loads(request.context.messages[1][1])["combined_outer_scope"] == projection.role_facts()
            audited.append(request.scope.actor)
        return request

    monkeypatch.setattr(AutoMessageBroker,"prepare",observe)

    def execute():
        try:
            pending.append(run_intake(source_paths={"input":source},primary_table="input",output_dir=output,
                root=ROOT, service_client=session, customer_client=session.answer, offline=True,
                ontology_options={"public_research":False},reserved_source_paths=(project/"input.csv",),
                has_decision_clock=False, max_consultation_turns=3, intake_max_attempts=1,
                combined_scope=projection,
                accepted_scope_check=lambda terms:validate_combined_accepted_terms(projection,terms)))
        except BaseException as error:
            errors.append(error)
    worker=Thread(target=execute,daemon=True);worker.start()
    seen=set();deadline=monotonic()+15
    while worker.is_alive() and monotonic()<deadline:
        for path in mailbox.glob("*/request.json"):
            if path in seen:
                continue
            seen.add(path)
            request=json.loads(path.read_bytes())
            requests.append(request["schema_name"])
            assert json.loads(request["messages"][1][1])["combined_outer_scope"] == projection.role_facts()
            # The model's rendered context has no private authority or
            # descriptor/source/plan/evidence hashes or held source body.
            for private in (projection.expected_plan_sha256,projection.expected_descriptor_sha256,
                            claim.authority_sha256,claim.authority.receipt.normalized_sha256):
                assert private not in request["agent_message"]
            response = _offer() if request["schema_name"]=="ConsultationStep" else _ontology()
            assert request["schema_name"] in {"ConsultationStep","OntologyProposal"}
            schema=json.loads(request["schema_json"])
            response=_pad(response,schema)
            assert not list(Draft202012Validator(schema).iter_errors(response))
            write_atomic_bytes(path.parent/"response.json",json_bytes({"request_id":request["request_id"],
                "request_sha256":request["request_sha256"],"raw_response":json.dumps(response,ensure_ascii=False)}))
        sleep(.02)
    worker.join(.2)
    assert not worker.is_alive()
    if mismatched:
        error,=errors
        assert type(error) is CombinedScopeRejected and error.reason is CombinedScopeReason.TARGET_MISMATCH
        assert requests==["ConsultationStep"] and audited==["consultation"]
        assert not pending
        assert (output/"02_consultation"/"design_agreement.json").is_file()
        assert not (output/"03_ontology").exists()
    else:
        assert not errors
        assert requests==["ConsultationStep","OntologyProposal"] and audited==["consultation","ontology"]
        intake,=pending
        package=build_design_package(ontology=intake.ontology,design_agreement=intake.agreement,
                                     include_verified_public=False)
        assert validate_combined_scope(projection.plan,projection.descriptor,package,
            expected_plan_sha256=projection.expected_plan_sha256,
            expected_descriptor_sha256=projection.expected_descriptor_sha256) is None


def test_group_not_in_observation_grain_is_explicitly_locked_in_final_wire_and_recipe():
    plan = _plan(strategy="group_hash",group_cols=["site_code"])
    projection = _projection(plan,_descriptor())
    package = _package(plan)
    authority = FinalPlanningAuthority(agreement_sha256=package.agreement_sha256,
        allow_research_criterion=True,allow_fit_scope_choice=True,confirmed_criterion=None,
        confirmed_fit_scope=None,fixture_evaluator_capability="synthetic_named_baseline_v1")
    frame=pd.DataFrame({"obs_id":[str(i) for i in range(100)],"site_code":[str(i//5) for i in range(100)],
                        "batch_code":[str(i%7) for i in range(100)],"measure":list(range(100)),
                        "result":list(range(100))})
    context, grains, target, tasks = _worker_plan_context(package,"input",frame,authority,"a"*64,
                                                        combined_scope=projection)
    payload=json.loads(context.messages[1][1])
    schema=json.loads(context.schema_json)
    assert payload["combined_outer_scope"] == projection.role_facts()
    assert schema["properties"]["task"]["enum"]==["regression"]
    assert schema["properties"]["row_id_col"]["enum"]==["obs_id"]
    assert schema["properties"]["group_col"]["enum"]==["site_code"]
    assert schema["properties"]["split_mode"]["enum"]==["group_kfold"]
    assert {x["column"] for x in grains}=={"obs_id","site_code"}
    partition=SimpleNamespace(holdout_sha256="b"*64)
    response=proposal(split_mode="group_kfold",assessment_criterion=relative()) | dict(
        task="regression",target_col="result",row_id_col="obs_id",group_col="site_code")
    assert not list(Draft202012Validator(schema).iter_errors(response))
    compilation,_ = _decode_worker_plan(json.dumps(response),package=package,primary="input",
        grains=grains,target=target,tasks=tasks,partition=partition,authority=authority,combined_scope=projection)
    assert compilation.prototype_compatible
    assert compilation.recipe["holdout_sha256"]==partition.holdout_sha256
    assert compilation.recipe["group_col"]=="site_code"
    assert compilation.recipe["row_id_col"]=="obs_id"
    wrong={**response,"group_col":"batch_code"}
    with pytest.raises(ValueError):
        _decode_worker_plan(json.dumps(wrong),package=package,primary="input",grains=grains,
            target=target,tasks=tasks,partition=partition,authority=authority,combined_scope=projection)
    legacy,*_ = _worker_plan_context(package,"input",frame,authority,"a"*64)
    assert "combined_outer_scope" not in json.loads(legacy.messages[1][1])
    assert json.loads(legacy.schema_json)["properties"]["group_col"]["enum"]==["obs_id",None]
