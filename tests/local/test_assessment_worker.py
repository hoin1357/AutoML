"""App-owned prospective worker using real harness and scripted fixture replies."""
import json
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest
from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness.assessment_host import AssessmentHostRegistry
from harness.assessment_worker import run_assessment_intake_and_search
from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
from harness.studio import assessment_scope_sha256
from test_consultation_design_consent import offer, ref
from test_ontology_harness import _proposal, _property
from test_declarative_final_plan import proposal, relative

ROOT = Path(__file__).resolve().parents[2]
GOAL = "측정 전에 확인 가능한 x 값으로 결과 수치를 예측하고 중앙값과 비교하고 싶어요."


def _launch(tmp_path, *, row_grain=False):
    tmp_path.chmod(0o700)
    intake = SourceIntakeLedger.initialize(tmp_path/"intake.sqlite")
    conf = CustodyLedger.initialize(tmp_path/"confirmation.sqlite")
    final = CustodyLedger.initialize(tmp_path/"final.sqlite")
    host = AssessmentHostRegistry.initialize(tmp_path/"host.sqlite", intake_ledger=intake,
                                               confirmation_ledger=conf, final_ledger=final)
    source = ApprovedSource("synthetic:worker-family","synthetic:worker-edition",("synthetic:worker-alias",),
                            "https://example.test/invented",sha256(b"invented descriptor"),sha256(b"normalization"))
    spent = intake.reserve(source)
    held = b"row_id,x,outcome\n201,200,403\n202,201,405\n"
    receipt = intake.commit(source,spent,retrieved_locator=source.locator,raw_sha256=sha256(held),
                            normalized_sha256=sha256(held),custody_artifact_sha256=sha256(b"invented artifact"))
    custody = CustodyContext(final,source.family,source.edition,source.aliases,())
    if row_grain:
        names = ["x",*(f"measure_{j}" for j in range(63))]
        raw = (",".join([*names,"outcome"])+"\n"+"".join(
            ",".join(str(x) for x in [i,*[(i*j+5)%73 for j in range(63)],2*i+3])+"\n" for i in range(150))).encode()
    else:
        raw = ("row_id,x,outcome\n"+"".join(f"{i+1},{i},{2*i+3}\n" for i in range(150))).encode()
    ident="a"*32
    scope=assessment_scope_sha256(GOAL,"guided")
    ref=host.register(receipt=receipt,custody=custody,draft_id=ident,project_id=ident,
        upload_sha256=sha256(raw),development_sha256=sha256(raw),approved_scope_sha256=scope,
        model="gpt-6.2-astra",effort="ultra",max_calls=15,max_seconds=120,max_response_bytes=100_000,final_capable=True)
    claim=host.claim(ref["handle"],draft_id=ident,project_id=ident,upload_bytes=raw,approved_scope_sha256=scope)
    project=tmp_path/ident;project.mkdir(mode=0o700)
    (project/"input.csv").write_bytes(raw)
    meta={"id":ident,"message":GOAL,"research_mode":"guided","assessment_mode":True}
    (project/"meta.json").write_bytes(json_bytes(meta))
    mailbox=project/"mailbox"
    transport=DotAssessmentResearchTransport(mailbox,**claim.research_settings())
    class Session:
        consultation_prefix=None
        semantic_consultation=True
        live=True
        first_message=GOAL
        def __init__(self):
            self.transport=transport;self.state={}
        def send(self,context):return transport.send(context)
        def run_spec(self):return transport.run_spec()
        def check_cancel(self): pass
        def remaining(self):return transport.remaining_seconds,None
        def publish(self,**fields):self.state.update(fields)
        def answer(self,prompt):
            if self.first_message is not None:
                value,self.first_message=self.first_message,None
                return value
            assert "수락" in prompt
            return "수락"
    return project,claim,Session(),mailbox,raw


def _offer():
    result=offer()
    result["payload"].update(source_turn_ids=["customer-1"],recommended_track="predictive_modeling",
        proposed_grain="관측 기록 한 건",proposed_direction="사전 입력 x로 결과 수치를 예측하고 중앙값과 비교합니다.",
        questions=["이 범위로 진행할까요?"],adjustment_reason=None,data_evidence_ids=["data-profile"],
        excluded_inputs=[],rejected_terms=[],rejected_external_tables=[],accepted_terms=[],data_limitations=[],open_hypotheses=[])
    result["payload"]["decision_terms"].update(original_option=GOAL,keep_original=True,action="결과 수치 예측",
        decision_time="측정 전",comparison="학습 자료 중앙값",grain_columns=[ref("row_id","input")],
        signal_columns=[ref("x","input")],outcome_columns=[ref("outcome","input")],
        rejected_external_tables=[],prediction_target="결과 수치",prediction_kind="quantity",
        objective_spec=None,rule_policy={"comparison_rule_id":"constant_median","allowed_fallback_rule_ids":[]},
        input_scope="only_listed",miss_cost=None,false_alarm_cost=None)
    return result


def _ontology():
    response=_proposal()
    response["payload"]["decision_grain"]="관측 기록 한 건"
    response["payload"]["entities"][0].update(name="input",meaning="관측측정 기록",
        source_artifact_id="data-profile",grain="관측 기록 한 건",key_columns=["row_id"],available_at_column=None,
        properties=[_property("x",availability="static"),_property("outcome",role="outcome",availability="after_outcome")])
    return response


def _pad(payload, schema, defs=None):
    """Fill explicit nullable wire fields for scripted fixtures, never live role logic."""
    defs=defs or schema.get("$defs",{})
    if "$ref" in schema:
        return _pad(payload,defs[schema["$ref"].split("/")[-1]],defs)
    if "anyOf" in schema:
        if payload is None:return None
        for branch in schema["anyOf"]:
            if ("$ref" in branch or (isinstance(payload,list) and branch.get("type")=="array")
                    or (isinstance(payload,dict) and branch.get("type")=="object")):
                return _pad(payload,branch,defs)
        return payload
    if isinstance(payload,dict) and "properties" in schema:
        for k in schema.get("required",[]):
            payload.setdefault(k,None)
        for k in list(payload):
            if k in schema["properties"]:
                payload[k]=_pad(payload[k],schema["properties"][k],defs)
    elif isinstance(payload,list) and "items" in schema:
        return [_pad(v,schema["items"],defs) for v in payload]
    return payload


@pytest.mark.parametrize("premature_finish,row_grain", [(False,False),(True,False),(False,True)])
def test_actual_worker_intake_plan_search_with_no_source_open(tmp_path,monkeypatch,premature_finish,row_grain):
    project,claim,session,mailbox,raw=_launch(tmp_path,row_grain=row_grain)
    from harness.model_lab import declarative_source_vault, declarative_judge
    def denied(*a,**k):pytest.fail("No evaluator source open or score in Search worker")
    monkeypatch.setattr(declarative_source_vault,"open_committed_source",denied)
    monkeypatch.setattr(declarative_judge,"evaluate_synthetic_holdout",denied)
    result,errors=[],[]
    def run():
        try:result.append(run_assessment_intake_and_search(project,claim,session,root=ROOT))
        except BaseException as e:errors.append(e)
    worker=Thread(target=run,daemon=True);worker.start()
    actions=[];seen=set();deadline=monotonic()+30
    while worker.is_alive() and monotonic()<deadline:
        for path in mailbox.glob("*/request.json"):
            if path in seen:continue
            request=json.loads(path.read_bytes());seen.add(path)
            name=request["schema_name"]
            if name in {"ConsultationStep","OntologyProposal"}:
                capabilities=json.loads(request["messages"][1][1])["app_tool_capabilities"]
                assert capabilities["execution_kind"]=="trusted_declarative_assessment"
                assert capabilities["assessment_planning"]["actual_evaluator_authority"] is False
                response=_offer() if name=="ConsultationStep" else _ontology()
                if row_grain:
                    if name=="ConsultationStep":
                        # First response deliberately omits explicit grain authority:
                        # app must reject before displaying/accepting the offer.
                        if not actions:
                            assert "previous_validation_error" not in json.loads(request["messages"][1][1])
                        else:
                            feedback=json.loads(request["messages"][1][1])["previous_validation_error"]
                            assert feedback["reason"]=="missing_observation_unit"
                        response["payload"]["decision_terms"].update(grain_columns=[],row_grain_table="input" if actions else None,
                            signal_columns=[],input_scope="eligible_discretion",objective_spec={"metric_id":"mae"})
                    else:
                        response["payload"]["entities"][0].update(key_columns=[],source_status="documented",
                            properties=[_property(c,availability="static") for c in ["x",*(f"measure_{j}" for j in range(63))]]
                                + [_property("outcome",role="outcome",availability="after_outcome")])
            elif name=="FinalSplitPlanProposal":
                assert "prospective-worker-final-plan" in request["messages"][1][1]
                response={**proposal(assessment_criterion=relative()),"task":"regression","target_col":"outcome",
                          "group_col":None,"row_id_col":None if row_grain else "row_id"}
            elif name=="DeclarativeAssessmentSearchTurn":
                previous=actions.count("DeclarativeAssessmentSearchTurn")
                finish={"action":"finish_search_for_assessment","experiment":None,
                        "reason":"Compare the measured candidate and exact named comparator in separate assessment.",
                        "recommended_bundle_id":None,"missing_signals":None}
                response=((*([finish] if premature_finish else []),
                    {"action":"submit_candidate","experiment":json.dumps({"estimator_id":"linear_regularized",
                        "objective":"mse","feature_cols":["x"],"params":{"alpha":1}}),"reason":None,
                        "recommended_bundle_id":None,"missing_signals":None},
                    {"action":"measure_baseline","experiment":json.dumps({"rule_id":"constant_median"}),
                        "reason":None,"recommended_bundle_id":None,"missing_signals":None},
                    finish))[previous]
            else:pytest.fail(f"Unexpected app role {name}")
            schema=json.loads(request["schema_json"])
            response=_pad(response,schema)
            # Only declared wire properties may be relayed by this fixture.
            from jsonschema import Draft202012Validator
            errors_wire=list(Draft202012Validator(schema).iter_errors(response))
            assert not errors_wire,[(str(e.json_path),e.message) for e in errors_wire][:2]
            actions.append(name)
            write_atomic_bytes(path.parent/"response.json",json_bytes({"request_id":request["request_id"],
                "request_sha256":request["request_sha256"],"raw_response":json.dumps(response,ensure_ascii=False)}))
        sleep(.02)
    worker.join(.2)
    assert not worker.is_alive()
    if errors:raise errors[0]
    finished,=result
    assert finished.ready_for_freeze_choice(),(finished.status,finished.limitations)
    assert finished.compilation.recipe["task"]=="regression"
    assert finished.compilation.recipe.get("row_id_col")==(None if row_grain else "row_id")
    if row_grain:
        assert len(finished.package.approved_inputs)==64
        assert finished.package.decision_terms["row_grain_table"]=="input"
        assert finished.package.decision_terms["grain_columns"]==[]
    assert finished.compilation.recipe["gate"]=={"min_gain":.1}
    assert finished.compilation.baseline_decision["rule_id"]=="constant_median"
    assert finished.development_csv==raw
    assert finished.finish_evidence and finished.search_state["prospective_assessment_search"]
    assert finished.search_state["binding"]["assessment_host_authority"]==claim.authority_sha256
    assert actions==[*["ConsultationStep"]*(1+int(row_grain)),"OntologyProposal","FinalSplitPlanProposal",
                    *(["DeclarativeAssessmentSearchTurn"]*(3+int(premature_finish)))]
    partition=json.loads((project/"run/05_splits/data_partition.json").read_bytes())
    assert partition["external_holdout_descriptor_only"] and partition["holdout_rows"] is None
    assert partition["split_mode"] is None and partition["strategy"] is None and not partition["registered_development_folds"]
    assert not (project/"run/private").exists()
    assert session.state["total_provider_tokens"] is None and session.state["provider_cost"] is None
