"""Synthetic no-fit scope/role proof and reproduction of the old stock split limitation."""
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from harness import studio_lifecycle
from harness._artifact_io import sha256
from harness._pipeline_partition import partition_dataset
from harness.broker.transport import TransportResult
from harness.contracts.common import canonical_sha256
from harness.model_lab.development_cv import DevelopmentCVPlan
from harness.model_lab.split_designer import split_plan_wire_schema
from harness.studio_intake_custody import IntakeTransmissionPermit, seal_intake
from harness.studio_predefined_development_plan import (
    ClassificationTarget, PredefinedPlanningAdmission, PredefinedPlanningCapability, PublicDevelopmentLayout,
    propose_predefined_development,
)
from test_development_cv import example

pytestmark = pytest.mark.local_contract
_PLAN = {"option":"published-v1","task":"multiclass","target":"outcome","features":["f2","f1"],
         "objective_metric_id":"macro_f1"}
_REVIEW = {"research_intent":"predictive_research","strategy":"single","indices":[0],"first_intent_sha256":"f"*64}
_SOURCE=b"f1,f2,outcome\r\n1,0,a\r\n2,1,b\r\n3,0,c\r\n4,1,a\r\n5,0,b\r\n6,1,c\r\n"


def fixture(tmp_path, *, task="multiclass"):
    project=tmp_path.resolve()/("5"*32)
    project.mkdir(parents=True,mode=0o700)
    columns=("f1","f2","outcome")
    source_digest=sha256(_SOURCE)
    (project/"input.csv").write_bytes(_SOURCE)
    generation="6"*32
    meta={"id":project.name,"resume_contract":studio_lifecycle.resume_contract(),"autonomous_research_intake":"v1",
          "search_only":True,"provider":"dot_assisted","public_research":False,"model":"gpt-6.2-astra","effort":"ultra",
          "max_seconds":30,"dot_max_calls":2,"message":"Fixture predictive study.", "profile":{"columns":list(columns)}}
    studio_lifecycle.save(project/"meta.json",meta)
    studio_lifecycle.register(project,os.getpid(),generation)
    permit=IntakeTransmissionPermit(source_digest,columns,"7"*64,lambda:"7"*64)
    custody=seal_intake(project,generation,permit,current_catalog_sha256=lambda:None,
                        origin_meta_sha256=canonical_sha256(meta))
    layout=PublicDevelopmentLayout(option="published-v1",source_rows=6,train_rows=3,validation_rows=3,
        publisher_edition_sha256="8"*64,custodian_receipt_sha256="9"*64,membership_sha256="a"*64,
        training_view_sha256="b"*64,validation_view_sha256="c"*64,same_source_disjoint_and_exhaustive=True,
        scope="publisher_defined_development_only")
    admit=PredefinedPlanningAdmission(project_id=project.name,source_sha256=source_digest,
        intake_pins_sha256=custody.pins_sha256,first_intent_sha256=_REVIEW["first_intent_sha256"],layouts=(layout,),
        targets=(ClassificationTarget(column="outcome",task=task),),inputs=("f1","f2"))
    expected=canonical_sha256(admit.model_dump(mode="json"))
    live,used=[admit],[]
    def use(digest):
        if used or digest!=expected:
            return False
        used.append(digest)
        return True
    cap=PredefinedPlanningCapability(expected,lambda:live[0],use)
    return project,custody,live,used,cap


class Scripted:
    """Deterministic in-process responder only: no provider, fit or evaluator."""
    def __init__(self, payload, after=lambda:None):
        self.payload,self.after=payload,after
        self.calls=[]
    def send(self, context):
        self.calls.append(context)
        self.after()
        return TransportResult(status="completed",output=json.dumps(self.payload))


def test_stock_repartitions_instead_of_reusing_publisher_development_assignment(tmp_path):
    records=[f"{i},{i%2},{i%3}\r\n" for i in range(30)]
    header="f1,f2,outcome\r\n"
    full=tmp_path/"all-development.csv"; full.write_bytes((header+"".join(records)).encode())
    stock=partition_dataset(full,tmp_path/"stock",target="outcome",task="multiclass",split_mode="stratified_kfold")
    assert stock.metadata["supplied_holdout"] is False and stock.metadata["holdout_rows"]==6
    # A fixed publisher validation suffix of the same size is not the app's generated set.
    assert stock.holdout_path.read_bytes()!=(header+"".join(records[-6:])).encode()
    assert "predefined_development" not in split_plan_wire_schema()["properties"]["split_mode"]["enum"]
    with pytest.raises(ValueError,match="Unsupported partition split mode"):
        partition_dataset(full,tmp_path/"unsupported",split_mode="predefined_development")
    assert not (tmp_path/"unsupported").exists()
    with pytest.raises(ValidationError):
        DevelopmentCVPlan.model_validate(example().model_dump() | {"task":"multiclass","row_count":15120,
            "metric_id":"macro_f1","folds":example().folds[:1]})


def test_preserves_role_order_and_never_auto_selects_plan(tmp_path):
    project,custody,live,used,cap=fixture(tmp_path)
    before={p.name for p in project.iterdir()}
    transport=Scripted({"action":"propose","plan":_PLAN,"reason":"Compare within the donor development sample."})
    result=propose_predefined_development(transport,cap,_REVIEW,custody=custody)
    assert result["status"]=="proposed" and result["plan"]==_PLAN and result["execution_authority"] is False
    assert result["proposal_sha256"]==canonical_sha256({k:v for k,v in result.items() if k!="proposal_sha256"})
    ctx,=transport.calls
    assert ctx.role=="predefined_development_proposal" and ctx.schema_name=="PredefinedDevelopmentEnvelope"
    user=json.loads(ctx.messages[1][1])
    assert user["choices"]==[{"option":"published-v1","train_rows":3,"validation_rows":3}]
    assert user["target_options"]==[{"column":"outcome","task":"multiclass"}]
    assert user["spatial_or_production_independence_established"] is user["validated_input_availability"] is False
    assert all(value not in ctx.messages[1][1] for value in ("input.csv","1,0,a",str(project),
        live[0].source_sha256,live[0].layouts[0].training_view_sha256,live[0].layouts[0].custodian_receipt_sha256))
    assert len(used)==1 and before=={p.name for p in project.iterdir()}
    assert propose_predefined_development(transport,cap,_REVIEW,custody=custody)=={"status":"unavailable"}
    assert len(transport.calls)==1


@pytest.mark.parametrize("mutation", [{"option":"unknown"}, {"task":"binary"}, {"target":"f1"},
    {"features":["f1","outcome"]}, {"features":["f1","f1"]},{"objective_metric_id":"f1"},{"objective_metric_id":"mae"}])
def test_never_substitutes_invalid_model_choices(tmp_path,mutation):
    project,custody,_,used,cap=fixture(tmp_path)
    answer=Scripted({"action":"propose","plan":_PLAN|mutation,"reason":"Fixture only."})
    result=propose_predefined_development(answer,cap,_REVIEW,custody=custody)
    assert result=={"status":"rejected","reason":"predefined_option_not_admitted"}
    assert len(used)==1 and not (project/"run").exists()


def test_hold_is_preserved(tmp_path):
    project,custody,_,_,cap=fixture(tmp_path)
    answer=Scripted({"action":"hold","plan":None,"reason":"Prediction-time availability was not established."})
    result=propose_predefined_development(answer,cap,_REVIEW,custody=custody)
    assert result=={"status":"held","reason":"Prediction-time availability was not established.",
                    "execution_authority":False}
    assert not (project/"run").exists()


@pytest.mark.parametrize("case",["receipt_revoked","wrong_intent","scope_drift","mint_denied"])
def test_scope_blocked_before_mailing_or_after_drift(tmp_path,case):
    _,custody,live,used,cap=fixture(tmp_path)
    intent=_REVIEW
    answer=Scripted({"action":"propose","plan":_PLAN,"reason":"Synthetic test."})
    if case=="receipt_revoked":
        live[0]=None
    elif case=="wrong_intent":
        intent=_REVIEW|{"first_intent_sha256":"1"*64}
    elif case=="mint_denied":
        cap=replace(cap,consume_planning_turn=lambda _:False)
    else:
        answer.after=lambda:live.__setitem__(0,None)
    result=propose_predefined_development(answer,cap,intent,custody=custody)
    if case=="scope_drift":
        assert result=={"status":"rejected","reason":"predefined_scope_changed"}
        assert len(used)==len(answer.calls)==1 and "plan" not in result
    else:
        assert result=={"status":"unavailable"} and not used and not answer.calls


def test_binary_explicit_metric_no_class_values_on_wire(tmp_path):
    _,custody,_,_,cap=fixture(tmp_path, task="binary")
    decision=_PLAN | {"task":"binary","objective_metric_id":"log_loss"}
    answer=Scripted({"action":"propose","plan":decision,"reason":"Internal comparison only."})
    result=propose_predefined_development(answer,cap,_REVIEW,custody=custody)
    assert result["plan"]==decision and result["execution_authority"] is False
    wire=json.loads(answer.calls[0].messages[1][1])
    assert wire["target_options"]==[{"column":"outcome","task":"binary"}]
    assert not any("class_values" in item for item in wire["target_options"])


@pytest.mark.parametrize("wrong", [
    {"action":"propose","plan":None,"reason":"No implicit plan."},
    {"action":"hold","plan":_PLAN,"reason":"No hidden proposal."},
    {"action":"propose","plan":{k:v for k,v in _PLAN.items() if k!="objective_metric_id"},
     "reason":"No implicit objective."},
    {"action":"propose","plan":{k:v for k,v in _PLAN.items() if k!="option"},
     "reason":"No implicit split."},
])
def test_missing_action_parameters_do_not_create_a_plan(tmp_path,wrong):
    _,custody,_,_,cap=fixture(tmp_path)
    result=propose_predefined_development(Scripted(wrong),cap,_REVIEW,custody=custody)
    assert result["status"]=="rejected" and "plan" not in result
