"""Explicit stock kitchen contract over synthetic development cohort; no real source."""
from dataclasses import asdict, replace
from io import BytesIO
import json
import pickle
import struct

import pytest
from harness.contracts.common import canonical_sha256
from harness.model_lab import fixed_development_multiclass as app, kitchen
from harness.model_lab.candidates.bundle import source_sha256
from harness.model_lab.runtime.common import SCREEN_FAST
from test_studio_predefined_development_plan import fixture

_MATCH = """def fit(train_df, target_col, context):
    return len(context['classes'])

def predict(eval_df, model_state, context):
    return [[float(int(x) == label) for label in range(model_state)] for x in eval_df['f1'].to_numpy()]
"""
_CONSTANT = """def fit(train_df, target_col, context):
    return len(context['classes'])

def predict(eval_df, model_state, context):
    return [[float(label == 0) for label in range(model_state)] for _ in range(len(eval_df))]
"""


class FixtureGrant:
    def __init__(self,payload):
        self.payload=payload
        self.used=False
        self.present=True
    def active(self,pin):
        return self.present and pin==self.payload.execution_sha256
    def consume(self,pin):
        if self.used or not self.active(pin):
            raise PermissionError("fixture_receipt_spent")
        self.used=True
        return self.payload


def case(tmp_path, *, features=("f1",)):
    _,_,live,_,_=fixture(tmp_path)
    columns=("f1","f2","outcome")
    t,v=(0,1,2),(3,4,5)
    train=((0,10,"a"),(1,20,"b"),(2,30,"c"))
    validation=((2,30,"c"),(0,10,"a"),(1,20,"b"))
    layout=live[0].layouts[0].model_copy(update={
      "membership_sha256":app.membership_digest(t,v),
      "training_view_sha256":app.view_digest(columns,t,train),
      "validation_view_sha256":app.view_digest(columns,v,validation)})
    admit=live[0].model_copy(update={"layouts":(layout,)})
    receipt=canonical_sha256(admit.model_dump(mode="json"))
    proposal={"status":"proposed","plan":{"option":layout.option,"task":"multiclass","target":"outcome",
        "features":list(features),"objective_metric_id":"macro_f1"},
        "execution_authority":False,"evaluation_scope":"publisher_defined_development_only",
        "admission_sha256":receipt,"intake_pins_sha256":admit.intake_pins_sha256,
        "first_intent_sha256":admit.first_intent_sha256}
    proposal["proposal_sha256"]=canonical_sha256(proposal)
    choices=app.FixedDevelopmentCandidates(candidate_choice_sha256="6"*64,
        candidate_sha256s=(source_sha256(_MATCH),source_sha256(_CONSTANT)),timeout_seconds=15)
    digest=canonical_sha256({"contract":"fixed-public-development-multiclass-execution-v1",
        "admission_sha256":receipt,"proposal_sha256":proposal["proposal_sha256"],
        "source_sha256":admit.source_sha256,"layout":layout.model_dump(mode="json"),
        "candidates":choices.model_dump(mode="json")})
    payload=app.FixedDevelopmentInputs(digest,admit.source_sha256,"publisher_defined_development_only",t,v,
                                       train,validation,(_MATCH,_CONSTANT))
    host=FixtureGrant(payload)
    capability=app.FixedDevelopmentExecutionCapability(host.active,host.consume)
    return admit,proposal,choices,capability,host


def _wire_response(raw,timeout,*,execution_profile,features=("f1",)):
    assert execution_profile==SCREEN_FAST and 0<timeout<=15
    with BytesIO(raw) as stream:
        request=pickle.load(stream)
        ((prediction,_context),)=pickle.load(stream)
        assert not stream.read(1)
    assert tuple(request["train"].columns)==(*features,"outcome")
    assert request["context"]=={"task":"multiclass","classes":["a","b","c"]}
    assert tuple(prediction.columns)==features and list(prediction.f1)==[2,0,1]
    assert list(prediction.index)==[0,1,2]  # canonical predicted frame, not source membership.
    heads=list(prediction.f1) if request["source"]==_MATCH else [0,0,0]
    reply=json.dumps({"predictions":[[[float(head==label) for label in range(3)] for head in heads]]}).encode()
    return struct.pack("!Q",len(reply))+reply


def _assert_result(args, result):
    _,proposal,choices,_,host=args
    assert result["official_evaluation"] is result["model_exported"] is False
    assert result["evaluation_scope"]=="publisher_defined_development_only" and host.used
    assert result["proposal_sha256"]==proposal["proposal_sha256"]
    assert [m.candidate_sha256 for m in result["observations"]]==list(choices.candidate_sha256s)
    assert [m.value for m in result["observations"]]==pytest.approx([1.0,1/6])
    assert all({*asdict(m)}=={"candidate_sha256","layout","objective_metric_id","train_rows",
                               "validation_rows","value"} for m in result["observations"])


def test_deterministic_no_native_fit_worker_boundary(tmp_path,monkeypatch):
    args=case(tmp_path)
    calls=[]
    def runner(*a,**kw):
        calls.append(1)
        return _wire_response(*a,**kw)
    monkeypatch.setattr(kitchen,"run_worker",runner)
    with pytest.raises(PermissionError,match="disabled"):
        app.execute_fixed_development_multiclass(*args[:4])
    assert calls==[] and not args[-1].used
    result=app.execute_fixed_development_multiclass(*args[:4],enabled=True)
    _assert_result(args,result)
    with pytest.raises(PermissionError,match="spent"):
        app.execute_fixed_development_multiclass(*args[:4],enabled=True)
    assert len(calls)==2


@pytest.mark.parametrize("case_name",["different_membership","wrong_bytes","wrong_source","wrong_artifacts","drift_before_call"])
def test_wrong_cohort_bytes_or_binding_never_fit(tmp_path,monkeypatch,case_name):
    args=case(tmp_path); host=args[-1]
    monkeypatch.setattr(kitchen,"run_worker",lambda *_a,**_kw: pytest.fail("unexpected fit"))
    if case_name=="different_membership":
        host.payload=replace(host.payload,validation_ordinals=(0,4,5))
    elif case_name=="wrong_bytes":
        host.payload=replace(host.payload,validation_rows=((2,30,"a"),(0,10,"a"),(1,20,"b")))
    elif case_name=="wrong_source":
        host.payload=replace(host.payload,source_sha256="f"*64)
    elif case_name=="wrong_artifacts":
        host.payload=replace(host.payload,candidate_sources=(_CONSTANT,_MATCH))
    else:
        host.present=False
    with pytest.raises(PermissionError):
        app.execute_fixed_development_multiclass(*args[:4],enabled=True)


@pytest.mark.parametrize("edit",[{"objective_metric_id":"accuracy"},{"option":"alternate"},{"features":["f2"]}])
def test_rehashed_alternative_role_selection_cannot_reuse_permission(tmp_path,monkeypatch,edit):
    admit,proposal,choices,cap,host=case(tmp_path)
    monkeypatch.setattr(kitchen,"run_worker",lambda *_a,**_kw: pytest.fail("unexpected fit"))
    changed={**proposal,"plan":proposal["plan"]|edit}
    changed["proposal_sha256"]=canonical_sha256({k:v for k,v in changed.items() if k!="proposal_sha256"})
    with pytest.raises(PermissionError):
        app.execute_fixed_development_multiclass(admit,changed,choices,cap,enabled=True)
    assert not host.used


def test_revoked_after_measurements_releases_no_scores(tmp_path,monkeypatch):
    args=case(tmp_path)
    calls=[]
    def runner(*a,**kw):
        calls.append(1)
        answer=_wire_response(*a,**kw)
        if len(calls)==2: args[-1].present=False
        return answer
    monkeypatch.setattr(kitchen,"run_worker",runner)
    with pytest.raises(PermissionError,match="unavailable"):
        app.execute_fixed_development_multiclass(*args[:4],enabled=True)
    assert len(calls)==2


def genuine_windows_fixed_development(tmp_path):
    """Opt-in native Windows fixture only; no branch/workflow activation."""
    import os
    from harness.model_lab.runtime import select_backend
    assert os.name=="nt" and select_backend()=="windows_guarded"
    args=case(tmp_path)
    _assert_result(args,app.execute_fixed_development_multiclass(*args[:4],enabled=True))


def test_full_view_pin_does_not_force_all_columns_or_assume_feature_order(tmp_path,monkeypatch):
    narrow=case(tmp_path/"narrow")
    wider=case(tmp_path/"wider", features=("f2","f1"))
    assert narrow[0].layouts[0].training_view_sha256==wider[0].layouts[0].training_view_sha256
    assert narrow[-1].payload.execution_sha256!=wider[-1].payload.execution_sha256
    monkeypatch.setattr(kitchen,"run_worker",lambda *a,**kw: _wire_response(*a,**kw,features=("f2","f1")))
    _assert_result(wider,app.execute_fixed_development_multiclass(*wider[:4],enabled=True))
