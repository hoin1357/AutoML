"""Invented fixture-only hardened temporal child, no actual source access."""
from dataclasses import replace
import json
from time import monotonic

import pytest

from harness._artifact_io import sha256, json_bytes
from harness.contracts.common import canonical_sha256
from harness.evaluator_failure import EvaluatorProcessFailure
from harness.source_intake_reservation import IntakeState
from harness.model_lab import app_temporal_evaluator_process as process
from harness.model_lab.declarative_temporal_contracts import (
    TemporalPlanningAuthority, TemporalHostAuthority, TemporalScopeLock, register_temporal, claim_temporal,
)
from test_app_evaluator_process import provision
from test_declarative_temporal_source import _fixture
import test_temporal_stage1_fixture_composition as composition


def _case(tmp_path,monkeypatch,held_changes=None):
    args,_,parts=_fixture(held_changes=held_changes)
    meta=args["metadata"];descriptor=args["descriptor"];plan=args["plan"]
    planning=TemporalPlanningAuthority(meta.development_source.binding_sha256,meta.final_source.binding_sha256,
        descriptor.descriptor_sha256,canonical_sha256(composition._GOAL),sha256(b"invented approved temporal scope"),
        composition._MODEL,composition._EFFORT,12,90,32768)
    monkeypatch.setattr(composition,"_AUTHORITY",planning.planning_authority_sha256)
    relay,result,paths=composition._run_planning(tmp_path/"planning",descriptor,
        [{"action":"propose","plan":plan.model_dump(mode="json"),"reason":"Invented explicit temporal proposal."}])
    evidence,wire=composition._verify_plan(descriptor,result,paths)
    deadline=relay.deadline_monotonic
    return dict(development_source=meta.development_source,final_source=meta.final_source,
        development_normalization=meta.development_normalization,final_normalization=meta.final_normalization,
        descriptor=descriptor,planning=planning,expected_planning_authority_sha256=planning.planning_authority_sha256,
        expected_plan_sha256=plan.plan_sha256,expected_role_evidence_sha256=evidence.role_evidence_sha256,
        observed_admission_calls=result.calls_consumed,observed_admission_elapsed_seconds=planning.max_seconds-(deadline-monotonic()),
        planning_deadline_monotonic=deadline,approved_development_host="example.invalid",approved_final_host="example.invalid",
        development_fixture_bytes=args["development_csv"],final_fixture_bytes=args["holdout_csv"],
        **{name:wire[name] for name in ("accepted_goal","previous_validation_error","request_json","response_json","diagnostic_json")}),plan


def test_temporal_child_releases_verified_search_only(tmp_path,monkeypatch):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,plan=_case(tmp_path,monkeypatch)
    original_send=process._send
    observed=[]
    def guarded_send(pipe,value):
        if value.get("kind") in {"development_fixture","final_fixture"}:
            assert intake.state(case["final_source"]).status=="reserved"
            observed.append(value["kind"])
        return original_send(pipe,value)
    monkeypatch.setattr(process,"_send",guarded_send)
    with process.TemporalAppEvaluatorProcess(root/"fixture",registry) as child:
        result=child.acquire_fixture(**case)
        assert child.boundary["non_dumpable"] and child.boundary["core_dumps_disabled"]
        assert observed==["development_fixture","final_fixture"]
        assert set(vars(result))=={"metadata","dev_receipt","final_source_binding","folds","frozen_search_indices","frozen_search_csv"}
        assert intake.state(case["final_source"]).receipt==result.final_source_binding.final_receipt
        assert result.frozen_search_csv!=case["development_fixture_bytes"]
        assert b"excluded-invalid-target" not in result.frozen_search_csv
        assert b"invented-081" not in result.frozen_search_csv
        assert b"invented-100" not in result.frozen_search_csv
        assert all(b"invented-081" not in fold.training_csv+fold.validation_csv for fold in result.folds)
        assert 73 not in result.frozen_search_indices and 81 not in result.frozen_search_indices
        assert result.search_release.dev_receipt==result.dev_receipt
        assert not hasattr(process.TemporalEvaluatorWorkerClient,"acquire_fixture")
        assert (root/"fixture"/"source.sealed").is_file()
        assert not (root/"fixture"/"confirmation.csv").exists()
        assert not (root/"fixture"/"confirmation.json").exists()
        with pytest.raises(ValueError):child.acquire_fixture(**case)
    with process.TemporalAppEvaluatorProcess(root/"replacement",registry) as replacement:
        with pytest.raises(EvaluatorProcessFailure,match="acquire"):
            replacement.acquire_fixture(**case)
    assert intake.state(case["final_source"]).status=="committed"


def test_temporal_child_wrong_role_evidence_no_fixture_body_or_source_reservation(tmp_path,monkeypatch):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,plan=_case(tmp_path,monkeypatch)
    diagnostic=json.loads(case["diagnostic_json"])
    diagnostic["provider_verified"]=True
    case["diagnostic_json"]=json_bytes(diagnostic)
    send=process._send
    def guarded(pipe,value):
        assert value.get("kind") not in {"development_fixture","final_fixture"}
        return send(pipe,value)
    monkeypatch.setattr(process,"_send",guarded)
    with process.TemporalAppEvaluatorProcess(root/"fixture",registry) as child:
        with pytest.raises(EvaluatorProcessFailure,match="acquire"):
            child.acquire_fixture(**case)
    assert intake.state(case["final_source"])==IntakeState("unattempted")
    assert not (root/"fixture"/"source.sealed").exists()


def test_temporal_child_cannot_mix_nonsynthetic_identity_or_actual_mode(tmp_path,monkeypatch):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,_=_case(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match="fixture-only"):
        process.TemporalAppEvaluatorProcess(root/"actual",registry,fixture_only=False)
    case["development_source"]=replace(case["development_source"],family="invented-unmarked-source")
    with process.TemporalAppEvaluatorProcess(root/"fixture",registry) as child:
        with pytest.raises(ValueError,match="synthetic"):
            child.acquire_fixture(**case)
    assert intake.state(case["final_source"])==IntakeState("unattempted")


def _register(registry,intake,conf,final,case,plan,result):
    elapsed=case["planning"].max_seconds-(case["planning_deadline_monotonic"]-monotonic())
    authority=TemporalHostAuthority(draft_id="a"*32,project_id="a"*32,
        development_sha256=result.dev_receipt.development_sha256,
        approved_scope_sha256=case["planning"].approved_scope_sha256,
        dev_receipt=result.dev_receipt,final_binding=result.final_source_binding,
        intake_store_id=intake.store_id,confirmation_store_id=conf.store_id,final_store_id=final.store_id,
        planning=case["planning"],scope_lock=TemporalScopeLock.from_plan_descriptor(plan=plan,descriptor=case["descriptor"]),
        admission_calls=case["observed_admission_calls"],admission_elapsed_seconds=elapsed,final_capable=True)
    public=register_temporal(registry,authority,expected_authority_sha256=authority.authority_sha256,
        expected_planning_authority_sha256=case["expected_planning_authority_sha256"],
        observed_admission_calls=case["observed_admission_calls"],observed_admission_elapsed_seconds=elapsed,
        **{key:case[key] for key in ("descriptor","accepted_goal","previous_validation_error","request_json","response_json","diagnostic_json")})
    return claim_temporal(registry,public["handle"],draft_id=authority.draft_id,project_id=authority.project_id,
        development_sha256=authority.development_sha256,approved_scope_sha256=authority.approved_scope_sha256)


def _role_run(mailbox, history, seen, action):
    from threading import Thread
    from time import sleep
    from harness._artifact_io import write_atomic_bytes
    from test_studio_temporal_fixture_e2e import _research_reply
    values,errors=[],[]
    def run():
        try:values.append(action())
        except BaseException as error:errors.append(error)
    thread=Thread(target=run,daemon=True)
    thread.start()
    deadline=monotonic()+20
    while thread.is_alive() and monotonic()<deadline:
        for path in sorted(mailbox.glob("*/request.json")):
            if path in seen:continue
            request=json.loads(path.read_bytes())
            assert "invented-081" not in request["agent_message"] and "invented-100" not in request["agent_message"]
            answer=_research_reply(request,history)
            history.append(request["schema_name"]);seen.add(path)
            write_atomic_bytes(path.parent/"response.json",json_bytes({"request_id":request["request_id"],
                "request_sha256":request["request_sha256"],"raw_response":json.dumps(answer)}))
        sleep(.01)
    thread.join(2)
    assert not thread.is_alive()
    if errors:raise errors[0]
    return values[0]


@pytest.mark.parametrize("late_final",[False,True])
def test_temporal_fixture_exact_search_freeze_confirmation_one_shot_final_and_keyless_recovery(tmp_path,monkeypatch,late_final):
    pytest.importorskip("cryptography")
    from harness.broker.dot_temporal_research_transport import DotTemporalResearchTransport
    from harness.model_lab.declarative_temporal_contracts import TemporalFinalBinding
    from harness.model_lab.declarative_temporal_research import run_temporal_research,run_temporal_prefinal_choice
    from harness.model_lab.declarative_temporal_frozen import fit_temporal_frozen,freeze_temporal_baseline
    from harness.temporal_studio_worker import _training_binding
    from test_declarative_temporal_source import _day
    root,registry,intake,conf,final=provision(tmp_path)
    case,plan=_case(tmp_path,monkeypatch,{"109":{"label_published":_day(115)}} if late_final else None)
    target=root/"fixture"
    with process.TemporalAppEvaluatorProcess(target,registry) as child:
        result=child.acquire_fixture(**case)
        claim=_register(registry,intake,conf,final,case,plan,result)
        authority=claim.authority
        mailbox=tmp_path/"research"
        transport=DotTemporalResearchTransport(mailbox,temporal_research_authority_sha256=claim.authority_sha256,
            model=authority.model,reasoning_effort=authority.effort,max_calls=authority.max_calls,
            max_seconds=authority.max_seconds,max_response_bytes=authority.max_response_bytes,
            deadline_monotonic=case["planning_deadline_monotonic"])
        history,seen=[],set()
        release=result.search_release
        research=_role_run(mailbox,history,seen,lambda:run_temporal_research(transport,plan=plan,
            descriptor=case["descriptor"],search_release=release,accepted_goal=case["accepted_goal"],
            expected_plan_sha256=plan.plan_sha256,expected_receipt_sha256=result.dev_receipt.receipt_sha256,
            expected_research_authority_sha256=claim.authority_sha256,max_search_turns=4,fixture_only=True))
        candidate=_training_binding(research.selected_model,research,"candidate")
        model=fit_temporal_frozen(release,plan,research.method,research.selected_model,candidate)
        base_binding=_training_binding(research.selected_baseline,research,"baseline")
        baseline=freeze_temporal_baseline(release,plan,research.method,research.selected_baseline,base_binding)
        manifest,confirmation=child.confirm(claim,method=research.method,model_binding=candidate,model_bytes=model,
            baseline_binding=base_binding,baseline_bytes=baseline,baseline_rule_id=research.method.comparison_rule_id)
        assert confirmation.passed and not confirmation.official_evaluation
        assert conf.state(manifest.frozen("confirmation",manifest.digest())).result_sha256==confirmation.receipt_sha256
        assert not (target/"final.json").exists()
        choice=_role_run(mailbox,history,seen,lambda:run_temporal_prefinal_choice(transport,plan=plan,method=research.method,
            manifest=manifest,confirmation=confirmation,expected_manifest_sha256=manifest.digest(),
            expected_confirmation_receipt_sha256=confirmation.receipt_sha256,expected_research_authority_sha256=claim.authority_sha256))
        assert choice.decision["action"]=="evaluate_frozen"
        binding=TemporalFinalBinding(manifest_sha256=manifest.digest(),authority_sha256=claim.authority_sha256,
            final_source_binding_sha256=manifest.final_source_binding_sha256,dev_receipt_sha256=manifest.dev_receipt_sha256,
            plan_sha256=manifest.plan_sha256,method_sha256=manifest.method_sha256,
            confirmation_receipt_sha256=confirmation.receipt_sha256,prefinal_request_sha256=choice.request_sha256,
            prefinal_choice_sha256=choice.choice_sha256,prefinal_relay_evidence_sha256=choice.relay_evidence_sha256,
            candidate_id=manifest.candidate_id,baseline_id=manifest.baseline_id,requested_model=authority.model,
            requested_effort=authority.effort)
        if late_final:
            with pytest.raises(EvaluatorProcessFailure) as error:
                child.final(claim,binding=binding,prefinal_relay=choice.relay)
            assert error.value.error_code=="final_source_schema_invalid"
            assert final.state(binding.frozen(manifest)).status=="closed_without_result"
            assert not (target/"final.json").exists()
            failure=json.loads((target/"final.failure.json").read_bytes())
            assert failure["temporal_reason"]=="temporal_source_final_maturity" and not failure["retry_permitted"]
            return
        result=child.final(claim,binding=binding,prefinal_relay=choice.relay)
        assert result.final_gate_passed and not result.official_evaluation
        assert final.state(binding.frozen(manifest)).result_sha256==result.receipt_sha256
        with pytest.raises(EvaluatorProcessFailure):
            child.final(claim,binding=binding,prefinal_relay=choice.relay)
    read=process.judge._read_body
    def no_sealed(path,limit):
        assert path.name!="source.sealed"
        return read(path,limit)
    monkeypatch.setattr(process.judge,"_read_body",no_sealed)
    recovered=process.load_committed_temporal_evaluation(target,registry,claim.authority.project_id)
    assert recovered["final"]==result and recovered["manifest"]==manifest and recovered["model_bytes"]==model
    assert recovered["receipt_sha256"]==result.receipt_sha256
