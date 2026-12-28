"""Stage-3 evaluator seams exercised only with invented sources and relay files."""
from dataclasses import replace
import json
from time import monotonic

import pytest

from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.combined_assessment_authority import CombinedAssessmentHostAuthority, CombinedScopeLock
from harness.evaluator_failure import EvaluatorProcessFailure
from harness.evaluator_reservation import CustodyContext
from harness.model_lab import app_evaluator_process as process, declarative_source_intake as intake
from harness.model_lab import declarative_frozen as frozen, declarative_sealed_receiver as receiver, referee
from harness.model_lab.declarative_final_choice import decode_assessment_choice
from harness.model_lab.declarative_partition import materialize_static_dev_partitions
from harness.source_intake_reservation import CombinedIntakeState, SourceIntakeLedger
from test_app_evaluator_process import provision
from test_combined_prebody_fixture_composition import _case, _invented_body, _planning_run, _verified_packet
from test_declarative_sealed_receiver import _relay


def _settled(tmp_path, *, mock_actual=False, calls=12):
    descriptor, normalization, source, planning, proposal = _case()
    if mock_actual:
        # Invented identity exercising actual-mode dispatch with a monkeypatched
        # private fetcher only. No actual publisher or network is used.
        source = replace(source, family="mock:invented-full-family", edition="mock:invented-edition",
                         aliases=("mock:invented-alias",))
        planning = replace(planning, source_binding_sha256=source.binding_sha256)
    planning = replace(planning, max_calls=calls)
    relay, result, paths = _planning_run(tmp_path/"metadata-mailbox", descriptor, planning, [proposal])
    evidence, options = _verified_packet(result, paths, descriptor, planning)
    deadline = relay.deadline_monotonic if hasattr(relay, "deadline_monotonic") else relay._deadline
    return dict(source=source, normalization=normalization, descriptor=descriptor, planning=planning,
        expected_planning_authority_sha256=planning.planning_authority_sha256,
        expected_plan_sha256=evidence.proposal.plan.plan_sha256,
        expected_role_evidence_sha256=evidence.role_evidence_sha256,
        observed_admission_calls=result.calls_consumed,
        observed_admission_elapsed_seconds=planning.max_seconds - (deadline-monotonic()),
        planning_deadline_monotonic=deadline, approved_publisher_host="publisher.example",
        **{name:options[name] for name in ("accepted_goal","previous_validation_error","request_json","response_json","diagnostic_json")}), evidence


def _pins(case):
    return dict(plan_sha256=case["expected_plan_sha256"], role_evidence_sha256=case["expected_role_evidence_sha256"])


def _host(tmp_path, case):
    pytest.importorskip("cryptography")
    root = tmp_path/"invented-evaluator"
    root.mkdir(mode=0o700)
    store = SourceIntakeLedger.initialize(root/"intake.sqlite")
    return dict(**case, intake_ledger=store, pinned_store_id=store.store_id,
                evaluator_key=bytes(range(32)), sealed_destination=root/"source.sealed")


def _child_call(child, case):
    args = dict(case)
    positional = [args.pop(name) for name in ("source","normalization","descriptor","planning")]
    return child.acquire_combined_verified_fixture(*positional, fixture_bytes=_invented_body(), **args)


def test_mock_actual_combined_fetch_only_after_verified_reserve_once(tmp_path, monkeypatch):
    case,evidence = _settled(tmp_path,mock_actual=True)
    args = _host(tmp_path,case)
    body = _invented_body()
    calls = []
    def synthetic_fetch(locator, *, deadline_monotonic):
        assert locator == case["source"].locator
        assert deadline_monotonic == case["planning_deadline_monotonic"]
        assert args["intake_ledger"].state_combined(case["source"], **_pins(case)) == CombinedIntakeState("reserved")
        calls.append(True)
        return body, locator
    monkeypatch.setattr(intake,"_fetch_exact",synthetic_fetch)
    result,verified = intake.acquire_approved_combined_source(**args)
    assert type(result) is intake.CombinedSourceIntake
    assert verified.role_evidence_sha256 == evidence.role_evidence_sha256
    assert args["intake_ledger"].verify_combined_receipt(result.receipt) == result.receipt.receipt_sha256
    assert sha256(result.development_csv) == result.receipt.derivation.development_sha256
    assert calls == [True]
    with pytest.raises(ValueError):
        intake.acquire_approved_combined_source(**args)
    assert calls == [True]


@pytest.mark.parametrize("bad", ["goal","plan","evidence","diagnostic","calls","deadline","reset-deadline"])
def test_mock_actual_wrong_prebody_evidence_or_budget_never_fetches(tmp_path, monkeypatch,bad):
    case,_ = _settled(tmp_path,mock_actual=True)
    args = _host(tmp_path,case)
    if bad == "goal":
        args["accepted_goal"] = "Different invented goal."
    elif bad == "plan":
        args["expected_plan_sha256"] = "f"*64
    elif bad == "evidence":
        args["expected_role_evidence_sha256"] = "f"*64
    elif bad == "diagnostic":
        diagnostic = json.loads(args["diagnostic_json"])
        diagnostic["provider_verified"] = True
        args["diagnostic_json"] = json_bytes(diagnostic)
    elif bad == "calls":
        args["observed_admission_calls"] += 1
    elif bad == "deadline":
        args["planning_deadline_monotonic"] = monotonic()-1
    else:
        args["planning_deadline_monotonic"] = monotonic()+2*case["planning"].max_seconds
    monkeypatch.setattr(intake,"_fetch_exact",lambda *a,**k:pytest.fail("No network or body access"))
    with pytest.raises(ValueError):
        intake.acquire_approved_combined_source(**args)
    assert args["intake_ledger"].state_combined(case["source"],**_pins(case)) == CombinedIntakeState("unattempted")


def test_mock_actual_deadline_expires_during_fetch_spends_without_dev(tmp_path,monkeypatch):
    case,_ = _settled(tmp_path,mock_actual=True)
    args = _host(tmp_path,case)
    calls=[]
    def fake_fetch(locator, *, deadline_monotonic):
        calls.append(locator)
        monkeypatch.setattr(intake, "monotonic", lambda:deadline_monotonic+1)
        return _invented_body(), locator
    monkeypatch.setattr(intake,"_fetch_exact",fake_fetch)
    with pytest.raises(ValueError,match="no further body retrieval"):
        intake.acquire_approved_combined_source(**args)
    assert len(calls)==1
    assert args["intake_ledger"].state_combined(case["source"],**_pins(case)).status=="closed_without_receipt"
    assert not args["sealed_destination"].exists()


def test_verified_mode_crossover_never_fetches(tmp_path, monkeypatch):
    case,_ = _settled(tmp_path)
    args = _host(tmp_path,case)
    monkeypatch.setattr(intake,"_fetch_exact",lambda *a,**k:pytest.fail("No real retrieval"))
    with pytest.raises(ValueError):
        intake.acquire_approved_combined_source(**args)
    assert args["intake_ledger"].state_combined(case["source"],**_pins(case)).status=="unattempted"


def _register(registry, store, conf, final, case, result, evidence):
    elapsed = case["planning"].max_seconds - (case["planning_deadline_monotonic"] - monotonic())
    receipt = result.receipt
    authority = CombinedAssessmentHostAuthority(draft_id="a"*32,project_id="a"*32,
        upload_sha256=receipt.derivation.development_sha256,development_sha256=receipt.derivation.development_sha256,
        approved_scope_sha256=case["planning"].approved_scope_sha256,receipt=receipt,
        holdout_alias_digests=tuple(sorted({receipt.raw_sha256,receipt.normalized_sha256})),
        intake_store_id=store.store_id,confirmation_store_id=conf.store_id,final_store_id=final.store_id,
        planning=case["planning"],plan_sha256=case["expected_plan_sha256"],role_evidence_sha256=case["expected_role_evidence_sha256"],
        admission_calls=case["observed_admission_calls"],admission_elapsed_seconds=elapsed,final_capable=True,
        scope_lock=CombinedScopeLock.from_plan_descriptor(plan=evidence.proposal.plan,descriptor=case["descriptor"]))
    public = registry.register_combined(authority,expected_authority_sha256=authority.authority_sha256,
        expected_planning_authority_sha256=case["expected_planning_authority_sha256"],
        observed_admission_calls=case["observed_admission_calls"],observed_admission_elapsed_seconds=elapsed,
        **{name:case[name] for name in ("descriptor","accepted_goal","previous_validation_error","request_json","response_json","diagnostic_json")})
    claim = registry.claim(public["handle"],draft_id="a"*32,project_id="a"*32,
        upload_bytes=result.development_csv,development_bytes=result.development_csv,
        approved_scope_sha256=authority.approved_scope_sha256)
    return claim


def _freeze(claim, dev, bad=False):
    doc = dict(task="regression", target_col="result", feature_cols=["measurement"], row_id_col="observation_id",
        split_mode="kfold", confirmation_fraction=.25,n_splits=3,seed=42,
        final_fit_scope="development_excluding_confirmation", holdout_sha256=claim.authority.holdout_sha256,
        objective_spec={"metric_id":"mae"}, gate={"mean_max":.01})
    if bad:
        # Mechanically valid ordinary recipe, but deviates from approved observation identity.
        doc["row_id_col"] = None
    recipe = json_bytes(doc)
    parts = materialize_static_dev_partitions(dev,recipe,expected_development_sha256=sha256(dev),
        expected_recipe_sha256=canonical_sha256(doc))
    part = parts.receipt
    experiment = {"estimator_id":"linear_regularized","objective":"mse","feature_cols":["measurement"],"params":{"alpha":0.0}}
    training = frozen.FrozenTrainingBinding(part["source_sha256"],part["training_sha256"],part["recipe_sha256"],
        referee._engine_digest(),canonical_sha256(experiment),sha256(b"invented freeze choice"),part["class_order_sha256"])
    model = frozen.fit_frozen(json_bytes({"action":"submit_candidate","experiment":experiment}),parts.training_csv,recipe,training)
    return dict(development_csv=dev, recipe_bytes=recipe,model_bytes=model,training_binding=training,
        partition_receipt_sha256=canonical_sha256(part),candidate_id="decl-"+"a"*24)


@pytest.mark.parametrize("wrong_recipe",[False,True])
def test_verified_fixture_child_typed_confirmation_final_and_keyless_recovery(tmp_path,monkeypatch,wrong_recipe):
    pytest.importorskip("cryptography")
    root,registry,store,conf,final = provision(tmp_path)
    case,evidence = _settled(tmp_path)
    state_dir = root/"verified-fixture"
    with process.AppEvaluatorProcess(state_dir, registry, fixture_only=True) as child:
        result = _child_call(child,case)
        assert type(result) is intake.CombinedFixtureIntake
        claim = _register(registry,store,conf,final,case,result,evidence)
        kwargs = _freeze(claim,result.development_csv,bad=wrong_recipe)
        if wrong_recipe:
            with pytest.raises(EvaluatorProcessFailure,match="confirm"):
                child.confirm(claim,**kwargs)
            assert not (state_dir/"confirmation.json").exists()
            return
        manifest,confirmation = child.confirm(claim,**kwargs)
        assert type(manifest) is receiver.CombinedAppOwnedJudgeManifest
        assert confirmation["schema_version"] == "app-owned-combined-confirmation-receipt.v2"
        assert confirmation["confirmation_passed"] and not confirmation["official_evaluation"]
        proof = conf.state(manifest._frozen("confirmation",manifest.digest())).result_sha256
        packet = receiver.build_sealed_fixture_final_packet(manifest=manifest,confirmation=confirmation,
            confirmation_receipt_sha256=proof,authority_sha256=claim.authority_sha256,
            candidate_id=manifest.candidate_id,baseline_id=None)
        response = json.dumps({"action":"evaluate_frozen","candidate_id":manifest.candidate_id,
            "baseline_id":None,"reason":"Invented fixture choice."})
        relay = _relay(tmp_path/"final-role-mailbox",packet,response)
        binding = receiver.CombinedAppOwnedFinalBinding(manifest.digest(),result.receipt.receipt_sha256,store.store_id,
            kwargs["partition_receipt_sha256"],proof,claim.authority_sha256,manifest.candidate_id,None,
            packet.digest(),canonical_sha256(decode_assessment_choice(packet,response)),relay.digest(),
            claim.authority.model,claim.authority.effort,derivation_sha256=result.receipt.derivation.derivation_sha256)
        evaluated = child.final(claim,binding=binding,prefinal_relay=relay)
        assert evaluated["schema_version"] == "app-owned-combined-final-receipt.v2"
        assert evaluated["fixture_only"] and not evaluated["official_evaluation"]
        assert evaluated["rows"] == result.receipt.derivation.holdout_rows
    read = process.judge._read_body
    def no_sealed_read(path,limit):
        assert path.name != "source.sealed"
        return read(path,limit)
    monkeypatch.setattr(process.judge,"_read_body",no_sealed_read)
    recovered = process.load_committed_app_evaluation(state_dir,registry,claim.authority.project_id)
    assert recovered["final"] == evaluated
    assert recovered["manifest"] == manifest
    assert recovered["binding"] == binding
    assert recovered["receipt_sha256"] == sha256((state_dir/"final.json").read_bytes())
    # Keyless recovery uses the exact committed admission evidence too, never
    # substitutes new role text or decrypts a source to reconstruct provenance.
    diagnostic = json.loads((state_dir/"combined_diagnostic_json").read_bytes())
    diagnostic["provider_verified"] = True
    (state_dir/"combined_diagnostic_json").write_bytes(json_bytes(diagnostic))
    with pytest.raises(ValueError):
        process.load_committed_app_evaluation(state_dir,registry,claim.authority.project_id)
