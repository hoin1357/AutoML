"""App-owned continuation of the actual prospective worker Search lifecycle.

Only the existing bounded app relay chooses freeze/final actions; the
deterministic application materializes admitted Search rows and fits the exact
selected trusted estimator/baseline. The separate evaluator process owns
Confirmation and final source/key; the research role sees only aggregates.
No ordinary DEV upgrade, no synthetic-to-actual promotion, no automatic model
or criterion selection, no external provider usage claim.
"""
from __future__ import annotations

from pathlib import Path

from harness._artifact_io import json_bytes, read_artifact_bytes, sha256
from harness import _llm_json
from harness.assessment_host import ClaimedAssessmentHost
from harness.assessment_worker import AssessmentSearchResult, _relay_evidence, _combined_projection, _combined_pins
from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport, send_assessment_research_attempt
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import LedgerState
from . import referee, static_feature_profile as feature_profile
from .app_evaluator_process import AppEvaluatorProcess, AppEvaluatorWorkerClient
from .declarative_assessment import _selected_entry, _verified_compilation, _verified_search, _verified_finish, _write_once
from .declarative_baseline import freeze_target_baseline
from .declarative_combined_scope import validate_combined_inner_recipe
from .declarative_final_choice import (
    FreezeSelectionMismatch, build_freeze_choice, build_freeze_recovery, decode_assessment_choice,
)
from .declarative_frozen import FrozenTrainingBinding, fit_frozen
from .declarative_partition import materialize_static_dev_partitions
from .declarative_sealed_receiver import (
    AppOwnedFinalBinding, AppOwnedJudgeManifest, CombinedAppOwnedFinalBinding, CombinedAppOwnedJudgeManifest,
    PrefinalRelayEvidence, build_sealed_fixture_final_packet,
)


def _settle_choice(packet, name, *, output, request, can_retry):
    """Accept one exact research choice. Only a bound freeze semantic rejection can be reconsidered."""
    for ordinal in (1, 2):
        attempt_name = name if ordinal == 1 else "freeze_retry"
        raw, relay, blocked = request(packet, attempt_name)
        if blocked:
            return None, None, packet, blocked
        try:
            choice = decode_assessment_choice(packet, raw)
        except FreezeSelectionMismatch as exc:
            if name != "freeze" or packet.phase != "freeze":
                raise
            # 'request' returns only completed, exact settled relay evidence.
            # Persist pins, not rejected prose. The original wire is retained
            # in the private research journal. No model/criterion is changed.
            rejected = {"phase": "freeze", "attempt_ordinal": ordinal, "reason": exc.code,
                "packet_sha256": packet.digest(), "relay_sha256": relay.digest(),
                "official_access_authorized": False}
            _write_once(output/f"freeze_rejection_{ordinal:02}.json", json_bytes(rejected))
            if ordinal == 2:
                return None, None, packet, "invalid_freeze_choice"
            # A previously explicit stop may only become another stop, so it
            # needs no prefinal reserve. A possibly advancing reply still does.
            if not can_retry(reserve_prefinal=(exc.code == "freeze_missing_measurement")):
                return None, None, packet, "research_budget_exhausted"
            packet = build_freeze_recovery(packet, rejection_sha256=canonical_sha256(rejected), code=exc.code)
            continue
        for field in ("request_json", "response_json", "diagnostic_json"):
            _write_once(output/(name+"_"+field), getattr(relay, field))
        _write_once(output/(name+"_choice.json"), json_bytes(choice))
        return choice, relay, packet, None
    raise AssertionError("Unreachable choice state.")


def run_app_owned_assessment(search, claim, session, evaluator, *, output_dir):
    """Continue one exact app-authored prospective Search with genuine relay choices."""
    if (type(search) is not AssessmentSearchResult or not search.ready_for_freeze_choice()
            or type(claim) is not ClaimedAssessmentHost or claim.authority.final_capable is not True
            or search.assessment_host_authority_sha256 != claim.authority_sha256
            or type(evaluator) not in (AppEvaluatorProcess, AppEvaluatorWorkerClient)
            or type(search.development_csv) is not bytes
            or sha256(search.development_csv) != claim.authority.development_sha256):
        raise ValueError("Require exact fresh prospective Search, claimed app authority and evaluator process endpoint.")
    state, authority = search.search_state, claim.authority
    version = getattr(authority, "feature_transform_version", None)
    profile_options = feature_profile.feature_kwargs(version)
    fixture = state.get("fixture_only")
    source_markers = [v.startswith("synthetic:") for v in (authority.receipt.source.family,
        authority.receipt.source.edition, *authority.receipt.source.aliases)]
    if (type(fixture) is not bool or (fixture and not all(source_markers)) or (not fixture and any(source_markers))
            or (type(evaluator) is AppEvaluatorProcess and evaluator.fixture_only != fixture)
            or state.get("prospective_assessment_search") is not True
            or state.get("binding", {}).get("assessment_host_authority") != claim.authority_sha256):
        raise ValueError("Actual app Search cannot be substituted with a fixture or prior DEV.")
    if not fixture and (state["binding"].get("source_intake_receipt_sha256") != authority.receipt.receipt_sha256
            or state["binding"].get("approved_scope_sha256") != authority.approved_scope_sha256):
        raise ValueError("Actual Search was not bound to this approved source and scope.")
    transport = getattr(session, "transport", None)
    if (type(transport) is not DotAssessmentResearchTransport
            or transport.run_spec().get("feature_transform_version") != version
            or any(transport.run_spec().get(key) != value for key, value in claim.research_settings().items())
            or not callable(getattr(session, "check_cancel", None)) or not callable(getattr(session, "publish", None))):
        raise ValueError("Require the same bounded app research relay and live session.")

    compilation = search.compilation
    plan, contract, recipe_doc, recipe, baseline_plan = _verified_compilation(compilation, app_owned=not fixture)
    combined_scope = _combined_projection(authority)
    if combined_scope is not None:
        claim.verify_source()
        if recipe.holdout_sha256 != authority.holdout_sha256:
            raise ValueError("Compiled recipe differs from the exact derived final slice.")
        validate_combined_inner_recipe(combined_scope.plan, combined_scope.descriptor, search.package,
            contract, recipe_doc, **_combined_pins(combined_scope))
    state, _, layout = _verified_search(state, search.search_state_sha256, compilation=compilation,
        contract=contract, recipe=recipe, development_csv=search.development_csv,
        plan_receipt_sha256=search.plan_receipt_sha256, app_owned=not fixture,
        expected_host_authority_sha256=claim.authority_sha256, **profile_options)
    evidence = search.finish_evidence
    if (evidence.get("expected_host_authority_sha256") != claim.authority_sha256
            or evidence.get("expected_model") != authority.model or evidence.get("expected_effort") != authority.effort):
        raise ValueError("Search finish relay differs from claimed host settings.")
    finish_sha = _verified_finish(state, request_json=evidence["finish_request_json"],
        response_json=evidence["finish_response_json"], diagnostic_json=evidence["finish_diagnostic_json"],
        expected_host_authority_sha256=claim.authority_sha256, expected_model=authority.model,
        expected_effort=authority.effort, **profile_options)
    if not finish_sha:
        raise ValueError("Require actual recorded prospective Search completion relay.")

    output = Path(output_dir)
    run = output.parent
    saved_plan = _llm_json.loads(read_artifact_bytes(run/"05_splits"/"final_plan_receipt.json",limit=2_000_000))
    saved_search = _llm_json.loads(read_artifact_bytes(run/"07_design_run"/"orchestration_state.json",limit=16*1024*1024))
    if (canonical_sha256(saved_plan) != search.plan_receipt_sha256 or canonical_sha256(saved_search) != search.search_state_sha256
            or saved_plan.get("host_authority_sha256") != claim.authority_sha256
            or saved_plan.get("recipe_sha256") != canonical_sha256(recipe_doc)):
        raise ValueError("Durable app plan/Search journal differs from admitted result.")
    output.mkdir(mode=0o700, exist_ok=False)
    _write_once(output/"admission.json", json_bytes({"fixture_only":fixture,"official_evaluation":False,
        "authority_sha256":claim.authority_sha256,"plan_receipt_sha256":search.plan_receipt_sha256,
        "search_state_sha256":search.search_state_sha256,"search_finish_sha256":finish_sha,
        "recipe_sha256":canonical_sha256(recipe_doc)}))
    attempt_count = 0

    def publish(stage,status):
        session.publish(assessment_stage=stage, assessment_status=status, total_provider_tokens=None,
                        provider_cost=None, usage_missing=True)

    def request(packet, name):
        nonlocal attempt_count
        session.check_cancel()
        if transport.remaining_calls <= 0 or transport.remaining_seconds <= 0:
            return None, None, "research_budget_exhausted"
        publish("freeze" if name == "freeze_retry" else name,"running")
        attempt_count += 1
        result = send_assessment_research_attempt(transport, packet.role_context,
            assessment_authority_sha256=claim.authority_sha256)
        _write_once(output/(name+"_attempt.json"), json_bytes({"role":packet.role_context.role,
            "schema_name":packet.role_context.schema_name,"transport_status":result.status,
            "provider_verified":False,"input_tokens":None,"output_tokens":None,"cost":None}))
        session.check_cancel()
        if result.status != "completed":
            return None, None, "transport_failed"
        relay = PrefinalRelayEvidence(*_relay_evidence(transport,packet.role_context,result.output))
        return result.output, relay, None

    def role(packet, name):
        # Keep one original call available for prefinal if a corrected freeze
        # advances. The same transport retains its deadline and total budget.
        return _settle_choice(packet, name, output=output, request=request,
            can_retry=lambda *, reserve_prefinal: (transport.remaining_calls >= 1 + int(reserve_prefinal)
                                                  and transport.remaining_seconds > 0))

    def stop(status,stage,*,development_choice=None,**facts):
        result = {"status":status,"fixture_only":fixture,"official_evaluation":False,
            "provider_verified":False,"usage_accounting":"unknown","followup_role_calls":attempt_count,**facts}
        _write_once(output/"outcome.json",json_bytes(result))
        if development_choice is not None:
            from harness.studio_development_publication import write_development_receipt
            write_development_receipt(output, claim, search, *development_choice)
            result = {**result, "development_report_verified": True}
        publish(stage,status)
        return result

    packet = build_freeze_choice(state,authority_sha256=compilation.authority_sha256,
        recipe_sha256=canonical_sha256(recipe_doc),comparison_rule_id=baseline_plan["rule_id"] if baseline_plan else None)
    choice, relay, packet, blocked = role(packet,"freeze")
    if blocked:
        return stop(blocked,"freeze")
    selected = choice["decision"]
    if selected["action"] != "freeze_for_confirmation":
        return stop(selected["action"],"freeze",research_decision=selected,
                    development_choice=(choice, relay, packet))

    candidate_id, baseline_id = selected["candidate_id"],selected["baseline_id"]
    model_entry = _selected_entry(state,candidate_id,is_baseline=False)
    base_entry = _selected_entry(state,baseline_id,is_baseline=True) if baseline_id else None
    if ((base_entry is None) != (baseline_plan is None)
            or (base_entry is not None and base_entry["experiment"] != {"rule_id":baseline_plan["rule_id"]})):
        raise ValueError("App choice differs from the registered baseline comparison.")
    parts = materialize_static_dev_partitions(search.development_csv,json_bytes(recipe_doc),
        expected_development_sha256=authority.development_sha256,expected_recipe_sha256=canonical_sha256(recipe_doc),
        **profile_options)
    part = parts.receipt
    for entry in (model_entry,base_entry):
        if entry is not None and entry["measurement"]["search_rows"] != part["training_rows"]:
            raise ValueError("Measured model population differs from frozen Search training.")
    classes=layout["class_resolution"]
    if part["class_order_sha256"] != canonical_sha256(classes["classes"] if classes else []):
        raise ValueError("Frozen model class ordering differs from measured Search.")
    model_choice = {"plan_receipt_sha256":search.plan_receipt_sha256,"plan_sha256":compilation.plan_sha256,
        "search_state_sha256":search.search_state_sha256,"actual_search_finish_sha256":finish_sha,
        "freeze_choice_sha256":canonical_sha256(choice),"freeze_relay_evidence_sha256":relay.digest(),
        "selected_measurement_sha256":model_entry["measurement_sha256"]}
    fit_binding = FrozenTrainingBinding(part["source_sha256"],part["training_sha256"],part["recipe_sha256"],
        referee._engine_digest(),model_entry["binding"]["spec_sha256"],canonical_sha256(model_choice),part["class_order_sha256"])
    recipe_bytes = json_bytes(recipe_doc)
    # Only the exact selected Search candidate is fit; no orchestration ranking,
    # parameter rewrite or hidden baseline is introduced by the app.
    session.check_cancel()
    model = fit_frozen(json_bytes({"action":model_entry["action"],"experiment":model_entry["experiment"]}),
        parts.training_csv,recipe_bytes,fit_binding, **profile_options)
    base_bytes = base_decision = None
    if base_entry is not None:
        base_selection = {"presearch_baseline_plan_sha256":canonical_sha256(baseline_plan),
            "plan_receipt_sha256":search.plan_receipt_sha256,"search_state_sha256":search.search_state_sha256,
            "freeze_relay_evidence_sha256":relay.digest(),"freeze_choice_sha256":canonical_sha256(choice),
            "selected_baseline_id":baseline_id,"selected_baseline_measurement_sha256":base_entry["measurement_sha256"]}
        base_decision = canonical_sha256(base_selection)
        base_bytes = freeze_target_baseline(baseline_plan["rule_id"],base_decision,parts.training_csv,recipe_bytes,fit_binding)
        _write_once(output/"baseline_selection.json",json_bytes(base_selection))
    _write_once(output/"freeze_model_binding.json",json_bytes(model_choice))
    _write_once(output/"partition.json",json_bytes(part))
    # Never send Search rows, labels or evaluator capability to the LLM.
    del parts
    session.check_cancel()
    publish("confirmation","running")
    manifest, confirmation = evaluator.confirm(claim,development_csv=search.development_csv,
        recipe_bytes=recipe_bytes,model_bytes=model,training_binding=fit_binding,partition_receipt_sha256=canonical_sha256(part),
        candidate_id=candidate_id,baseline_id=baseline_id,baseline_rule_id=baseline_plan["rule_id"] if baseline_plan else None,
        baseline_decision_sha256=base_decision,baseline_bytes=base_bytes)
    expected_manifest = CombinedAppOwnedJudgeManifest if combined_scope is not None else AppOwnedJudgeManifest
    if (type(manifest) is not expected_manifest or manifest.fixture_only is not fixture
            or manifest.binding != fit_binding or manifest.model_sha256 != sha256(model)
            or manifest.candidate_id != candidate_id or manifest.baseline_id != baseline_id
            or manifest.confirmation_sha256 != part["confirmation_sha256"]
            or manifest.authority_sha256 != claim.authority_sha256):
        raise ValueError("Evaluator Confirmation differs from the exact frozen app candidate.")
    if combined_scope is not None and (manifest.combined_derivation != authority.receipt.derivation
            or manifest.source_full_raw_sha256 != authority.receipt.raw_sha256
            or manifest.holdout_sha256 != authority.holdout_sha256
            or manifest.source_intake_receipt_sha256 != authority.receipt.receipt_sha256):
        raise ValueError("Evaluator Confirmation differs from the committed combined-source derivation.")
    proof = sha256(json_bytes(confirmation))
    if claim.confirmation_ledger.state(manifest._frozen("confirmation",manifest.digest())) != LedgerState("committed",proof):
        raise ValueError("Missing exact ledger-committed app Confirmation.")
    _write_once(output/"confirmation.json",json_bytes(confirmation))
    publish("confirmation","confirmation_committed")

    final_packet = build_sealed_fixture_final_packet(manifest=manifest,confirmation=confirmation,
        confirmation_receipt_sha256=proof,authority_sha256=claim.authority_sha256,candidate_id=candidate_id,baseline_id=baseline_id)
    final_choice, final_relay, final_packet, blocked = role(final_packet,"prefinal")
    if blocked:
        return stop(blocked,"prefinal",confirmation=confirmation)
    if final_choice["decision"]["action"] != "evaluate_frozen":
        return stop(final_choice["decision"]["action"],"prefinal",confirmation=confirmation,
                    research_decision=final_choice["decision"])
    binding_type = CombinedAppOwnedFinalBinding if combined_scope is not None else AppOwnedFinalBinding
    binding = binding_type(manifest.digest(),authority.receipt.receipt_sha256,authority.intake_store_id,
        canonical_sha256(part),proof,claim.authority_sha256,candidate_id,baseline_id,final_packet.digest(),
        canonical_sha256(final_choice),final_relay.digest(),authority.model,authority.effort,
        **({"derivation_sha256":manifest.combined_derivation.derivation_sha256} if combined_scope is not None else {}))
    session.check_cancel()
    publish("holdout","running")
    final = evaluator.final(claim,binding=binding,prefinal_relay=final_relay)
    if (claim.custody.ledger.state(binding.frozen(manifest)) != LedgerState("committed",sha256(json_bytes(final)))
            or final.get("fixture_only") is not fixture or final.get("official_evaluation") is not (not fixture)
            or final.get("model_sha256") != manifest.model_sha256 or final.get("provider_verified") is not False):
        raise ValueError("Evaluator result differs from exact committed frozen app judgment.")
    result = {"status":"assessment_completed","fixture_only":fixture,"official_evaluation":not fixture,
        "provider_verified":False,"usage_accounting":"unknown","followup_role_calls":attempt_count,
        "confirmation":confirmation,"final":final}
    _write_once(output/"outcome.json",json_bytes(result))
    publish("holdout","assessment_completed")
    return result
