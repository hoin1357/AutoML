"""Reconcile an interrupted Studio report from bound inputs, never evaluate or fit."""
from __future__ import annotations

import json
from pathlib import Path
import uuid

from ._artifact_io import ArtifactIntegrityError, read_artifact_bytes, read_json, require_plain, sha256
from .contracts.common import canonical_sha256
from .model_lab.orchestration.journal import atomic_json


def report_inputs(output, summary):
    files = ("04_package/design_package.json", "05_splits/execution_contract.json",
             "06_search_eda/search_eda/ontology.json", "07_design_run/design_result.json")
    values = {}
    for name in files:
        path = output / name
        for directory in path.relative_to(output).parents:
            require_plain(output / directory)
        values[name] = sha256(read_artifact_bytes(path))
    return canonical_sha256(dict(inputs=values, conditions=summary.get("deployment_conditions", [])))


def report_digest(directory, step):
    require_plain(directory)
    files = ["customer_report." + ext for ext in ("json", "html", "md")]
    if step.get("input_template"):
        files.append("input_template.csv")
    return canonical_sha256({name: sha256(read_artifact_bytes(directory / name)) for name in files})


def apply_receipt(summary, step, receipt, status, pre_holdout_recommendation):
    status = receipt.get("deployment_recommendation", status)
    summary["pre_holdout_recommendation"] = receipt.get("pre_holdout_recommendation", pre_holdout_recommendation)
    summary["deployment_recommendation"] = receipt.get("deployment_recommendation")
    step["evaluation_status"] = receipt["status"]
    fields = ("status", "reason", "pre_holdout_recommendation", "deployment_recommendation", "official_gate_results")
    summary["holdout"] = {key: receipt[key] for key in fields if key in receipt}
    # The sealed score stays intact. Operational approval still requires the ontology checks.
    if summary.get("deployment_conditions") and status in {"deploy_ml", "deploy_rule"}:
        status = "pending_operations"
        summary["deployment_recommendation"] = None
    return status


def _check_usage(output, summary, tokens):
    from .pipeline import _empty_usage, _add_attempt

    usage = _empty_usage()
    for index, line in enumerate(read_artifact_bytes(output / "llm_attempts.jsonl").splitlines(), 1):
        attempt = json.loads(line)
        if attempt["call"] != index:
            raise ValueError("Interrupted report has an incomplete attempt ledger.")
        _add_attempt(usage, attempt)
    if (usage["known_tokens"] != tokens or usage["unknown_usage_calls"]
            or usage != summary["llm_usage"]["total"]):
        raise ValueError("Interrupted report token accounting is uncertain.")


def assessment_receipt(phase, status):
    return {"schema_version": "study-decision-receipt.v1", "phase": phase, "status": status}


def assessment_phase(summary):
    """Only an intact final assessment may be supplied to an advisory role."""
    steps = summary.get("stages", {})
    holdout = steps.get("holdout", {})
    if holdout.get("status") != "completed":
        return None
    if (holdout.get("evaluation_status") == "OFFICIAL_HOLDOUT_SCORED"
            and summary.get("holdout", {}).get("status") == "OFFICIAL_HOLDOUT_SCORED"
            and holdout.get("receipt") in {"07_design_run/confirmation/holdout.json",
                                          "07_design_run/rule_evaluation/holdout.json"}):
        return "holdout"
    if (steps.get("design_run", {}).get("outcome") == "confirmation_failed"
            and holdout.get("evaluation_status") == "skipped" and not holdout.get("receipt")
            and summary.get("deployment_recommendation") is None
            and summary.get("holdout") == {"status": "skipped", "reason": "confirmation_failed"}):
        return "confirmation"
    return None


def assessment_packet(output, summary, phase):
    """Same exact verified aggregation for live advice and a read-only recovery."""
    from .model_lab import referee
    from .reporting.study_decision import StudyDecisionInput

    rule = phase == "holdout" and summary.get("pre_holdout_recommendation") == "deploy_rule"
    run = output / "07_design_run" / ("rule_evaluation" if rule else "confirmation")
    evidence = referee.study_decision_evidence(run, phase=phase)
    if phase == "holdout":
        evidence = [*evidence, {"evidence_id": "holdout.operational_conditions_pending",
                                "kind": "constraint", "code": "operational_conditions_pending",
                                "value": bool(summary.get("deployment_conditions"))}]
    return StudyDecisionInput.model_validate({"phase": phase, "evidence": evidence})


def _prescore_disposition(output, summary, stage, design_result):
    """Recover only a committed skip or a stage that had not entered the scorer."""
    from .broker.pre_holdout_decision import PreHoldoutContext, validate_pre_holdout_decision
    from .pipeline import _bound_holdout_candidate

    audit = summary.get("pre_holdout_decision")
    if audit is None or design_result.get("status") != "ready_for_holdout":
        return None
    candidate_id = design_result["selected_bundle_id"]
    contract = read_json(output / "05_splits/execution_contract.json")
    binding = _bound_holdout_candidate(output / "07_design_run", candidate_id,
                                       contract["contract_id"], contract["holdout_sha256"],
                                       verify_confirmation=True)
    if (audit.get("schema_version") != "studio-pre-holdout-receipt.v1" or audit.get("candidate_id") != candidate_id
            or audit.get("binding_sha256") != binding):
        raise ValueError("Recovered pre-assessment choice differs from the frozen candidate.")
    decision = None
    if audit["status"] == "completed":
        decision = validate_pre_holdout_decision(
            PreHoldoutContext(candidate_id=candidate_id, confirmation_passed=True), audit["decision"])
    if not stage.get("receipt") and (stage["status"] == "pending" or (
            stage["status"] == "completed" and stage.get("evaluation_status") == "skipped"
            and summary.get("holdout") == {"status": "skipped", "reason": "pre_holdout_decision_deferred"})):
        return "deferred"
    if decision is not None and decision["action"] == "evaluate_frozen":
        return "authorized"
    raise ValueError("Official assessment has no matching pre-assessment choice.")


def recover_report(output: Path, tokens: int, *, search_only=False, unsettled_advice=False):
    """Consume a verified receipt, not the holdout. No provider credentials or raw data needed."""
    from .model_lab import referee
    from .pipeline import _finish_pipeline
    from .reporting.customer_report import build_report_from_run

    require_plain(output)
    summary_path = output / "pipeline_summary.json"
    summary = read_json(summary_path)
    steps = summary["stages"]
    design = steps.get("design_run", {})
    stage = steps.get("holdout")
    if (summary["schema_version"] != "pipeline-summary.v1" or Path(summary["output_dir"]) != output.absolute()
            or not stage or design.get("status") != "completed" or not design.get("report_inputs")
            or design["report_inputs"] != report_inputs(output, summary)):
        return None
    run = output / "07_design_run"
    design_result = read_json(run / "design_result.json")
    outcome = design_result["status"]
    if outcome != design["outcome"]:
        return None
    disposition = _prescore_disposition(output, summary, stage, design_result)
    audit = summary.get("pre_holdout_decision") or {}
    if unsettled_advice and disposition == "deferred":
        if audit.get("status") not in {"pending", "usage_unconfirmed"}:
            return None
    elif unsettled_advice:
        phase = assessment_phase(summary)
        advice = summary.get("study_decision", {})
        if (not phase or advice.get("phase") != phase
                or steps.get("study_decision", {}).get("status") not in {"running", "completed"}
                or advice.get("status") not in {"pending", "usage_unconfirmed"}):
            return None
    else:
        _check_usage(output, summary, tokens)
    pre = "deploy_ml" if outcome == "ready_for_holdout" else outcome
    if disposition == "deferred":
        receipt = {"status": "skipped", "reason": "pre_holdout_decision_deferred"}
        outcome = "holdout_deferred"
        if audit["status"] == "pending":
            decision_step = steps.get("pre_holdout_decision")
            if decision_step is None:
                return None
            audit["status"] = "usage_unconfirmed" if unsettled_advice else "interrupted"
            decision_step.update(status="failed", outcome=audit["status"])
    elif not search_only and outcome in ("ready_for_holdout", "deploy_rule"):
        rule = outcome == "deploy_rule"
        directory = run / ("rule_evaluation" if rule else "confirmation")
        require_plain(directory)
        receipt = referee.recover_holdout_receipt(directory, approve_rule=rule)
        if receipt["status"] != "OFFICIAL_HOLDOUT_SCORED" or receipt.get("pre_holdout_recommendation", pre) != pre:
            return None
        stage["receipt"] = f"07_design_run/{directory.name}/holdout.json"
    elif (stage.get("evaluation_status") == "skipped" and stage["status"] == "completed"
          and not stage.get("receipt") and summary.get("holdout", {}).get("status") == "skipped"
          and outcome in {"search_only", "ready_for_holdout", "deploy_rule", "needs_enrichment",
                          "no_qualified_candidate", "confirmation_failed", "confirmation_interrupted"}):
        receipt = summary["holdout"]
        if outcome == "deploy_rule":
            outcome = "ready_for_holdout"
    else:
        return None
    previous = summary.get("holdout")
    status = apply_receipt(summary, stage, receipt, outcome, pre)
    if previous is not None and previous != summary["holdout"]:
        raise ValueError("Recovered result conflicts with the published summary.")
    stage["status"] = "completed"
    stage.pop("error_type", None)
    report = steps.get("customer_report", {})
    directory = output / "08_report"
    if report.get("status") == "completed":
        if (report.get("report_digest") != report_digest(directory, report)
                or summary["status"] not in {"running", status}):
            raise ValueError("Completed report does not match its receipt.")
        summary["status"] = status
        atomic_json(summary_path, summary)
        return summary
    if "prediction_review" in summary or "alternative_research" in steps:
        # Never silently discard a review decision or replace an unfinished supplemental study.
        return None
    if phase := assessment_phase(summary):
        advice = summary.get("study_decision") or assessment_receipt(phase, "interrupted")
        if advice["status"] == "pending":
            advice["status"] = "usage_unconfirmed" if unsettled_advice else "interrupted"
        elif advice["status"] == "completed":
            from .reporting.study_decision import validate_study_decision

            try:
                packet = assessment_packet(output, summary, phase)
                if (advice["phase"] != phase
                        or advice["evidence_sha256"] != canonical_sha256(packet.model_dump(mode="json"))):
                    raise ValueError("Study advice does not match the immutable assessment.")
                advice["decision"] = validate_study_decision(packet, advice["decision"]).model_dump(mode="json")
            except (OSError, ArtifactIntegrityError, ValueError, KeyError, TypeError):
                advice = assessment_receipt(phase, "invalid_decision")
        if advice["status"] != "completed":
            advice.pop("decision", None)
        summary["study_decision"] = advice
        if steps.get("study_decision", {}).get("status") == "running":
            steps["study_decision"].update(status="failed", outcome=advice["status"])
    if directory.exists():
        require_plain(directory)
        directory.rename(output / ("interrupted-report-" + uuid.uuid4().hex))
    return _finish_pipeline(output, summary, status, lambda: build_report_from_run(
        run, design_package_path=output / "04_package/design_package.json",
        ontology_path=output / "06_search_eda/search_eda/ontology.json",
    ), False, prior_report_usage=report.get("llm_usage"))
