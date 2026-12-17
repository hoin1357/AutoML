"""Reconcile an interrupted Studio report from bound inputs, never evaluate or fit."""
from __future__ import annotations

import json
from pathlib import Path
import uuid

from ._artifact_io import read_artifact_bytes, read_json, require_plain, sha256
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


def recover_report(output: Path, tokens: int, *, search_only=False):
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
    _check_usage(output, summary, tokens)
    run = output / "07_design_run"
    outcome = read_json(run / "design_result.json")["status"]
    if outcome != design["outcome"]:
        return None
    pre = "deploy_ml" if outcome == "ready_for_holdout" else outcome
    if not search_only and outcome in ("ready_for_holdout", "deploy_rule"):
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
    if directory.exists():
        require_plain(directory)
        directory.rename(output / ("interrupted-report-" + uuid.uuid4().hex))
    return _finish_pipeline(output, summary, status, lambda: build_report_from_run(
        run, design_package_path=output / "04_package/design_package.json",
        ontology_path=output / "06_search_eda/search_eda/ontology.json",
    ), False, prior_report_usage=report.get("llm_usage"))
