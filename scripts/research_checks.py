"""Read published Studio evidence only. Never import a fitted model or open sealed rows."""

import csv
import hashlib
from html import unescape
import json
from math import isfinite
from pathlib import Path

from harness._artifact_io import read_artifact_bytes, read_json
from harness._llm_usage import settled_usage
from harness.contracts.common import canonical_sha256
from harness.model_lab.alternatives import verified_comparison
from harness.model_lab.design_agreement import bind_customer_decision
from harness.model_lab.design_package import (
    ExecutionContract, build_execution_contract, execution_contract_to_referee_recipe, load_design_package,
)
from harness.reporting.customer_report import CustomerFeedbackReport, _amount, _brief, _ontology_feature_meanings


CONSULTATION_ONLY = {"blocked_needs_data", "rule_first", "evaluation_criteria_unresolved"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _agreement(run, case, report):
    directory = run / "02_consultation"
    receipt = read_json(directory / "consultation_receipt.json")
    transcript = read_json(directory / "transcript.json")
    agreement = read_json(directory / "design_agreement.json")
    decision = bind_customer_decision(None, consultation_receipt=receipt, transcript=transcript)
    require(receipt["handoff_accepted"] and all(canonical_sha256(value) == canonical_sha256(agreement.get(key))
            for key, value in decision.evidence.items()), "Consent or transcript does not match the last offer.")
    if case.messages:
        messages = [m["text"] for m in transcript if m["role"] == "customer"]
        require(messages == case.messages or (case.accept and messages == [*case.messages, case.accept]),
                "Customer turns changed or were skipped.")
    terms = agreement["handoff"]["decision_terms"]
    if report.recommendation_code in CONSULTATION_ONLY:
        return agreement, terms
    overview = report.decision_overview
    for key in ("action", "decision_time", "capacity", "prediction_horizon", "prediction_target"):
        name = "target" if key == "prediction_target" else key
        expected = terms.get(key)
        if key == "prediction_horizon" and expected is None:
            expected = ""  # DecisionOverview represents an unspecified horizon as empty text.
        if key == "prediction_target":
            expected = expected or read_json(run / "05_splits/execution_contract.json")["target_col"]
            meanings = _ontology_feature_meanings(read_json(run / "06_search_eda/search_eda/ontology.json"))
            expected = meanings.get(expected, expected)
        require(overview and getattr(overview, name) == expected, f"Report changed agreed {key}.")
    return agreement, terms


def _check_deferral(run, case, report):
    brief = _brief(report)
    require(case.expect.get("status") == report.recommendation_code and not case.prediction
            and not brief.approved and brief.action and brief.warning,
            "Unplanned deferral or missing evidence and next action.")
    for suffix in ("html", "md"):
        text = unescape((run / f"08_report/customer_report.{suffix}").read_text(encoding="utf-8"))
        require(brief.action in text and brief.warning.split(" · ")[0] in text,
                f"Missing {suffix} explanation of deferral.")


def _contract(run, agreement, terms):
    package = load_design_package(run / "04_package/design_package.json")
    require(package.agreement["handoff"] == agreement["handoff"] and package.decision_terms == terms,
            "Package changed the customer agreement.")
    raw = read_json(run / "05_splits/execution_contract.json")
    contract = ExecutionContract.model_validate(raw)
    require(build_execution_contract(package, raw) == contract, "Contract differs from the validated package.")
    recipe = execution_contract_to_referee_recipe(contract)
    for directory in ("05_splits", "07_design_run"):
        require(recipe == read_json(run / directory / "recipe.json"), f"Recipe drift at {directory}.")
    eda = read_json(run / "06_search_eda/search_eda/search_eda.json")
    require(eda["holdout_rows_exposed"] == eda["confirmation_rows_exposed"] == 0
            and eda["tools_sha256"] == canonical_sha256(eda["tools"]), "Search inspection boundary mismatch.")
    return contract


def _alternatives(run, summary, terms, report):
    stage = summary["stages"].get("alternative_research", {})
    studies = stage.get("studies", [])
    expected = [ref["column"] for ref in terms.get("alternative_outcomes") or []]
    require([s["target"] for s in studies] == expected and not stage.get("holdout_scored"),
            "Missing, added or independently scored alternative.")
    presented = {row.target: row for row in report.alternative_results or []}
    for index, study in enumerate(studies, 1):
        row = presented.pop(study["target"])
        require(row.status == study["status"], "Alternative status mismatch.")
        if row.status == "search_only":
            folder = run / "alternative_research" / str(index) / "run"
            state = read_json(folder / "orchestration_state.json")
            require(state["budget"]["search_only"] and not state["confirmation"]
                    and not list(folder.glob("*/holdout.json")), "Alternative used reserved evidence.")
            scores = verified_comparison(state, state["selected_bundle_id"], row.metric)
            require(all(getattr(row, k) == study[k] == scores[k] for k in ("metric", "score", "baseline")),
                    "Alternative comparison mismatch.")
    require(not presented, "Unexpected alternative in customer report.")
    return expected


def _committed_rule_matches(run, contract, summary, state, result, proposed, frozen):
    """Bind the Search recommendation and freeze receipt without scoring or refitting."""
    choice = result.get("rule_choice")
    if choice is None and "choice_evidence" not in proposed:
        # Older rule receipts used the same payload at both stages.
        return frozen == proposed and state.get("rule_choice") is None and summary.get("rule_choice") is None
    if not isinstance(choice, dict) or not isinstance(frozen, dict):
        return False
    from harness.model_lab.orchestration import rule_selection

    proposed_without_metadata = {k: v for k, v in proposed.items() if k not in {"choice_evidence", "metrics"}}
    frozen_without_metadata = {k: v for k, v in frozen.items() if k not in {"rule_choice", "metrics"}}
    # Report-only recovery may find the official receipt before the summary
    # write committed. Its optional copy must still agree if it exists.
    if (choice != state.get("rule_choice")
            or ("rule_choice" in summary and choice != summary["rule_choice"])
            or choice != frozen.get("rule_choice")
            or proposed_without_metadata != frozen_without_metadata
            or not isinstance(frozen.get("metrics"), dict)
            or frozen["metrics"].get(proposed["primary_metric"]) != proposed["primary_score"]):
        return False
    package = load_design_package(run / "04_package/design_package.json")
    policy = (package.decision_terms or {}).get("rule_policy")
    allowed = (policy or {}).get("allowed_fallback_rule_ids")
    selected = proposed["eligible_rule"]
    try:
        bound = rule_selection.bind(proposed, selected, choice.get("reason"), contract.task)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    return (bound is not None and bound == choice
            and choice["agreement_sha256"] == package.agreement_sha256
            and choice["policy_sha256"] == canonical_sha256(policy)
            and choice["comparison_rule_id"] == (policy or {}).get("comparison_rule_id")
            and choice["reason"] == result.get("stop_rationale")
            and state["research"]["decision"] == {"action": "deploy_rule", "source": "researcher"}
            and (allowed is None or selected in allowed))


def _scores(run, contract, summary, state, result, report, item):
    directory = run / "07_design_run"
    metric = contract.prediction_spec.primary_metric
    selected = result["selected_bundle_id"]
    require(selected == state["selected_bundle_id"], "Inconsistent selected candidate.")
    if selected is None:
        # A qualified rule is selected directly, not via model Confirmation.
        rule = result.get("rule_recommendation") or {}
        require(rule.get("eligible_rule") and rule == state.get("rule_recommendation")
                and rule["development_sha256"] == state["binding"]["development"]
                and result["status"] == ("search_only" if item["search_only"] else "deploy_rule")
                and not result["confirmation_attempts"] and not state["confirmation"]
                and report.design_summary and report.design_summary.recommended_rule == rule["eligible_rule"]
                and rule["primary_metric"] == metric and rule["primary_score"] == rule["metrics"][metric]
                and rule["strongest_baseline_score"] == rule["strongest_baseline_metrics"][metric],
                "Missing or inconsistent qualified rule.")
        comparison = dict(score=rule["primary_score"], baseline=rule["strongest_baseline_score"])
        item["selected_rule"] = rule["eligible_rule"]
    else:
        comparison = verified_comparison(state, selected, metric)
        chosen, = [c for c in state["candidates"] if c["bundle_id"] == selected]
        search = (directory / chosen["search_run"]).resolve()
        require(search.parent == (directory / "search").resolve(), "Invalid candidate evidence path.")
        record = read_json(search / "report.json")
        require(all(record[k] == chosen["search"][k] for k in ("metrics", "baselines", "strongest_baseline")),
                "Search result differs from candidate receipt.")
    certificates = list(directory.glob("*/holdout.json"))
    require(len(certificates) == int(report.holdout_scored)
            and report.holdout_scored == (summary["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"),
            "Missing, duplicate or inconsistent independent evaluation.")
    if certificates:
        path, = certificates
        official = read_json(path)
        seal = official["seal"]
        if selected is None:
            require(path == directory / "rule_evaluation/holdout.json"
                    and _committed_rule_matches(run, contract, summary, state, result, rule,
                                                read_json(path.with_name("rule_recommendation.json")))
                    and official["pre_holdout_recommendation"] == "deploy_rule"
                    and official["deployed_rule"] == rule["eligible_rule"], "Unexpected evaluated rule.")
        else:
            require(path == directory / "confirmation/holdout.json"
                    and official["pre_holdout_recommendation"] == "deploy_ml", "Unexpected evaluated candidate.")
        require(not item["search_only"] and result["confirmation_attempts"] == int(selected is not None)
                and official["status"] == summary["holdout"]["status"] and official["primary_metric"] == metric
                and official["deployment_recommendation"] == summary["holdout"]["deployment_recommendation"]
                and official["official_gate_results"] == summary["holdout"]["official_gate_results"]
                and official["task"] == contract.task and digest(path) == digest(path.with_name("evaluation.json"))
                and seal["holdout_sha256"] == contract.holdout_sha256
                and seal["recipe_sha256"] == digest(path.with_name("recipe.json"))
                and read_json(path.with_name("recipe.json")) == execution_contract_to_referee_recipe(contract),
                "Independent evaluation does not match the approved recipe.")
        if item["status"] in {"deploy_ml", "deploy_rule", "pending_operations"}:
            require(all(official["official_gate_results"].values()) and all(g.passed for g in report.safety_gates),
                    "Recommendation contradicted a failed gate.")
        partition = run / "05_splits/modeling_partition.json"
        if not partition.exists():
            partition = partition.with_name("data_partition.json")
        require(report.evaluation_count == read_json(partition)["holdout_rows"], "Evaluation row count mismatch.")
        comparison = dict(score=official["metrics"][metric],
                          baseline=official["strongest_baseline_result"]["metrics"][metric])
        item.update(receipt_sha256=digest(path), evaluation_count=report.evaluation_count)
    else:
        require(item["status"] == "search_only" and item["search_only"], "Missing independent receipt.")
    point, = [point for point in report.comparisons if point.is_primary]
    values = (comparison["score"], comparison["baseline"])
    require(values == (point.model_value, point.baseline_value) and all(map(isfinite, values)),
            "Reported model or baseline score mismatch.")
    if _brief(report).values:
        for suffix in ("html", "md"):
            text = unescape((run / f"08_report/customer_report.{suffix}").read_text(encoding="utf-8"))
            require(all(_amount(v, point.unit, metric) in text for v in values), f"Missing {suffix} scores.")
    item.update(model_score=values[0], reference_score=values[1])


def _prediction(path, expected, item):
    require(item["status"] in {"pending_operations", "deploy_ml", "deploy_rule"}
            and "receipt_sha256" in item and digest(path) == expected.sha256, "Unverified prediction file.")
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for count, row in enumerate(csv.DictReader(stream), 1):
            require(int(row["row_number"]) == count and row["prediction"].strip(), "Missing prediction.")
            if item["task"] == "regression":
                require(isfinite(float(row["prediction"])), "Invalid prediction.")
            if "probability" in row:
                require(0 <= float(row["probability"]) <= 1, "Invalid probability.")
            if item["status"] == "pending_operations":
                require(row["prediction_use"] == "참고용", "Unapproved operational prediction.")
    require(count > 0, "Empty prediction output.")
    item["prediction_rows"] = count


def check_expected(expected, item):
    for key, value in expected.items():
        if key == "min_trials":
            require(item["trials"] >= value, "Too few full trials.")
        elif key == "exclude":
            require(not set(value).intersection(item["features"]), "Forbidden input used.")
        elif key in {"features", "alternative_targets", "grain_columns"}:
            require(sorted(item[key]) == sorted(value), f"Unexpected {key}.")
        elif key in {"action", "decision_time", "horizon"} and isinstance(value, list):
            require(item[key] in value, f"Unexpected wording for {key}.")
        else:
            require(key in item and item[key] == value, f"Mismatch for {key}, expected {value!r}.")


def _attempts(run, item):
    attempts = [json.loads(line) for line in read_artifact_bytes(run / "llm_attempts.jsonl").splitlines()]
    item["unmetered_calls"] = [
        {key: attempt[key] for key in ("call", "stage", "schema", "transport_status")}
        for attempt in attempts if None in (attempt["input_tokens"], attempt["output_tokens"])
    ]
    item["correlated_calls"] = sum(bool(a.get("provider_request_sha256")) for a in attempts)
    return attempts


def _check_dispatch(attempts, project_id, model):
    # New live suites must prove the app dispatched each role. Old published
    # projects can still be inspected, but are not fresh live evidence.
    for row in attempts:
        sent = row.get("dispatch") or {}
        require(sent.get("project_id") == project_id and sent.get("provider") == "codex-cli"
                and sent.get("requested_model") == model and row.get("provider_request_sha256")
                and row.get("role"), "Missing or inconsistent Studio Codex dispatch receipt.")


def _check_usage(run, studio, item):
    attempts = _attempts(run, item)
    if (not attempts or not settled_usage(studio, attempts) or item["calls"] != len(attempts)
            or studio.get("tokens") != item["tokens"] or item["unknown_usage"] or item["unmetered_calls"]):
        item["errors"].append("Incomplete LLM usage evidence.")
    if item.get("source") == "live":
        _check_dispatch(attempts, run.parent.name, item["model"])


def _research_mode(state, result, item):
    research = state["research"]
    mode = item["mode"]
    item.update(effective_mode=research["mode"], mode_fallback=research.get("fallback"))
    require(mode == state["budget"]["research_mode"] == research["requested_mode"]
            and research == result["research"] and (
                (research["mode"] == mode and not research.get("fallback")) or
                (mode == "team" and research["mode"] == "guided" and research.get("fallback") == "opening_budget")
            ), "Unverified change of research mode.")


def record_failure(run, item):
    """Collect diagnostics even when a worker stopped before publishing a report."""
    state_path = run.parent / "state.json"
    if state_path.is_file():
        state = read_json(state_path)
        item.update(studio_status=state["status"], recoveries=state.get("recoveries", 0),
                    worker_recoveries=state.get("worker_recoveries", 0), studio_tokens=state.get("tokens"))
        item["llm_in_flight"] = bool(state.get("llm_in_flight"))
        item["usage_missing"] = bool(state.get("usage_missing"))
        # Include only sanitized metadata, even when a crash predates pipeline creation.
        if receipt := state.get("llm_receipt"):
            item["last_llm_call"] = {k: receipt.get(k) for k in (
                "role", "schema", "transport_status", "input_tokens", "output_tokens")}
    if (run / "llm_attempts.jsonl").is_file():
        _attempts(run, item)
    summary_path = run / "pipeline_summary.json"
    if summary_path.is_file():
        stages = read_json(summary_path)["stages"]
        item["failed_stages"] = {name: stage.get("error_type") for name, stage in stages.items()
                                 if stage["status"] == "failed"}
    attempts = run / "02_consultation/service_attempts"
    item["consultation_errors"] = [error.get("detail_code") or error.get("reason") or error["code"]
                                   for p in sorted(attempts.glob("*.result.json"), key=lambda p: p.stat().st_mtime_ns)
                                   if (error := read_json(p).get("validation_error"))]


def check_study(run: Path, case, item, base: Path):
    summary = read_json(run / "pipeline_summary.json")
    studio = read_json(run.parent / "state.json")
    meta = read_json(run.parent / "meta.json")
    usage = summary["llm_usage"]["total"]
    report = CustomerFeedbackReport.model_validate(read_json(run / "08_report/customer_report.json"))
    item.update(status=summary["status"], mode=meta["research_mode"], model=meta["model"],
                recoveries=studio.get("recoveries", 0), worker_recoveries=studio.get("worker_recoveries", 0),
                calls=usage["calls"], tokens=usage["known_tokens"], unknown_usage=usage["unknown_usage_calls"],
                duration_seconds=round(studio["ended"] - studio["started"] - studio.get("waited_seconds", 0), 3),
                time_budget=meta["max_seconds"], token_budget=meta["max_tokens"],
                search_only=meta["search_only"])
    require(studio["status"] == "completed" and item["status"] == report.recommendation_code,
            "Studio completion and report verdict do not agree.")
    _check_usage(run, studio, item)
    if (usage["tokens"] != studio["tokens"] or usage["unknown_usage_calls"]
            or usage["input_tokens"] + usage["output_tokens"] != studio["tokens"]):
        item["errors"].append("Summary does not match Studio usage.")
    if meta["max_tokens"] and max(item["tokens"], studio["tokens"]) > meta["max_tokens"]:
        item["errors"].append("Token budget exceeded.")
    require(not case.mode or item["mode"] == case.mode, "Wrong research mode.")
    if case.inputs:
        require(item["search_only"] and not meta["public_research"] and meta["max_seconds"] == case.seconds
                and meta["max_tokens"] == case.tokens, "Study permissions or budget changed.")
    agreement, terms = _agreement(run, case, report)
    item.update(capacity=terms.get("capacity"), horizon=terms.get("prediction_horizon"),
                decision_time=terms.get("decision_time"), action=terms.get("action"),
                grain_columns=sorted(ref["column"] for ref in terms.get("grain_columns") or []))
    if item["status"] in CONSULTATION_ONLY:
        require(not report.holdout_scored and not (run / "07_design_run").exists(),
                "Unexpected evaluation after consultation stopped.")
        _check_deferral(run, case, report)
        check_expected(case.expect, item)
        return
    contract = _contract(run, agreement, terms)
    directory = run / "07_design_run"
    state = read_json(directory / "orchestration_state.json")
    result = read_json(directory / "design_result.json")
    item.update(target=contract.target_col, task=contract.task, features=sorted(contract.feature_cols),
                metric=contract.prediction_spec.primary_metric, split=contract.split_mode,
                costs=[contract.miss_cost, contract.false_alarm_cost], history_policy=contract.history_policy,
                target_table=contract.target_source.table_id if contract.target_source else None,
                origin_column=contract.origin_col, outcome_time_column=contract.target_on_col,
                maximum_lead_days=contract.cohort_max_lead_days,
                target_maturity_days=read_json(run / "05_splits/data_partition.json").get("target_maturity_days"),
                registration_reused=summary["stages"]["design_splits"].get("search_registration_reused", False),
                trials=result["candidate_attempts"], screens=result["screen_attempts"],
                failed_trials=result["failed_attempts"], stop=result["stop_reason"],
                confirmations=result["confirmation_attempts"], elapsed=state["elapsed_seconds"])
    budget = state["budget"]
    item["attempt_issues"] = [{k: event[k] for k in ("action", "status", "code", "reason_code") if k in event}
                              for event in state["feedback"] if event["status"] in {"rejected", "denied", "failed"}]
    item["stop_rationale"] = result.get("stop_rationale")
    if item["stop"] == "stop_and_promote" and not (item["stop_rationale"] or "").strip():
        item["errors"].append("Early promotion without a reason.")
    require(item["trials"] == sum(c["evaluation_status"] == "completed" for c in state["candidates"]),
            "Full trial count does not match completed evaluations.")
    _research_mode(state, result, item)
    require(not budget["allow_library_install"]
            and bool(budget.get("search_only")) == item["search_only"], "Execution permissions changed.")
    require(item["confirmations"] <= 1 and (not item["search_only"] or
            (not item["confirmations"] and not state["confirmation"])), "Unexpected confirmation.")
    if meta["max_seconds"]:
        require(budget["max_runtime_seconds"] <= meta["max_seconds"], "Time budget expanded.")
    item["alternative_targets"] = _alternatives(run, summary, terms, report)
    if item["status"] == "hold_needs_data_or_enrichment":
        _check_deferral(run, case, report)
    _scores(run, contract, summary, state, result, report, item)
    if case.prediction:
        path = (base / case.prediction.path).resolve(strict=True)
        require(path.parent == (run.parent / "predictions").resolve() and path.suffix == ".csv",
                "Expected a prediction file published by this Studio project.")
        _prediction(path, case.prediction, item)
    check_expected(case.expect, item)


def compare_equivalent(cases, results):
    """Only collapse different phrasing if every case listed the same accepted alternatives."""
    def comparable(case, row, key):
        allowed = case.expect.get(key)
        if key in {"action", "decision_time", "horizon"} and isinstance(allowed, list) and row.get(key) in allowed:
            return sorted(allowed)
        return row.get(key)

    groups = {}
    for case, item in zip(cases, results, strict=True):
        if case.equivalent:
            groups.setdefault(case.equivalent, []).append((case, item))
    for rows in groups.values():
        keys = ("target", "target_table", "task", "metric", "split", "capacity", "costs", "grain_columns",
                "alternative_targets", "features", "horizon", "history_policy", "origin_column",
                "outcome_time_column", "maximum_lead_days", "target_maturity_days", "decision_time", "action")
        if len(rows) < 2 or any(row["errors"] for _, row in rows):
            errors = ["Incomplete equivalence group."]
        else:
            errors = [f"Equivalent cases disagree on {key}." for key in keys
                      if any(comparable(case, row, key) != comparable(*rows[0], key) for case, row in rows)]
        for _, row in rows:
            row["errors"].extend(errors)
