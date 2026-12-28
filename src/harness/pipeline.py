"""Compose the v3 stages using host-owned data and evaluation boundaries."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from . import _dashboard
from ._artifact_io import ArtifactIntegrityError, read_json, require_plain
from .broker import BrokerError
from .broker.transport import TRANSIENT_TRANSPORT_STATUSES, TransportFailure, observe_attempts
from .model_lab.orchestration.journal import atomic_json
from .paths import project_root
from .report_recovery import apply_receipt, assessment_phase, report_digest, report_inputs


LIVE_FINAL_EVALUATION_REQUIRES_STUDIO = (
    "실제 LLM을 사용하는 공식 최종평가는 Studio에서 실행하세요. CLI에서 개발만 검증하려면 --skip-holdout을 쓰세요."
)


def _config_object(config):
    if config is None:
        return {}
    if isinstance(config, (str, Path)):
        config = read_json(config)
    if not isinstance(config, dict):
        raise ValueError("Pipeline config must be a JSON object.")
    return dict(config)


def _reuse_search_registration(result, registered):
    """Keep the current agreement but reuse the exact, unclaimed evaluation recipe."""
    from .contracts.common import canonical_sha256
    from .model_lab.design_package import execution_contract_to_referee_recipe

    proposed = result["contract"]
    changes = {"contract_id": registered["contract_id"]}
    if proposed.slice_specs in (None, []) and registered.get("slice_specs") in (None, []):
        changes["slice_specs"] = registered.get("slice_specs")
    contract = proposed.model_copy(update=changes)
    recipe = execution_contract_to_referee_recipe(contract)
    if canonical_sha256(recipe) != canonical_sha256(registered):
        raise ValueError("This holdout already has a different preregistered referee recipe or development data.")
    return {**result, "contract": contract, "recipe": recipe,
            "plan": {**result["plan"], "slice_specs": contract.slice_specs}}


def _objective_task(objective):
    from .model_lab._referee_metrics import METRIC_REGISTRY

    metric = METRIC_REGISTRY.get((objective or {}).get("metric_id"))
    return next(iter(metric.tasks)) if metric is not None and len(metric.tasks) == 1 else None


def _infer_task(path, target, kind, classes):
    if classes:
        return "binary" if len(classes) == 2 else "multiclass"
    categorical = kind in {"text", "string", "categorical", "identifier", "bool", "boolean"}
    # Only inspect label vocabulary on the development side. Never use Holdout.
    labels = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        index = next(rows).index(target)
        for row in rows:
            value = row[index].strip()
            if value:
                labels.add(value if categorical else float(value))
            if len(labels) > 2:
                break
    if labels == {0, 1} or (categorical and len(labels) == 2):
        return "binary"
    return "multiclass" if categorical else "regression"


def _execution_config(config, package, partition, development_path, *, profile=None, automatic_static=False):
    from .model_lab._referee_data import ROLLING_OBSERVED, validate_static_ranking_split
    from .model_lab.design_package import _target_type

    with development_path.open(encoding="utf-8-sig", newline="") as stream:
        columns = set(next(csv.reader(stream)))
    config = dict(config)
    outcome_sources = partition.metadata["outcome_sources"]
    approved_outcomes = outcome_sources.keys() & columns
    auxiliary = set(config.get("auxiliary_target_cols", []))
    if auxiliary - approved_outcomes:
        raise ValueError("Auxiliary targets must be agreed outcomes materialized in the modeling CSV.")
    separate = (package.decision_terms or {}).get("alternative_outcomes") or []
    for ref in separate:
        column = ref["column"]
        if outcome_sources.get(column) != ref or column in auxiliary:
            raise ValueError("Separate research needs an agreed outcome distinct from training-only targets.")
        approved_outcomes.discard(column)
    approved_outcomes -= auxiliary
    if "target_col" not in config:
        if len(approved_outcomes) != 1:
            raise ValueError("Specify one agreed, materialized outcome in config.target_col.")
        config["target_col"] = next(iter(approved_outcomes))
    target = config["target_col"]
    if target not in approved_outcomes:
        raise ValueError("The target must be an agreed outcome with exact physical lineage in the modeling CSV.")
    target_source = outcome_sources[target]
    if config.get("target_source") not in (None, target_source):
        raise ValueError("config.target_source differs from the modeling CSV's agreed physical outcome.")
    config["target_source"] = target_source
    terms = package.decision_terms or {}
    meaning = terms.get("prediction_kind")
    if "task" not in config:
        objective_task = _objective_task(config.get("objective_spec") or terms.get("objective_spec"))
        source = (target_source["table_id"], target_source["column"])
        kind = _target_type(package.outcome_bindings[target][source])
        # The approved decision defines what a label means. Numeric category
        # codes and measurements can have the same storage type and cardinality.
        if meaning == "category":
            kind = "categorical"
        if terms.get("under_cost") is not None or meaning == "quantity" and not objective_task:
            objective_task = "regression"
        config["task"] = objective_task or _infer_task(development_path, target, kind, config.get("classes"))
    if ((meaning == "category" and config["task"] == "regression")
            or (meaning == "quantity" and config["task"] in {"binary", "multiclass"})):
        raise ValueError("The configured task conflicts with the agreed prediction kind.")

    if partition.holdout_start is not None:
        config.update(split_mode="chronological", holdout_start=partition.holdout_start)
        config["origin_col"] = partition.metadata["origin_column"]
        config["target_on_col"] = partition.metadata["target_on_column"]
        config["target_maturity_days"] = partition.metadata["target_maturity_days"]
        config.setdefault("history_policy", ROLLING_OBSERVED)
        # The time split is already sealed. Bind the approved series identifier
        # as metadata so lag baselines do not pool unrelated entities.
        grain = (package.decision_terms or {}).get("grain_columns") or []
        table = target_source["table_id"]
        origin = config["origin_col"]
        if (profile and config["task"] == "regression" and "group_col" not in config and len(grain) == 2
                and all(isinstance(ref, dict) and ref.get("table_id") == table for ref in grain)
                and "consultation_receipt" in package.agreement):
            from .contracts.consultation import _scope_keys

            keys = {ref["column"] for ref in grain}
            excluded = _scope_keys(package.agreement["handoff"].get("excluded_inputs") or [])
            reserved = {target, *auxiliary, *package.approved_inputs, *package.feature_available_on.values(),
                        *(config.get(k) for k in ("row_id_col", "cohort_on_col", "target_on_col", "available_on_col"))}
            if len(keys) == 2 and origin in keys and keys <= columns:
                group, = keys - {origin}
                # A unique row identifier has no time series and should never
                # become a mandatory input to future predictions.
                repeated = any(
                    col["name"] == group and 1 < col.get("column_profile", {}).get("distinct_count", 0) < src["rows"]
                    for src in profile["tables"] if src["table_id"] == table for col in src["columns"]
                )
                if (repeated and group not in reserved and not _scope_keys([group, f"{table}.{group}"]) & excluded
                        and any(entity["status"] == "materialized" and set(entity["key"]) == keys
                                and any(target_source in prop["sources"] for prop in entity["properties"])
                                for entity in package.ontology["entities"])):
                    config["group_col"] = group
    elif partition.metadata["strategy"] == "group_kfold":
        config["split_mode"] = "group_kfold"
    validate_static_ranking_split(config["task"], partition.metadata["strategy"], config.get("group_col"))
    reserved = {target, *auxiliary, *(config.get(key) for key in ("origin_col", "target_on_col", "available_on_col",
                "cohort_on_col", "group_col", "row_id_col")), *package.feature_available_on.values()}
    if duplicate_unit := partition.metadata.get("duplicate_unit_col"):
        reserved.add(duplicate_unit)
        config["duplicate_unit_col"] = duplicate_unit
    observation_key = partition.metadata.get("observation_key")
    if observation_key:
        if observation_key == target or observation_key in (config.get("feature_cols") or []):
            raise ValueError("An observation number cannot be an outcome or feature.")
        reserved.add(observation_key)
    # The holdout is reserved before Studio learns the outcome. Its static strategy
    # must not constrain the development folds, whether IDs are supplied or derived.
    if ((automatic_static or observation_key) and config.get("split_mode") == "kfold"
            and config["task"] in {"binary", "multiclass"}):
        config.pop("split_mode")
    if "feature_cols" not in config:
        config["feature_cols"] = [name for name in package.approved_inputs if name in columns and name not in reserved]
    if not config["feature_cols"] or set(config["feature_cols"]) - columns:
        raise ValueError("Provide approved feature columns that exist in the modeling CSV.")
    if any(config.get(key) is not None and config[key] not in columns for key in (
        "origin_col", "target_on_col", "available_on_col", "cohort_on_col", "group_col", "row_id_col",
    )):
        raise ValueError("Configured timestamp and identity columns must exist in the modeling CSV.")
    config["holdout_sha256"] = partition.holdout_sha256
    config.setdefault("final_fit_scope", "full_development_before_holdout")
    config.setdefault("release_error_examples", True)
    return config


_TOKEN_FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_output_tokens")
_BYTE_FIELDS = ("message_bytes", "request_bytes", "original_schema_bytes", "schema_bytes")


def _empty_usage():
    return dict.fromkeys((*_TOKEN_FIELDS, *_BYTE_FIELDS, "calls", "failed_calls", "unknown_usage_calls",
                          "known_tokens", "tokens", "seconds"), 0)


def _add_attempt(usage, attempt):
    usage["calls"] += 1
    usage["failed_calls"] += attempt["transport_status"] != "completed"
    usage["seconds"] = round(usage["seconds"] + attempt["seconds"], 6)
    # Cached input and reasoning output are subsets, never additional charges.
    for field in (*_TOKEN_FIELDS, *_BYTE_FIELDS):
        if attempt[field] is None:
            usage[field] = None
        elif usage[field] is not None:
            usage[field] += attempt[field]
    usage["known_tokens"] += (attempt["input_tokens"] or 0) + (attempt["output_tokens"] or 0)
    usage["unknown_usage_calls"] += attempt["input_tokens"] is None or attempt["output_tokens"] is None
    usage["tokens"] = None if usage["unknown_usage_calls"] else usage["known_tokens"]


@contextmanager
def _stage(summary, name, directory, *, prior_attempts=()):
    steps = summary["stages"]
    record = steps[name] = {"status": "running", "directory": directory.name, "llm_usage": _empty_usage()}
    path = directory.parent / "pipeline_summary.json"
    atomic_json(path, summary)
    _dashboard.update()

    def record_attempt(context, result, seconds, wire_sizes):
        usage = summary["llm_usage"]
        original_bytes = len(context.schema_json.encode("utf-8"))
        attempt = {
            "call": usage["total"]["calls"] + 1, "stage": name, "role": context.role, "schema": context.schema_name,
            "transport_status": result.status if result is not None else "exception", "seconds": round(seconds, 6),
            # UTF-8 content lengths before provider-specific framing.
            "message_bytes": sum(len(content.encode("utf-8")) for _, content in context.messages),
            "request_bytes": wire_sizes.get("request_bytes"),
            "original_schema_bytes": original_bytes,
            "schema_bytes": wire_sizes.get("schema_bytes", original_bytes),
            **{field: getattr(result, field, None) for field in _TOKEN_FIELDS},
        }
        if "dispatch" in wire_sizes:
            attempt["dispatch"] = wire_sizes["dispatch"]
        if result is not None and result.provider_request_id:
            # Correlate a CLI session or provider call without copying its raw identifier.
            attempt["provider_request_sha256"] = sha256(result.provider_request_id.encode()).hexdigest()
        save_attempt(attempt)

    def save_attempt(attempt):
        usage = summary["llm_usage"]
        schema_usage = usage["by_schema"].setdefault(attempt["schema"], _empty_usage())
        stage_usage = (usage.setdefault("previous_runs", _empty_usage()) if attempt.get("previous_run")
                       else record["llm_usage"])
        for counters in (usage["total"], schema_usage, stage_usage):
            _add_attempt(counters, attempt)
        with (directory.parent / "llm_attempts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(attempt, separators=(",", ":")) + "\n")
        _dashboard.update()

    try:
        for attempt in prior_attempts:
            if isinstance(attempt, dict):
                if ((attempt["stage"] != name and not attempt.get("previous_run"))
                        or attempt["call"] != summary["llm_usage"]["total"]["calls"] + 1):
                    raise ValueError("Prior attempts must form the recorded intake prefix.")
                save_attempt(attempt)
            else:
                record_attempt(*attempt)
        with observe_attempts(record_attempt):
            yield record
    except Exception as error:
        record.update(status="failed", error_type="MemoryError" if isinstance(error, MemoryError) else type(error).__name__)
        if isinstance(error, (BrokerError, TransportFailure)) and error.transport_status is not None:
            record["transport_status"] = error.transport_status
        summary["status"] = "failed"
        raise
    else:
        record["status"] = "completed"
    finally:
        atomic_json(path, summary)
        _dashboard.update()


def _bound_holdout_candidate(run_dir, candidate_id, contract_id, holdout_sha256, *, verify_confirmation=False):
    """Verify the frozen run without opening official assessment data."""
    ready = read_json(run_dir / "ready_for_holdout.json")
    if (ready["contract_id"] != contract_id or ready["holdout_sha256"] != holdout_sha256
            or ready["bundle_id"] != candidate_id):
        raise ValueError("Ready-for-holdout receipt differs from the locked pipeline inputs.")
    if not verify_confirmation:
        return None
    from .contracts.common import canonical_sha256
    from .model_lab import referee

    folder = run_dir / "confirmation"
    files, manifest_sha256 = referee._open_run(folder, check_engine=True)
    report = json.loads(referee._snapshot(folder, files, "report.json"))
    recipe = json.loads(referee._snapshot(folder, files, "recipe.json"))
    confirmed = report.get("confirmation") or {}
    if (ready["source_sha256"] != files.get("candidate_pipeline.py")
            or recipe["contract_id"] != contract_id or recipe["holdout_sha256"] != holdout_sha256
            or report.get("stage") != "confirmation" or report.get("status") != "QUALIFIED"
            or report.get("deployment_recommendation") != "deploy_ml"
            or confirmed.get("passed") is not True or confirmed.get("evaluated") is not True):
        raise ValueError("Pre-assessment choice requires the exact verified Confirmation result.")
    return canonical_sha256({"ready": ready, "manifest_sha256": manifest_sha256})


def _pre_holdout_choice(output, summary, service_client, candidate_id, binding_sha256):
    from .broker.pre_holdout_decision import PreHoldoutContext, request_pre_holdout_decision

    # A distinct pending stage records that the scorer has not started even if
    # the process dies while the LLM turn is in flight. Report recovery never replays it.
    summary["stages"]["holdout"] = {"status": "pending", "directory": "07_design_run", "llm_usage": _empty_usage()}
    audit = summary["pre_holdout_decision"] = {
        "schema_version": "studio-pre-holdout-receipt.v1", "status": "pending",
        "candidate_id": candidate_id, "binding_sha256": binding_sha256,
    }
    with _stage(summary, "pre_holdout_decision", output / "07_design_run") as step:
        if summary["llm_usage"]["total"]["unknown_usage_calls"]:
            audit["status"] = step["outcome"] = "usage_unconfirmed"
            return False
        packet = PreHoldoutContext(candidate_id=candidate_id, confirmation_passed=True)
        try:
            decision, status = request_pre_holdout_decision(service_client, packet)
            if decision is not None and status == "completed" and decision["action"] == "evaluate_frozen":
                service_client.remaining()
        except RuntimeError as error:
            if not getattr(error, "host_stop", False):
                raise
            service_client.check_cancel()  # An explicitly canceled project stays canceled.
            decision, status = None, getattr(error, "budget_status", None) or "not_available"
        if step["llm_usage"]["unknown_usage_calls"]:
            decision, status = None, "usage_unconfirmed"
        audit["status"] = step["outcome"] = status
        if decision is not None and status == "completed":
            audit["decision"] = decision
            return decision["action"] == "evaluate_frozen"
        return False


def _run_holdout(output, summary, service_client, run_dir, design, contract, partition, *,
                 evaluate_holdout, llm_owned_research, recipe_path, development_path, package):
    """Apply the app's chosen research policy, not a flag supplied by its wire transport."""
    from .model_lab import referee
    from .broker.transport import is_dot_dev_runtime

    if is_dot_dev_runtime(service_client) and evaluate_holdout:
        raise ValueError("Dot DEV diagnostics cannot dispatch official evaluation.")

    status = design["status"]
    pre_holdout_recommendation = "deploy_ml" if status == "ready_for_holdout" else status
    if (evaluate_holdout and status in {"ready_for_holdout", "deploy_rule"}
            and not llm_owned_research and getattr(service_client, "live", False)):
        raise ValueError(LIVE_FINAL_EVALUATION_REQUIRES_STUDIO)
    choice_required = evaluate_holdout and status == "ready_for_holdout" and llm_owned_research
    if choice_required:
        bound = _bound_holdout_candidate(run_dir, design["selected_bundle_id"], contract.contract_id,
                                         partition.holdout_sha256, verify_confirmation=True)
        may_score = _pre_holdout_choice(output, summary, service_client, design["selected_bundle_id"], bound)
    else:
        may_score = True

    with _stage(summary, "holdout", run_dir) as step:
        if choice_required and not may_score:
            status = "holdout_deferred"
            receipt = {"status": "skipped", "reason": "pre_holdout_decision_deferred"}
        elif evaluate_holdout and status == "ready_for_holdout":
            current = _bound_holdout_candidate(run_dir, design["selected_bundle_id"], contract.contract_id,
                                               partition.holdout_sha256, verify_confirmation=choice_required)
            if choice_required:
                if current != bound:
                    raise ValueError("Frozen candidate changed after the pre-assessment choice.")
                service_client.remaining()
            receipt = referee.freeze_and_evaluate_holdout(
                run_dir / "confirmation", partition.holdout_path,
                **({"_deferred_partition": partition} if partition.metadata.get("external_holdout_deferred") else {}),
            )
            step["receipt"] = "07_design_run/confirmation/holdout.json"
        elif evaluate_holdout and status == "deploy_rule":
            from .model_lab.orchestration import rule_selection

            rule_run = run_dir / "rule_evaluation"
            if llm_owned_research:
                service_client.remaining()
                # No fallback to the legacy implicit strongest rule on an absent or stale decision.
                rule_selection.freeze(recipe_path, development_path, rule_run, package, design["rule_choice"])
                summary["rule_choice"] = design["rule_choice"]
                service_client.remaining()
            else:
                rule_selection.require_legacy_fallback_unrestricted((package.decision_terms or {}).get("rule_policy"))
                referee.freeze_search_rule(
                    recipe_path, development_path, rule_run, expected_recommendation=design["rule_recommendation"],
                )
            receipt = referee.freeze_and_evaluate_holdout(
                rule_run, partition.holdout_path, approve_rule=True,
                **({"_deferred_partition": partition} if partition.metadata.get("external_holdout_deferred") else {}),
            )
            step["receipt"] = "07_design_run/rule_evaluation/holdout.json"
        else:
            receipt = {"status": "skipped", "reason": "disabled" if not evaluate_holdout else design["status"]}
            if status == "deploy_rule":
                status = "ready_for_holdout"
        status = apply_receipt(summary, step, receipt, status, pre_holdout_recommendation)

    return status, choice_required


def _review_study_assessment(output, summary, service_client, phase):
    """One advisory decision after the immutable gate, never a model selection."""
    from .report_recovery import assessment_packet, assessment_receipt

    summary["study_decision"] = receipt = assessment_receipt(phase, "not_available")
    with _stage(summary, "study_decision", output / "07_design_run") as step:
        if not getattr(service_client, "live", False):
            step["outcome"] = receipt["status"]
            return
        if summary["llm_usage"]["total"]["unknown_usage_calls"]:
            receipt["status"] = step["outcome"] = "usage_unconfirmed"
            return
        from .contracts.common import canonical_sha256
        from .reporting.study_decision import request_study_decision

        try:
            packet = assessment_packet(output, summary, phase)
        except (OSError, ValueError, KeyError, TypeError, ArtifactIntegrityError):
            receipt["status"] = step["outcome"] = "evidence_unavailable"
            return
        receipt.update(status="pending", evidence_sha256=canonical_sha256(packet.model_dump(mode="json")))
        # A crash after this write may leave uncertain spend. Recovery only renders
        # the unapproved report; it never replays a decision or another score.
        atomic_json(output / "pipeline_summary.json", summary)
        try:
            decision, status = request_study_decision(service_client, packet)
        except RuntimeError as error:
            if not getattr(error, "host_stop", False):
                raise
            cancel = getattr(service_client, "check_cancel", None)
            if cancel is not None:
                cancel()  # Explicit user stop still stops the run.
            decision, status = None, getattr(error, "budget_status", None) or "not_available"
        if step["llm_usage"]["unknown_usage_calls"]:
            decision, status = None, "usage_unconfirmed"
        if decision is not None and status == "completed":
            receipt["decision"] = decision
        receipt["status"] = step["outcome"] = status


def _finish_pipeline(output, summary, status, build_report, pdf, *, service_client=None, prompts_dir=None,
                     supplement=None, prior_report_usage=None):
    from .reporting.customer_report import _brief, render_and_export_customer_report
    from .reporting._narrative import request_narrative

    report_dir = output / "08_report"
    with _stage(summary, "customer_report", report_dir) as step:
        if prior_report_usage is not None:
            step.update(llm_usage=prior_report_usage, recovered=True)
        report_dir.mkdir()
        report = build_report()
        if advice := summary.get("study_decision"):
            report.study_decision = advice
            if summary.get("deployment_recommendation") in {"deploy_ml", "deploy_rule"}:
                report.recommendation_headline = "기술 검증 통과 · 합의 범위의 예측 가능"
        step["narrative"] = "not_approved"
        if status == "pending_operations":
            from .service_ontology.prediction_review import review_prediction

            step["prediction_review"] = review_prediction(service_client, output, summary, report, report_dir)
            if report.prediction_template:
                step["input_template"] = report.prediction_template
        if summary.get("deployment_recommendation") in {"deploy_ml", "deploy_rule"}:
            from .model_lab.prediction import prediction_columns

            columns = prediction_columns(output, summary["deployment_recommendation"])
            with (report_dir / "input_template.csv").open("x", encoding="utf-8-sig", newline="") as stream:
                csv.writer(stream).writerow(columns)
            step["input_template"] = "08_report/input_template.csv"
            if report.study_decision:
                # The typed final advice is the only business interpretation here.
                step["narrative"] = "study_decision"
            elif not getattr(service_client, "live", False):
                step["narrative"] = "offline"
            elif summary["llm_usage"]["total"]["unknown_usage_calls"]:
                step["narrative"] = "usage_missing"
            else:
                report.narrative, step["narrative"] = request_narrative(service_client, prompts_dir, _brief(report))
        if supplement is not None:
            supplement(report)
        render_and_export_customer_report(
            report, md_path=report_dir / "customer_report.md", html_path=report_dir / "customer_report.html",
            json_path=report_dir / "customer_report.json", pdf_path=report_dir / "customer_report.pdf" if pdf else None,
        )
        step.update(md="08_report/customer_report.md", html="08_report/customer_report.html",
                    json="08_report/customer_report.json")
        if pdf:
            step["pdf"] = "08_report/customer_report.pdf"
        if "holdout" in summary["stages"]:
            step["report_digest"] = report_digest(report_dir, step)
    summary["status"] = status
    atomic_json(output / "pipeline_summary.json", summary)
    return summary


def retryable_initial_transport(state):
    """An explicit retry may reopen only a settled transport stop before model work."""
    return (state.get("phase") == "STOPPED" and state.get("status") == "transport_failed"
            and state.get("stop_reason") == "transport_retry_exhausted"
            and state.get("transport_status") in TRANSIENT_TRANSPORT_STATUSES
            and state.get("confirmation") is None and state.get("selected_bundle_id") is None
            and state.get("candidate_attempts") == state.get("screen_attempts") == 0
            and state.get("candidates") == state.get("screened_candidates") == []
            and not state.get("pending_experiments") and state.get("research", {}).get("proposals") == []
            and not state.get("research", {}).get("comparisons"))


def _restore_search(output, prior, package, contract, development_sha256, *, prompts_dir):
    """Copy only verified Search artifacts into a new run after an interruption."""
    import re
    import shutil
    from .contracts.common import canonical_sha256
    from .model_lab import referee
    from .model_lab.orchestration.journal import DesignJournal, read_design_journal
    from .service_ontology.search_eda import load_search_eda

    name = prior["design_archive"]
    if not re.fullmatch("interrupted-[a-f0-9]{32}", name):
        raise ValueError("Invalid interrupted study reference.")
    archive = output.parent / name
    source = archive / "07_design_run"
    eda = archive / "06_search_eda/search_eda"
    for path in (archive, source, eda.parent, eda, source / "design_journal.jsonl"):
        require_plain(path)
    saved, _ = read_design_journal(source / "design_journal.jsonl")
    if (not saved or canonical_sha256(saved) != prior["resume_design"]
            or saved["confirmation"] is not None or saved["selected_bundle_id"] is not None
            or (prior.get("retry_initial_transport") and not retryable_initial_transport(saved))
            or saved["binding"]["development"] != development_sha256
            or saved["binding"]["contract"] != canonical_sha256(contract.model_dump(mode="json"))):
        raise ValueError("Interrupted design does not match this study.")
    dest = output / "07_design_run"
    dest.mkdir()
    target = output / "06_search_eda/search_eda"
    target.mkdir(parents=True)
    for filename in ("ontology.json", "search_eda.json"):
        require_plain(eda / filename)
        shutil.copyfile(eda / filename, target / filename)
    checked = load_search_eda(dest, package, contract, development_sha256,
                              search_eda_dir=target, prompts_dir=prompts_dir)
    if saved["binding"]["search_eda"] != checked.digest():
        raise ValueError("Interrupted exploration does not match this study.")

    def copy_plain(src, dst):
        require_plain(src)
        if src.is_dir():
            dst.mkdir()
            for item in src.iterdir():
                copy_plain(item, dst / item.name)
        else:
            shutil.copyfile(src, dst)

    for filename in ("design_journal.jsonl", "bundles", "screen_bundles", "search"):
        if (source / filename).exists():
            copy_plain(source / filename, dest / filename)
    for row in (*saved["candidates"], *saved["screened_candidates"]):
        ident = row["bundle_id"]
        search = row.get("search_run")
        if (not re.fullmatch("candidate-[a-f0-9]{24}", ident)
                or search and not re.fullmatch(f"search/(?:engine-[0-9]+/)?{ident}", search)):
            raise ValueError("Invalid archived model location.")
        if search and row["evaluation_status"] == "completed":
            files, _ = referee._open_run(dest / search, check_engine=True)
            for filename in files:
                if Path(filename).name != filename:
                    raise ValueError("Invalid archived Search file.")
                referee._snapshot(dest / search, files, filename)
    if prior.get("retry_initial_transport"):
        # Append to the restored journal, never erase failure evidence or refund the
        # original turns, time or usage. The controller revalidates the exact binding.
        journal = DesignJournal(dest)
        with journal.exclusive():
            saved.update(phase="PREPARE_CONTEXT", status="running",
                         consecutive_transport_failures=0, checkpoint_inactive=True)
            saved.pop("stop_reason")
            journal.record(saved, "initial_transport_retry")
    receipt = read_json(target / "search_eda.json")
    return {"search_rows": receipt["search_rows"], "observations_added": len(receipt["observations"]),
            "ontology": target / "ontology.json", "receipt": target / "search_eda.json"}, saved["budget"]


@_dashboard.monitor()
def run_pipeline(
    *, output_dir: str | Path, service_client, data=None, sources=None, customer_card=None,
    customer_client=None, agreement=None, config=None, primary_table=None, holdout=None,
    holdout_start=None, holdout_sha256=None, offline=False, no_public_data=False, pdf=False, evaluate_holdout=True,
    ontology_options=None, design_budget=None, max_attempts=3, intake_max_attempts=4, search_eda_max_turns=None,
    split_min_train_rows=20, split_min_val_rows=5, root=None, intake_attempts=(), max_consultation_turns=8,
    llm_owned_research: bool = False,
) -> dict:
    """Run one new forecast case and return the persisted JSON summary.

    The customer can answer via a prompt -> text callback or a simulated card
    transport. The service implements APITransport. Config may be an execution
    settings dict or JSON path. A new run directory is required so earlier stage
    receipts and one-time evaluation claims can't be replaced by a retry.
    Studio explicitly opts into the app-owned metered research policy.
    """
    from ._pipeline_intake import (IntakeConclusion, _blocking_conditions, _prepared_agreement, _validate_consultation_source,
                                   attach_modeling_tables, resolve_sources, run_intake)
    from ._pipeline_partition import group_development_copies, index_observations, partition_dataset
    from .model_lab import referee
    from .model_lab.design_package import build_design_package, save_design_package
    from .model_lab.orchestration import DesignBudget, IterativeDesignController
    from .model_lab.split_designer import UnresolvedEvaluationCriteria, design_splits_with_llm
    from .reporting.customer_report import build_consultation_report, build_report_from_run
    from .service_ontology.search_eda import explore_search
    from .broker.transport import is_dot_dev_runtime

    if type(llm_owned_research) is not bool:
        raise ValueError("The app research policy must be a boolean.")
    config = _config_object(config)
    dot_dev = is_dot_dev_runtime(service_client)
    if dot_dev:
        if (evaluate_holdout is not False or not llm_owned_research or no_public_data is not True
                or offline or holdout is not None or holdout_sha256 is not None
                or config.get("holdout_sha256") is not None
                or sources is not None or data is None or agreement is not None or customer_card is not None
                or not callable(customer_client)
                or getattr(service_client, "consultation_prefix", None) is not None
                or set(ontology_options or {}) - {"public_research"}
                or (ontology_options or {}).get("public_research") is True):
            raise ValueError("Dot DEV diagnostics require a fresh app-owned Search-only study on one development source.")
        if not callable(design_budget) and (
            not isinstance(design_budget, DesignBudget) or not design_budget.search_only
        ):
            raise ValueError("Dot DEV diagnostics require a Search-only design budget.")
    from .studio_composite_contract import reject_unapproved_composite_options
    # Preserve the existing, explicit duplicate-row constraint. It is not the new opt-in route.
    reject_unapproved_composite_options({k: v for k, v in config.items() if k != "duplicate_group_columns"})
    if isinstance(config.get("group_col"), (tuple, list, dict)):
        raise ValueError("Explicit composite evaluation is available only through the Studio development preview.")
    if offline:
        if any(getattr(client, "live", False) for client in (service_client, customer_client)):
            raise ValueError("Offline runs require local scripted transports. Use --no-public-data for remote LLMs.")
    if "duplicate_unit_col" in config:
        raise ValueError("The pipeline derives duplicate units from the reserved input.")
    if "holdout_identity_sha256" in config:
        raise ValueError("The pipeline derives the Holdout identity from the reserved input.")
    _validate_consultation_source(agreement, customer_card, customer_client)
    root = Path(root) if root is not None else project_root()
    paths, primary_table = resolve_sources(data=data, sources=sources, primary_table=primary_table)
    holdout = Path(holdout) if holdout is not None else None
    if holdout is not None and any(holdout.samefile(path) for path in paths.values()):
        raise ValueError("The held-out CSV must be separate from every profiled CSV.")
    reserved_paths = (paths[primary_table],) if holdout is None else (paths[primary_table], holdout)
    for key, value in (("holdout_start", holdout_start), ("holdout_sha256", holdout_sha256)):
        if value is not None and config.get(key) not in (None, value):
            raise ValueError(f"Conflicting {key} supplied in pipeline options and config.")
    output = Path(output_dir).absolute()
    output.mkdir(parents=True, exist_ok=True)
    require_plain(output)
    if any(output.iterdir()):
        raise ValueError("run-pipeline requires a new or empty output directory.")
    summary = {"schema_version": "pipeline-summary.v1", "status": "running",
               "llm_usage": {"total": _empty_usage(), "by_schema": {}},
               "output_dir": str(output), "stages": {}}
    if llm_owned_research:
        summary["research_execution_policy"] = "llm-owned-v1"
    if dot_dev:
        summary["dev_only"] = True
        summary["provider_verified"] = False
    summary_path = output / "pipeline_summary.json"
    # Claim this output directory once, including when two backend requests arrive together.
    try:
        with summary_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    except FileExistsError:
        raise ValueError("A pipeline already owns this output directory.") from None
    _dashboard.begin(root, output, summary, service_client)

    def conclude(result):
        summary["holdout"] = {"status": "skipped", "reason": result.status}
        summary["deployment_recommendation"] = None
        if result.status == "declined":
            summary["status"] = result.status
            atomic_json(summary_path, summary)
            return summary
        return _finish_pipeline(output, summary, result.status, lambda: build_consultation_report(
            primary_table, result.status, result.handoff, result.unresolved), pdf)

    # A verified decision against modeling doesn't require any trainable rows.
    if agreement is not None:
        agreement = _prepared_agreement(agreement)
        track = agreement["handoff"]["recommended_track"]
        if track in {"rule_first", "blocked_needs_data"}:
            directory = output / "02_consultation"
            with _stage(summary, "intake", directory) as step:
                directory.mkdir()
                for name in ("transcript", "consultation_receipt"):
                    atomic_json(directory / f"{name}.json", agreement[name])
                atomic_json(directory / "design_agreement.json", agreement)
                step["consultation"] = directory.name
            return conclude(IntakeConclusion(track, agreement["handoff"]))

    split_dir = output / "05_splits"
    with _stage(summary, "reserve_data", split_dir) as step:
        partition = partition_dataset(
            paths[primary_table], output, target=config.get("target_col"),
            time_column=config.get("cohort_on_col") or config.get("origin_col"),
            origin_column=config.get("origin_col"), target_maturity_days=config.get("target_maturity_days"),
            target_on_column=config.get("target_on_col"), group_column=config.get("group_col"),
            row_id_column=config.get("row_id_col"),
            auxiliary_target_cols=config.get("auxiliary_target_cols", []),
            duplicate_group_columns=config.pop("duplicate_group_columns", None),
            holdout_start=holdout_start or config.get("holdout_start"), holdout_path=holdout,
            holdout_sha256=holdout_sha256 or config.get("holdout_sha256"), split_mode=config.get("split_mode"),
            task=config.get("task") or _objective_task(config.get("objective_spec")),
            defer_external_holdout=holdout is not None,
        )
        automatic_observations = getattr(service_client, "derive_observation_fields", False) and holdout is None
        if (automatic_observations
                and ((partition.metadata["strategy"] == "kfold" and not config.get("row_id_col"))
                     or partition.metadata["strategy"] == "chronological")):
            partition = index_observations(partition)
            service_client.consultation_hint = {
                **(service_client.consultation_hint or {}),
                **{k: partition.metadata[k] for k in ("observation_key", "calendar_inputs") if k in partition.metadata},
            }
        if (prior := getattr(service_client, "consultation_prefix", None)) and prior["partition"] != partition.metadata:
            raise ValueError("Cannot resume a consultation with a different partition.")
        atomic_json(split_dir / "data_partition.json", partition.metadata)
        step["partition_receipt"] = "05_splits/data_partition.json"
    paths = {**paths, primary_table: partition.development_path}
    with _stage(summary, "intake", output / "02_consultation", prior_attempts=intake_attempts) as step:
        intake = run_intake(
            source_paths=paths, primary_table=primary_table, agreement=agreement, customer_card=customer_card,
            service_client=service_client, customer_client=customer_client, output_dir=output, root=root,
            offline=offline or no_public_data, ontology_options=ontology_options, reserved_source_paths=reserved_paths,
            has_decision_clock=bool(config.get("origin_col") or partition.time_column),
            source_clocks={primary_table: {"origin": partition.metadata["origin_column"],
                                           "target_on": partition.metadata["target_on_column"],
                                           "available_on": config.get("available_on_col")}},
            intake_max_attempts=intake_max_attempts, max_consultation_turns=max_consultation_turns,
        )
        step.update(profile="01_profile", consultation="02_consultation")
        if (output / "03_ontology").is_dir():
            step.update(directory="03_ontology", ontology="03_ontology")
    if isinstance(intake, IntakeConclusion):
        return conclude(intake)
    if blockers := _blocking_conditions(intake.ontology, intake.agreement["handoff"]["decision_terms"]):
        return conclude(IntakeConclusion("blocked_needs_data", intake.agreement["handoff"], blockers))
    if intake.deployment_conditions:
        summary["deployment_conditions"] = list(intake.deployment_conditions)
    package_dir = output / "04_package"
    package_path = package_dir / "design_package.json"
    with _stage(summary, "build_package", package_dir) as step:
        package = build_design_package(
            ontology=intake.ontology, design_agreement=intake.agreement, include_verified_public=True,
        )
        save_design_package(package, package_path, exclusive=True)
        step["design_package"] = "04_package/design_package.json"

    with _stage(summary, "design_splits", split_dir) as step:
        from .model_lab.referee import register_search_recipe

        registration = (prior or {}).get("registration")
        holdout_identity = partition.metadata.get("holdout_identity_sha256", partition.holdout_sha256)
        partition = attach_modeling_tables(
            intake, partition, output_dir=output, origin_column=config.get("origin_col") or partition.time_column,
            outcome_bindings=package.outcome_bindings, approved_inputs=package.approved_inputs + package.history_only_inputs,
        )
        partition = group_development_copies(partition)
        development_path = partition.development_path
        base = _execution_config(
            config, package, partition, development_path, profile=intake.profile,
            automatic_static=automatic_observations and partition.metadata["strategy"] == "kfold",
        )
        if holdout_identity != partition.holdout_sha256:
            base["holdout_identity_sha256"] = holdout_identity
        # A development-only split key also changes the digest required by resume.
        if holdout_identity != partition.holdout_sha256 or partition.metadata.get("duplicate_unit_col"):
            atomic_json(split_dir / "modeling_partition.json", partition.metadata)
        try:
            result = design_splits_with_llm(
                service_client, package=package, data_path=development_path, base_config=base,
                prompts_dir=root / "prompts", max_attempts=max_attempts,
                min_train_rows=split_min_train_rows, min_val_rows=split_min_val_rows,
                **({"registered_plan": registration["plan"]} if registration else {}),
                **({"allow_diagnostic_gaps": True} if customer_card is not None else {}),
            )
        except UnresolvedEvaluationCriteria as error:
            step["outcome"] = "evaluation_criteria_unresolved"
            return conclude(IntakeConclusion(step["outcome"], intake.agreement["handoff"], error.limitations))
        if repeats := partition.metadata.get("development_duplicate_rows"):
            step["development_duplicate_rows"] = repeats
        if excluded := result["metadata"].get("outcome_component_exclusions"):
            step["outcome_component_exclusions"] = excluded
        if conditions := result["metadata"].get("deployment_conditions"):
            summary.setdefault("deployment_conditions", []).extend(conditions)
        digests = {holdout_identity, partition.holdout_sha256}
        development_hash = partition.metadata["development_sha256"]
        repeat_search = False
        if not registration and not evaluate_holdout:
            registered = referee.registered_recipe(digests, development_hash)
            if registered is not None and registered != result["recipe"] and "contract_id" in registered:
                limits = design_budget() if callable(design_budget) else design_budget
                if limits is not None and limits.search_only:
                    step["proposed_contract_id"] = result["contract"].contract_id
                    result = _reuse_search_registration(result, registered)
                    step["search_registration_reused"] = repeat_search = True
        contract = result["contract"]
        if registration:
            if (result["recipe"] != registration["recipe"]
                    or contract.model_dump(mode="json") != registration["contract"]):
                raise ValueError("Revalidated study differs from the registered evaluation.")
            step["registration_reused"] = True
        contract_path = split_dir / "execution_contract.json"
        recipe_path = split_dir / "recipe.json"
        atomic_json(contract_path, contract.model_dump(mode="json"))
        atomic_json(split_dir / "split_plan.json", result["plan"])
        atomic_json(recipe_path, result["recipe"])
        atomic_json(split_dir / "split_metadata.json", result["metadata"])
        # Persist the plan for recovery, then acquire its binding before any
        # exploratory calls. A competing plan cannot be fixed by another fit.
        register_search_recipe(digests, development_hash, result["recipe"])
        step.update(contract_id=contract.contract_id, attempts=result["attempts"],
                    split_mode=contract.split_mode, contract="05_splits/execution_contract.json",
                    split_plan="05_splits/split_plan.json", recipe="05_splits/recipe.json")

    with _stage(summary, "search_eda", output / "06_search_eda") as step:
        resume = bool(registration and prior.get("resume_design"))
        if resume:
            eda, saved_budget = _restore_search(output, prior, package, contract, partition.metadata["development_sha256"],
                                                prompts_dir=root / "prompts")
            step["restored"] = True
        else:
            eda = explore_search(
                service_client, design_package=package, execution_contract=contract, development_path=development_path,
                output_dir=output / "06_search_eda", prompts_dir=root / "prompts",
                **({"max_turns": search_eda_max_turns} if search_eda_max_turns is not None else {}),
            )
        eda_path = Path(eda["ontology"])
        step.update(search_rows=eda["search_rows"], observations_added=eda["observations_added"],
                    ontology=str(eda_path.relative_to(output)), receipt=str(Path(eda["receipt"]).relative_to(output)))

    run_dir = output / "07_design_run"
    with _stage(summary, "design_run", run_dir) as step:
        # An interactive host can allocate just the budget left after intake and EDA.
        if callable(design_budget):
            design_budget = design_budget()
        if dot_dev and (not isinstance(design_budget, DesignBudget) or not design_budget.search_only):
            raise ValueError("Dot DEV diagnostics require a Search-only design budget.")
        if repeat_search and not design_budget.search_only:
            raise ValueError("A repeated development study cannot enable confirmation.")
        if offline or no_public_data:
            design_budget = (design_budget or DesignBudget()).model_copy(update={"allow_library_install": False})
        if resume:
            # Controller usage is cumulative across restarts. Studio independently
            # enforces the remaining project-wide time and token limits.
            design_budget = design_budget.model_copy(update={
                k: saved_budget[k] for k in ("max_tokens", "max_runtime_seconds")
            })
            step["resumed"] = True
            if prior.get("retry_initial_transport"):
                step["transport_resumed"] = True
        def controller(budget):
            return IterativeDesignController(service_client, prompts_dir=root / "prompts", budget=budget,
                                             llm_owned_research=llm_owned_research)

        design = controller(design_budget).run(
            package_path, contract_path, development_path, run_dir, search_eda_dir=eda_path.parent, resume=resume,
            skip_remaining_comparisons=resume and prior.get("skip_remaining_comparisons") is True,
        )
        if dot_dev and (design["status"] in {"ready_for_holdout", "deploy_ml", "deploy_rule"}
                        or any((run_dir / name).exists()
                               for name in ("confirmation", "rule_evaluation", "ready_for_holdout.json"))):
            raise ValueError("Dot DEV diagnostics cannot freeze or promote a deployment candidate.")
        finished_design = monotonic()
        atomic_json(run_dir / "design_result.json", design)
        step.update(outcome=design["status"], selected_bundle_id=design.get("selected_bundle_id"),
                    stop_reason=design.get("stop_reason"), elapsed_seconds=design.get("elapsed_seconds"),
                    tokens_used=design.get("tokens_used"), token_usage=design.get("token_usage"),
                    result="07_design_run/design_result.json")
        if design.get("research"):
            step["research"] = {key: value for key, value in design["research"].items() if key != "proposals"}
        if design.get("transport_status") not in {None, "completed"}:
            step["transport_status"] = design["transport_status"]

        step["report_inputs"] = report_inputs(output, summary)

    status, choice_required = _run_holdout(
        output, summary, service_client, run_dir, design, contract, partition,
        evaluate_holdout=evaluate_holdout, llm_owned_research=llm_owned_research,
        recipe_path=recipe_path, development_path=development_path, package=package,
    )

    review_phase = assessment_phase(summary)
    if review_phase and not dot_dev:
        _review_study_assessment(output, summary, service_client, review_phase)

    def supplement(report):
        from .model_lab.alternatives import investigate
        from .reporting.customer_report import AlternativeComparison

        directory = output / "alternative_research"
        state = read_json(run_dir / "orchestration_state.json")
        with _stage(summary, "alternative_research", directory) as step:
            results = investigate(
                package, contract, development_path, directory, make_controller=controller, budget=design_budget,
                primary_state=state, elapsed=state["elapsed_seconds"] + monotonic() - finished_design,
                extra_tokens=summary["stages"]["customer_report"]["llm_usage"]["known_tokens"],
                min_train=split_min_train_rows, min_eval=split_min_val_rows,
            )
            step.update(studies=results, holdout_scored=False)
            report.alternative_results = [AlternativeComparison.model_validate({
                key: row[key] for key in AlternativeComparison.model_fields if key in row
            }) for row in results]

    return _finish_pipeline(output, summary, status, lambda: build_report_from_run(
        run_dir, design_package_path=package_path, ontology_path=eda_path,
        operator_requests_path=intake.operator_requests_path,
    ), pdf, service_client=service_client, prompts_dir=root / "prompts",
        supplement=(supplement if not dot_dev and not review_phase and not choice_required
                    and (package.decision_terms or {}).get("alternative_outcomes") else None))
