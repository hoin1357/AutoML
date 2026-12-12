"""Compose the v3 stages using host-owned data and evaluation boundaries."""

from __future__ import annotations

from contextlib import contextmanager
import csv
import json
from pathlib import Path

from ._artifact_io import read_json, require_plain
from .broker import BrokerError
from .broker.transport import TransportFailure
from .model_lab.orchestration.journal import atomic_json
from .paths import project_root


def _config_object(config):
    if config is None:
        return {}
    if isinstance(config, (str, Path)):
        config = read_json(config)
    if not isinstance(config, dict):
        raise ValueError("Pipeline config must be a JSON object.")
    return dict(config)


def _objective_task(objective):
    from .model_lab._referee_metrics import METRIC_REGISTRY

    metric = METRIC_REGISTRY.get((objective or {}).get("metric_id"))
    return next(iter(metric.tasks)) if metric is not None and len(metric.tasks) == 1 else None


def _execution_config(config, package, partition, development_path):
    from .model_lab._referee_data import ROLLING_OBSERVED, validate_static_ranking_split
    from .model_lab.design_package import _target_type

    with development_path.open(encoding="utf-8-sig", newline="") as stream:
        columns = set(next(csv.reader(stream)))
    config = dict(config)
    outcome_sources = partition.metadata["outcome_sources"]
    approved_outcomes = outcome_sources.keys() & columns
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
    if "task" not in config:
        terms = package.decision_terms or {}
        objective_task = _objective_task(config.get("objective_spec") or terms.get("objective_spec"))
        source = (target_source["table_id"], target_source["column"])
        kind = _target_type(package.outcome_bindings[target][source])
        config["task"] = objective_task or (
            "multiclass" if kind in {"text", "string", "categorical", "identifier"} else "regression"
        )

    if partition.holdout_start is not None:
        config.update(split_mode="chronological", holdout_start=partition.holdout_start)
        config["origin_col"] = partition.metadata["origin_column"]
        config["target_on_col"] = partition.metadata["target_on_column"]
        config["target_maturity_days"] = partition.metadata["target_maturity_days"]
        config.setdefault("history_policy", ROLLING_OBSERVED)
        if "available_on" in columns:
            config.setdefault("available_on_col", "available_on")
    elif partition.metadata["strategy"] == "group_kfold":
        config["split_mode"] = "group_kfold"
    validate_static_ranking_split(config["task"], partition.metadata["strategy"], config.get("group_col"))
    reserved = {target, *(config.get(key) for key in ("origin_col", "target_on_col", "available_on_col",
                "cohort_on_col", "group_col", "row_id_col")), *package.feature_available_on.values()}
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


@contextmanager
def _stage(summary, name, directory):
    steps = summary["stages"]
    record = steps[name] = {"status": "running", "directory": directory.name}
    path = directory.parent / "pipeline_summary.json"
    atomic_json(path, summary)
    try:
        yield record
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        if isinstance(error, (BrokerError, TransportFailure)) and error.transport_status is not None:
            record["transport_status"] = error.transport_status
        summary["status"] = "failed"
        raise
    else:
        record["status"] = "completed"
    finally:
        atomic_json(path, summary)


def run_pipeline(
    *, output_dir: str | Path, service_client, data=None, sources=None, customer_card=None,
    customer_client=None, agreement=None, config=None, primary_table=None, holdout=None,
    holdout_start=None, holdout_sha256=None, offline=False, pdf=False, evaluate_holdout=True,
    ontology_options=None, design_budget=None, max_attempts=3, intake_max_attempts=4, search_eda_max_turns=12,
    split_min_train_rows=20, split_min_val_rows=5, root=None,
) -> dict:
    """Run one new forecast case and return the persisted JSON summary.

    Clients implement the broker's APITransport protocol. Config may be an execution
    settings dict or JSON path. A new run directory is required so earlier stage
    receipts and one-time evaluation claims can't be replaced by a retry.
    """
    from ._pipeline_intake import attach_modeling_tables, resolve_sources, run_intake
    from ._pipeline_partition import partition_dataset
    from .model_lab import referee
    from .model_lab.design_package import build_design_package, save_design_package
    from .model_lab.orchestration import IterativeDesignController
    from .model_lab.split_designer import design_splits_with_llm
    from .reporting.customer_report import build_report_from_run, render_and_export_customer_report
    from .service_ontology.search_eda import explore_search

    config = _config_object(config)
    if "holdout_identity_sha256" in config:
        raise ValueError("The pipeline derives the Holdout identity from the reserved input.")
    if (customer_card is None) == (agreement is None):
        raise ValueError("Supply exactly one customer_card or agreement.")
    if customer_card is not None and customer_client is None:
        raise ValueError("A customer card requires its own customer transport.")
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
               "output_dir": str(output), "stages": {}}
    summary_path = output / "pipeline_summary.json"
    # Claim this output directory once, including when two backend requests arrive together.
    try:
        with summary_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    except FileExistsError:
        raise ValueError("A pipeline already owns this output directory.") from None
    split_dir = output / "05_splits"
    with _stage(summary, "reserve_data", split_dir) as step:
        partition = partition_dataset(
            paths[primary_table], output, target=config.get("target_col"),
            time_column=config.get("cohort_on_col") or config.get("origin_col"),
            origin_column=config.get("origin_col"), target_maturity_days=config.get("target_maturity_days"),
            target_on_column=config.get("target_on_col"), group_column=config.get("group_col"),
            row_id_column=config.get("row_id_col"),
            holdout_start=holdout_start or config.get("holdout_start"), holdout_path=holdout,
            holdout_sha256=holdout_sha256 or config.get("holdout_sha256"), split_mode=config.get("split_mode"),
            task=config.get("task") or _objective_task(config.get("objective_spec")),
        )
        atomic_json(split_dir / "data_partition.json", partition.metadata)
        step["partition_receipt"] = "05_splits/data_partition.json"
    paths = {**paths, primary_table: partition.development_path}
    with _stage(summary, "intake", output / "03_ontology") as step:
        intake = run_intake(
            source_paths=paths, primary_table=primary_table, agreement=agreement, customer_card=customer_card,
            service_client=service_client, customer_client=customer_client, output_dir=output, root=root,
            offline=offline, ontology_options=ontology_options, reserved_source_paths=reserved_paths,
            intake_max_attempts=intake_max_attempts,
        )
        step.update(profile="01_profile", consultation="02_consultation", ontology="03_ontology")
    package_dir = output / "04_package"
    package_path = package_dir / "design_package.json"
    with _stage(summary, "build_package", package_dir) as step:
        package = build_design_package(
            ontology=intake.ontology, design_agreement=intake.agreement, include_verified_public=True,
        )
        save_design_package(package, package_path, exclusive=True)
        step["design_package"] = "04_package/design_package.json"

    with _stage(summary, "design_splits", split_dir) as step:
        holdout_identity = partition.metadata.get("holdout_identity_sha256", partition.holdout_sha256)
        partition = attach_modeling_tables(
            intake, partition, output_dir=output, origin_column=config.get("origin_col") or partition.time_column,
            outcome_bindings=package.outcome_bindings, approved_inputs=package.approved_inputs + package.history_only_inputs,
        )
        development_path = partition.development_path
        base = _execution_config(config, package, partition, development_path)
        if holdout_identity != partition.holdout_sha256:
            base["holdout_identity_sha256"] = holdout_identity
            atomic_json(split_dir / "modeling_partition.json", partition.metadata)
        result = design_splits_with_llm(
            service_client, package=package, data_path=development_path, base_config=base,
            prompts_dir=root / "prompts", max_attempts=max_attempts,
            min_train_rows=split_min_train_rows, min_val_rows=split_min_val_rows,
        )
        contract = result["contract"]
        contract_path = split_dir / "execution_contract.json"
        recipe_path = split_dir / "recipe.json"
        atomic_json(contract_path, contract.model_dump(mode="json"))
        atomic_json(split_dir / "split_plan.json", result["plan"])
        atomic_json(recipe_path, result["recipe"])
        atomic_json(split_dir / "split_metadata.json", result["metadata"])
        step.update(contract_id=contract.contract_id, attempts=result["attempts"],
                    split_mode=contract.split_mode, contract="05_splits/execution_contract.json",
                    split_plan="05_splits/split_plan.json", recipe="05_splits/recipe.json")

    with _stage(summary, "search_eda", output / "06_search_eda") as step:
        eda = explore_search(
            service_client, design_package=package, execution_contract=contract, development_path=development_path,
            output_dir=output / "06_search_eda", prompts_dir=root / "prompts", max_turns=search_eda_max_turns,
        )
        eda_path = Path(eda["ontology"])
        step.update(search_rows=eda["search_rows"], observations_added=eda["observations_added"],
                    ontology=str(eda_path.relative_to(output)), receipt=str(Path(eda["receipt"]).relative_to(output)))

    run_dir = output / "07_design_run"
    with _stage(summary, "design_run", run_dir) as step:
        design = IterativeDesignController(service_client, prompts_dir=root / "prompts", budget=design_budget).run(
            package_path, contract_path, development_path, run_dir, search_eda_dir=eda_path.parent,
        )
        atomic_json(run_dir / "design_result.json", design)
        step.update(outcome=design["status"], selected_bundle_id=design.get("selected_bundle_id"),
                    result="07_design_run/design_result.json")
        if design.get("transport_status") not in {None, "completed"}:
            step["transport_status"] = design["transport_status"]

    with _stage(summary, "holdout", run_dir) as step:
        status = design["status"]
        pre_holdout_recommendation = "deploy_ml" if status == "ready_for_holdout" else status
        if evaluate_holdout and status == "ready_for_holdout":
            ready = read_json(run_dir / "ready_for_holdout.json")
            if (ready["contract_id"] != contract.contract_id or ready["holdout_sha256"] != partition.holdout_sha256
                    or ready["bundle_id"] != design["selected_bundle_id"]):
                raise ValueError("Ready-for-holdout receipt differs from the locked pipeline inputs.")
            receipt = referee.freeze_and_evaluate_holdout(run_dir / "confirmation", partition.holdout_path)
            step["receipt"] = "07_design_run/confirmation/holdout.json"
        elif evaluate_holdout and status == "deploy_rule":
            rule_run = run_dir / "rule_evaluation"
            referee.freeze_search_rule(
                recipe_path, development_path, rule_run, expected_recommendation=design["rule_recommendation"],
            )
            receipt = referee.freeze_and_evaluate_holdout(rule_run, partition.holdout_path, approve_rule=True)
            step["receipt"] = "07_design_run/rule_evaluation/holdout.json"
        else:
            receipt = {"status": "skipped", "reason": "disabled" if not evaluate_holdout else design["status"]}
            if status == "deploy_rule":
                status = "ready_for_holdout"
        status = receipt.get("deployment_recommendation", status)
        summary["pre_holdout_recommendation"] = receipt.get("pre_holdout_recommendation", pre_holdout_recommendation)
        summary["deployment_recommendation"] = receipt.get("deployment_recommendation")
        step["evaluation_status"] = receipt["status"]
        holdout_fields = ("status", "reason", "pre_holdout_recommendation", "deployment_recommendation", "official_gate_results")
        summary["holdout"] = {key: receipt[key] for key in holdout_fields if key in receipt}

    report_dir = output / "08_report"
    with _stage(summary, "customer_report", report_dir) as step:
        report_dir.mkdir()
        report = build_report_from_run(
            run_dir, design_package_path=package_path, ontology_path=eda_path,
            operator_requests_path=intake.operator_requests_path,
        )
        render_and_export_customer_report(
            report,
            md_path=report_dir / "customer_report.md",
            html_path=report_dir / "customer_report.html",
            json_path=report_dir / "customer_report.json",
            pdf_path=report_dir / "customer_report.pdf" if pdf else None,
        )
        step.update(md="08_report/customer_report.md", html="08_report/customer_report.html",
                    json="08_report/customer_report.json")
        if pdf:
            step["pdf"] = "08_report/customer_report.pdf"
    summary["status"] = status
    atomic_json(summary_path, summary)
    return summary
