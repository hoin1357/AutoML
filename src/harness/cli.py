
import argparse
import json
import sys
from pathlib import Path

from .broker import BrokerError
from .paths import project_root


def create_parser():
    parser = argparse.ArgumentParser(prog="harness")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")

    setup = commands.add_parser("setup").add_subparsers(dest="action", required=True)
    setup.add_parser("questions").add_argument("--format", choices=("json",), default="json")
    setup.add_parser("openai-check").add_argument("--model", required=True)

    from .model_lab.cli import _design_limits, _transport_arguments

    pipeline = commands.add_parser("run-pipeline", help="Run consultation, model design and the customer report")
    _transport_arguments(pipeline)
    inputs = pipeline.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path, help="One UTF-8 source CSV")
    inputs.add_argument("--sources", type=Path, help="JSON mapping source table IDs to CSV paths")
    customer = pipeline.add_mutually_exclusive_group(required=True)
    customer.add_argument("--interactive", action="store_true", help="첫 상담에서 직접 의뢰하고 연구 방향을 확정합니다")
    customer.add_argument("--customer-card", type=Path, help="Customer simulation input JSON")
    customer.add_argument("--agreement", type=Path, help="Previously accepted agreement with original receipt and transcript")
    pipeline.add_argument("--customer-provider", choices=("openai", "codex-cli"),
                          help="Transport for the customer simulation (default: service provider)")
    pipeline.add_argument("--customer-model", help="Required with --customer-card")
    pipeline.add_argument("--customer-reasoning-effort")
    pipeline.add_argument("--output-dir", type=Path, required=True, help="New or empty output directory")
    pipeline.add_argument("--config", type=Path, help="JSON with execution settings such as task and time columns")
    pipeline.add_argument("--primary-table", help="Modeling table ID when --sources contains multiple tables")
    pipeline.add_argument("--holdout", type=Path, help="Existing sealed Holdout CSV, paired with development input")
    pipeline.add_argument("--holdout-start", help="Registered chronological cutover (default inferred from date column)")
    pipeline.add_argument("--holdout-sha256", help="Expected SHA-256 of an existing sealed Holdout CSV")
    pipeline.add_argument("--skip-holdout", action="store_true", help="Leave the one-time Holdout score unclaimed")
    pipeline.add_argument("--max-attempts", type=int, default=3, help="Maximum split proposal attempts (default 3)")
    pipeline.add_argument("--intake-max-attempts", type=int, default=4,
                          help="Maximum attempts per customer, consultation or first ontology turn (default 4)")
    pipeline.add_argument("--search-eda-max-turns", type=int, help="Optional cap on Search EDA turns")
    pipeline.add_argument("--max-turns", type=int, help="Optional cap on model design turns")
    _design_limits(pipeline)
    network = pipeline.add_mutually_exclusive_group()
    network.add_argument("--offline", action="store_true", help="Disallow live LLMs, library installs and public data HTTP")
    network.add_argument("--no-public-data", action="store_true", help="Skip public data HTTP and library installs, keep the selected LLM provider")
    pipeline.add_argument("--domain-topic", help="Public research subject for approved Crossref lookup. "
                         "Use general terms only. Omit customer names, private data and IDs.")
    pipeline.add_argument("--pdf", action="store_true", help="Also export a print-ready PDF")
    pipeline.add_argument("--country")
    pipeline.add_argument("--lat", type=float)
    pipeline.add_argument("--lon", type=float)
    pipeline.add_argument("--timezone")
    pipeline.add_argument("--date-start")
    pipeline.add_argument("--date-end")
    pipeline.add_argument("--approved-local-tables", type=Path, help="JSON array of approved local ASOF table bindings")
    pipeline.add_argument("--approved-source-metadata", type=Path,
                          help="JSON object with approved source identities and licenses")

    predict = commands.add_parser("predict", help="승인된 모델 또는 규칙을 새 CSV에 적용합니다")
    predict.add_argument("--run-dir", type=Path, required=True, help="Completed pipeline output directory")
    predict.add_argument("--data", type=Path, required=True, help="New CSV matching 08_report/input_template.csv")
    predict.add_argument("--output", type=Path, required=True, help="New prediction CSV path")

    customer_report = commands.add_parser(
        "customer-report",
        help="Export a customer feedback report as Markdown, HTML, PDF, or JSON",
    )
    source_group = customer_report.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--from-lifecycle", type=Path, help="Living-ontology lifecycle root directory")
    source_group.add_argument("--from-run", type=Path, help="Model design or referee output directory")
    source_group.add_argument("--input", type=Path, help="CustomerFeedbackReport JSON payload")
    customer_report.add_argument("--md", type=Path, help="Output Korean Markdown path")
    customer_report.add_argument("--html", type=Path, help="Output standalone HTML path")
    customer_report.add_argument("--pdf", type=Path, help="Output print-ready PDF path")
    customer_report.add_argument("--json-out", type=Path, help="Optional normalized report JSON output path")
    customer_report.add_argument("--title", help="Custom Korean report title")
    customer_report.add_argument("--service-name", help="Custom service display name")
    customer_report.add_argument("--unit", default="", help="Optional primary metric unit label")
    customer_report.add_argument("--operator-requests", type=Path, help="Optional operator_data_requests.json override")
    customer_report.add_argument("--customer-assessment", type=Path, help="Optional customer-assessment.json override")
    customer_report.add_argument("--browser", type=Path, help="Optional explicit Chrome/Edge path for PDF export")

    prompts = commands.add_parser("prompts").add_subparsers(dest="action", required=True)
    prompts.add_parser("validate")

    ontology = commands.add_parser("ontology").add_subparsers(dest="action", required=True)
    export_linkml = ontology.add_parser("export-linkml", help="Export a service ontology as validated LinkML YAML")
    export_linkml.add_argument("--ontology", type=Path, required=True)
    export_linkml.add_argument("--output", type=Path, required=True)
    validate_linkml = ontology.add_parser("validate-linkml", help="Validate LinkML schema and restored service ontology")
    validate_linkml.add_argument("--input", type=Path, required=True)
    explore = ontology.add_parser("explore-search", help="Run Search-only EDA and attach provenanced ontology observations")
    _transport_arguments(explore)
    for name in ("design-package", "contract", "development", "output-dir"):
        explore.add_argument(f"--{name}", type=Path, required=True)
    explore.add_argument("--max-turns", type=int, help="Optional cap on Search EDA turns")
    enrich = ontology.add_parser("enrich", help="Resolve public data, attach approved tables, and write the operator worklist")
    enrich.add_argument("--ontology", type=Path, required=True)
    enrich.add_argument("--output-dir", type=Path, required=True)
    enrich.add_argument("--country")
    enrich.add_argument("--lat", type=float)
    enrich.add_argument("--lon", type=float)
    enrich.add_argument("--date-start")
    enrich.add_argument("--date-end")
    enrich.add_argument("--timezone", help="Service IANA timezone for holiday and weather target dates (default UTC)")
    enrich.add_argument("--weather-provider", choices=("gfs_archive", "open_meteo"),
                        help="Weather archive provider (default open_meteo)")
    enrich.add_argument("--holiday-provider", choices=("nager", "us_opm"), help="Public holiday calendar provider")
    enrich.add_argument("--macro-series")
    enrich.add_argument("--publication-lag-days", type=int)
    enrich.add_argument("--design-agreement", type=Path, help="JSON with the customer's explicit source rejections")
    enrich.add_argument("--rejected-sources", nargs="+", action="extend", default=[], metavar="SOURCE")
    enrich.add_argument("--offline", action="store_true", help="Reuse verified local files and skip HTTP")
    enrich.add_argument("--base-csv", type=Path, help="Label-free decision ledger for external ASOF attachment")
    enrich.add_argument("--approved-local-tables", type=Path,
                        help="JSON array of approved local ASOF table bindings; relative paths use its directory")
    enrich.add_argument("--origin-column", default="origin", help="Decision timestamp column in --base-csv")
    enrich.add_argument("--base-entity", help="Base ontology entity when public joins cover multiple entities")
    enrich.add_argument("--base-table-id", default="base", help="Base ledger identifier in the ASOF receipt")
    enrich.add_argument("--require-full-coverage", action="store_true", help="Require a match for every base row and source")
    enrich.add_argument("--require-public-source", "--require-source", action="append", default=[], metavar="SOURCE",
                        help="Require a verified reference, connector, or approved table ID (repeatable)")
    events = ontology.add_parser("attach-events", help="Attach events published before each decision origin")
    events.add_argument("--base-csv", type=Path, required=True, help="Decision rows in output order")
    events.add_argument("--events-csv", type=Path, required=True, help="Operator calendar with one row per event")
    events.add_argument("--output-dir", type=Path, required=True)
    events.add_argument("--origin-column", default="origin", help="Decision timestamp in the base CSV")
    events.add_argument("--target-date-column", default="target_date", help="Target date in the base CSV")
    events.add_argument("--event-date-column", default="event_date", help="Scheduled date in the calendar")
    events.add_argument("--published-at-column", default="published_at", help="Publication timestamp in the calendar")
    events.add_argument("--scale-column", default="scale", help="Numeric event scale in the calendar")
    primary_type = events.add_mutually_exclusive_group()
    primary_type.add_argument("--event-type-column", default="event_type", help="Event type in the calendar")
    primary_type.add_argument("--no-primary-type", action="store_true", help="Omit the event type input and output")
    versions = ontology.add_parser("versions", help="Verify and read the immutable ontology version chain")
    versions.add_argument("--registry", type=Path, required=True)
    versions.add_argument("--version", type=int, help="Also return the specified snapshot")

    from .model_lab.cli import add_parser as add_model_lab_parser

    add_model_lab_parser(commands)

    return parser


def execute(args, root):
    from . import setup

    if args.command == "doctor":
        return setup.doctor(root)
    if args.command == "setup":
        if args.action == "questions":
            return setup.setup_questions(root)
        return setup.verify_openai(root, args.model)
    if args.command == "prompts":
        from harness.broker import PromptRelease

        return {"prompt_release_id": PromptRelease.load(root / "prompts").release_id}
    if args.command == "run-pipeline":
        return _run_pipeline(args, root)
    if args.command == "predict":
        from .studio_prediction import predict_new_data

        return predict_new_data(args.run_dir, args.data, args.output)
    if args.command == "ontology":
        if args.action == "export-linkml":
            from .service_ontology.catalog import ServiceOntology
            from .service_ontology.linkml_store import save_linkml_ontology

            ontology = ServiceOntology.model_validate_json(args.ontology.read_bytes())
            output = save_linkml_ontology(ontology, args.output)
            return {"valid": True, "output": str(output), "digest": ontology.digest()}
        if args.action == "validate-linkml":
            from .service_ontology.linkml_store import validate_linkml_yaml

            return validate_linkml_yaml(args.input.read_text(encoding="utf-8-sig"))
        if args.action == "explore-search":
            from .model_lab.cli import _make_transport
            from .model_lab.design_package import ExecutionContract, load_design_package
            from .service_ontology.search_eda import explore_search

            return explore_search(
                _make_transport(args, root), design_package=load_design_package(args.design_package),
                execution_contract=ExecutionContract.model_validate_json(args.contract.read_bytes()),
                development_path=args.development, output_dir=args.output_dir, prompts_dir=root / "prompts",
                max_turns=args.max_turns,
            )
        if args.action == "attach-events":
            from .service_ontology.enrichment import attach_scheduled_events_asof

            return attach_scheduled_events_asof(
                args.base_csv, args.events_csv, args.output_dir,
                origin_column=args.origin_column, target_date_column=args.target_date_column,
                event_date_column=args.event_date_column, published_at_column=args.published_at_column,
                scale_column=args.scale_column,
                event_type_column=None if args.no_primary_type else args.event_type_column,
            )
        if args.action == "versions":
            from .service_ontology.lifecycle import OntologyRegistry

            registry = OntologyRegistry(args.registry)
            report = {"verified": True, "versions": [record.model_dump(mode="json") for record in registry.verify()]}
            if args.version is not None:
                report["ontology"] = registry.load(args.version).model_dump(mode="json")
            return report
        from .service_ontology.catalog import ServiceOntology
        from .service_ontology.enrichment import enrich_ontology, export_enriched_asof_csv
        from .service_ontology.operator_requests import build_operator_requests

        if args.base_csv is None and (args.require_full_coverage or args.require_public_source or args.base_entity or
                                      args.origin_column != "origin" or args.base_table_id != "base" or
                                      args.approved_local_tables):
            raise ValueError("ASOF attachment options require --base-csv.")
        if args.base_csv is not None and not args.base_csv.is_file():
            raise ValueError(f"The ASOF base CSV does not exist: {args.base_csv}")
        ontology = ServiceOntology.model_validate_json(args.ontology.read_bytes())
        agreement = json.loads(args.design_agreement.read_text(encoding="utf-8-sig")) if args.design_agreement else None
        if args.design_agreement and not isinstance(agreement, dict):
            raise ValueError("The design agreement must be a JSON object.")
        approved_tables = []
        if args.approved_local_tables is not None:
            from .service_ontology.enrichment import ApprovedLocalTable

            entries = json.loads(args.approved_local_tables.read_text(encoding="utf-8-sig"))
            if not isinstance(entries, list):
                raise ValueError("Approved local tables must be a JSON array.")
            directory = args.approved_local_tables.resolve().parent
            for entry in entries:
                table = ApprovedLocalTable.model_validate(entry)
                approved_tables.append(table.model_copy(update={"path": str(directory / table.path)}))
        enriched = enrich_ontology(
            ontology, args.output_dir, country=args.country, latitude=args.lat, longitude=args.lon,
            date_start=args.date_start, date_end=args.date_end, timezone=args.timezone,
            weather_provider=args.weather_provider,
            holiday_provider=args.holiday_provider,
            macro_series=args.macro_series, publication_lag_days=args.publication_lag_days,
            design_agreement=agreement, rejected_sources=[source.strip() for value in args.rejected_sources
                                                        for source in value.split(",")], offline=args.offline,
        )
        requests = build_operator_requests(enriched)
        output = {"ontology": str(args.output_dir / "enriched_ontology.json"),
                  "auto_enriched_public": requests.auto_enriched_public, "operator_requests": len(requests.requests),
                  "blocking_requests": sum(item.priority == "blocking" for item in requests.requests)}
        if args.base_csv is not None:
            output["asof_attachment"] = export_enriched_asof_csv(
                args.base_csv, enriched, args.output_dir, origin_column=args.origin_column,
                base_entity=args.base_entity, base_table_id=args.base_table_id,
                require_full_coverage=args.require_full_coverage, required_sources=args.require_public_source,
                approved_local_tables=approved_tables,
            )
        return output
    if args.command == "model-lab":
        from .model_lab.cli import handle

        return handle(args, root)
    if args.command == "customer-report":
        from .reporting.customer_report import (
            CustomerFeedbackReport,
            build_report_from_lifecycle,
            build_report_from_run,
            render_and_export_customer_report,
        )

        if all(path is None for path in (args.md, args.html, args.pdf, args.json_out)):
            raise ValueError("At least one of --md, --html, --pdf, or --json-out must be provided.")
        if args.from_lifecycle is not None:
            payload = build_report_from_lifecycle(
                args.from_lifecycle, report_title=args.title, service_name=args.service_name, metric_unit=args.unit,
            )
        elif args.from_run is not None:
            payload = build_report_from_run(
                args.from_run, report_title=args.title, service_name=args.service_name, metric_unit=args.unit,
                operator_requests_path=args.operator_requests, customer_assessment_path=args.customer_assessment,
            )
        else:
            payload = CustomerFeedbackReport.model_validate_json(args.input.read_bytes())
        return render_and_export_customer_report(
            payload, md_path=args.md, html_path=args.html, pdf_path=args.pdf, json_path=args.json_out,
            browser_path=args.browser,
        )


def _run_pipeline(args, root):
    from .model_lab.cli import _make_transport
    from .model_lab.orchestration import DesignBudget
    from .pipeline import LIVE_FINAL_EVALUATION_REQUIRES_STUDIO, run_pipeline

    # Explicit offline mode cannot use a live transport and preserves local fixtures.
    if not args.skip_holdout and not args.offline:
        raise ValueError(LIVE_FINAL_EVALUATION_REQUIRES_STUDIO)
    topic = None
    if args.domain_topic is not None:
        from .service_ontology.domain_research import validate_domain_topic
        topic = validate_domain_topic(args.domain_topic)
    customer = input if args.interactive else None
    if args.customer_card is not None:
        if args.customer_model is None:
            raise ValueError("--customer-card requires --customer-model.")
        customer_args = argparse.Namespace(**vars(args))
        customer_args.provider = args.customer_provider or args.provider
        customer_args.model = args.customer_model
        customer_args.reasoning_effort = args.customer_reasoning_effort
        customer = _make_transport(customer_args, root)
    options = {
        "domain_topic": topic,
        "country": args.country, "latitude": args.lat, "longitude": args.lon,
        "timezone": args.timezone, "date_start": args.date_start, "date_end": args.date_end,
        "approved_local_tables": args.approved_local_tables,
        "approved_source_metadata": args.approved_source_metadata,
    }
    if args.interactive:
        print("첫 상담에서 목표와 조건을 정합니다. 개인정보나 원본 행은 대화에 적지 마세요.\n"
              "합의 후에는 이 창을 열어 두세요. 진행 상황은 실행 폴더의 pipeline_summary.json에 기록됩니다.",
              file=sys.stderr)
        options["public_research"] = not (args.offline or args.no_public_data) and input(
            "AI가 필요한 추가 공개 자료를 조사해도 될까요? 공개 주제와 지역·기간 등으로 조회합니다. [예/아니요, 기본 아니요] "
        ).strip().casefold() in {"예", "네", "y", "yes"}
    summary = run_pipeline(
        data=args.data, sources=args.sources, agreement=args.agreement, customer_card=args.customer_card,
        service_client=_make_transport(args, root), customer_client=customer, output_dir=args.output_dir,
        config=args.config, primary_table=args.primary_table, holdout=args.holdout, holdout_start=args.holdout_start,
        holdout_sha256=args.holdout_sha256, offline=args.offline, no_public_data=args.no_public_data,
        pdf=args.pdf, evaluate_holdout=not args.skip_holdout,
        ontology_options={name: value for name, value in options.items() if value is not None},
        design_budget=DesignBudget(max_turns=args.max_turns, max_runtime_seconds=args.max_runtime_seconds,
                                   max_tokens=args.max_tokens, research_mode=args.research_mode),
        max_attempts=args.max_attempts,
        intake_max_attempts=args.intake_max_attempts, search_eda_max_turns=args.search_eda_max_turns, root=root,
    )
    if args.interactive and summary["status"] == "declined":
        print("제안을 거절해 상담을 종료했습니다. 연구는 시작하지 않았습니다.", file=sys.stderr)
    elif args.interactive:
        delivery = summary["stages"]["customer_report"]
        print(f"결과와 권고사항을 확인하세요.\n{args.output_dir / delivery['html']}", file=sys.stderr)
        if "input_template" in delivery:
            print(f"새 데이터 입력 양식\n{args.output_dir / delivery['input_template']}", file=sys.stderr)
    return summary


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        output = execute(args, project_root())
    except (BrokerError, KeyError, ValueError, FileNotFoundError) as error:
        print(f"harness: {error}", file=sys.stderr)
        return 2
    if output is None:
        return 0
    print(output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, indent=2))
    return 0
