
import argparse
import json
import sys
from pathlib import Path

from .paths import project_root


def create_parser():
    parser = argparse.ArgumentParser(prog="harness")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")

    setup = commands.add_parser("setup").add_subparsers(dest="action", required=True)
    setup.add_parser("questions").add_argument("--format", choices=("json",), default="json")
    setup.add_parser("openai-check").add_argument("--model", required=True)

    customer_report = commands.add_parser(
        "customer-report",
        help="Render a domain-agnostic customer feedback report to standalone HTML and print-ready PDF",
    )
    source_group = customer_report.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--from-lifecycle", type=Path, help="Living-ontology lifecycle root directory")
    source_group.add_argument("--from-run", type=Path, help="Single-run replay or confirmation directory")
    source_group.add_argument("--input", type=Path, help="CustomerFeedbackReport JSON payload")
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
    enrich = ontology.add_parser("enrich", help="Materialize public data and write the service operator worklist")
    enrich.add_argument("--ontology", type=Path, required=True)
    enrich.add_argument("--output-dir", type=Path, required=True)
    enrich.add_argument("--country")
    enrich.add_argument("--lat", type=float)
    enrich.add_argument("--lon", type=float)
    enrich.add_argument("--date-start")
    enrich.add_argument("--date-end")
    enrich.add_argument("--timezone", help="IANA timezone for weather target dates (default UTC)")
    enrich.add_argument("--weather-provider", choices=("gfs_archive", "open_meteo"),
                        help="Weather archive provider (default open_meteo)")
    enrich.add_argument("--holiday-provider", choices=("us_opm",), help="Official holiday calendar provider")
    enrich.add_argument("--macro-series")
    enrich.add_argument("--publication-lag-days", type=int)
    enrich.add_argument("--design-agreement", type=Path, help="JSON with the customer's explicit source rejections")
    enrich.add_argument("--rejected-sources", nargs="+", action="extend", default=[], metavar="SOURCE")
    enrich.add_argument("--offline", action="store_true", help="Reuse verified local files and skip HTTP")
    enrich.add_argument("--base-csv", type=Path, help="Label-free decision ledger for strict public ASOF attachment")
    enrich.add_argument("--origin-column", default="origin", help="Decision timestamp column in --base-csv")
    enrich.add_argument("--base-entity", help="Base ontology entity when public joins cover multiple entities")
    enrich.add_argument("--base-table-id", default="base", help="Base ledger identifier in the ASOF receipt")
    enrich.add_argument("--require-full-coverage", action="store_true", help="Require a public match for every base row and source")
    enrich.add_argument("--require-public-source", action="append", default=[], metavar="SOURCE",
                        help="Require a verified attached reference ID or connector name (repeatable)")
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
                                      args.origin_column != "origin" or args.base_table_id != "base"):
            raise ValueError("ASOF attachment options require --base-csv.")
        if args.base_csv is not None and not args.base_csv.is_file():
            raise ValueError(f"The ASOF base CSV does not exist: {args.base_csv}")
        ontology = ServiceOntology.model_validate_json(args.ontology.read_bytes())
        agreement = json.loads(args.design_agreement.read_text(encoding="utf-8-sig")) if args.design_agreement else None
        if args.design_agreement and not isinstance(agreement, dict):
            raise ValueError("The design agreement must be a JSON object.")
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

        if args.html is None and args.pdf is None and args.json_out is None:
            raise ValueError("At least one of --html, --pdf, or --json-out must be provided.")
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
            payload, html_path=args.html, pdf_path=args.pdf, json_path=args.json_out, browser_path=args.browser,
        )


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        output = execute(args, project_root())
    except (KeyError, ValueError, FileNotFoundError) as error:
        print(f"harness: {error}", file=sys.stderr)
        return 2
    if output is None:
        return 0
    print(output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, indent=2))
    return 0
