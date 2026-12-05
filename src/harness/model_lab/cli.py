"""JSON entry points for an operator or an LLM tool host."""

from pathlib import Path


def _candidate_arguments(command):
    for name in ("candidate", "recipe", "development"):
        command.add_argument(f"--{name}", type=Path, required=True)
    command.add_argument("--candidate-id", help="Candidate ID in the search journal (defaults to the code SHA-256)")
    command.add_argument("--parent-id", help="Parent candidate ID in the search journal")
    command.add_argument("--hypothesis", help="Hypothesis tested by this candidate")
    command.add_argument("--family-id", help="General model family ID")


def _transport_arguments(command):
    command.add_argument("--provider", choices=("openai", "codex-cli"), default="openai")
    command.add_argument("--model", required=True)
    command.add_argument("--reasoning-effort")
    command.add_argument("--timeout-seconds", type=float, default=300)
    command.add_argument("--max-output-tokens", type=int, default=16000)
    command.add_argument("--codex-executable", default="codex")


def add_parser(commands):
    lab = commands.add_parser("model-lab", help="Prepare service ontologies, data and model comparisons")
    actions = lab.add_subparsers(dest="action", required=True)
    actions.add_parser("schema")
    design_splits = actions.add_parser("design-splits", help="Design independent validation splits before Model Design")
    _transport_arguments(design_splits)
    for name in ("design-package", "base-config", "data", "output"):
        design_splits.add_argument(f"--{name}", type=Path, required=True)
    design_splits.add_argument("--max-attempts", type=int, default=3)
    design_run = actions.add_parser("design-run", help="Iterate candidate designs and confirm one Search winner")
    _transport_arguments(design_run)
    for name in ("design-package", "contract", "development", "output-dir"):
        design_run.add_argument(f"--{name}", type=Path, required=True)
    from .orchestration import DesignBudget

    defaults = DesignBudget()
    for name in ("max_turns", "max_candidates", "max_failed_attempts", "max_screen_attempts", "max_runtime_seconds"):
        design_run.add_argument("--" + name.replace("_", "-"),
                                type=float if name == "max_runtime_seconds" else int,
                                default=getattr(defaults, name))
    design_run.add_argument("--allow-library-install", action="store_true")
    design_run.add_argument("--resume", action="store_true")
    build_contract = actions.add_parser("build-contract", help="Compile an agreed ontology into an execution contract and referee recipe")
    for name in ("ontology", "agreement", "config", "output"):
        build_contract.add_argument(f"--{name}", type=Path, required=True)
    raw = actions.add_parser("raw-profile", help="Inspect source CSV structure without running a model")
    raw.add_argument("--sources", type=Path, required=True)
    raw.add_argument("--development-missing-rates", action="store_true",
                     help="Include null fractions and structural profiles for supplied development-only sources")
    summary = actions.add_parser("consultation-summary", help="Project source metadata for feasibility consultation")
    summary.add_argument("--profile", type=Path, required=True)
    summary.add_argument("--table", action="append", help="Include this source table (repeatable)")
    summary.add_argument("--source-metadata", type=Path, help="Published file or workbook metadata for date coverage")
    recipe_context = actions.add_parser("onboard-context", help="Prepare a raw source mapping task for an LLM")
    recipe_context.add_argument("--profile", type=Path, required=True)
    recipe_context.add_argument("--brief", required=True)
    recipe_context.add_argument("--policy", type=Path)
    recipe_check = actions.add_parser("validate-recipe", help="Validate an LLM source mapping proposal")
    recipe_check.add_argument("--context", type=Path, required=True)
    recipe_check.add_argument("--recipe", type=Path, required=True)
    onboard = actions.add_parser("onboard", help="Make an ontology and split numeric inputs from source tables")
    for name in ("sources", "recipe", "output"):
        onboard.add_argument(f"--{name}", type=Path, required=True)
    onboard.add_argument("--context", type=Path, help="Bind an LLM recipe to the original source profile and policy")
    onboard.add_argument("--development-preregistration", type=Path,
                         help="Allow a preregistered retrospective replay on verified development sources only")
    profile = actions.add_parser("profile", help="Validate and summarize development data without fitting")
    for name in ("spec", "development"):
        profile.add_argument(f"--{name}", type=Path, required=True)
    folds = actions.add_parser("folds", help="Draft chronological folds from a JSON list of origin dates")
    folds.add_argument("--origins", type=Path, required=True)
    folds.add_argument("--n-splits", type=int, default=3)
    folds.add_argument("--test-size", type=int, required=True)
    folds.add_argument("--embargo-days", type=int, default=0)
    context = actions.add_parser("context", help="Build an ontology-only context for a model-planning LLM")
    context.add_argument("--ontology", type=Path, required=True)
    context.add_argument("--brief", required=True)
    context.add_argument("--task", choices=("regression", "binary", "ranking"))
    context.add_argument("--task-id")
    context.add_argument("--profile", type=Path)
    proposal = actions.add_parser("propose", help="Request a structured proposal with the configured LLM")
    proposal.add_argument("--context", type=Path, required=True)
    proposal.add_argument("--model", required=True)
    apply = actions.add_parser("apply", help="Apply a proposal inside an already approved plan")
    for name in ("spec", "context", "proposal", "ontology"):
        apply.add_argument(f"--{name}", type=Path, required=True)
    apply.add_argument("--inventory", type=Path)
    for command in (recipe_context, recipe_check, onboard, context, proposal, apply):
        command.add_argument("--agreement", type=Path,
                             help="Server evidence JSON with handoff, consultation_receipt, transcript, source_profile and source_register")
    for command in (context, proposal, apply):
        command.add_argument("--agreement-recipe", type=Path, help="Accepted-design source mapping")
    design = actions.add_parser("validate-design", help="Check a consultation-bound design without reading observations or running a model")
    for name in ("handoff", "consultation-receipt", "transcript", "source-profile", "source-register", "recipe",
                 "ontology", "proposal", "broker-proposal"):
        design.add_argument(f"--{name}", type=Path, required=True)
    design.add_argument("--spec", type=Path, help="Independently supplied final LabSpec to verify")
    referee_run = actions.add_parser("referee-run", help="Evaluate a sandboxed pipeline on development folds")
    _candidate_arguments(referee_run)
    referee_run.add_argument("--output-dir", "--output", type=Path, required=True)
    referee_run.add_argument("--search-only", action="store_true", help="Run all Search folds and omit Hidden Confirmation")
    referee_screen = actions.add_parser("referee-screen", help="Score one Search fold with a single sandboxed fit")
    _candidate_arguments(referee_screen)
    referee_screen.add_argument("--fold-id", help="Search fold ID (defaults to the first chronological Search fold)")
    referee_screen.add_argument("--journal-dir", type=Path, help="Optional directory for the Search journal")
    referee_evaluate = actions.add_parser("referee-evaluate", help="Freeze a passing run and score its sealed holdout once")
    referee_evaluate.add_argument("--run-dir", type=Path, required=True)
    referee_evaluate.add_argument("--holdout", type=Path, required=True)
    referee_evaluate.add_argument("--approve-rule", action="store_true", help="Authorize official scoring of a deploy_rule decision")
    referee_feedback = actions.add_parser("referee-feedback", help="Build feedback from search folds only")
    referee_feedback.add_argument("--run-dir", type=Path, required=True)
    monitor = actions.add_parser("monitor-champion", help="Score a frozen champion on newly settled wave actuals")
    monitor.add_argument("--run-dir", type=Path, required=True)
    monitor.add_argument("--actuals", type=Path, required=True)
    monitor.add_argument("--history-actuals", type=Path)
    monitor.add_argument("--warning-ratio", type=float, default=1.20)
    monitor.add_argument("--degraded-ratio", type=float, default=1.50)
    orchestrate = actions.add_parser("orchestrate", help="Benchmark, repair, blend and confirm one production model")
    _transport_arguments(orchestrate)
    for name in ("recipe", "development", "output-dir", "data-profile", "ontology", "design-agreement"):
        orchestrate.add_argument(f"--{name}", type=Path, required=True)
    orchestrate.add_argument("--max-repair-rounds", type=int, choices=range(6), default=2)
    orchestrate.add_argument("--max-total-design-calls", type=int,
                             help="Cap all design calls, including wildcard calls and technical retries")
    orchestrate.add_argument("--retry-runtime-errors", action="store_true",
                             help="Allow one extra Stage 3 design call to retry a runtime crash")
    orchestrate.add_argument("--max-wildcard-calls", type=int, choices=(1, 2), default=2)
    assess = actions.add_parser("customer-assess", help="Assess a customer-facing delivery in a fresh LLM request")
    _transport_arguments(assess)
    for name in ("customer-card", "transcript", "customer-report"):
        assess.add_argument(f"--{name}", type=Path, required=True)


def handle(args, root):
    action = args.action
    if action == "design-splits":
        import json

        from harness._artifact_io import read_json
        from .design_package import load_design_package
        from .split_designer import design_splits_with_llm

        output = args.output.resolve()
        names = ("split_plan", "execution_contract", "recipe")
        if any((output / f"{name}.json").exists() for name in names):
            raise ValueError("design-splits output artifacts already exist.")
        result = design_splits_with_llm(
            _make_transport(args, root), package=load_design_package(args.design_package),
            data_path=args.data, base_config=read_json(args.base_config), prompts_dir=root / "prompts",
            max_attempts=args.max_attempts,
        )
        contract = result["contract"]
        documents = (result["plan"], contract.model_dump(mode="json"), result["recipe"])
        output.mkdir(parents=True, exist_ok=True)
        for name, document in zip(names, documents):
            (output / f"{name}.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"status": "designed", "attempts": result["attempts"], "contract_id": contract.contract_id,
                "split_mode": contract.split_mode, "screen_fold_ids": contract.screen_fold_ids,
                "files": {name: str(output / f"{name}.json") for name in names}}
    if action == "design-run":
        from .orchestration import DesignBudget, IterativeDesignController

        budget = DesignBudget(max_turns=args.max_turns, max_candidates=args.max_candidates,
                              max_failed_attempts=args.max_failed_attempts, max_screen_attempts=args.max_screen_attempts,
                              max_runtime_seconds=args.max_runtime_seconds,
                              allow_library_install=args.allow_library_install)
        return IterativeDesignController(_make_transport(args, root), prompts_dir=root / "prompts", budget=budget).run(
            args.design_package, args.contract, args.development, args.output_dir, resume=args.resume,
        )
    if action == "build-contract":
        import json

        from harness._artifact_io import read_json
        from .design_package import (
            build_design_package, build_execution_contract, execution_contract_to_referee_recipe, save_design_package,
        )

        package = build_design_package(ontology=args.ontology, design_agreement=args.agreement)
        contract = build_execution_contract(package, read_json(args.config))
        recipe = execution_contract_to_referee_recipe(contract)
        output = args.output.resolve()
        # Validate every artifact before writing; never replace an existing contract.
        if any((output / f"{name}.json").exists() for name in ("design_package", "execution_contract", "recipe")):
            raise ValueError("build-contract output artifacts already exist.")
        output.mkdir(parents=True, exist_ok=True)
        save_design_package(package, output / "design_package.json")
        (output / "execution_contract.json").write_text(contract.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (output / "recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"status": "built", "contract_id": contract.contract_id, "task": contract.task,
                "feature_cols": contract.feature_cols, "final_fit_scope": contract.final_fit_scope,
                "package_sha256": contract.package_sha256,
                "files": {name: str(output / f"{name}.json")
                          for name in ("design_package", "execution_contract", "recipe")}}
    if action == "monitor-champion":
        from .champion_challenger import monitor_champion_on_wave

        return monitor_champion_on_wave(
            args.run_dir, args.actuals, history_actuals=args.history_actuals,
            warning_ratio=args.warning_ratio, degraded_ratio=args.degraded_ratio,
        )
    if action == "customer-assess":
        return _customer_assess(args, root)
    if action == "orchestrate":
        from ._kitchen_sandbox import SandboxError
        from .production_orchestrator import ProductionOrchestrator
        from harness._artifact_io import read_json as _json

        orchestrator = ProductionOrchestrator(
            _make_transport(args, root), prompts_dir=root / "prompts", max_repair_rounds=args.max_repair_rounds,
            max_wildcard_calls=args.max_wildcard_calls, retry_runtime_errors=args.retry_runtime_errors,
            max_total_design_calls=args.max_total_design_calls,
        )
        try:
            return orchestrator.run(
                args.recipe, args.development, args.output_dir, data_profile=_json(args.data_profile),
                service_ontology=_json(args.ontology), design_agreement=_json(args.design_agreement),
            )
        except (SandboxError, FileExistsError) as exc:
            raise ValueError(str(exc)) from None
    if action in {"referee-run", "referee-screen", "referee-evaluate", "referee-feedback"}:
        import json

        from . import referee
        from .kitchen import KitchenExecutionError

        try:
            if action == "referee-screen":
                return referee.quick_screen_candidate(
                    args.candidate, args.recipe, args.development,
                    fold_id=args.fold_id, journal_dir=args.journal_dir, candidate_id=args.candidate_id,
                    parent_id=args.parent_id, hypothesis=args.hypothesis,
                    family_id=args.family_id,
                )
            if action == "referee-run":
                report = referee.run_development(
                    args.candidate, args.recipe, args.development, args.output_dir,
                    evaluate_confirmation=not getattr(args, "search_only", False),
                    candidate_id=getattr(args, "candidate_id", None),
                    parent_id=getattr(args, "parent_id", None),
                    hypothesis=getattr(args, "hypothesis", None),
                    family_id=getattr(args, "family_id", None),
                )
                if "confirmation" in report:
                    # Final-fit reproducibility can depend on locked rows.
                    private_fields = {"confirmation", "leakage_checks", "reproducibility"}
                    public = {key: value for key, value in report.items() if key not in private_fields}
                    public["leakage_checks"] = report["leakage_check"]
                    return public
                return report
            if action == "referee-evaluate":
                return referee.freeze_and_evaluate_holdout(args.run_dir, args.holdout, approve_rule=args.approve_rule)
            return referee.build_referee_feedback(args.run_dir, search_only=True)
        except (KitchenExecutionError, ValueError) as exc:
            context = getattr(exc, "failure_context", None)
            if context:
                fields = ("phase", "fold_id", "calibration_fold_id", "calibration_split", "worker_mode", "elapsed_seconds")
                details = json.dumps({key: context[key] for key in fields if key in context}, ensure_ascii=False)
                # Kitchen errors have already been sanitized. A host ValueError can include row values.
                message = str(exc) if isinstance(exc, KitchenExecutionError) else "Referee evaluation failed (ValueError)."
                raise ValueError(f"{message} {details}") from None
            if isinstance(exc, KitchenExecutionError):
                raise ValueError(str(exc)) from None
            raise

    from harness._artifact_io import read_json as _json, read_artifact_bytes as _file

    agreement = None
    if getattr(args, "agreement", None):
        from .design_agreement import prepare_design_agreement

        agreement = prepare_design_agreement(**_json(args.agreement))
    agreement_recipe = _json(args.agreement_recipe) if getattr(args, "agreement_recipe", None) else None
    if action == "validate-design":
        from .design_agreement import prepare_design_agreement, validate_design_package

        bound = prepare_design_agreement(_json(args.handoff), consultation_receipt=_json(args.consultation_receipt),
                                         transcript=_json(args.transcript), source_profile=_json(args.source_profile),
                                         source_register=_json(args.source_register))
        return validate_design_package(bound, recipe=_json(args.recipe), ontology=_json(args.ontology),
                                       proposal=_json(args.proposal), broker_proposal=_json(args.broker_proposal),
                                       spec=_json(args.spec) if args.spec else None)
    if action == "consultation-summary":
        from harness.broker import build_data_capability_summary

        metadata = _json(args.source_metadata) if args.source_metadata else None
        return build_data_capability_summary(_json(args.profile), table_ids=args.table, source_metadata=metadata)
    if action == "schema":
        from .model_design import schemas
        from .onboard import OnboardRecipe

        return {**schemas(), "onboard_recipe_schema": OnboardRecipe.model_json_schema()}
    if action in {"raw-profile", "onboard"}:
        from .onboard import inspect_sources, onboard

        paths = _json(args.sources)
        if not isinstance(paths, dict) or not paths or not all(isinstance(item, str) and item for item in paths.values()):
            raise ValueError("Provide a source table to CSV path JSON object.")
        sources = {key: (args.sources.parent / value).resolve() for key, value in paths.items()}
        if action == "raw-profile":
            return inspect_sources(sources, include_missing_rates=args.development_missing_rates)
        recipe = _json(args.recipe)
        if args.context is None:
            if agreement is not None or args.development_preregistration is not None:
                raise ValueError("A bound design needs its checked onboarding context before materialization.")
            return onboard(sources, recipe, args.output.resolve())
        from .onboard_agent import validate_recipe_with_sources

        registration_bytes = (None if args.development_preregistration is None
                              else _file(args.development_preregistration, limit=70_000_000))
        if registration_bytes is None:
            recipe, source_hashes = validate_recipe_with_sources(_json(args.context), recipe, agreement=agreement)
            return onboard(sources, recipe, args.output.resolve(), expected_source_hashes=source_hashes)
        import json

        registration = json.loads(registration_bytes)
        recipe, source_hashes = validate_recipe_with_sources(_json(args.context), recipe, agreement=agreement,
                                                           development_preregistration=registration)
        conditions = ({key: table.review_conditions for key, table in agreement.register.tables.items()
                       if table.review_conditions and not recipe["sources"][key]["inventory_only"]} if agreement else None)
        return onboard(sources, recipe, args.output.resolve(), expected_source_hashes=source_hashes,
                       development_preregistration=registration_bytes, review_conditions=conditions)
    if action in {"onboard-context", "validate-recipe"}:
        from .onboard_agent import build_onboard_context, validate_recipe

        if action == "onboard-context":
            policy = None if args.policy is None else _json(args.policy)
            return build_onboard_context(_json(args.profile), brief=args.brief, locked_policy=policy, agreement=agreement)
        return validate_recipe(_json(args.context), _json(args.recipe), agreement=agreement)
    if action == "profile":
        from .profile import describe_development

        return describe_development(_file(args.development, limit=70_000_000), _json(args.spec))
    if action == "folds":
        from .folds import draft_folds

        return draft_folds(_json(args.origins), n_splits=args.n_splits, test_size=args.test_size,
                           embargo_days=args.embargo_days)
    if action in {"context", "propose", "apply"}:
        from .model_design import apply_proposal, build_context, propose

        if action == "context":
            profile = None if args.profile is None else _json(args.profile)
            if isinstance(profile, dict) and profile.get("schema_version") == "model-lab-development-profile.v1":
                profile = profile["development_profile"]
            ontology = _json(args.ontology)
            return build_context(ontology, brief=args.brief, task=args.task, task_id=args.task_id,
                                 observed_profile=profile, agreement=agreement, recipe=agreement_recipe)
        context = _json(args.context)
        if action == "propose":
            return propose(context, model=args.model, root=root, agreement=agreement, recipe=agreement_recipe)
        inventory = None if args.inventory is None else _json(args.inventory)
        updated = apply_proposal(_json(args.spec), context, _json(args.proposal),
                                 ontology=_json(args.ontology), observed_inventory=inventory,
                                 agreement=agreement, recipe=agreement_recipe)
        if agreement is not None:
            return {"validation_scope": "metadata_only", "execution_ready": False,
                    "decision_binding": agreement.marker(), "spec": updated.model_dump(mode="json")}
        return updated.model_dump(mode="json")


def _make_transport(args, root):
    if args.provider == "openai":
        from harness.broker.transport import OpenAIResponsesTransport
        from harness.setup import openai_key

        return OpenAIResponsesTransport(
            args.model, api_key=openai_key(root), timeout_seconds=args.timeout_seconds,
            max_output_tokens=args.max_output_tokens, reasoning_effort=args.reasoning_effort,
        )
    from harness.broker.codex_transport import CodexCLITransport

    return CodexCLITransport(
        args.model, executable=args.codex_executable, timeout_seconds=args.timeout_seconds,
        reasoning_effort=args.reasoning_effort or "medium",
    )


def _customer_assess(args, root):
    from dataclasses import replace

    from harness.broker import ContextBuilder, PromptRelease, RoleArtifact, RoleScope, provider_schema
    from harness.broker.dto import RatedCustomerAssessment
    from harness.broker.release import canonical_json

    from harness._artifact_io import read_json as _json

    card, transcript, report = (_json(path) for path in (args.customer_card, args.transcript, args.customer_report))
    if isinstance(transcript, list):
        transcript = {"turns": transcript}
    actor = "customer_assessment"
    scope = RoleScope(card.get("case_id", "delivery"), card.get("episode_id", "assessment"), actor, "REPORTED")
    artifacts = tuple(
        RoleArtifact.freeze(kind, kind, scope.case_id, scope.episode_id, frozenset({actor}), data)
        for kind, data in (("customer_card", card), ("transcript", transcript), ("customer_report", report))
    )
    context = ContextBuilder(PromptRelease.load(root / "prompts")).build(scope, artifacts)
    system, visible = context.messages
    instruction = (
        "\n\nStay in the original customer's role. Rate this delivery from 0 to 10 based on what you "
        "could do with it in the original workflow, and give acceptance, a comment and priority fixes "
        "in the customer's own words. Separate direct evidence from operational assumptions. "
        "Use only the supplied card, dialogue and customer-facing report."
    )
    context = replace(
        context, messages=((system[0], system[1] + instruction), visible),
        schema_name=RatedCustomerAssessment.__name__,
        schema_json=canonical_json(provider_schema("rated_customer_assessment")),
    )
    transport = _make_transport(args, root)
    result = transport.send(context)
    if result.status != "completed" or not result.output:
        raise ValueError(f"Customer assessment request did not complete ({result.status}).")
    assessment = RatedCustomerAssessment.model_validate_json(result.output)
    return {
        **assessment.model_dump(mode="json"),
        "transport": transport.run_spec(),
        "provider_request_id": result.provider_request_id,
    }
