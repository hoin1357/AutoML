import json
import subprocess
from pathlib import Path

from harness.broker import RoleContext, provider_schema
from harness.broker.codex_transport import CodexEphemeralTransport
from harness.cli import create_parser
from harness.model_lab import cli


def test_kitchen_schema_files_match_provider_dtos():
    root = Path(__file__).resolve().parents[2]
    for actor in ("kitchen_candidate", "rated_customer_assessment"):
        schema = provider_schema(actor)
        snapshot = root / "schemas" / "llm" / f"{schema['title']}.schema.json"
        assert json.loads(snapshot.read_text(encoding="utf-8")) == schema


def test_codex_transport_uses_a_new_empty_read_only_workspace(monkeypatch):
    launches = []

    def invoke(command, **options):
        cwd = options["cwd"]
        assert cwd.is_dir() and list(cwd.iterdir()) == []
        assert command[command.index("-C") + 1] == str(cwd)
        assert command[command.index("-s") + 1] == "read-only"
        assert command[command.index("-m") + 1] == "test-model"
        assert 'model_reasoning_effort="ultra"' in command
        assert {"--ephemeral", "--skip-git-repo-check", "--ignore-user-config"} <= set(command)
        assert {"shell_tool", "unified_exec", "plugins", "apps", "hooks"} <= set(command)
        assert options["input"].endswith(json.dumps({"role": "user", "content": "approved metadata"}))
        assert Path(command[command.index("--output-schema") + 1]).read_text(encoding="utf-8") == "{}"
        Path(command[command.index("--output-last-message") + 1]).write_text('{"answer": 1}', encoding="utf-8")
        launches.append(cwd)
        events = [
            {"type": "thread.started", "thread_id": str(len(launches))},
            {"type": "turn.completed", "usage": {"input_tokens": 42, "output_tokens": 5}},
        ]
        return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, events)), "")

    monkeypatch.setattr("harness.broker.codex_transport.shutil.which", lambda _: __file__)
    monkeypatch.setattr("harness.broker.codex_transport.subprocess.run", invoke)
    transport = CodexEphemeralTransport("test-model", reasoning_effort="ultra")
    context = RoleContext((("system", "Return JSON"), ("user", "approved metadata")),
                          "model_design", "TestSchema", "{}")
    first, second = transport.send(context), transport.send(context)
    assert first.status == second.status == "completed"
    assert first.output == second.output == '{"answer": 1}'
    assert first.provider_request_id != second.provider_request_id
    assert first.input_tokens == 42
    assert first.output_tokens == 5
    assert launches[0] != launches[1] and all(not path.exists() for path in launches)


def test_cli_builds_real_responses_transport_without_network(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    args = create_parser().parse_args([
        "model-lab", "customer-assess", "--provider", "openai", "--model", "test-model",
        "--reasoning-effort", "medium", "--customer-card", "card.json",
        "--transcript", "transcript.json", "--customer-report", "report.json",
    ])
    spec = cli._make_transport(args, tmp_path).run_spec()
    assert spec["provider"] == "openai_responses"
    assert spec["reasoning_effort"] == "medium"
    assert spec["store"] is False


def test_orchestrate_cli_passes_stateless_openai_transport(tmp_path, monkeypatch):
    from harness.broker.transport import OpenAIResponsesTransport
    from harness.model_lab import production_orchestrator

    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    documents = {
        "data-profile": {"tables": []}, "ontology": {"service_id": "synthetic"},
        "design-agreement": {"action": "Review daily workload"},
    }
    metadata_args = []
    for option, document in documents.items():
        path = tmp_path / f"{option}.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        metadata_args.extend([f"--{option}", str(path)])

    recipe = tmp_path / "recipe.json"
    development = tmp_path / "development.csv"
    output = tmp_path / "production"
    calls = []

    class ObserveOrchestrator:
        def __init__(self, transport, *, prompts_dir, max_repair_rounds, max_wildcard_calls, retry_runtime_errors,
                     max_total_design_calls):
            assert isinstance(transport, OpenAIResponsesTransport)
            spec = transport.run_spec()
            assert spec["model"] == "test-model"
            assert spec["reasoning_effort"] == "medium"
            assert spec["store"] is False
            assert spec["sdk_max_retries"] == 0
            assert max_repair_rounds == 5
            assert max_wildcard_calls == 1
            assert retry_runtime_errors is True
            assert max_total_design_calls == 4

        def run(self, selected_recipe, selected_development, output_dir, **metadata):
            calls.append((selected_recipe, selected_development, output_dir, metadata))
            return {"ready_for_holdout": False}

    monkeypatch.setattr(production_orchestrator, "ProductionOrchestrator", ObserveOrchestrator)
    args = create_parser().parse_args([
        "model-lab", "orchestrate", "--provider", "openai", "--model", "test-model",
        "--reasoning-effort", "medium", "--recipe", str(recipe), "--development", str(development),
        "--output-dir", str(output), "--max-repair-rounds", "5", "--max-wildcard-calls", "1",
        "--retry-runtime-errors", "--max-total-design-calls", "4", *metadata_args,
    ])
    assert cli.handle(args, tmp_path) == {"ready_for_holdout": False}
    assert calls == [(recipe, development, output, {
        "data_profile": documents["data-profile"], "service_ontology": documents["ontology"],
        "design_agreement": documents["design-agreement"],
    })]
