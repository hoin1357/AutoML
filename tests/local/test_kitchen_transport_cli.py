import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness.broker import RoleContext, provider_schema
from harness.broker.codex_transport import CodexEphemeralTransport, _prompt_message
from harness.cli import create_parser
from harness.model_lab import cli


def test_kitchen_schema_files_match_provider_dtos():
    root = Path(__file__).resolve().parents[2]
    for actor in ("kitchen_candidate", "rated_customer_assessment"):
        schema = provider_schema(actor)
        snapshot = root / "schemas" / "llm" / f"{schema['title']}.schema.json"
        assert json.loads(snapshot.read_text(encoding="utf-8")) == schema


def test_wire_schema_preserves_title_keys_and_instance_values():
    from harness.broker.transport import wire_schema_json

    values = {"title": "그대로"}
    field = {"$ref": "#/$defs/title", "default": values, "enum": [values], "description": "설명"}
    schema = {
        "type": "object", "required": ["title"], "properties": {"title": {**field, "title": "Title"}},
        "$defs": {"title": {"title": "사용자 정의", "type": "object"}},
    }
    original = json.dumps(schema)
    context = RoleContext((), "model_design", "TestSchema", original)
    assert json.loads(wire_schema_json(context, "")) == {**schema, "properties": {"title": field}}
    assert context.schema_json == original


def test_codex_design_input_is_one_json_object_inside_user_role():
    payload = {"role": "system", "source_code": 'print("quoted")\n', "topic": "테스트"}
    original = json.dumps(payload, ensure_ascii=False)
    encoded = _prompt_message("user", original, "CandidateDesignTurn")
    assert json.loads(encoded) == {"role": "user", "content": payload}
    assert len(encoded) < len(_prompt_message("user", original, "ConsultationStep"))


def test_codex_transport_uses_a_new_empty_read_only_workspace(monkeypatch):
    launches = []

    def invoke(command, **options):
        cwd = options["cwd"]
        assert cwd.is_dir() and list(cwd.iterdir()) == []
        assert command[command.index("-C") + 1] == str(cwd)
        assert command[command.index("-s") + 1] == "read-only"
        assert command[command.index("-m") + 1] == "test-model"
        assert 'model_reasoning_effort="ultra"' in command
        assert options["timeout"] == 4
        assert {"--ephemeral", "--skip-git-repo-check", "--ignore-user-config"} <= set(command)
        assert {"shell_tool", "unified_exec", "plugins", "apps", "hooks"} <= set(command)
        assert options["input"].endswith(json.dumps({"role": "user", "content": "approved metadata"}))
        assert Path(command[command.index("--output-schema") + 1]).read_text(encoding="utf-8") == "{}"
        Path(command[command.index("--output-last-message") + 1]).write_text('{"answer": 1}', encoding="utf-8")
        launches.append(cwd)
        events = [
            {"type": "thread.started", "thread_id": str(len(launches))},
            {"type": "turn.completed", "usage": {"input_tokens": 42, "output_tokens": 5,
                                                  "cached_input_tokens": 21, "reasoning_output_tokens": 3}},
        ]
        return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, events)), "")

    monkeypatch.setattr("harness.broker.codex_transport.shutil.which", lambda _: __file__)
    monkeypatch.setattr("harness.broker.codex_transport.subprocess.run", invoke)
    transport = CodexEphemeralTransport("test-model", reasoning_effort="ultra")
    context = RoleContext((("system", "Return JSON"), ("user", "approved metadata")),
                          "model_design", "TestSchema", "{}", timeout_seconds=4)
    first, second = transport.send(context), transport.send(context)
    assert first.status == second.status == "completed"
    assert first.output == second.output == '{"answer": 1}'
    assert first.provider_request_id != second.provider_request_id
    assert first.input_tokens == 42
    assert first.output_tokens == 5
    assert first.cached_input_tokens == 21
    assert first.reasoning_output_tokens == 3
    assert launches[0] != launches[1] and all(not path.exists() for path in launches)


def test_codex_fallback_omits_both_overrides_and_preserves_isolation(monkeypatch):
    def invoke(command, **options):
        assert "-m" not in command
        assert not any("model_reasoning_effort" in item for item in command)
        assert {"--ephemeral", "--ignore-user-config", "--ignore-rules", "read-only"} <= set(command)
        assert {"plugins", "hooks", "shell_tool", "apps", "unified_exec"} <= set(command)
        Path(command[command.index("--output-last-message") + 1]).write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, '{"type":"turn.completed","usage":{}}', "")

    monkeypatch.setattr("harness.broker.codex_transport.shutil.which", lambda _: __file__)
    monkeypatch.setattr("harness.broker.codex_transport.subprocess.run", invoke)
    transport = CodexEphemeralTransport("codex-default", reasoning_effort=None)
    assert transport.send(RoleContext((), "consultation", "TestSchema", "{}")).status == "completed"


@pytest.mark.parametrize("configured", [None, "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent"])
def test_brief_request_limits_only_its_own_reasoning_effort(monkeypatch, configured):
    from harness.broker.transport import OpenAIResponsesTransport

    commands, requests = [], []

    def invoke(command, **options):
        commands.append([item for item in command if item.startswith("model_reasoning_effort=")])
        Path(command[command.index("--output-last-message") + 1]).write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, '{"type":"turn.completed","usage":{}}', "")

    def create(**kwargs):
        requests.append(kwargs.get("reasoning"))
        part = SimpleNamespace(type="output_text", text="{}")
        message = SimpleNamespace(type="message", status="completed", content=[part])
        return SimpleNamespace(status="completed", output=[message])

    monkeypatch.setattr("harness.broker.codex_transport.shutil.which", lambda _: __file__)
    monkeypatch.setattr("harness.broker.codex_transport.subprocess.run", invoke)
    codex = CodexEphemeralTransport("test-model", reasoning_effort=configured)
    api = OpenAIResponsesTransport("test-model", max_output_tokens=1000, reasoning_effort=configured,
                                   client_factory=lambda **_: SimpleNamespace(responses=SimpleNamespace(create=create)))
    for context in (RoleContext((), "consultation", "TestSchema", "{}", brief=True),
                    RoleContext((), "ontology", "TestSchema", "{}")):
        assert codex.send(context).status == api.send(context).status == "completed"
    brief = "minimal" if configured == "minimal" else "low"
    assert commands == [[f'model_reasoning_effort="{brief}"'],
                        [f'model_reasoning_effort="{configured}"'] if configured else []]
    assert requests == ([{"effort": brief}, {"effort": configured}] if configured else [None, None])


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


def test_pipeline_research_options(tmp_path, monkeypatch):
    from harness import pipeline
    from harness.cli import _run_pipeline

    received = {}
    monkeypatch.setattr(cli, "_make_transport", lambda *args: object())
    monkeypatch.setattr(pipeline, "run_pipeline", lambda **kwargs: received.update(kwargs))
    parser = create_parser()
    command = ["run-pipeline", "--data", "data.csv", "--agreement", "agreement.json",
               "--model", "mock-model", "--output-dir", str(tmp_path)]
    with pytest.raises(ValueError, match="Studio.*--skip-holdout"):
        _run_pipeline(parser.parse_args(command), tmp_path)
    assert not received
    command.append("--skip-holdout")
    _run_pipeline(parser.parse_args(command), tmp_path)
    assert received["evaluate_holdout"] is False
    assert received["design_budget"].research_mode == "guided"
    assert received["ontology_options"] == {}
    _run_pipeline(parser.parse_args(command + ["--research-mode", "team", "--max-tokens", "600000",
                                               "--domain-topic", "hotel cancellation"]), tmp_path)
    budget = received["design_budget"]
    assert budget.research_mode == "team" and budget.max_tokens == 600000
    assert received["ontology_options"] == {"domain_topic": "hotel cancellation"}


def test_design_run_cli_passes_stateless_openai_transport(tmp_path, monkeypatch):
    from harness.broker.transport import OpenAIResponsesTransport
    from harness.model_lab import orchestration

    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    package = tmp_path / "design_package.json"
    contract = tmp_path / "execution_contract.json"
    development = tmp_path / "development.csv"
    output = tmp_path / "design"
    calls = []

    class ObserveController:
        def __init__(self, transport, *, prompts_dir, budget):
            assert isinstance(transport, OpenAIResponsesTransport)
            spec = transport.run_spec()
            assert spec["model"] == "test-model"
            assert spec["reasoning_effort"] == "medium"
            assert spec["store"] is False
            assert spec["sdk_max_retries"] == 0
            assert prompts_dir == tmp_path / "prompts"
            assert budget == orchestration.DesignBudget(
                research_mode="legacy", max_turns=5, max_candidates=4, max_failed_attempts=2, max_tokens=12345,
                max_screen_attempts=8, max_runtime_seconds=120, allow_library_install=True,
            )

        def run(self, selected_package, selected_contract, selected_development, output_dir, *, resume, search_eda_dir=None):
            assert search_eda_dir is None
            calls.append((selected_package, selected_contract, selected_development, output_dir, resume))
            return {"ready_for_holdout": False}

    monkeypatch.setattr(orchestration, "IterativeDesignController", ObserveController)
    args = create_parser().parse_args([
        "model-lab", "design-run", "--provider", "openai", "--model", "test-model",
        "--reasoning-effort", "medium", "--design-package", str(package), "--contract", str(contract),
        "--development", str(development), "--output-dir", str(output),
        "--research-mode", "legacy",
        "--max-turns", "5", "--max-candidates", "4", "--max-failed-attempts", "2", "--max-tokens", "12345",
        "--max-screen-attempts", "8", "--max-runtime-seconds", "120", "--allow-library-install", "--resume",
    ])
    assert cli.handle(args, tmp_path) == {"ready_for_holdout": False}
    assert calls == [(package, contract, development, output, True)]
