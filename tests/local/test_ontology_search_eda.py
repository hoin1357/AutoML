"""Search EDA tool execution, provenance, and automatic model design handoff."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from harness.broker.transport import ScriptedTransport, TransportFailure, TransportResult
from harness.cli import main
from harness.model_lab import referee
from harness.model_lab.design_package import (
    build_design_package, build_execution_contract, execution_contract_to_referee_recipe, save_design_package,
)
from harness.model_lab.orchestration.workspace import SearchWorkspace, SummaryTooLarge
from harness.service_ontology.catalog import ServiceOntology
from harness.service_ontology.linkml_store import load_linkml_ontology
from harness.service_ontology.search_eda import explore_search, load_search_eda
from test_design_package import agreement, config, ontology


pytestmark = pytest.mark.local_contract
PROMPTS = Path(__file__).resolve().parents[2] / "prompts"


class RecordingTransport(ScriptedTransport):
    def __init__(self, responses):
        super().__init__(responses)
        self.contexts = []

    def send(self, context):
        self.contexts.append(context)
        response = super().send(context)
        if context.role == "model_design" and response.status == "completed":
            payload = json.loads(response.output)
            if isinstance(payload, dict) and payload.get("recommended_bundle_id") == "host-selects":
                leader = json.loads(context.messages[1][1])["exploration_status"]["best_bundle_id"]
                if leader is not None:
                    # The scripted researcher names the candidate, not the app.
                    response = replace(response, output=json.dumps({**payload, "recommended_bundle_id": leader}))
        return response


def turn(action, **fields):
    return {"action": action, "path": None, "start_line": None, "end_line": None,
            "code": None, "observations": [], **fields}


def observation(**overrides):
    return {"observation_id": "search-variation", "topic": "Variation by group",
            "summary": "Search closes with a range of predictor values.",
            "evidence": "The DuckDB count returned 48 Search records.", "kind": "observed",
            "related_properties": ["rows.x"], "evidence_tool_ids": ["tool-03"], **overrides}


@pytest.fixture
def inputs(tmp_path):
    baseline = ontology().model_dump(mode="json")
    baseline["observations"] = [{key: value for key, value in observation(
        observation_id="initial-note", evidence="Initial ledger inventory.", kind="hypothesis",
    ).items() if key != "evidence_tool_ids"}]
    package = build_design_package(ontology=ServiceOntology.model_validate(baseline), design_agreement=agreement())
    contract = build_execution_contract(package, config())
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    frame = pd.DataFrame({"x": range(60), "outcome": range(60), "group": [index // 3 for index in range(60)]})
    search, hidden = referee.static_confirmation_indices(frame, recipe)
    frame.loc[hidden, ["x", "outcome"]] = 918273645
    development = tmp_path / "development.csv"
    frame.to_csv(development, index=False)
    return package, contract, development, tmp_path / "run", len(search)


def test_cli_executes_duckdb_and_design_automatically_reads_observations(inputs, tmp_path, monkeypatch, capsys):
    package, contract, development, output, search_rows = inputs
    package_path = save_design_package(package, tmp_path / "package.json")
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(contract.model_dump_json(), encoding="utf-8")
    model = RecordingTransport([
        turn("list_files"), turn("read_file", path="search_data.csv", start_line=1, end_line=3),
        turn("run_python", code='import duckdb\nprint(duckdb.sql("SELECT count(*), max(x) FROM \'search_data.csv\'").fetchall())'),
        turn("finish", observations=[observation(related_properties=["source.x", "rows.x", "x"])]),
    ])
    design = RecordingTransport([{"action": "stop_and_promote", "execution_contract_id": contract.contract_id,
                                   "hypothesis": "No evaluation", "target_weakness": "No evaluation",
                                   "expected_gain_note": "No evaluation", "reason": "Stop",
                                   "recommended_bundle_id": "host-selects"}])
    resumed = RecordingTransport([])
    transports = iter([model, design, resumed])
    monkeypatch.setattr("harness.model_lab.cli._make_transport", lambda *args: next(transports))
    args = ["--provider", "codex-cli", "--model", "test", "--design-package", str(package_path),
            "--contract", str(contract_path), "--development", str(development), "--output-dir", str(output)]
    assert main(["ontology", "explore-search", *args, "--max-turns", "4"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["search_rows"] == search_rows and result["observations_added"] == 1
    assert result["confirmation_rows_exposed"] == result["holdout_rows_exposed"] == 0
    responses = "\n".join(context.messages[1][1] for context in model.contexts)
    assert "918273645" not in responses and "confirmation_fraction" not in responses
    assert str(development) not in responses
    contexts = [json.loads(context.messages[1][1]) for context in model.contexts]
    source_columns = ("row_id", "x", "late", "unknown", "excluded", "outcome", "published")
    known_properties = sorted([
        *source_columns, "leaky_alias", "rows.leaky_alias",
        *(f"rows.{name}" for name in source_columns),
        *(f"source.{name}" for name in source_columns),
    ])
    assert [context["known_ontology_properties"] for context in contexts] == [known_properties] * 4
    assert [context["existing_observation_ids"] for context in contexts] == [["initial-note"]] * 4
    assert [context["eligible_evidence_tool_ids"] for context in contexts] == [
        [], [], ["tool-02"], ["tool-02", "tool-03"],
    ]
    assert [context["remaining_turns"] for context in contexts] == [4, 3, 2, 1]
    assert [context["finish_soon"] for context in contexts] == [False, False, True, True]
    assert [context["must_finish_now"] for context in contexts] == [False, False, False, True]
    receipt = json.loads(Path(result["receipt"]).read_text(encoding="utf-8"))
    assert receipt["tools"][2]["result"]["search_rows_consumed"]
    assert str(search_rows) in receipt["tools"][2]["result"]["stdout"]
    assert main(["model-lab", "design-run", *args, "--max-turns", "1"]) == 0
    context = json.loads(design.contexts[0].messages[1][1])
    catalog = load_linkml_ontology(output / "search_workspace" / "ontology.yaml")
    assert [item.observation_id for item in catalog.observations] == ["initial-note", "search-variation"]
    assert catalog.observations[-1].related_properties == ["source.x", "rows.x", "x"]
    assert load_search_eda(output, package, contract, hashlib.sha256(development.read_bytes()).hexdigest()) == catalog
    assert context["ontology"]["observations"] == [
        item.model_dump(include={"kind", "summary", "evidence"}) for item in catalog.observations]
    assert context["ontology"]["observations"][-1]["evidence"].startswith("Search EDA (tool-03).")
    assert json.loads(package_path.read_bytes()) == package.model_dump(mode="json")
    assert json.loads(contract_path.read_bytes()) == contract.model_dump(mode="json")
    assert main(["model-lab", "design-run", *args, "--max-turns", "1", "--resume"]) == 0
    assert not resumed.contexts


def test_observation_retry_feedback_identifies_the_violated_constraint(inputs):
    package, contract, development, output, _ = inputs
    duplicate_id = "repeated-draft-id"
    unknown_property = "rows.unrecognized-draft-value"
    unknown_tool = "unrecognized-draft-tool"
    valid = observation(evidence_tool_ids=["tool-02"], kind="hypothesis")
    duplicate = {**valid, "observation_id": duplicate_id}
    model = RecordingTransport([
        turn("list_files"),
        turn("read_file", path="search_data.csv", end_line=3),
        turn("finish", observations=[{**valid, "observation_id": "initial-note"}]),
        turn("finish", observations=[duplicate, duplicate]),
        turn("finish", observations=[{**valid, "related_properties": [unknown_property]}]),
        turn("finish", observations=[{**valid, "evidence_tool_ids": ["tool-01"]}]),
        turn("finish", observations=[{**valid, "evidence_tool_ids": [unknown_tool]}]),
        turn("finish", observations=[valid]),
    ])
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=8)
    contexts = [json.loads(context.messages[1][1]) for context in model.contexts]
    existing, repeated, properties, listed, unknown = [context["feedback"] for context in contexts[3:]]
    assert existing == repeated
    assert "existing_observation_ids" in existing
    assert "known_ontology_properties" in properties
    assert "eligible_evidence_tool_ids" in listed and "list_files" in listed
    assert listed == unknown
    assert len({existing, properties, listed}) == 3
    for feedback in (existing, properties, listed):
        assert all(value not in feedback for value in ("initial-note", duplicate_id, unknown_property, unknown_tool))
    assert result["attempts"] == 8
    assert result["observations_added"] == 1


def test_invalid_actions_and_tool_failures_return_safe_retry_details(inputs):
    package, contract, development, output, _ = inputs
    invalid_range_path = "draft-with-invalid-range.csv"
    long_field = "long-draft-path" * 40
    long_response = "oversized-draft-code" + " " * (256 * 1024)
    missing_path = "missing-draft-input.csv"
    model = RecordingTransport([
        turn("read_file", path=invalid_range_path, start_line=3, end_line=2),
        turn("read_file", path=long_field),
        turn("run_python", code=long_response),
        turn("read_file", path=missing_path),
        turn("read_file", path="search_data.csv", end_line=3),
        turn("finish"),
    ])
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=6)
    contexts = [json.loads(context.messages[1][1]) for context in model.contexts]
    assert "read_file requires" in contexts[1]["feedback"]
    assert "schema size limit" in contexts[2]["feedback"]
    assert "256 KiB limit" in contexts[3]["feedback"]
    rejected, = contexts[4]["tool_history"]
    assert rejected["action"] == "read_file" and rejected["status"] == "rejected"
    assert "relative file path from list_files" in rejected["reason"]
    assert contexts[4]["eligible_evidence_tool_ids"] == []
    assert contexts[5]["eligible_evidence_tool_ids"] == ["tool-05"]
    responses = "\n".join(context.messages[1][1] for context in model.contexts)
    for detail in (invalid_range_path, "long-draft-path", "oversized-draft-code", missing_path, "Errno"):
        assert detail not in responses
    assert result["attempts"] == 6


@pytest.mark.parametrize("failure", [SummaryTooLarge("private"), MemoryError("private")])
def test_live_tool_recovery_corrects_the_analysis_without_citing_failure(inputs, monkeypatch, failure):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([
        turn("read_file", path="search_data.csv", end_line=3),
        turn("run_python", code="import pandas as pd\ndf=pd.read_csv('search_data.csv')\nemit(len(df), mean_x=df.x.mean())"),
        turn("finish"),
    ])
    model.live = True
    model.eda_turns_left = lambda remaining: 1

    def fail_read(*args, **kwargs):
        raise failure

    monkeypatch.setattr(SearchWorkspace, "read_file", fail_read)
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=3)
    assert result["status"] == "completed"
    assert [c.is_recovery for c in model.contexts] == [False, True, False]
    retry, finish = (json.loads(c.messages[1][1]) for c in model.contexts[1:])
    assert "run_python" in retry["feedback"] and "private" not in retry["feedback"]
    assert not retry["must_finish_now"] and finish["must_finish_now"]
    assert not retry["eligible_evidence_tool_ids"] and finish["eligible_evidence_tool_ids"] == ["tool-02"]


def test_bad_evidence_is_rejected_and_does_not_publish(inputs):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([
        turn("read_file", path="search_data.csv", end_line=3),
        turn("finish", observations=[observation(evidence_tool_ids=["unknown"])])
    ])
    with pytest.raises(ValueError, match=r"^Search EDA exhausted its turns without an accepted finish action\.$"):
        explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                       output_dir=output, prompts_dir=PROMPTS, max_turns=2)
    assert not (output / "search_eda").exists()


def test_search_can_finish_after_twelve_turns_without_an_explicit_limit(inputs):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([turn("list_files")] * 11 + [
        turn("read_file", path="search_data.csv", end_line=3), turn("finish")])
    model.live = True
    model.eda_turns_left = lambda remaining: remaining
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS)
    assert result["attempts"] == 13 and "completion_reason" not in result


def test_search_obeys_last_affordable_request_after_verifiable_inspection(inputs):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([turn("read_file", path="search_data.csv", end_line=3),
                                turn("list_files"), turn("finish")])
    model.live = True
    model.eda_turns_left = lambda remaining: 1
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS)
    assert result["completion_reason"] == "studio_inspection_only"
    assert result["attempts"] == len(model.contexts) == 2
    assert json.loads(model.contexts[-1].messages[1][1])["must_finish_now"]
    assert load_search_eda(output, package, contract, hashlib.sha256(development.read_bytes()).hexdigest())


def test_studio_final_inspection_keeps_audited_tools_without_inventing_findings(inputs):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([turn("list_files")] * 11 + [turn("read_file", path="search_data.csv", end_line=3)])
    model.live = True
    model.eda_turns_left = lambda remaining: remaining
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=12)
    receipt = json.loads(Path(result["receipt"]).read_bytes())
    assert result["attempts"] == len(model.contexts) == len(receipt["tools"]) == 12
    assert receipt["completion_reason"] == result["completion_reason"] == "studio_inspection_only"
    assert not receipt["observations"] and not result["observations_added"]
    assert receipt["tools"][-1]["result"]["search_rows_consumed"]
    assert "918273645" not in json.dumps(receipt)
    digest = hashlib.sha256(development.read_bytes()).hexdigest()
    assert load_search_eda(output, package, contract, digest) == ServiceOntology.model_validate(package.ontology)
    receipt["attempts"] += 1
    Path(result["receipt"]).write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="locked run inputs"):
        load_search_eda(output, package, contract, digest)


@pytest.mark.parametrize("last,reason", [
    (turn("finish", observations=[observation()]), "invalid_response"),
    (TransportResult("completed", '{"action":'), "invalid_response"),
    (turn("run_python", code="raise MemoryError()"), "tool_error"),
    (turn("run_python", code="print(1/0)"), "tool_error"),
])
def test_studio_discards_unusable_final_attempt_after_search_inspection(inputs, monkeypatch, last, reason):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([turn("read_file", path="search_data.csv", end_line=3), last])
    model.live = True
    model.eda_turns_left = lambda remaining: remaining
    if isinstance(last, dict) and last.get("code") == "raise MemoryError()":
        def fail(*args, **kwargs):
            raise MemoryError("private diagnostic")
        monkeypatch.setattr(SearchWorkspace, "run_python", fail)
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=2)
    receipt = json.loads(Path(result["receipt"]).read_bytes())
    assert receipt["attempts"] == len(model.contexts) == 2
    assert receipt["completion_reason"] == "studio_inspection_only"
    assert receipt["discarded_attempt"] == {
        "attempt": 2, "last_tool_id": "tool-01" if reason == "invalid_response" else "tool-02", "reason": reason,
    }
    assert receipt["observations"] == [] and result["observations_added"] == 0
    assert "private diagnostic" not in json.dumps(receipt)
    digest = hashlib.sha256(development.read_bytes()).hexdigest()
    assert load_search_eda(output, package, contract, digest) == ServiceOntology.model_validate(package.ontology)
    receipt["attempts"] += 1
    Path(result["receipt"]).write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="locked run inputs"):
        load_search_eda(output, package, contract, digest)


def test_studio_does_not_hide_provider_failure_after_inspection(inputs):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([turn("read_file", path="search_data.csv", end_line=3),
                                TransportResult("quota_exceeded")])
    model.eda_turns_left = lambda remaining: remaining
    with pytest.raises(TransportFailure, match="quota_exceeded"):
        explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                       output_dir=output, prompts_dir=PROMPTS, max_turns=2)
    assert not (output / "search_eda").exists()


@pytest.mark.parametrize("studio, first, last", [
    (False, turn("list_files"), turn("read_file", path="search_data.csv", end_line=3)),
    (True, turn("list_files"), turn("list_files")),
    (True, turn("read_file", path="search_data.csv", end_line=3), turn("read_file", path="missing.csv")),
    (True, turn("read_file", path="search_data.csv", end_line=3), turn("read_file", path="../private.csv")),
    (True, turn("read_file", path="search_data.csv", end_line=3), turn("read_file", path="holdout.csv")),
    (True, turn("read_file", path="search_data.csv", end_line=3), turn("run_python", code="import socket")),
    (True, turn("list_files"), TransportResult("completed", '{"action":')),
])
def test_studio_inspection_does_not_mask_missing_evidence_or_failures(inputs, studio, first, last):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([first, last])
    if studio:
        model.eda_turns_left = lambda remaining: remaining
    with pytest.raises(ValueError, match="exhausted its turns"):
        explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                       output_dir=output, prompts_dir=PROMPTS, max_turns=2)
    assert not (output / "search_eda").exists()


def test_live_search_uses_summaries_and_keeps_unsupported_claims_out_of_ontology(inputs):
    package, contract, development, output, search_rows = inputs
    bad = observation(summary="Every row has x 9999.", evidence_tool_ids=["tool-01"])
    model = RecordingTransport([
        turn("read_file", path="search_data.csv", end_line=3),
        turn("finish", observations=[bad]),
        turn("run_python", code="import json, pandas as pd\ndf=pd.read_csv('search_data.csv')\n"
             "print(json.dumps({'n': len(df), 'max_x': int(df.x.max())}))"),
        turn("finish", observations=[observation(evidence="Unverified prose 9999")]),
    ])
    model.live = True
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=4)
    contexts = [json.loads(c.messages[1][1]) for c in model.contexts]
    preview = contexts[1]["recent_tool_results"][0]["result"]
    assert json.loads(preview["content"])["rows"] == search_rows
    assert "run_python" in contexts[2]["feedback"]
    assert "9999" not in Path(result["ontology"]).read_text(encoding="utf-8")
    catalog = load_search_eda(output, package, contract, hashlib.sha256(development.read_bytes()).hexdigest())
    claim = catalog.observations[-1]
    assert claim.kind == "hypothesis"
    assert f'"n":{search_rows}' in claim.evidence and "max_x" in claim.evidence


def test_live_eda_binds_named_metrics_from_large_outputs_and_rejects_invented_names(inputs):
    package, contract, development, output, search_rows = inputs
    code = """import pandas as pd
test = pd.read_csv('search_data.csv')
metrics = {'metric_' + str(i): i for i in range(300)}
emit(len(test), **metrics, maximum_x=test.x.max())
"""
    cited = observation(evidence="tool-01.maximum_x", evidence_tool_ids=["tool-01"])
    free = observation(observation_id="unverified", evidence="Unsupported 9999", kind="caveat",
                       evidence_tool_ids=["tool-01", "tool-02"])
    model = RecordingTransport([
        turn("run_python", code=code),
        turn("read_file", path="search_data.csv"),
        turn("finish", observations=[{**cited, "evidence": "tool-01.n"}]),
        turn("finish", observations=[{**cited, "evidence": "tool-01.nonexistent"}]),
        turn("finish", observations=[cited, free]),
    ])
    model.live = True
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=5)
    assert "metric beyond n" in json.loads(model.contexts[-2].messages[1][1])["feedback"]
    first = json.loads(model.contexts[0].messages[1][1])
    assert first["search_rows"] == search_rows and "x" in first["search_columns"]
    assert first["column_count"] == len(first["search_columns"])
    assert first["eligible_evidence_tool_ids"] == []
    assert {file["path"] for file in first["workspace_files"]} == {
        "search_data.csv", "ontology.yaml", "execution_contract.json"}
    assert all(file["size_bytes"] > 0 for file in first["workspace_files"])
    context = json.loads(model.contexts[-1].messages[1][1])
    assert "metric_name" in context["feedback"] and "nonexistent" not in context["feedback"]
    assert "request" not in context["recent_tool_results"][0]
    receipt = json.loads(Path(result["receipt"]).read_bytes())
    assert receipt["tools"][0]["request"]["code"] == code
    merged = load_search_eda(output, package, contract, hashlib.sha256(development.read_bytes()).hexdigest())
    claim, caveat = merged.observations[-2:]
    assert claim.kind == "hypothesis" and "observed" in claim.evidence
    assert f'"n":{search_rows}' in claim.evidence and '"maximum_x":' in claim.evidence
    assert "metric_0" not in claim.evidence and "918273645" not in claim.evidence
    assert caveat.kind == "caveat" and "metric_0" in caveat.evidence and "9999" not in caveat.evidence
    assert caveat.evidence.count(f'"n":{search_rows}') == 2


@pytest.mark.parametrize("live", [True, False])
def test_search_tests_initial_hypotheses_against_named_numeric_evidence(inputs, live):
    package, contract, development, output, search_rows = inputs
    linked = observation(hypothesis_id="initial-note", finding="contradicted", kind="hypothesis",
                         evidence="tool-01.mean_x", evidence_tool_ids=["tool-01"])
    model = RecordingTransport([
        turn("run_python", code="import pandas as pd\ndf = pd.read_csv('search_data.csv')\n"
                                "emit(len(df), mean_x=df.x.mean())"),
        turn("finish", observations=[{**linked, "hypothesis_id": "invented"}]),
        turn("finish", observations=[{**linked, "finding": None}]),
        turn("finish", observations=[{**linked, "evidence": "A guess"}]),
        turn("finish", observations=[{**linked, "evidence": "tool-01.n"}]),
        turn("finish", observations=[linked]),
    ])
    model.live = live
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=6)
    definition = json.loads(model.contexts[0].schema_json)["$defs"]["SearchObservation"]
    assert set(definition["required"]) == definition["properties"].keys()
    contexts = [json.loads(context.messages[1][1]) for context in model.contexts]
    assert all(context["domain_hypotheses"] == [{
        "observation_id": "initial-note", "summary": "Search closes with a range of predictor values.",
        "related_properties": ["rows.x"], "evidence": "Initial ledger inventory.",
    }] for context in contexts)
    assert "hypothesis_id" in contexts[2]["feedback"] == contexts[3]["feedback"]
    assert "metric_name" in contexts[4]["feedback"] and "metric beyond n" in contexts[5]["feedback"]
    receipt = json.loads(Path(result["receipt"]).read_bytes())
    assert receipt["observations"][0]["finding"] == "contradicted"
    catalog = load_search_eda(output, package, contract, hashlib.sha256(development.read_bytes()).hexdigest())
    item = catalog.observations[-1]
    assert item.kind == "hypothesis" and "hypothesis_id=initial-note finding=contradicted" in item.evidence
    assert f'"n":{search_rows}' in item.evidence and '"mean_x":' in item.evidence
    assert "918273645" not in item.evidence


def test_live_workspace_omits_csv_rows_notes_and_unstructured_worker_output(tmp_path):
    workspace = SearchWorkspace(tmp_path, aggregate_only=True)
    for name in ("search_data.csv", "candidates/example/search_predictions.csv"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('x,y\n"private\ntext",3\n,5\n', encoding="utf-8")
        result = workspace.read_file(name)
        assert json.loads(result["content"]) == {"rows": 2, "missing_by_column": {"x": 1, "y": 0}}
    (tmp_path / "notes/private.txt").write_text("private", encoding="utf-8")
    with pytest.raises(ValueError):
        workspace.read_file("notes/private.txt")
    assert "private" not in str(workspace.list_files())
    for code in ("print(open('search_data.csv').read())", "raise ValueError('private')",
                 """print('{"n":2,"rows":[1,2]}')"""):
        result = workspace.run_python(code)
        assert result["exit_code"] != 0 and not result["stdout"] and not result["stderr"]
        assert "private" not in str(result)


def test_eda_finish_requires_actual_search_inspection(inputs):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([turn("read_file", path="search_data.csv", end_line=1),
                                turn("run_python", code="print(48)"), turn("finish")])
    with pytest.raises(ValueError, match="exhausted its turns"):
        explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                       output_dir=output, prompts_dir=PROMPTS, max_turns=3)
    assert not (output / "search_eda").exists()


def test_observations_can_only_cite_tools_that_consumed_search_rows(inputs):
    package, contract, development, output, _ = inputs
    model = RecordingTransport([
        turn("read_file", path="ontology.yaml"),
        turn("read_file", path="search_data.csv", end_line=1),
        turn("run_python", code="with open('search_data.csv') as source:\n    print(48)"),
        turn("read_file", path="search_data.csv", start_line=2, end_line=2),
        turn("finish", observations=[observation(evidence_tool_ids=["tool-03", "tool-04"])]),
        turn("finish", observations=[observation(evidence_tool_ids=["tool-04"], kind="hypothesis")]),
    ])
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=6)
    contexts = [json.loads(context.messages[1][1]) for context in model.contexts]
    assert [context["eligible_evidence_tool_ids"] for context in contexts] == [
        [], [], [], [], ["tool-04"], ["tool-04"],
    ]
    assert "eligible_evidence_tool_ids" in contexts[-1]["feedback"]
    assert result["observations_added"] == 1


def test_search_file_evidence_requires_a_complete_visible_csv_record(tmp_path):
    workspace = SearchWorkspace(tmp_path)
    (tmp_path / "search_data.csv").write_text('"multiline\nheader",y\n"multiline\nrow",2\n', encoding="utf-8")
    for start, end in ((1, 2), (1, 3), (3, 3), (4, 4)):
        assert not workspace.read_file("search_data.csv", start, end, track_search_reads=True)["search_rows_consumed"]
    assert workspace.read_file("search_data.csv", 3, 4, track_search_reads=True)["search_rows_consumed"]
    assert not workspace.read_file("search_data.csv", 3, 4, max_bytes=11,
                                   track_search_reads=True)["search_rows_consumed"]


def test_piped_python_output_keeps_bounded_capture_and_read_proof(tmp_path):
    workspace = SearchWorkspace(tmp_path)
    (tmp_path / "search_data.csv").write_text("x\n1\n", encoding="utf-8")
    result = workspace.run_python("with open('search_data.csv') as source:\n    print(source.read())\n"
                                  "print('x' * 1_500_000)", track_search_reads=True)
    assert result["exit_code"] == 0, result
    assert result["search_rows_consumed"]
    assert result["overflow_file_truncated"]
    assert len(result["stdout"]) == 24576
    assert (tmp_path / result["overflow_file"]).stat().st_size <= 1_000_000
    failed = workspace.run_python("raise ValueError('x' * 1_500_000)", track_search_reads=True)
    assert failed["exit_code"] == 1
    assert failed["truncated"] and len(failed["stderr"]) == 24576
    assert not failed["search_rows_consumed"]


def test_max_turn_receipt_stays_below_reader_byte_limit(inputs, monkeypatch):
    package, contract, development, output, _ = inputs
    code = "# " + "🙂" * 65_500
    stdout = "1\x00" * 12_288
    stderr = "\x00" * 24_576

    def noisy_tool(self, code, *, track_search_reads):
        assert track_search_reads
        return {"exit_code": 0, "stdout": stdout, "stderr": stderr, "search_rows_consumed": False,
                "notes_files": [f"notes/{index}-{'🙂' * 490}.txt" for index in range(200)]}

    monkeypatch.setattr(SearchWorkspace, "run_python", noisy_tool)
    model = RecordingTransport([
        *[turn("run_python", code=code) for _ in range(22)],
        turn("read_file", path="search_data.csv", end_line=3),
        turn("finish", observations=[observation(evidence_tool_ids=["tool-23"], kind="hypothesis")]),
    ])
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS, max_turns=24)
    path = Path(result["receipt"])
    assert path.stat().st_size < 4_000_000
    tools = json.loads(path.read_bytes())["tools"]
    assert len(tools) == 23
    assert all(tool["result"]["truncated"] and tool["request"]["code_truncated"] for tool in tools[:-1])
    assert tools[0]["request"]["code_sha256"] == hashlib.sha256(code.encode("utf-8")).hexdigest()
    digest = hashlib.sha256(development.read_bytes()).hexdigest()
    assert load_search_eda(output, package, contract, digest).observations[-1].observation_id == "search-variation"
    path.write_bytes(path.read_bytes().ljust(4_000_000, b" "))
    with pytest.raises(ValueError, match="locked run inputs"):
        load_search_eda(output, package, contract, digest)


def test_chronological_eda_only_exposes_search_origins(inputs):
    package, _, development, output, _ = inputs
    settings = config()
    settings.pop("confirmation_fraction")
    settings.update(split_mode="chronological", origin_col="origin", target_on_col="target_on",
                    holdout_start="2025-01-10",
                    folds=[{"fold_id": "search", "train_end": "2025-01-02", "validation_start": "2025-01-03",
                            "validation_end": "2025-01-04"}],
                    confirmation_folds=[{"fold_id": "confirmation", "train_end": "2025-01-05",
                                         "validation_start": "2025-01-06", "validation_end": "2025-01-07"}])
    contract = build_execution_contract(package, settings)
    dates = pd.date_range("2025-01-01", periods=9)
    frame = pd.DataFrame({"origin": dates, "target_on": dates, "group": 1,
                         "x": [1] * 5 + [918273645] * 4, "outcome": [2] * 5 + [918273645] * 4})
    frame.to_csv(development, index=False)
    model = RecordingTransport([turn("run_python", code="import pandas as pd\nprint(pd.read_csv('search_data.csv'))"),
                                turn("read_file", path="execution_contract.json"), turn("finish")])
    result = explore_search(model, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS)
    prompt_context = model.contexts[-1].messages[1][1]
    assert result["search_rows"] == 5
    files = json.loads(model.contexts[0].messages[1][1])["workspace_files"]
    csv_info = next(item for item in files if item["path"] == "search_data.csv")
    assert set(csv_info["utc_timestamp_columns"]) == {"origin", "target_on"}
    workspace = SearchWorkspace(output.parent / "timestamp-check", development, package, contract,
                                aggregate_only=True)
    failure = workspace.run_python("import numpy as np\nnp.quantile(np.array([]), .99)")
    assert failure["reason_code"] == "IndexError"
    assert "empty groups" in failure["hint"] and "utc=True" in failure["hint"]
    success = workspace.run_python(
        "import pandas as pd\ndf = pd.read_csv('search_data.csv')\n"
        "t = pd.to_datetime(df.origin, utc=True, errors='coerce')\n"
        "emit(len(df), matched=(t < pd.Timestamp('2025-01-04', tz='UTC')).sum(), missing=t.isna().sum())"
    )
    assert json.loads(success["stdout"]) == {"n": 5, "matched": 3, "missing": 0}
    assert "2025-01-05" in prompt_context
    assert all(value not in prompt_context for value in ("918273645", "2025-01-06", "2025-01-10", "holdout_sha256"))
    frame.loc[8, ["origin", "target_on"]] = pd.Timestamp("2025-01-10")
    frame.to_csv(development, index=False)
    blocked = RecordingTransport([])
    with pytest.raises(ValueError, match="no usable rows"):
        explore_search(blocked, design_package=package, execution_contract=contract, development_path=development,
                       output_dir=output.parent / "invalid-run", prompts_dir=PROMPTS)
    assert not blocked.contexts


def test_search_eda_rejects_unlocked_or_sealed_sources_before_model_calls(inputs):
    package, _, development, output, _ = inputs
    unlocked = config()
    unlocked.pop("confirmation_fraction")
    locked = {**config(), "holdout_sha256": hashlib.sha256(development.read_bytes()).hexdigest()}
    transport = RecordingTransport([])
    for settings, message in ((unlocked, "locked Confirmation"), (locked, "Sealed input")):
        with pytest.raises(ValueError, match=message):
            explore_search(transport, design_package=package, execution_contract=build_execution_contract(package, settings),
                           development_path=development, output_dir=output, prompts_dir=PROMPTS)
    assert transport.contexts == []


def test_invalidated_binding_or_changed_ontology_cannot_enter_design(inputs, tmp_path):
    package, contract, development, output, _ = inputs
    transport = RecordingTransport([turn("read_file", path="search_data.csv", end_line=2), turn("finish")])
    result = explore_search(transport, design_package=package, execution_contract=contract, development_path=development,
                            output_dir=output, prompts_dir=PROMPTS)
    digest = hashlib.sha256(development.read_bytes()).hexdigest()
    assert load_search_eda(output, package, contract, digest) == ServiceOntology.model_validate(package.ontology)
    with pytest.raises(ValueError, match="locked run inputs"):
        load_search_eda(output, package, contract, "0" * 64)
    custom = tmp_path / "custom_prompts"
    custom.mkdir()
    for name in ("manifest.json", "common_rules.md", "ontology_search_eda.md"):
        (custom / name).write_bytes((PROMPTS / name).read_bytes())
    assert load_search_eda(output, package, contract, digest, prompts_dir=custom)
    with (custom / "ontology_search_eda.md").open("a", encoding="utf-8") as stream:
        stream.write("\nDifferent search instruction.")
    with pytest.raises(ValueError, match="locked run inputs"):
        load_search_eda(output, package, contract, digest, prompts_dir=custom)
    path = Path(result["ontology"])
    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["scope"] = "Changed after split"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="locked run inputs"):
        load_search_eda(output, package, contract, digest)
