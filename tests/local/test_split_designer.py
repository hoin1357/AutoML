"""Outcome-blind split design and compilation, without live provider requests."""

from copy import deepcopy
import json
from pathlib import Path

import pandas as pd
import pytest

from harness.broker.release import PromptRelease, split_design_instruction
from harness.broker.transport import ScriptedTransport
from harness.cli import main
from harness.model_lab import _referee_data, referee
from harness.model_lab.design_package import (
    ExecutionContract, build_design_package, build_execution_contract,
    execution_contract_to_referee_recipe, save_design_package,
)
from harness.model_lab.split_designer import (
    FoldWindowSpec, SplitPlanProposal, build_split_metadata, decode_split_plan,
    design_splits_with_llm, split_plan_wire_schema, validate_split_plan,
)
from test_design_package import agreement, config, ontology

pytestmark = pytest.mark.local_contract
PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
RELEASE_ID = "e29c1c87bd95cee4c6dd049089db36d18a268b5c1a78c541a0b1c691f0b28b4c"


@pytest.fixture
def package():
    return build_design_package(ontology=ontology(), design_agreement=agreement())


@pytest.fixture
def frame():
    dates = pd.date_range("2023-01-01", "2025-02-01", tz="UTC")
    return pd.DataFrame({"origin": dates, "target_on": dates, "x": 1.,
                         "outcome": 918273645., "group": [f"private-group-{i % 8}" for i in range(len(dates))]})


def chronological_config():
    result = config()
    result.update(origin_col="origin", target_on_col="target_on", feature_cols=["x"], seed=19,
                  secondary_gates={"rmse_max": 1.0}, final_fit_scope="search_only")
    return result


def window(name, train, start, end, embargo=0):
    return FoldWindowSpec(fold_id=name, train_end=train, validation_start=start, validation_end=end,
                          embargo_days=embargo)


def chronological_plan():
    return SplitPlanProposal(
        split_mode="chronological",
        folds=[window("spring", "2023-03-31", "2023-04-01", "2023-04-30"),
               window("autumn", "2023-09-30", "2023-10-01", "2023-10-31")],
        confirmation_folds=[window("confirm", "2024-05-31", "2024-06-01", "2024-06-30")],
        holdout_start="2025-01-01", screen_fold_ids=["spring", "autumn"],
        temporal_rule_baselines={"previous": {"operation": "lag", "periods": 1}},
        rule_baselines=["x"], rationale="Search covers distinct periods before later confirmation.",
    )


def wire(plan):
    result = plan.model_dump(mode="json")
    result["temporal_rule_baselines"] = json.dumps(result["temporal_rule_baselines"])
    return result


def test_wire_schema_is_closed_and_roundtrips():
    def check(node):
        if isinstance(node, dict):
            assert "oneOf" not in node and "default" not in node
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)
    schema = split_plan_wire_schema()
    check(schema)
    assert schema["properties"]["temporal_rule_baselines"]["type"] == "string"
    plan = chronological_plan()
    assert decode_split_plan(wire(plan)) == plan.model_dump(mode="json")


@pytest.mark.parametrize("encoded", ["[]", "null", "{'python': {}}", '{} trailing', '{"bad": 4}', {}])
def test_wire_decode_rejects_invalid_map(encoded):
    raw = wire(chronological_plan())
    raw["temporal_rule_baselines"] = encoded
    with pytest.raises(ValueError):
        decode_split_plan(raw)


def test_wire_requires_all_fields_and_rejects_extras():
    raw = wire(chronological_plan())
    for name in raw:
        with pytest.raises(ValueError):
            decode_split_plan({key: value for key, value in raw.items() if key != name})
    raw["folds"][0].pop("embargo_days")
    with pytest.raises(ValueError):
        decode_split_plan(raw)


def test_multiseason_contract_and_immutable_config(package, frame):
    settings = chronological_config()
    original = deepcopy(settings)
    contract = validate_split_plan(chronological_plan(), frame, package, settings)
    parsed = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    assert parsed.folds[0].fold_id == "spring" and parsed.folds[1].fold_id == "autumn"
    assert contract.screen_fold_ids == ["spring", "autumn"]
    assert "screen_fold_ids" not in execution_contract_to_referee_recipe(contract)
    for name in ("task", "target_col", "feature_cols", "gate", "secondary_gates", "holdout_sha256", "seed", "final_fit_scope"):
        assert getattr(contract, name) == settings[name]
    assert settings == original
    assert contract.confirmation_fraction is None


def test_history_clocks_preserved_and_holdout_rows_excluded(frame):
    agreed = {**agreement(), "feature_available_on": {"x": "published"}}
    package = build_design_package(ontology=ontology(), design_agreement=agreed)
    settings = {**chronological_config(), "history_feature_cols": ["x"],
                "feature_available_on": {"x": "published"}}
    frame["published"] = frame["origin"]
    frame["outcome"] = frame["outcome"].astype(object)
    frame.loc[frame.origin >= "2025-01-01", "outcome"] = "sealed-invalid-target"
    contract = validate_split_plan(chronological_plan(), frame, package, settings)
    assert contract.history_feature_cols == ["x"]
    assert contract.feature_available_on == {"x": "published"}


def test_utc_order_and_no_seasonal_requirement(package, frame):
    plan = chronological_plan()
    # A short-span plan is legal: representativeness is the LLM's responsibility.
    plan.folds = [window("short", "2023-03-31T23:00:00+09:00", "2023-04-01", "2023-04-07")]
    plan.screen_fold_ids = ["short"]
    validate_split_plan(plan, frame, package, chronological_config())
    plan.folds[0].train_end = "2023-03-31T23:00:00-09:00"
    with pytest.raises(ValueError, match="invalid_fold_order"):
        validate_split_plan(plan, frame, package, chronological_config())


def test_missing_agreed_gate_cannot_be_filled_by_plan(package, frame):
    settings = chronological_config()
    settings.pop("gate")
    with pytest.raises(ValueError, match="contract_validation_failed"):
        validate_split_plan(chronological_plan(), frame, package, settings)


@pytest.mark.parametrize("task,mode", [("regression", "group_kfold"), ("binary", "stratified_kfold"),
                                       ("regression", "kfold")])
def test_nonchronological_compiles_and_splits(package, task, mode):
    plan = SplitPlanProposal(split_mode=mode, n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-1", "fold-3"], rationale="Independent units.")
    settings = config(task)
    if mode == "kfold":
        settings["group_col"] = None
    data = pd.DataFrame({"x": range(200), "group": [i % 20 for i in range(200)],
                         "outcome": ["no", "yes"] * 100 if task == "binary" else range(200)})
    contract = validate_split_plan(plan, data, package, settings)
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    prepared = _referee_data.prepare_frame(data, recipe)
    confirmation = _referee_data.make_confirmation_folds(prepared, recipe)[0]
    search = _referee_data.make_folds(confirmation.train, recipe)
    assert len(search) == 3
    for fold in search:
        assert set(fold.train.index).isdisjoint(fold.evaluation.index)
        assert set(fold.evaluation.index).isdisjoint(confirmation.evaluation.index)


@pytest.mark.parametrize("change,reason", [
    ("overlap", "fold_overlap"), ("reverse", "invalid_fold_order"),
    ("holdout", "invalid_fold_order"), ("sparse_train", "insufficient_fold_rows"),
    ("sparse_val", "insufficient_fold_rows"), ("empty_val", "insufficient_fold_rows"),
    ("screen", "invalid_screen_fold_ids"), ("duplicate_screen", "invalid_screen_fold_ids"),
    ("search_overlap", "fold_overlap"), ("confirmation_first", "invalid_fold_order"),
    ("missing_confirmation", "invalid_fold_order"), ("bad_date", "invalid_fold_order"),
])
def test_invalid_plans(package, frame, change, reason):
    plan = chronological_plan()
    if change == "overlap":
        plan.confirmation_folds[0] = window("confirm", "2023-09-01", "2023-10-15", "2023-11-15")
    elif change == "reverse":
        plan.folds[0].train_end = "2023-04-01"
    elif change == "holdout":
        plan.holdout_start = "2024-06-30"
    elif change == "sparse_train":
        plan.folds[0].train_end = "2023-01-05"
    elif change == "sparse_val":
        plan.folds[0].validation_end = "2023-04-02"
    elif change == "empty_val":
        frame = frame.loc[~frame.origin.between("2023-04-01", "2023-04-30")]
    elif change == "screen":
        plan.screen_fold_ids = ["confirm"]
    elif change == "duplicate_screen":
        plan.screen_fold_ids = ["spring", "spring"]
    elif change == "search_overlap":
        plan.folds[1].validation_start = "2023-04-30"
        plan.folds[1].train_end = "2023-04-01"
    elif change == "confirmation_first":
        plan.confirmation_folds[0] = window("confirm", "2023-01-31", "2023-02-01", "2023-02-28")
    elif change == "missing_confirmation":
        plan.confirmation_folds = []
    else:
        plan.folds[0].validation_start = "not-a-date"
    with pytest.raises(ValueError, match=reason):
        validate_split_plan(plan, frame, package, chronological_config())


def test_embargo_and_maturity_affect_actual_train_counts(package, frame):
    plan = chronological_plan()
    plan.folds[0].embargo_days = 75
    with pytest.raises(ValueError, match="insufficient_fold_rows"):
        validate_split_plan(plan, frame, package, chronological_config())
    plan.folds[0].embargo_days = 3
    contract = validate_split_plan(plan, frame, package, chronological_config())
    assert pd.Timestamp(contract.folds[0]["train_end"]) == pd.Timestamp("2023-03-28", tz="UTC")
    frame["target_on"] += pd.Timedelta(days=85)
    with pytest.raises(ValueError, match="insufficient_fold_rows"):
        validate_split_plan(plan, frame, package, chronological_config())


@pytest.mark.parametrize("screen", [[], ["fold-1", "fold-1"], ["fold-4"], [1]])
def test_contract_itself_rejects_invalid_screens(package, screen):
    with pytest.raises(ValueError):
        build_execution_contract(package, {**config(), "screen_fold_ids": screen})


@pytest.mark.parametrize("field,value", [("gate", {}), ("secondary_gates", {}), ("target_col", "x"),
                                        ("feature_cols", []), ("holdout_sha256", "b" * 64)])
def test_proposal_cannot_override_agreed_fields(field, value):
    raw = wire(chronological_plan())
    raw[field] = value
    with pytest.raises(ValueError):
        decode_split_plan(raw)


@pytest.mark.parametrize("splits,fraction", [(1, .2), (3, .09), (3, .41), (None, .2), (3, None)])
def test_static_limits(package, splits, fraction):
    plan = SplitPlanProposal(split_mode="group_kfold", n_splits=splits, confirmation_fraction=fraction,
                             screen_fold_ids=["fold-1"], rationale="Check limits.")
    with pytest.raises(ValueError):
        validate_split_plan(plan, pd.DataFrame(), package, config())


def test_metadata_contains_only_structure(package, frame):
    metadata = build_split_metadata(frame, package, origin_col="origin", group_col="group")
    encoded = json.dumps(metadata)
    for forbidden in ("918273645", "private-group", "source.csv", "urn:source", "raw_rows", "target_values"):
        assert forbidden not in encoded
    changed = frame.copy()
    changed["outcome"] = "unrelated secret target"
    changed["x"] = "raw-feature-secret"
    assert build_split_metadata(changed, package, origin_col="origin", group_col="group") == metadata
    assert metadata["distinct_origins"] == len(frame)
    assert metadata["span_days"] == len(frame) - 1
    assert metadata["median_step_days"] == 1.
    assert metadata["n_groups"] == 8
    assert sum(item["rows"] for item in metadata["counts_by_year_month"]) == len(frame)
    assert {item["month"] for item in metadata["counts_by_month"]} == set(range(1, 13))
    assert metadata["counts_by_year"][0] == {"year": 2023, "rows": 365}
    assert set(metadata["ontology"]) == {"entities", "relationships", "gaps", "observations"}


def test_metadata_drops_ontology_free_text_and_source_paths(frame):
    catalog = ontology().model_dump(mode="json")
    catalog["inventory"][0]["asset"] = "C:\\private\\raw.csv"
    catalog["observations"] = [dict(observation_id="o1", topic="Target stats", summary="target=918273645",
                                    evidence="C:\\private\\answers.csv", related_properties=["outcome"])]
    package = build_design_package(ontology=json.dumps(catalog), design_agreement=agreement())
    metadata = build_split_metadata(frame, package)
    assert metadata["ontology"]["observations"] == [dict(observation_id="o1", kind="observed", related_properties=["outcome"])]
    assert "private" not in json.dumps(metadata) and "918273645" not in json.dumps(metadata)
    with pytest.raises(ValueError, match="Outcome columns"):
        build_split_metadata(frame, package, group_col="outcome")


class RecordingTransport(ScriptedTransport):
    def __init__(self, responses):
        super().__init__(responses)
        self.contexts = []

    def send(self, context):
        self.contexts.append(context)
        return super().send(context)


def test_retry_is_safe_and_second_attempt_succeeds(package, frame, tmp_path):
    bad = chronological_plan()
    bad.folds[0].train_end = "private-target-value-not-a-date"
    transport = RecordingTransport([wire(bad), wire(chronological_plan())])
    data = tmp_path / "private-data.csv"
    frame.to_csv(data, index=False)
    result = design_splits_with_llm(transport, package=package, data_path=data,
                                    base_config=chronological_config(), prompts_dir=PROMPTS)
    assert result["attempts"] == 2
    assert all(context.role == "split_designer" for context in transport.contexts)
    retry = transport.contexts[1].messages[-1][1]
    assert json.loads(retry)["validation_error"] == "invalid_fold_order"
    assert "private-target-value" not in retry and "private-data" not in retry and "918273645" not in retry
    assert "holdout_sha256" not in retry
    assert json.loads(transport.contexts[0].schema_json) == split_plan_wire_schema()


def test_retry_budget_exhausts_without_echoing_provider_text(package, frame, tmp_path):
    transport = RecordingTransport([{"gate": "private-raw-target"}] * 2)
    data = tmp_path / "data.csv"
    frame.to_csv(data, index=False)
    with pytest.raises(ValueError, match="after 2 attempts: contract_validation_failed"):
        design_splits_with_llm(transport, package=package, data_path=data, base_config=chronological_config(),
                               prompts_dir=PROMPTS, max_attempts=2)
    assert len(transport.contexts) == 2
    assert "private-raw-target" not in transport.contexts[1].messages[-1][1]


def test_cli_help_and_release_unchanged(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["model-lab", "design-splits", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for argument in ("--provider", "--model", "--reasoning-effort", "--timeout-seconds", "--codex-executable",
                     "--design-package", "--base-config", "--data", "--output", "--max-attempts"):
        assert argument in help_text
    assert PromptRelease.load(PROMPTS).release_id == RELEASE_ID
    assert "split_designer" in split_design_instruction(PROMPTS)


@pytest.mark.parametrize("provider", ["openai", "codex-cli"])
def test_cli_writes_checked_artifacts(package, frame, tmp_path, monkeypatch, capsys, provider):
    from harness.model_lab import cli

    transport = RecordingTransport([wire(chronological_plan())])
    def make_transport(args, root):
        assert args.provider == provider and args.model == "test-model"
        return transport
    monkeypatch.setattr(cli, "_make_transport", make_transport)
    save_design_package(package, tmp_path / "package.json")
    (tmp_path / "config.json").write_text(json.dumps(chronological_config()), encoding="utf-8")
    frame.to_csv(tmp_path / "data.csv", index=False)
    output = tmp_path / "designed"
    args = ["model-lab", "design-splits", "--provider", provider, "--model", "test-model",
            "--design-package", str(tmp_path / "package.json"), "--base-config", str(tmp_path / "config.json"),
            "--data", str(tmp_path / "data.csv"), "--output", str(output)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["attempts"] == 1
    contract = ExecutionContract.model_validate_json((output / "execution_contract.json").read_text(encoding="utf-8"))
    assert json.loads((output / "recipe.json").read_text(encoding="utf-8")) == execution_contract_to_referee_recipe(contract)
    assert json.loads((output / "split_plan.json").read_text(encoding="utf-8"))["screen_fold_ids"] == ["spring", "autumn"]
    assert main(args) != 0
    assert len(transport.contexts) == 1


@pytest.mark.parametrize("provider", ["openai", "codex-cli"])
def test_real_transport_adapters_use_same_closed_schema(package, frame, tmp_path, monkeypatch, provider):
    from types import SimpleNamespace
    from harness.broker.transport import OpenAIResponsesTransport
    from harness.broker import codex_transport

    output = json.dumps(wire(chronological_plan()))
    calls = []
    if provider == "openai":
        def create(**kwargs):
            calls.append(kwargs)
            assert kwargs["text"]["format"]["strict"] is True
            assert kwargs["text"]["format"]["schema"] == split_plan_wire_schema()
            assert kwargs["store"] is False
            return SimpleNamespace(status="completed", output=[SimpleNamespace(
                type="message", status="completed", content=[SimpleNamespace(type="output_text", text=output)],
            )])
        transport = OpenAIResponsesTransport("test-model", max_output_tokens=4000,
            client_factory=lambda **kwargs: SimpleNamespace(responses=SimpleNamespace(create=create)))
    else:
        monkeypatch.setattr(codex_transport.shutil, "which", lambda name: str(tmp_path / "codex.exe"))
        def run(command, **kwargs):
            calls.append(command)
            schema = Path(command[command.index("--output-schema") + 1])
            assert json.loads(schema.read_text(encoding="utf-8")) == split_plan_wire_schema()
            assert "private-group" not in kwargs["input"] and "918273645" not in kwargs["input"]
            Path(command[command.index("--output-last-message") + 1]).write_text(output, encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout='{"type":"turn.completed","usage":{}}', stderr="")
        monkeypatch.setattr(codex_transport.subprocess, "run", run)
        transport = codex_transport.CodexCLITransport("test-model")
    data = tmp_path / "data.csv"
    frame.to_csv(data, index=False)
    result = design_splits_with_llm(transport, package=package, data_path=data,
                                    base_config=chronological_config(), prompts_dir=PROMPTS)
    assert result["attempts"] == 1 and len(calls) == 1
