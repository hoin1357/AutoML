"""Metadata compiler and the locked Confirmation boundary; no live model training."""

import json

import numpy as np
import pandas as pd
import pytest

from harness.cli import main
from harness.contracts.common import canonical_sha256
from harness.contracts.modeling import PredictionSpec
from harness.model_lab import referee
from harness.model_lab._referee_data import final_training, make_confirmation_folds
from harness.model_lab.contract import LabSpec
from harness.model_lab.design_package import (
    ExecutionContract, build_design_package, build_execution_contract,
    execution_contract_to_referee_recipe, load_design_package, save_design_package,
)
from harness.service_ontology.catalog import ServiceOntology
from harness.service_ontology.linkml_store import to_linkml_yaml
from test_model_lab_contract import spec_data

pytestmark = pytest.mark.local_contract


def ontology():
    columns = ["row_id", "x", "late", "unknown", "excluded", "outcome", "published"]
    properties = [dict(name=name, data_type="number", meaning=name,
                       availability={"late": "after_outcome", "outcome": "after_outcome",
                                     "unknown": "unknown"}.get(name, "static"),
                       role="key" if name == "row_id" else "outcome" if name == "outcome" else "input",
                       sources=[{"table_id": "source", "column": name}]) for name in columns]
    properties.append(dict(name="leaky_alias", data_type="number", meaning="Renamed late value",
                           availability="static", role="input",
                           derived_from=[{"entity_id": "rows", "property": "late"}], transformation="copy"))
    return ServiceOntology.model_validate(dict(
        service_id="test", service_name="Example", scope="Metadata tests", excluded_inputs=["excluded"],
        inventory=[dict(table_id="source", source_url="urn:source", asset="source.csv", table="source",
                        status="documented", grain="row", columns=[dict(name=n, data_type="number", meaning=n) for n in columns])],
        entities=[dict(entity_id="rows", description="Rows", grain="row", status="materialized",
                       key=["row_id"], properties=properties)],
    ))


def agreement():
    return dict(recommended_track="predictive_modeling", decision_grain="row", decision_time="Before opening",
                approved_inputs=["x", "late", "unknown", "excluded", "leaky_alias"], outcome_columns=["outcome"])


def _alternative_fixture(tmp_path, *, authorize=False):
    from harness.model_lab._referee_data import prepare_frame

    catalog = ontology()
    next(p for p in catalog.entities[0].properties if p.name == "late").role = "outcome"
    primary = dict(table_id="source", column="outcome")
    other = dict(table_id="source", column="late")
    approved = {**agreement(), "approved_inputs": ["x"], "outcome_columns": ["outcome", "late"]}
    if authorize:
        catalog.entities[0].properties = [p for p in catalog.entities[0].properties if p.name != "leaky_alias"]
        approved.update(accepted_terms=[], decision_terms={"alternative_outcomes": [other],
                                                         "outcome_columns": [primary, other]})
    package = build_design_package(ontology=catalog, design_agreement=approved)
    contract = build_execution_contract(package, {
        **config(), "split_mode": "kfold", "gate": {}, "group_col": None, "feature_cols": ["x"],
        "target_source": primary, "objective_spec": {"metric_id": "mae"},
    })
    data = pd.DataFrame({"x": np.arange(250), "late": np.arange(250) * 3., "outcome": np.arange(250) + 1.,
                         "unapproved": np.arange(250) * 2.})
    source = tmp_path / "dev.csv"
    data.to_csv(source, index=False)
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    rows = prepare_frame(source, recipe, search_only=True)
    return package, contract, other, source, rows


def test_nested_alternative_separates_targets_and_never_reads_confirmation(tmp_path):
    from harness.model_lab.alternatives import _prepare

    package, contract, other, _, rows = _alternative_fixture(tmp_path)
    alt, data = _prepare(package, contract, rows, other, tmp_path / "other", 20, 5)
    frame = pd.read_csv(data)
    assert alt.target_col == "late" and contract.target_col == "outcome"
    assert alt.feature_cols == contract.feature_cols == ["x"]
    assert alt.holdout_sha256 != contract.holdout_sha256 and alt.contract_id != contract.contract_id
    assert set(frame.x) <= set(rows.x) and len(rows) < 250
    assert not {"outcome", "unapproved"}.intersection(frame)
    with pytest.raises(ValueError):
        _prepare(package, contract, rows, {**other, "table_id": "elsewhere"}, tmp_path / "bad", 20, 5)
    with pytest.raises(ValueError):
        _prepare(package, contract, rows.assign(late=rows.x), other, tmp_path / "copy", 20, 5)


def test_separate_search_reduces_fold_count_to_fit_and_preserves_approved_primary(tmp_path):
    from harness.model_lab.alternatives import _prepare
    from harness.model_lab._referee_data import make_folds, prepare_frame

    package, contract, other, _, rows = _alternative_fixture(tmp_path)
    original = contract.model_copy(update={"n_splits": 40, "screen_fold_ids": ["fold-1", "fold-40"]})
    alt, data = _prepare(package, original, rows, other, tmp_path / "other", 20, 5)
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(alt))
    folds = make_folds(prepare_frame(data, recipe, search_only=True), recipe)
    assert 2 <= len(folds) == alt.n_splits < original.n_splits
    assert all(len(f.train) >= 20 and len(f.evaluation) >= 5 for f in folds)
    assert set(alt.screen_fold_ids) <= {f.fold_id for f in folds}
    assert original.n_splits == 40 and original.screen_fold_ids == ["fold-1", "fold-40"]


def test_failed_secondary_study_preserves_primary_and_never_enters_confirmation(tmp_path):
    from harness.model_lab.alternatives import investigate
    from harness.model_lab.orchestration import DesignBudget

    package, contract, _, source, _ = _alternative_fixture(tmp_path, authorize=True)
    state = dict(token_usage={"input": 80, "output": 50})

    class RejectingController:
        def __init__(self, budget):
            assert budget.search_only and not budget.allow_library_install
            assert budget.max_tokens == 850 and 0 < budget.max_runtime_seconds <= 60

        def run(self, _, alternate, data, run):
            assert alternate.target_col == "late" and contract.target_col == "outcome"
            raise ValueError("do not leak raw data or paths")

    results = investigate(package, contract, source, tmp_path / "separate", make_controller=RejectingController,
                          budget=DesignBudget(max_runtime_seconds=90, max_tokens=1000), primary_state=state,
                          elapsed=30, extra_tokens=20, min_train=20, min_eval=5)
    assert results == [{"target": "late", "status": "unavailable", "error_type": "ValueError"}]
    assert state == {"token_usage": {"input": 80, "output": 50}}


def test_no_implicit_alternative_and_no_new_budget_on_secondary_task(tmp_path):
    from harness.model_lab.alternatives import _remaining, investigate
    from harness.model_lab.orchestration import DesignBudget

    package, contract, _, source, _ = _alternative_fixture(tmp_path)
    budget = DesignBudget(max_runtime_seconds=60, max_tokens=1234, max_turns=4, max_candidates=5,
                          max_failed_attempts=4, max_inspect_turns=3)
    state = dict(turns=2, candidate_attempts=2, failed_attempts=1, inspect_turns=1)
    left = _remaining(budget, [state], 35, 1111)
    assert left.search_only and not left.allow_library_install
    assert (left.max_turns, left.max_candidates, left.max_failed_attempts, left.max_inspect_turns) == (2, 3, 3, 2)
    assert (left.max_runtime_seconds, left.max_tokens) == (25, 123)
    assert _remaining(budget, [state, state], 35, 1111) is None
    assert _remaining(budget, [state], 60, 1111) is None
    assert _remaining(budget, [state], 0, 1234) is None
    assert investigate(package, contract, source, tmp_path / "disabled",
                       make_controller=lambda _: pytest.fail("unapproved"), budget=budget, primary_state=state,
                       elapsed=0, extra_tokens=0, min_train=20, min_eval=5) == []
    assert not (tmp_path / "disabled").exists()


def config(task="regression"):
    result = dict(task=task, target_col="outcome", split_mode="group_kfold", group_col="group",
                  holdout_sha256="a" * 64, gate={"mean_max": 1., "worst_max": 2., "min_gain": 0.},
                  confirmation_fraction=.2, n_splits=3)
    if task == "ranking":
        result["gate"] = dict(mean_min=.5, worst_min=.3, min_gain=0.)
        result["capacity"] = 3
    if task in {"binary", "multiclass"}:
        result.update(split_mode="stratified_kfold", group_col=None,
                      classes=["no", "yes"] if task == "binary" else ["low", "medium", "high"])
    return result


def test_repeat_search_keeps_current_consent_and_frozen_evaluation_settings(tmp_path, monkeypatch):
    from harness.pipeline import _reuse_search_registration

    ledger = tmp_path / "ledger"
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(ledger))
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    original = build_execution_contract(package, config())
    registered = execution_contract_to_referee_recipe(original)
    digests = {original.holdout_sha256}
    development = "b" * 64
    referee.register_search_recipe(digests, development, registered)
    before = {p: p.read_bytes() for p in ledger.rglob("*.json")}
    proposed = build_execution_contract(package, dict(config(), contract_id="another-interview", slice_specs=[]))
    result = dict(contract=proposed, plan={"slice_specs": []})
    reused = _reuse_search_registration(result, referee.registered_recipe(digests, development))
    assert reused["recipe"] == registered
    assert reused["contract"].agreement_sha256 == proposed.agreement_sha256
    assert reused["contract"].package_sha256 == proposed.package_sha256
    assert proposed.contract_id == "another-interview" and proposed.slice_specs == []
    referee.register_search_recipe(digests, development, reused["recipe"])
    for change in (dict(target_col="other"), dict(n_splits=6), dict(feature_cols=["different"]),
                   dict(slice_specs=[{"column": "x"}]), dict(holdout_sha256="c" * 64),
                   dict(gate={"min_gain": 0.5}), dict(seed=12)):
        with pytest.raises(ValueError, match="preregistered"):
            _reuse_search_registration(result, registered | change)
    assert {p: p.read_bytes() for p in ledger.rglob("*.json")} == before
    assert not (ledger / "confirmations").exists() and not (ledger / "holdouts").exists()


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "ranking"])
def test_linkml_to_execution_to_referee(task, tmp_path):
    path = tmp_path / "ontology.yaml"
    path.write_text(to_linkml_yaml(ontology()), encoding="utf-8")
    package = build_design_package(ontology=path, design_agreement=agreement())
    assert package.ontology_format == "linkml_yaml"
    assert package.approved_inputs == ["x"]
    assert {"late", "unknown", "excluded", "leaky_alias", "outcome"} <= set(package.excluded_inputs)
    contract = build_execution_contract(package, config(task))
    parsed = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    assert parsed.task == contract.prediction_spec.task == task
    assert parsed.feature_cols == ("x",)
    assert parsed.final_fit_scope == "development_excluding_confirmation"
    assert contract.package_sha256 == canonical_sha256(package.model_dump(mode="json"))
    assert build_execution_contract(package, config(task)) == contract
    save_design_package(package, tmp_path / "package.json")
    assert load_design_package(tmp_path / "package.json") == package


@pytest.mark.parametrize("form", ["model", "json", "json_path", "yaml", "yml_path"])
def test_input_formats(form, tmp_path):
    source = ontology()
    if form == "json":
        source = source.model_dump_json()
    elif form == "yaml":
        source = to_linkml_yaml(source)
    elif form.endswith("_path"):
        path = tmp_path / ("ontology.json" if form == "json_path" else "ontology.yml")
        path.write_text(source.model_dump_json() if form == "json_path" else to_linkml_yaml(source), encoding="utf-8")
        source = str(path)
    path = tmp_path / "agreement.json"
    path.write_text(json.dumps(agreement()), encoding="utf-8")
    assert build_design_package(ontology=source, design_agreement=path).approved_inputs == ["x"]


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "ranking"])
def test_chronological_recipe_preserves_clocks_and_history_whitelist(task):
    agreed = {**agreement(), "feature_available_on": {"x": "published"}}
    package = build_design_package(ontology=to_linkml_yaml(ontology()), design_agreement=agreed)
    settings = config(task)
    settings.pop("confirmation_fraction")
    settings.update(split_mode="chronological", origin_col="origin", target_on_col="target_on",
                    history_policy="rolling_observed", history_feature_cols=["x"], holdout_start="2025-01-10",
                    folds=[dict(fold_id="search", train_end="2025-01-02", validation_start="2025-01-03", validation_end="2025-01-04")],
                    confirmation_folds=[dict(fold_id="confirm", train_end="2025-01-05", validation_start="2025-01-06", validation_end="2025-01-07")])
    parsed = referee.parse_recipe(execution_contract_to_referee_recipe(build_execution_contract(package, settings)))
    assert parsed.history_policy == "rolling_observed"
    assert parsed.history_feature_cols == ("x",)
    assert parsed.feature_available_on == {"x": "published"}
    assert parsed.confirmation_folds[0].fold_id == "confirm"


def test_explicit_inputs_cannot_relabel_late_measurements_or_clocks_as_static():
    catalog = ontology().model_dump(mode="json")
    props = {prop["name"]: prop for prop in catalog["entities"][0]["properties"]}
    props["late"].update(availability="static", availability_basis="Known only after the decision.")
    props["published"]["data_type"] = "timestamp"
    agreed = agreement()
    agreed["approved_inputs"] += ["published", "row_id"]

    package = build_design_package(ontology=ServiceOntology.model_validate(catalog), design_agreement=agreed)

    assert package.approved_inputs == ["x"]
    assert {"late", "leaky_alias", "published", "row_id"} <= set(package.excluded_inputs)


def test_existing_consultation_handoff_column_references_compile():
    from test_consultation_design_binding import evidence, package as bound_artifacts

    accepted = evidence()
    catalog = ServiceOntology.model_validate(bound_artifacts(accepted)["ontology"])
    package = build_design_package(ontology=to_linkml_yaml(catalog), design_agreement=accepted["handoff"])
    assert package.decision_grain == "item and day"
    assert package.decision_time == "07:00 Asia/Seoul"
    assert package.approved_inputs == ["count", "prior"]
    assert package.outcome_columns == ["resolved"]
    assert package.rejected_sources == ["unverified-calendar"]
    settings = {**config("binary"), "target_col": "resolved"}
    contract = build_execution_contract(package, settings)
    assert contract.capacity == 3 and contract.miss_cost == 4.0 and contract.false_alarm_cost == 1.0
    assert referee.parse_recipe(execution_contract_to_referee_recipe(contract)).feature_cols == ("count", "prior")


@pytest.mark.parametrize("track", ["rule_first", "blocked_needs_data"])
def test_non_model_tracks_stop_before_ontology_read(track):
    with pytest.raises(ValueError, match="recommended_track"):
        build_design_package(ontology="not an ontology", design_agreement={**agreement(), "recommended_track": track})


@pytest.mark.parametrize("column", ["late", "unknown", "excluded", "leaky_alias", "outcome", "missing"])
def test_unapproved_requested_features_are_rejected(column):
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    with pytest.raises(ValueError, match="unapproved"):
        build_execution_contract(package, {**config(), "feature_cols": [column]})


def test_outcome_and_lineage_must_exist():
    with pytest.raises(ValueError, match="outcome_columns"):
        build_design_package(ontology=ontology(), design_agreement={**agreement(), "outcome_columns": ["absent"]})
    with pytest.raises(ValueError, match="outcome_columns"):
        build_design_package(ontology=ontology(), design_agreement={**agreement(), "outcome_columns": ["x"]})
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    with pytest.raises(ValueError, match="target_col"):
        build_execution_contract(package, {**config(), "target_col": "x"})
    document = ontology().model_dump(mode="json")
    document["entities"][0]["properties"][1]["sources"][0]["column"] = "absent"
    with pytest.raises(ValueError, match="lineage"):
        build_design_package(ontology=json.dumps(document), design_agreement=agreement())


def test_rejected_source_and_derived_alias_cannot_bypass_consent():
    document = ontology().model_dump(mode="json")
    document["rejected_sources"] = ["source"]
    package = build_design_package(ontology=json.dumps(document), design_agreement=agreement())
    assert package.approved_inputs == []
    assert "source" in package.rejected_sources


@pytest.mark.parametrize("reverse", [True, False])
def test_direct_source_alias_cannot_launder_late_data(reverse):
    document = ontology().model_dump(mode="json")
    properties = document["entities"][0]["properties"]
    properties.insert(0, dict(name="alias", data_type="number", meaning="Alias", availability="static",
                              role="input", sources=[{"table_id": "source", "column": "late"}]))
    if reverse:
        properties.reverse()
    agreed = agreement()
    agreed["approved_inputs"].append("alias")
    package = build_design_package(ontology=json.dumps(document), design_agreement=agreed)
    assert package.approved_inputs == ["x"]


def test_external_consent_rejection_flows_through_lineage():
    document = ontology().model_dump(mode="json")
    document["external_references"] = [dict(reference_id="weather", name="Weather", url="urn:weather",
                                            status="reference_only", rationale="Context", join_or_blocker="Unapproved")]
    document["inventory"].append(dict(table_id="external", source_url="urn:weather", asset="weather.csv", table="weather",
                                      status="documented", grain="day", external_reference_id="weather",
                                      columns=[dict(name="temperature", data_type="number", meaning="Temperature")]))
    document["entities"][0]["properties"].extend([
        dict(name="temperature", data_type="number", meaning="Temperature", role="input", availability="static",
             sources=[{"table_id": "external", "column": "temperature"}]),
        dict(name="weather_alias", data_type="number", meaning="Derived weather", role="input", availability="static",
             derived_from=[{"entity_id": "rows", "property": "temperature"}], transformation="copy"),
    ])
    agreed = agreement()
    agreed["approved_inputs"].extend(["temperature", "weather_alias"])
    agreed["rejected_external_tables"] = ["external"]
    package = build_design_package(ontology=json.dumps(document), design_agreement=agreed)
    assert package.approved_inputs == ["x"]
    assert {"temperature", "weather_alias"} <= set(package.excluded_inputs)


@pytest.mark.parametrize("field,value", [("decision_time", "Later"), ("decision_grain", "other"),
                                        ("feature_available_on", {"x": "invented_clock"})])
def test_config_cannot_override_agreement(field, value):
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    with pytest.raises(ValueError, match="override"):
        build_execution_contract(package, {**config(), field: value})


@pytest.mark.parametrize("field", ["ontology", "agreement", "ontology_sha256", "agreement_sha256", "approved_inputs", "decision_time"])
def test_tampered_saved_package_is_rejected(field, tmp_path):
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    path = save_design_package(package, tmp_path / "package.json")
    value = json.loads(path.read_text(encoding="utf-8"))
    if field == "ontology":
        value[field]["service_name"] = "Tampered"
    elif field == "agreement":
        value[field]["decision_time"] = "After outcome"
    elif field.endswith("sha256"):
        value[field] = "f" * 64
    elif field == "approved_inputs":
        value[field].append("late")
    else:
        value[field] = "After outcome"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError):
        load_design_package(path)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "ranking"])
@pytest.mark.parametrize("scope", ["search_only", "development_excluding_confirmation"])
def test_static_confirmation_never_enters_final_fit(task, scope):
    document = config(task)
    document["final_fit_scope"] = scope
    recipe = referee.parse_recipe(document)
    labels = document.get("classes", list(range(3)))
    frame = pd.DataFrame({"outcome": [labels[i % len(labels)] for i in range(120)],
                          "x": range(120), "group": [i // 3 for i in range(120)]}, index=range(1000, 1120))
    confirmation, = make_confirmation_folds(frame, recipe)
    train = final_training(frame, recipe)
    assert set(train.index).isdisjoint(confirmation.evaluation.index)
    assert set(train.index) == set(confirmation.train.index)
    assert len(train) + len(confirmation.evaluation) == len(frame)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "ranking"])
def test_frozen_model_and_baselines_receive_only_search_rows(task, monkeypatch):
    from harness.model_lab.kitchen import KitchenBatchResult

    document = {**config(task), "feature_cols": ["x"]}
    if task == "binary":
        document["threshold_policy"] = "bayes_cost"
    recipe = referee.parse_recipe(document)
    labels = document.get("classes", list(range(3)))
    frame = pd.DataFrame({"outcome": [labels[i % len(labels)] for i in range(120)],
                          "x": range(120), "group": [i // 3 for i in range(120)]})
    confirmation, = make_confirmation_folds(frame, recipe)
    expected = set(confirmation.train.x)
    seen = []
    original_rules = referee._fit_rules

    def check_rules(recipe, train):
        assert set(train.x) == expected
        seen.append("rules")
        return original_rules(recipe, train)

    def check_fit(source, inputs, batches, recipe, *, timeout):
        train, context = inputs
        assert set(train.x) == expected
        assert set(train.x).isdisjoint(confirmation.evaluation.x)
        assert context["history_df"] is None
        seen.append("model")
        if task == "multiclass":
            predictions = [np.full((len(batch), len(recipe.classes)), 1 / len(recipe.classes)) for batch, _ in batches]
        else:
            predictions = [np.zeros(len(batch)) for batch, _ in batches]
        return KitchenBatchResult(predictions, b"checked-model", 0.0)

    monkeypatch.setattr(referee, "_fit_rules", check_rules)
    monkeypatch.setattr(referee, "_fit_candidate", check_fit)
    baseline = "class_prior" if task in {"binary", "multiclass"} else "constant_mean"
    snapshots, error, _ = referee._freeze_state(
        "unused", frame, recipe, {"all_features": ("x",)}, "all_features", baseline, None, "deploy_ml",
    )
    assert seen == ["rules", "model"]
    assert snapshots["model.joblib"] == b"checked-model" and error == 0.0


@pytest.mark.parametrize("scope,expected", [("search_only", [0, 1, 2, 3, 4]),
                                          ("development_excluding_confirmation", [0, 1, 2, 3, 4, 7, 8])])
def test_chronological_confirmation_is_excluded(scope, expected):
    document = config()
    document.pop("confirmation_fraction")
    document.update(split_mode="chronological", origin_col="origin", target_on_col="target_on",
                    holdout_start="2025-01-10", final_fit_scope=scope,
                    folds=[dict(fold_id="search", train_end="2025-01-02", validation_start="2025-01-03", validation_end="2025-01-04")],
                    confirmation_folds=[dict(fold_id="confirm", train_end="2025-01-05", validation_start="2025-01-06", validation_end="2025-01-07")])
    recipe = referee.parse_recipe(document)
    frame = pd.DataFrame({"origin": pd.date_range("2025-01-01", periods=10, tz="UTC"),
                          "target_on": pd.date_range("2025-01-01", periods=10, tz="UTC"), "outcome": range(10)})
    assert final_training(frame, recipe).index.tolist() == expected


def test_history_only_and_publication_clocks_are_not_normal_inputs():
    agreed = {**agreement(), "history_only_inputs": ["late"], "feature_available_on": {"late": "published"}}
    package = build_design_package(ontology=ontology(), design_agreement=agreed)
    assert package.history_only_inputs == ["late"]
    assert package.approved_inputs == ["x"]
    with pytest.raises(ValueError):
        build_execution_contract(package, {**config(), "history_feature_cols": ["late"]})


def test_shared_task_contract_and_prediction_validation():
    spec = spec_data("multiclass")
    spec["families"] = ["logistic", "lightgbm"]
    assert LabSpec.model_validate(spec).task == "multiclass"
    with pytest.raises(ValueError):
        PredictionSpec(task="binary", output_kind="probability", primary_metric="brier", classes=["one"])
    with pytest.raises(ValueError):
        referee.parse_recipe({**config(), "final_fit_scope": "all_development"})


@pytest.mark.parametrize("existing_directory", [True, False])
def test_cli_build_contract(tmp_path, capsys, existing_directory):
    paths = {"ontology": tmp_path / "ontology.yaml", "agreement": tmp_path / "agreement.json", "config": tmp_path / "config.json"}
    paths["ontology"].write_text(to_linkml_yaml(ontology()), encoding="utf-8")
    paths["agreement"].write_text(json.dumps(agreement()), encoding="utf-8")
    paths["config"].write_text(json.dumps(config()), encoding="utf-8")
    output = tmp_path / "built"
    if existing_directory:
        output.mkdir()
    args = ["model-lab", "build-contract", "--output", str(output)]
    for name, path in paths.items():
        args.extend(["--" + name, str(path)])
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "built"
    package = load_design_package(output / "design_package.json")
    contract = ExecutionContract.model_validate_json((output / "execution_contract.json").read_text(encoding="utf-8"))
    recipe = json.loads((output / "recipe.json").read_text(encoding="utf-8"))
    assert referee.parse_recipe(recipe).feature_cols == tuple(package.approved_inputs)
    assert recipe == execution_contract_to_referee_recipe(contract)


def test_cli_build_package_needs_no_split_or_config(tmp_path, capsys):
    source = tmp_path / "ontology.json"
    source.write_text(ontology().model_dump_json(), encoding="utf-8")
    agreed = tmp_path / "agreement.json"
    agreed.write_text(json.dumps(agreement()), encoding="utf-8")
    output = tmp_path / "built"
    args = ["model-lab", "build-package", "--ontology", str(source), "--agreement", str(agreed),
            "--output", str(output)]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert list(output.iterdir()) == [output / "design_package.json"]
    assert summary["files"]["design_package"] == str(output / "design_package.json")
    assert load_design_package(output / "design_package.json").approved_inputs == ["x"]
    assert main(args) == 2


def test_execution_projects_ontology_types_and_objective():
    document = ontology().model_dump(mode="json")
    document["entities"][0]["properties"][1]["data_type"] = "String"
    package = build_design_package(ontology=json.dumps(document), design_agreement=agreement())
    settings = {**config(), "row_id_col": "row_id", "objective_spec": {"metric_id": "rmse"},
                "feature_subsets": {"signal": ["x"]},
                "slice_specs": [{"slice_id": "known", "column": "x", "op": "eq", "value": "001"}]}
    contract = build_execution_contract(package, settings)
    recipe = execution_contract_to_referee_recipe(contract)
    assert recipe["contract_id"] == contract.contract_id
    assert recipe["column_types"] == {"outcome": "number", "row_id": "identifier", "x": "string"}
    assert recipe["objective_spec"] == {"metric_id": "rmse", "params": {}}
    assert contract.prediction_spec.primary_metric == "rmse"
    assert recipe["feature_subsets"] == {"signal": ["x"]}
    assert recipe["slice_specs"] == settings["slice_specs"]
    with pytest.raises(ValueError, match="ontology column_types"):
        build_execution_contract(package, {**settings, "column_types": {"x": "integer"}})
    with pytest.raises(ValueError, match="selected features"):
        build_execution_contract(package, {**settings, "feature_subsets": {"bad": ["excluded"]}})


def test_static_default_screen_folds_and_optional_evidence_fields():
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    settings = {**config(), "screen_fold_ids": ["fold-3"], "feature_subsets": None, "slice_specs": None}
    del settings["n_splits"]
    contract = build_execution_contract(package, settings)
    recipe = execution_contract_to_referee_recipe(contract)
    assert contract.screen_fold_ids == ["fold-3"]
    assert referee.parse_recipe(recipe).n_splits == 3
    assert "feature_subsets" not in recipe and "slice_specs" not in recipe


def test_ranking_objective_sets_registered_capacity():
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    settings = config("ranking")
    del settings["capacity"]
    settings["objective_spec"] = {"metric_id": "ndcg", "params": {"capacity": 4}}
    contract = build_execution_contract(package, settings)
    assert contract.capacity == contract.prediction_spec.capacity == 4
    assert contract.objective_spec.params == {"k": 4}
    assert referee.parse_recipe(execution_contract_to_referee_recipe(contract)).capacity == 4
    with pytest.raises(ValueError, match="capacity must agree"):
        build_execution_contract(package, {**settings, "capacity": 3})
    assert build_execution_contract(package, config("ranking")).objective_spec is None


def test_binary_costs_match_explicit_and_legacy_objectives():
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    settings = {**config("binary"), "objective_spec": {"metric_id": "avg_decision_cost", "params": {
        "miss_cost": 4, "false_alarm_cost": 2,
    }}}
    contract = build_execution_contract(package, settings)
    assert (contract.miss_cost, contract.false_alarm_cost) == (4., 2.)
    assert contract.prediction_spec.primary_metric == "avg_decision_cost"
    with pytest.raises(ValueError, match="miss_cost must agree"):
        build_execution_contract(package, {**settings, "miss_cost": 3.})
    legacy = build_execution_contract(package, {**config("binary"), "gate_metric": "avg_decision_cost"})
    assert legacy.objective_spec is None and legacy.prediction_spec.primary_metric == "avg_decision_cost"
    assert execution_contract_to_referee_recipe(legacy)["gate_metric"] == "avg_decision_cost"


@pytest.mark.parametrize("labels", [[0, 1], [False, True], ["001", "1"]])
def test_execution_preserves_registered_class_label_types(labels):
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    contract = build_execution_contract(package, {**config("binary"), "classes": labels})
    recipe = execution_contract_to_referee_recipe(contract)
    for expected, actual in zip(labels, referee.parse_recipe(recipe).classes, strict=True):
        assert type(expected) is type(actual) and expected == actual


def test_rolling_history_policy_and_optional_whitelist():
    agreed = {**agreement(), "history_only_inputs": ["late"], "feature_available_on": {"late": "published"}}
    package = build_design_package(ontology=ontology(), design_agreement=agreed)
    settings = dict(
        **{key: value for key, value in config().items() if key != "confirmation_fraction"},
        origin_col="origin", target_on_col="target_on", holdout_start="2025-01-10",
        folds=[dict(train_end="2025-01-02", validation_start="2025-01-03", validation_end="2025-01-04")],
    )
    settings["split_mode"] = "chronological"
    with pytest.raises(ValueError, match="requires history_policy"):
        build_execution_contract(package, {**settings, "history_feature_cols": ["x"]})
    default = build_execution_contract(package, settings)
    assert "history_policy" not in execution_contract_to_referee_recipe(default)
    rolling = build_execution_contract(package, {**settings, "feature_cols": ["x", "late"],
                                                "history_policy": "rolling_observed"})
    recipe = execution_contract_to_referee_recipe(rolling)
    assert recipe["history_policy"] == "rolling_observed"
    assert "history_feature_cols" not in recipe
    assert recipe["feature_available_on"] == {"late": "published"}
    with pytest.raises(ValueError, match="unapproved"):
        build_execution_contract(package, {**settings, "feature_cols": ["x", "late"],
                                           "history_policy": "rolling_observed", "history_feature_cols": []})


@pytest.mark.parametrize("mode", ["rejected", "not_joined", "not_accepted", "rejected_identifier"])
@pytest.mark.parametrize("feature", ["late", "leaky_alias"])
def test_rolling_history_cannot_launder_blocked_sources(mode, feature):
    document = ontology().model_dump(mode="json")
    late_source = dict(table_id="delayed", source_url="urn:delayed", asset="delayed.csv", table="delayed",
                       status="documented", grain="row",
                       columns=[dict(name="late", data_type="number", meaning="Late measurement")])
    if mode == "rejected":
        document["rejected_sources"] = ["urn:delayed"]
    else:
        late_source["external_reference_id"] = "delayed-provider"
        document["external_references"] = [dict(
            reference_id="delayed-provider", name="Delayed provider", url="urn:delayed-provider",
            status="candidate" if mode == "not_joined" else "joined", rationale="Context",
            join_or_blocker="Unapproved for this design", source_identifiers=["provider-alias"],
        )]
        if mode != "not_joined":
            late_source.update(status="profiled", rows=1, sha256="b" * 64)
            document["external_references"][0].update(evidence="Checked", license="Open", relationship_ids=["join"])
            document["relationships"] = [dict(
                relationship_id="join", from_entity="rows", to_entity="rows", meaning="Aligned rows",
                cardinality="1:1", status="validated", evidence="Same record", keys=[
                    {"from_property": "row_id", "to_property": "late"},
                ],
            )]
        if mode == "rejected_identifier":
            document["rejected_sources"] = ["provider-alias"]
    original = document["inventory"][0]
    original["columns"] = [column for column in original["columns"] if column["name"] != "late"]
    document["inventory"].append(late_source)
    properties = {prop["name"]: prop for prop in document["entities"][0]["properties"]}
    properties["late"]["sources"] = [{"table_id": "delayed", "column": "late"}]
    properties["leaky_alias"]["availability"] = "after_outcome"
    agreed = {**agreement(), "history_only_inputs": [feature], "feature_available_on": {feature: "published"}}
    if mode in {"not_joined", "rejected_identifier"}:
        agreed["accepted_external_tables"] = ["delayed"]
    package = build_design_package(ontology=json.dumps(document), design_agreement=agreed)
    assert package.history_only_inputs == []
    with pytest.raises(ValueError, match="unapproved"):
        build_execution_contract(package, {**config(), "feature_cols": ["x", feature],
                                           "history_policy": "rolling_observed", "history_feature_cols": [feature],
                                           "feature_available_on": {feature: "published"}})


def test_consultation_handoff_derived_clock_and_standard_public_connectors():
    catalog = ServiceOntology.model_validate(dict(
        service_id="transit",
        service_name="Transit",
        scope="Real-data handoff pattern",
        external_references=[
            dict(reference_id="pub-holidays", name="Public Holidays", url="urn:holidays",
                 status="joined", connector="public_holidays", rationale="Calendar", join_or_blocker="Joined",
                 license="Public domain", evidence="Verified federal schedule",
                 relationship_ids=["pub-holidays-rel"]),
        ],
        relationships=[
            dict(relationship_id="pub-holidays-rel", from_entity="service_day", to_entity="holidays_entity",
                 keys=[{"from_property": "service_date", "to_property": "is_public_holiday"}],
                 meaning="Service day to holiday", cardinality="N:1", status="validated",
                 temporal_condition="ASOF published_at < origin", evidence="Verified join"),
        ],
        inventory=[
            dict(table_id="daily", source_url="urn:daily", asset="daily.csv", table="daily",
                 status="documented", grain="day",
                 columns=[dict(name=n, data_type="number", meaning=n)
                          for n in ("service_date", "rail_boardings", "bus", "day_type")]),
            dict(table_id="holidays", source_url="urn:holidays", asset="holidays.csv", table="holidays",
                 status="profiled", grain="day", external_reference_id="pub-holidays",
                 rows=365, sha256="b" * 64, kind="table", license="Public domain",
                 columns=[dict(name="is_public_holiday", data_type="number", meaning="Holiday")]),
        ],
        entities=[
            dict(entity_id="service_day", description="Service day", grain="day", status="materialized",
                 key=["service_date"],
                 properties=[
                     dict(name="service_date", data_type="date", meaning="Date", availability="known_in_advance",
                          sources=[{"table_id": "daily", "column": "service_date"}]),
                     dict(name="weekday", data_type="number", meaning="Weekday", availability="known_in_advance",
                          derived_from=[{"entity_id": "service_day", "property": "service_date"}], transformation="weekday"),
                     dict(name="bus_published_at", data_type="timestamp", meaning="Bus clock", availability="after_outcome",
                          derived_from=[{"entity_id": "service_day", "property": "service_date"}], transformation="plus3d"),
                     dict(name="rail_boardings", data_type="number", meaning="Target", availability="after_outcome",
                          sources=[{"table_id": "daily", "column": "rail_boardings"}]),
                     dict(name="bus", data_type="number", meaning="Historic bus", availability="after_outcome",
                          sources=[{"table_id": "daily", "column": "bus"}]),
                     dict(name="day_type", data_type="string", meaning="Unknown timing", availability="unknown",
                          sources=[{"table_id": "daily", "column": "day_type"}]),
                 ]),
            dict(entity_id="holidays_entity", description="Holidays", grain="day", status="materialized",
                 key=["is_public_holiday"],
                 properties=[
                     dict(name="is_public_holiday", data_type="number", meaning="Holiday", availability="known_in_advance",
                          sources=[{"table_id": "holidays", "column": "is_public_holiday"}]),
                 ]),
        ],
    ))
    wrapped_agreement = dict(
        schema_version="consultation-design-requirements.v1",
        handoff=dict(
            recommended_track="reframed_prediction",
            proposed_grain="One row per service date",
            decision_terms=dict(
                decision_time="17:00 America/Chicago",
                accepted_external_tables=[],
                rejected_external_tables=[],
                signal_columns=[{"table_id": "daily", "column": "service_date"}],
                outcome_columns=[{"table_id": "daily", "column": "rail_boardings"}],
            ),
        ),
    )
    package = build_design_package(ontology=to_linkml_yaml(catalog), design_agreement=wrapped_agreement)
    assert {"weekday", "is_public_holiday"} <= set(package.approved_inputs)
    assert {"bus", "bus_published_at", "day_type", "rail_boardings"} <= set(package.excluded_inputs)
    settings = dict(
        task="regression",
        target_col="rail_boardings",
        split_mode="chronological",
        row_id_col="service_date",
        origin_col="origin",
        target_on_col="target_on",
        feature_cols=["weekday", "is_public_holiday", "bus"],
        history_policy="rolling_observed",
        history_feature_cols=["bus"],
        feature_available_on={"is_public_holiday": "holiday_published_at", "bus": "bus_published_at"},
        holdout_start="2025-01-10",
        holdout_sha256="a" * 64,
        gate={"mean_max": 100.0, "worst_max": 200.0, "min_gain": 0.0},
        folds=[dict(fold_id="s1", train_end="2025-01-02", validation_start="2025-01-03", validation_end="2025-01-04")],
        confirmation_folds=[dict(fold_id="c1", train_end="2025-01-05", validation_start="2025-01-06", validation_end="2025-01-07")],
    )
    contract = build_execution_contract(package, settings)
    parsed = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    assert parsed.feature_cols == ("weekday", "is_public_holiday", "bus")
    assert parsed.history_feature_cols == ("bus",)
    assert parsed.feature_available_on == {"is_public_holiday": "holiday_published_at", "bus": "bus_published_at"}
    # Unknown-availability columns remain strictly blocked even as history features.
    with pytest.raises(ValueError, match="unapproved"):
        build_execution_contract(package, {**settings, "feature_cols": ["weekday", "day_type"], "history_feature_cols": ["day_type"], "feature_available_on": {"day_type": "bus_published_at"}})
    # Inventing a clock for a non-public, non-history column remains blocked.
    with pytest.raises(ValueError, match="override"):
        build_execution_contract(package, {**settings, "feature_available_on": {"weekday": "invented_clock", "bus": "bus_published_at"}})
