"""Outcome-blind split design and compilation, without live provider requests."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import pytest

from harness.broker.release import PromptRelease, split_design_instruction
from harness.broker.transport import ScriptedTransport
from harness.cli import main
from harness.contracts.modeling import ObjectiveSpec
from harness.model_lab import _referee_data, referee
from harness.model_lab.design_package import (
    ExecutionContract, build_design_package, build_execution_contract,
    execution_contract_to_referee_recipe, save_design_package,
)
from harness.model_lab.split_designer import (
    FoldWindowSpec, SplitPlanProposal, UnresolvedEvaluationCriteria, build_split_metadata, decode_split_plan,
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
    result.update(split_mode="chronological", origin_col="origin", target_on_col="target_on", feature_cols=["x"], seed=19,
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
    if result["objective_spec"] is not None:
        result["objective_spec"] = json.dumps(result["objective_spec"])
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
    plan.slice_specs = [{"slice_id": "known-x", "column": "x", "op": "is_missing", "value": None}]
    assert decode_split_plan(wire(plan)) == plan.model_dump(mode="json")


@pytest.mark.parametrize("encoded", ["[]", "null", "{'python': {}}", '{} trailing', '{"bad": 4}', {}])
def test_wire_decode_rejects_invalid_map(encoded):
    raw = wire(chronological_plan())
    raw["temporal_rule_baselines"] = encoded
    with pytest.raises(ValueError):
        decode_split_plan(raw)


def test_wire_requires_all_fields_and_rejects_extras():
    raw = wire(chronological_plan())
    for name in raw.keys() - {"slice_specs"}:
        with pytest.raises(ValueError):
            decode_split_plan({key: value for key, value in raw.items() if key != name})
    raw.pop("slice_specs")
    assert decode_split_plan(raw)["slice_specs"] is None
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


def test_fixed_split_exposes_only_registered_mode_and_does_not_mutate_other_requests():
    available = split_plan_wire_schema()["properties"]["split_mode"]["enum"]
    for mode in available:
        assert split_plan_wire_schema(mode)["properties"]["split_mode"]["enum"] == [mode]
    assert len(available) > 1 and split_plan_wire_schema()["properties"]["split_mode"]["enum"] == available
    with pytest.raises(ValueError, match="Invalid fixed split mode"):
        split_plan_wire_schema("unsupported")


def test_proposal_cannot_change_registered_split_mode(package, frame):
    settings = {**chronological_config(), "split_mode": "group_kfold"}
    with pytest.raises(ValueError, match="fixed_split_mode_mismatch"):
        validate_split_plan(chronological_plan(), frame, package, settings)


def test_original_holdout_digest_stays_in_the_host_recipe(package, frame, tmp_path):
    original_holdout = tmp_path / "original.csv"
    original_holdout.write_bytes(b"origin,target_on,x,outcome\n2025-01-01,2025-01-01,1,2\n")
    identity = sha256(original_holdout.read_bytes()).hexdigest()
    settings = {**chronological_config(), "holdout_identity_sha256": identity}
    development = tmp_path / "development.csv"
    frame.loc[frame.origin < "2025-01-01"].to_csv(development, index=False)
    transport = RecordingTransport([wire(chronological_plan())])
    result = design_splits_with_llm(transport, package=package, data_path=development, base_config=settings,
                                    prompts_dir=PROMPTS)
    document = result["recipe"]
    assert document["holdout_identity_sha256"] == identity
    assert referee.parse_recipe(document).holdout_digests == (settings["holdout_sha256"], identity)
    assert identity not in transport.contexts[0].messages[-1][1]

    with pytest.raises(ValueError, match="matches the sealed holdout"):
        design_splits_with_llm(None, package=package, data_path=original_holdout, base_config=settings,
                               prompts_dir=PROMPTS)


def test_referee_locks_original_holdout_and_exact_evaluation_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path))
    original, materialized, alternative, unrelated = "b" * 64, "c" * 64, "a" * 64, "d" * 64
    document = {"task": "regression", "target_col": "target", "split_mode": "kfold",
                "holdout_sha256": materialized, "holdout_identity_sha256": original}
    parsed = referee.parse_recipe(document)
    referee._register_recipe(parsed, document, "development")
    referee._register_recipe(parsed, document, "development")
    variant = {**document, "holdout_sha256": alternative}
    with pytest.raises(ValueError, match="already has a different preregistered referee recipe"):
        referee._register_recipe(referee.parse_recipe(variant), variant, "development")
    assert not (tmp_path / "preregistrations" / f"{alternative}.json").exists()

    referee._claim_confirmation(parsed)
    assert referee._confirmation_is_claimed(referee.parse_recipe(variant))

    def ticket(content, identity=None):
        return referee.HoldoutTicket("manifest", content, None, "recipe", "model", identity)

    seal = ticket(materialized, original).claim()
    assert seal["holdout_identity_sha256"] == original
    for repeated in (ticket(alternative, original), ticket(materialized, unrelated), ticket(original)):
        with pytest.raises(ValueError, match="already been claimed"):
            repeated.claim()
    assert not (tmp_path / "holdouts" / f"{alternative}.json").exists()
    assert "holdout_identity_sha256" not in ticket(alternative).claim()


def test_history_clocks_preserved_and_holdout_rows_excluded(frame):
    agreed = {**agreement(), "feature_available_on": {"x": "published"}}
    package = build_design_package(ontology=ontology(), design_agreement=agreed)
    settings = {**chronological_config(), "history_policy": "rolling_observed", "history_feature_cols": ["x"],
                "feature_available_on": {"x": "published"}}
    frame["published"] = frame["origin"]
    frame["outcome"] = frame["outcome"].astype(object)
    frame.loc[frame.origin >= "2025-01-01", "outcome"] = "sealed-invalid-target"
    contract = validate_split_plan(chronological_plan(), frame, package, settings)
    assert referee.parse_recipe(execution_contract_to_referee_recipe(contract)).history_enabled
    assert contract.history_feature_cols == ["x"]
    assert contract.feature_available_on == {"x": "published"}


def test_explicit_history_opt_out_reaches_the_referee(package, frame):
    settings = {**chronological_config(), "history_policy": None}
    contract = validate_split_plan(chronological_plan(), frame, package, settings)
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    assert contract.history_policy is None
    assert not recipe.history_enabled


def test_split_uses_registered_cohort_boundary(package, frame):
    plan = chronological_plan()
    for fold in [*plan.folds, *plan.confirmation_folds]:
        fold.embargo_days = 2
    frame["cohort"] = frame["target_on"] = frame["origin"] + pd.Timedelta(days=1)
    frame["outcome"] = frame["outcome"].astype(object)
    frame.loc[frame["cohort"] >= plan.holdout_start, "outcome"] = "sealed-target"
    contract = validate_split_plan(plan, frame, package, {**chronological_config(),
                                   "cohort_on_col": "cohort", "cohort_max_lead_days": 1})
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    assert recipe.cohort_column == "cohort" and recipe.cohort_max_lead_days == 1


def test_utc_order_and_no_seasonal_requirement(package, frame):
    plan = chronological_plan()
    # A short-span plan is legal: representativeness is the LLM's responsibility.
    plan.folds = [window("short", "2023-03-31T23:00:00+09:00", "2023-04-01", "2023-04-07")]
    plan.screen_fold_ids = ["short"]
    validate_split_plan(plan, frame, package, chronological_config())
    plan.folds[0].train_end = "2023-03-31T23:00:00-09:00"
    with pytest.raises(ValueError, match="invalid_fold_order"):
        validate_split_plan(plan, frame, package, chronological_config())


def test_missing_agreed_gate_remains_empty(package, frame):
    settings = chronological_config()
    settings.pop("gate")
    contract = validate_split_plan(chronological_plan(), frame, package, settings)
    assert contract.gate == {}


@pytest.mark.parametrize("task,mode", [("regression", "group_kfold"), ("binary", "stratified_kfold"),
                                       ("regression", "kfold"), ("multiclass", "stratified_kfold"),
                                       ("ranking", "group_kfold")])
def test_nonchronological_compiles_and_splits(package, task, mode):
    plan = SplitPlanProposal(split_mode=mode, n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-1", "fold-3"], rule_baselines=["x"],
                             rationale="Independent units.")
    settings = {**config(task), "split_mode": mode}
    if mode == "kfold":
        settings["group_col"] = None
    labels = settings.get("classes", range(200))
    rule_values = [0.1, 0.9] if task == "binary" else labels
    data = pd.DataFrame({"x": [rule_values[i % len(rule_values)] for i in range(200)],
                         "group": [i % 20 for i in range(200)],
                         "outcome": [labels[i % len(labels)] for i in range(200)]})
    contract = validate_split_plan(plan, data, package, settings)
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    assert recipe.rule_baselines == ("x",)
    prepared = _referee_data.prepare_frame(data, recipe)
    confirmation = _referee_data.make_confirmation_folds(prepared, recipe)[0]
    search = _referee_data.make_folds(confirmation.train, recipe)
    assert len(search) == 3
    for fold in search:
        assert set(fold.train.index).isdisjoint(fold.evaluation.index)
        assert set(fold.evaluation.index).isdisjoint(confirmation.evaluation.index)


def test_static_group_count_is_checked_after_confirmation(package):
    plan = SplitPlanProposal(split_mode="group_kfold", n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-1"], rationale="Independent groups.")
    data = pd.DataFrame({"x": range(120), "group": [i % 3 for i in range(120)], "outcome": range(120)})
    with pytest.raises(ValueError, match="insufficient_fold_rows"):
        validate_split_plan(plan, data, package, config())


def test_static_split_ignores_excluded_post_outcome_date():
    catalog = ontology()
    catalog.excluded_inputs.append("reservation_status_date")
    package = build_design_package(ontology=catalog, design_agreement=agreement())
    assert "reservation_status_date" in package.excluded_inputs
    settings = {**config("binary"), "feature_cols": ["x"]}
    plan = SplitPlanProposal(split_mode="stratified_kfold", n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-1"], rationale="Independent bookings.")
    csv_data = ("x,outcome,reservation_status_date\n" + "1,no,2015-07-01\n2,yes,2015-07-02\n" * 60).encode()

    contract = validate_split_plan(plan, csv_data, package, settings)
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    prepared = _referee_data.prepare_frame(csv_data, recipe)
    assert len(prepared) == 120
    assert _referee_data.all_feature_subsets(prepared, recipe)["all_features"] == ("x",)


@pytest.mark.parametrize("split_mode", ["kfold", "stratified_kfold"])
@pytest.mark.parametrize("registration", [
    pytest.param(None, id="omitted"),
    pytest.param({"feature_cols": []}, id="empty"),
    pytest.param({"feature_cols": ["x", "booking_date"]}, id="feature"),
    pytest.param({"feature_subsets": {"dated": ["booking_date"]}}, id="subset"),
    pytest.param({"rule_baselines": ["booking_date"]}, id="rule"),
    pytest.param({"categorical_rule_baselines": ["booking_date"]}, id="categorical_rule"),
    pytest.param({"group_col": "booking_date"}, id="group"),
    pytest.param({"row_id_col": "booking_date"}, id="row_id"),
])
def test_static_split_rejects_active_dates(split_mode, registration):
    data = pd.DataFrame({"x": [1, 2], "outcome": ["no", "yes"], "booking_date": ["2015-07-01", "2015-07-02"]})
    settings = {**config("binary"), "split_mode": split_mode}
    if registration is not None:
        settings = {**settings, "feature_cols": ["x"], **registration}

    recipe = referee.parse_recipe(settings)
    with pytest.raises(ValueError, match=r"^Dated tables require split_mode='chronological'\.$"):
        _referee_data.prepare_frame(data, recipe)


def test_static_rejects_folds_below_row_minimum(package):
    plan = SplitPlanProposal(split_mode="kfold", n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-1"], rationale="Independent rows.")
    data = pd.DataFrame({"x": range(30), "outcome": range(30)})
    with pytest.raises(ValueError, match="insufficient_fold_rows"):
        validate_split_plan(plan, data, package, {**config(), "split_mode": "kfold", "group_col": None})


def test_static_classification_requires_classes_in_each_partition(package):
    plan = SplitPlanProposal(split_mode="kfold", n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-1"], rationale="Independent rows.")
    data = pd.DataFrame({"x": range(120), "outcome": ["yes"] + ["no"] * 119})
    with pytest.raises(ValueError, match="insufficient_fold_classes"):
        validate_split_plan(plan, data, package, {**config("binary"), "split_mode": "kfold"})


def test_static_split_uses_the_referees_csv_types(package):
    plan = SplitPlanProposal(split_mode="stratified_kfold", n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-1"], rationale="Stratified rows.")
    data = pd.DataFrame({"x": range(120), "outcome": ["001", "1"] * 60})
    settings = {**config("binary"), "classes": ["001", "1"]}
    contract = validate_split_plan(plan, data.to_csv(index=False).encode(), package, settings)
    assert contract.classes == ["001", "1"]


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


def test_static_contract_and_split_designer_reject_explicit_windows(package):
    settings = {**config(), "folds": [{"fold_id": "legacy-window"}]}
    plan = SplitPlanProposal(split_mode="group_kfold", n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-2"], rationale="Independent groups.")
    with pytest.raises(ValueError, match="folds requires split_mode='chronological'"):
        build_execution_contract(package, settings)
    with pytest.raises(ValueError, match="contract_validation_failed"):
        validate_split_plan(plan, pd.DataFrame(), package, settings)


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


@pytest.mark.parametrize("chronological", [False, True])
def test_registered_plan_recompiles_identically_without_new_proposals(package, frame, tmp_path, chronological):
    if chronological:
        plan = chronological_plan()
        plan.slice_specs = [{"slice_id": "busy", "column": "x", "op": "eq", "value": 1}]
        plan.objective_spec = ObjectiveSpec(metric_id="mae")
        settings = chronological_config()
    else:
        plan = SplitPlanProposal(split_mode="group_kfold", n_splits=3, confirmation_fraction=.2,
                                 screen_fold_ids=["fold-1"], slice_specs=[], rationale="Independent groups.")
        settings = config()
        frame = frame.drop(columns=["origin", "target_on"])
    path = tmp_path / "development.csv"
    frame.to_csv(path, index=False)
    kw = dict(package=package, data_path=path, base_config=settings, prompts_dir=PROMPTS)
    original = design_splits_with_llm(RecordingTransport([wire(plan)]), **kw)
    saved = json.loads(json.dumps(original["plan"], sort_keys=True))
    transport = RecordingTransport([])
    replay = design_splits_with_llm(transport, registered_plan=saved, **kw)
    assert replay == {**original, "attempts": 0}
    assert saved == original["plan"] and not transport.contexts

    with pytest.raises(ValueError, match="insufficient_fold_rows"):
        design_splits_with_llm(transport, registered_plan=saved, min_train_rows=len(frame), **kw)
    saved["screen_fold_ids"] = ["not-registered"]
    with pytest.raises(ValueError, match="invalid_screen_fold_ids"):
        design_splits_with_llm(transport, registered_plan=saved, **kw)
    assert not transport.contexts


def test_split_metadata_preserves_lexical_query_ids(package, tmp_path):
    plan = SplitPlanProposal(split_mode="group_kfold", n_splits=2, confirmation_fraction=.25,
                             screen_fold_ids=["fold-2"], rationale="Keep full query lists.")
    data = tmp_path / "ranking.csv"
    groups = ["NA", "NULL", "N/A", "001"]
    pd.DataFrame({"x": range(12), "group": groups * 3, "outcome": range(12)}).to_csv(data, index=False)
    transport = RecordingTransport([wire(plan)])

    result = design_splits_with_llm(transport, package=package, data_path=data, base_config=config("ranking"),
                                    prompts_dir=PROMPTS, min_train_rows=1, min_val_rows=1)

    assert result["metadata"]["n_groups"] == 4
    assert result["metadata"]["min_group_rows"] == result["metadata"]["max_group_rows"] == 3


def test_split_metadata_accepts_mixed_iso_origins(package):
    frame = pd.DataFrame({"origin": ["2025-01-01", "2025-01-02T12:00:00Z"]})
    metadata = build_split_metadata(frame, package, origin_col="origin")
    assert metadata["distinct_origins"] == 2
    assert metadata["span_days"] == 1.5


def test_regression_terms_reach_split_and_lock_weighted_cost_rules_and_slices(frame, tmp_path):
    frame["day_kind"] = frame.origin.dt.dayofweek.ge(5).map({True: "weekend", False: "weekday"})
    frame["service_date"] = frame.origin.dt.strftime("%Y-%m-%d")
    catalog = ontology().model_dump(mode="json")
    for column in (dict(name="day_kind", data_type="string", meaning="Weekend or weekday"),
                   dict(name="service_date", data_type="date", meaning="Known scheduled service date")):
        catalog["inventory"][0]["columns"].append(column)
        catalog["entities"][0]["properties"].append(dict(
            column, availability="static", role="input", sources=[{"table_id": "source", "column": column["name"]}],
        ))
    decision = {
        "comparison": "Use the last week and same weekday averages, with a weekday/weekend lookup.",
        "error_importance": "Too few staff leave visitors waiting.",
        "error_asymmetry": "Underpredicting costs three times as much as overpredicting (3:1).",
        "critical_slices": ["Weekends"],
    }
    handoff = {
        "customer_brief": "Estimate daily demand before opening to schedule staff.",
        "recommended_track": "predictive_modeling",
        "proposed_direction": "Predict how many visitors to prepare for.",
        "proposed_grain": "row",
        "accepted_terms": ["Check weekend demand separately."],
        "decision_terms": {**decision, "internal_note": "private-annotation"},
    }
    features = ["x", "day_kind", "service_date"]
    package = build_design_package(ontology=json.dumps(catalog), design_agreement={
        **agreement(), "approved_inputs": features, "handoff": handoff,
    })
    plan = chronological_plan()
    plan.slice_specs = [{"slice_id": "weekends", "column": "day_kind", "op": "eq", "value": "weekend"}]
    plan.categorical_rule_baselines = ["day_kind"]
    plan.temporal_rule_baselines = {"last_week": {"operation": "lag", "periods": 7},
                                    "same_weekday": {"operation": "same_weekday_mean", "periods": 4}}
    plan.objective_spec = ObjectiveSpec(metric_id="asymmetric_cost", params={"under_cost": 3, "over_cost": 1})
    transport = RecordingTransport([wire(plan)])
    path = tmp_path / "split.csv"
    frame.to_csv(path, index=False)

    result = design_splits_with_llm(
        transport, package=package, data_path=path, prompts_dir=PROMPTS,
        base_config={**chronological_config(), "feature_cols": features, "history_policy": "rolling_observed"},
    )

    payload = json.loads(transport.contexts[0].messages[-1][1])
    assert payload["consultation"] == {**handoff, "decision_terms": decision}
    assert payload["base_config"]["feature_cols"] == result["recipe"]["feature_cols"] == features
    assert "private-annotation" not in json.dumps(payload)
    assert "918273645" not in json.dumps(payload)
    for key in ("slice_specs", "categorical_rule_baselines", "temporal_rule_baselines", "objective_spec"):
        assert result["plan"][key] == result["recipe"][key] == plan.model_dump(mode="json")[key]
    assert result["recipe"]["history_policy"] == "rolling_observed"


def test_agreed_classification_metric_and_split_survive_a_conflicting_proposal(tmp_path):
    terms = {"prediction_kind": "category", "preserve_class_ratio": True,
             "objective_spec": {"metric_id": "accuracy"}}
    package = build_design_package(ontology=ontology(), design_agreement={**agreement(), "decision_terms": terms})
    path = tmp_path / "samples.csv"
    options = config("multiclass")
    options.pop("split_mode")
    options["gate"] = {}
    pd.DataFrame({"x": range(150), "outcome": options["classes"] * 50}).to_csv(path, index=False)
    plan = SplitPlanProposal(split_mode="stratified_kfold", n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-1"], rationale="Same class proportions.",
                             objective_spec=ObjectiveSpec(metric_id="macro_f1"))
    wrong = plan.model_copy(update={"split_mode": "kfold"})
    transport = RecordingTransport([wire(wrong), wire(plan)])
    result = design_splits_with_llm(transport, package=package, data_path=path, base_config=options,
                                    prompts_dir=PROMPTS, max_attempts=2)
    assert result["attempts"] == 2
    for item in (result["recipe"], result["plan"]):
        assert item["split_mode"] == "stratified_kfold"
        assert item["objective_spec"]["metric_id"] == "accuracy"
    with pytest.raises(UnresolvedEvaluationCriteria):
        design_splits_with_llm(RecordingTransport([]), package=package, data_path=path,
                               base_config={**options, "split_mode": "chronological"}, prompts_dir=PROMPTS)


def test_outcome_reconstruction_uses_complete_vectors_and_ignores_history():
    from types import SimpleNamespace
    from harness.model_lab.split_designer import _outcome_components

    data = pd.DataFrame({"first": range(40), "second": [i % 4 for i in range(40)]})
    data["total"] = data["first"] + data["second"]
    data["duplicate"] = data["prior"] = data["timed"] = data["total"]
    recipe = SimpleNamespace(target_col="total", feature_cols=["first", "second", "duplicate", "prior", "timed"],
                             history_feature_cols=["prior"], feature_available_on={"timed": "released"})
    assert _outcome_components(data, recipe, min_rows=20) == ["duplicate", "first", "second"]
    data.loc[1, "second"] += 1
    assert _outcome_components(data, recipe, min_rows=20) == ["duplicate"]
    assert not _outcome_components(data.iloc[:10], recipe, min_rows=20)


def test_typed_regression_costs_lock_the_objective_without_llm_guesswork(frame, tmp_path):
    costs = {"under_cost": 3.0, "over_cost": 1.0}
    package = build_design_package(ontology=ontology(), design_agreement={**agreement(), "decision_terms": costs})
    objective = {"metric_id": "asymmetric_cost", "params": costs}
    assert build_execution_contract(package, config()).objective_spec.model_dump() == objective
    plan = chronological_plan()
    inverted = plan.model_copy(update={"objective_spec": ObjectiveSpec(
        metric_id="asymmetric_cost", params={"under_cost": 1., "over_cost": 3.},
    )})
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    transport = RecordingTransport([wire(inverted), wire(plan)])
    result = design_splits_with_llm(transport, package=package, data_path=path, base_config=chronological_config(),
                                    prompts_dir=PROMPTS, max_attempts=2)
    first, retry = [json.loads(context.messages[-1][1]) for context in transport.contexts]
    assert first["consultation"]["decision_terms"] == costs
    assert "under_cost" in retry["validation_error"]
    assert result["recipe"]["objective_spec"] == objective
    assert result["contract"].prediction_spec.primary_metric == "asymmetric_cost"


@pytest.mark.parametrize("fixed", [
    {"objective_spec": {"metric_id": "mae"}},
    {"gate_metric": "mae"},
    {"gate_metric": "mae", "objective_spec": {"metric_id": "asymmetric_cost",
                                             "params": {"under_cost": 1, "over_cost": 1}}},
])
def test_unit_costs_accept_fixed_mae_without_a_retry(frame, tmp_path, fixed):
    terms = {"under_cost": 1., "over_cost": 1., "error_asymmetry": "과소·과대 비용 1:1"}
    package = build_design_package(ontology=ontology(), design_agreement={**agreement(), "decision_terms": terms})
    settings = {**chronological_config(), **fixed}
    original = deepcopy(settings), package.model_dump_json()
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    transport = RecordingTransport([wire(chronological_plan())])
    result = design_splits_with_llm(transport, package=package, data_path=path, base_config=settings,
                                    prompts_dir=PROMPTS)
    assert len(transport.contexts) == result["attempts"] == 1
    request = json.loads(transport.contexts[0].messages[-1][1])
    assert set(request["objective_options"]) == {"mae"}
    assert request["base_config"]["objective_spec"] == result["plan"]["objective_spec"] == {
        "metric_id": "mae", "params": {}}
    assert result["contract"].prediction_spec.primary_metric == "mae"
    assert result["recipe"]["objective_spec"] == result["plan"]["objective_spec"]
    assert result["recipe"]["gate"] == settings["gate"]
    assert (settings, package.model_dump_json()) == original


def test_agreed_cost_spec_and_mae_config_keep_the_registered_gate(frame):
    objective = {"metric_id": "asymmetric_cost", "params": {"under_cost": 1, "over_cost": 1}}
    package = build_design_package(ontology=ontology(), design_agreement={
        **agreement(), "decision_terms": {"objective_spec": objective, "gate_metric": "asymmetric_cost"},
    })
    settings = {**chronological_config(), "objective_spec": {"metric_id": "mae"}}
    contract = validate_split_plan(chronological_plan(), frame, package, settings)
    assert contract.gate_metric == contract.prediction_spec.primary_metric == "asymmetric_cost"
    assert contract.objective_spec.model_dump() == objective


@pytest.mark.parametrize("costs,metric", [((3, 1), "mae"), ((2, 2), "mae"), ((1, 1), "rmse")])
def test_locked_regression_conflict_never_calls_split_designer(frame, tmp_path, costs, metric):
    terms = {"under_cost": costs[0], "over_cost": costs[1]}
    package = build_design_package(ontology=ontology(), design_agreement={**agreement(), "decision_terms": terms})
    settings = {**chronological_config(), "objective_spec": {"metric_id": metric}}
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    transport = RecordingTransport([])
    with pytest.raises(UnresolvedEvaluationCriteria, match="under_cost") as error:
        design_splits_with_llm(transport, package=package, data_path=path, base_config=settings, prompts_dir=PROMPTS)
    assert "실행 설정" in error.value.limitations[0]
    assert not transport.contexts


@pytest.mark.parametrize("description", ["과소 비용 3배", "Under:over = 3:1", "3 versus 1", "비용 비율 1:1"])
def test_old_numeric_costs_do_not_silently_default_to_mae(frame, description):
    package = build_design_package(ontology=ontology(), design_agreement={
        **agreement(), "decision_terms": {"error_asymmetry": description},
    })
    with pytest.raises(UnresolvedEvaluationCriteria, match="asymmetric_cost"):
        validate_split_plan(chronological_plan(), frame, package, chronological_config())


def test_critical_slice_must_match_visible_search_evaluation_data(frame, tmp_path):
    package = build_design_package(ontology=ontology(), design_agreement={
        **agreement(), "decision_terms": {"critical_slices": ["Busy", "Quiet"]},
    })
    plan = chronological_plan()
    plan.slice_specs = [{"slice_id": "busy", "column": "x", "op": "eq", "value": 1}]
    with pytest.raises(UnresolvedEvaluationCriteria, match="critical_slices"):
        validate_split_plan(plan, frame, package, chronological_config())
    plan.slice_specs.append({"slice_id": "quiet", "column": "x", "op": "eq", "value": 0})
    frame.loc[frame.origin.dt.year == 2024, "x"] = 0  # Only Confirmation has the requested value.
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(UnresolvedEvaluationCriteria) as error:
        design_splits_with_llm(RecordingTransport([wire(plan)]), package=package, data_path=path,
                               base_config=chronological_config(), prompts_dir=PROMPTS, max_attempts=1)
    assert "중요 구간" in error.value.limitations[0]
    # An advisory comparison cannot change the main population or claim a missing diagnostic.
    reviewed = design_splits_with_llm(RecordingTransport([wire(plan), wire(plan)]),
        package=package, data_path=path, base_config=chronological_config(), prompts_dir=PROMPTS,
        max_attempts=2, allow_diagnostic_gaps=True)
    assert reviewed["attempts"] == 2 and reviewed["contract"].primary_slice_id is None
    assert "Quiet" in reviewed["metadata"]["deployment_conditions"][0]
    assert reviewed["recipe"]["slice_specs"] == plan.slice_specs
    frame.loc[frame.origin.dt.month == 4, "x"] = 0
    assert validate_split_plan(plan, frame, package, chronological_config()).slice_specs == plan.slice_specs


def test_binary_customer_cost_cannot_be_changed_by_split_designer(frame, tmp_path):
    frame = frame.loc[:, ["x", "outcome"]].copy()
    frame["outcome"] = ["no", "yes"] * (len(frame) // 2) + ["no"] * (len(frame) % 2)
    terms = {"comparison": "Prioritize cases by the approved group rule.", "error_asymmetry": "A miss costs five times more.",
             "miss_cost": 5, "false_alarm_cost": 1}
    package = build_design_package(ontology=ontology(), design_agreement={**agreement(), "decision_terms": terms})
    plan = SplitPlanProposal(
        split_mode="stratified_kfold", n_splits=3, confirmation_fraction=.2, screen_fold_ids=["fold-1"],
        categorical_rule_baselines=["x"], rationale="Score the current rule by decision cost.",
        objective_spec=ObjectiveSpec(metric_id="avg_decision_cost", params={"miss_cost": 5, "false_alarm_cost": 1}),
    )
    bad = plan.model_copy(update={"objective_spec": ObjectiveSpec(metric_id="avg_decision_cost",
                                                                   params={"miss_cost": 1, "false_alarm_cost": 1})})
    transport = RecordingTransport([wire(bad), wire(plan)])
    path = tmp_path / "split.csv"
    frame.to_csv(path, index=False)

    result = design_splits_with_llm(transport, package=package, data_path=path, prompts_dir=PROMPTS,
                                    base_config=config("binary"), max_attempts=2)

    request, retry = (json.loads(context.messages[-1][1]) for context in transport.contexts)
    assert request["consultation"]["decision_terms"] == terms
    assert request["base_config"]["miss_cost"] == 5 and request["base_config"]["false_alarm_cost"] == 1
    assert retry["validation_error"] == "contract_validation_failed: miss_cost must agree with objective_spec."
    assert result["recipe"]["objective_spec"] == plan.objective_spec.model_dump(mode="json")
    assert result["recipe"]["miss_cost"] == 5 and result["recipe"]["false_alarm_cost"] == 1
    assert result["recipe"]["categorical_rule_baselines"] == ["x"]


def test_split_cannot_select_a_target_column_for_slice(package, frame):
    plan = chronological_plan()
    plan.slice_specs = [{"slice_id": "high_demand", "column": "outcome", "op": "gt", "value": 1}]
    with pytest.raises(ValueError, match="contract_validation_failed"):
        validate_split_plan(plan, frame, package, chronological_config())


@pytest.mark.parametrize("lock_source", ["config", "agreement"])
def test_split_cannot_override_registered_slice_specs(package, frame, lock_source):
    locked = [{"slice_id": "registered", "column": "x", "op": "eq", "value": 1}]
    settings = chronological_config()
    if lock_source == "config":
        settings["slice_specs"] = locked
    else:
        package = build_design_package(ontology=ontology(), design_agreement={
            **agreement(), "decision_terms": {"slice_specs": locked},
        })
    plan = chronological_plan()
    plan.slice_specs = []
    assert validate_split_plan(plan, frame, package, settings).slice_specs == locked


def test_primary_population_is_agreed_before_design_and_checked_on_search_only(package, frame):
    settings = {**chronological_config(), "primary_slice_id": "finals"}
    registered = [{"slice_id": "finals", "column": "x", "op": "eq", "value": 1}]
    plan = chronological_plan()
    plan.slice_specs = registered
    with pytest.raises(UnresolvedEvaluationCriteria, match="before split design"):
        validate_split_plan(plan, frame, package, settings)
    package = build_design_package(ontology=ontology(), design_agreement={
        **agreement(), "decision_terms": {"primary_slice_id": "finals", "slice_specs": registered},
    })
    plan.slice_specs = None
    frame.loc[frame.origin >= "2024-01-01", "x"] = 0
    contract = validate_split_plan(plan, frame, package, chronological_config())
    assert execution_contract_to_referee_recipe(contract)["primary_slice_id"] == "finals"
    frame.loc[frame.origin >= "2023-10-01", "x"] = 0
    with pytest.raises(UnresolvedEvaluationCriteria, match="primary slice"):
        validate_split_plan(plan, frame, package, settings)


def test_primary_slice_requires_both_classes_for_roc_auc(package):
    frame = pd.DataFrame({"x": [0, 1] * 200, "outcome": ["no", "yes"] * 200})
    settings = dict(config("binary"), feature_cols=["x"], primary_slice_id="finals",
                    slice_specs=[{"slice_id": "finals", "column": "x", "op": "eq", "value": 1}],
                    objective_spec={"metric_id": "roc_auc", "params": {}},
                    gate={"mean_min": .5, "worst_min": .3, "min_gain": 0.})
    plan = SplitPlanProposal(split_mode="stratified_kfold", n_splits=3, confirmation_fraction=.2,
                             screen_fold_ids=["fold-1"], rule_baselines=[], rationale="Stratified rows.")
    with pytest.raises(UnresolvedEvaluationCriteria, match="both classes"):
        validate_split_plan(plan, frame, package, settings)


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
    assert json.loads(transport.contexts[0].schema_json) == split_plan_wire_schema("chronological")


def test_retry_reports_unapproved_slice_without_private_values(package, frame, tmp_path):
    bad = chronological_plan()
    bad.slice_specs = [{"slice_id": "unapproved", "column": "outcome", "op": "eq", "value": "private-operand"}]
    repaired = chronological_plan()
    repaired.slice_specs = [{"slice_id": "approved", "column": "x", "op": "eq", "value": 1}]
    transport = RecordingTransport([wire(bad), wire(repaired)])
    data = tmp_path / "private-slice-data.csv"
    frame.to_csv(data, index=False)

    result = design_splits_with_llm(transport, package=package, data_path=data,
                                    base_config=chronological_config(), prompts_dir=PROMPTS)

    retry = transport.contexts[1].messages[-1][1]
    assert json.loads(retry)["validation_error"] == (
        "contract_validation_failed: Search slices require approved predictor columns."
    )
    for private in ("private-operand", "918273645", "private-group", data.name):
        assert private not in retry
    assert result["attempts"] == 2
    assert result["recipe"]["slice_specs"] == repaired.slice_specs


def test_retry_projects_schema_field_without_dynamic_error_location(package, frame, tmp_path):
    proposal = wire(chronological_plan())
    invalid = {**proposal, "objective_spec": json.dumps({
        "metric_id": "asymmetric_cost", "params": {"private-parameter-key": "private-parameter-value"},
    })}
    transport = RecordingTransport([invalid, proposal])
    data = tmp_path / "development.csv"
    frame.to_csv(data, index=False)

    design_splits_with_llm(transport, package=package, data_path=data,
                           base_config=chronological_config(), prompts_dir=PROMPTS)

    retry = transport.contexts[1].messages[-1][1]
    assert json.loads(retry)["validation_error"] == "contract_validation_failed: Invalid field objective_spec."
    assert "private-parameter" not in retry


def test_retry_reports_frame_error_without_raw_csv_target(package, frame, tmp_path):
    frame["outcome"] = "private-nonnumeric-target"
    data = tmp_path / "development.csv"
    frame.to_csv(data, index=False)
    transport = RecordingTransport([wire(chronological_plan())] * 2)

    with pytest.raises(ValueError, match="Regression and ranking targets must be numerical"):
        design_splits_with_llm(transport, package=package, data_path=data, base_config=chronological_config(),
                               prompts_dir=PROMPTS, max_attempts=2)

    retry = transport.contexts[1].messages[-1][1]
    assert json.loads(retry)["validation_error"] == (
        "contract_validation_failed: Regression and ranking targets must be numerical."
    )
    assert "private-nonnumeric-target" not in retry


@pytest.mark.parametrize("categorical_rules", [[], ["age"]], ids=["omit-raw-rule", "use-categorical-rule"])
def test_retry_rejects_binary_raw_age_rule(tmp_path, categorical_rules):
    catalog = ontology().model_dump(mode="json")
    age = dict(name="age", data_type="number", meaning="Age in years")
    catalog["inventory"][0]["columns"].append(age)
    catalog["entities"][0]["properties"].append({
        **age, "availability": "static", "role": "input", "sources": [{"table_id": "source", "column": "age"}],
    })
    package = build_design_package(ontology=json.dumps(catalog),
                                   design_agreement={**agreement(), "approved_inputs": ["age"]})
    data = tmp_path / "data.csv"
    pd.DataFrame({"age": [29, 47, 58, 74] * 30, "outcome": ["no", "yes"] * 60}).to_csv(data, index=False)
    bad = SplitPlanProposal(split_mode="stratified_kfold", n_splits=3, confirmation_fraction=.2,
                            screen_fold_ids=["fold-1"], rule_baselines=["age"], rationale="Stratified rows.")
    repaired = bad.model_copy(update={"rule_baselines": [], "categorical_rule_baselines": categorical_rules})
    transport = RecordingTransport([wire(bad), wire(repaired)])

    result = design_splits_with_llm(transport, package=package, data_path=data,
                                    base_config=config("binary"), prompts_dir=PROMPTS, max_attempts=2)

    assert result["attempts"] == 2
    initial, retry = [json.loads(context.messages[-1][1]) for context in transport.contexts]
    assert "validation_error" in retry
    feedback = json.dumps({key: value for key, value in retry.items() if key not in initial})
    for hint in ("age", "rule_baselines", "[0, 1]", "categorical_rule_baselines", "rule_baselines: []"):
        assert hint in feedback
    for document in (result["plan"], result["recipe"]):
        assert document["rule_baselines"] == []
        assert document["categorical_rule_baselines"] == categorical_rules


@pytest.mark.parametrize("task,labels,rule_values", [
    ("binary", ["no", "yes"], [0.0, 1.0]),
    ("multiclass", [1, 2, 3], [1, 2, 3]),
])
def test_raw_rule_validation_excludes_confirmation_and_holdout(package, frame, tmp_path, task, labels, rule_values):
    plan = chronological_plan()
    plan.temporal_rule_baselines = {}
    frame["outcome"] = [labels[i % len(labels)] for i in range(len(frame))]
    frame["x"] = pd.Series([rule_values[i % len(rule_values)] for i in range(len(frame))], dtype=object)
    frame.loc[frame.origin >= plan.confirmation_folds[0].validation_start, "x"] = "reserved-confirmation-value"
    frame.loc[frame.origin >= plan.holdout_start, "x"] = "reserved-holdout-value"
    data = tmp_path / "data.csv"
    frame.to_csv(data, index=False)
    settings = {**chronological_config(), "task": task, "classes": labels, "secondary_gates": {}}

    result = design_splits_with_llm(RecordingTransport([wire(plan)]), package=package, data_path=data,
                                    base_config=settings, prompts_dir=PROMPTS, max_attempts=1)

    assert result["attempts"] == 1
    assert result["recipe"]["rule_baselines"] == ["x"]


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
    archived = PromptRelease.load(PROMPTS, version="2.4.0", revision="prompt-compression.1")
    assert archived.release_id == RELEASE_ID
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
    expected = json.loads(json.dumps(split_plan_wire_schema("chronological")),
                          object_hook=lambda node: {key: value for key, value in node.items() if key != "title"})
    calls = []
    if provider == "openai":
        def create(**kwargs):
            calls.append(kwargs)
            assert kwargs["text"]["format"]["strict"] is True
            assert kwargs["text"]["format"]["schema"] == expected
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
            assert json.loads(schema.read_text(encoding="utf-8")) == expected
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
