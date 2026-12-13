"""A separately agreed development study cannot change the main evaluation or release a model."""

from pathlib import Path
from time import monotonic

from .._artifact_io import read_json
from ..broker.service import BrokerError
from .._pipeline_partition import group_development_copies, index_observations, partition_dataset
from . import _referee_data as rd
from .design_package import build_execution_contract, execution_contract_to_referee_recipe
from .orchestration.journal import atomic_json
from .orchestration.policy import DesignBudget
from .split_designer import _outcome_components


def _remaining(budget, states, seconds, tokens):
    """Charge all earlier attempts, including those before a primary recovery."""
    changes = dict(search_only=True, reserve_finalization=False, allow_library_install=False)
    counters = {"max_candidates": "candidate_attempts", "max_screen_attempts": "screen_attempts",
                "max_turns": "turns", "max_explore_turns": "explore_turns",
                "max_failed_attempts": "failed_attempts", "max_inspect_turns": "inspect_turns"}
    for limit, key in counters.items():
        maximum = getattr(budget, limit)
        if maximum is not None:
            changes[limit] = max(0, maximum - sum(state[key] for state in states))
    if budget.max_runtime_seconds is not None:
        changes["max_runtime_seconds"] = budget.max_runtime_seconds - seconds
    if budget.max_tokens is not None:
        changes["max_tokens"] = budget.max_tokens - tokens
    if any(changes.get(limit, 1) <= 0 for limit in (
        "max_turns", "max_candidates", "max_failed_attempts", "max_runtime_seconds", "max_tokens",
    )):
        return None
    return budget.model_copy(update=changes)


def _prepare(package, primary, rows, reference, folder, min_train, min_eval):
    """Revalidate the target with original lineage, restricting rows to the primary Search sample."""
    target = reference["column"]
    features = primary.feature_cols
    if (target == primary.target_col or target in features or target not in rows
            or reference["table_id"] != primary.target_source.table_id):
        raise ValueError("Alternative target is outside the approved scope.")
    projected = rows[[*features, target]]
    if projected[target].isna().any() or projected[target].nunique() < 2:
        raise ValueError("Incomplete outcome evidence.")
    folder.mkdir(parents=True)
    source = folder / "search_source.csv"
    projected.to_csv(source, index=False, mode="x")
    # The nested reservation is a real disjoint partition of the already open
    # rows. Its private parts are never scored, even if the new model qualifies.
    reserved = partition_dataset(source, folder, target=target, task="regression", split_mode="kfold",
                                 duplicate_group_columns=features)
    data = group_development_copies(index_observations(reserved))
    options = dict(task="regression", target_col=target, target_source=reference,
                   feature_cols=features, split_mode="kfold", n_splits=primary.n_splits,
                   confirmation_fraction=primary.confirmation_fraction, seed=primary.seed,
                   holdout_sha256=data.holdout_sha256, holdout_identity_sha256=reserved.holdout_sha256,
                   duplicate_unit_col=data.metadata.get("duplicate_unit_col"),
                   objective_spec=primary.objective_spec, screen_fold_ids=primary.screen_fold_ids,
                   timeout=primary.timeout)
    contract = build_execution_contract(package, options)
    recipe = rd.parse_recipe(execution_contract_to_referee_recipe(contract))
    search = rd.prepare_frame(data.development_path, recipe, search_only=True)
    # A nested sample has fewer independent units. Keep the approved metric and
    # training minimum, but rebuild the fold plan before trying a model.
    units, _ = rd._split_units(search, recipe)
    count = min(primary.n_splits, len(units) // max(1, min_eval))
    if count < 2 or _outcome_components(search, recipe, min_rows=min_train):
        raise ValueError("Insufficient independent validation or outcome reconstructed by inputs.")
    if count != primary.n_splits:
        screens = [f"fold-{1 + round((int(fid[5:]) - 1) * (count - 1) / (primary.n_splits - 1))}"
                   for fid in primary.screen_fold_ids]
        options.update(n_splits=count, screen_fold_ids=list(dict.fromkeys(screens)))
        contract = build_execution_contract(package, options)
        recipe = rd.parse_recipe(execution_contract_to_referee_recipe(contract))
        search = rd.prepare_frame(data.development_path, recipe, search_only=True)
    if any(len(f.train) < min_train or len(f.evaluation) < min_eval for f in rd.make_folds(search, recipe)):
        raise ValueError("Insufficient independent validation rows.")
    atomic_json(folder / "execution_contract.json", contract.model_dump(mode="json"))
    atomic_json(folder / "partition.json", data.metadata)
    return contract, data.development_path


def verified_comparison(state, selected_bundle_id, metric):
    """Report measured references together, keeping the strongest benchmark as the gate."""
    best, = [c for c in state["candidates"] if c["bundle_id"] == selected_bundle_id]
    evidence = best["search"]
    if not evidence["search_qualified"] or not all(evidence["gates"][k] for k in ("leakage", "reproducibility")):
        raise ValueError("Alternative selection lacks verified development evidence.")
    rule = evidence["strongest_baseline"]
    scores = {name: values[metric] for name, values in evidence["baselines"].items()}
    baseline = scores.pop(rule)
    return dict(metric=metric, score=evidence["metrics"][metric], rule=rule, baseline=baseline,
                other_baselines=scores)


def investigate(package, primary, development, directory: Path, *, make_controller, budget, primary_state,
                elapsed, extra_tokens, min_train, min_eval):
    """Only the approved alternative columns can enter a separate Search run."""
    refs = (package.decision_terms or {}).get("alternative_outcomes") or []
    if not refs:
        return []
    budget = budget or DesignBudget()
    started = monotonic()
    states = [primary_state]
    studies = []
    supported = (
        primary.task == "regression" and primary.split_mode == "kfold" and primary.target_source
        and primary.prediction_spec.primary_metric in {"mae", "rmse"}
        and not (primary.rule_baselines or primary.categorical_rule_baselines or primary.slice_specs
                 or primary.gate or primary.secondary_gates or primary.auxiliary_target_cols)
    )
    rows = None
    for index, ref in enumerate(refs):
        study = dict(target=ref["column"], status="unsupported")
        studies.append(study)
        if not supported:
            continue
        folder = directory / str(index + 1)
        spent = sum(sum(s["token_usage"].values()) for s in states) + extra_tokens
        left = _remaining(budget, states, elapsed + monotonic() - started, spent)
        if left is None:
            study.update(status="budget")
            continue
        try:
            if rows is None:
                recipe = rd.parse_recipe(execution_contract_to_referee_recipe(primary))
                rows = rd.prepare_frame(development, recipe, search_only=True)
            contract, data = _prepare(package, primary, rows, ref, folder, min_train, min_eval)
        except (ValueError, KeyError, TypeError):
            study.update(status="insufficient")
            continue
        left = _remaining(budget, states, elapsed + monotonic() - started, spent)
        if left is None:
            study.update(status="budget")
            continue
        run = folder / "run"
        try:
            result = make_controller(left).run(package, contract, data, run)
        except (ValueError, BrokerError) as error:
            # Do not jeopardize the primary report or start more work with
            # unknown usage after a rejected request. Only a type is public.
            study.update(status="unavailable", error_type=type(error).__name__)
            studies.extend(dict(target=item["column"], status="unavailable") for item in refs[index + 1:])
            break
        state = read_json(run / "orchestration_state.json")
        states.append(state)
        if result["confirmation_attempts"] or state["confirmation"] is not None:
            raise ValueError("Separate research must remain development-only.")
        study.update(status=result["status"], contract_id=contract.contract_id,
                     completed=result["candidate_attempts"], tokens=result["tokens_used"])
        if result["status"] == "search_only" and result.get("selected_bundle_id"):
            selected = result["selected_bundle_id"]
            study.update(selected_bundle_id=selected,
                         **verified_comparison(state, selected, contract.prediction_spec.primary_metric))
    return studies
