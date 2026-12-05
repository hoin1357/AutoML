"""Budgeted model design with promotion gated by the registered referee."""

from dataclasses import dataclass, field
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
from pydantic import ValidationError

from harness.broker import APITransport, RoleContext, provider_schema
from harness.broker.dto import KitchenCandidateDesign
from harness.broker.injection_guard import InjectionBlocked, validate_output
from harness.broker.release import canonical_json, digest, kitchen_model_design_instruction
from harness.service_ontology.catalog import ServiceOntology

from . import kitchen, referee
from ._kitchen_sandbox import installed_runtime_modules
from ._referee_data import all_feature_subsets
from ._referee_metrics import (
    SECONDARY_GATES, _mean, aggregate_folds, bayes_cost_threshold, fit_cost_threshold, lower_is_better, score_fold,
)
from ._standard_families import (
    STANDARD_FAMILIES, build_convex_blend_source, build_standard_family_source, build_wildcard_source, wildcard_kind,
)


_LIBRARIES = ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "catboost", "xgboost", "statsmodels")
_PRIVATE_FIELD = re.compile(
    r"(?:^|_)(?:confirmation|hold_?out|sealed|private|credential|password|token|secret|path|"
    r"samples?|examples?|records?|rows|results?|predictions?|transcript|receipt|sha256|"
    r"missing_rate|null_fraction|observation_period)(?:_|$)", re.I,
)
_RECIPE_FIELDS = (
    "task", "target_col", "split_mode", "gate", "gate_metric", "secondary_gates", "folds",
    "regression_large_shortfall_threshold",
    "n_splits", "seed", "classes", "feature_available_on", "feature_cols", "group_col",
    "origin_col", "target_on_col", "available_on_col", "history_max_origins", "history_policy",
    "history_feature_cols",
    "availability_tier", "conservative_lag_assumption", "rule_baselines",
    "temporal_rule_baselines", "categorical_rule_baselines", "threshold_policy",
    "capacity", "miss_cost", "false_alarm_cost", "calibration_fraction",
)
_ONTOLOGY_FIELDS = (
    "schema_version", "service_id", "service_name", "scope", "inventory", "entities",
    "relationships", "gaps", "actions",
)
_TERM_FIELDS = ("action", "capacity", "comparison", "decision_time", "false_alarm_cost", "keep_original",
                "miss_cost", "original_option")
_COLUMN_FIELDS = ("name", "data_type", "type", "meaning", "nullable", "availability",
                  "availability_basis", "encoding")
_SCORE_FIELDS = (
    "primary_metric", "search_qualified", "status", "metrics", "folds", "worst_fold",
    "error_diagnostics", "strongest_baseline", "secondary_gate_results", "leakage_check",
    "reproducibility", "blend_weights",
)
_REQUIRED_PROBES = frozenset({
    "repeatability_baseline", "future_mutation", "batch_and_other_row_mutation", "training_boundary_mutation",
})
_BASELINE_FORMULAS = {
    "class_prior": "Training class proportions.",
    "majority_class": "Probability one on the most common training class.",
    "group_prior": "Group class counts plus one observation distributed as the global training prior, normalized.",
    "category_prior": "Category class counts plus one observation distributed as the global training prior, normalized. "
                      "Use a separate missing-value category and the global prior for unseen categories.",
    "constant_mean": "Mean training target.",
    "constant_median": "Median training target.",
    "group_mean": "Mean training target within the row's group, with global mean fallback.",
    "group_median": "Median training target within the row's group, with global median fallback.",
    "category_mean": "Mean training target within the row's category, with a separate missing-value category "
                     "and global mean fallback.",
    "category_median": "Median training target within the row's category, with a separate missing-value category "
                       "and global median fallback.",
    "feature": "Direct registered feature prediction, with the training mean or class prior for missing values.",
}
_TEMPORAL_FORMULAS = {
    "lag": "Mean eligible target on the decision date minus {periods} days.",
    "trailing_mean": "Mean of the last {periods} eligible targets in target-time order.",
    "same_weekday_mean": "Mean of the last {periods} eligible targets with the same origin weekday.",
}


@dataclass
class _Candidate:
    id: str
    family: str
    kind: str
    path: Path
    hypothesis: str
    parent_id: str | None = None
    design: dict = field(default_factory=dict)
    search: dict | None = None
    search_dir: Path | None = None

    def label(self):
        return {"candidate_id": self.id, "family_id": self.family, "kind": self.kind, **self.design}


def _metadata_fields(document, fields):
    if not isinstance(document, dict):
        raise ValueError("Production metadata must be a JSON object.")
    return {key: document[key] for key in fields if key in document}


def _scalar_fields(document, fields):
    return {key: value for key, value in _metadata_fields(document, fields).items()
            if value is None or isinstance(value, (str, int, float, bool))}


def _profile_metadata(document):
    profile = _scalar_fields(document, ("schema_version", "artifact_scope"))
    profile["columns"] = [_scalar_fields(column, _COLUMN_FIELDS) for column in document.get("columns", ())]
    profile["tables"] = [
        {
            **_scalar_fields(table, ("table_id", "status", "grain", "time_resolution", "license")),
            "columns": [_scalar_fields(column, _COLUMN_FIELDS) for column in table.get("columns", ())],
        }
        for table in document.get("tables", ())
    ]
    return profile


def _agreement_metadata(agreement):
    public = _scalar_fields(agreement, ("schema_version", "timestamp_trust", "conservative_lag_assumption"))
    for key in ("input_aliases", "historical_aliases", "target_aliases"):
        if isinstance(agreement.get(key), list):
            public[key] = [alias for alias in agreement[key] if isinstance(alias, str)]
    handoff = agreement.get("handoff", {})
    terms = agreement.get("decision_terms", handoff.get("decision_terms", agreement))
    public["decision_terms"] = _scalar_fields(terms, _TERM_FIELDS)
    for key in ("grain_columns", "outcome_columns", "signal_columns"):
        if key in terms:
            public["decision_terms"][key] = [_scalar_fields(column, ("table_id", "column")) for column in terms[key]]
    return public


def _scrub_metadata(value):
    if isinstance(value, dict):
        return {key: _scrub_metadata(child) for key, child in value.items() if not _PRIVATE_FIELD.search(key)}
    if isinstance(value, list):
        return [_scrub_metadata(child) for child in value]
    return value


def _request_metadata(data_profile, ontology, agreement, document, recipe, search, libraries):
    approved_catalog = ServiceOntology.model_validate(ontology).model_dump(mode="json")
    metadata = _scrub_metadata({
        "data_profile": _profile_metadata(data_profile),
        "service_ontology": _metadata_fields(approved_catalog, _ONTOLOGY_FIELDS),
        "design_agreement": _agreement_metadata(agreement),
        "recipe": _metadata_fields(document, _RECIPE_FIELDS),
        "installed_libraries": list(libraries),
    })
    metadata["data_profile"]["search_summary"] = {
        "row_count": len(search),
        "feature_dtypes": {name: str(search[name].dtype) for name in recipe.feature_cols},
        "feature_missing_fraction": {
            name: float(search[name].isna().mean()) for name in recipe.feature_cols
            if name not in recipe.feature_available_on
        },
    }
    try:
        validate_output(metadata, "")
    except InjectionBlocked as exc:
        raise ValueError("Production metadata includes protected or instruction-shaped content.") from exc
    return metadata


def _profile_columns(profile):
    columns = [*profile.get("columns", ())]
    for table in profile.get("tables", ()):
        columns.extend(table.get("columns", ()))
    return columns


def _categorical_features(profile, features):
    nominal = {"bool", "boolean", "categorical", "category", "nominal", "text", "string"}
    named = {
        column.get("name") for column in _profile_columns(profile)
        if any(str(column.get(key, "")).casefold() in nominal for key in ("data_type", "type", "encoding"))
    }
    return tuple(name for name in features if name in named)


def _history_only_features(metadata, recipe, features):
    columns = _profile_columns(metadata["data_profile"])
    columns.extend(
        prop for entity in metadata["service_ontology"].get("entities", ()) for prop in entity.get("properties", ())
    )
    history_only = {
        column["name"] for column in columns if column.get("name") in features
        and column.get("availability") in {"after_outcome", "unknown"}
    }
    if history_only and (recipe.history_policy != "rolling_observed" or not history_only <= recipe.feature_available_on.keys()):
        raise ValueError("Late or unverified features require rolling history and explicit publication clocks.")
    if recipe.history_feature_cols is not None and not history_only <= set(recipe.history_feature_cols):
        raise ValueError("Late or unverified features must be allowed in the registered history whitelist.")
    if history_only & set((*recipe.rule_baselines, *recipe.categorical_rule_baselines)):
        raise ValueError("A same-row baseline cannot use a history-only feature.")
    return tuple(name for name in features if name in history_only)


def _candidate_design_summary(design):
    return design.model_dump(mode="json", exclude={"candidate_pipeline_code", "family_id"})


def _order_key(score, recipe):
    return score if lower_is_better(recipe.task) else -score


def _correlations(errors):
    matrix = {}
    centered = {}
    for name, by_fold in errors.items():
        vector = np.concatenate([np.ravel(values) for values in by_fold])
        scale = np.max(np.abs(vector))
        if scale > 0:
            vector = vector / scale
        vector = vector - vector.mean()
        norm = np.linalg.norm(vector)
        centered[name] = vector / norm if norm > 0.0 else None
    for name, left in centered.items():
        matrix[name] = {
            other: None if left is None or right is None else float(np.clip(left @ right, -1.0, 1.0))
            for other, right in centered.items()
        }
    return matrix


def _half_blend(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.shape != right.shape:
        raise ValueError("Anchor predictions must cover the same rows and classes.")
    return 0.5 * left + 0.5 * right


def _blended_primary(recipe, leader_folds, other_folds):
    primary = referee._primary_metric(recipe)
    scores = []
    for left, right in zip(leader_folds, other_folds, strict=True):
        if primary in ("mae", "brier"):
            # The residual of a convex average is the same average of the residuals.
            errors = _half_blend(left["prediction_errors"], right["prediction_errors"])
            scores.append(_mean(np.abs(errors) if primary == "mae" else np.square(errors)))
            continue
        threshold = None
        if primary == "avg_decision_cost":
            calibration = left["calibration_estimates"]
            if calibration is None:
                threshold = bayes_cost_threshold(recipe.miss_cost, recipe.false_alarm_cost)
            else:
                threshold = fit_cost_threshold(
                    left["calibration_targets"], _half_blend(calibration, right["calibration_estimates"]),
                    recipe.miss_cost, recipe.false_alarm_cost, positive_class=recipe.classes[1],
                )
        scores.append(score_fold(
            recipe.task, left["targets"], _half_blend(left["estimates"], right["estimates"]),
            classes=recipe.classes, threshold=threshold, miss_cost=recipe.miss_cost,
            false_alarm_cost=recipe.false_alarm_cost, capacity=recipe.capacity,
            origins=left["origins"], row_ids=left["row_ids"],
        ))
    if primary in ("mae", "brier"):
        return _mean(scores)
    return aggregate_folds(recipe.task, scores)[primary]


def _select_champions(leaderboard, pair_scores, *, lower_is_better):
    ranked = [row for row in leaderboard if row["status"] == "screened"]
    if len(ranked) < 2:
        return ranked
    sign = 1 if lower_is_better else -1
    # ranked already breaks solo-score ties by candidate ID. min retains that order.
    partner = min(ranked[1:], key=lambda row: sign * pair_scores[row["candidate_id"]])
    selected = [ranked[0], partner]
    for kind in ("tree", "non_tree"):
        if not any(row["kind"] == kind for row in selected):
            diverse = next((row for row in ranked if row["kind"] == kind), None)
            if diverse:
                selected.append(diverse)
    return selected


def _search_result(candidate):
    return {
        **candidate.label(),
        **{key: candidate.search[key] for key in _SCORE_FIELDS if key in candidate.search},
    }


def _scores_only(row):
    return {key: value for key, value in row.items()
            if key not in {"hypothesis", "target_weakness", "expected_gain_note", "error", "failure_context"}}


def _failure_context(exc, phase, started, *, fold_id=None):
    context = getattr(exc, "failure_context", None)
    if context:
        return context
    context = {"phase": phase, "elapsed_seconds": perf_counter() - started}
    if fold_id is not None:
        context["fold_id"] = fold_id
    return context


def _baseline_detail(recipe, name, primary, score):
    key, _, parameter = name.partition(":")
    if key != "temporal":
        formula = _BASELINE_FORMULAS[key]
        if key == "feature" and recipe.task == "multiclass":
            formula = "Assign probability one to the class named by the feature. Use training priors when missing."
        return {"id": name, "metric": primary, "score": score, "formula": formula}
    rule = recipe.temporal_rule_baselines[parameter]
    published = "before" if recipe.history_policy == "rolling_observed" else "by"
    formula = _TEMPORAL_FORMULAS[rule["operation"]].format(periods=rule["periods"])
    formula += (f" Eligible rows are in the same series, with origin and target earlier than the decision origin "
                f"and available {published} it. Fall back to the training median.")
    return {"id": name, "metric": primary, "score": score, "formula": formula, **rule}


def _gate_gaps(recipe, metrics, *, single_fold=False):
    primary = referee._primary_metric(recipe)
    worst = primary if single_fold and recipe.task != "ranking" else referee._worst_metric(recipe)
    direction = "max" if lower_is_better(recipe.task) else "min"
    specs = {
        f"mean_{direction}": (primary, direction), f"worst_{direction}": (worst, direction),
        "min_gain": ("baseline_gain", "min"),
        **{key: SECONDARY_GATES[recipe.task][key] for key in recipe.secondary_gates},
    }
    gaps = {}
    for gate, (metric, direction) in specs.items():
        limit = recipe.gate[gate] if gate in recipe.gate else recipe.secondary_gates[gate]
        value = metrics.get(metric)
        gap = None if value is None else (value - limit if direction == "max" else limit - value)
        gaps[gate] = {"metric": metric, "value": value, "limit": limit, "gap": gap}
    return gaps


def _within_replay_tolerance(value):
    return value is not None and 0 <= value <= kitchen.PARITY_TOLERANCE


def _leakage_and_parity_passed(report):
    leakage = report.get("leakage_check", {})
    replay = report.get("reproducibility", {})
    if (leakage.get("passed") is not True or not _within_replay_tolerance(leakage.get("max_error"))
            or replay.get("passed") is not True or not _within_replay_tolerance(replay.get("max_error"))):
        return False
    observed = {}
    for check in leakage.get("checks", ()):
        if check.get("passed") is not True or not _within_replay_tolerance(check.get("max_error")):
            return False
        observed.setdefault(check["fold_id"], set()).add(check["check"])
    folds = {fold["fold_id"] for fold in report.get("folds", ())}
    return bool(folds) and all(_REQUIRED_PROBES <= observed.get(fold, set()) for fold in folds)


def _strict_gates_passed(recipe, report):
    secondary = report.get("secondary_gate_results", {})
    return (
        _leakage_and_parity_passed(report)
        and all(secondary.get(gate) is True for gate in recipe.secondary_gates)
        and all(entry["gap"] is not None and entry["gap"] <= 0
                for entry in _gate_gaps(recipe, report["metrics"]).values())
    )


def _release_eligible(recipe, report):
    return report is not None and report["search_qualified"] and _strict_gates_passed(recipe, report)


def _broken_passed_secondary_gates(recipe, parent, repair):
    parent_gates = referee._secondary_results(recipe, parent["metrics"])
    repair_gates = referee._secondary_results(recipe, repair["metrics"])
    return [gate for gate, passed in parent_gates.items() if passed and not repair_gates[gate]]


class ProductionOrchestrator:
    """Run a fixed four-stage benchmark and make one staged Confirmation attempt."""

    def __init__(self, transport: APITransport, *, prompts_dir: Path, max_repair_rounds: int = 2,
                 max_wildcard_calls: int = 2, retry_runtime_errors: bool = False,
                 max_total_design_calls: int | None = None):
        if type(max_repair_rounds) is not int or not 0 <= max_repair_rounds <= 5:
            raise ValueError("max_repair_rounds must be an integer between 0 and 5.")
        if type(max_wildcard_calls) is not int or max_wildcard_calls not in (1, 2):
            raise ValueError("max_wildcard_calls must be 1 or 2.")
        if type(retry_runtime_errors) is not bool:
            raise ValueError("retry_runtime_errors must be a boolean.")
        if max_total_design_calls is not None and (type(max_total_design_calls) is not int or max_total_design_calls < 0):
            raise ValueError("max_total_design_calls must be a nonnegative integer or None.")
        self.transport = transport
        self.prompts_dir = Path(prompts_dir)
        self.max_repair_rounds = max_repair_rounds
        self.max_wildcard_calls = max_wildcard_calls
        self.retry_runtime_errors = retry_runtime_errors
        self.max_total_design_calls = max_total_design_calls

    def run(self, recipe_path, development_path, output_dir, *, data_profile, service_ontology, design_agreement):
        document = json.loads(Path(recipe_path).read_text(encoding="utf-8-sig"))
        parsed = referee.parse_recipe(document)
        if not parsed.feature_cols:
            raise ValueError("Production requires an explicit preregistered feature_cols list.")
        if not (parsed.confirmation_folds or parsed.confirmation_fraction is not None):
            raise ValueError("Production requires preregistered Hidden Confirmation.")
        recipe, search = referee.prepare_search_development(recipe_path, development_path)
        features = all_feature_subsets(search, recipe)["all_features"]
        libraries = installed_runtime_modules(_LIBRARIES)
        missing = sorted(set(_LIBRARIES[:-1]) - set(libraries))
        if missing:
            raise ValueError(f"Production sandbox is missing required libraries: {', '.join(missing)}.")
        metadata = _request_metadata(
            data_profile, service_ontology, design_agreement, document, recipe, search, libraries,
        )
        history_features = recipe.history_feature_cols
        if history_features is None:
            history_features = tuple(name for name in features if name in recipe.feature_available_on)
        return _ProductionRun(
            self, recipe, Path(recipe_path), Path(development_path), Path(output_dir).resolve(),
            features, history_features, metadata,
        ).run()


class _ProductionRun:
    def __init__(self, orchestrator, recipe, recipe_path, development_path, output, features, history_features, metadata):
        self.orchestrator = orchestrator
        self.recipe = recipe
        self.recipe_path = recipe_path
        self.development_path = development_path
        self.output = output
        self.features = features
        self.history_features = history_features
        self.categorical_features = _categorical_features(metadata["data_profile"], features)
        self.history_only_features = _history_only_features(metadata, recipe, features)
        self.metadata = metadata
        self.instruction = kitchen_model_design_instruction(orchestrator.prompts_dir, production=True)
        self.schema = canonical_json(provider_schema("kitchen_candidate"))
        self.candidates = {}
        runtime_retries = int(orchestrator.retry_runtime_errors)
        max_repair_calls = max(2, orchestrator.max_repair_rounds) + runtime_retries
        max_design_calls = 1 + max_repair_calls
        self.summary = {
            "schema_version": "production-orchestration.v1",
            "status": "running",
            "transport": orchestrator.transport.run_spec(),
            "request_contract": {"instruction_sha256": digest(self.instruction), "schema_sha256": digest(self.schema)},
            "budget": {
                "max_repair_rounds": orchestrator.max_repair_rounds,
                "max_design_calls": max_design_calls,
                "max_total_design_calls": (max_design_calls if orchestrator.max_total_design_calls is None
                                           else orchestrator.max_total_design_calls),
                "max_repair_calls": max_repair_calls,
                "max_wildcard_calls": orchestrator.max_wildcard_calls,
                "max_runtime_retries": runtime_retries,
            },
            "design_calls": [],
            "approved_features": list(features),
            "categorical_features": list(self.categorical_features),
            "history_only_features": list(self.history_only_features),
            "ready_for_holdout": None,
        }
        if self.recipe.history_feature_cols is not None:
            self.summary["history_feature_cols"] = list(self.recipe.history_feature_cols)

    def _save(self):
        destination = self.output / "orchestration_summary.json"
        pending = destination.with_suffix(".tmp")
        pending.write_text(json.dumps(self.summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
        pending.replace(destination)

    def _add_candidate(self, candidate_id, family, kind, source, *, hypothesis, parent_id=None, design=None):
        kitchen.validate_candidate(source)
        folder = self.output / "candidates" / candidate_id
        folder.mkdir(parents=True)
        path = folder / "candidate_pipeline.py"
        path.write_text(source, encoding="utf-8")
        candidate = _Candidate(candidate_id, family, kind, path, hypothesis, parent_id, design or {})
        self.candidates[candidate_id] = candidate
        return candidate

    def _can_ask(self, stage, *, runtime_retry=False):
        budget = self.summary["budget"]
        calls = self.summary["design_calls"]
        if len(calls) >= budget["max_total_design_calls"]:
            return False
        reserved = budget["max_runtime_retries"]
        ordinary_calls = [call for call in calls if not call.get("runtime_retry")]
        if runtime_retry:
            return stage == "error_driven_repair" and len(calls) - len(ordinary_calls) < reserved
        stage_limit = (budget["max_wildcard_calls"] if stage == "anchor_screen"
                       else budget["max_repair_calls"] - reserved)
        return (len(ordinary_calls) < budget["max_design_calls"] - reserved
                and sum(call["stage"] == stage for call in ordinary_calls) < stage_limit)

    def _ask(self, stage, family, instruction, payload, build=None, *, attempts=(1, 2), runtime_retry=False):
        for attempt in attempts:
            if not self._can_ask(stage, runtime_retry=runtime_retry):
                break
            context = RoleContext(
                (("system", self.instruction + "\n\n" + instruction), ("user", canonical_json(payload))),
                "model_design", KitchenCandidateDesign.__name__, self.schema,
            )
            call = {"stage": stage, "family_id": family, "attempt": attempt,
                    "request_sha256": digest(context.messages), "status": "submitted"}
            if runtime_retry:
                call["runtime_retry"] = True
                self.summary["error_driven_repair"]["retries_used"] += 1
            self.summary["design_calls"].append(call)
            self._save()
            result = self.orchestrator.transport.send(context)
            call.update(provider_status=result.status, provider_request_id=result.provider_request_id,
                        actual_model=result.actual_model, input_tokens=result.input_tokens,
                        output_tokens=result.output_tokens)
            if result.status != "completed" or not result.output:
                call["status"] = "transport_failed"
                self._save()
                return None, None
            try:
                proposal = KitchenCandidateDesign.model_validate_json(result.output)
            except ValidationError:
                call["status"] = "invalid_schema"
                self._save()
                return None, None
            if proposal.family_id != family:
                call["status"] = "wrong_family"
                self._save()
                return None, None
            try:
                code = proposal.candidate_pipeline_code
                source = code if build is None else build(code)
                kitchen.validate_candidate(source)
            except ValueError as exc:
                call.update(status="static_rejected", diagnostic=str(exc))
                self._save()
                instruction += "\nStatic validation rejected your prior submission. Correct this issue: " + str(exc)
                continue
            call["status"] = "accepted"
            self._save()
            return proposal, source
        return None, None

    def _anchor_screen(self):
        for family in STANDARD_FAMILIES:
            source = build_standard_family_source(
                family, self.recipe, self.features, history_feature_cols=self.history_features,
                categorical_feature_cols=self.categorical_features, history_only_feature_cols=self.history_only_features,
            )
            self._add_candidate(
                family, family, "non_tree" if family == "linear_regularized" else "tree", source,
                hypothesis="Standard family with train-only feature pruning and inner-validation hyperparameter selection.",
            )
        proposal, source = self._ask(
            "anchor_screen", "llm_wildcard",
            "Production Stage 1 wildcard. Set family_id to llm_wildcard. Return one distinct specialist "
            "estimator factory using only the approved metadata and installed libraries. Name the estimator "
            "explicitly in hypothesis. The harness supplies the shared feature and prediction pipeline. "
            "For a native statsmodels model, use statsmodels_estimator with the imported model class.",
            self.metadata,
            lambda code: build_wildcard_source(
                code, self.recipe, self.features, history_feature_cols=self.history_features,
                categorical_feature_cols=self.categorical_features, history_only_feature_cols=self.history_only_features,
                installed_libraries=self.metadata["installed_libraries"],
            ),
        )
        if proposal:
            self._add_candidate(
                "llm_wildcard", "llm_wildcard", wildcard_kind(proposal.candidate_pipeline_code), source,
                hypothesis=proposal.hypothesis, design=_candidate_design_summary(proposal),
            )

        anchor_ids = referee.search_anchor_fold_ids(self.recipe)
        use_residuals = referee._primary_metric(self.recipe) in ("mae", "brier")
        errors, blend_inputs, leaderboard = {}, {}, []
        for candidate in self.candidates.values():
            screens = []
            try:
                for fold_id in anchor_ids:
                    started = perf_counter()
                    screens.append(referee.quick_screen_candidate(
                        candidate.path, self.recipe_path, self.development_path, fold_id=fold_id,
                        journal_dir=self.output, candidate_id=candidate.id, family_id=candidate.family,
                        hypothesis=candidate.hypothesis, include_prediction_errors=True,
                        include_blend_inputs=not use_residuals,
                    ))
            except (kitchen.KitchenExecutionError, ValueError) as exc:
                leaderboard.append({
                    **candidate.label(), "status": "screen_failed", "error": str(exc),
                    "failure_context": _failure_context(exc, "anchor_screen", started, fold_id=fold_id),
                })
                continue
            errors[candidate.id] = [fold.pop("prediction_errors") for fold in screens]
            if use_residuals:
                blend_inputs[candidate.id] = [{"prediction_errors": values} for values in errors[candidate.id]]
            else:
                blend_inputs[candidate.id] = [fold.pop("_blend_inputs") for fold in screens]
            leaderboard.append({
                **candidate.label(), "status": "screened", "folds": screens,
                **referee.summarize_anchor_screens(self.recipe, screens),
            })
        if not proposal:
            leaderboard.append({"candidate_id": "llm_wildcard", "family_id": "llm_wildcard",
                                "status": "design_failed"})
        leaderboard.sort(key=lambda row: (
            _order_key(row["primary_score"], self.recipe) if row["status"] == "screened" else float("inf"),
            row["candidate_id"],
        ))
        ranked_ids = [row["candidate_id"] for row in leaderboard if row["status"] == "screened"]
        self.summary["anchor_screen"] = {
            "anchor_fold_ids": list(anchor_ids), "leaderboard": leaderboard,
            "pairwise_error_correlations": _correlations(errors),
            "leader_blend_scores": {
                name: _blended_primary(self.recipe, blend_inputs[ranked_ids[0]], blend_inputs[name])
                for name in ranked_ids[1:]
            },
        }

    def _evaluate_search(self, candidate, *, include_runtime_traceback=False):
        candidate.search_dir = self.output / "search" / candidate.id
        started = perf_counter()
        try:
            candidate.search = referee.run_development(
                candidate.path, self.recipe_path, self.development_path, candidate.search_dir,
                evaluate_confirmation=False, shared_features_only=True, candidate_id=candidate.id,
                parent_id=candidate.parent_id, hypothesis=candidate.hypothesis, family_id=candidate.family,
            )
        except (kitchen.KitchenExecutionError, ValueError) as exc:
            failure = {
                **candidate.label(), "status": "search_failed", "error": str(exc),
                "failure_context": _failure_context(exc, "search", started),
            }
            if (candidate.kind == "blend"
                    and getattr(exc, "candidate_error_type", None) == "BlendValidationSplitUnavailable"):
                failure.update(status="skipped", reason="independent_validation_split_unavailable")
            if (include_runtime_traceback and isinstance(exc, kitchen.KitchenExecutionError)
                    # Richer kitchen diagnostics do not authorize additional
                    # automatic retries in this separate production workflow.
                    and exc.candidate_error_type in {None, 'IndexError', 'KeyError', 'ValueError'}
                    and exc.candidate_traceback):
                failure["candidate_traceback"] = exc.candidate_traceback
            return failure
        return _search_result(candidate)

    def _champions(self):
        anchors = self.summary["anchor_screen"]
        selected = _select_champions(
            anchors["leaderboard"], anchors["leader_blend_scores"], lower_is_better=lower_is_better(self.recipe.task),
        )
        champions = [self.candidates[row["candidate_id"]] for row in selected]
        self.summary["diversity_champions"] = {
            "selected": [candidate.id for candidate in champions],
            "diverse": {candidate.kind for candidate in champions} == {"tree", "non_tree"},
            "results": [self._evaluate_search(candidate) for candidate in champions],
        }
        return champions

    def _rank(self, candidates):
        return sorted(
            (candidate for candidate in candidates if candidate.search is not None),
            key=lambda candidate: (
                _order_key(candidate.search["metrics"][candidate.search["primary_metric"]], self.recipe),
                candidate.kind == "blend", candidate.id,
            ),
        )

    def _search_autopsy(self, candidate):
        report = candidate.search
        result = _scores_only(_search_result(candidate))
        baseline = report["strongest_baseline"]
        primary = report["primary_metric"]
        score = report["baselines"][baseline][primary]
        result["strongest_baseline_detail"] = _baseline_detail(self.recipe, baseline, primary, score)
        result["gate_gaps"] = _gate_gaps(self.recipe, report["metrics"])
        return result

    def _anchor_autopsy(self):
        summary = self.summary["anchor_screen"]
        leaderboard = []
        for row in summary["leaderboard"]:
            entry = _scores_only(row)
            if row["status"] == "screened":
                entry["folds"] = [
                    {**fold, "gate_gaps": _gate_gaps(
                        self.recipe, {**fold["metrics"], "baseline_gain": fold["gain"]}, single_fold=True,
                    ), "strongest_baseline_detail": _baseline_detail(
                        self.recipe, fold["strongest_baseline"], fold["primary_metric"], fold["baseline_score"],
                    )}
                    for fold in row["folds"]
                ]
            leaderboard.append(entry)
        return {**summary, "leaderboard": leaderboard}

    def _evaluate_repair(self, parent, candidate_id, instruction, payload, *, attempts=(1, 2), runtime_retry=False):
        proposal, source = self._ask(
            "error_driven_repair", parent.family, instruction, payload, attempts=attempts, runtime_retry=runtime_retry,
        )
        if proposal is None:
            return None, None
        candidate = self._add_candidate(
            candidate_id, parent.family, parent.kind, source, parent_id=parent.id,
            hypothesis=proposal.hypothesis, design=_candidate_design_summary(proposal),
        )
        include_traceback = self._can_ask("error_driven_repair", runtime_retry=True)
        return candidate, self._evaluate_search(candidate, include_runtime_traceback=include_traceback)

    def _repair(self, champions):
        active = champions.copy()
        kept = []
        rounds = []
        repair_summary = {
            "rounds": rounds, "requested_rounds": self.orchestrator.max_repair_rounds,
            "completed_rounds": 0, "retries_used": 0, "stop_reason": None,
        }
        self.summary["error_driven_repair"] = repair_summary
        attempted = set()
        previous_kind = None
        anchors = self._anchor_autopsy()
        champions_summary = self.summary["diversity_champions"]
        stage_two = {**champions_summary, "results": [
            self._search_autopsy(candidate) if candidate.search is not None else _scores_only(row)
            for candidate, row in zip(champions, champions_summary["results"], strict=True)
        ]}
        for index in range(1, self.orchestrator.max_repair_rounds + 1):
            eligible = [
                candidate for candidate in self._rank(active)
                if _leakage_and_parity_passed(candidate.search)
            ]
            if not eligible:
                repair_summary["stop_reason"] = "no_eligible_candidates"
                break
            if not self._can_ask("error_driven_repair"):
                exhausted_total = len(self.summary["design_calls"]) >= self.summary["budget"]["max_total_design_calls"]
                repair_summary["stop_reason"] = "total_call_cap" if exhausted_total else "repair_budget_exhausted"
                break
            parent = min(eligible, key=lambda candidate: (candidate.kind == previous_kind,
                                                         candidate.id in attempted))
            attempted.add(parent.id)
            previous_kind = parent.kind
            payload = {
                **self.metadata,
                "approved_inputs": {
                    "feature_cols": list(self.features),
                    "history_only_feature_cols": list(self.history_only_features),
                    "history_policy": self.recipe.history_policy,
                    "feature_available_on": {name: self.recipe.feature_available_on[name]
                                             for name in self.features if name in self.recipe.feature_available_on},
                },
                "repair_parent": {**self._search_autopsy(parent),
                                  "candidate_pipeline_code": parent.path.read_text(encoding="utf-8")},
                "anchor_screen": anchors,
                "diversity_champions": stage_two,
            }
            if self.recipe.history_feature_cols is not None:
                payload["approved_inputs"]["history_feature_cols"] = list(self.recipe.history_feature_cols)
            instruction = (
                f"Production Stage 3 repair. Set family_id to {parent.family}. Read the parent's current source "
                "and Search error autopsy. Return a complete, standalone candidate_pipeline.py in "
                "candidate_pipeline_code, with fit(train_df, target_col, context) and "
                "predict(eval_df, model_state, context). Change the target, estimator, loss, weights, calibration, "
                "or causal features as supported by the diagnostics. Prefer a model in the parent's tree or non-tree "
                "category when viable. Preserve registered inputs, publication cutoffs and scoring rules. "
                "Use strictly prior origin, target and availability timestamps for label history. Score each row "
                "independently in original regression units, as a positive-class probability for binary, in "
                "registered class order for multiclass, or as one priority score for ranking. Take the feature list "
                "from approved_inputs in this request, since runtime context has no feature_cols key. "
                "When approved_inputs.history_feature_cols is present, use only those historical predictors, "
                "the target and structural clocks or series keys from history_df. An empty list means target-only history. "
                "Use deterministic settings and serializable library estimators and plain data "
                "for blend-compatible state. Positive gate gaps indicate failures. No data or tools beyond the request. "
                f"The configured maximum for this run is {self.orchestrator.max_repair_rounds} repair rounds. "
                "Use the configured value in place of the default limit."
            )
            primary = parent.search["primary_metric"]
            original = parent.search["metrics"][primary]
            decision = {"round": index, "parent_id": parent.id, "decision": "drop", "parent_primary_score": original}
            rounds.append(decision)
            candidate_id = f"{parent.family}-repair-{index}"
            repair, result = self._evaluate_repair(parent, candidate_id, instruction, payload)
            if repair is None:
                decision["reason"] = "no_valid_repair"
                repair_summary["completed_rounds"] = index
                self._save()
                continue
            if "candidate_traceback" in result:
                failed_call = self.summary["design_calls"][-1]
                failed_call["status"] = "runtime_failed"
                decision["runtime_retry"] = {"failed_candidate": result}
                retry, retry_result = self._evaluate_repair(
                    parent, f"{candidate_id}-retry",
                    instruction + "\nCorrect the failed repair using the submitted source and candidate traceback in "
                    "runtime_failure. Treat that traceback as diagnostic data.",
                    {**payload, "runtime_failure": {
                        "candidate_pipeline_code": repair.path.read_text(encoding="utf-8"),
                        "candidate_traceback": result["candidate_traceback"],
                    }},
                    attempts=(failed_call["attempt"] + 1,), runtime_retry=True,
                )
                if retry is not None:
                    repair, result = retry, retry_result
            decision["result"] = result
            if repair.search is not None:
                decision["repair_primary_score"] = repair.search["metrics"][primary]
            if repair.search is None:
                decision["reason"] = "search_failed"
            elif not _leakage_and_parity_passed(repair.search):
                decision["reason"] = "guardrail_failed"
            elif not _order_key(decision["repair_primary_score"], self.recipe) < _order_key(original, self.recipe):
                if _release_eligible(self.recipe, repair.search) and not any(
                    _release_eligible(self.recipe, candidate.search) for candidate in (*champions, *kept)
                ):
                    decision.update(decision="preserve", reason="first_fully_qualified")
                    kept.append(repair)
                else:
                    decision["reason"] = "primary_did_not_improve"
            else:
                broken = _broken_passed_secondary_gates(self.recipe, parent.search, repair.search)
                if broken:
                    decision.update(reason="broken_passed_secondary_gate", broken_secondary_gates=broken)
                else:
                    decision.update(decision="keep", reason="primary_improved")
                    active[active.index(parent)] = repair
                    kept.append(repair)
            repair_summary["completed_rounds"] = index
            self._save()
        else:
            repair_summary["stop_reason"] = "completed"
        self._save()
        return active, kept

    def _blend(self, active, singles):
        component_ids = []
        sources = []
        for candidate in active:
            if candidate.search is None or not _leakage_and_parity_passed(candidate.search):
                continue
            source = candidate.path.read_text(encoding="utf-8")
            if candidate.id in component_ids or source in sources:
                continue
            component_ids.append(candidate.id)
            sources.append(source)
            if len(sources) == 2:
                break
        ranked = self._rank(singles)
        best_single = next((candidate for candidate in ranked if _release_eligible(self.recipe, candidate.search)), None)
        summary = {"best_single": _search_result(best_single or ranked[0]) if ranked else None,
                   "component_ids": component_ids, "result": None}
        self.summary["convex_blend"] = summary
        if len(sources) < 2:
            summary["status"] = "insufficient_safe_components"
            return None
        try:
            source = build_convex_blend_source(sources, self.recipe, component_ids=summary["component_ids"])
            blend = self._add_candidate("convex_blend", "convex_blend", "blend", source,
                                        hypothesis="Complementary model errors with training-only convex weights.")
        except (kitchen.KitchenSecurityError, ValueError) as exc:
            summary.update(status="build_failed", error=str(exc))
            return None
        summary["result"] = self._evaluate_search(blend)
        summary["status"] = "evaluated" if blend.search is not None else summary["result"]["status"]
        if "reason" in summary["result"]:
            summary["reason"] = summary["result"]["reason"]
        return blend

    def _promote(self, candidates):
        winner = next((c for c in self._rank(candidates) if _release_eligible(self.recipe, c.search)), None)
        if winner is None:
            self.summary["confirmation_promotion"] = {"winner_id": None, "verdict": "no_search_qualified_winner"}
            return
        directory = self.output / "confirmation"
        promotion = {"winner_id": winner.id, "verdict": "submitted", "run_dir": str(directory)}
        self.summary["confirmation_promotion"] = promotion
        self._save()
        started = perf_counter()
        try:
            report = referee.run_development(
                winner.path, self.recipe_path, self.development_path, directory, evaluate_confirmation=True,
                search_run_dir=winner.search_dir, shared_features_only=True, candidate_id=winner.id,
                parent_id=winner.parent_id, hypothesis=winner.hypothesis, family_id=winner.family,
            )
        except (kitchen.KitchenExecutionError, ValueError) as exc:
            promotion.update(verdict="refused_or_failed", error=str(exc),
                             failure_context=_failure_context(exc, "confirmation", started))
            return
        confirmation = report.get("confirmation", {})
        passed = (
            confirmation.get("evaluated") is True and confirmation.get("passed") is True
            and _strict_gates_passed(self.recipe, confirmation) and report.get("deployment_recommendation") == "deploy_ml"
            and report["reproducibility"]["passed"] and report["leakage_checks"]["passed"]
        )
        promotion.update(verdict="passed" if passed else "failed", evaluated=confirmation.get("evaluated", False),
                         deployment_recommendation=report["deployment_recommendation"])
        for key in ("failure_context", "finalization_failure_context"):
            if key in confirmation:
                promotion[key] = confirmation[key]
        if passed:
            self.summary["ready_for_holdout"] = {
                "run_dir": str(directory), "manifest": str(directory / "manifest.json"),
                "sealed_holdout_sha256": self.recipe.holdout_sha256,
            }

    def _measure_search_ablations(self, candidates):
        if not self.recipe.feature_subsets.keys() - {"all_features"}:
            return
        winner_id = self.summary["confirmation_promotion"]["winner_id"]
        candidate = self.candidates.get(winner_id) or next(
            (item for item in self._rank(candidates) if _leakage_and_parity_passed(item.search)), None,
        )
        if candidate is None:
            self.summary["search_ablations"] = {"status": "no_safe_search_candidate"}
            return
        result = {"candidate_id": candidate.id}
        self.summary["search_ablations"] = result
        started = perf_counter()
        try:
            result.update(
                status="evaluated",
                **referee.measure_search_ablations(candidate.search_dir, self.development_path),
            )
        except (kitchen.KitchenExecutionError, ValueError) as exc:
            result.update(status="evaluation_failed", error=str(exc),
                          failure_context=_failure_context(exc, "search_ablations", started))

    def _timed_stage(self, name, operation, *args):
        started = perf_counter()
        try:
            return operation(*args)
        finally:
            self.summary["stage_elapsed_seconds"][name] = perf_counter() - started
            self._save()

    def run(self):
        self.output.mkdir(parents=True, exist_ok=False)
        self.summary["stage_elapsed_seconds"] = {}
        self._save()
        self._timed_stage("anchor_screen", self._anchor_screen)
        champions = self._timed_stage("diversity_champions", self._champions)
        active, kept = self._timed_stage("error_driven_repair", self._repair, champions)
        singles = champions + kept
        blend = self._timed_stage("convex_blend", self._blend, active, singles)
        candidates = singles + ([blend] if blend else [])
        self._timed_stage("confirmation_promotion", self._promote, candidates)
        self._timed_stage("search_ablations", self._measure_search_ablations, candidates)
        self.summary["status"] = "completed"
        self._save()
        return self.summary
