"""Compile agreed ontology metadata into a checked, reproducible referee recipe.

Hashes bind normalized JSON content, not YAML whitespace. This compiler accepts
an already accepted agreement; it does not replace consultation receipt checks.
No observations are opened and no model is fitted here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from harness.contracts.common import Contract, SHA256, Text, canonical_sha256
from harness.contracts.modeling import FinalFitScope, PredictionSpec, TaskType
from harness.service_ontology.catalog import ServiceOntology


class ValidatedDesignPackage(Contract):
    schema_version: Literal["validated-design-package.v1"] = "validated-design-package.v1"
    service_id: str
    service_name: str
    recommended_track: str
    decision_grain: Text
    decision_time: Text
    ontology_format: Literal["service_ontology_json", "linkml_yaml"]
    ontology_sha256: SHA256
    agreement_sha256: SHA256
    approved_inputs: list[str]
    history_only_inputs: list[str]
    excluded_inputs: list[str]
    outcome_columns: list[str]
    feature_available_on: dict[str, str]
    rejected_sources: list[str]
    ontology: dict
    agreement: dict

    @model_validator(mode="after")
    def check_binding(self):
        catalog = ServiceOntology.model_validate(self.ontology)
        normalized = catalog.model_dump(mode="json")
        if self.ontology != normalized or self.ontology_sha256 != canonical_sha256(normalized):
            raise ValueError("ontology_sha256 does not match the normalized ServiceOntology.")
        if self.agreement_sha256 != canonical_sha256(self.agreement):
            raise ValueError("agreement_sha256 does not match agreement.")
        expected = _package_fields(catalog, self.agreement)
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise ValueError(f"Design package {name} differs from its ontology/agreement.")
        return self


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _load_ontology(value):
    if isinstance(value, ServiceOntology):
        return ServiceOntology.model_validate(value.model_dump(mode="json")), "service_ontology_json"
    if isinstance(value, Path):
        text = value.read_text(encoding="utf-8-sig")
        yaml = value.suffix.lower() in {".yaml", ".yml"}
    elif isinstance(value, str):
        text = value.strip()
        yaml = not text.startswith("{")
        if "\n" not in text and not text.startswith("{"):
            try:
                if Path(text).is_file():
                    return _load_ontology(Path(text))
            except OSError:
                pass
    else:
        raise ValueError("ontology must be ServiceOntology, JSON/LinkML text or a path.")
    if yaml:
        from harness.service_ontology.linkml_store import from_linkml_yaml

        return from_linkml_yaml(text), "linkml_yaml"
    return ServiceOntology.model_validate(json.loads(text)), "service_ontology_json"


def _names(values, field):
    if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError(f"{field} must list nonempty names.")
    if len(set(values)) != len(values):
        raise ValueError(f"{field} must contain distinct names.")
    return values


def _package_fields(catalog, agreement):
    if not isinstance(agreement, dict):
        raise ValueError("design_agreement must be a JSON object.")
    handoff = agreement.get("handoff") if isinstance(agreement.get("handoff"), dict) else {}
    track = agreement.get("recommended_track", handoff.get("recommended_track"))
    if track not in {"predictive_modeling", "reframed_prediction"}:
        raise ValueError(f"recommended_track={track!r} cannot issue a training package.")
    terms = agreement.get("decision_terms", handoff.get("decision_terms", agreement))
    if not isinstance(terms, dict):
        raise ValueError("decision_terms must be an object.")
    grain = agreement.get(
        "decision_grain",
        agreement.get("proposed_grain", handoff.get("decision_grain", handoff.get("proposed_grain", terms.get("decision_grain")))),
    )
    decision_time = terms.get("decision_time", agreement.get("decision_time", handoff.get("decision_time")))
    if not isinstance(grain, str) or not grain.strip() or not isinstance(decision_time, str) or not decision_time.strip():
        raise ValueError("Agreement requires decision_grain (or proposed_grain) and decision_time.")
    for field in ("service_id", "service_name"):
        if field in agreement and agreement[field] != getattr(catalog, field):
            raise ValueError(f"Agreement {field} differs from ontology.")

    properties = {(e.entity_id, p.name): p for e in catalog.entities for p in e.properties}
    entities = {e.entity_id: e for e in catalog.entities}
    tables = {t.table_id: t for t in catalog.inventory}
    lineage, ancestors = {}, {}

    def walk(key):
        if key not in lineage:
            prop = properties[key]
            refs = {(s.table_id, s.column) for s in prop.sources}
            parents = {key}
            for parent in prop.derived_from:
                parent_key = (parent.entity_id, parent.property)
                walk(parent_key)
                refs.update(lineage[parent_key])
                parents.update(ancestors[parent_key])
            lineage[key], ancestors[key] = refs, parents
        return lineage[key]

    for key in properties:
        walk(key)

    def resolve(values, field):
        if not isinstance(values, list):
            raise ValueError(f"{field} must be a list of names or column/property references.")
        selected = set()
        for value in values:
            if isinstance(value, str):
                matches = {key for key in properties if value in {key[1], f"{key[0]}.{key[1]}"}}
            elif isinstance(value, dict) and set(value) == {"entity_id", "property"}:
                matches = {(value["entity_id"], value["property"])} & properties.keys()
            elif isinstance(value, dict) and set(value) == {"table_id", "column"}:
                ref = (value["table_id"], value["column"])
                matches = {key for key, refs in lineage.items() if refs == {ref}}
            else:
                raise ValueError(f"Invalid reference in {field}.")
            if not matches or any(not lineage[key] for key in matches):
                raise ValueError(f"{field} references an absent property or missing source lineage: {value!r}.")
            if isinstance(value, str) and len(matches) != 1:
                raise ValueError(f"Ambiguous property in {field}: {value!r}.")
            selected.update(matches)
        return selected

    outcomes = resolve(terms.get("outcome_columns", agreement.get("outcome_columns", [])), "outcome_columns")
    declared_outcomes = {key for key, prop in properties.items() if prop.role in {"target", "outcome"}}
    if not outcomes:
        outcomes = declared_outcomes
    elif declared_outcomes and not outcomes <= declared_outcomes:
        raise ValueError("outcome_columns conflict with ontology outcome roles.")
    if not outcomes or any(not lineage[key] for key in outcomes):
        raise ValueError("outcome_columns require ontology properties with source lineage.")
    outcome_refs = set().union(*(lineage[key] for key in outcomes))
    excluded = set(_names(catalog.excluded_inputs, "excluded_inputs"))
    excluded.update(_names(agreement.get("excluded_inputs", []), "excluded_inputs"))
    excluded.update(_names(terms.get("excluded_inputs", []), "excluded_inputs"))
    rejected = set(catalog.rejected_sources)
    for obj in (agreement, terms):
        for field in ("rejected_sources", "rejected_external_tables"):
            rejected.update(_names(obj.get(field, []), field))
    accepted = terms.get("accepted_external_tables", agreement.get("accepted_external_tables", []))
    accepted = set(_names(accepted, "accepted_external_tables"))
    standard_joined_refs = {
        ref.reference_id
        for ref in catalog.external_references
        if ref.status == "joined"
        and ref.connector in {"public_holidays", "weather_forecast", "macro_indicator"}
        and not ({ref.reference_id, ref.url, ref.name} & rejected)
    }
    blocked_tables = set()
    for name, table in tables.items():
        aliases = {name, table.source_url, table.external_reference_id}
        auto_public = table.external_reference_id in standard_joined_refs
        if aliases & rejected or (table.external_reference_id and not auto_public and not (aliases & accepted)):
            blocked_tables.add(name)
    for ref in catalog.external_references:
        if ref.status != "joined" or {ref.reference_id, ref.url, ref.name} & rejected:
            blocked_tables.update(t.table_id for t in catalog.inventory if t.external_reference_id == ref.reference_id)

    requested = agreement.get("approved_inputs", terms.get("approved_inputs", terms.get("signal_columns")))
    allowed = resolve(requested, "approved_inputs") if requested is not None else {
        key for key, prop in properties.items() if prop.role in {"input", "feature", "predictor"}
    }
    # Approval follows the physical source columns through aliases/derived properties.
    allowed_refs = set().union(*(lineage[key] for key in allowed)) if allowed else set()
    for name, table in tables.items():
        if table.external_reference_id in standard_joined_refs and name not in blocked_tables:
            allowed_refs.update((name, col.name) for col in table.columns)
    history = resolve(agreement.get("history_only_inputs", terms.get("history_only_inputs", [])), "history_only_inputs")
    publications = agreement.get("feature_available_on", terms.get("feature_available_on", {}))
    if not isinstance(publications, dict):
        raise ValueError("feature_available_on must map features to ontology publication columns.")
    for name, clock in publications.items():
        resolve([name], "feature_available_on")
        resolve([clock], "feature_available_on clock")
    explicit_excluded = set(excluded)
    # Resolve source-level bans before iterating, so changing entity/property order
    # cannot launder an excluded or late physical column through a static alias.
    forbidden_refs = set(outcome_refs)
    forbidden_history_refs = set()
    for key, prop in properties.items():
        direct_refs = {(s.table_id, s.column) for s in prop.sources}
        if not direct_refs:
            continue
        aliases = {key[1], f"{key[0]}.{key[1]}"}
        aliases.update(alias for table, column in direct_refs for alias in (column, f"{table}.{column}"))
        if prop.availability in {"after_outcome", "unknown"} or aliases & explicit_excluded:
            forbidden_refs.update(direct_refs)
        if prop.availability == "unknown" or aliases & explicit_excluded:
            forbidden_history_refs.update(direct_refs)
    approved, history_only = set(), set()
    for key, prop in properties.items():
        refs = lineage[key]
        chain = ancestors[key]
        aliases = {alias for parent in chain for alias in (parent[1], f"{parent[0]}.{parent[1]}")}
        aliases.update(alias for table, column in refs for alias in (column, f"{table}.{column}"))
        blocked = (bool(aliases & explicit_excluded) or any(t in blocked_tables for t, _ in refs)
                   or any(entities[parent[0]].status == "unavailable" for parent in chain) or not refs)
        late = any(properties[parent].availability in {"after_outcome", "unknown"} for parent in chain)
        is_outcome = bool(refs & forbidden_refs)
        if (key in history and not blocked and key[1] in publications
                and not refs & forbidden_history_refs):
            history_only.add(key[1])
        if (not blocked and not late and not is_outcome and key not in history
                and refs <= allowed_refs and prop.role not in {"key", "identity", "timestamp"}
                and key[1] not in publications.values()):
            approved.add(key[1])
        else:
            excluded.add(key[1])
    # A shared output name cannot safely distinguish differently governed properties.
    approved -= excluded
    history_only -= {name for name in history_only if sum(k[1] == name for k in properties) > 1}
    return dict(service_id=catalog.service_id, service_name=catalog.service_name,
                recommended_track=track, decision_grain=grain, decision_time=decision_time,
                approved_inputs=sorted(approved), history_only_inputs=sorted(history_only),
                excluded_inputs=sorted(excluded), outcome_columns=sorted({key[1] for key in outcomes}),
                feature_available_on={k: v for k, v in sorted(publications.items()) if k in approved | history_only},
                rejected_sources=sorted(rejected))


def build_design_package(*, ontology: ServiceOntology | str | Path,
                         design_agreement: dict | Path) -> ValidatedDesignPackage:
    agreement = _read_json(design_agreement) if isinstance(design_agreement, Path) else design_agreement
    handoff = agreement.get("handoff") if isinstance(agreement, dict) and isinstance(agreement.get("handoff"), dict) else {}
    track = agreement.get("recommended_track", handoff.get("recommended_track")) if isinstance(agreement, dict) else None
    # Block non-model tracks before doing any ontology processing.
    if not isinstance(agreement, dict) or track not in {"predictive_modeling", "reframed_prediction"}:
        raise ValueError("recommended_track does not permit a training package.")
    agreement = json.loads(json.dumps(agreement, allow_nan=False))
    catalog, format_name = _load_ontology(ontology)
    normalized = catalog.model_dump(mode="json")
    return ValidatedDesignPackage(
        **_package_fields(catalog, agreement), ontology_format=format_name,
        ontology_sha256=canonical_sha256(normalized), agreement_sha256=canonical_sha256(agreement),
        ontology=normalized, agreement=agreement,
    )


def save_design_package(package: ValidatedDesignPackage, path) -> Path:
    checked = ValidatedDesignPackage.model_validate(package.model_dump(mode="json"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(checked.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def load_design_package(path) -> ValidatedDesignPackage:
    return ValidatedDesignPackage.model_validate(_read_json(path))


class ExecutionContract(Contract):
    schema_version: Literal["execution-contract.v1"] = "execution-contract.v1"
    contract_id: Text
    package_sha256: SHA256
    agreement_sha256: SHA256
    ontology_sha256: SHA256
    task: TaskType
    target_col: Text
    prediction_spec: PredictionSpec
    decision_grain: Text
    decision_time: Text
    feature_cols: list[str]
    history_feature_cols: list[str] | None = None
    feature_available_on: dict[str, str] = Field(default_factory=dict)
    split_mode: str
    origin_col: str | None = None
    target_on_col: str | None = None
    available_on_col: str | None = None
    group_col: str | None = None
    row_id_col: str | None = None
    folds: list[dict] = Field(default_factory=list)
    confirmation_folds: list[dict] = Field(default_factory=list)
    confirmation_fraction: float | None = None
    n_splits: int | None = None
    screen_fold_ids: list[str] | None = None
    holdout_start: str | None = None
    holdout_sha256: SHA256
    gate: dict
    secondary_gates: dict = Field(default_factory=dict)
    rule_baselines: list[str] = Field(default_factory=list)
    temporal_rule_baselines: dict = Field(default_factory=dict)
    categorical_rule_baselines: list[str] = Field(default_factory=list)
    miss_cost: float | None = None
    false_alarm_cost: float | None = None
    capacity: int | None = None
    classes: list[str] | None = None
    seed: int = 0
    final_fit_scope: FinalFitScope = "development_excluding_confirmation"
    timestamp_trust: str | None = None
    conservative_lag_assumption: str | None = None
    history_policy: str | None = None
    history_max_origins: int | None = None
    min_promotion_gain: float | None = None
    regression_large_shortfall_threshold: float | None = None
    release_regression_holdout_rows: bool | None = None
    timeout: float | None = None

    @model_validator(mode="after")
    def check_recipe(self):
        if self.screen_fold_ids is not None:
            search_ids = ({fold.get("fold_id") for fold in self.folds}
                          if self.split_mode == "chronological"
                          else {f"fold-{i}" for i in range(1, (self.n_splits or 0) + 1)})
            if (not _names(self.screen_fold_ids, "screen_fold_ids")
                    or not set(self.screen_fold_ids) <= search_ids):
                raise ValueError("screen_fold_ids must be a nonempty unique subset of Search fold IDs.")
        if (self.prediction_spec.task != self.task or self.prediction_spec.classes != self.classes
                or self.prediction_spec.capacity != self.capacity):
            raise ValueError("prediction_spec must agree with execution task, classes and capacity.")
        if self.prediction_spec.primary_metric != _METRICS[self.task]:
            raise ValueError("primary_metric must match the referee task metric.")
        features = set(_names(self.feature_cols, "feature_cols"))
        reserved = {self.target_col, self.origin_col, self.target_on_col, self.available_on_col,
                    self.group_col, self.row_id_col, *self.feature_available_on.values()} - {None}
        if not features or features & reserved:
            raise ValueError("feature_cols must be nonempty and separate from target/metadata columns.")
        if not set(self.feature_available_on) <= features:
            raise ValueError("Publication clocks must belong to selected features.")
        if not set(self.rule_baselines + self.categorical_rule_baselines) <= features:
            raise ValueError("Rule baselines must use approved features.")
        from .referee import parse_recipe

        parse_recipe(_recipe_dict(self))
        return self


_METRICS = {"regression": "mae", "binary": "brier", "multiclass": "log_loss", "ranking": "ndcg"}
_KINDS = {"regression": "value", "binary": "probability", "multiclass": "probabilities", "ranking": "score"}


def build_execution_contract(package: ValidatedDesignPackage, config: dict) -> ExecutionContract:
    package = ValidatedDesignPackage.model_validate(package.model_dump(mode="json"))
    if not isinstance(config, dict):
        raise ValueError("config must be an object.")
    values = dict(config)
    catalog = ServiceOntology.model_validate(package.ontology)
    explicit_excluded = set(catalog.excluded_inputs)
    handoff = package.agreement.get("handoff") if isinstance(package.agreement.get("handoff"), dict) else {}
    terms = package.agreement.get("decision_terms", handoff.get("decision_terms", package.agreement))
    for obj in (package.agreement, terms if isinstance(terms, dict) else {}):
        explicit_excluded.update(_names(obj.get("excluded_inputs", []), "excluded_inputs"))
    late_history_ok = {
        prop.name
        for entity in catalog.entities
        for prop in entity.properties
        if prop.availability == "after_outcome"
        and prop.name not in explicit_excluded
        and prop.name not in set(package.outcome_columns)
    }
    requested_history = set(values.get("history_feature_cols") or ())
    requested_clocks = values.get("feature_available_on") or {}
    if not isinstance(requested_clocks, dict):
        raise ValueError("feature_available_on must be an object.")
    approved_history = {
        name for name in requested_history
        if name in (set(package.history_only_inputs) | late_history_ok) and name in requested_clocks
    }
    allowed_features = set(package.approved_inputs) | approved_history
    effective_excluded = set(package.excluded_inputs) - approved_history
    features = _names(values.setdefault("feature_cols", list(package.approved_inputs)), "feature_cols")
    if set(features) - allowed_features or set(features) & effective_excluded:
        raise ValueError("feature_cols request excluded or unapproved inputs.")
    if values.get("target_col") not in package.outcome_columns:
        raise ValueError("target_col must match package.outcome_columns.")
    standard_public_tables = {
        table.table_id
        for table in catalog.inventory
        if table.external_reference_id in {
            ref.reference_id
            for ref in catalog.external_references
            if ref.status == "joined"
            and ref.connector in {"public_holidays", "weather_forecast", "macro_indicator"}
            and not ({ref.reference_id, ref.url, ref.name} & set(package.rejected_sources))
        }
    }
    standard_public_inputs = {
        prop.name
        for entity in catalog.entities
        for prop in entity.properties
        if any(s.table_id in standard_public_tables for s in prop.sources)
    }
    clocks = {k: v for k, v in package.feature_available_on.items() if k in features}
    if "feature_available_on" in values:
        for k, v in clocks.items():
            if requested_clocks.get(k) != v:
                raise ValueError("feature_available_on cannot override agreed publication clocks.")
        extra_clock_allowed = approved_history | standard_public_inputs
        for k, v in requested_clocks.items():
            if (
                k not in features
                or not isinstance(v, str)
                or not v.strip()
                or (k not in clocks and k not in extra_clock_allowed)
            ):
                raise ValueError("feature_available_on cannot override agreed publication clocks.")
        values["feature_available_on"] = dict(requested_clocks)
    else:
        values["feature_available_on"] = clocks
    for name in ("decision_grain", "decision_time", "agreement_sha256", "ontology_sha256"):
        expected = getattr(package, name)
        if name in values and values[name] != expected:
            raise ValueError(f"config cannot override {name}.")
        values[name] = expected
    digest = canonical_sha256(package.model_dump(mode="json"))
    if "package_sha256" in values and values["package_sha256"] != digest:
        raise ValueError("config cannot override package_sha256.")
    values["package_sha256"] = digest
    terms = terms if isinstance(terms, dict) else package.agreement
    for name in ("capacity", "miss_cost", "false_alarm_cost"):
        if terms.get(name) is not None:
            if name in values and values[name] != terms[name]:
                raise ValueError(f"config cannot override agreed {name}.")
            values[name] = terms[name]
    task = values.get("task")
    if task not in _KINDS:
        raise ValueError("Unsupported task.")
    values.setdefault("prediction_spec", dict(task=task, output_kind=_KINDS[task],
                      classes=values.get("classes"), capacity=values.get("capacity"), primary_metric=_METRICS[task]))
    values.setdefault("contract_id", "execution-" + canonical_sha256(values)[:24])
    return ExecutionContract.model_validate(values)


def _recipe_dict(contract):
    document = contract.model_dump(mode="json", exclude_none=True)
    document.pop("screen_fold_ids", None)
    for name in ("schema_version", "contract_id", "package_sha256", "agreement_sha256", "ontology_sha256",
                 "prediction_spec", "decision_grain", "decision_time"):
        document.pop(name)
    if contract.split_mode != "chronological":
        document.pop("folds")
    if contract.history_feature_cols is not None:
        document["history_policy"] = "rolling_observed"
    return document


def execution_contract_to_referee_recipe(contract: ExecutionContract) -> dict:
    # Revalidate even a model whose mutable lists were changed after construction.
    checked = ExecutionContract.model_validate(contract.model_dump(mode="json"))
    return _recipe_dict(checked)
