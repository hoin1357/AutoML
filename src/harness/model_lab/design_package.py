"""Compile agreed ontology metadata into a checked, reproducible referee recipe.

Hashes bind normalized JSON content, not YAML whitespace. Receipt-bearing
agreements are checked against the accepted consultation before compiling.
No observations are opened and no model is fitted here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field, StrictInt, model_serializer, model_validator

from harness.broker.column_eligibility import LATE_BASIS, PREDECISION_BASIS, column_input_exclusion
from harness.contracts.common import Contract, SHA256, Text, canonical_sha256
from harness.contracts.consultation import (
    DecisionColumn, DecisionTerms, Transcript, _scope_keys, approved_input_clocks, validate_consultation_scope,
)
from harness.contracts.modeling import ClassLabel, FinalFitScope, ObjectiveSpec, PredictionSpec, TaskType
from harness.service_ontology.catalog import PublicParameters, ServiceOntology
from .design_agreement import DesignAgreement, bind_customer_decision, prepare_design_agreement


_REVIEW_FIELDS = ("accepted_terms", "rejected_terms", "open_hypotheses", "data_limitations")
_SCOPE_FIELDS = {*_REVIEW_FIELDS, "decision_terms", "rejected_external_tables"}
_INPUT_ROLES = {"input", "feature", "predictor"}


class OntologyProposalConflict(ValueError):
    """A proposal can fix this mismatch without revising the customer's agreement."""

    def __init__(self, message, *, reason):
        self.reason = reason
        super().__init__(message)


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
    decision_terms: dict | None = None
    accepted_terms: list[str] | None = None
    rejected_terms: list[str] | None = None
    rejected_external_tables: list[str] | None = None
    open_hypotheses: list[str] | None = None
    data_limitations: list[str] | None = None
    include_verified_public: Literal[True] | None = None
    include_first_party_inputs: Literal[True] | None = None
    ontology: dict
    agreement: dict

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Older packages retain their serialized shape and original digest.
        optional = _SCOPE_FIELDS | {"include_verified_public", "include_first_party_inputs"}
        return {name: value for name, value in handler(self).items() if name not in optional or value is not None}

    @model_validator(mode="after")
    def check_binding(self):
        catalog = ServiceOntology.model_validate(self.ontology)
        normalized = catalog.model_dump(mode="json")
        if self.ontology != normalized or self.ontology_sha256 != canonical_sha256(normalized):
            raise ValueError("ontology_sha256 does not match the normalized ServiceOntology.")
        if self.agreement_sha256 != canonical_sha256(self.agreement):
            raise ValueError("agreement_sha256 does not match agreement.")
        if _normalize_agreement(self.agreement) != self.agreement:
            raise ValueError("The design package requires the original normalized agreement.")
        expected, _, _, _ = _compile_package_fields(
            catalog, self.agreement, include_verified_public=self.include_verified_public,
            include_first_party_inputs=self.include_first_party_inputs,
        )
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise ValueError(f"Design package {name} differs from its ontology/agreement.")
        return self

    @property
    def outcome_bindings(self) -> dict[str, dict[tuple[str, str], set[str]]]:
        """Resolve target names to physical columns and their ontology types."""
        _, _, _, bindings = _compile_package_fields(
            ServiceOntology.model_validate(self.ontology), self.agreement,
            include_verified_public=self.include_verified_public,
            include_first_party_inputs=self.include_first_party_inputs,
        )
        return bindings


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _normalize_agreement(agreement, *, consultation_receipt=None, transcript=None):
    if isinstance(agreement, DesignAgreement):
        agreement = agreement.decision.evidence
    if agreement is None:
        agreement = {}
    if not isinstance(agreement, dict):
        raise ValueError("design_agreement must be a JSON object or a DesignAgreement.")
    evidence = {"consultation_receipt": consultation_receipt, "transcript": transcript}
    embedded = any(name in agreement for name in evidence)
    if not embedded and all(value is None for value in evidence.values()):
        if "acceptance" in agreement:
            raise ValueError("Supply the original consultation receipt and transcript with the proof of acceptance.")
        return agreement
    for name, value in evidence.items():
        bundled = agreement.get(name)
        if (name == "consultation_receipt" and value is not None and bundled is not None
                and canonical_sha256(value) != canonical_sha256(bundled)):
            raise ValueError(f"Conflicting {name} supplied in the design agreement.")
        evidence[name] = value if value is not None else bundled
    wrapped = "handoff" in agreement or embedded
    handoff = agreement.get("handoff") if wrapped else agreement or None
    if "handoff" in agreement and not isinstance(handoff, dict):
        raise ValueError("The receipt-bearing agreement handoff must be a JSON object.")
    decision = bind_customer_decision(handoff, **evidence)
    decision.require_model()
    normalized = decision.evidence
    if wrapped:
        assertions = {**decision.handoff, **normalized, "decision_grain": decision.handoff.get("proposed_grain")}
        for name, value in agreement.items():
            if name in {"schema_version", "source_profile", "source_register"}:
                continue
            if name == "transcript":
                value = value.get("turns") if isinstance(value, dict) else value
            if name not in assertions or canonical_sha256(value) != canonical_sha256(assertions[name]):
                raise ValueError(f"The design agreement cannot override the consultation's {name}.")
        if "source_profile" in agreement or "source_register" in agreement:
            prepare_design_agreement(decision.handoff, **evidence, source_profile=agreement.get("source_profile"),
                                     source_register=agreement.get("source_register"))
    return normalized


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


def _scope_names(document, field):
    value = document.get(field)
    return [] if value is None else _names(value, field)


def _compile_package_fields(catalog, agreement, *, include_verified_public=False, include_first_party_inputs=False):
    if not isinstance(agreement, dict):
        raise ValueError("design_agreement must be a JSON object.")
    handoff = agreement.get("handoff") if isinstance(agreement.get("handoff"), dict) else {}
    track = agreement.get("recommended_track", handoff.get("recommended_track"))
    if track not in {"predictive_modeling", "reframed_prediction"}:
        raise ValueError(f"recommended_track={track!r} cannot issue a training package.")
    terms = agreement.get("decision_terms", handoff.get("decision_terms", agreement))
    if not isinstance(terms, dict):
        raise ValueError("decision_terms must be an object.")
    receipt_bound = "consultation_receipt" in agreement
    review = {name: list(dict.fromkeys(
        item for section in (handoff, agreement) for item in _scope_names(section, name)
    )) for name in _REVIEW_FIELDS}
    has_review = receipt_bound or any(name in section for section in (handoff, agreement) for name in _REVIEW_FIELDS)
    structured = None
    if has_review and all(name in terms for name, field in DecisionTerms.model_fields.items() if field.is_required()):
        structured = DecisionTerms.model_validate({name: terms[name] for name in DecisionTerms.model_fields if name in terms})
    rejected_external = list(dict.fromkeys(
        item for section in (handoff, agreement, terms)
        for item in _scope_names(section, "rejected_external_tables")
    ))
    excluded_inputs = {item for section in (handoff, agreement, terms) for item in _scope_names(section, "excluded_inputs")}
    if has_review:
        accepted_scope = list(review["accepted_terms"])
        if structured is None:
            accepted_scope.extend(value for name in ("action", "decision_time", "comparison", "prediction_target",
                                                     "prediction_horizon", "error_importance", "error_asymmetry")
                                  if isinstance(value := terms.get(name), str))
            accepted_scope.extend(_scope_names(terms, "critical_slices"))
            if terms.get("keep_original") is True and isinstance(terms.get("original_option"), str):
                accepted_scope.append(terms["original_option"])
        validate_consultation_scope(structured, accepted_terms=accepted_scope,
                                    rejected_terms=review["rejected_terms"], rejected_external_tables=rejected_external,
                                    excluded_inputs=excluded_inputs, open_hypotheses=review["open_hypotheses"])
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
    if not outcomes and not receipt_bound:
        outcomes = declared_outcomes
    elif declared_outcomes and not outcomes <= declared_outcomes:
        raise OntologyProposalConflict("outcome_columns conflict with ontology outcome roles.",
                                       reason="ontology_outcome_role_conflict")
    if not outcomes or any(not lineage[key] for key in outcomes):
        raise ValueError("outcome_columns require ontology properties with source lineage.")
    outcome_refs = set().union(*(lineage[key] for key in outcomes))
    outcome_bindings = {}
    for key in outcomes:
        if len(lineage[key]) == 1:
            [source] = lineage[key]
            outcome_bindings.setdefault(key[1], {}).setdefault(source, set()).add(_declared_type(properties[key]))
    excluded = set(_names(catalog.excluded_inputs, "excluded_inputs"))
    excluded.update(excluded_inputs)
    rejected = set(catalog.rejected_sources) | set(rejected_external)
    for obj in (agreement, handoff, terms):
        rejected.update(_names(obj.get("rejected_sources", []), "rejected_sources"))
    accepted = terms.get("accepted_external_tables", agreement.get("accepted_external_tables", []))
    accepted = set(_names(accepted, "accepted_external_tables"))
    reference_aliases = {ref.reference_id: {ref.reference_id, ref.url, ref.name, ref.connector, *ref.source_identifiers}
                         for ref in catalog.external_references}
    unapproved_scope = set(review["rejected_terms"]) | set(review["open_hypotheses"])
    source_bans = _scope_keys(rejected | unapproved_scope)
    if has_review and _scope_keys(accepted) & source_bans:
        raise ValueError("An accepted external source was rejected or remains an open hypothesis.")
    rejected_refs = {ref_id for ref_id, aliases in reference_aliases.items()
                     if _scope_keys(aliases - {None}) & source_bans}
    public_specs = {}
    if receipt_bound and include_verified_public:
        from harness.service_ontology.enrichment import _alias, _public_connector_spec, _reference_rejected

        denied = {_alias(name) for name in rejected | unapproved_scope}
        for ref in catalog.external_references:
            if not ref.provenance_sha256 or ref.reference_id in rejected_refs:
                continue
            spec = _public_connector_spec(ref)
            if _reference_rejected(catalog, ref, spec, ref.parameters or PublicParameters(), denied):
                rejected_refs.add(ref.reference_id)
            else:
                public_specs[ref.reference_id] = spec
    joined_public_refs = public_specs.keys() if receipt_bound else {
        ref.reference_id for ref in catalog.external_references
        if ref.status == "joined" and ref.connector and ref.reference_id not in rejected_refs
        and (ref.connector != "generic_public_table" or ref.provenance_sha256 is not None)
    }
    blocked_tables = set()
    recognized_external = set()
    for name, table in tables.items():
        aliases = {name, table.source_url, table.external_reference_id}
        if receipt_bound and table.external_reference_id:
            aliases.update(reference_aliases[table.external_reference_id])
            recognized_external.update(aliases & accepted)
        auto_public = table.external_reference_id in joined_public_refs
        if (table.status == "unavailable" or _scope_keys(aliases - {None}) & source_bans
                or (table.external_reference_id and not auto_public and not (aliases & accepted))):
            blocked_tables.add(name)
    for ref in catalog.external_references:
        if ref.status != "joined" or ref.reference_id in rejected_refs:
            blocked_tables.update(t.table_id for t in catalog.inventory if t.external_reference_id == ref.reference_id)
    row_grain_table = terms.get("row_grain_table") if receipt_bound else None
    if receipt_bound:
        approved_refs = {(item["table_id"], item["column"]) for field in ("grain_columns", "signal_columns", "outcome_columns")
                         for item in terms[field]}
        physical_refs = {(table.table_id, col.name) for table in tables.values() for col in table.columns}
        if (not terms["grain_columns"] and row_grain_table is None) or not approved_refs <= physical_refs:
            raise ValueError("Accepted grain, signals and outcomes require registered source columns.")
        if row_grain_table is not None:
            # A keyless observation is not an entity-level ID. Admit only the
            # signed single physical source's direct properties, no joined or
            # derived lineage, fabricated key, temporal or external relation.
            if (set(tables) != {row_grain_table} or tables[row_grain_table].status != "profiled"
                    or tables[row_grain_table].kind != "table" or tables[row_grain_table].external_reference_id
                    or catalog.external_references or catalog.relationships or len(entities) != 1
                    or any(entity.status != "defined" or entity.key or entity.available_at_column
                           for entity in entities.values())
                    or any(ancestors[key] != {key} or lineage[key] != {(row_grain_table,key[1])}
                           for key in properties)):
                raise ValueError("Row grain requires direct keyless observations from the one agreed physical table.")
        if accepted != recognized_external or any(t in blocked_tables for t, _ in approved_refs):
            raise ValueError("Accepted decision terms reference a rejected, unavailable or unapproved source.")
        for name in blocked_tables:
            source = tables[name]
            if source.external_reference_id and accepted & (
                {name, source.source_url} | reference_aliases[source.external_reference_id]
            ):
                raise ValueError("An accepted external source is rejected or is not joined to the ontology.")

    pinned_inputs = agreement.get("approved_inputs", terms.get("approved_inputs"))
    requested = pinned_inputs if pinned_inputs is not None else terms.get("signal_columns")
    allowed = resolve(requested, "approved_inputs") if requested is not None else {
        key for key, prop in properties.items() if prop.role in _INPUT_ROLES
    }
    if has_review and not receipt_bound and requested is not None:
        explicitly_requested = {value for value in requested if isinstance(value, str)}
        for value in requested:
            if isinstance(value, dict):
                table, column = (value["table_id"], value["column"]) if "table_id" in value else (
                    value["entity_id"], value["property"])
                explicitly_requested.update((column, f"{table}.{column}"))
        if _scope_keys(explicitly_requested) & _scope_keys(excluded_inputs | unapproved_scope):
            raise ValueError("An accepted input was excluded or remains an open hypothesis.")
    # Approval follows the physical source columns through aliases/derived properties.
    allowed_refs = set().union(*(lineage[key] for key in allowed)) if allowed else set()
    restricted_inputs = terms.get("input_scope") == "only_listed"
    first_party_tables, grain_refs = set(), set()
    if receipt_bound and include_first_party_inputs and pinned_inputs is None and not restricted_inputs:
        first_party_tables = {
            name for name, table in tables.items()
            if table.external_reference_id is None and table.kind == "table" and table.status == "profiled"
        }
        grain_refs = {(ref["table_id"], ref["column"]) for ref in terms["grain_columns"]}
    public_refs = set()
    for name, table in tables.items():
        if table.external_reference_id not in joined_public_refs or name in blocked_tables:
            continue
        if receipt_bound:
            features = set(public_specs[table.external_reference_id].feature_cols)
            if table.status == "profiled":
                public_refs.update((name, col.name) for col in table.columns if col.name in features)
        else:
            public_refs.update((name, col.name) for col in table.columns)
    history = resolve(agreement.get("history_only_inputs", terms.get("history_only_inputs", [])), "history_only_inputs")
    publications = agreement.get("feature_available_on", terms.get("feature_available_on", {}))
    if not isinstance(publications, dict):
        raise ValueError("feature_available_on must map features to ontology publication columns.")
    for name, clock in publications.items():
        resolve([name], "feature_available_on")
        resolve([clock], "feature_available_on clock")
    publications = dict(publications)
    # Carry the first-party clock through aliases. External version clocks have
    # already been applied at the ASOF join and need not exist in the base CSV.
    source_clocks = {}
    for key, prop in properties.items():
        clock = entities[key[0]].available_at_column
        if clock:
            for ref in prop.sources:
                if tables[ref.table_id].external_reference_id is None:
                    source_clocks.setdefault((ref.table_id, ref.column), set()).add(clock)
    explicit_excluded = _scope_keys(excluded | unapproved_scope)
    # Resolve source-level bans before iterating, so changing entity/property order
    # cannot launder an excluded or late physical column through a static alias.
    forbidden_refs = set(outcome_refs)
    if first_party_tables:
        forbidden_refs.update(ref for key in declared_outcomes for ref in lineage[key])
    forbidden_history_refs = set()
    explicitly_excluded_refs = set()
    late_properties = set()
    typed_clocks = approved_input_clocks(terms) if receipt_bound else None
    for key, prop in properties.items():
        basis = prop.availability_basis or ""
        direct_refs = {(s.table_id, s.column) for s in prop.sources}
        verified_asof = bool(receipt_bound and direct_refs and direct_refs <= public_refs)
        verified_input_time = (bool(direct_refs) and all(
            typed_clocks.get(ref) == prop.availability for ref in direct_refs
        ) if typed_clocks is not None else PREDECISION_BASIS.search(basis))
        if prop.availability in {"after_outcome", "unknown"} or LATE_BASIS.search(basis) or (
            receipt_bound and prop.availability in {"at_event", "after_close"}
            and not verified_asof and not verified_input_time
        ):
            late_properties.add(key)
        if not direct_refs:
            continue
        aliases = _scope_keys((key[1], f"{key[0]}.{key[1]}", *(
            alias for table, column in direct_refs for alias in (column, f"{table}.{column}"))))
        if key in late_properties or aliases & explicit_excluded:
            forbidden_refs.update(direct_refs)
        if prop.availability == "unknown" or aliases & explicit_excluded:
            forbidden_history_refs.update(direct_refs)
        if aliases & explicit_excluded:
            explicitly_excluded_refs.update(direct_refs)
    if receipt_bound and allowed_refs & explicitly_excluded_refs:
        raise ValueError("An accepted signal uses an excluded input through its source lineage.")
    if restricted_inputs:
        public_refs.intersection_update(allowed_refs)
    else:
        allowed_refs.update(public_refs)
    approved, history_only, late_history_ok, public_inputs = set(), set(), set(), set()
    name_counts = {}
    for key, prop in properties.items():
        name = key[1]
        name_counts[name] = name_counts.get(name, 0) + 1
        refs = lineage[key]
        chain = ancestors[key]
        aliases = {alias for parent in chain for alias in (parent[1], f"{parent[0]}.{parent[1]}")}
        aliases.update(alias for table, column in refs for alias in (column, f"{table}.{column}"))
        blocked = (bool(_scope_keys(aliases) & explicit_excluded) or any(t in blocked_tables for t, _ in refs)
                   or any(entities[parent[0]].status == "unavailable" for parent in chain) or not refs)
        late = bool(chain & late_properties)
        is_outcome = bool(refs & forbidden_refs)
        history_allowed = (not blocked and not refs & forbidden_history_refs
                           and all(properties[parent].availability != "unknown" for parent in chain))
        if key in history and history_allowed and name in publications:
            history_only.add(name)
        if not receipt_bound and history_allowed and prop.availability == "after_outcome" and not refs & outcome_refs:
            late_history_ok.add(name)
        entity = entities[key[0]]
        first_party_input = (
            bool(first_party_tables) and prop.role in _INPUT_ROLES
            and all(t in first_party_tables for t, _ in refs)
            and not any((source.table_id, source.column) in grain_refs for source in prop.sources)
            and all(entities[parent[0]].status == "materialized" or
                    (row_grain_table is not None and entities[parent[0]].status == "defined") for parent in chain)
        )
        if (not blocked and not late and not is_outcome and key not in history
                and (refs <= allowed_refs or first_party_input)
                and not column_input_exclusion(name, {"role": prop.role, "data_type": prop.data_type},
                                               metadata_columns=entity.key if receipt_bound else ())
                and name not in publications.values()):
            approved.add(name)
            for ref in refs:
                for clock in source_clocks.get(ref, ()):
                    if publications.setdefault(name, clock) != clock:
                        raise OntologyProposalConflict("An input has conflicting ontology or agreed publication clocks.",
                                                       reason="ontology_publication_clock_conflict")
            if refs & public_refs:
                public_inputs.add(name)
        else:
            excluded.add(name)
    # A shared output name cannot safely distinguish differently governed properties.
    approved -= excluded
    history_only = {name for name in history_only if name_counts[name] == 1}
    late_history_ok = {name for name in late_history_ok if name_counts[name] == 1}
    fields = dict(service_id=catalog.service_id, service_name=catalog.service_name,
                  recommended_track=track, decision_grain=grain, decision_time=decision_time,
                  approved_inputs=sorted(approved), history_only_inputs=sorted(history_only),
                  excluded_inputs=sorted(excluded), outcome_columns=sorted({key[1] for key in outcomes}),
                  feature_available_on={k: v for k, v in sorted(publications.items()) if k in approved | history_only},
                  rejected_sources=sorted(rejected))
    if has_review:
        fields.update(review, decision_terms=terms if receipt_bound or "decision_terms" in agreement or handoff else None,
                      rejected_external_tables=rejected_external)
    else:
        fields.update(dict.fromkeys(_SCOPE_FIELDS))
    return fields, late_history_ok, public_inputs & approved, outcome_bindings


def build_design_package(*, ontology: ServiceOntology | str | Path,
                         design_agreement: DesignAgreement | dict | Path | None = None,
                         consultation_receipt: dict | Path | None = None,
                         transcript: Transcript | dict | list | Path | None = None,
                         include_verified_public: bool = False) -> ValidatedDesignPackage:
    """Compile agreement metadata, optionally admitting public features for receipt-checked ASOF attachment."""
    agreement = _read_json(design_agreement) if isinstance(design_agreement, Path) else design_agreement
    receipt = _read_json(consultation_receipt) if isinstance(consultation_receipt, Path) else consultation_receipt
    turns = _read_json(transcript) if isinstance(transcript, Path) else transcript
    agreement = _normalize_agreement(agreement, consultation_receipt=receipt, transcript=turns)
    handoff = agreement.get("handoff") if isinstance(agreement, dict) and isinstance(agreement.get("handoff"), dict) else {}
    track = agreement.get("recommended_track", handoff.get("recommended_track")) if isinstance(agreement, dict) else None
    # Block non-model tracks before doing any ontology processing.
    if not isinstance(agreement, dict) or track not in {"predictive_modeling", "reframed_prediction"}:
        raise ValueError("recommended_track does not permit a training package.")
    agreement = json.loads(json.dumps(agreement, allow_nan=False))
    catalog, format_name = _load_ontology(ontology)
    normalized = catalog.model_dump(mode="json")
    # Persist eligibility rules so older packages revalidate against the same inputs.
    use_public = True if (
        include_verified_public and "consultation_receipt" in agreement
        and any(ref.provenance_sha256 for ref in catalog.external_references)
    ) else None
    include_first_party_inputs = True if "consultation_receipt" in agreement else None
    fields, _, _, _ = _compile_package_fields(
        catalog, agreement, include_verified_public=use_public, include_first_party_inputs=include_first_party_inputs,
    )
    return ValidatedDesignPackage(
        **fields, ontology_format=format_name,
        ontology_sha256=canonical_sha256(normalized), agreement_sha256=canonical_sha256(agreement),
        include_verified_public=use_public, include_first_party_inputs=include_first_party_inputs,
        ontology=normalized, agreement=agreement,
    )


def save_design_package(package: ValidatedDesignPackage, path, *, exclusive: bool = False) -> Path:
    checked = ValidatedDesignPackage.model_validate(package.model_dump(mode="json"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(checked.model_dump_json(indent=2) + "\n")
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
    auxiliary_target_cols: list[str] = Field(default_factory=list)
    target_source: DecisionColumn | None = None
    prediction_spec: PredictionSpec
    objective_spec: ObjectiveSpec | None = None
    decision_grain: Text
    decision_time: Text
    feature_cols: list[str]
    column_types: dict[str, str] = Field(default_factory=dict)
    feature_subsets: dict[str, list[str]] | None = None
    slice_specs: list[dict] | None = None
    primary_slice_id: Text | None = None
    history_feature_cols: list[str] | None = None
    feature_available_on: dict[str, str] = Field(default_factory=dict)
    split_mode: str
    origin_col: str | None = None
    target_on_col: str | None = None
    target_maturity_days: StrictInt | Literal["month_end"] | None = None
    available_on_col: str | None = None
    cohort_on_col: str | None = None
    cohort_max_lead_days: int | None = None
    group_col: str | None = None
    row_id_col: str | None = None
    folds: list[dict] = Field(default_factory=list)
    confirmation_folds: list[dict] = Field(default_factory=list)
    confirmation_fraction: float | None = None
    n_splits: int | None = None
    screen_fold_ids: list[str] | None = None
    holdout_start: str | None = None
    holdout_sha256: SHA256
    holdout_identity_sha256: SHA256 | None = None
    duplicate_unit_col: str | None = None
    gate: dict = Field(default_factory=dict)
    gate_metric: str | None = None
    secondary_gates: dict = Field(default_factory=dict)
    rule_baselines: list[str] = Field(default_factory=list)
    temporal_rule_baselines: dict = Field(default_factory=dict)
    categorical_rule_baselines: list[str] = Field(default_factory=list)
    miss_cost: float | None = None
    false_alarm_cost: float | None = None
    capacity: int | None = None
    classes: list[ClassLabel] | None = None
    seed: int = 0
    final_fit_scope: FinalFitScope = "development_excluding_confirmation"
    timestamp_trust: str | None = None
    conservative_lag_assumption: str | None = None
    history_policy: Literal["rolling_observed"] | None = None
    history_max_origins: int | None = None
    min_promotion_gain: float | None = None
    regression_large_shortfall_threshold: float | None = None
    release_regression_holdout_rows: bool | None = None
    release_error_examples: bool | None = None
    timeout: float | None = None

    @property
    def settlement_column(self) -> str | None:
        from ._referee_data import _settlement_column

        return _settlement_column(self.target_on_col, self.target_maturity_days)

    @model_serializer(mode="wrap")
    def serialize_contract(self, handler):
        document = handler(self)
        if self.primary_slice_id is None:
            document.pop("primary_slice_id", None)
        if not self.auxiliary_target_cols:
            document.pop("auxiliary_target_cols", None)
        if self.target_source is None:
            document.pop("target_source", None)
        if self.target_maturity_days is None:
            document.pop("target_maturity_days", None)
        if self.duplicate_unit_col is None:
            document.pop("duplicate_unit_col", None)
        if self.holdout_identity_sha256 is None:
            document.pop("holdout_identity_sha256", None)
        if self.release_error_examples is None:
            document.pop("release_error_examples", None)
        return document

    @model_validator(mode="after")
    def check_recipe(self):
        if self.split_mode != "chronological" and self.folds:
            raise ValueError("folds requires split_mode='chronological'.")
        prediction_classes = self.prediction_spec.classes
        if (self.prediction_spec.task != self.task or prediction_classes != self.classes
                or [type(label) for label in prediction_classes or ()] != [type(label) for label in self.classes or ()]
                or self.prediction_spec.capacity != self.capacity):
            raise ValueError("prediction_spec must agree with execution task, classes and capacity.")
        features = set(_names(self.feature_cols, "feature_cols"))
        reserved = {self.target_col, self.origin_col, self.settlement_column, self.available_on_col,
                    self.cohort_on_col, self.group_col, self.row_id_col, *self.feature_available_on.values()} - {None}
        if not features or features & reserved:
            raise ValueError("feature_cols must be nonempty and separate from target/metadata columns.")
        if not set(self.feature_available_on) <= features:
            raise ValueError("Publication clocks must belong to selected features.")
        subsets = self.feature_subsets or {}
        if any(not cols or not set(_names(cols, "feature_subsets")) <= features for cols in subsets.values()):
            raise ValueError("feature_subsets must use nonempty subsets of selected features.")
        if "all_features" in subsets and set(subsets["all_features"]) != features:
            raise ValueError("all_features must include every selected feature.")
        if not set(self.rule_baselines + self.categorical_rule_baselines) <= features:
            raise ValueError("Rule baselines must use approved features.")
        from ._referee_metrics import objective_for
        from .referee import parse_recipe

        recipe = parse_recipe(_recipe_dict(self))
        if self.screen_fold_ids is not None:
            registered = _names(self.screen_fold_ids, "screen_fold_ids")
            if not registered or not set(registered).issubset(recipe.search_fold_ids):
                raise ValueError("screen_fold_ids must be a nonempty unique subset of Search fold IDs.")
        if self.prediction_spec.primary_metric != objective_for(recipe).metric_id:
            raise ValueError("primary_metric must match the referee objective metric.")
        return self


_KINDS = {"regression": "value", "binary": "probability", "multiclass": "probabilities", "ranking": "score"}


def _declared_type(prop):
    data_type = prop.data_type.strip().lower()
    role = (prop.role or "").strip().lower()
    if role in {"category", "categorical", "code"}:
        return "categorical"
    if role in {"key", "identity", "identifier"} and data_type not in {"date", "datetime", "timestamp"}:
        return "identifier"
    return data_type


def _target_type(types):
    if len(types) != 1:
        raise ValueError("The agreed target source has conflicting ontology data types.")
    return next(iter(types))


def _column_types(catalog, columns):
    types_by_name = {}
    for entity in catalog.entities:
        for prop in entity.properties:
            if prop.name not in columns:
                continue
            types_by_name.setdefault(prop.name, set()).add(_declared_type(prop))
    if any(len(types) != 1 for types in types_by_name.values()):
        raise ValueError("Selected columns have conflicting ontology data types.")
    return {name: next(iter(types)) for name, types in sorted(types_by_name.items())}


class RegressionCostConflict(ValueError):
    """An evaluation objective disagrees with customer-approved unit costs."""


def regression_cost_objective(terms, config) -> ObjectiveSpec | None:
    """Resolve fixed unit costs without changing the score scale or an explicit gate."""
    from ._referee_metrics import validate_objective

    costs = {key: terms.get(key) for key in ("under_cost", "over_cost")}
    if config.get("task") != "regression":
        if any(value is not None for value in costs.values()):
            raise RegressionCostConflict("Evaluation must use the agreed regression costs.")
        return None
    specs = [validate_objective("regression", source["objective_spec"])
             for source in (terms, config) if source.get("objective_spec") not in (None, {})]
    if any(value is not None for value in costs.values()):
        expected = validate_objective("regression", {"metric_id": "asymmetric_cost", "params": costs})
    else:
        expected = next((spec for spec in specs if spec.metric_id == "asymmetric_cost"), None)
        if expected is None:
            return None
    choices = {expected.metric_id: expected}
    # Equal weights other than one rescale the score and any absolute thresholds.
    if expected.params["under_cost"] == expected.params["over_cost"] == 1:
        choices["mae"] = ObjectiveSpec(metric_id="mae")
    gate = terms.get("gate_metric") or config.get("gate_metric")
    if ((gate is not None and (not isinstance(gate, str) or gate not in choices))
            or config.get("gate_metric") not in (None, gate)
            or any(spec not in choices.values() for spec in specs)):
        raise RegressionCostConflict("Evaluation must use the agreed regression costs.")
    if gate is not None:
        return choices[gate]
    return specs[0] if specs else expected


def build_execution_contract(package: ValidatedDesignPackage, config: dict) -> ExecutionContract:
    from ._referee_metrics import objective_for, validate_objective

    package = ValidatedDesignPackage.model_validate(package.model_dump(mode="json"))
    if not isinstance(config, dict):
        raise ValueError("config must be an object.")
    values = dict(config)
    values.setdefault("gate", {})
    task = values.get("task")
    if task not in _KINDS:
        raise ValueError("Unsupported task.")
    catalog = ServiceOntology.model_validate(package.ontology)
    handoff = package.agreement.get("handoff") if isinstance(package.agreement.get("handoff"), dict) else {}
    terms = package.agreement.get("decision_terms", handoff.get("decision_terms", package.agreement))
    _, late_history_ok, standard_public_inputs, outcome_bindings = _compile_package_fields(
        catalog, package.agreement, include_verified_public=package.include_verified_public,
        include_first_party_inputs=package.include_first_party_inputs,
    )
    history = values.get("history_feature_cols")
    requested_history = set(_names(history, "history_feature_cols")) if history is not None else None
    if history is not None and values.get("history_policy") != "rolling_observed":
        raise ValueError("history_feature_cols requires history_policy='rolling_observed'.")
    requested_clocks = values.get("feature_available_on")
    if requested_clocks is None:
        requested_clocks = {}
    if not isinstance(requested_clocks, dict):
        raise ValueError("feature_available_on must be an object.")
    approved_history = set()
    if values.get("history_policy") == "rolling_observed":
        approved_history = set(package.history_only_inputs)
        if requested_history is not None:
            approved_history |= late_history_ok & requested_clocks.keys()
            approved_history &= requested_history
    allowed_features = set(package.approved_inputs) | approved_history
    effective_excluded = set(package.excluded_inputs) - approved_history
    features = _names(values.setdefault("feature_cols", list(package.approved_inputs)), "feature_cols")
    if set(features) - allowed_features or set(features) & effective_excluded:
        raise ValueError("feature_cols request excluded or unapproved inputs.")
    target = values.get("target_col")
    if target not in package.outcome_columns:
        raise ValueError("target_col must match package.outcome_columns.")
    approved_bindings = outcome_bindings.get(target, {})
    if not approved_bindings:
        raise ValueError("target_col must resolve to one agreed physical outcome source.")
    target_source = values.get("target_source")
    if target_source is not None:
        ref = DecisionColumn.model_validate(target_source)
        source = (ref.table_id, ref.column)
        if source not in approved_bindings:
            raise ValueError("target_source must match the agreed physical outcome for target_col.")
    else:
        physical_sources = {(table.table_id, column.name) for table in catalog.inventory
                            for column in table.columns if column.name == target}
        if len(approved_bindings) > 1 or physical_sources - approved_bindings.keys():
            raise ValueError("target_col needs exact physical lineage when its name can refer to another source.")
        [source] = approved_bindings
    values["target_source"] = {"table_id": source[0], "column": source[1]}
    clocks = {k: v for k, v in package.feature_available_on.items()
              if k in features and v != values.get("origin_col")}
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
    typed_columns = set(features) | set(values["feature_available_on"].values())
    typed_columns.update(values.get(name) for name in (
        "origin_col", "target_on_col", "available_on_col", "cohort_on_col", "group_col", "row_id_col",
    ))
    column_types = _column_types(catalog, typed_columns)
    column_types[target] = _target_type(approved_bindings[source])
    auxiliary = _names(values.get("auxiliary_target_cols", []), "auxiliary_target_cols")
    if auxiliary:
        # Preserve physical lineage for training-only outcomes as for the primary label.
        from .contract import _is_numeric

        observed = {
            prop.name for entity in catalog.entities if entity.status == "materialized"
            for prop in entity.properties if prop.availability == "after_outcome" and not prop.derived_from
            and any(ref.table_id == source[0] and ref.column == prop.name for ref in prop.sources)
        }
        metadata = {name for entity in catalog.entities for name in (*entity.key, entity.available_at_column)}
        for name in auxiliary:
            binding = (source[0], name)
            approved = outcome_bindings.get(name, {})
            if (name == target or binding == source or binding not in approved or name not in observed
                    or column_input_exclusion(name, {}, metadata_columns=metadata) == "key_or_clock"
                    or not _is_numeric(_target_type(approved[binding]))):
                raise ValueError("auxiliary_target_cols must be distinct, agreed numeric outcomes in the target table.")
            column_types[name] = _target_type(approved[binding])
    else:
        values.pop("auxiliary_target_cols", None)
    if "column_types" in values and values["column_types"] != column_types:
        raise ValueError("config cannot override ontology column_types.")
    values["column_types"] = column_types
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
    for name in ("capacity", "miss_cost", "false_alarm_cost", "gate_metric", "feature_subsets",
                 "slice_specs", "primary_slice_id"):
        if terms.get(name) is not None:
            if name in values and values[name] != terms[name]:
                raise ValueError(f"config cannot override agreed {name}.")
            values[name] = terms[name]
    if terms.get("preserve_class_ratio") and values.get("split_mode") != "stratified_kfold":
        raise ValueError("config cannot override agreed class proportions.")
    agreed_objective = terms.get("objective_spec")
    cost_objective = regression_cost_objective(terms, values)
    if cost_objective is not None:
        values["objective_spec"] = cost_objective
    elif agreed_objective is not None and agreed_objective != {}:
        agreed = validate_objective(task, agreed_objective)
        if "objective_spec" in values and (values["objective_spec"] is None
                                          or validate_objective(task, values["objective_spec"]) != agreed):
            raise ValueError("config cannot override agreed objective_spec.")
        values["objective_spec"] = agreed
    objective = objective_for(values)
    if values.get("objective_spec") is not None:
        values["objective_spec"] = objective.model_dump(mode="json")
        for field, parameter in (("capacity", "k"), ("miss_cost", "miss_cost"), ("false_alarm_cost", "false_alarm_cost")):
            if parameter not in objective.params:
                continue
            expected = objective.params[parameter]
            if values.get(field) is not None and values[field] != expected:
                raise ValueError(f"{field} must agree with objective_spec.")
            values[field] = expected
    values.setdefault("prediction_spec", dict(task=task, output_kind=_KINDS[task],
                      classes=values.get("classes"), capacity=values.get("capacity"), primary_metric=objective.metric_id))
    values.setdefault("contract_id", "execution-" + canonical_sha256(values)[:24])
    return ExecutionContract.model_validate(values)


def _recipe_dict(contract):
    document = contract.model_dump(mode="json", exclude_none=True)
    document.pop("screen_fold_ids", None)
    document.pop("target_source", None)
    for name in ("schema_version", "package_sha256", "agreement_sha256", "ontology_sha256",
                 "prediction_spec", "decision_grain", "decision_time"):
        document.pop(name)
    if contract.split_mode != "chronological":
        document.pop("folds")
    return document


def execution_contract_to_referee_recipe(contract: ExecutionContract) -> dict:
    # Revalidate even a model whose mutable lists were changed after construction.
    checked = ExecutionContract.model_validate(contract.model_dump(mode="json"))
    return _recipe_dict(checked)
