"""Convert an approved broker proposal into the service catalog contract."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from json import loads
from typing import TYPE_CHECKING
from urllib.parse import quote

from harness.broker.context import RoleArtifact, RoleScope
from harness.broker.dto import EntityProposal, OntologyProposal
from harness.broker.injection_guard import InjectionBlocked, validate_output
from harness.broker.ontology_validation import OntologySource, OntologySources, _comparable
from harness.contracts.common import canonical_sha256

from .catalog import ServiceOntology

if TYPE_CHECKING:
    from harness.broker.service import Receipt


_CATALOG_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}\Z")
_CARDINALITIES = {"one_to_one": "1:1", "one_to_many": "1:N", "many_to_one": "N:1", "unknown": "unknown"}


def _catalog_id(value: str, kind: str) -> str:
    if _CATALOG_ID.fullmatch(value):
        return value
    return f"{kind}-{canonical_sha256(value)[:24]}"


def _artifact_entries(value, kind, default_id):
    if value is None:
        return []
    if isinstance(value, RoleArtifact):
        if value.kind != kind:
            raise ValueError("Unexpected ontology input artifact kind")
        scope = RoleScope(value.case_id, value.episode_id, "ontology", "ONTOLOGY_BUILDING")
        entry = {"artifact_id": value.artifact_id, "kind": kind, "content": value.snapshot(scope)}
        if value.verified_metadata_json is not None:
            entry["verified_source_metadata"] = loads(value.verified_metadata_json)
        return [entry]
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return [entry for item in value for entry in _artifact_entries(item, kind, default_id)]
    if not isinstance(value, Mapping):
        raise ValueError("Ontology source metadata must be a mapping or artifact")
    if "artifacts" in value:
        return [entry for entry in _artifact_entries(value["artifacts"], kind, default_id) if entry["kind"] == kind]
    if "artifact_id" in value and "content" in value:
        return [dict(value, kind=value.get("kind", kind))]
    fields = {"columns", "tables", "inventory", "files", "sources", "physical_sources", "external_references",
              "table_id", "source_artifact_id", "source_url", "url", "service", "service_id", "service_name", "scope"}
    if value and not fields.intersection(value) and all(isinstance(record, Mapping) for record in value.values()):
        return [{"artifact_id": key, "kind": kind,
                 "content": {"source_artifact_id": key, **record} if kind == "approved_source_metadata" else dict(record)}
                for key, record in value.items()]
    return [{"artifact_id": value.get("artifact_id", default_id), "kind": kind, "content": dict(value)}]


def _source_key(source: OntologySource) -> tuple[str, str]:
    return source.artifact_id, source.table_id


def _first_text(*values, default=None):
    return next((value for value in values if isinstance(value, str) and value.strip()), default)


def _safe_metadata_text(*values, default=None):
    for value in values:
        if not isinstance(value, str) or not value.strip() or value.lower().startswith("file:"):
            continue
        try:
            validate_output({"value": value}, "")
        except InjectionBlocked:
            continue
        return value
    return default


def _check_physical_names(source):
    for value in (source.artifact_id, source.table_id, *source.columns):
        if _safe_metadata_text(value) is None:
            raise ValueError("Protected content in a physical source identifier")


def _approval_entries(entries):
    approvals = {}
    service = {}
    for entry in entries:
        content = entry["content"]
        service.update({key: content[key] for key in ("service_id", "service_name", "scope") if key in content})
        if isinstance(content.get("service"), Mapping):
            service.update(content["service"])
        if isinstance(content.get("reference_id"), str):
            approvals[content["reference_id"]] = content
        refs = content.get("external_references", [])
        if isinstance(refs, Mapping):
            approvals.update({key: ref for key, ref in refs.items() if isinstance(ref, Mapping)})
        elif isinstance(refs, list):
            approvals.update({ref["reference_id"]: ref for ref in refs
                              if isinstance(ref, Mapping) and isinstance(ref.get("reference_id"), str)})
    return service, approvals


def _table_inventory(source, table_id, external_reference_id):
    profile = source.profile or {}
    approval = source.approved or {}
    record = {**profile, **approval}
    status = source.status
    rows = next((profile[key] for key in ("rows", "row_count", "n_rows") if type(profile.get(key)) is int), None)
    source_hash = _first_text(profile.get("sha256"), profile.get("source_sha256"), profile.get("file_sha256"))
    kind = "documentation" if record.get("kind") == "documentation" else "table"
    if status == "materialized":
        status = "profiled" if source.observed else "documented"
    return {
        "table_id": table_id,
        "source_url": _safe_metadata_text(record.get("source_url"), record.get("url"),
                                          default=f"urn:harness:artifact:{quote(source.artifact_id, safe='')}"),
        "asset": _safe_metadata_text(record.get("asset"), record.get("filename"), default=source.artifact_id),
        "table": _safe_metadata_text(record.get("table"), record.get("name"), default=source.table_id),
        "grain": _safe_metadata_text(record.get("grain"), default="Source record grain is unverified."),
        "status": status,
        "columns": [_source_column(name, meta) for name, meta in source.columns.items()] if status != "unavailable" else [],
        "rows": rows if status == "profiled" else None,
        "sha256": source_hash if status == "profiled" else None,
        "license": _safe_metadata_text(approval.get("license"), profile.get("license")),
        "kind": kind,
        "external_reference_id": external_reference_id,
    }


def _source_column(name, meta):
    return {
        "name": name,
        "data_type": _safe_metadata_text(meta.get("data_type"), meta.get("type"), meta.get("dtype"), default="unknown"),
        "meaning": _safe_metadata_text(meta.get("meaning"), meta.get("description"), default=f"Source column {name}"),
        "nullable": meta.get("nullable") if type(meta.get("nullable")) is bool else None,
    }


def _catalog_property(column, table_id, physical, declared, *, excluded):
    meta = physical.get(column, {})
    description = declared.meaning if declared else meta.get("meaning", f"Source column {column}")
    notes = []
    if declared:
        notes.append(f"The ontology classifies this column as {declared.role}.")
        if declared.special_values:
            notes.append("Special values include " + " / ".join(declared.special_values) + ".")
    actual_availability = declared.availability if declared else "unknown"
    basis = declared.availability_basis if declared else None
    if excluded or (declared and declared.role == "outcome" and actual_availability != "after_outcome"):
        reason = "Excluded from decision inputs." if excluded else "Declared outcome, excluded from decision inputs."
        basis = " ".join(filter(None, (basis, f"{reason} The reported availability is {actual_availability}.")))
        actual_availability = "unknown"
    return {
        "name": column,
        "data_type": declared.data_type if declared else meta.get("data_type", "unknown"),
        "meaning": " ".join((description, *notes)),
        "availability": actual_availability,
        "availability_basis": basis,
        "sources": [{"table_id": table_id, "column": column}] if column in physical else [],
    }


@dataclass(frozen=True)
class _EntityBinding:
    proposal: EntityProposal
    entity_id: str
    table_id: str | None
    source: OntologySource | None


def _entity(binding, tables, related_columns, excluded):
    proposal = binding.proposal
    table = tables.get(binding.table_id, {})
    physical = {column["name"]: column for column in table.get("columns", [])}
    declared = {prop.column: prop for prop in proposal.properties or []}
    columns = dict.fromkeys([*declared, *proposal.key_columns, *related_columns])
    if proposal.available_at_column:
        columns[proposal.available_at_column] = None
    status = "defined"
    if proposal.source_status == "unavailable" or table.get("status") == "unavailable":
        status = "unavailable"
    elif proposal.source_status != "documented" and table.get("status") == "profiled" and proposal.key_columns:
        status = "materialized"
    source_names = {proposal.name, proposal.source_artifact_id}
    if binding.source:
        source_names.add(binding.source.table_id)
    return {
        "entity_id": binding.entity_id,
        "description": proposal.meaning,
        "grain": _first_text(proposal.grain, table.get("grain"), default="Entity grain is unverified."),
        "status": status,
        "key": proposal.key_columns,
        "properties": [_catalog_property(column, binding.table_id, physical, declared.get(column),
                                          excluded=bool(excluded & ({_comparable(column)} | {
                                              _comparable(f"{name}.{column}") for name in source_names
                                          }))) for column in columns],
    }


def _relationships(payload, bindings):
    links = []
    related_columns = {name: [] for name in bindings}
    for number, proposal in enumerate(payload.relationships, start=1):
        left = bindings[proposal.left_entity]
        right = bindings[proposal.right_entity]
        related_columns[proposal.left_entity].extend(proposal.left_columns)
        related_columns[proposal.right_entity].extend(proposal.right_columns)
        evidence = proposal.evidence
        if evidence and proposal.temporal_condition:
            evidence = f"{evidence} The temporal condition is {proposal.temporal_condition}."
        description = f"{proposal.left_entity} to {proposal.right_entity}"
        if proposal.temporal_condition and evidence is None:
            description = f"{description}. The temporal condition is {proposal.temporal_condition}."
        links.append({
            "relationship_id": f"relationship-{number}", "from_entity": left.entity_id, "to_entity": right.entity_id,
            "meaning": description, "cardinality": _CARDINALITIES[proposal.expected_cardinality],
            "status": proposal.status if proposal.status in {"validated", "unavailable"} else "defined",
            "keys": [{"from_property": first, "to_property": second}
                     for first, second in zip(proposal.left_columns, proposal.right_columns, strict=True)],
            "evidence": evidence,
        })
    return links, related_columns


def _cover_unmapped_columns(tables, entities):
    covered = {(ref["table_id"], ref["column"]) for entity in entities if entity["status"] != "unavailable"
               for prop in entity["properties"] for ref in prop["sources"]}
    existing = {entity["entity_id"] for entity in entities}
    for table_id, table in tables.items():
        physical = {column["name"]: column for column in table["columns"]}
        missing = [name for name in physical if (table_id, name) not in covered]
        if not missing:
            continue
        entity_id = f"inventory-{canonical_sha256(table_id)[:24]}"
        if entity_id in existing:
            raise ValueError("Source coverage would duplicate an entity identifier")
        existing.add(entity_id)
        entities.append({
            "entity_id": entity_id, "description": f"Unassigned source columns in {table['table']}",
            "grain": table["grain"], "status": "defined", "key": [],
            "properties": [_catalog_property(name, table_id, physical, None, excluded=False) for name in missing],
        })


def _accepted_proposal(proposal):
    if isinstance(proposal, OntologyProposal):
        return proposal
    if not isinstance(proposal, Mapping):
        proposal = proposal.envelope
    if proposal.get("actor", "ontology") != "ontology":
        raise ValueError("Expected a proposal from the ontology role")
    payload = dict(proposal["payload"])
    # Broker receipts omit nullable fields, including this required provider field.
    payload["entities"] = [{"available_at_column": None, **item} for item in payload["entities"]]
    return OntologyProposal.model_validate({"action": proposal["action"], "payload": payload})


def _catalog_references(payload, reference_sources, approvals, table_ids, links, bindings, tables):
    entity_tables = {binding.entity_id: binding.table_id for binding in bindings.values()}
    references = []
    for ref in payload.external_references or []:
        source = reference_sources[ref.reference_id]
        table_id = table_ids.get(_source_key(source)) if source else None
        table = tables.get(table_id, {})
        source_approval = source.approved if source else None
        approved = {**(source_approval or {}), **approvals.get(ref.reference_id, {})}
        reference_id = _catalog_id(ref.reference_id, "reference")
        relationship_ids = []
        if ref.status == "joined":
            for link in links:
                left, right = (entity_tables[link[name]] for name in ("from_entity", "to_entity"))
                if link["status"] != "validated" or (left == table_id) == (right == table_id):
                    continue
                other = tables.get(right if left == table_id else left)
                key_name = "from_property" if left == table_id else "to_property"
                if other and other["external_reference_id"] is None and set(ref.join_keys) == {
                    key[key_name] for key in link["keys"]
                }:
                    relationship_ids.append(link["relationship_id"])
        details = [f"The join uses {', '.join(ref.join_keys)}."] if ref.join_keys else []
        if ref.effective_at_column:
            details.append(f"The effective clock is {ref.effective_at_column}.")
        if ref.published_at_column:
            details.append(f"The publication clock is {ref.published_at_column}.")
        if not details:
            details.append("No physical join has been established.")
        references.append({
            "reference_id": reference_id,
            "name": _safe_metadata_text(approved.get("name"), default=ref.reference_id),
            "url": _safe_metadata_text(approved.get("url"), approved.get("source_url"), table.get("source_url"),
                                       default=f"urn:harness:reference:{quote(ref.reference_id, safe='')}"),
            "status": ref.status,
            "rationale": ref.rationale,
            "join_or_blocker": " ".join(details),
            "evidence": _safe_metadata_text(approved.get("evidence"), approved.get("prepublication_evidence"),
                                    approved.get("publication_basis"),
                                    *(link["evidence"] for link in links if link["relationship_id"] in relationship_ids)),
            "license": _safe_metadata_text(approved.get("license"), table.get("license")),
            "relationship_ids": relationship_ids,
        })
        if ref.connector:
            references[-1].update({
                "connector": ref.connector,
                "parameters": ref.parameters.model_dump(exclude_none=True) if ref.parameters else None,
                "base_entity": bindings[ref.base_entity].entity_id if ref.base_entity else None,
                "left_on": ref.left_on or [], "right_on": ref.right_on or [],
                "source_identifiers": list(dict.fromkeys(filter(None, (
                    ref.reference_id, ref.source_artifact_id, source.table_id if source else None, table_id,
                )))),
            })
    return references


def _gaps_and_actions(payload, bindings, entities):
    entity_status = {entity["entity_id"]: entity["status"] for entity in entities}
    gaps = [{
        "gap_id": _catalog_id(gap.gap_id, "gap"), "description": gap.description,
        "affected_entities": [bindings[name].entity_id for name in gap.affected_entities],
        "blocks_tasks": [_catalog_id(task, "action") for task in gap.blocks_decisions],
        "resolution": gap.resolution or gap.required_source,
        "required_source": gap.required_source if gap.resolution else None,
        "data_category": gap.data_category,
        "join_keys": gap.join_keys or [], "required_columns": gap.required_columns or [],
        "required_timestamp_column": gap.required_timestamp_column, "expected_cadence": gap.expected_cadence,
        "reference_id": _catalog_id(gap.reference_id, "reference") if gap.reference_id else None,
    } for gap in payload.gaps or []]
    for entity in entities:
        entity_id = entity["entity_id"]
        if entity["status"] == "unavailable" and not any(entity_id in gap["affected_entities"] for gap in gaps):
            gaps.append({
                "gap_id": f"source-gap-{canonical_sha256(entity_id)[:24]}",
                "description": "The source for this entity is unavailable.",
                "affected_entities": [entity_id], "blocks_tasks": [],
                "resolution": "Obtain and verify the approved source metadata and physical profile.",
            })
    actions = []
    for action in payload.actions or []:
        action_id = _catalog_id(action.action_id, "action")
        binding = bindings[action.entity_name]
        unavailable = entity_status[binding.entity_id] == "unavailable"
        actions.append({
            "action_id": action_id, "entity_id": binding.entity_id, "description": action.description,
            "required_properties": [action.target_property], "kind": "read_only_review",
            "required_permission": "service_analyst", "requires_human_approval": True,
            "blocked_by_gaps": [gap["gap_id"] for gap in gaps if action_id in gap["blocks_tasks"]
                                or unavailable and binding.entity_id in gap["affected_entities"]],
            "provenance": [f"Approved broker proposal for source {binding.proposal.source_artifact_id}.",
                           f"The decision time is {action.decision_time}."],
        })
    return gaps, actions


def ontology_proposal_to_service_ontology(
    proposal: OntologyProposal | Receipt | Mapping,
    data_profile: Mapping | RoleArtifact | Sequence,
    approved_source_metadata: Mapping | RoleArtifact | Sequence | None = None,
    *,
    service_id: str | None = None,
    service_name: str | None = None,
    scope: str | None = None,
    design_agreement=None,
    enrichment_dir=None,
    enrichment_options: Mapping | None = None,
) -> ServiceOntology:
    """Translate an accepted proposal and its approved inputs, without opening sources.

    Profiles may be broker artifacts, JSON envelopes, or a mapping keyed by
    artifact ID. A bare profile uses the sole referenced artifact ID. Approved
    metadata can provide catalog identity and external-source license/evidence.
    A profile without a physical row count and SHA-256 supplies a documented
    schema. Proposed actions always require human approval.

    Supply an enrichment directory to resolve public candidates in the explicit
    pre-modeling stage and write the operator request bundle.
    """
    approved_proposal = _accepted_proposal(proposal)
    if approved_proposal.action != "propose_ontology":
        raise ValueError("A clarification does not define a service ontology")
    payload = approved_proposal.payload
    source_ids = {entity.source_artifact_id for entity in payload.entities} | {
        ref.source_artifact_id for ref in payload.external_references or [] if ref.source_artifact_id
    }
    default_id = next(iter(source_ids)) if len(source_ids) == 1 else "data-profile"
    profiles = _artifact_entries(data_profile, "data_profile", default_id)
    approved = _artifact_entries(approved_source_metadata, "approved_source_metadata", "approved-source-metadata")
    sources = OntologySources([*profiles, *approved])
    service, _ = _approval_entries(profiles)
    service_approval, approvals = _approval_entries(approved)
    service.update(service_approval)

    bindings = {}
    table_ids = {}
    table_counts = Counter(source.table_id for source in sources.tables)
    for source in sources.tables:
        _check_physical_names(source)
        name = f"{source.artifact_id}:{source.table_id}" if table_counts[source.table_id] > 1 else source.table_id
        table_ids[_source_key(source)] = _catalog_id(name, "table")
    for entity in payload.entities:
        if entity.name in bindings:
            raise ValueError("Duplicate proposal entity name")
        table_id = entity.source_table_id
        if table_id is not None and not table_id.strip():
            raise ValueError("A source table identifier must be nonempty")
        source = sources.resolve(entity.source_artifact_id, table_id or entity.name, exact=table_id is not None)
        if source is None and (table_id is not None or entity.source_status not in {"documented", "unavailable"}):
            raise ValueError("An entity needs an unambiguous source profile")
        bindings[entity.name] = _EntityBinding(entity, _catalog_id(entity.name, "entity"),
                                              table_ids[_source_key(source)] if source else None, source)
    reference_sources = {}
    external_tables = {}
    for ref in payload.external_references or []:
        source = sources.resolve(ref.source_artifact_id, ref.reference_id) if ref.source_artifact_id else None
        reference_sources[ref.reference_id] = source
        if source is not None:
            key = _source_key(source)
            if key in external_tables:
                raise ValueError("A source table must have one external reference")
            external_tables[key] = _catalog_id(ref.reference_id, "reference")
    undeclared_external = {}
    for source in sources.tables:
        key = _source_key(source)
        if source.external and key not in external_tables:
            ref_id = f"external-{canonical_sha256(key)[:24]}"
            external_tables[key] = ref_id
            undeclared_external[ref_id] = table_ids[key]
    tables = {table_id: _table_inventory(source, table_id, external_tables.get(_source_key(source)))
              for source in sources.tables for table_id in [table_ids[_source_key(source)]]}
    excluded = {_comparable(name) for name in payload.excluded_inputs or []}
    links, related_columns = _relationships(payload, bindings)
    for action in payload.actions or []:
        related_columns[action.entity_name].append(action.target_property)
    entities = [_entity(binding, tables, related_columns[name], excluded) for name, binding in bindings.items()]
    _cover_unmapped_columns(tables, entities)
    catalog_refs = _catalog_references(payload, reference_sources, approvals, table_ids, links, bindings, tables)
    catalog_refs.extend({
        "reference_id": ref_id, "name": tables[table_id]["table"], "url": tables[table_id]["source_url"],
        "status": "reference_only", "rationale": "The source metadata identifies an external source.",
        "join_or_blocker": "An approved join is required for decision inputs.",
        "license": tables[table_id]["license"],
    } for ref_id, table_id in undeclared_external.items())
    gaps, actions = _gaps_and_actions(payload, bindings, entities)

    identity = _safe_metadata_text(service_id, service.get("service_id"), default="service")
    catalog_scope = [_safe_metadata_text(scope, service.get("scope"), default="Broker-approved service ontology.")]
    if payload.decision_grain:
        catalog_scope.append(f"The decision grain is {payload.decision_grain}.")
    if payload.excluded_inputs:
        catalog_scope.append("The decision excludes " + ", ".join(payload.excluded_inputs) + ".")
    if payload.open_questions:
        catalog_scope.extend(payload.open_questions)
    rejected_sources = []
    if design_agreement is not None:
        from .enrichment import _rejection_names

        rejected_sources = sorted(_rejection_names(design_agreement))
    ontology = ServiceOntology.model_validate({
        "service_id": _catalog_id(identity, "service"),
        "service_name": _safe_metadata_text(service_name, service.get("service_name"), default=identity),
        "scope": " ".join(catalog_scope), "inventory": list(tables.values()), "entities": entities,
        "relationships": links, "external_references": catalog_refs, "gaps": gaps, "actions": actions,
        "rejected_sources": rejected_sources,
    })
    if enrichment_dir is not None:
        from .enrichment import enrich_ontology

        return enrich_ontology(ontology, enrichment_dir, **(enrichment_options or {}))
    if enrichment_options:
        raise ValueError("Enrichment options need an enrichment directory.")
    return ontology
