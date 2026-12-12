"""Source coverage, relationship evidence, and lineage for a service ontology."""

from collections import defaultdict
from collections.abc import Iterable
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, ClassVar, Literal, Self

from pydantic import Field, model_serializer, model_validator

from harness.contracts.common import Contract, ID, ISODate, SHA256, Text, canonical_sha256

Availability = Literal[
    "known_in_advance", "at_event", "after_close", "after_outcome", "unknown", "static"
]
Count = Annotated[int, Field(ge=0)]
PublicConnector = Literal["public_holidays", "weather_forecast", "macro_indicator", "generic_public_table"]
OperatorDataCategory = Literal[
    "realtime_stream", "internal_snapshot", "historical_archive", "external_api_credentials"
]


class GenericPublicParameters(Contract):
    data_format: Literal["json", "csv", "catalog"] | None = None
    dataset_id: ID | None = None
    catalog_url: Text | None = None
    access: Literal["public", "credentials", "internal", "stream"] | None = None
    join_key_columns: list[Text] | None = Field(default=None, max_length=32)
    feature_columns: list[Text] | None = Field(default=None, min_length=1, max_length=100)
    published_at_column: Text | None = None
    effective_at_column: Text | None = None
    availability_basis: Literal["known_in_advance", "after_close"] | None = None
    json_rows_key: Text | None = None
    license: Text | None = None


class PublicParameters(Contract):
    country: str | None = None
    latitude: Annotated[float, Field(ge=-90, le=90)] | None = None
    longitude: Annotated[float, Field(ge=-180, le=180)] | None = None
    date_start: ISODate | None = None
    date_end: ISODate | None = None
    macro_series: str | None = None
    publication_lag_days: Annotated[int, Field(ge=1, le=366)] | None = None
    timezone: Text | None = None
    weather_provider: Literal["gfs_archive", "open_meteo"] | None = None
    holiday_provider: Literal["nager", "us_opm"] | None = None
    generic: GenericPublicParameters | None = None

    # Preserve the serialized shape and digest of older provider configurations.
    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.generic is None:
            data.pop("generic", None)
        return data


class _EnrichmentMetadata(Contract):
    # An older catalog serializes to the same bytes and retains its original digest.
    _optional_metadata: ClassVar[frozenset[str]]

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        return {key: value for key, value in handler(self).items()
                if key not in self._optional_metadata or value is not None and value != []}


class SourceColumn(Contract):
    name: Text
    data_type: Text
    meaning: Text
    nullable: bool | None = None


class SourceTable(Contract):
    table_id: ID
    source_url: Text
    asset: Text
    table: Text
    status: Literal["profiled", "documented", "unavailable"]
    grain: Text
    columns: list[SourceColumn] = Field(default_factory=list)
    rows: Count | None = None
    sha256: SHA256 | None = None
    license: Text | None = None
    kind: Literal["table", "documentation"] = "table"
    external_reference_id: ID | None = None

    @model_validator(mode="after")
    def check_inventory(self) -> Self:
        names = {column.name for column in self.columns}
        if len(names) != len(self.columns):
            raise ValueError(f"Duplicate physical column in {self.table_id}")
        if self.status == "profiled" and (
            self.sha256 is None or (self.kind == "table" and (self.rows is None or not self.columns))
        ):
            raise ValueError(f"Profiled source {self.table_id} needs a hash and observed table inventory")
        return self


class ColumnRef(Contract):
    table_id: ID
    column: Text


class PropertyRef(Contract):
    entity_id: ID
    property: Text


class ServiceProperty(_EnrichmentMetadata):
    _optional_metadata = frozenset({"role", "special_values"})
    name: Text
    data_type: Text
    meaning: Text
    availability: Availability
    availability_basis: Text | None = None
    sources: list[ColumnRef] = Field(default_factory=list)
    derived_from: list[PropertyRef] = Field(default_factory=list)
    transformation: Text | None = None
    role: Text | None = None
    special_values: list[Text] = Field(default_factory=list)


class ServiceEntity(_EnrichmentMetadata):
    _optional_metadata = frozenset({"name", "source_table_id", "available_at_column"})
    entity_id: ID
    description: Text
    grain: Text
    status: Literal["materialized", "defined", "unavailable"]
    key: list[Text] = Field(default_factory=list)
    properties: list[ServiceProperty] = Field(default_factory=list)
    name: Text | None = None
    source_table_id: ID | None = None
    available_at_column: Text | None = None


class JoinKey(Contract):
    from_property: Text
    to_property: Text


class Relationship(_EnrichmentMetadata):
    _optional_metadata = frozenset({"temporal_condition"})
    relationship_id: ID
    from_entity: ID
    to_entity: ID
    meaning: Text
    cardinality: Literal["1:1", "1:N", "N:1", "N:N", "unknown"]
    status: Literal["validated", "defined", "unavailable", "candidate"]
    keys: list[JoinKey] = Field(default_factory=list)
    evidence: Text | None = None
    temporal_condition: Text | None = None


class ExternalReference(_EnrichmentMetadata):
    _optional_metadata = frozenset({
        "connector", "parameters", "base_entity", "left_on", "right_on", "availability_basis",
        "published_at_column", "provenance_sha256", "source_identifiers",
    })
    reference_id: ID
    name: Text
    url: Text
    status: Literal["candidate", "reference_only", "joined", "blocked"]
    rationale: Text
    join_or_blocker: Text
    evidence: Text | None = None
    license: Text | None = None
    relationship_ids: list[ID] = Field(default_factory=list)
    connector: PublicConnector | None = None
    parameters: PublicParameters | None = None
    base_entity: ID | None = None
    left_on: list[Text] = Field(default_factory=list)
    right_on: list[Text] = Field(default_factory=list)
    availability_basis: Literal["known_in_advance", "after_close"] | None = None
    published_at_column: Text | None = None
    provenance_sha256: SHA256 | None = None
    source_identifiers: list[Text] = Field(default_factory=list)


class ServiceGap(_EnrichmentMetadata):
    _optional_metadata = frozenset({
        "data_category", "reference_id", "required_source", "join_keys", "required_columns",
        "required_timestamp_column", "expected_cadence", "failure_cause",
    })
    gap_id: ID
    description: Text
    affected_entities: list[ID] = Field(default_factory=list)
    blocks_tasks: list[ID] = Field(default_factory=list)
    resolution: Text
    data_category: OperatorDataCategory | None = None
    reference_id: ID | None = None
    required_source: Text | None = None
    join_keys: list[Text] = Field(default_factory=list)
    required_columns: list[Text] = Field(default_factory=list)
    required_timestamp_column: Text | None = None
    expected_cadence: Text | None = None
    failure_cause: Text | None = None


class ServiceAction(_EnrichmentMetadata):
    _optional_metadata = frozenset({"decision_time", "target_property"})
    action_id: ID
    description: Text
    entity_id: ID
    required_properties: list[Text] = Field(min_length=1)
    kind: Literal["read_only_review", "recommendation"]
    requires_human_approval: Literal[True] = True
    required_permission: Literal["service_analyst", "service_operator"]
    blocked_by_gaps: list[ID] = Field(default_factory=list)
    provenance: list[Text] = Field(min_length=1)
    decision_time: Text | None = None
    target_property: Text | None = None


class OntologyObservation(Contract):
    observation_id: Text
    topic: Text
    summary: Text
    evidence: Text
    kind: Literal["observed", "hypothesis", "quirk", "caveat"] = "observed"
    related_properties: list[str] = Field(default_factory=list)


class ServiceOntology(_EnrichmentMetadata):
    _optional_metadata = frozenset({"rejected_sources", "excluded_inputs", "exclusion_reasons", "observations"})
    schema_version: Literal["service-ontology.v1"] = "service-ontology.v1"
    service_id: ID
    service_name: Text
    scope: Text
    inventory: list[SourceTable] = Field(min_length=1)
    entities: list[ServiceEntity] = Field(min_length=1)
    relationships: list[Relationship] = Field(default_factory=list)
    external_references: list[ExternalReference] = Field(default_factory=list)
    gaps: list[ServiceGap] = Field(default_factory=list)
    actions: list[ServiceAction] = Field(default_factory=list)
    observations: list[OntologyObservation] = Field(default_factory=list)
    rejected_sources: list[Text] = Field(default_factory=list)
    excluded_inputs: list[Text] = Field(default_factory=list)
    exclusion_reasons: dict[str, str] | None = None

    @model_validator(mode="after")
    def check_graph(self) -> Self:
        inventory = {table.table_id: table for table in self.inventory}
        entities = {entity.entity_id: entity for entity in self.entities}
        references = {ref.reference_id: ref for ref in self.external_references}
        relationships = {link.relationship_id: link for link in self.relationships}
        gaps = {gap.gap_id: gap for gap in self.gaps}
        actions = {action.action_id: action for action in self.actions}
        observations = {observation.observation_id: observation for observation in self.observations}
        for record, index in (
            (self.inventory, inventory), (self.entities, entities),
            (self.external_references, references), (self.relationships, relationships),
            (self.gaps, gaps), (self.actions, actions),
            (self.observations, observations),
        ):
            if len(record) != len(index):
                raise ValueError("Duplicate ontology identifier")
        if not any(table.external_reference_id is None for table in self.inventory):
            raise ValueError("The service needs a first-party source inventory")
        if any(
            table.external_reference_id is not None and table.external_reference_id not in references
            for table in self.inventory
        ):
            raise ValueError("Inventory references an undeclared external source")
        if any(entity_id not in entities for gap in self.gaps for entity_id in gap.affected_entities):
            raise ValueError("Gap references an unknown entity")
        if any(entity.source_table_id is not None and entity.source_table_id not in inventory
               for entity in self.entities):
            raise ValueError("Entity references an unknown source table")
        if any(gap.reference_id is not None and gap.reference_id not in references for gap in self.gaps):
            raise ValueError("Gap references an unknown external source")

        columns = {(table.table_id, column.name) for table in self.inventory for column in table.columns}
        properties = {
            (entity.entity_id, prop.name): prop for entity in self.entities for prop in entity.properties
        }
        column_lineage = self._check_lineage(columns, properties)
        self._check_relationships(entities, properties)
        for action in self.actions:
            if action.target_property is not None and action.target_property not in action.required_properties:
                raise ValueError(f"Action target must be a required property: {action.action_id}")
            if not set(action.blocked_by_gaps).issubset(gaps) or any(
                (action.entity_id, name) not in properties for name in action.required_properties
            ):
                raise ValueError(f"Unknown prerequisite for action {action.action_id}")
            if entities[action.entity_id].status == "unavailable" and not action.blocked_by_gaps:
                raise ValueError(f"Action on unavailable entity needs a blocking gap: {action.action_id}")
        for reference in self.external_references:
            self._check_external_reference(reference, relationships, inventory, column_lineage)
        return self

    def _check_lineage(self, columns, properties):
        if len(properties) != sum(len(entity.properties) for entity in self.entities):
            raise ValueError("Duplicate property name within an entity")
        mapped = set()
        dependencies = {}
        lineage = {}
        explicit_gaps = {entity_id for gap in self.gaps for entity_id in gap.affected_entities}
        for entity in self.entities:
            if len(set(entity.key)) != len(entity.key) or any(
                (entity.entity_id, key) not in properties for key in entity.key
            ):
                raise ValueError(f"Invalid key for {entity.entity_id}")
            if entity.status == "materialized" and not entity.key:
                raise ValueError(f"Materialized entity needs a declared key: {entity.entity_id}")
            if entity.available_at_column and (entity.entity_id, entity.available_at_column) not in properties:
                raise ValueError(f"Missing publication clock for {entity.entity_id}")
            if entity.status == "unavailable" and entity.entity_id not in explicit_gaps:
                raise ValueError(f"Unavailable entity needs a documented gap: {entity.entity_id}")
            for prop in entity.properties:
                name = (entity.entity_id, prop.name)
                source_columns = {(ref.table_id, ref.column) for ref in prop.sources}
                source_properties = {(ref.entity_id, ref.property) for ref in prop.derived_from}
                if not source_columns.issubset(columns) or not source_properties.issubset(properties):
                    raise ValueError(f"Unknown lineage for {entity.entity_id}.{prop.name}")
                if entity.status == "materialized" and not (source_columns or source_properties or prop.transformation):
                    raise ValueError(f"Materialized property needs lineage: {entity.entity_id}.{prop.name}")
                if source_properties and not prop.transformation:
                    raise ValueError(f"Derived property needs a transformation: {entity.entity_id}.{prop.name}")
                if entity.status != "unavailable":
                    mapped.update(source_columns)
                dependencies[name] = source_properties
                lineage[name] = source_columns
        if missing := columns - mapped:
            names = ", ".join(f"{table}.{column}" for table, column in sorted(missing))
            raise ValueError(f"Unmapped source columns: {names}")
        try:
            for name in TopologicalSorter(dependencies).static_order():
                lineage[name].update(column for source in dependencies[name] for column in lineage[source])
        except CycleError as error:
            raise ValueError("Cyclic property lineage") from error
        return lineage

    def _check_relationships(self, entities, properties):
        for link in self.relationships:
            name = link.relationship_id
            if link.from_entity not in entities or link.to_entity not in entities:
                raise ValueError(f"Unknown endpoint in relationship {name}")
            if any(
                (link.from_entity, key.from_property) not in properties
                or (link.to_entity, key.to_property) not in properties
                for key in link.keys
            ):
                raise ValueError(f"Unknown key in relationship {name}")
            if link.status == "validated" and (
                not link.keys or not link.evidence or link.cardinality == "unknown"
                or entities[link.from_entity].status == "unavailable"
                or entities[link.to_entity].status == "unavailable"
            ):
                raise ValueError(f"Validated relationship {name} needs resolvable endpoints, keys and evidence")

    def _check_external_reference(self, reference, relationships, inventory, lineage):
        if any(link_id not in relationships for link_id in reference.relationship_ids):
            raise ValueError(f"Unknown relationship for external reference {reference.reference_id}")
        if reference.provenance_sha256 and (
            reference.status != "joined" or not reference.connector or not reference.base_entity
            or not reference.published_at_column or not reference.availability_basis
            or len(reference.left_on) != len(reference.right_on)
            or len(set(reference.left_on)) != len(reference.left_on)
            or len(set(reference.right_on)) != len(reference.right_on)
            or len(reference.relationship_ids) != 1
        ):
            raise ValueError("A materialized public reference needs a connector, publication clock and join binding")
        if reference.status != "joined":
            return
        profiled_external = {
            table.table_id for table in self.inventory
            if table.external_reference_id == reference.reference_id and table.status == "profiled"
        }
        if not reference.evidence or not reference.license or not profiled_external or not reference.relationship_ids:
            raise ValueError(f"Joined source {reference.reference_id} needs a profiled asset, licensed use and evidence")
        if reference.provenance_sha256:
            link = relationships[reference.relationship_ids[0]]
            binding = [(key.from_property, key.to_property) for key in link.keys]
            if (len(profiled_external) != 1 or link.from_entity != reference.base_entity
                    or not {reference.published_at_column, *reference.right_on} <= {
                        column.name for table in profiled_external for column in inventory[table].columns
                    }
                    or (reference.left_on and binding != list(zip(reference.left_on, reference.right_on, strict=True)))
                    or (not reference.left_on and (len(binding) != 1 or binding[0][1] != reference.published_at_column))):
                raise ValueError("Public reference publication or join columns do not match its graph relationship")
        for link_id in reference.relationship_ids:
            link = relationships[link_id]
            if link.status != "validated":
                raise ValueError(f"Joined external relationship must be validated: {link_id}")
            left = {
                table for key in link.keys for table, _ in lineage[(link.from_entity, key.from_property)]
            }
            right = {
                table for key in link.keys for table, _ in lineage[(link.to_entity, key.to_property)]
            }
            if not (
                (left & profiled_external and any(inventory[table].external_reference_id is None for table in right))
                or (right & profiled_external and any(inventory[table].external_reference_id is None for table in left))
            ):
                raise ValueError(f"Join {link_id} must connect first-party and external key lineage")

    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))

    def coverage(self) -> dict:
        mapped = defaultdict(set)
        for entity in self.entities:
            if entity.status != "unavailable":
                for prop in entity.properties:
                    for source in prop.sources:
                        mapped[source.table_id].add(source.column)
        return {
            "primary_tables": sum(
                item.kind == "table" and item.external_reference_id is None for item in self.inventory
            ),
            "columns": sum(len(item.columns) for item in self.inventory),
            "mapped_columns": sum(len(names) for names in mapped.values()),
            "entities": len(self.entities),
            "validated_relationships": sum(item.status == "validated" for item in self.relationships),
            "external_references": len(self.external_references),
            "external_joins": sum(item.status == "joined" for item in self.external_references),
            "open_gaps": len(self.gaps),
            "actions": len(self.actions),
        }


def verify_catalog_inventory(catalog: ServiceOntology, inventory: Iterable[SourceTable]) -> None:
    """Compare captured physical source observations with the declared source inventory."""
    observed = list(inventory)
    declared = {item.table_id: item for item in catalog.inventory}
    observed_ids = {item.table_id for item in observed}
    if len(observed_ids) != len(observed) or observed_ids != declared.keys():
        raise ValueError("Catalog tables differ from the captured source inventory")
    for item in observed:
        recorded = declared[item.table_id]
        identity_fields = ("source_url", "asset", "table", "status", "rows", "sha256", "kind", "external_reference_id")
        if any(getattr(item, field) != getattr(recorded, field) for field in identity_fields) or [
            col.name for col in item.columns
        ] != [
            col.name for col in recorded.columns
        ]:
            raise ValueError(f"Catalog columns or physical evidence differ for {item.table_id}")


def require_model_catalog(
    catalog: ServiceOntology,
    observed_inventory: Iterable[SourceTable],
    *,
    task_id: str,
    features: Iterable[PropertyRef] = (),
    available: Iterable[Availability] = ("static", "known_in_advance"),
) -> str:
    """Bind evaluation to a complete observed inventory, fit scope, and typed inputs."""
    # Revalidate serialized content in case a caller mutated a nested input after construction.
    catalog = ServiceOntology.model_validate(catalog.model_dump(mode="json"))
    verify_catalog_inventory(catalog, observed_inventory)
    unprofiled = [
        item.table_id for item in catalog.inventory
        if item.kind == "table" and item.external_reference_id is None and item.status != "profiled"
    ]
    if unprofiled:
        raise ValueError(f"First-party tables must be profiled before evaluation: {', '.join(unprofiled)}")
    if blocked := [gap.gap_id for gap in catalog.gaps if task_id in gap.blocks_tasks]:
        raise ValueError(f"Ontology gaps block {task_id}: {', '.join(blocked)}")
    approved_availability = set(available) - {"unknown", "after_outcome"}
    joined = {reference.reference_id for reference in catalog.external_references if reference.status == "joined"}
    approved_tables = {
        table.table_id for table in catalog.inventory
        if table.status == "profiled" and (table.external_reference_id is None or table.external_reference_id in joined)
    }
    property_inventory = {
        (entity.entity_id, prop.name): (entity.status, prop)
        for entity in catalog.entities for prop in entity.properties
    }
    dependencies = {
        name: {(item.entity_id, item.property) for item in prop.derived_from}
        for name, (_, prop) in property_inventory.items()
    }
    approved_lineage = set()
    excluded = set(catalog.excluded_inputs)
    for name in TopologicalSorter(dependencies).static_order():
        status, prop = property_inventory[name]
        input_names = {prop.name, f"{name[0]}.{prop.name}"}
        input_names.update(f"{item.table_id}.{item.column}" for item in prop.sources)
        if (
            status == "materialized" and dependencies[name].issubset(approved_lineage)
            and all(item.table_id in approved_tables for item in prop.sources)
            and not input_names.intersection(excluded)
        ):
            approved_lineage.add(name)
    for feature in features:
        name = (feature.entity_id, feature.property)
        if name not in approved_lineage or property_inventory[name][1].availability not in approved_availability:
            raise ValueError(f"No verified model-time input: {feature.entity_id}.{feature.property}")
    return catalog.digest()
