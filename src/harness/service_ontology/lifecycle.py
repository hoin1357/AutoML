"""Version a service ontology and make incompatible graph changes explicit."""

from collections.abc import Iterable
from datetime import UTC, datetime
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal, Self

from pydantic import Field

from harness._append_ledger import append_jsonl, ledger_lock, read_jsonl
from harness.contracts.common import Contract, ID, SHA256, Text, Timestamp, canonical_json
from harness.service_ontology.catalog import Availability, PropertyRef, ServiceOntology

_Version = Annotated[int, Field(ge=1)]
_ExternalStatus = Literal["candidate", "reference_only", "joined", "blocked"]
_ChangeKind = Literal["initial", "data_refresh", "schema_evolution", "breaking_migration"]


class TableHashChange(Contract):
    table_id: ID
    before: SHA256 | None
    after: SHA256 | None


class GrainChange(Contract):
    entity_id: ID
    before: Text
    after: Text


class AvailabilityChange(PropertyRef):
    before: Availability
    after: Availability


class ExternalStatusChange(Contract):
    reference_id: ID
    before: _ExternalStatus
    after: _ExternalStatus


class OntologyDiff(Contract):
    added_tables: list[ID]
    removed_tables: list[ID]
    changed_table_hashes: list[TableHashChange]
    added_entities: list[ID]
    removed_entities: list[ID]
    grain_changes: list[GrainChange]
    added_properties: list[PropertyRef]
    removed_properties: list[PropertyRef]
    availability_changes: list[AvailabilityChange]
    added_external_references: list[ID]
    removed_external_references: list[ID]
    status_changes_external_references: list[ExternalStatusChange]
    resolved_gaps: list[ID]
    new_gaps: list[ID]

    @classmethod
    def between(cls, previous: ServiceOntology | None, current: ServiceOntology) -> Self:
        """Compare graph structure by identifier, regardless of list ordering."""
        old_tables = {item.table_id: item.sha256 for item in previous.inventory} if previous else {}
        new_tables = {item.table_id: item.sha256 for item in current.inventory}
        old_grains = {item.entity_id: item.grain for item in previous.entities} if previous else {}
        new_grains = {item.entity_id: item.grain for item in current.entities}
        old_properties = _availability_by_property(previous)
        new_properties = _availability_by_property(current)
        old_refs = {item.reference_id: item.status for item in previous.external_references} if previous else {}
        new_refs = {item.reference_id: item.status for item in current.external_references}
        old_gaps = {item.gap_id for item in previous.gaps} if previous else set()
        new_gaps = {item.gap_id for item in current.gaps}
        return cls(
            added_tables=sorted(new_tables.keys() - old_tables.keys()),
            removed_tables=sorted(old_tables.keys() - new_tables.keys()),
            changed_table_hashes=[
                TableHashChange(table_id=key, before=old_tables[key], after=new_tables[key])
                for key in sorted(old_tables.keys() & new_tables.keys()) if old_tables[key] != new_tables[key]
            ],
            added_entities=sorted(new_grains.keys() - old_grains.keys()),
            removed_entities=sorted(old_grains.keys() - new_grains.keys()),
            grain_changes=[
                GrainChange(entity_id=key, before=old_grains[key], after=new_grains[key])
                for key in sorted(old_grains.keys() & new_grains.keys()) if old_grains[key] != new_grains[key]
            ],
            added_properties=[
                PropertyRef(entity_id=entity, property=name)
                for entity, name in sorted(new_properties.keys() - old_properties.keys())
            ],
            removed_properties=[
                PropertyRef(entity_id=entity, property=name)
                for entity, name in sorted(old_properties.keys() - new_properties.keys())
            ],
            availability_changes=[
                AvailabilityChange(entity_id=key[0], property=key[1], before=old_properties[key], after=new_properties[key])
                for key in sorted(old_properties.keys() & new_properties.keys())
                if old_properties[key] != new_properties[key]
            ],
            added_external_references=sorted(new_refs.keys() - old_refs.keys()),
            removed_external_references=sorted(old_refs.keys() - new_refs.keys()),
            status_changes_external_references=[
                ExternalStatusChange(reference_id=key, before=old_refs[key], after=new_refs[key])
                for key in sorted(old_refs.keys() & new_refs.keys()) if old_refs[key] != new_refs[key]
            ],
            # The catalog lists open gaps. This identifies declarations cleared by the new catalog.
            resolved_gaps=sorted(old_gaps - new_gaps),
            new_gaps=sorted(new_gaps - old_gaps),
        )


class OntologyVersionRecord(Contract):
    schema_version: Literal["ontology-version.v1"] = "ontology-version.v1"
    service_id: ID
    version: _Version
    snapshot: Text
    ontology_sha256: SHA256
    parent_version: _Version | None
    parent_ontology_sha256: SHA256 | None
    registered_at: Timestamp
    diff: OntologyDiff
    predictive_inputs: list[PropertyRef]
    breaking_changes: list[Text]
    allow_breaking_migration: bool
    migration_justification: Text | None
    annotations: dict[Text, Text]

    def change_kind(self) -> _ChangeKind:
        """Derive the cadence from the existing ledger fields, without serializing it."""
        return classify_ontology_change(self)


def classify_ontology_change(record: OntologyVersionRecord | dict) -> _ChangeKind:
    """Classify the recorded diff; a repeated identical snapshot is an idle refresh.

    A v1 hash-only diff cannot distinguish additional edits to fields the ledger
    does not track. An unexplained snapshot change alone warrants schema review.
    """
    if not isinstance(record, OntologyVersionRecord):
        record = OntologyVersionRecord.model_validate(record)
    if record.parent_version is None:
        return "initial"
    if record.breaking_changes:
        return "breaking_migration"
    if any(record.diff.model_dump(exclude={"changed_table_hashes"}).values()):
        return "schema_evolution"
    if record.diff.changed_table_hashes or record.ontology_sha256 == record.parent_ontology_sha256:
        return "data_refresh"
    return "schema_evolution"


def _availability_by_property(ontology: ServiceOntology | None) -> dict[tuple[str, str], Availability]:
    return {
        (entity.entity_id, prop.name): prop.availability
        for entity in ontology.entities for prop in entity.properties
    } if ontology else {}


def _ordered_inputs(inputs: Iterable[PropertyRef]) -> list[PropertyRef]:
    return [
        PropertyRef(entity_id=entity, property=name)
        for entity, name in sorted({(item.entity_id, item.property) for item in inputs})
    ]


def _breaking_changes(
    previous: ServiceOntology | None,
    current: ServiceOntology,
    diff: OntologyDiff,
    predictive_inputs: Iterable[PropertyRef],
    previous_inputs: Iterable[PropertyRef],
) -> list[str]:
    changes = [
        f"Entity {item.entity_id} grain changed from {item.before!r} to {item.after!r}"
        for item in diff.grain_changes
    ]
    if previous is not None:
        current_actions = {action.action_id: action for action in current.actions}
        for action in sorted(previous.actions, key=lambda item: item.action_id):
            if action.blocked_by_gaps:
                continue
            new_action = current_actions.get(action.action_id)
            kept = (
                set(new_action.required_properties)
                if new_action and new_action.entity_id == action.entity_id else set()
            )
            removed = sorted(set(action.required_properties) - kept)
            if removed:
                changes.append(f"Active action {action.action_id} lost required_properties: {', '.join(removed)}")

    availability = _availability_by_property(current)
    old_availability = _availability_by_property(previous)
    old_inputs = {(item.entity_id, item.property) for item in previous_inputs}
    for entity_id, prop_name in sorted(old_inputs):
        if (entity_id, prop_name) not in availability:
            changes.append(f"Previously bound predictive input {entity_id}.{prop_name} was removed from ontology")
    for item in predictive_inputs:
        key = (item.entity_id, item.property)
        name = f"{item.entity_id}.{item.property}"
        if key not in availability:
            raise ValueError(f"Declared predictive input does not exist: {name}")
        if availability[key] == "after_outcome":
            old_value = old_availability.get(key)
            if old_value is None or old_value == "after_outcome" and key not in old_inputs:
                raise ValueError(f"New predictive input {name} is after_outcome")
            if old_value != "after_outcome":
                changes.append(f"Predictive input {name} regressed to after_outcome")
    return changes


def _check_migration(changes: list[str], allow: bool, justification: str | None) -> None:
    if allow and (not isinstance(justification, str) or not justification.strip()):
        raise ValueError("An explicit breaking migration requires a human migration_justification")
    if changes and not allow:
        raise ValueError("Breaking ontology migration blocked: " + "; ".join(changes))
    if justification is not None and not allow:
        raise ValueError("migration_justification requires allow_breaking_migration=True")


def _publish_snapshot(path: Path, content: bytes) -> None:
    # A staged, durable file becomes visible in one step. A hard link cannot replace a snapshot.
    stream = NamedTemporaryFile(dir=path.parent, prefix=".ontology-", suffix=".tmp", delete=False)
    stage = Path(stream.name)
    try:
        with stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(stage, path)
    finally:
        stage.unlink(missing_ok=True)


class OntologyRegistry:
    """Local append-only registry for one service, with a checked parent chain."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.ledger_path = self.directory / "ontology_versions.jsonl"

    def register(
        self,
        ontology: ServiceOntology,
        *,
        predictive_inputs: Iterable[PropertyRef] | None = None,
        allow_breaking_migration: bool = False,
        migration_justification: str | None = None,
        annotations: dict[str, str] | None = None,
        expected_parent_version: int | None = None,
    ) -> OntologyVersionRecord:
        """Append a version. Omitted predictive bindings carry over from the parent."""
        # The service catalog's nested fields can be edited after Pydantic construction.
        ontology = ServiceOntology.model_validate(ontology.model_dump(mode="json"))
        content = canonical_json(ontology.model_dump(mode="json"))
        with ledger_lock(self.ledger_path):
            records, ontologies = self._read_chain(allow_pending_snapshot=True)
            parent = records[-1] if records else None
            previous = ontologies[-1] if ontologies else None
            parent_number = parent.version if parent else 0
            if expected_parent_version is not None and expected_parent_version != parent_number:
                raise ValueError(f"Expected parent v{expected_parent_version}, found v{parent_number}")
            if parent and parent.service_id != ontology.service_id:
                raise ValueError("Ontology registry cannot change service_id")
            previous_inputs = parent.predictive_inputs if parent else ()
            inputs = _ordered_inputs(predictive_inputs if predictive_inputs is not None else previous_inputs)
            diff = OntologyDiff.between(previous, ontology)
            breaking = _breaking_changes(previous, ontology, diff, inputs, previous_inputs)
            _check_migration(breaking, allow_breaking_migration, migration_justification)
            version = parent_number + 1
            record = OntologyVersionRecord(
                service_id=ontology.service_id,
                version=version,
                snapshot=f"ontology-v{version}.json",
                ontology_sha256=sha256(content).hexdigest(),
                parent_version=parent.version if parent else None,
                parent_ontology_sha256=parent.ontology_sha256 if parent else None,
                registered_at=datetime.now(UTC).isoformat(),
                diff=diff,
                predictive_inputs=inputs,
                breaking_changes=breaking,
                allow_breaking_migration=allow_breaking_migration,
                migration_justification=migration_justification,
                annotations=annotations if annotations is not None else {},
            )
            path = self.directory / record.snapshot
            # Recover an identical snapshot if a previous process stopped before appending its record.
            if path.is_symlink() or path.exists() and path.read_bytes() != content:
                raise ValueError(f"Unregistered snapshot already exists with different contents: {path.name}")
            if not path.exists():
                _publish_snapshot(path, content)
            append_jsonl(self.ledger_path, record.model_dump(mode="json"))
            return record

    def verify(self) -> tuple[OntologyVersionRecord, ...]:
        """Check parent hashes, snapshot identities, diffs and migration records."""
        with ledger_lock(self.ledger_path):
            records, _ = self._read_chain()
            return tuple(records)

    def records(self) -> tuple[OntologyVersionRecord, ...]:
        return self.verify()

    def load(self, version: int | None = None) -> ServiceOntology:
        """Load a version after verifying every snapshot. Defaults to the current version."""
        with ledger_lock(self.ledger_path):
            _, ontologies = self._read_chain()
            target = version if version is not None else len(ontologies)
            if not 1 <= target <= len(ontologies):
                raise ValueError(f"Unknown ontology version: {target}")
            return ontologies[target - 1]

    def _read_chain(
        self, *, allow_pending_snapshot: bool = False
    ) -> tuple[list[OntologyVersionRecord], list[ServiceOntology]]:
        records = [OntologyVersionRecord.model_validate(item) for item in read_jsonl(self.ledger_path)]
        ontologies = []
        parent = None
        previous = None
        for version, record in enumerate(records, 1):
            name = f"ontology-v{version}.json"
            if (
                record.version != version or record.snapshot != name
                or record.parent_version != (parent.version if parent else None)
                or record.parent_ontology_sha256 != (parent.ontology_sha256 if parent else None)
                or parent and record.service_id != parent.service_id
            ):
                raise ValueError(f"Invalid ontology chain at v{version}")
            path = self.directory / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing or invalid ontology snapshot: {name}")
            content = path.read_bytes()
            if sha256(content).hexdigest() != record.ontology_sha256:
                raise ValueError(f"Ontology snapshot SHA-256 mismatch: {name}")
            ontology = ServiceOntology.model_validate_json(content)
            if ontology.service_id != record.service_id or ontology.digest() != record.ontology_sha256:
                raise ValueError(f"Ontology snapshot identity mismatch: {name}")
            diff = OntologyDiff.between(previous, ontology)
            if diff != record.diff or _ordered_inputs(record.predictive_inputs) != record.predictive_inputs:
                raise ValueError(f"Invalid ontology diff or predictive input bindings: {name}")
            previous_inputs = parent.predictive_inputs if parent else ()
            changes = _breaking_changes(previous, ontology, diff, record.predictive_inputs, previous_inputs)
            _check_migration(changes, record.allow_breaking_migration, record.migration_justification)
            if changes != record.breaking_changes:
                raise ValueError(f"Breaking migration record mismatch: {name}")
            ontologies.append(ontology)
            parent, previous = record, ontology
        unexpected = {path.name for path in self.directory.glob("ontology-v*.json")} - {
            item.snapshot for item in records
        }
        if allow_pending_snapshot:
            unexpected.discard(f"ontology-v{len(records) + 1}.json")
        if unexpected:
            raise ValueError(f"Unregistered ontology snapshots: {', '.join(sorted(unexpected))}")
        return records, ontologies
