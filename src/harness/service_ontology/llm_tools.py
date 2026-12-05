"""Incremental, source-bound ontology tools and aggregate-only DuckDB probes.

``source_profile`` accepts {"tables": [...]} or a list of SourceTable-shaped
records. Minimal records need table_id and columns (names or column summaries).
Missing metadata stays explicitly unknown; no profile hashes are invented.
Excluding an input does not delete its physical inventory/lineage requirement.
"""

from copy import deepcopy
import inspect
import json
from pathlib import Path
from typing import Literal, get_type_hints

from pydantic import ConfigDict, create_model

from .catalog import (
    Availability, ExternalReference, OntologyObservation, OperatorDataCategory, PropertyRef, PublicConnector,
    PublicParameters, Relationship, ServiceAction, ServiceEntity, ServiceGap,
    ServiceOntology, ServiceProperty, SourceTable,
)
from .linkml_store import to_linkml_yaml, validate_linkml_yaml

Role = Literal["key", "input", "outcome", "clock", "metadata"]
Cardinality = Literal["1:1", "1:N", "N:1", "N:N", "unknown"]
RelationshipStatus = Literal["candidate", "defined", "unavailable", "validated"]
ReferenceStatus = Literal["candidate", "reference_only", "joined", "blocked"]


class OntologyToolkit:
    """Own a mutable draft; publish a catalog only after all validators pass.

    Methods raise ValueError on rejected input. ``dispatch`` translates expected
    errors into {ok: false, error: ...}; it never exposes private methods or SQL.
    The host controls the supplied profile and which local CSV paths it permits
    the agent to name. These tools do not download data or run transformations.
    """

    _TOOLS = (
        "inspect_sources", "add_or_update_entity", "set_property", "exclude_input",
        "add_relationship", "attach_external_reference", "add_gap", "add_action",
        "add_observation", "test_join_asof", "validate_and_build",
    )

    def __init__(self, service_id: str | ServiceOntology | None = None,
                 service_name: str | None = None, source_profile: dict | list | None = None,
                 *, ontology: ServiceOntology | None = None):
        if isinstance(service_id, ServiceOntology):
            if ontology is not None:
                raise ValueError("Provide only one existing ontology")
            ontology, service_id = service_id, None
        if ontology is not None:
            if service_id is not None or service_name is not None or source_profile is not None:
                raise ValueError("Use an existing ontology OR service identity and source_profile")
            self._draft = ServiceOntology.model_validate(ontology.model_dump(mode="json")).model_dump(mode="json")
            tables = self._draft["inventory"]
        else:
            if not service_id or not service_name or source_profile is None:
                raise ValueError("service_id, service_name and source_profile are required")
            tables = source_profile.get("tables", source_profile.get("inventory")) if isinstance(source_profile, dict) else source_profile
            if not isinstance(tables, list) or not tables:
                raise ValueError("source_profile needs a nonempty tables list")
            inventory = [self._source_table(table) for table in tables]
            if len({table["table_id"] for table in inventory}) != len(inventory):
                raise ValueError("Duplicate source table identifier")
            self._draft = {"service_id": service_id, "service_name": service_name,
                           "scope": service_name, "inventory": inventory, "entities": [],
                           "relationships": [], "external_references": [], "gaps": [], "actions": []}
        self._sources = []
        for raw, table in zip(tables, self._draft["inventory"], strict=True):
            raw = raw.model_dump(mode="json") if isinstance(raw, SourceTable) else raw
            raw_columns = {col if isinstance(col, str) else col["name"]: col for col in raw["columns"]}
            columns = []
            for column in table["columns"]:
                original = raw_columns[column["name"]]
                rate = original.get("missing_rate", original.get("null_fraction")) if isinstance(original, dict) else None
                if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 <= rate <= 1):
                    raise ValueError("Column missing_rate must be between 0 and 1")
                columns.append({**column, "missing_rate": rate})
            self._sources.append({"table_id": table["table_id"], "status": table["status"],
                                  "rows": table["rows"], "columns": columns})

    @staticmethod
    def _source_table(raw) -> dict:
        if isinstance(raw, SourceTable):
            return raw.model_dump(mode="json")
        raw = deepcopy(raw)
        table_id = raw["table_id"]
        columns = []
        for col in raw.get("columns", []):
            col = {"name": col} if isinstance(col, str) else col
            columns.append({"name": col["name"], "data_type": col.get("data_type", "unknown"),
                            "meaning": col.get("meaning", f"Source column {col['name']}"),
                            "nullable": col.get("nullable")})
        table = {key: raw[key] for key in SourceTable.model_fields if key in raw}
        table.update(table_id=table_id, columns=columns)
        for key, value in {"source_url": f"urn:source:{table_id}", "asset": table_id,
                           "table": table_id, "grain": "Not yet documented",
                           "status": "profiled" if raw.get("sha256") and raw.get("rows") is not None else "documented"}.items():
            table.setdefault(key, value)
        return SourceTable.model_validate(table).model_dump(mode="json")

    def _entity(self, entity_id: str) -> dict:
        for entity in self._draft["entities"]:
            if entity["entity_id"] == entity_id:
                return entity
        raise ValueError(f"Unknown entity: {entity_id}")

    def _property(self, entity_id: str, name: str) -> dict:
        for prop in self._entity(entity_id)["properties"]:
            if prop["name"] == name:
                return prop
        raise ValueError(f"Unknown property: {entity_id}.{name}")

    def _put(self, collection: str, key: str, value: dict) -> dict:
        records = self._draft[collection]
        for index, record in enumerate(records):
            if record[key] == value[key]:
                records[index] = value
                break
        else:
            records.append(value)
        return deepcopy(value)

    def inspect_sources(self) -> dict:
        """Return allowed table/column metadata, types and missing rates; never rows."""
        return {"tables": deepcopy(self._sources)}

    def add_or_update_entity(self, entity_id: str, name: str, grain: str,
                             primary_key: list[str], source_table_id: str | None = None,
                             description: str = "") -> dict:
        """Declare an entity. Add its key properties separately before building."""
        existing = next((e for e in self._draft["entities"] if e["entity_id"] == entity_id), None)
        if source_table_id is None and existing:
            source_table_id = existing.get("source_table_id")
        if source_table_id is not None and source_table_id not in {s["table_id"] for s in self._sources}:
            raise ValueError(f"Unknown source table: {source_table_id}")
        if existing and source_table_id != existing.get("source_table_id") and existing["properties"]:
            raise ValueError("Cannot rebind an entity with existing properties to another source table")
        if len(set(primary_key)) != len(primary_key):
            raise ValueError("Duplicate primary key")
        record = {**(existing or {}), "entity_id": entity_id, "name": name,
                  "grain": grain, "key": primary_key, "source_table_id": source_table_id,
                  "description": description or name,
                  "status": existing["status"] if existing else "defined",
                  "properties": existing["properties"] if existing else []}
        return self._put("entities", "entity_id", ServiceEntity.model_validate(record).model_dump(mode="json"))

    def set_property(self, entity_id: str, column: str, *, data_type: str, role: Role,
                     availability: Availability, meaning: str, availability_basis: str | None = None,
                     special_values: list[str] | None = None, derived_from: list[dict[str, str]] | None = None,
                     transformation: str | None = None) -> dict:
        """Set a physical or derived property; derived fields need lineage and a transformation."""
        entity = self._entity(entity_id)
        if role not in {"key", "input", "outcome", "clock", "metadata"}:
            raise ValueError(f"Invalid role: {role}")
        source_id = entity.get("source_table_id")
        sources = [{"table_id": table["table_id"], "column": column} for table in self._sources
                   if (source_id is None or table["table_id"] == source_id)
                   and any(col["name"] == column for col in table["columns"])]
        old = next((p for p in entity["properties"] if p["name"] == column), None)
        if source_id is None and old and old["sources"]:
            sources = deepcopy(old["sources"])
        if derived_from:
            sources = []
            for ref in derived_from:
                parsed = PropertyRef.model_validate(ref)
                self._property(parsed.entity_id, parsed.property)
                if parsed.entity_id == entity_id and parsed.property == column:
                    raise ValueError("A derived property cannot reference itself")
            if not transformation:
                raise ValueError("A derived property requires a transformation")
        elif not sources:
            raise ValueError(f"Column {column} is absent from the physical source; derived_from is required")
        elif len(sources) > 1 and not (old and old["sources"]):
            raise ValueError(f"Ambiguous source for {column}; bind source_table_id first")
        exclusions = set(self._draft.get("excluded_inputs", []))
        if role == "input" and (column in exclusions or f"{entity_id}.{column}" in exclusions
                                or any(f"{s['table_id']}.{column}" in exclusions for s in sources)):
            raise ValueError(f"Excluded column cannot be an input: {column}")
        prop = ServiceProperty(name=column, data_type=data_type, role=role, availability=availability,
                               meaning=meaning, availability_basis=availability_basis,
                               special_values=special_values or [], sources=sources,
                               derived_from=derived_from or [], transformation=transformation).model_dump(mode="json")
        updated = deepcopy(entity)
        updated["properties"] = [prop if p["name"] == column else p for p in entity["properties"]]
        if old is None:
            updated["properties"].append(prop)
        self._put("entities", "entity_id", updated)
        return deepcopy(prop)

    def exclude_input(self, column_name: str, reason: str = "") -> dict:
        """Exclude a column from model inputs, retaining its inventory and metadata lineage."""
        matches = []
        for entity in self._draft["entities"]:
            for prop in entity["properties"]:
                names = {prop["name"], f"{entity['entity_id']}.{prop['name']}"}
                names.update(f"{s['table_id']}.{s['column']}" for s in prop["sources"])
                if column_name in names:
                    matches.append(prop)
        physical = {name for table in self._sources for col in table["columns"]
                    for name in (col["name"], f"{table['table_id']}.{col['name']}")}
        if not matches and column_name not in physical:
            raise ValueError(f"Unknown column: {column_name}")
        for prop in matches:
            if prop.get("role") == "input":
                prop["role"] = "metadata"
        excluded = self._draft.setdefault("excluded_inputs", [])
        if column_name not in excluded:
            excluded.append(column_name)
        if self._draft.get("exclusion_reasons") is None:
            self._draft["exclusion_reasons"] = {}
        self._draft["exclusion_reasons"][column_name] = reason
        return {"column_name": column_name, "reason": reason}

    def add_relationship(self, relationship_id: str, from_entity: str, to_entity: str,
                         join_keys: list[dict[str, str]], cardinality: Cardinality,
                         temporal_condition: str | None = None,
                         status: RelationshipStatus = "candidate") -> dict:
        """Upsert a relationship with {from_property, to_property} join keys."""
        self._entity(from_entity)
        self._entity(to_entity)
        if status == "validated":
            raise ValueError("Use candidate/defined; validated relationships require recorded evidence")
        link = Relationship(relationship_id=relationship_id, from_entity=from_entity,
                            to_entity=to_entity, keys=join_keys, cardinality=cardinality,
                            temporal_condition=temporal_condition, status=status,
                            meaning=f"{from_entity} to {to_entity}")
        for key in link.keys:
            self._property(from_entity, key.from_property)
            self._property(to_entity, key.to_property)
        return self._put("relationships", "relationship_id", link.model_dump(mode="json"))

    def attach_external_reference(self, reference_id: str, connector: PublicConnector,
                                  base_entity: str, left_on: list[str], right_on: list[str],
                                  parameters: dict | None = None, published_at_column: str | None = None,
                                  status: ReferenceStatus = "candidate") -> dict:
        """Declare a public-data candidate; this call does not fetch or verify it."""
        self._entity(base_entity)
        if len(left_on) != len(right_on) or len(set(left_on)) != len(left_on) or len(set(right_on)) != len(right_on):
            raise ValueError("Join keys must have equal lengths and no duplicates")
        for name in left_on:
            self._property(base_entity, name)
        if status == "joined":
            raise ValueError("Joined references require enrichment evidence; use candidate first")
        reference = ExternalReference(
            reference_id=reference_id, name=reference_id, connector=connector,
            url=f"urn:connector:{connector}", status=status, base_entity=base_entity,
            left_on=left_on, right_on=right_on, published_at_column=published_at_column,
            parameters=PublicParameters.model_validate(parameters) if parameters is not None else None,
            rationale=f"Requested {connector} data for {base_entity}",
            join_or_blocker="Candidate binding; publication timing and coverage need verification",
        )
        return self._put("external_references", "reference_id", reference.model_dump(mode="json"))

    def add_gap(self, gap_id: str, description: str, affected_entities: list[str], required_source: str,
                resolution: str = "service_operator", data_category: OperatorDataCategory = "historical_archive",
                blocks_tasks: list[str] | tuple[str, ...] = ()) -> dict:
        """Upsert missing-data requirements and the tasks they block."""
        for entity_id in affected_entities:
            self._entity(entity_id)
        gap = ServiceGap(gap_id=gap_id, description=description, affected_entities=affected_entities,
                         required_source=required_source, resolution=resolution, data_category=data_category,
                         blocks_tasks=list(blocks_tasks))
        return self._put("gaps", "gap_id", gap.model_dump(mode="json"))

    def add_observation(self, observation_id: str, topic: str, summary: str, evidence: str, *,
                        kind: Literal["observed", "hypothesis", "quirk", "caveat"] = "observed",
                        related_properties: list[str] | tuple[str, ...] = ()) -> dict:
        """Upsert an open-ended observation, including quirks, caveats and minor patterns."""
        observation = OntologyObservation(
            observation_id=observation_id, topic=topic, summary=summary, evidence=evidence,
            kind=kind, related_properties=list(related_properties),
        )
        self._draft.setdefault("observations", [])
        return self._put("observations", "observation_id", observation.model_dump(mode="json"))

    def add_action(self, action_id: str, entity_id: str, decision_time: str,
                   target_property: str, description: str) -> dict:
        """Upsert a human-approved review action and its declared decision time."""
        self._property(entity_id, target_property)
        action = ServiceAction(action_id=action_id, entity_id=entity_id, decision_time=decision_time,
                               target_property=target_property, description=description,
                               required_properties=[target_property], kind="read_only_review",
                               required_permission="service_operator", provenance=["ontology_toolkit"],
                               blocked_by_gaps=[gap["gap_id"] for gap in self._draft["gaps"]
                                                if entity_id in gap["affected_entities"]])
        return self._put("actions", "action_id", action.model_dump(mode="json"))

    def test_join_asof(self, left_csv: str, right_csv: str, left_on: list[str], right_on: list[str], *,
                       origin_column: str | None = None, published_at_column: str | None = None) -> dict:
        """Return counts only. ASOF selects the latest publication <= each origin.

        matched_rows counts distinct left rows, never multiplied join pairs.
        duplicate_right_keys counts key groups with >1 row (in ASOF mode,
        versions at different publication times still count as duplicate keys).
        future_leakage_rows counts left rows with ANY same-key future publication
        in the unfiltered equality join, even if a safe older version exists.
        Empty-left coverage is 0.0. Null/invalid/infinite ASOF timestamps fail
        closed. Offset timestamps normalize to UTC; naive timestamps assume UTC.
        """
        if len(left_on) != len(right_on) or len(set(left_on)) != len(left_on) or len(set(right_on)) != len(right_on):
            raise ValueError("Join keys must have equal lengths and no duplicates")
        if bool(origin_column) != bool(published_at_column):
            raise ValueError("origin_column and published_at_column must be provided together")
        if not left_on and not origin_column:
            raise ValueError("An equality join requires at least one key")
        paths = []
        for value in (left_csv, right_csv):
            if str(value).startswith(("\\\\", "//")) or "://" in str(value):
                raise ValueError("Join probes require existing local .csv files")
            path = Path(value).resolve()
            if not path.is_file() or path.suffix.lower() != ".csv":
                raise ValueError("Join probes require existing local .csv files")
            paths.append(str(path))
        try:
            import duckdb
        except ImportError as error:
            raise ValueError("DuckDB is required; install the model-lab extra") from error

        def quote(name):
            if not isinstance(name, str) or not name or "\x00" in name:
                raise ValueError("Invalid column identifier")
            return '"' + name.replace('"', '""') + '"'

        try:
            with duckdb.connect(":memory:", config={"autoinstall_known_extensions": False,
                                                    "autoload_known_extensions": False}) as db:
                db.execute("SET TimeZone='UTC'")
                for table, path in zip(("left_data", "right_data"), paths, strict=True):
                    db.execute(f"CREATE TABLE {table} AS SELECT * FROM read_csv(?, header=true, all_varchar=true)", [path])
                db.execute("SET enable_external_access=false")
                left_cols = {row[0] for row in db.execute("DESCRIBE left_data").fetchall()}
                right_cols = {row[0] for row in db.execute("DESCRIBE right_data").fetchall()}
                if not set(left_on) <= left_cols or not set(right_on) <= right_cols:
                    raise ValueError("Join column is missing from CSV")
                condition = " AND ".join(f"l.{quote(a)} = r.{quote(b)}" for a, b in zip(left_on, right_on, strict=True)) or "TRUE"
                left_rows = db.execute("SELECT count(*) FROM left_data").fetchone()[0]
                groups = ", ".join(quote(name) for name in right_on)
                nonnull = " AND ".join(f"{quote(name)} IS NOT NULL" for name in right_on) or "TRUE"
                grouping = f"GROUP BY {groups}" if groups else ""
                duplicates = db.execute(f"SELECT count(*) FROM (SELECT count(*) AS n FROM right_data WHERE {nonnull} {grouping} HAVING count(*) > 1)").fetchone()[0]
                future = 0
                if origin_column:
                    if origin_column not in left_cols or published_at_column not in right_cols:
                        raise ValueError("ASOF timestamp column is missing from CSV")
                    for table, col in (("left_data", origin_column), ("right_data", published_at_column)):
                        timestamp = f"try_cast({quote(col)} AS TIMESTAMPTZ)"
                        invalid = db.execute(f"SELECT count(*) FROM {table} WHERE {timestamp} IS NULL OR NOT isfinite({timestamp})").fetchone()[0]
                        if invalid:
                            raise ValueError("ASOF timestamps contain null or invalid values")
                    origin = f"cast(l.{quote(origin_column)} AS TIMESTAMPTZ)"
                    published = f"cast(r.{quote(published_at_column)} AS TIMESTAMPTZ)"
                    future = db.execute(f"SELECT count(*) FROM left_data l WHERE EXISTS (SELECT 1 FROM right_data r WHERE {condition} AND {published} > {origin})").fetchone()[0]
                    # The presence marker works even when the right CSV has only
                    # timestamps, and its unique name cannot shadow source fields.
                    marker = "__ontology_probe_match"
                    while marker in right_cols:
                        marker += "_"
                    matched = db.execute(f"SELECT count(r.{quote(marker)}) FROM left_data l ASOF LEFT JOIN (SELECT *, 1 AS {quote(marker)} FROM right_data) r ON {condition} AND {origin} >= {published}").fetchone()[0]
                else:
                    matched = db.execute(f"SELECT count(*) FROM left_data l WHERE EXISTS (SELECT 1 FROM right_data r WHERE {condition})").fetchone()[0]
                return {"left_rows": left_rows, "matched_rows": matched,
                        "coverage_ratio": matched / left_rows if left_rows else 0.0,
                        "duplicate_right_keys": duplicates, "future_leakage_rows": future}
        except duckdb.Error:
            # DuckDB parser/conversion errors can include raw CSV cell contents.
            raise ValueError("DuckDB CSV join validation failed; check CSV structure and column types") from None

    def validate_and_build(self) -> tuple[ServiceOntology, str]:
        """Validate source coverage and graph, then validate the generated LinkML."""
        ontology = ServiceOntology.model_validate(deepcopy(self._draft))
        text = to_linkml_yaml(ontology)
        validate_linkml_yaml(text)
        return ontology, text

    @classmethod
    def _argument_model(cls, name):
        method = getattr(cls, name)
        hints = get_type_hints(method)
        fields = {key: (hints[key], ... if param.default is inspect.Parameter.empty else param.default)
                  for key, param in inspect.signature(method).parameters.items() if key != "self"}
        return create_model(f"{name}_arguments", __config__=ConfigDict(extra="forbid", strict=True), **fields)

    @classmethod
    def tool_schemas(cls) -> list[dict]:
        """OpenAI Chat Completions function-tool definitions (optional args supported)."""
        result = []
        for name in cls._TOOLS:
            schema = cls._argument_model(name).model_json_schema()
            schema.pop("title", None)
            result.append({"type": "function", "function": {
                "name": name, "description": inspect.getdoc(getattr(cls, name)), "parameters": schema,
            }})
        return result

    def call_tool(self, tool_name: str, arguments: dict) -> dict:
        """Execute an advertised tool through the validated dispatch boundary."""
        return self.dispatch(tool_name, arguments)

    def dispatch(self, tool_name: str, arguments: dict) -> dict:
        """Execute only an advertised tool, rejecting extra or mistyped arguments."""
        if tool_name not in self._TOOLS:
            return {"ok": False, "error": f"Unknown ontology tool: {tool_name}"}
        before = deepcopy(self._draft)
        try:
            args = self._argument_model(tool_name).model_validate(arguments).model_dump(mode="python")
            result = getattr(self, tool_name)(**args)
            if tool_name == "validate_and_build":
                ontology, yaml_text = result
                result = {"ontology": ontology.model_dump(mode="json"), "linkml_yaml": yaml_text}
            return json.loads(json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False))
        except (ValueError, TypeError, KeyError, OSError) as error:
            self._draft = before
            return {"ok": False, "error": str(error)}
