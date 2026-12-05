"""Lossless ServiceOntology storage in a deliberately bounded LinkML dialect.

Classes and attributes carry entities and properties; relationship slots have
real domain/range references. JSON-valued LinkML annotations retain domain
metadata (including nulls and ordered lists) without a second opaque graph.
Only the bundled ``linkml:types`` import is allowed: loading a catalog never
fetches arbitrary imports. SchemaView resolves references, while the catalog
validator checks source coverage, lineage, relationships and action prerequisites.
"""

import json
from pathlib import Path

import yaml
from linkml_runtime.linkml_model import SchemaDefinition
from linkml_runtime.utils.schemaview import SchemaView

from .catalog import ServiceOntology


def _annotations(values: dict) -> dict:
    return {key: json.dumps(value, ensure_ascii=False, allow_nan=False)
            for key, value in values.items()}


def _metadata(element: dict) -> dict:
    result = {}
    for key, value in element.get("annotations", {}).items():
        if isinstance(value, dict):
            if set(value) != {"tag", "value"} or value["tag"] != key:
                raise ValueError(f"Invalid annotation: {key}")
            value = value["value"]
        if not isinstance(value, str):
            raise ValueError(f"Annotation {key} must contain a JSON string")
        result[key] = json.loads(value)
    return result


def _range(data_type: str) -> str:
    kind = data_type.lower().strip()
    if kind in {"int", "integer", "bigint", "smallint", "int64", "int32"}:
        return "integer"
    if kind in {"float", "double", "number", "numeric", "float64", "float32"}:
        return "double"
    if kind == "decimal" or kind.startswith("decimal("):
        return "decimal"
    if kind in {"bool", "boolean"}:
        return "boolean"
    if kind == "date":
        return "date"
    if kind in {"datetime", "timestamp", "timestamptz", "timestamp with time zone"}:
        return "datetime"
    if kind in {"time", "uri"}:
        return kind
    # Domain labels such as "code" remain verbatim in the data_type annotation.
    return "string"


def service_ontology_to_linkml_dict(ontology: ServiceOntology) -> dict:
    """Project every catalog field into standard LinkML elements/annotations."""
    payload = ServiceOntology.model_validate(ontology.model_dump(mode="json")).model_dump(mode="json")
    entities = payload.pop("entities")
    relationships = payload.pop("relationships")
    service_id = payload.pop("service_id")
    service_name = payload.pop("service_name")
    scope = payload.pop("scope")
    # Observations remain ordered JSON-valued schema annotations, preserving free
    # text and related properties without introducing nonstandard LinkML fields.
    # Empty observations are omitted by the catalog to retain legacy digests.
    payload["relationship_order"] = [item["relationship_id"] for item in relationships]
    schema = {
        "id": f"https://w3id.org/service-ontology/{service_id}",
        "name": service_id, "title": service_name, "description": scope,
        "prefixes": {"linkml": "https://w3id.org/linkml/"},
        "imports": ["linkml:types"], "classes": {}, "slots": {},
        "annotations": _annotations(payload),
    }
    for entity in entities:
        entity_id = entity.pop("entity_id")
        properties = entity.pop("properties")
        cls = {"description": entity.pop("description"), "attributes": {},
               "annotations": _annotations(entity)}
        for prop in properties:
            name = prop.pop("name")
            cls["attributes"][name] = {
                "description": prop.pop("meaning"), "range": _range(prop["data_type"]),
                "annotations": _annotations(prop),
            }
        schema["classes"][entity_id] = cls
    property_names = {name for cls in schema["classes"].values() for name in cls["attributes"]}
    for relationship in relationships:
        slot_name = "relationship__" + relationship["relationship_id"]
        while slot_name in property_names or slot_name in schema["slots"]:
            slot_name = "_" + slot_name
        schema["slots"][slot_name] = {
            "domain": relationship["from_entity"], "range": relationship["to_entity"],
            "description": relationship["meaning"],
            "multivalued": relationship["cardinality"] in {"1:N", "N:N", "unknown"},
            "annotations": _annotations({k: v for k, v in relationship.items()
                                         if k not in {"from_entity", "to_entity", "meaning"}}),
        }
        schema["classes"][relationship["from_entity"]].setdefault("slots", []).append(slot_name)
    return schema


def to_linkml_yaml(ontology: ServiceOntology) -> str:
    return yaml.safe_dump(service_ontology_to_linkml_dict(ontology), allow_unicode=True, sort_keys=False)


def _read(yaml_text: str) -> tuple[dict, ServiceOntology]:
    try:
        data = yaml.safe_load(yaml_text)
        _check_yaml_keys(yaml.compose(yaml_text, Loader=yaml.SafeLoader))
        if not isinstance(data, dict):
            raise ValueError("Expected a LinkML schema mapping")
        if data.get("imports") != ["linkml:types"]:
            raise ValueError("Only the bundled linkml:types import is supported")
        schema = SchemaDefinition(**data)
        view = SchemaView(schema)
        classes = view.all_classes()
        ranges = set(classes) | set(view.all_types()) | set(view.all_enums())
        for name in classes:
            cls = view.get_class(name)
            for parent in [cls.is_a, *cls.mixins]:
                if parent is not None and parent not in classes:
                    raise ValueError(f"Unknown class reference: {parent}")
            for slot in cls.slots:
                if slot not in schema.slots:
                    raise ValueError(f"Unknown slot reference: {name}.{slot}")
            for slot in view.class_induced_slots(name):
                if slot.range not in ranges:
                    raise ValueError(f"Unknown range: {name}.{slot.name} -> {slot.range}")
                if slot.domain is not None and slot.domain not in classes:
                    raise ValueError(f"Unknown domain: {slot.domain}")
        for slot in schema.slots.values():
            if slot.domain not in classes or slot.range not in classes:
                raise ValueError(f"Unknown relationship endpoint: {slot.name}")

        payload = _metadata(data)
        order = payload.pop("relationship_order")
        payload.update(service_id=data["name"], service_name=data["title"], scope=data["description"])
        payload["entities"] = []
        for entity_id, cls in data["classes"].items():
            entity = _metadata(cls)
            entity.update(entity_id=entity_id, description=cls["description"], properties=[])
            for name, attribute in cls.get("attributes", {}).items():
                prop = _metadata(attribute)
                prop.update(name=name, meaning=attribute["description"])
                if attribute.get("range") != _range(prop["data_type"]):
                    raise ValueError(f"Range conflicts with data_type: {entity_id}.{name}")
                entity["properties"].append(prop)
            payload["entities"].append(entity)
        relationships = {}
        for slot in data["slots"].values():
            link = _metadata(slot)
            link.update(from_entity=slot["domain"], to_entity=slot["range"], meaning=slot["description"])
            if link["relationship_id"] in relationships:
                raise ValueError("Duplicate relationship identifier")
            relationships[link["relationship_id"]] = link
        if len(order) != len(set(order)) or set(order) != set(relationships):
            raise ValueError("Relationship order does not match relationship slots")
        payload["relationships"] = [relationships[name] for name in order]
        ontology = ServiceOntology.model_validate(payload)
        # Refuse ignored fields or conflicting declarations instead of silently
        # losing them on the next save. The public format is our lossless dialect.
        expected = service_ontology_to_linkml_dict(ontology)
        normalized = _normalize_annotations(data)
        if normalized != expected:
            raise ValueError("Schema contains unsupported or inconsistent LinkML declarations")
        return data, ontology
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid LinkML service ontology: {error}") from error


def _check_yaml_keys(node, active=None):
    """Reject duplicate YAML keys and recursive aliases before they lose data."""
    active = set() if active is None else active
    if id(node) in active:
        raise ValueError("Recursive YAML aliases are not supported")
    active.add(id(node))
    try:
        if isinstance(node, yaml.MappingNode):
            keys = set()
            for key, value in node.value:
                if not isinstance(key, yaml.ScalarNode) or key.tag != "tag:yaml.org,2002:str":
                    raise ValueError("Schema mapping keys must be strings")
                if key.value in keys:
                    raise ValueError(f"Duplicate YAML key: {key.value}")
                keys.add(key.value)
                _check_yaml_keys(value, active)
        elif isinstance(node, yaml.SequenceNode):
            for value in node.value:
                _check_yaml_keys(value, active)
    finally:
        active.remove(id(node))


def _normalize_annotations(value):
    if isinstance(value, dict):
        return {key: _annotations(_metadata({"annotations": item})) if key == "annotations"
                else _normalize_annotations(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_annotations(item) for item in value]
    return value


def validate_linkml_yaml(yaml_text: str) -> dict:
    """Validate the LinkML schema and restored catalog, returning a JSON report."""
    data, ontology = _read(yaml_text)
    return {"valid": True, "service_id": ontology.service_id, "classes": len(data["classes"]),
            "properties": sum(len(e.properties) for e in ontology.entities),
            "relationships": len(ontology.relationships), "digest": ontology.digest()}


def from_linkml_yaml(yaml_text: str) -> ServiceOntology:
    return _read(yaml_text)[1]


def save_linkml_ontology(ontology: ServiceOntology, path: Path) -> Path:
    text = to_linkml_yaml(ontology)
    validate_linkml_yaml(text)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def load_linkml_ontology(path: Path) -> ServiceOntology:
    return from_linkml_yaml(Path(path).read_text(encoding="utf-8-sig"))
