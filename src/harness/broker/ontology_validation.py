"""Check ontology proposals against the scoped source inventory and customer handoff."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime

from .capabilities import _column_list


_AVAILABILITY = {"static", "known_in_advance", "at_event", "after_close", "after_outcome"}
_AS_OF = re.compile(
    r"<=|≤|\b(?:as[- ]of|before|prior|previous|lagged|historical|no later than)\b|"
    r"이전|이하|이내|보다 먼저|전일|전날|결정 전|마감 전|과거",
    re.IGNORECASE,
)
_LATE = re.compile(
    r"\b(?:not|never)\s+(?:available|known|released|published)\s+(?:[\w-]+\s+){0,3}(?:before|by)\b|"
    r"\b(?:available|known|released|published)\s+(?:only\s+)?after\s+(?:the\s+)?(?:decision|cutoff)\b|"
    r"결정\s*전(?:에(?:는)?|에는)?[^.!?\n]{0,16}(?:조회\s*불가|알\s*수\s*없|확인할\s*수\s*없)|결정\s*후에만",
    re.IGNORECASE,
)
_DOCUMENTATION = {"documented", "defined", "reference_only", "candidate"}
_SOURCE_HASH = re.compile(r"[0-9a-f]{64}\Z")
_SPECIAL_VALUE_CODE = re.compile(
    r"([+-]?\d+(?:\.\d+)?|[A-Z][A-Z0-9_]*|[?*])(?:\s*[:=]\s*\S.*)?\Z"
)
_GRAIN_EXPLANATION_SEPARATOR = re.compile(r"(?:\. |: | —| \()")
_GRAIN_IDENTIFIER = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)+", re.IGNORECASE)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _comparable(value):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", value).casefold())


def _matches_decision_grain(proposed, agreed):
    if not _text(proposed):
        return False
    if _comparable(proposed) == _comparable(agreed):
        return True
    if not proposed.startswith(agreed):
        return False
    separator = _GRAIN_EXPLANATION_SEPARATOR.match(proposed, len(agreed))
    if separator is None:
        return False
    explanation = proposed[separator.end():].strip()
    label = explanation.strip("()`. \"")
    # A second standalone identifier is a replacement label, not an explanation.
    return _text(label) and not _GRAIN_IDENTIFIER.fullmatch(label)


def _normalized(value):
    return " ".join(value.casefold().split())


def _special_value_text(value):
    return "".join(char for char in unicodedata.normalize("NFKC", value) if unicodedata.category(char) != "Cf").strip()


def _special_value_codes(values):
    return [match[1].casefold() if (match := _SPECIAL_VALUE_CODE.fullmatch(value)) else None for value in values]


def _records(content, artifact_id, *, approved=False):
    keys = ("physical_sources", "sources", "tables", "inventory") if approved else ("tables", "inventory", "files")
    entries = next((content[key] for key in keys if content.get(key) is not None), None)
    if entries is None:
        entries = [content] if any(key in content for key in (
            "columns", "table_id", "file_id", "source_status", "status", "prepublication_evidence",
            "source_url", "published_at_column", "availability_column", "availability", "evidence", "license",
        )) else []
    if isinstance(entries, dict):
        _require(all(isinstance(value, dict) for value in entries.values()),
                 "An ontology source needs a structured table record.")
        entries = [dict(value, table_id=value.get("table_id", key)) for key, value in entries.items()]
    _require(isinstance(entries, list), "An ontology source inventory needs structured table records.")
    for record in entries:
        _require(isinstance(record, dict), "An ontology source needs a structured table record.")
        table_id = (record.get("table_id") or record.get("file_id") or record.get("filename")
                    or record.get("name") or artifact_id)
        _require(_text(table_id), "An ontology source needs a stable table identifier.")
        yield table_id, record


def _columns(record):
    result = {}
    for column in _column_list(record.get("columns") or []):
        _require(isinstance(column, dict) and _text(column.get("name")), "Expected named column metadata.")
        name = column["name"]
        _require(name not in result, "A source table has duplicate column names.")
        result[name] = column
    return result


@dataclass(frozen=True)
class OntologySource:
    artifact_id: str
    table_id: str
    columns: dict[str, dict]
    profile: dict | None
    approved: dict | None

    @property
    def observed(self):
        profile = self.profile or {}
        rows = next((profile[key] for key in ("rows", "row_count", "n_rows") if type(profile.get(key)) is int), None)
        digest = next((profile[key] for key in ("sha256", "source_sha256", "file_sha256")
                       if _text(profile.get(key))), None)
        return rows is not None and rows >= 0 and digest is not None and bool(_SOURCE_HASH.fullmatch(digest))

    @property
    def external(self):
        return any(record.get("external") is True or _text(record.get("external_reference_id"))
                   for record in (self.profile or {}, self.approved or {}))

    @property
    def status(self):
        records = (self.profile or {}, self.approved or {})
        states = {r.get(key) for r in records for key in ("status", "source_status")}
        if states & {"unavailable", "blocked", "missing"}:
            return "unavailable"
        if (self.profile is None or not self.columns or states & _DOCUMENTATION
                or any(r.get("kind") == "documentation" for r in records)):
            return "documented"
        return "materialized"


class OntologySources:
    """Resolve exact artifact/table pairs without unioning sibling table columns."""

    def __init__(self, inputs):
        self.has_profile = any(item["kind"] == "data_profile" for item in inputs)
        profiles = {}
        profile_ids = defaultdict(list)
        approvals = defaultdict(dict)
        aliases = defaultdict(set)
        for item in inputs:
            if item["kind"] != "data_profile":
                continue
            artifact_id = item["artifact_id"]
            for table_id, record in _records(item["content"], artifact_id):
                source_key = (artifact_id, table_id)
                _require(source_key not in profiles, "Duplicate table identifier in a source artifact.")
                profiles[source_key] = record
                profile_ids[table_id].append(source_key)

        for item in inputs:
            artifact_id = item["artifact_id"]
            attached = item.get("verified_source_metadata")
            metadata = item["content"] if item["kind"] == "approved_source_metadata" else attached
            if metadata is None:
                continue
            for table_id, record in _records(metadata, artifact_id, approved=True):
                binding = record.get("source_artifact_id") or metadata.get("source_artifact_id")
                if attached is not None:
                    _require(binding in (None, artifact_id), "Attached metadata cannot certify another artifact.")
                    binding = artifact_id
                matches = [key for key in profile_ids[table_id] if binding in (None, key[0])]
                if not matches and binding and record is metadata and table_id == artifact_id:
                    matches = [key for key in profiles if key[0] == binding]
                if attached is not None:
                    _require(len(matches) == 1, "Attached metadata must match its source table.")
                _require(len(matches) <= 1, "Approved metadata is ambiguous across source artifacts.")
                source_key = matches[0] if matches else (artifact_id, table_id)
                for field, value in record.items():
                    values = approvals[source_key]
                    if field in values and values[field] != value:
                        raise ValueError("Conflicting approved source metadata.")
                    values[field] = value
                aliases[artifact_id].add(source_key)

        sources = {
            key: OntologySource(*key, _columns(profiles.get(key) or approvals.get(key, {})),
                                profiles.get(key), approvals.get(key))
            for key in dict.fromkeys((*profiles, *approvals))
        }
        self.tables = tuple(sources.values())
        self._sources = defaultdict(dict)
        for key, source in sources.items():
            self._sources[key[0]][key[1]] = source
        for artifact_id, keys in aliases.items():
            for key in keys:
                current = self._sources[artifact_id].setdefault(key[1], sources[key])
                _require(current == sources[key], "A source artifact addresses two tables with the same identifier.")

    def resolve(self, artifact_id, hint, *, exact=False):
        tables = self._sources.get(artifact_id, {})
        if not exact and len(tables) == 1:
            return next(iter(tables.values()))
        return tables.get(hint)


def _require_columns(sources, source, names):
    _require(all(_text(name) for name in names), "Column names must be nonempty.")
    if names and sources.has_profile:
        _require(source is not None and source.profile is not None and set(names) <= source.columns.keys(),
                 "A proposed column is absent from its source data profile.")
    if names and source is not None and source.columns:
        _require(set(names) <= source.columns.keys(), "A proposed column is absent from its declared source.")


def _entity_status(entity, source):
    return entity.source_status or (source.status if source is not None else "unavailable")


def _check_property(prop, entity, source):
    recorded = source.columns.get(prop.column, {}) if source is not None else {}
    approved = _columns(source.approved).get(prop.column, {}) if source is not None and source.approved else {}
    records = (recorded, approved)
    clocks = {record.get("availability") for record in records} & _AVAILABILITY
    _require(prop.availability == "unknown" or not clocks or clocks == {prop.availability},
             "A proposed property clock conflicts with registered availability.")
    if prop.special_values:
        descriptions = [_special_value_text(value) for value in prop.special_values]
        normalized = {_normalized(value) for value in descriptions}
        _require("" not in normalized and len(normalized) == len(descriptions),
                 "Special values must be nonempty and unique.")
        proposed_codes = set(_special_value_codes(descriptions)) - {None}
        for record in records:
            values = record.get("special_values")
            if isinstance(values, list) and values and all(isinstance(v, str) for v in values):
                source_codes = set(_special_value_codes(_special_value_text(value) for value in values))
                # Compare explicit codes only. The labels and prose may be translated or explained.
                _require(None in source_codes or proposed_codes <= source_codes,
                         "A proposed special value conflicts with source metadata.")
    if prop.role != "input":
        return
    _require(_entity_status(entity, source) == "materialized" and source is not None
             and source.status == "materialized", "Documentary or missing data cannot serve as a decision input.")
    _require(prop.availability not in {"after_outcome", "unknown"} and "after_outcome" not in clocks
             and not any(record.get("role") == "outcome" for record in records),
             "An outcome or unknown clock cannot serve as a decision input.")
    _require(not any(record.get("available_before_decision") is False for record in records),
             "Source metadata records that the proposed input is unavailable before the decision.")
    if prop.availability in {"at_event", "after_close"}:
        basis = prop.availability_basis
        registered = any(record.get("available_before_decision") is True
                         or (_text(record.get("availability_basis")) and record["availability_basis"] == basis)
                         for record in records)
        _require(_text(basis) and not _LATE.search(basis) and (registered or _AS_OF.search(basis)),
                 "An event or close-time input needs a basis placing its value before the decision.")


def _registered_publication(reference, source, decision_time):
    metadata = {**(source.profile or {}), **(source.approved or {})}
    registered_clock = metadata.get("published_at_column") or metadata.get("availability_column")
    if registered_clock is not None:
        _require(reference.published_at_column == registered_clock,
                 "The proposed external join changes the registered publication clock.")
    if metadata.get("available_before_decision") is False or metadata.get("availability") == "after_outcome":
        return False
    # Compare absolute instants only when both carry a timezone. A clock name
    # identifies the as-of filter, not when any individual record was available.
    usable_at = metadata.get("conservative_usable_at") or metadata.get("published_at")
    if usable_at and decision_time:
        try:
            usable = datetime.fromisoformat(usable_at)
            decision = datetime.fromisoformat(decision_time)
        except (TypeError, ValueError):
            pass
        else:
            if usable.utcoffset() is not None and decision.utcoffset() is not None and usable > decision:
                return False
    approved = source.approved or {}
    return bool(reference.published_at_column or _text(approved.get("prepublication_evidence")) or (
        approved.get("availability") in {"static", "known_in_advance", "advance_published"}
        and _text(approved.get("evidence"))
    ))


def _unique(items, field):
    identifiers = [getattr(item, field) for item in items]
    _require(all(_text(value) for value in identifiers) and len(identifiers) == len(set(identifiers)),
             "Ontology identifiers must be nonempty and unique within each type.")


def _source_aliases(artifact_id, source, *names):
    return {name for name in (artifact_id, source.table_id if source is not None else None, *names) if name}


def _reference_aliases(reference, source):
    if reference.connector is None:
        return {source.table_id} if source is not None else {reference.reference_id}
    aliases = _source_aliases(reference.source_artifact_id, source, reference.reference_id, reference.connector)
    if source is not None:
        for record in (source.profile or {}, source.approved or {}):
            aliases.update(record[key] for key in ("source_url", "url") if _text(record.get(key)))
    return aliases


def _handoffs(inputs):
    for item in inputs:
        if item["kind"] == "consultation_handoff":
            handoff = item["content"].get("payload", item["content"])
            _require(isinstance(handoff, dict) and (handoff.get("decision_terms") is None
                     or isinstance(handoff["decision_terms"], dict)), "Expected a structured consultation handoff.")
            yield handoff


def _excluded(value):
    if isinstance(value, str):
        return _comparable(value)
    if isinstance(value, dict) and _text(value.get("table_id")) and _text(value.get("column")):
        return _comparable(f'{value["table_id"]}.{value["column"]}')
    raise ValueError("An excluded input needs a column or qualified column name.")


def _check_excluded(entities, excluded, rejected_sources=frozenset(), outcomes=frozenset()):
    for entity, source in entities.values():
        aliases = _source_aliases(entity.source_artifact_id, source, entity.name)
        for prop in entity.properties or []:
            if prop.role != "input":
                continue
            columns = {_comparable(prop.column)} | {_comparable(f"{name}.{prop.column}") for name in aliases}
            _require(not columns & excluded and not aliases & rejected_sources,
                     "The proposal uses an excluded decision input.")
            _require(not {(name, prop.column) for name in aliases} & outcomes,
                     "An agreed outcome cannot become a decision input.")


def _check_agreement(action, payload, agreements, entities, references):
    proposal_exclusions = {_excluded(v) for v in payload.excluded_inputs or []}
    _check_excluded(entities, proposal_exclusions)
    for handoff in agreements:
        terms = handoff.get("decision_terms") or {}
        excluded = {_excluded(v) for v in (*(handoff.get("excluded_inputs") or []),
                                           *(terms.get("excluded_inputs") or []))}
        rejected = set(terms.get("rejected_external_tables") or [])
        rejected_public = {_comparable(value) for value in (
            *rejected, *(terms.get("rejected_sources") or []), *(handoff.get("rejected_sources") or []),
        ) if _text(value)}
        accepted = terms.get("accepted_external_tables")
        accepted = set(accepted) if accepted is not None else None
        outcomes = {(r["table_id"], r["column"]) for r in terms.get("outcome_columns", [])}
        _check_excluded(entities, excluded, rejected, outcomes)
        for edge in payload.relationships:
            if edge.status != "validated":
                continue
            for name in (edge.left_entity, edge.right_entity):
                entity, source = entities[name]
                _require(not _source_aliases(entity.source_artifact_id, source, name) & rejected,
                         "The proposal validates a join to an external source the customer rejected.")
        for reference, aliases in references:
            if reference.connector and reference.status == "candidate":
                _require(not {_comparable(alias) for alias in aliases} & rejected_public
                         and not any(_reference_only(suggestion, aliases)
                                     for suggestion in handoff.get("enrichment_suggestions") or []),
                         "A public enrichment candidate conflicts with a customer source exclusion.")
            if reference.status == "joined":
                _require(not aliases & rejected and (accepted is None or bool(aliases & accepted)),
                         "A joined source differs from the agreed external sources.")
                for suggestion in handoff.get("enrichment_suggestions") or []:
                    _require(not _reference_only(suggestion, aliases),
                             "The handoff reserves this source for reference only.")
        if action != "propose_ontology":
            continue
        _require(not (handoff.get("recommended_track") in {"blocked_needs_data", "rule_first"}
                      and handoff.get("ready_for_ontology") is False),
                 "The customer deferred ontology work pending data or rules.")
        _require(excluded <= proposal_exclusions, "The proposal omits a recorded customer exclusion.")
        grain = handoff.get("proposed_grain")
        if grain:
            _require(_matches_decision_grain(payload.decision_grain, grain),
                     "The proposed decision grain differs from the agreed grain.")
        grain_columns = {(r["table_id"], r["column"]) for r in terms.get("grain_columns", [])}
        if grain_columns:
            addressed = {(source.table_id, col) for entity, source in entities.values() if source is not None
                         for col in (*entity.key_columns, *(p.column for p in entity.properties or []))}
            _require(_text(payload.decision_grain) and grain_columns <= addressed,
                     "The ontology does not account for the agreed decision dimensions.")
        _require(accepted is None or accepted <= set().union(*(aliases for _, aliases in references)),
                 "The ontology omits an accepted external source.")


def _reference_only(suggestion, aliases):
    if isinstance(suggestion, dict):
        return bool(aliases & {suggestion.get("table_id"), suggestion.get("source_artifact_id")}) and (
            suggestion.get("status") in {"reference_only", "blocked"} or suggestion.get("allow_join") is False
        )
    if not isinstance(suggestion, str):
        return False
    prohibited = r"(?:reference[ _-]only|do not join|참고용|연결\s*금지)"
    for alias in aliases:
        name = rf"(?<!\w){re.escape(alias)}(?:은|는|을|를|의)?(?!\w)"
        if re.search(rf"{name}\s*[:=—-]?\s*{prohibited}|{prohibited}\s*[:=—-]?\s*{name}", suggestion, re.I):
            return True
    return False


def _check_public_reference(reference, sources, source, bindings, external_sources):
    if reference.connector is None:
        _require(all(value is None for value in (
            reference.parameters, reference.base_entity, reference.left_on, reference.right_on,
        )), "Public enrichment settings require a supported connector.")
        return
    _require(reference.status != "joined",
             "The enrichment stage must materialize and validate a proposed public join.")
    _require(reference.source_artifact_id is None or source is not None,
             "A public candidate cannot name a source artifact that has not been provided.")
    params = reference.parameters
    if params is not None:
        start = date.fromisoformat(params.date_start) if params.date_start else None
        end = date.fromisoformat(params.date_end) if params.date_end else None
        _require(start is None or end is None or start <= end, "A public date range must be ordered.")
    if reference.base_entity is not None:
        _require(reference.base_entity in bindings, "A public join needs a known base entity.")
        entity, base = bindings[reference.base_entity]
        _require(base is not None and not base.external and (base.artifact_id, base.table_id) not in external_sources
                 and _entity_status(entity, base) == "materialized",
                 "A public join needs a materialized first-party base entity.")
        _require_columns(sources, base, reference.left_on or [])
    if reference.left_on is not None or reference.right_on is not None:
        right_on = reference.right_on if reference.right_on is not None else reference.join_keys
        _require(reference.base_entity is not None and reference.left_on
                 and len(reference.left_on) == len(right_on)
                 and len(set(reference.left_on)) == len(reference.left_on)
                 and len(set(right_on)) == len(right_on) and all(_text(key) for key in right_on)
                 and (not reference.join_keys or reference.join_keys == right_on),
                 "A public join needs paired, unique, named keys on its base and external source.")


def validate_ontology(action, payload, inputs, *, extended=True):
    """Raise a semantic error without echoing untrusted proposal text."""
    input_ids = {item["artifact_id"] for item in inputs}
    if extended:
        _unique(payload.entities, "name")
    else:
        _require(len({e.name for e in payload.entities}) == len(payload.entities), "Duplicate entity names.")
    entities = {e.name: e for e in payload.entities}
    _require(all(e.source_artifact_id in input_ids for e in entities.values()), "Unknown entity source artifact.")
    _require(action != "propose_ontology" or entities, "An ontology needs at least one entity.")
    _require(action != "request_clarification" or payload.open_questions, "A clarification needs an open question.")
    for edge in payload.relationships:
        _require(edge.left_entity in entities and edge.right_entity in entities
                 and edge.left_columns and len(edge.left_columns) == len(edge.right_columns),
                 "A relationship needs known endpoints and paired keys.")
    if not extended:
        return

    sources = OntologySources(inputs)
    bindings = {}
    for name, entity in entities.items():
        table_id = entity.source_table_id
        source = sources.resolve(entity.source_artifact_id, table_id or name, exact=table_id is not None)
        _require(table_id is None or (_text(table_id) and source is not None),
                 "An explicit entity source table must belong to its source artifact.")
        bindings[name] = (entity, source)
        _require(source is not None or entity.source_status in {"documented", "unavailable"},
                 "An entity needs an unambiguous source profile or a documentary status.")
        _require(len(entity.key_columns) == len(set(entity.key_columns)), "An entity key cannot repeat a column.")
        properties = entity.properties or []
        _unique(properties, "column")
        _require_columns(sources, source, [*entity.key_columns, *(p.column for p in properties),
                                          *([entity.available_at_column] if entity.available_at_column is not None else [])])
        if entity.source_status == "materialized":
            _require(source is not None and source.status == "materialized" and entity.key_columns,
                     "A materialized entity needs a real profiled source and keys.")
        for prop in properties:
            _check_property(prop, entity, source)

    for edge in payload.relationships:
        left, right = bindings[edge.left_entity], bindings[edge.right_entity]
        _require_columns(sources, left[1], edge.left_columns)
        _require_columns(sources, right[1], edge.right_columns)
        if edge.status == "validated":
            _require(all(src is not None and src.status == _entity_status(entity, src) == "materialized"
                         for entity, src in (left, right)) and _text(edge.evidence)
                     and edge.expected_cardinality != "unknown",
                     "A validated join requires materialized endpoints, evidence and known cardinality.")

    refs = payload.external_references or []
    _unique(refs, "reference_id")
    external = {ref.reference_id: sources.resolve(ref.source_artifact_id, ref.reference_id) for ref in refs}
    external_keys = [(src.artifact_id, src.table_id) for src in external.values() if src is not None]
    external_sources = set(external_keys)
    _require(len(external_keys) == len(external_sources), "A source table needs a single external reference.")
    joined_sources = {(src.artifact_id, src.table_id) for ref in refs if ref.status == "joined"
                      if (src := external[ref.reference_id]) is not None}
    agreements = list(_handoffs(inputs))
    decision_times = [(agreement.get("decision_terms") or {}).get("decision_time") for agreement in agreements]
    for ref in refs:
        source = external[ref.reference_id]
        _check_public_reference(ref, sources, source, bindings, external_sources)
        columns = [*ref.join_keys, *(col for col in (
            ref.effective_at_column, ref.published_at_column,
        ) if col is not None)]
        if source is None and ref.connector:
            _require(all(_text(column) for column in columns),
                     "Planned connector columns must have names.")
        else:
            _require_columns(sources, source, columns)
        if ref.status != "joined":
            continue
        _require(ref.source_artifact_id in input_ids and source is not None and source.status == "materialized"
                 and source.observed, "A joined external source needs a profiled input with a row count and SHA-256.")
        _require(_text((source.approved or {}).get("license")) or _text(source.profile.get("license")),
                 "A joined external source requires recorded licensed use.")
        _require(all(_registered_publication(ref, source, instant) for instant in decision_times or [None]),
                 "A joined external source requires independently grounded publication timing.")
        _require(_joined_to_first_party(ref, source, bindings, external_sources, payload.relationships),
                 "A joined external source needs matching keys on a validated first-party relationship.")

    # Accepted or profiled candidates may describe keys, clocks and metadata while the join is unverified.
    for entity, source in bindings.values():
        if source is not None and (source.external or (source.artifact_id, source.table_id) in external_sources):
            _require((source.artifact_id, source.table_id) in joined_sources
                     or all(p.role != "input" for p in entity.properties or []),
                     "Decision inputs cannot use an external source that has not been joined.")

    _check_agreement(action, payload, agreements, bindings, [
        (ref, _reference_aliases(ref, external[ref.reference_id])) for ref in refs
    ])
    _check_actions_and_gaps(payload, bindings)


def _joined_to_first_party(reference, source, bindings, external_sources, edges):
    if not reference.join_keys or len(reference.join_keys) != len(set(reference.join_keys)):
        return False
    for edge in edges:
        if edge.status != "validated":
            continue
        left, right = bindings[edge.left_entity][1], bindings[edge.right_entity][1]
        for joined, other, columns in ((left, right, edge.left_columns), (right, left, edge.right_columns)):
            if (joined == source and not other.external and (other.artifact_id, other.table_id) not in external_sources
                    and set(reference.join_keys) == set(columns)):
                return True
    return False


def _check_actions_and_gaps(payload, bindings):
    actions, gaps = payload.actions or [], payload.gaps or []
    references = {ref.reference_id for ref in payload.external_references or []}
    _unique(actions, "action_id")
    _unique(gaps, "gap_id")
    for gap in gaps:
        _require(set(gap.affected_entities) <= bindings.keys(), "A gap identifies an unknown entity.")
        if gap.resolution == "service_operator":
            _require(gap.data_category is not None and _text(gap.required_source),
                     "An operator gap needs a category and a concrete data source.")
            for fields in (gap.join_keys or [], gap.required_columns or []):
                _require(len(fields) == len(set(fields)) and all(_text(field) for field in fields),
                         "Operator data fields must be named and unique.")
            _require(all(value is None or _text(value) for value in (
                gap.required_timestamp_column, gap.expected_cadence,
            )), "An operator gap timestamp column and cadence must be named if present.")
            _require(gap.reference_id is None or gap.reference_id in references,
                     "An operator gap identifies an unknown external reference.")
        else:
            _require(all(value is None for value in (
                gap.data_category, gap.join_keys, gap.required_columns, gap.required_timestamp_column,
                gap.expected_cadence, gap.reference_id,
            )), "Provisioning metadata needs an operator gap.")
    for action in actions:
        _require(action.entity_name in bindings and _text(action.target_property), "An action needs a known target.")
        entity, source = bindings[action.entity_name]
        target_columns = {p.column for p in entity.properties or []} | set(entity.key_columns)
        if source is not None:
            target_columns.update(source.columns)
        _require(action.target_property in target_columns, "An action target is absent from its entity.")
        if _entity_status(entity, source) == "unavailable":
            _require(any(action.entity_name in g.affected_entities and action.action_id in g.blocks_decisions for g in gaps),
                     "An action on an unavailable entity needs a blocking gap.")
