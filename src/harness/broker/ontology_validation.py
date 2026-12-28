"""Check ontology proposals against the scoped source inventory and customer handoff."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlsplit

from harness.contracts.consultation import approved_input_clocks

from .capabilities import _column_list
from .column_eligibility import PREDECISION_BASIS, column_input_exclusion, source_metadata_columns


_AVAILABILITY = {"static", "known_in_advance", "at_event", "after_close", "after_outcome"}
_DOCUMENTATION = {"documented", "defined", "reference_only", "candidate"}
_SOURCE_HASH = re.compile(r"[0-9a-f]{64}\Z")
_PAPER_CITATION = re.compile(r"\[(paper-[^\[\]]*)\]")
_SPECIAL_VALUE_CODE = re.compile(
    r"([+-]?\d+(?:\.\d+)?|[A-Z][A-Z0-9_]*|[?*])(?:\s*[:=]\s*\S.*)?\Z"
)
_GRAIN_EXPLANATION_SEPARATOR = re.compile(r"(?:\. |: | —| \()")
_GRAIN_IDENTIFIER = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)+", re.IGNORECASE)

_INPUT_CLOCK = "invalid_ontology_input_clock"
_INPUT_BASIS = "invalid_ontology_input_basis"
_UNCONFIRMED_INPUT_TIMING = "unconfirmed_ontology_input_timing"
_INPUT_SOURCE = "invalid_ontology_input_source"
_AGREED_SIGNAL_ROLE = "invalid_ontology_agreed_signal_role"
_GRAIN = "invalid_ontology_grain"
_EXCLUSION = "invalid_ontology_exclusion"
_COLUMNS = "invalid_ontology_columns"
_EXTERNAL = "invalid_ontology_external"
_EXTERNAL_GENERIC_FIELDS = "invalid_ontology_external_generic_fields"
_EXTERNAL_CONNECTOR_SETTINGS = "invalid_ontology_external_connector_settings"
_EXTERNAL_JOIN_KEYS = "invalid_ontology_external_join_keys"
_RELATIONSHIP_ENDPOINTS = "invalid_ontology_relationship_endpoints"
_RELATIONSHIP_KEYS = "invalid_ontology_relationship_keys"
_ACTION = "invalid_ontology_action"
_GAP = "invalid_ontology_gap"
_OBSERVATION = "invalid_ontology_observation"
_SPECIAL_VALUES = "invalid_ontology_special_values"


class OntologyValidationError(ValueError):
    """An ontology validation failure with a static retry reason."""

    def __init__(self, message: str, *, reason: str = "invalid_ontology", detail_code=None) -> None:
        super().__init__(message)
        self.reason: str = reason
        self.detail_code = detail_code


def _require(condition, message, *, reason="invalid_ontology", detail_code=None):
    if not condition:
        raise OntologyValidationError(message, reason=reason, detail_code=detail_code)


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
                 "An ontology source needs a structured table record.", reason=_COLUMNS)
        entries = [dict(value, table_id=value.get("table_id", key)) for key, value in entries.items()]
    _require(isinstance(entries, list), "An ontology source inventory needs structured table records.", reason=_COLUMNS)
    for record in entries:
        _require(isinstance(record, dict), "An ontology source needs a structured table record.", reason=_COLUMNS)
        table_id = (record.get("table_id") or record.get("file_id") or record.get("filename")
                    or record.get("name") or artifact_id)
        _require(_text(table_id), "An ontology source needs a stable table identifier.", reason=_COLUMNS)
        yield table_id, record


def _columns(record):
    result = {}
    for column in _column_list(record.get("columns") or []):
        _require(isinstance(column, dict) and _text(column.get("name")), "Expected named column metadata.",
                 reason=_COLUMNS)
        name = column["name"]
        _require(name not in result, "A source table has duplicate column names.", reason=_COLUMNS)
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
    def metadata_columns(self):
        return source_metadata_columns(self.profile or {}) | source_metadata_columns(self.approved or {})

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
                _require(source_key not in profiles, "Duplicate table identifier in a source artifact.", reason=_COLUMNS)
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
                    _require(binding in (None, artifact_id), "Attached metadata cannot certify another artifact.",
                             reason=_COLUMNS)
                    binding = artifact_id
                matches = [key for key in profile_ids[table_id] if binding in (None, key[0])]
                if not matches and binding and record is metadata and table_id == artifact_id:
                    matches = [key for key in profiles if key[0] == binding]
                if attached is not None:
                    _require(len(matches) == 1, "Attached metadata must match its source table.", reason=_COLUMNS)
                _require(len(matches) <= 1, "Approved metadata is ambiguous across source artifacts.", reason=_COLUMNS)
                source_key = matches[0] if matches else (artifact_id, table_id)
                for field, value in record.items():
                    values = approvals[source_key]
                    _require(field not in values or values[field] == value, "Conflicting approved source metadata.",
                             reason=_COLUMNS)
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
                _require(current == sources[key], "A source artifact addresses two tables with the same identifier.",
                         reason=_COLUMNS)

    def resolve(self, artifact_id, hint, *, exact=False):
        tables = self._sources.get(artifact_id, {})
        if not exact and len(tables) == 1:
            return next(iter(tables.values()))
        return tables.get(hint)


def _require_columns(sources, source, names, *, reason=_COLUMNS):
    _require(all(_text(name) for name in names), "Column names must be nonempty.", reason=reason)
    if names and sources.has_profile:
        _require(source is not None and source.profile is not None and set(names) <= source.columns.keys(),
                 "A proposed column is absent from its source data profile.", reason=reason)
    if names and source is not None and source.columns:
        _require(set(names) <= source.columns.keys(), "A proposed column is absent from its declared source.",
                 reason=reason)


def _entity_status(entity, source):
    return entity.source_status or (source.status if source is not None else "unavailable")


def _signed_row_entity(entity, source, row_table):
    return (row_table is not None and source is not None and source.table_id == row_table
            and source.status == "materialized" and not source.external
            and entity.source_status in (None, "documented") and not entity.key_columns
            and entity.available_at_column is None)


def _check_property(prop, entity, source, timing, *, row_table=None):
    recorded = source.columns.get(prop.column, {}) if source is not None else {}
    approved = _columns(source.approved).get(prop.column, {}) if source is not None and source.approved else {}
    records = (recorded, approved)
    clocks = {record.get("availability") for record in records} & _AVAILABILITY
    _require(prop.availability == "unknown" or not clocks or clocks == {prop.availability},
             "A proposed property clock conflicts with registered availability.", reason=_INPUT_CLOCK)
    if prop.special_values:
        descriptions = [_special_value_text(value) for value in prop.special_values]
        normalized = {_normalized(value) for value in descriptions}
        _require("" not in normalized and len(normalized) == len(descriptions),
                 "Special values must be nonempty and unique.", reason=_SPECIAL_VALUES)
        proposed_codes = set(_special_value_codes(descriptions)) - {None}
        for record in records:
            values = record.get("special_values")
            if isinstance(values, list) and values and all(isinstance(v, str) for v in values):
                source_codes = set(_special_value_codes(_special_value_text(value) for value in values))
                # Compare explicit codes only. The labels and prose may be translated or explained.
                _require(None in source_codes or proposed_codes <= source_codes,
                         "A proposed special value conflicts with source metadata.", reason=_SPECIAL_VALUES)
    if prop.role != "input":
        return
    _require((_entity_status(entity, source) == "materialized" and source is not None
             and source.status == "materialized") or _signed_row_entity(entity, source, row_table),
             "Documentary or missing data cannot serve as a decision input.",
             reason=_INPUT_SOURCE)
    basis = prop.availability_basis
    metadata_columns = {*entity.key_columns, entity.available_at_column, *source.metadata_columns}
    exclusions = {column_input_exclusion(prop.column, record, metadata_columns=metadata_columns) for record in (
        *records, {"data_type": prop.data_type, "availability": prop.availability, "availability_basis": basis},
    )} - {None}
    _require(not (exclusions - {"late_basis"}) and prop.availability != "unknown",
             "A key, clock, outcome, or value unavailable before the decision cannot serve as input.",
             reason=_INPUT_CLOCK)
    _require("late_basis" not in exclusions, "A value explicitly unavailable before the decision cannot serve as input.",
             reason=_INPUT_BASIS)
    typed = timing.get((source.table_id, prop.column)) if timing is not None and not source.external else None
    if typed is not None:
        _require(typed == prop.availability, "A property must retain its agreed availability.",
                 reason=_INPUT_CLOCK)
    if prop.availability in {"at_event", "after_close"}:
        registered = any(record.get("available_before_decision") is True
                         or (_text(record.get("availability_basis")) and record["availability_basis"] == basis)
                         for record in records)
        legacy_basis = (timing is None or source.external) and PREDECISION_BASIS.search(basis or "")
        _require(_text(basis) and (registered or typed or legacy_basis),
                 "An event or close-time input needs a basis placing its value before the decision.",
                 reason=_UNCONFIRMED_INPUT_TIMING if timing is not None and not source.external else _INPUT_BASIS)


def _registered_publication(reference, source, decision_time):
    metadata = {**(source.profile or {}), **(source.approved or {})}
    registered_clock = metadata.get("published_at_column") or metadata.get("availability_column")
    if registered_clock is not None:
        _require(reference.published_at_column == registered_clock,
                 "The proposed external join changes the registered publication clock.", reason=_EXTERNAL)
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


def _unique(items, field, *, reason=_COLUMNS):
    identifiers = [getattr(item, field) for item in items]
    _require(all(_text(value) for value in identifiers) and len(identifiers) == len(set(identifiers)),
             "Ontology identifiers must be nonempty and unique within each type.", reason=reason)


def validate_observations(observations):
    _unique(observations, "observation_id", reason=_OBSERVATION)
    for observation in observations:
        _require(all(_text(value) for value in (
            observation.topic, observation.summary, observation.evidence, *observation.related_properties,
        )), "Ontology observations need named details and evidence.", reason=_OBSERVATION)


def _source_aliases(artifact_id, source, *names):
    return {name for name in (artifact_id, source.table_id if source is not None else None, *names) if name}


def generic_source_aliases(reference):
    if reference.connector != "generic_public_table":
        return ()
    generic = reference.parameters.generic if reference.parameters else None
    return tuple(filter(None, (reference.name, reference.url, generic.dataset_id if generic else None,
                               generic.catalog_url if generic else None, *(reference.source_identifiers or []))))


def _reference_aliases(reference, source):
    if reference.connector is None:
        return {source.table_id} if source is not None else {reference.reference_id}
    aliases = _source_aliases(reference.source_artifact_id, source, reference.reference_id, reference.connector)
    if reference.connector == "generic_public_table":
        generic = reference.parameters.generic if reference.parameters else None
        aliases.update(generic_source_aliases(reference))
        aliases.update(urlsplit(address).hostname for address in (
            reference.url, generic.catalog_url if generic else None,
        ) if address)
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


def _column_keys(column, aliases):
    return {_comparable(column), *(_comparable(f"{name}.{column}") for name in aliases)}


def _check_excluded(entities, excluded, rejected_sources=frozenset(), outcomes=frozenset()):
    for entity, source in entities.values():
        aliases = _source_aliases(entity.source_artifact_id, source, entity.name)
        source_keys = {_comparable(alias) for alias in aliases}
        for prop in entity.properties or []:
            if prop.role != "input":
                continue
            columns = _column_keys(prop.column, aliases)
            _require(not columns & excluded and not source_keys & rejected_sources,
                     "The proposal uses an excluded decision input.", reason=_EXCLUSION)
            _require(not {(name, prop.column) for name in aliases} & outcomes,
                     "An agreed outcome cannot become a decision input.", reason=_EXCLUSION)


def _check_agreed_inputs(signals, entities, excluded, rejected_sources, outcomes, sources, accepted_external,
                         joined_sources, *, row_table=None):
    signals_by_table = defaultdict(set)
    for ref in signals:
        signals_by_table[ref["table_id"]].add(ref["column"])

    inputs_by_source = defaultdict(set)
    for entity, source in entities.values():
        if source is not None and (_entity_status(entity, source) == "materialized" or _signed_row_entity(entity,source,row_table)):
            key = (source.artifact_id, source.table_id)
            inputs_by_source[key].update(prop.column for prop in entity.properties or [] if prop.role == "input")

    # Use registered tables so omitting or downgrading an entity cannot drop its agreed inputs.
    for source in sources.tables:
        key = (source.artifact_id, source.table_id)
        columns = signals_by_table.get(source.table_id)
        if not columns or source.status != "materialized":
            continue
        if (source.external or source.table_id in accepted_external) and key not in joined_sources:
            continue
        aliases = _source_aliases(source.artifact_id, source)
        if {_comparable(alias) for alias in aliases} & rejected_sources:
            continue
        approved = _columns(source.approved or {})
        metadata_columns = source.metadata_columns
        for column in sorted(columns & source.columns.keys()):
            if _column_keys(column, aliases) & excluded or {(alias, column) for alias in aliases} & outcomes:
                continue
            records = (source.columns[column], approved.get(column, {}))
            if any(column_input_exclusion(column, record, metadata_columns=metadata_columns) for record in records):
                continue
            _require(column in inputs_by_source[key],
                     f"Register {source.table_id}.{column} from decision_terms.signal_columns with role=input.",
                     reason=_AGREED_SIGNAL_ROLE)


def _check_agreement(action, payload, agreements, entities, references, *, sources, joined_sources):
    proposal_exclusions = {_excluded(v) for v in payload.excluded_inputs or []}
    _check_excluded(entities, proposal_exclusions)
    for handoff in agreements:
        terms = handoff.get("decision_terms") or {}
        rejected_terms = {_comparable(value) for value in handoff.get("rejected_terms") or [] if _text(value)}
        excluded = {_excluded(v) for v in (*(handoff.get("excluded_inputs") or []),
                                           *(terms.get("excluded_inputs") or []))}
        rejected = rejected_terms | {_comparable(value) for value in (
            *(terms.get("rejected_external_tables") or []), *(handoff.get("rejected_external_tables") or []),
            *(terms.get("rejected_sources") or []), *(handoff.get("rejected_sources") or []),
        ) if _text(value)}
        accepted = terms.get("accepted_external_tables")
        accepted = set(accepted) if accepted is not None else None
        outcomes = {(r["table_id"], r["column"]) for r in terms.get("outcome_columns", [])}
        excluded_columns = excluded | rejected_terms
        _check_excluded(entities, excluded_columns, rejected, outcomes)
        for edge in payload.relationships:
            if edge.status != "validated":
                continue
            for name in (edge.left_entity, edge.right_entity):
                entity, source = entities[name]
                aliases = _source_aliases(entity.source_artifact_id, source, name)
                _require(not {_comparable(alias) for alias in aliases} & rejected,
                         "The proposal validates a join to an external source the customer rejected.",
                         reason=_EXCLUSION)
        for reference, aliases in references:
            denied = bool({_comparable(alias) for alias in aliases} & rejected)
            _require(reference.status not in {"candidate", "joined"} or not denied,
                     "The proposal restores a source the customer rejected.", reason=_EXCLUSION)
            if reference.connector and reference.status == "candidate":
                _require(not any(_reference_only(suggestion, aliases)
                                     for suggestion in handoff.get("enrichment_suggestions") or []),
                         "A public enrichment candidate conflicts with a customer source exclusion.",
                         reason=_EXCLUSION)
            if reference.status == "joined":
                _require(accepted is None or bool(aliases & accepted),
                         "A joined source differs from the agreed external sources.", reason=_EXTERNAL)
                for suggestion in handoff.get("enrichment_suggestions") or []:
                    _require(not _reference_only(suggestion, aliases),
                             "The handoff reserves this source for reference only.", reason=_EXCLUSION)
        for item in payload.actions or []:
            _require(not {_comparable(item.action_id), _comparable(item.description)} & rejected_terms,
                     "The proposal restores an action the customer rejected.", reason=_EXCLUSION)
        if action != "propose_ontology":
            continue
        _require(not (handoff.get("recommended_track") in {"blocked_needs_data", "rule_first"}
                      and handoff.get("ready_for_ontology") is False),
                 "The customer deferred ontology work pending data or rules.", reason="invalid_ontology_deferred")
        _require(excluded <= proposal_exclusions, "The proposal omits a recorded customer exclusion.",
                 reason=_EXCLUSION)
        grain = handoff.get("proposed_grain")
        if grain:
            _require(_matches_decision_grain(payload.decision_grain, grain),
                     "The proposed decision grain differs from the agreed grain.", reason=_GRAIN)
        grain_columns = {(r["table_id"], r["column"]) for r in terms.get("grain_columns", [])}
        if grain_columns:
            addressed = {(source.table_id, col) for entity, source in entities.values() if source is not None
                         for col in (*entity.key_columns, *(p.column for p in entity.properties or []))}
            _require(_text(payload.decision_grain) and grain_columns <= addressed,
                     "The ontology does not account for the agreed decision dimensions.", reason=_GRAIN)
        _require(accepted is None or accepted <= set().union(*(aliases for _, aliases in references)),
                 "The ontology omits an accepted external source.", reason=_EXTERNAL)
        signals = terms.get("signal_columns")
        if (signals and handoff.get("ready_for_ontology") is not False
                and handoff.get("recommended_track") in {"predictive_modeling", "reframed_prediction"}):
            _check_agreed_inputs(signals, entities, excluded_columns, rejected, outcomes, sources, accepted or (),
                                 joined_sources, row_table=terms.get("row_grain_table"))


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


def _check_public_address(address):
    if address is None:
        return
    try:
        parsed = urlsplit(address)
    except ValueError:
        raise OntologyValidationError("A proposed source URL is malformed.", reason=_EXTERNAL) from None
    _require(_text(address) and not any(char.isspace() for char in address)
             and parsed.scheme in {"https", "http", "wss", "ws"} and parsed.hostname
             and parsed.username is None and parsed.password is None,
             "A proposed source URL needs an HTTP or WebSocket address without credentials.", reason=_EXTERNAL)


def _check_public_reference(reference, sources, bindings, external_sources):
    params = reference.parameters
    generic = params.generic if params is not None else None
    if reference.connector == "generic_public_table":
        _check_public_address(reference.url)
        _require(reference.name is None or _text(reference.name), "A proposed public source needs a name.",
                 reason=_EXTERNAL_GENERIC_FIELDS)
        aliases = reference.source_identifiers or []
        _require(all(_text(alias) for alias in aliases) and len(aliases) == len(set(aliases)),
                 "Public source identifiers must be nonempty and unique.", reason=_COLUMNS)
        if generic is not None:
            _check_public_address(generic.catalog_url)
            for top_level, options in ((reference.published_at_column, generic.published_at_column),
                                       (reference.effective_at_column, generic.effective_at_column)):
                _require(top_level is None or options is None or top_level == options,
                         "Public table clock settings must agree.", reason=_EXTERNAL)
            _require(generic.join_key_columns is None or all(
                keys is None or keys == generic.join_key_columns
                for keys in (reference.join_keys or None, reference.right_on)
            ), "Public table join-key settings must agree.", reason=_EXTERNAL_JOIN_KEYS)
    else:
        _require(all(value is None for value in (
            generic, reference.url, reference.name, reference.source_identifiers,
        )), "Generic source metadata requires the generic public table connector.", reason=_EXTERNAL_GENERIC_FIELDS)
    if reference.connector is None:
        _require(all(value is None for value in (
            reference.parameters, reference.base_entity, reference.left_on, reference.right_on,
        )), "Public enrichment settings require a supported connector.", reason=_EXTERNAL_CONNECTOR_SETTINGS)
        return
    _require(reference.status != "joined",
             "The enrichment stage must materialize and validate a proposed public join.",
             reason=_EXTERNAL_CONNECTOR_SETTINGS)
    if params is not None:
        try:
            start = date.fromisoformat(params.date_start) if params.date_start else None
            end = date.fromisoformat(params.date_end) if params.date_end else None
        except ValueError:
            raise OntologyValidationError("A public date range must use calendar dates.",
                                          reason=_EXTERNAL_CONNECTOR_SETTINGS) from None
        _require(start is None or end is None or start <= end, "A public date range must be ordered.",
                 reason=_EXTERNAL_CONNECTOR_SETTINGS)
    if reference.base_entity is not None:
        _require(reference.base_entity in bindings, "A public join needs a known base entity.",
                 reason=_EXTERNAL_JOIN_KEYS)
        entity, base = bindings[reference.base_entity]
        _require(base is not None and not base.external and (base.artifact_id, base.table_id) not in external_sources
                 and _entity_status(entity, base) == "materialized",
                 "A public join needs a materialized first-party base entity.", reason=_EXTERNAL_JOIN_KEYS)
        _require_columns(sources, base, reference.left_on or [], reason=_EXTERNAL_JOIN_KEYS)
    if reference.left_on is not None or reference.right_on is not None:
        right_on = reference.right_on if reference.right_on is not None else (
            reference.join_keys or (generic.join_key_columns if generic else None) or []
        )
        _require(reference.base_entity is not None and reference.left_on
                 and len(reference.left_on) == len(right_on)
                 and len(set(reference.left_on)) == len(reference.left_on)
                 and len(set(right_on)) == len(right_on) and all(_text(key) for key in right_on)
                 and (not reference.join_keys or reference.join_keys == right_on),
                 "A public join needs paired, unique, named keys on its base and external source.",
                 reason=_EXTERNAL_JOIN_KEYS)


def validate_ontology(action, payload, inputs, *, extended=True):
    """Raise a semantic error without echoing untrusted proposal text."""
    input_ids = {item["artifact_id"] for item in inputs if item["kind"] not in {"domain_literature", "development_checks"}}
    if extended:
        _unique(payload.entities, "name")
    else:
        _require(len({e.name for e in payload.entities}) == len(payload.entities), "Duplicate entity names.",
                 reason=_COLUMNS)
    entities = {e.name: e for e in payload.entities}
    _require(all(e.source_artifact_id in input_ids for e in entities.values()), "Unknown entity source artifact.",
             reason=_COLUMNS)
    _require(action != "propose_ontology" or entities, "An ontology needs at least one entity.",
             reason="invalid_ontology_entity_required")
    _require(action != "request_clarification" or payload.open_questions, "A clarification needs an open question.",
             reason="invalid_ontology_clarification")
    for edge in payload.relationships:
        _require(edge.left_entity in entities and edge.right_entity in entities,
                 "A relationship needs known endpoints.", reason=_RELATIONSHIP_ENDPOINTS)
        _require(edge.left_columns and len(edge.left_columns) == len(edge.right_columns),
                 "A relationship needs paired keys.", reason=_RELATIONSHIP_KEYS)
    if not extended:
        return

    validate_observations(payload.observations or [])
    paper_ids = {paper["id"] for item in inputs if item["kind"] == "domain_literature"
                 for paper in item["content"]["papers"]}
    for observation in payload.observations or []:
        cited = set(_PAPER_CITATION.findall(observation.evidence))
        mentioned = set(_PAPER_CITATION.findall(f"{observation.topic} {observation.summary}"))
        _require(mentioned <= cited and (not cited or (observation.kind in {"hypothesis", "caveat"}
                                                       and cited <= paper_ids)),
                 "Only supplied literature can inform hypotheses or caveats.", reason=_OBSERVATION)
    sources = OntologySources(inputs)
    agreements = list(_handoffs(inputs))
    row_table = (agreements[0].get("decision_terms") or {}).get("row_grain_table") if (
        len(agreements) == 1 and agreements[0].get("ready_for_ontology") is True
    ) else None
    if row_table is not None and action == "propose_ontology":
        _require(len(entities)==1 and not payload.relationships and not payload.external_references
                 and len(sources.tables)==1,
                 "Signed row grain is one keyless local observation entity, no joins or source expansion.", reason=_GRAIN)
    clocks = [approved_input_clocks(terms) for handoff in agreements
              if (terms := handoff.get("decision_terms")) and handoff.get("ready_for_ontology") is True]
    typed = [rows for rows in clocks if rows is not None]
    # Multiple approved handoffs cannot widen each other's input permissions.
    timing = ({key: clock for key, clock in typed[0].items() if all(rows.get(key) == clock for rows in typed)}
              if typed else None)
    bindings = {}
    for name, entity in entities.items():
        table_id = entity.source_table_id
        source = sources.resolve(entity.source_artifact_id, table_id or name, exact=table_id is not None)
        _require(table_id is None or (_text(table_id) and source is not None),
                 "An explicit entity source table must belong to its source artifact.", reason=_COLUMNS)
        bindings[name] = (entity, source)
        _require(source is not None or entity.source_status in {"documented", "unavailable"},
                 "An entity needs an unambiguous source profile or a documentary status.", reason=_COLUMNS)
        _require(len(entity.key_columns) == len(set(entity.key_columns)), "An entity key cannot repeat a column.",
                 reason=_COLUMNS)
        properties = entity.properties or []
        _unique(properties, "column")
        _require_columns(sources, source, [*entity.key_columns, *(p.column for p in properties),
                                          *([entity.available_at_column] if entity.available_at_column is not None else [])])
        if entity.source_status == "materialized":
            _require(source is not None and source.status == "materialized" and entity.key_columns,
                     "A materialized entity needs a real profiled source and keys.", reason=_COLUMNS)
        if row_table is not None and action == "propose_ontology":
            _require(_signed_row_entity(entity,source,row_table),
                     "Preserve the accepted keyless observation table without manufacturing an identity.", reason=_GRAIN)
        for prop in properties:
            _check_property(prop, entity, source, timing, row_table=row_table)

    for edge in payload.relationships:
        left, right = bindings[edge.left_entity], bindings[edge.right_entity]
        _require_columns(sources, left[1], edge.left_columns, reason=_RELATIONSHIP_KEYS)
        _require_columns(sources, right[1], edge.right_columns, reason=_RELATIONSHIP_KEYS)
        if edge.status == "validated":
            _require(all(src is not None and src.status == _entity_status(entity, src) == "materialized"
                         for entity, src in (left, right)) and _text(edge.evidence)
                     and edge.expected_cardinality != "unknown",
                     "A validated join requires materialized endpoints, evidence and known cardinality.",
                     reason=_RELATIONSHIP_ENDPOINTS)

    refs = payload.external_references or []
    _unique(refs, "reference_id")
    external = {ref.reference_id: sources.resolve(ref.source_artifact_id, ref.reference_id) for ref in refs}
    external_keys = [(src.artifact_id, src.table_id) for src in external.values() if src is not None]
    external_sources = set(external_keys)
    _require(len(external_keys) == len(external_sources), "A source table needs a single external reference.",
             reason=_COLUMNS)
    joined_sources = {(src.artifact_id, src.table_id) for ref in refs if ref.status == "joined"
                      if (src := external[ref.reference_id]) is not None}
    decision_times = [(agreement.get("decision_terms") or {}).get("decision_time") for agreement in agreements]
    for ref in refs:
        source = external[ref.reference_id]
        _check_public_reference(ref, sources, bindings, external_sources)
        _require(ref.status == "joined" or ref.source_artifact_id is None or source is not None,
                 "A proposed external source artifact must be provided in the inputs.", reason=_COLUMNS)
        generic = ref.parameters.generic if ref.parameters else None
        columns = [*ref.join_keys, *(ref.right_on or [])]
        clocks = (ref.effective_at_column, ref.published_at_column)
        if generic is not None:
            columns.extend(generic.join_key_columns or [])
            columns.extend(generic.feature_columns or [])
            clocks += (generic.effective_at_column, generic.published_at_column)
        columns.extend(clock for clock in clocks if clock is not None)
        if source is None and ref.status != "joined":
            _require(all(_text(column) for column in columns),
                     "Planned external columns must have names.", reason=_EXTERNAL)
        else:
            _require_columns(sources, source, columns, reason=_EXTERNAL)
        if ref.status != "joined":
            continue
        _require(ref.source_artifact_id in input_ids and source is not None and source.status == "materialized"
                 and source.observed, "A joined external source needs a profiled input with a row count and SHA-256.",
                 reason=_EXTERNAL)
        _require(_text((source.approved or {}).get("license")) or _text(source.profile.get("license")),
                 "A joined external source requires recorded licensed use.", reason=_EXTERNAL)
        _require(all(_registered_publication(ref, source, instant) for instant in decision_times or [None]),
                 "A joined external source requires independently grounded publication timing.", reason=_EXTERNAL)
        _require(_joined_to_first_party(ref, source, bindings, external_sources, payload.relationships),
                 "A joined external source needs matching keys on a validated first-party relationship.",
                 reason=_EXTERNAL)

    # Accepted or profiled candidates may describe keys, clocks and metadata while the join is unverified.
    for entity, source in bindings.values():
        if source is not None and (source.external or (source.artifact_id, source.table_id) in external_sources):
            _require((source.artifact_id, source.table_id) in joined_sources
                     or all(p.role != "input" for p in entity.properties or []),
                     "Decision inputs cannot use an external source that has not been joined.", reason=_EXTERNAL)

    _check_agreement(action, payload, agreements, bindings, [
        (ref, _reference_aliases(ref, external[ref.reference_id])) for ref in refs
    ], sources=sources, joined_sources=joined_sources)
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
    _unique(actions, "action_id", reason=_ACTION)
    _unique(gaps, "gap_id", reason=_GAP)
    for gap in gaps:
        _require(not (gap.deployment_only and gap.blocks_decisions),
                 "Deployment-only conditions cannot block historical research.", reason=_GAP, detail_code="gap_deployment")
        _require(set(gap.affected_entities) <= bindings.keys(), "A gap identifies an unknown entity.", reason=_GAP, detail_code="gap_entities")
        if gap.resolution == "service_operator":
            _require(gap.data_category is not None and _text(gap.required_source),
                     "An operator gap needs a category and a concrete data source.", reason=_GAP, detail_code="gap_operator")
            for fields in (gap.join_keys or [], gap.required_columns or []):
                _require(len(fields) == len(set(fields)) and all(_text(field) for field in fields),
                         "Operator data fields must be named and unique.", reason=_GAP, detail_code="gap_unique")
            _require(all(value is None or _text(value) for value in (
                gap.required_timestamp_column, gap.expected_cadence,
            )), "An operator gap timestamp column and cadence must be named if present.", reason=_GAP, detail_code="gap_empty")
            _require(gap.reference_id is None or gap.reference_id in references,
                     "An operator gap identifies an unknown external reference.", reason=_GAP, detail_code="gap_reference")
        else:
            _require(all(value is None for value in (
                gap.data_category, gap.join_keys, gap.required_columns, gap.required_timestamp_column,
                gap.expected_cadence, gap.reference_id,
            )), "Provisioning metadata needs an operator gap.", reason=_GAP, detail_code="gap_provisioning")
    for action in actions:
        _require(action.entity_name in bindings and _text(action.target_property), "An action needs a known target.",
                 reason=_ACTION)
        entity, source = bindings[action.entity_name]
        target_columns = {p.column for p in entity.properties or []} | set(entity.key_columns)
        if source is not None:
            target_columns.update(source.columns)
        _require(action.target_property in target_columns, "An action target is absent from its entity.",
                 reason=_ACTION)
        if _entity_status(entity, source) == "unavailable":
            _require(any(action.entity_name in g.affected_entities and action.action_id in g.blocks_decisions for g in gaps),
                     "An action on an unavailable entity needs a blocking gap.", reason=_ACTION)
