"""Project measured structure and verified metadata for consultation."""

import re
from datetime import date, datetime, time, timedelta
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .column_eligibility import LABEL_COLUMN, column_input_exclusion, source_metadata_columns


VERSION = "consultation-capabilities.v1"
DATA_KINDS = frozenset({"data_profile", "data_capability_summary", "file_descriptions"})
_CLOCKS = {"static", "known_in_advance", "at_event", "after_close", "after_outcome", "unknown"}
_RESOLUTION = {"event", "minute", "hour", "day", "week", "month", "unknown"}
_RESERVED = re.compile(
    r"(?:^|[^a-z0-9])(?:hold[ _-]?out|reserved|sealed|eval(?:uation)?|test|future|ground[ _-]?truth|labels?|targets?)"
    r"(?:$|[^a-z0-9])|보류|봉인|정답|평가용|미래", re.I,
)
_NAME = re.compile(r"[^\W\d][\w .()-]{0,127}\Z")
_COLUMN_APOSTROPHE = re.compile(r"(?<=[^\W\d_])['’](?=[^\W\d_])")
_COLUMN_ALTERNATIVES = re.compile(r"(?<=[^\W\d_])/(?=[^\W\d_]+ )")
_COLUMN_CAPTION_SEPARATOR = re.compile(r"(?<=[\w)]): (?=[^\W\d_])")
_SECRET = re.compile(r"(?:KGAT_|sk-(?:proj-|svcacct-)?|gh[pousr]_|AKIA)[\w-]{10,}|\d{7,}", re.I)

_DECISION_NOTES = [
    "열의 존재와 결정 전에 받은 값을 구분한다. 사건 시각, 최초 수신 시각, 정답 확정 시각을 대조한다.",
    "사전 공표 자료는 그때 공개됐던 판본을 확인한다. 이후 수정치와 사후 실측치는 과거 결정을 재현할 때 제외한다.",
    "공통 키의 단위, 시간대, 행 중복과 합산 가능성을 확인한 뒤 외부 자료를 연결하고 행동 단위를 정한다.",
]
_NUMERIC_TYPES = {"integer", "number", "integer[]", "number[]"}
_TEMPORAL_TYPES = {"date", "timestamp"}
_COLUMN_CARDINALITIES = {"unique", "mostly_unique", "repeated", "low", "constant"}
_GENERIC_SIGNALS = {
    "count": {"count", "cnt", "counts", "건수", "횟수"},
    "amount": {"amount", "quantity", "qty", "cost", "expense", "volume", "금액", "수량", "비용"},
    "rate": {"rate", "ratio", "pct", "percent", "percentage", "fraction", "proportion", "비율"},
    "indicator": set(),
    "numeric_measure": set(),
}
_CLOCK_FACTS_VERSION = "consultation-source-clock-facts.v1"
_PUBLICATION_KINDS = {"listed_modification_date", "press_release_date", "gazette_date"}
_TIME_WORDS = re.compile(r"(?<=[a-z])(?=[A-Z])|[\W_]+")
_ADMIN_DATES = {"published", "publication", "release", "received", "confirmed", "effective", "valid",
                "issue", "modified", "updated", "ingested", "processed", "loaded", "cutoff", "deadline"}
_DNS_HOST = re.compile(r"(?=.{1,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}\Z")


def _name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value) or _SECRET.search(value):
        raise ValueError("Invalid metadata identifier; provide column and table names only.")
    return value


def _column_name(value):
    # Column labels can contain an internal apostrophe, an alternatives slash,
    # or a section separator in a caption. Table identifiers remain strict.
    if not isinstance(value, str):
        return _name(value)
    normalized = _COLUMN_APOSTROPHE.sub(" ", value)
    # Permit measurement exponents and spelled-out units in a parenthesized caption.
    normalized = re.sub(
        r"\([\w .,^()-]*?\)",
        lambda match: re.sub(r"(?<=[^\W\d_])(?:\^(?=\d)|,(?= [^\W\d_]))", " ", match[0]),
        normalized,
    )
    if normalized.count("/") == 1 and "." not in normalized:
        normalized = _COLUMN_ALTERNATIVES.sub(" ", normalized)
    if normalized.count(":") == 1:
        normalized = _COLUMN_CAPTION_SEPARATOR.sub("  ", normalized)
    _name(normalized)
    if _SECRET.search(value):
        raise ValueError("Invalid metadata identifier; provide column and table names only.")
    return value


def check_metadata_scope(item, case_id, episode_id):
    for field, expected in (("case_id", case_id), ("episode_id", episode_id)):
        if expected is not None and field in item and item[field] != expected:
            raise PermissionError("Metadata belongs to another case or episode.")
    origin = item.get("artifact_scope")
    if isinstance(origin, str) and origin != "test_only" and reserved_identifier(origin):
        raise PermissionError("Reserved metadata is unavailable to consultation.")


def _reserved(item, fields):
    return any(reserved_identifier(str(item.get(key, ""))) for key in fields)


def reserved_identifier(value):
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    return bool(_RESERVED.search(words))


_SCOPE_KEYS = ("split", "splits", "partition", "data_scope", "scope", "kind", "purpose", "artifact_kind",
               "source_split", "dataset_split", "schema_version")


def _type(value, *, column_profiles=False):
    if not isinstance(value, str) or len(value) > 80:
        return "unknown"
    word = value.lower().strip().removeprefix("nullable ")
    if word.endswith("[]"):
        return _type(word[:-2], column_profiles=column_profiles) + "[]"
    if column_profiles and re.fullmatch(r"datetime64\[(?:s|ms|us|ns)(?:, [\w/+-]+)?\]", word):
        return "timestamp"
    if column_profiles and word in {"uuid", "uniqueidentifier"}:
        return "text"
    if column_profiles and re.fullmatch(r"(?:decimal|numeric)\(\d{1,3}(?:, ?\d{1,3})?\)", word):
        return "number"
    for canonical, pattern in (
        ("timestamp", r"(?:timestamp(?: without time ?zone| with time ?zone)?|datetime(?:64\[ns\])?)"),
        ("date", r"(?:date|month)"), ("integer", r"(?:u?int(?:8|16|32|64)?|integer|bigint|smallint)"),
        ("number", r"(?:float(?:32|64)?|double|number|numeric|decimal(?: gbp)?)"),
        ("boolean", r"(?:bool(?:ean)?|binary)"), ("text", r"(?:text|string|varchar|object|identifier|category)"),
    ):
        if re.fullmatch(pattern, word):
            return canonical
    return "unknown"


def _period(value, case_id, episode_id):
    if not isinstance(value, dict):
        return None
    check_metadata_scope(value, case_id, episode_id)
    if _reserved(value, _SCOPE_KEYS):
        return None
    try:
        start, end = (date.fromisoformat(value[key]) for key in ("start", "end"))
    except (KeyError, TypeError, ValueError):
        return None
    if start > end:
        raise ValueError("Reversed observation period.")
    return {"start": start.isoformat(), "end": end.isoformat()}


def _column_list(raw):
    if isinstance(raw, dict):
        return [dict(meta, name=name) if isinstance(meta, dict) else {"name": name, "data_type": meta}
                for name, meta in raw.items()]
    if not isinstance(raw, list):
        raise ValueError("Provide structural column metadata, not source rows.")
    return [{"name": col} if isinstance(col, str) else col for col in raw]


def _source_clocks(profile, selected, case_id, episode_id, *, match_scope=False):
    clocks = {}
    for entity in profile.get("entities", []):
        if _reserved(entity, (*_SCOPE_KEYS, "entity_id")):
            continue
        for prop in entity.get("properties", []):
            if match_scope and _reserved(prop, _SCOPE_KEYS):
                continue
            for source in prop.get("sources", []):
                if match_scope and _reserved(source, (*_SCOPE_KEYS, "asset", "path", "filename", "table_id")):
                    continue
                key = (source.get("table_id"), source.get("column"))
                # A lag or a derived calendar feature cannot certify its input's clock.
                if key[0] in selected and key[1] == prop.get("name") and prop.get("availability") in _CLOCKS:
                    for record in (entity, prop, source):
                        check_metadata_scope(record, case_id, episode_id)
                    clocks.setdefault(key, set()).add(prop["availability"])
    return {key: next(iter(values)) for key, values in clocks.items() if len(values) == 1}


def _fraction(value):
    return value if type(value) in {int, float} and 0 <= value <= 1 else None


def _cadence(seconds):
    if type(seconds) not in {int, float} or not 0 < seconds <= 315_360_000:
        return None
    for threshold, resolution in ((2_419_200, "month"), (604_800, "week"), (86_400, "day"),
                                  (3_600, "hour"), (60, "minute")):
        if seconds >= threshold:
            return resolution
    return "event"


def _column_profile(raw, rows, data_type, missing_rate, case_id, episode_id):
    """Reduce development statistics to safe evidence without values or exact counts."""
    metadata = raw.get("column_profile", raw)
    if not isinstance(metadata, dict) or _reserved(metadata, _SCOPE_KEYS):
        return {}
    check_metadata_scope(metadata, case_id, episode_id)
    result = {}
    ratio = _fraction(metadata.get("cardinality_ratio", metadata.get("unique_ratio")))
    distinct = metadata.get("distinct_count", metadata.get("n_unique"))
    if ratio is None and type(rows) is int and rows > 1 and type(distinct) is int and 1 <= distinct <= rows:
        ratio = distinct / rows
    cardinality = metadata.get("cardinality")
    if isinstance(cardinality, str) and cardinality in _COLUMN_CARDINALITIES:
        result["cardinality"] = cardinality
    if ratio is not None:
        if (type(distinct) is int and distinct == 1) or ratio == 0:
            result["cardinality"] = "constant"
        elif ratio == 1:
            result["cardinality"] = "unique"
        elif ratio >= .95:
            result["cardinality"] = "mostly_unique"
        elif ratio <= .2:
            result["cardinality"] = "low"
        else:
            result["cardinality"] = "repeated"
    unique = metadata.get("is_unique")
    if unique is True and result.get("cardinality") in {None, "unique"}:
        result["cardinality"] = "unique"
    if result.get("cardinality") == "unique" and (unique is False or missing_rate not in (None, 0)):
        result["cardinality"] = "mostly_unique"

    dtype = raw.get("data_type", raw.get("type", raw.get("dtype")))
    if metadata.get("identifier_like") is True or (
        isinstance(dtype, str) and dtype.strip().casefold() in {"identifier", "uuid", "uniqueidentifier"}
    ):
        result["identifier_like"] = True
    monotonic = metadata.get("monotonic", metadata.get("is_monotonic"))
    if type(monotonic) is not bool:
        directions = [metadata.get(f"is_monotonic_{direction}") for direction in ("increasing", "decreasing")]
        monotonic = any(value is True for value in directions) if any(type(v) is bool for v in directions) else None
    if type(monotonic) is bool:
        result["monotonic"] = monotonic
    parse_ratio = _fraction(metadata.get("date_parse_ratio"))
    if metadata.get("date_like") is True or (parse_ratio is not None and parse_ratio >= .95):
        result["date_like"] = True
    if data_type in _TEMPORAL_TYPES or result.get("date_like"):
        cadence = metadata.get("time_resolution")
        if not isinstance(cadence, str) or cadence not in _RESOLUTION - {"unknown"}:
            cadence = _cadence(metadata.get("median_step_seconds"))
        if cadence:
            result["time_resolution"] = cadence
    if data_type in _NUMERIC_TYPES:
        for field in ("integer_like", "nonnegative", "binary"):
            value = metadata.get(field)
            if type(value) is bool:
                result[field] = value
    return result


def _words(name):
    return tuple(term.casefold() for term in _TIME_WORDS.split(name) if term)


def _identifier(column, parts):
    return (column.get("column_profile", {}).get("identifier_like") is True
            or parts[-1:] in {("id",), ("identifier",), ("key",), ("code",), ("uuid",)}
            or parts[-2:] in {("record", "number"), ("reference", "number"), ("serial", "number")})


def _inferred_date(column, parts):
    profile = column.get("column_profile", {})
    return (_ADMIN_DATES.isdisjoint(parts) and {"available", "availability"}.isdisjoint(parts)
            and not _identifier(column, parts)
            and (column["data_type"] in _TEMPORAL_TYPES
                 or profile.get("date_like", False) and (
                     bool(profile.get("monotonic") or profile.get("time_resolution"))
                     or parts[-1:] in {("date",), ("day",), ("time",), ("dt",)}
                 )))


def _generic_signal(column, parts):
    data_type = column["data_type"]
    profile = column.get("column_profile", {})
    if _identifier(column, parts) or _inferred_date(column, parts):
        return None
    if data_type in {"boolean", "boolean[]"}:
        return "indicator"
    if data_type not in _NUMERIC_TYPES:
        return None
    suffix = parts[-1] if parts else ""
    if suffix in _GENERIC_SIGNALS["rate"] or "per" in parts:
        return "rate"
    if suffix in _GENERIC_SIGNALS["amount"]:
        return "amount"
    count_named = suffix in _GENERIC_SIGNALS["count"] or parts[:2] == ("number", "of")
    if count_named and profile.get("integer_like") is not False and profile.get("nonnegative") is not False:
        return "count"
    if profile.get("binary"):
        return "indicator"
    if profile.get("cardinality") in _COLUMN_CARDINALITIES - {"constant"} and not (
        profile.get("cardinality") == "unique" and profile.get("monotonic")
        and (data_type == "integer" or profile.get("integer_like"))
    ):
        return "numeric_measure"
    return None


def _safe_columns(table, table_id, clocks, case_id, episode_id, *, column_profiles=False, input_eligibility=False):
    columns = []
    metadata_columns = source_metadata_columns(table) if input_eligibility else ()
    for raw in _column_list(table.get("columns", [])):
        if not isinstance(raw, dict):
            raise ValueError("Invalid structural column metadata.")
        check_metadata_scope(raw, case_id, episode_id)
        name = raw.get("name", "")
        if not isinstance(name, str):
            raise ValueError("Column metadata needs a physical name.")
        # A development label's existence helps diagnose feasibility. Its
        # values and missingness are not inputs. Still exclude reserved shards.
        is_label = bool(LABEL_COLUMN.search(name))
        non_label_name = LABEL_COLUMN.sub("_", name)
        if _reserved(raw, _SCOPE_KEYS) or reserved_identifier(non_label_name):
            continue
        name = _column_name(name)
        clock = "after_outcome" if is_label else raw.get("availability", clocks.get((table_id, name), "unknown"))
        if input_eligibility and isinstance(raw.get("role"), str) and raw["role"].strip().casefold() == "outcome":
            clock = "after_outcome"
        rate = None if clock == "after_outcome" else raw.get("missing_rate", raw.get("null_rate"))
        if rate is not None and (type(rate) not in {int, float} or not 0 <= rate <= 1):
            raise ValueError("Missing rates must be fractions between zero and one.")
        nullable = None if clock == "after_outcome" else raw.get("nullable")
        data_type = _type(raw.get("data_type", raw.get("type", raw.get("dtype"))), column_profiles=column_profiles)
        column = {"name": name, "data_type": data_type, "nullable": nullable if type(nullable) is bool else None,
                  "missing_rate": rate, "availability": clock if isinstance(clock, str) and clock in _CLOCKS else "unknown"}
        if column_profiles and not is_label and clock != "after_outcome" and rate != 1:
            profile = _column_profile(raw, table.get("rows"), data_type, rate, case_id, episode_id)
            if profile:
                column["column_profile"] = profile
        if input_eligibility and (exclusion := column_input_exclusion(name, raw, metadata_columns=metadata_columns)):
            # Keep the structural restriction across projections without forwarding free-form source notes.
            if exclusion != "after_outcome":
                column["input_exclusion"] = exclusion
        columns.append(column)
    if len({col["name"] for col in columns}) != len(columns):
        raise ValueError("Duplicate source column.")
    return columns


def structural_evidence(content):
    """Project measured structure and verified roles without assigning an industry."""
    signals, keys = {}, []
    missing = {}
    available = set()
    roles = {(entry["table_id"], entry["column"]): entry["role"]
             for entry in content.get("publisher_column_roles", ())}
    for table in content["tables"]:
        if table["source_status"] != "profiled":
            continue
        table_id = table["table_id"]
        for col in table["columns"]:
            name = col["name"]
            if col["availability"] == "after_outcome":
                continue
            if col.get("missing_rate") == 1:
                missing.setdefault(name, []).append(dict(table_id=table_id, column=name))
                continue
            available.add(name)
            parts = _words(name)
            role = roles.get((table_id, name))
            if not role and _inferred_date(col, parts):
                role = "date"
            if not role and _identifier(col, parts):
                role = "record_key" if col.get("column_profile", {}).get("cardinality") == "unique" else "entity"
            if role and role != "measure":
                keys.append(dict(table_id=table_id, dimension=role, columns=[name]))
                continue
            kind = role or _generic_signal(col, parts)
            if kind:
                signals.setdefault(kind, dict(status="observed_column", columns=[]))["columns"].append(
                    dict(table_id=table_id, column=name))
    for name, refs in missing.items():
        if name not in available:
            signals.setdefault(name, dict(status="all_missing", columns=refs))
    content.update(signals=signals, joinable_keys=keys)
    for field in ("decision_opportunities", "enrichment_opportunities", "supported_grains"):
        content.pop(field, None)


def _source_proof(entry, allowed_kinds):
    """The caller verifies source bytes out of band. Project only their identity."""
    host, sha = entry.get("official_host"), entry.get("evidence_sha256")
    if not isinstance(host, str) or not _DNS_HOST.fullmatch(host):
        return None
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
        return None
    source = entry.get("source_url")
    if not isinstance(source, str):
        return None
    try:
        url = urlsplit(source)
        if url.scheme != "https" or url.hostname != host or url.netloc != host:
            return None
    except ValueError:
        return None
    evidence_kind = entry.get("evidence_kind")
    if not isinstance(evidence_kind, str) or evidence_kind not in allowed_kinds:
        return None
    return {"official_host": host, "evidence_sha256": sha, "evidence_kind": evidence_kind}


def _public_source_facts(metadata, tables, case_id, episode_id):
    """Rebuild dates and column roles from the independently verified case sidecar."""
    if not metadata or metadata.get("schema_version") != _CLOCK_FACTS_VERSION:
        return [], []
    if not case_id or metadata.get("case_id") != case_id:
        raise PermissionError("Publisher evidence must be bound to the selected case.")
    columns = {t["table_id"]: {c["name"] for c in t["columns"]} for t in tables
               if t["source_status"] in {"profiled", "documented"}}

    def eligible(field):
        entries = metadata.get(field, [])
        if not isinstance(entries, list):
            raise ValueError("Publisher evidence must be a list of structural records.")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Invalid publisher evidence record.")
            check_metadata_scope(entry, case_id, episode_id)
            if _reserved(entry, (*_SCOPE_KEYS, "evidence_file", "table_id")):
                continue
            if isinstance(entry.get("table_id"), str) and entry["table_id"] in columns:
                yield entry

    roles = []
    for entry in eligible("column_roles"):
        role, table, name = entry.get("role"), entry["table_id"], entry.get("column")
        if not isinstance(role, str) or role not in {"date", "region", "category", "site", "item", "measure"}:
            continue
        if not isinstance(name, str) or name not in columns[table] or reserved_identifier(name):
            continue
        proof = _source_proof(entry, {"source_dictionary_transcription", "publisher_file"})
        if proof:
            roles.append({"table_id": table, "column": name, "role": role, **proof})
    # A source dictionary that assigns conflicting meanings cannot certify a key.
    meanings = {}
    for entry in roles:
        meanings.setdefault((entry["table_id"], entry["column"]), set()).add(entry["role"])
    roles = [r for r in roles if len(meanings[(r["table_id"], r["column"])]) == 1]

    try:
        zone = ZoneInfo(metadata["timezone"])
    except (KeyError, TypeError, ValueError, ZoneInfoNotFoundError):
        zone = None
    windows = []
    for entry in eligible("facts"):
        kind = entry.get("publication_kind")
        if not isinstance(kind, str) or kind not in _PUBLICATION_KINDS:
            continue
        proof = _source_proof(entry, {"publisher_file", "source_listing_transcription"})
        if not proof:
            continue
        try:
            start, end, published = (date.fromisoformat(entry[key]) for key in
                                     ("valid_from", "valid_through", "published_on"))
        except (KeyError, TypeError, ValueError):
            continue
        if start > end:
            continue
        conservative = None
        if zone is not None and published < date.max:
            next_midnight = datetime.combine(published + timedelta(days=1), time.min, tzinfo=zone).isoformat()
            if entry.get("conservative_usable_at") == next_midnight:
                conservative = next_midnight
        relation = "before_period" if published < start else "after_period" if published > end else "within_period"
        windows.append({"table_id": entry["table_id"], "valid_from": start.isoformat(), "valid_through": end.isoformat(),
                        "published_on": published.isoformat(), "publication_kind": kind, "precision": "day",
                        "publication_relation": relation, "conservative_usable_at": conservative,
                        "timezone": zone.key if zone else None, "operational_received_at": None, **proof})
    return windows, roles


def _published_period(metadata, table, case_id, episode_id):
    """Bind the date envelope to the selected file hash (and worksheet, if any)."""
    expected = table.get("sha256")
    if not expected or not metadata:
        return None
    entry = metadata.get("files", {}).get(table.get("asset"), {})
    if entry.get("sha256") == expected:
        return _period(entry, case_id, episode_id)
    if metadata.get("source_sha256") == expected:
        for sheet in metadata.get("source_sheets", []):
            if sheet.get("name") == table.get("table"):
                return _period({**sheet, "start": sheet.get("first_date"), "end": sheet.get("last_date")},
                               case_id, episode_id)
    return None


def _source_status(table, external, descriptions_only):
    status = table.get("source_status", table.get("status", "documented" if descriptions_only else "profiled"))
    if status == "unavailable":
        return status
    if table.get("kind") == "documentation":
        return "documented"
    if table.get("external_reference_id") and external.get(table["external_reference_id"]) != "joined":
        return "unlinked"
    if table.get("rows") == 0:
        return "empty"
    return status if status in ("profiled", "documented", "empty", "unlinked") else "documented"


def build_data_capability_summary(profile: dict, *, table_ids=None, case_id=None, episode_id=None,
                                  source_metadata=None, descriptions_only=False, legacy=False,
                                  opportunity_metadata=True, column_profile_metadata=True, structural_only=True) -> dict:
    """Accept a Model Lab profile, ontology inventory or structured file descriptions.

    Read only schema metadata. Unknown rates/clocks stay unknown. Project an
    already built summary again at the broker boundary; never trust its claims.
    New publication dates and semantic roles need the same independently
    verified source_metadata on each projection. Optional column profile facts
    are reduced to structural categories and never include values or extrema.
    Legacy overrides new options.
    """
    if not isinstance(profile, dict):
        raise ValueError("Consultation expects a metadata object.")
    case_id = case_id or profile.get("case_id") or profile.get("service_id")
    episode_id = episode_id or profile.get("episode_id")
    check_metadata_scope(profile, case_id, episode_id)
    if "case_id" not in profile and "service_id" in profile and profile["service_id"] != case_id:
        raise PermissionError("Service inventory is not bound to this case.")
    if _reserved(profile, _SCOPE_KEYS):
        raise PermissionError("Reserved metadata is unavailable to consultation.")
    tables = profile.get("tables", profile.get("inventory", profile.get("files")))
    if tables is None:
        tables = [profile] if "columns" in profile else []
    if not isinstance(tables, list):
        raise ValueError("Provide a list of table or file descriptors.")
    selected = {}
    requested = None if table_ids is None else set(table_ids)
    for table in tables:
        if not isinstance(table, dict):
            raise ValueError("Provide structured file descriptions.")
        if _reserved(table, (*_SCOPE_KEYS, "table_id", "table", "asset", "file_id", "filename", "name")):
            continue
        table_id = table.get("table_id") or table.get("file_id") or table.get("filename") or table.get("name") or "source"
        if requested is not None and table_id not in requested:
            continue
        table_id = _name(table_id)
        check_metadata_scope(table, case_id, episode_id)
        if table_id in selected:
            raise ValueError("Duplicate source table.")
        selected[table_id] = table
    if requested is not None and requested != selected.keys():
        raise ValueError("Requested source table is missing or reserved.")
    if source_metadata is not None:
        check_metadata_scope(source_metadata, case_id, episode_id)
        if _reserved(source_metadata, _SCOPE_KEYS):
            raise PermissionError("Reserved metadata is unavailable to consultation.")
    extended = bool(opportunity_metadata and not legacy)
    column_profiles = bool(extended and column_profile_metadata)
    clocks = _source_clocks(profile, selected, case_id, episode_id, match_scope=extended)
    external = {}
    for ref in profile.get("external_references", []):
        check_metadata_scope(ref, case_id, episode_id)
        external[ref.get("reference_id")] = ref.get("status")
    safe_tables = []
    for table_id, table in selected.items():
        grain = table.get("grain", "")
        resolution = table.get("time_resolution", table.get("granularity"))
        if resolution is None and legacy:
            from . import _capabilities_v1

            resolution = _capabilities_v1.resolution(grain)
        elif resolution is None and isinstance(grain, str):
            units = {"hour": r"\bhour(?:ly)?\b|시간별", "day": r"\b(?:daily|day|date)\b|영업일|일별|하루",
                     "week": r"\bweek(?:ly)?\b|주별|주간", "month": r"\bmonth(?:ly)?\b|월별|월간",
                     "event": r"\bevent\b|이벤트|건별|관측 행"}
            resolution = next((unit for unit, pattern in units.items() if re.search(pattern, grain, re.I)), None)
        if isinstance(resolution, str):
            resolution = {"hourly": "hour", "daily": "day", "weekly": "week", "monthly": "month",
                          "per_event": "event"}.get(resolution, resolution)
        period = _period(table.get("observation_period"), case_id, episode_id)
        if period is None:
            period = _published_period(source_metadata, table, case_id, episode_id)
        status = _source_status(table, external, descriptions_only)
        if descriptions_only and extended and status == "profiled":
            status = "documented"
        columns = _safe_columns(table, table_id, clocks, case_id, episode_id,
                                column_profiles=column_profiles and status == "profiled", input_eligibility=column_profiles)
        if column_profiles and resolution is None:
            cadences = {col.get("column_profile", {}).get("time_resolution") for col in columns
                        if _inferred_date(col, _words(col["name"]))} - {None}
            if len(cadences) == 1:
                resolution = cadences.pop()
        safe_tables.append({
            "table_id": table_id, "columns": columns,
            "source_status": status,
            "observation_period": period,
            "time_resolution": resolution if isinstance(resolution, str) and resolution in _RESOLUTION else "unknown",
        })
    result = {"schema_version": VERSION, "tables": safe_tables,
              "as_of_cautions": list(_DECISION_NOTES)}
    verified_roles = []
    if extended:
        windows, verified_roles = _public_source_facts(source_metadata, safe_tables, case_id, episode_id)
        result["publication_windows"] = windows
        result["publisher_column_roles"] = verified_roles
    if structural_only and not legacy:
        structural_evidence(result)
    else:
        from . import _capabilities_v1

        _capabilities_v1.add_context(result, legacy=legacy, extended=extended, verified_roles=verified_roles,
                                     column_profiles=column_profiles)
    if any(item.get("artifact_scope") == "test_only" for item in (profile, source_metadata or {}, *selected.values())):
        result["artifact_scope"] = "test_only"
    elif profile.get("artifact_scope") == "service":
        result["artifact_scope"] = "service"
    if profile.get("schema_version") == "model-lab-development-profile.v1":
        dev = {"start": profile.get("first_origin"), "end": profile.get("last_origin")}
    else:
        dev = profile.get("development_origin_period")
    if (period := _period(dev, case_id, episode_id)) is not None:
        result["development_origin_period"] = period
    if case_id is not None:
        result["case_id"] = case_id
    if episode_id is not None:
        result["episode_id"] = episode_id
    return result
