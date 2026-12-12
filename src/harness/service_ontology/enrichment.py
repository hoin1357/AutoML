"""Run public data acquisition before modeling, then join only verified local receipts."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal
from unicodedata import normalize
from urllib.parse import parse_qsl, urlencode, urlsplit

from pydantic import Field, model_validator

from harness.contracts.common import Contract, SHA256, Text, Timestamp, canonical_sha256, parse_timestamp
from harness.model_lab.rows import MAX_BYTES, ROW_ID

from ._public_connectors import CONNECTORS, EnrichmentInputs, HTTPFetcher, PublicFetchError, connector_spec, fetch_https
from ._public_http import PublicHTTPError, check_public_url, fetch_pinned_https
from .catalog import ExternalReference, GenericPublicParameters, PublicParameters, ServiceGap, ServiceOntology
from .operator_requests import build_operator_requests, write_operator_requests

if TYPE_CHECKING:
    import pandas as pd

    from harness.model_lab.data_access import AsOfSource, AsOfView


class ApprovedLocalTable(Contract):
    """Operator-supplied scope for one local CSV snapshot."""

    table_id: Text
    path: Text
    expected_sha256: SHA256
    left_on: list[Text] = Field(min_length=1)
    right_on: list[Text] = Field(min_length=1)
    left_effective_day_col: Text
    right_effective_day_col: Text
    published_at_col: Text | None = None
    received_at_col: Text | None = None
    columns: list[Text] = Field(min_length=1)
    text_columns: list[Text] = Field(default_factory=list)
    timezone: Text = "UTC"
    source_identifiers: list[Text] = Field(default_factory=list)
    base_entity: Text | None = None

    @model_validator(mode="after")
    def validate_binding(self):
        path = Path(self.path)
        if (not ROW_ID.fullmatch(self.table_id) or path.suffix.casefold() != ".csv" or "://" in self.path
                or self.path.startswith(("\\\\", "//"))):
            raise ValueError("An approved source requires a valid table identifier and a local CSV path.")
        if len(self.left_on) != len(self.right_on) or any(
            len({name.casefold() for name in names}) != len(names)
            for names in (self.left_on, self.right_on, self.columns)
        ):
            raise ValueError("An approved source requires distinct paired join keys and a unique column allowlist.")
        if self.published_at_col is None and self.received_at_col is None:
            raise ValueError("An approved source requires a publication or receipt timestamp column.")
        if (self.published_at_col is not None and self.received_at_col is not None
                and self.published_at_col.casefold() == self.received_at_col.casefold()):
            raise ValueError("An approved source requires distinct publication and receipt timestamp columns.")
        if len(set(self.text_columns)) != len(self.text_columns) or set(self.text_columns) - set(self.columns):
            raise ValueError("Approved source text columns must be unique and included in the column allowlist.")
        if any(not column.strip() or not column.isprintable() for column in (
            *self.left_on, *self.right_on, *self.columns, self.left_effective_day_col,
            self.right_effective_day_col, self.published_at_col, self.received_at_col,
        ) if column is not None):
            raise ValueError("Approved source columns require nonempty printable names.")
        return self


class _ResponseReceipt(Contract):
    url: Text
    sha256: SHA256
    request_sha256: SHA256 | None = None


class _Provenance(Contract):
    url: Text
    fetched_at_utc: Timestamp
    sha256: SHA256
    license: Text
    row_count: int = Field(gt=0)
    published_at_col: Text
    join_key_cols: list[Text]
    availability_basis: Literal["known_in_advance", "after_close"]
    publication_evidence: Text
    responses: list[_ResponseReceipt] = Field(min_length=1)


_SERVICE_DATE_ALIASES = (
    "service_date", "event_date", "business_date", "order_date", "trip_date", "visit_date", "operating_date",
)
_DATE_ALIASES = {
    "calendar_date": (
        *_SERVICE_DATE_ALIASES, "calendar_date", "target_date", "forecast_target_date", "date", "day", "target_on",
    ),
    "forecast_target_date": (
        *_SERVICE_DATE_ALIASES, "forecast_target_date", "target_date", "calendar_date", "date", "day", "target_on",
    ),
    "observation_date": (*_SERVICE_DATE_ALIASES, "observation_date", "date", "calendar_date", "day", "target_on"),
}
_PUBLIC_RIGHT_DATE_ALIASES = {
    "date", "day", "calendar_date", "forecast_date", "service_date", "event_date", "target_date", "observation_date",
}
_ORIGIN_ALIASES = ("origin", "origin_at", "origin_time", "decision_at", "decision_time", "as_of", "timestamp")
_CONSTANT_KEYS = {"country_code", "series_id"}
_SAFE_ASSET = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])\Z", re.I)
_MAX_PROVENANCE_BYTES = 8_000_000
_NON_PUBLIC_ACCESS = {
    "external_api_credentials": "credentials", "internal_snapshot": "internal", "realtime_stream": "stream",
}


def _asset_stem(reference_id: str) -> str:
    if _SAFE_ASSET.fullmatch(reference_id) and not _DEVICE.fullmatch(reference_id):
        return reference_id
    return "public-" + canonical_sha256(reference_id)[:32]


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_digest(path: Path, limit: int) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        size = 0
        for part in iter(lambda: stream.read(65_536), b""):
            size += len(part)
            if size > limit:
                raise ValueError(f"Public artifact {path.name} exceeds its byte limit.")
            digest.update(part)
    return digest.hexdigest()


def _json_bytes(item: Contract) -> bytes:
    return (item.model_dump_json(indent=2) + "\n").encode("utf-8")


def _rejection_names(value):
    if value is None:
        return set()
    if not isinstance(value, Mapping):
        names = _rejection_names(value.decision.handoff)
        for table_id, table in value.register.physical_sources.items():
            if table_id in names and table.source_url:
                names.add(table.source_url)
        return names
    names = set()
    for key in ("rejected_external_tables", "rejected_sources", "rejected_terms"):
        if (entries := value.get(key)) is None:
            continue
        if not isinstance(entries, (list, tuple)) or any(not isinstance(item, str) or not item.strip() for item in entries):
            raise ValueError(f"{key} must list nonempty source identifiers.")
        names.update(entries)
    for key in ("design_agreement", "decision", "handoff", "payload", "decision_terms", "terms"):
        if isinstance(nested := value.get(key), Mapping):
            names.update(_rejection_names(nested))
    return names


def _denied_names(ontology, design_agreement, rejected_sources, rejected_external_tables):
    return set(ontology.rejected_sources) | _rejection_names(design_agreement) | _rejection_names({
        "rejected_sources": rejected_sources, "rejected_external_tables": rejected_external_tables,
    })


def _alias(value: str) -> str:
    normalized = normalize("NFKC", value).strip().rstrip("/").casefold()
    if "://" in normalized:
        base, separator, query = normalized.partition("?")
        return base if not separator else f"{base}?{urlencode(sorted(parse_qsl(query, keep_blank_values=True)))}"
    return re.sub(r"[\W_]+", "", normalized)


def _source_aliases(reference, spec, parameters):
    try:
        hostname = urlsplit(reference.url).hostname
    except ValueError:
        hostname = None
    provider_aliases = ()
    if reference.connector == "weather_forecast" and parameters.weather_provider == "gfs_archive":
        provider_aliases = ("Dynamical", "dynamical.org", "api.dynamical.org", "noaa-gfs-forecast")
    return {_alias(name) for name in (
        reference.reference_id, _asset_stem(reference.reference_id), reference.name, reference.url,
        hostname, reference.connector, parameters.macro_series, *reference.source_identifiers,
        *(spec.source_aliases if spec else ()), *provider_aliases,
    ) if name}


def _denied_url(url: str, denied) -> bool:
    canonical = _alias(url)
    if canonical in denied or canonical.partition("?")[0] in denied:
        return True
    try:
        hostname = urlsplit(url).hostname
    except ValueError:
        return False
    if hostname is None:
        return False
    labels = hostname.split(".")
    return any(
        _alias(host) in denied or _alias(f"https://{host}") in denied
        for index in range(max(1, len(labels) - 1)) if (host := ".".join(labels[index:]))
    )


def _reject_named_sources(names, denied):
    if any(_denied_url(name, denied) for name in names if name):
        raise _RejectedSource("Customer explicitly rejected this source.")


def _reference_rejected(ontology, reference, spec, params, denied):
    aliases = _source_aliases(reference, spec, params)
    for table in ontology.inventory:
        if table.external_reference_id == reference.reference_id:
            aliases.update(_alias(name) for name in (table.table_id, table.asset, table.sha256) if name)
            if table.source_url and _denied_url(table.source_url, denied):
                return True
    catalog_url = params.generic.catalog_url if params.generic else None
    return bool(aliases & denied) or any(
        _denied_url(url, denied) for url in (reference.url, catalog_url) if url
    )


class _RejectedSource(PublicFetchError):
    pass


def _guarded_fetch(fetcher, denied, *, approved_urls=None):
    def fetch(url, **kwargs):
        _reject_named_sources((url,), denied)
        if approved_urls is not None and url not in approved_urls:
            raise PublicFetchError("The initial consultation did not authorize this public URL.")
        try:
            check_public_url(url)
        except PublicHTTPError as error:
            raise PublicFetchError(str(error), data_category=error.data_category) from error
        return fetcher(url, **kwargs)

    return fetch


def _blocked_by_customer(reference):
    return reference.model_copy(update={
        "status": "blocked", "join_or_blocker": "Customer explicitly rejected this source.",
        "relationship_ids": [], "provenance_sha256": None,
    })


def _parameters(reference: ExternalReference, defaults: PublicParameters) -> PublicParameters:
    configured = reference.parameters.model_dump(exclude_none=True) if reference.parameters else {}
    return PublicParameters.model_validate({**defaults.model_dump(exclude_none=True), **configured})


def _inputs(parameters: PublicParameters) -> EnrichmentInputs:
    fields = parameters.model_dump(exclude_none=True, include=set(EnrichmentInputs.__dataclass_fields__))
    for key in ("date_start", "date_end"):
        if key in fields:
            fields[key] = date.fromisoformat(fields[key])
    return EnrichmentInputs(**fields)


def _candidate_refs(ontology, defaults):
    refs = list(ontology.external_references)
    requested = {
        "public_holidays": defaults.country is not None,
        "weather_forecast": defaults.latitude is not None or defaults.longitude is not None,
        "macro_indicator": defaults.macro_series is not None,
    }
    for connector, requested_by_options in requested.items():
        if not requested_by_options or any(connector in (ref.connector, ref.reference_id) for ref in refs):
            continue
        refs.append(ExternalReference(
            reference_id=connector, connector=connector, name=connector,
            url=f"urn:harness:public:{connector}", status="candidate",
            rationale="Public data requested for ontology enrichment.",
            join_or_blocker="Publication and join keys require verification.",
        ))
    return refs


def _check_left_key_availability(entity, keys):
    for prop in entity.properties:
        if prop.name in keys and prop.availability == "after_outcome":
            raise PublicFetchError(f"Left join key {entity.entity_id}.{prop.name} is available only after_outcome.")


def _check_public_join_keys(entity, pairs, *, connector):
    _check_left_key_availability(entity, {left for left, _ in pairs})
    date_keys = {"calendar_date", "forecast_target_date"}
    if connector == "macro_indicator":
        date_keys.add("observation_date")
    for left, right in pairs:
        if left != "target_on" or right not in date_keys:
            continue
        if any(
            prop.name in _DATE_ALIASES[right] and prop.name != left and prop.availability != "after_outcome"
            for prop in entity.properties
        ):
            raise PublicFetchError(
                f"Left join key {entity.entity_id}.target_on cannot bind {right} when the entity has a service date."
            )


def _join_binding(ontology, reference, spec):
    tables = {table.table_id for table in ontology.inventory if table.external_reference_id is None}
    lineage = ontology._check_lineage(
        {(table.table_id, col.name) for table in ontology.inventory for col in table.columns},
        {(entity.entity_id, p.name): p for entity in ontology.entities for p in entity.properties},
    )
    right = tuple(reference.right_on)
    left = tuple(reference.left_on)
    if (reference.connector in {"public_holidays", "weather_forecast", "macro_indicator"}
            and len(right) == 1 and right[0] not in spec.join_key_cols
            and right[0].casefold() in _PUBLIC_RIGHT_DATE_ALIASES):
        right = (spec.effective_at_col,)
    if (len(left) != len(right) or len(set(left)) != len(left) or len(set(right)) != len(right)
            or set(right) - set(spec.join_key_cols)):
        raise PublicFetchError("The source needs distinct, paired join keys from the connector schema.")
    required = set(spec.join_key_cols) - _CONSTANT_KEYS
    if right and not required.issubset(right):
        raise PublicFetchError("The join omits required target keys from the connector schema.")

    date_aliases = _DATE_ALIASES
    if reference.connector == "generic_public_table":
        date_aliases = {**date_aliases, spec.effective_at_col: tuple(dict.fromkeys((
            spec.effective_at_col, "decision_day", *_DATE_ALIASES["calendar_date"],
        )))}
    matches = []
    unavailable_date = None
    for entity in ontology.entities:
        if entity.status != "materialized" or reference.base_entity not in (None, entity.entity_id):
            continue
        props = {p.name for p in entity.properties if any(
            table in tables for table, _ in lineage[(entity.entity_id, p.name)]
        )}
        if not props:
            continue
        if left:
            if set(left) <= props:
                # The calendar is scoped to one country. When the base supplies
                # country_code, include it even if the proposal only mapped dates.
                extra = tuple(key for key in spec.join_key_cols if key in _CONSTANT_KEYS & props
                              and key not in left and key not in right)
                matches.append((entity.entity_id, (*left, *extra), (*right, *extra), left[0]))
            continue
        if any(key not in date_aliases and key not in props for key in required):
            continue
        eligible_dates = {p.name for p in entity.properties if p.name in props and p.availability != "after_outcome"}
        pairs = []
        for key in spec.join_key_cols:
            if key in date_aliases:
                candidates = [name for name in date_aliases[key] if name in eligible_dates]
                # Legacy inputs may use target_on as their only service date.
                if len(candidates) > 1 and "target_on" in candidates:
                    candidates.remove("target_on")
                if not candidates and key in required:
                    if unavailable := next((name for name in date_aliases[key] if name in props), None):
                        unavailable_date = (entity, unavailable)
            else:
                candidates = [key] if key in props else []
            if len(candidates) > 1:
                raise PublicFetchError(f"Ambiguous left date key for {key}. Declare explicit left_on and right_on.")
            if candidates:
                pairs.append((candidates[0], key))
        if required - {key for _, key in pairs}:
            continue
        origin = next((name for name in _ORIGIN_ALIASES if name in props), None)
        if origin is None and not pairs:
            date_properties = [p.name for p in entity.properties if p.name in props and p.data_type.casefold() in {
                "date", "datetime", "timestamp", "datetime64[ns]", "datetime64[ns, utc]",
            }]
            origin = date_properties[0] if len(date_properties) == 1 else None
        if pairs or origin:
            matches.append((entity.entity_id, tuple(a for a, _ in pairs), tuple(b for _, b in pairs), origin))
    if not matches and unavailable_date:
        entity, key = unavailable_date
        _check_left_key_availability(entity, {key})
    if len(matches) != 1:
        raise PublicFetchError("No unique first-party join binding. Declare base_entity, left_on and right_on.")
    entity_id, left, right, temporal_left = matches[0]
    entity = next(entity for entity in ontology.entities if entity.entity_id == entity_id)
    pairs = list(zip(left, right, strict=True)) or [(temporal_left, spec.published_at_col)]
    _check_public_join_keys(entity, pairs, connector=reference.connector)
    return matches[0]


def _checked_csv(dataset, spec, keys):
    columns = list(dict.fromkeys((
        *spec.join_key_cols, spec.effective_at_col, spec.published_at_col, *spec.feature_cols, "availability_basis",
    )))
    if not dataset.rows or not dataset.sources:
        raise PublicFetchError("The public response contained no verifiable rows.")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    seen = set()
    for row in dataset.rows:
        try:
            release = row[spec.published_at_col]
            instant = parse_timestamp(release)
            fraction = re.search(r"\d{2}:\d{2}:\d{2}\.(\d{1,9})", release)
            submicrosecond = fraction[1].ljust(9, "0")[6:] if fraction else "000"
            if (set(row) != set(columns) or row["availability_basis"] != spec.availability_basis
                    or any(row[key] in (None, "") for key in keys)):
                raise ValueError("Invalid schema or keys")
            edition = (*[row[key] for key in keys], instant, submicrosecond)
        except (KeyError, TypeError, ValueError) as error:
            raise PublicFetchError("Public rows require the declared keys, a verified timezone-aware clock and availability basis.") from error
        if edition in seen:
            raise PublicFetchError("The public source has conflicting rows for a key and publication instant.")
        seen.add(edition)
        writer.writerow(row)
    return columns, stream.getvalue().encode("utf-8")


def _column_type(col, rows, spec):
    if col == spec.published_at_col:
        return "timestamp"
    if col == spec.effective_at_col:
        return "date"
    value = next((row[col] for row in rows if row[col] is not None), "")
    return {bool: "boolean", float: "number", int: "integer"}.get(type(value), "string")


def _materialize(reference, parameters, spec, binding, fetcher):
    entity, left, right, temporal_left = binding
    dataset = spec.fetch(_inputs(parameters), fetcher)
    columns, table_bytes = _checked_csv(dataset, spec, right)
    stem = _asset_stem(reference.reference_id)
    table_hash = _digest(table_bytes)
    clock = spec.published_at_col
    receipt = _Provenance(
        url=dataset.sources[0].url, fetched_at_utc=datetime.now(UTC).isoformat(), sha256=table_hash,
        license=dataset.license, row_count=len(dataset.rows), published_at_col=clock, join_key_cols=list(right),
        availability_basis=spec.availability_basis, publication_evidence=dataset.publication_evidence,
        responses=[_ResponseReceipt(url=source.url, sha256=source.sha256, request_sha256=source.request_sha256)
                   for source in dataset.sources],
    )
    receipt_bytes = _json_bytes(receipt)
    entity_id, link_id = f"{stem}-public-entity", f"{stem}-public-asof"
    source_columns = [dict(
        name=col, data_type=_column_type(col, dataset.rows, spec), meaning=col.replace("_", " "),
        nullable=any(row[col] in (None, "") for row in dataset.rows),
    ) for col in columns]
    table = dict(table_id=stem, source_url=receipt.url, asset=f"{stem}.csv", table=reference.name,
                 status="profiled", grain="One public edition per lookup key and release instant.",
                 columns=source_columns, rows=receipt.row_count, sha256=table_hash, license=receipt.license,
                 external_reference_id=reference.reference_id)
    public_entity = dict(
        entity_id=entity_id, description=reference.name, grain=table["grain"], status="materialized",
        key=[*right, clock], properties=[dict(
            name=col["name"], data_type=col["data_type"], meaning=col["meaning"],
            availability=receipt.availability_basis, availability_basis=receipt.publication_evidence,
            sources=[dict(table_id=stem, column=col["name"])],
        ) for col in source_columns],
    )
    keys = list(zip(left, right, strict=True)) or [(temporal_left, clock)]
    inclusive = reference.connector == "public_holidays"
    cutoff = "<=" if inclusive else "<"
    relationship = dict(
        relationship_id=link_id, from_entity=entity, to_entity=entity_id, meaning=f"Lookup from {reference.name}",
        status="validated", cardinality="N:1", evidence=(
            f"Unique lookup editions with local CSV SHA-256 {table_hash}. "
            f"DuckDB chooses the latest edition when {clock} {cutoff} decision origin."
        ), keys=[dict(from_property=a, to_property=b) for a, b in keys],
    )
    result = reference.model_copy(update=dict(
        url=receipt.url, status="joined", join_or_blocker=f"ASOF {clock} {cutoff} decision origin.",
        evidence=receipt.publication_evidence, license=receipt.license, relationship_ids=[link_id],
        parameters=parameters, base_entity=entity, left_on=list(left), right_on=list(right),
        availability_basis=spec.availability_basis, published_at_column=clock,
        provenance_sha256=_digest(receipt_bytes),
    ))
    if reference.connector == "generic_public_table":
        result.source_identifiers = list(dict.fromkeys((*reference.source_identifiers, *spec.source_aliases)))
    return result, table, public_entity, relationship, {f"{stem}.csv": table_bytes, f"{stem}.provenance.json": receipt_bytes}


def _local_receipt(ontology, reference, directory):
    link = next(link for link in ontology.relationships if link.relationship_id == reference.relationship_ids[0])
    entity = next(entity for entity in ontology.entities if entity.entity_id == link.from_entity)
    _check_public_join_keys(entity, [(key.from_property, key.to_property) for key in link.keys],
                            connector=reference.connector)
    stem = _asset_stem(reference.reference_id)
    receipt_path = directory / f"{stem}.provenance.json"
    table_path = directory / f"{stem}.csv"
    if receipt_path.resolve().parent != directory or table_path.resolve().parent != directory:
        raise ValueError("Public enrichment receipts and tables must stay in the enrichment directory.")
    with receipt_path.open("rb") as stream:
        receipt_bytes = stream.read(_MAX_PROVENANCE_BYTES + 1)
    if len(receipt_bytes) > _MAX_PROVENANCE_BYTES or _digest(receipt_bytes) != reference.provenance_sha256:
        raise ValueError(f"Public provenance changed for {reference.reference_id}.")
    receipt = _Provenance.model_validate_json(receipt_bytes)
    table = next(table for table in ontology.inventory if table.external_reference_id == reference.reference_id
                 and table.status == "profiled")
    if (table.table_id != stem or table.asset != table_path.name or table.sha256 != receipt.sha256
            or reference.url != receipt.url or table.source_url != receipt.url
            or reference.license != receipt.license or table.license != receipt.license
            or table.rows != receipt.row_count or reference.published_at_column != receipt.published_at_col
            or reference.right_on != receipt.join_key_cols or reference.availability_basis != receipt.availability_basis
            or reference.evidence != receipt.publication_evidence):
        raise ValueError(f"Public provenance does not match the ontology for {reference.reference_id}.")
    return table_path, table, receipt


def _failure_gap(ref, spec, failure_cause, previous, category, entity_ids):
    if previous is None:
        previous = ServiceGap(
            gap_id=f"public-data-{canonical_sha256(ref.reference_id)[:24]}",
            description=ref.rationale, resolution="service_operator", reference_id=ref.reference_id,
        )
    params = ref.parameters
    generic = params.generic if params else None
    default_keys = [] if generic and generic.join_key_columns == [] else ref.right_on or list(spec.join_key_cols)
    keys = previous.join_keys or default_keys
    timestamp = previous.required_timestamp_column or spec.published_at_col
    columns = previous.required_columns or [spec.effective_at_col, *spec.join_key_cols, *spec.feature_cols]
    category = previous.data_category or category
    entities = previous.affected_entities or ([ref.base_entity] if ref.base_entity in entity_ids else [])
    return previous.model_copy(update={
        "affected_entities": entities,
        "resolution": "service_operator",
        "data_category": category,
        "required_source": previous.required_source or ref.name,
        "join_keys": keys,
        "required_columns": list(dict.fromkeys([*columns, *keys, timestamp])),
        "required_timestamp_column": timestamp,
        "expected_cadence": previous.expected_cadence or (
            "요청 기간 전체의 원본 발행 주기와 발행 시각을 보존" if category == "historical_archive" else None
        ),
        "failure_cause": failure_cause,
    })


def _remove_public_graph(graph, ref):
    links = set(ref.relationship_ids)
    if not ref.provenance_sha256:
        for item in graph["relationships"]:
            if item["relationship_id"] in links:
                item["status"] = "unavailable"
        return
    stem = _asset_stem(ref.reference_id)
    graph["inventory"] = [t for t in graph["inventory"] if t.get("external_reference_id") != ref.reference_id]
    graph["entities"] = [e for e in graph["entities"] if e["entity_id"] != f"{stem}-public-entity"]
    graph["relationships"] = [link for link in graph["relationships"] if link["relationship_id"] not in links]


def _publish_outputs(directory, files, bundle, reused):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".enrichment-", dir=directory) as temp:
        stage = Path(temp)
        for name, data in files.items():
            (stage / name).write_bytes(data)
        if bundle is not None:
            write_operator_requests(bundle, stage)
        with (directory / ".enrichment.lock").open("ab") as lock:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            for path, expected in reused.items():
                if _file_digest(path, MAX_BYTES) != expected:
                    raise ValueError("A reused artifact changed during enrichment. Retry the enrichment stage.")
            for path in sorted(stage.iterdir(), key=lambda item: item.name in {
                "enriched_ontology.json", "asof_receipt.json", "scheduled_events_asof_receipt.json",
            }):
                path.replace(directory / path.name)


def enrich_ontology(
    ontology: ServiceOntology,
    output_dir: str | Path,
    *,
    country: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    date_start: str | date | None = None,
    date_end: str | date | None = None,
    macro_series: str | None = None,
    publication_lag_days: int | None = None,
    timezone: str | None = None,
    weather_provider: str | None = None,
    holiday_provider: str | None = None,
    rejected_sources: Sequence[str] = (),
    rejected_external_tables: Sequence[str] = (),
    design_agreement=None,
    offline: bool = False,
    approved_public_sources: Sequence[str] | None = None,
    fetcher: HTTPFetcher | None = None,
) -> ServiceOntology:
    """Resolve declared public candidates and emit both operator artifacts in one stage."""
    from ._generic_public import generic_requirements, generic_spec, is_generic_candidate, resolve_generic

    ontology = ServiceOntology.model_validate(ontology.model_dump())
    defaults = PublicParameters(
        country=country, latitude=latitude, longitude=longitude, date_start=str(date_start) if date_start else None,
        date_end=str(date_end) if date_end else None, macro_series=macro_series,
        publication_lag_days=publication_lag_days, timezone=timezone, weather_provider=weather_provider,
        holiday_provider=holiday_provider,
    )
    if defaults.date_start and defaults.date_end and defaults.date_start > defaults.date_end:
        raise ValueError("date_start must be on or before date_end.")
    denied = sorted(_denied_names(ontology, design_agreement, rejected_sources, rejected_external_tables))
    denied_aliases = {_alias(name) for name in denied}
    guarded_fetch = _guarded_fetch(fetcher or fetch_https, denied_aliases)
    generic_fetch = _guarded_fetch(fetcher or fetch_pinned_https, denied_aliases, approved_urls=approved_public_sources)
    directory = Path(output_dir).resolve()
    refs = _candidate_refs(ontology, defaults)
    if len({ref.reference_id.casefold() for ref in refs}) != len(refs):
        raise ValueError("External reference IDs must be distinct ignoring case for local assets.")
    gaps = list(ontology.gaps)
    gap_remap = {}
    graph = ontology.model_dump()
    graph["rejected_sources"] = denied
    files = {}
    reused = {}
    resolved = []
    entity_ids = {entity.entity_id for entity in ontology.entities}
    for ref in refs:
        if ref.connector is None and ref.reference_id in CONNECTORS and ref.status == "candidate":
            ref = ref.model_copy(update={"connector": ref.reference_id})
        elif ref.connector is None and is_generic_candidate(ref):
            ref = ref.model_copy(update={"connector": "generic_public_table"})
        old_gaps = [gap for gap in gaps if gap.reference_id == ref.reference_id]
        params = _parameters(ref, defaults)
        generic = ref.connector == "generic_public_table"
        if generic and (params.generic is None or params.generic.access is None):
            access = next((_NON_PUBLIC_ACCESS[gap.data_category] for gap in old_gaps
                           if gap.data_category in _NON_PUBLIC_ACCESS), None)
            if access:
                config = params.generic or GenericPublicParameters()
                params = params.model_copy(update={"generic": config.model_copy(update={"access": access})})
        spec = (generic_requirements(ref, params) if generic else
                connector_spec(ref.connector, holiday_provider=params.holiday_provider) if ref.connector in CONNECTORS
                else None)
        rejected = _reference_rejected(ontology, ref, spec, params, denied_aliases)
        materialized = None
        if rejected:
            result = _blocked_by_customer(ref)
        elif spec is None or (ref.status in {"reference_only", "blocked"} and not old_gaps):
            resolved.append(ref)
            continue
        elif ref.status == "joined" and ref.provenance_sha256 is None:
            resolved.append(ref)
            continue
        else:
            try:
                if ref.provenance_sha256 and params == ref.parameters:
                    try:
                        path, table, receipt = _local_receipt(ontology, ref, directory)
                        _reject_named_sources((response.url for response in receipt.responses), denied_aliases)
                        file_hash = _file_digest(path, MAX_BYTES)
                        stored_spec = generic_spec(ref, params) if generic else spec
                    except PublicFetchError:
                        raise
                    except (OSError, ValueError):
                        pass
                    else:
                        has_features = set(stored_spec.feature_cols) <= {column.name for column in table.columns}
                        if file_hash == table.sha256 and (has_features or offline):
                            reused[path] = file_hash
                            reused[path.with_suffix(".provenance.json")] = ref.provenance_sha256
                            resolved.append(ref)
                            continue
                if offline:
                    category = next((gap.data_category for gap in old_gaps if gap.data_category in _NON_PUBLIC_ACCESS),
                                    None)
                    raise PublicFetchError("Offline enrichment has no verified local copy for these parameters.",
                                           data_category=category)
                if not generic and approved_public_sources is not None and ref.connector not in approved_public_sources:
                    raise PublicFetchError("The initial consultation did not authorize this public source.")
                if generic:
                    params, spec = resolve_generic(
                        ref, params, generic_fetch,
                        reject_source=lambda names: _reject_named_sources(names, denied_aliases),
                    )
                binding = _join_binding(ontology, ref, spec)
                materialized = _materialize(ref, params, spec, binding, guarded_fetch)
                result = materialized[0]
            except _RejectedSource:
                rejected = True
                result = _blocked_by_customer(ref)
            except PublicFetchError as error:
                failure_cause = str(error)
                result = ref.model_copy(update={"status": "blocked", "parameters": params, "join_or_blocker": failure_cause,
                                                "relationship_ids": [], "provenance_sha256": None})
                gaps.extend(_failure_gap(result, spec, failure_cause, old, error.data_category, entity_ids)
                            for old in old_gaps or [None])
                gap_remap.update({old.gap_id: old.gap_id for old in old_gaps})
        if ref.provenance_sha256 or (rejected and ref.status == "joined"):
            _remove_public_graph(graph, ref)
        if materialized:
            _, table, entity, link, public_files = materialized
            graph["inventory"].append(table)
            graph["entities"].append(entity)
            graph["relationships"].append(link)
            files.update(public_files)
        for old in old_gaps:
            gaps.remove(old)
            gap_remap.setdefault(old.gap_id, None)
        resolved.append(result)
    graph["external_references"] = [ref.model_dump() for ref in resolved]
    graph["gaps"] = [gap.model_dump() for gap in gaps]
    for action in graph["actions"]:
        action["blocked_by_gaps"] = list(dict.fromkeys(
            mapped for old in action["blocked_by_gaps"] if (mapped := gap_remap.get(old, old)) is not None
        ))
    enriched = ServiceOntology.model_validate(graph)
    bundle = build_operator_requests(enriched)
    files["enriched_ontology.json"] = _json_bytes(enriched)
    _publish_outputs(directory, files, bundle, reused)
    return enriched


def _approved_local_sources(ontology, approvals, base_entity, denied):
    from harness.model_lab.data_access import AsOfSource

    sources = []
    entities = set()
    for approval in approvals:
        approval = ApprovedLocalTable.model_validate(
            approval.model_dump() if isinstance(approval, ApprovedLocalTable) else approval,
        )
        if base_entity and approval.base_entity not in (None, base_entity):
            continue
        path = Path(approval.path)
        absolute_path = path.resolve()
        names = [
            approval.table_id, approval.path, str(absolute_path), path.name, path.stem,
            approval.expected_sha256, *approval.source_identifiers,
        ]
        aliases = {_alias(name) for name in names}
        for table in ontology.inventory:
            identities = {_alias(name) for name in (
                table.table_id, table.asset, table.source_url, table.external_reference_id, table.sha256,
            ) if name}
            if aliases & identities:
                aliases.update(identities)
                names.append(table.source_url)
        for ref in ontology.external_references:
            params = ref.parameters or PublicParameters()
            ref_aliases = _source_aliases(ref, None, params)
            if aliases & ref_aliases:
                aliases.update(ref_aliases)
                names.append(ref.url)
                if _reference_rejected(ontology, ref, None, params, denied):
                    raise ValueError(f"Approved local table {approval.table_id} is explicitly rejected.")
        if denied & aliases or any(_denied_url(name, denied) for name in names):
            raise ValueError(f"Approved local table {approval.table_id} is explicitly rejected.")
        target_entity = approval.base_entity or base_entity
        local_keys = {*approval.left_on, approval.left_effective_day_col}
        for entity in ontology.entities:
            if entity.entity_id == target_entity or (
                target_entity is None and local_keys <= {prop.name for prop in entity.properties}
            ):
                _check_left_key_availability(entity, local_keys)
        if target_entity and not any(entity.entity_id == target_entity for entity in ontology.entities):
            raise ValueError(f"Approved local table {approval.table_id} has an unknown base entity.")
        if target_entity:
            entities.add(target_entity)
        clock = approval.published_at_col or approval.received_at_col
        sources.append(AsOfSource(
            table_id=approval.table_id, path=absolute_path,
            left_on=tuple(approval.left_on), right_on=tuple(approval.right_on),
            columns=tuple(approval.columns), available_on_col=clock,
            received_at_col=approval.received_at_col if approval.published_at_col else None,
            effective_on=(approval.left_effective_day_col, approval.right_effective_day_col),
            effective_timezone=approval.timezone, expected_sha256=approval.expected_sha256,
            text_columns=tuple(approval.text_columns), track_versions=True, require_offset=True,
            clock_kind="publication" if approval.published_at_col else "receipt",
        ))
    return sources, entities


def _public_connector_spec(reference):
    params = reference.parameters or PublicParameters()
    if reference.connector == "generic_public_table":
        from ._generic_public import generic_spec

        return generic_spec(reference, params)
    return connector_spec(reference.connector, holiday_provider=params.holiday_provider)


def _verified_asof_sources(
    ontology, directory, base_entity, approved_local_tables=(),
    rejected_sources=(), rejected_external_tables=(), design_agreement=None, *, skip_rejected_public=False,
):
    from harness.model_lab.data_access import AsOfSource

    ontology = ServiceOntology.model_validate(ontology.model_dump())
    refs = [ref for ref in ontology.external_references if ref.provenance_sha256 and ref.status == "joined"
            and (base_entity is None or ref.base_entity == base_entity)]
    denied = {_alias(name) for name in _denied_names(
        ontology, design_agreement, rejected_sources, rejected_external_tables,
    )}
    sources, entities = _approved_local_sources(ontology, approved_local_tables, base_entity, denied)
    if not skip_rejected_public and len(entities | {ref.base_entity for ref in refs}) > 1:
        raise ValueError("Select a base_entity when joins apply to different entities.")
    verified = {Path(source.path): source.expected_sha256 for source in sources}
    identifiers = {source.table_id for source in sources}
    for ref in refs:
        params = ref.parameters or PublicParameters()
        spec = _public_connector_spec(ref)
        if _reference_rejected(ontology, ref, spec, params, denied):
            if skip_rejected_public:
                continue
            raise ValueError(f"Public reference {ref.reference_id} is explicitly rejected.")
        path, table, receipt = _local_receipt(ontology, ref, directory)
        if any(_denied_url(response.url, denied) for response in receipt.responses):
            if skip_rejected_public:
                continue
            raise ValueError(f"Public reference {ref.reference_id} includes an explicitly rejected source.")
        entities.add(ref.base_entity)
        table_columns = {column.name: column.data_type.casefold() for column in table.columns}
        columns = tuple(column for column in spec.feature_cols if column in table_columns)
        holiday = ref.connector == "public_holidays"
        use_service_day = ref.connector in {"public_holidays", "weather_forecast", "generic_public_table"}
        effective_on = next(((left, right) for left, right in zip(ref.left_on, ref.right_on, strict=True)
                             if right == spec.effective_at_col), None) if use_service_day else None
        sources.append(AsOfSource(
            table_id=table.table_id, path=path, left_on=tuple(ref.left_on), right_on=tuple(ref.right_on),
            columns=columns, available_on_col=receipt.published_at_col, strict_before=not holiday,
            expected_sha256=receipt.sha256, effective_on=effective_on, effective_timezone=params.timezone or "UTC",
            text_columns=tuple(column for column in columns if table_columns[column] in {"string", "text"}),
        ))
        verified[path] = receipt.sha256
        verified[path.with_suffix(".provenance.json")] = ref.provenance_sha256
        identifiers.update((ref.reference_id, ref.connector))
    if skip_rejected_public and len(entities) > 1:
        raise ValueError("Select a base_entity when joins apply to different entities.")
    return sources, verified, identifiers


def build_enriched_asof_frame(
    base_df: pd.DataFrame,
    ontology: ServiceOntology,
    enrichment_dir: str | Path,
    *,
    origin_column: str = "origin",
    base_entity: str | None = None,
    base_table_id: str = "base",
    approved_local_tables: Sequence[ApprovedLocalTable] = (),
    rejected_sources: Sequence[str] = (),
    rejected_external_tables: Sequence[str] = (),
    design_agreement=None,
) -> AsOfView:
    """Delegate strict point-in-time joins to the isolated DuckDB data access layer."""
    from harness.model_lab.data_access import AsOfView, build_asof_view

    sources, _, _ = _verified_asof_sources(
        ontology, Path(enrichment_dir).resolve(), base_entity, approved_local_tables,
        rejected_sources, rejected_external_tables, design_agreement,
    )
    if not sources:
        return AsOfView(base_df.copy(), {}, ())
    with TemporaryDirectory(prefix="harness-asof-") as folder:
        base_path = Path(folder) / "base.csv"
        base_df.to_csv(base_path, index=False, encoding="utf-8", lineterminator="\n")
        joined = build_asof_view(base_path, sources, origin_col=origin_column, base_table_id=base_table_id)
    frame = base_df.copy()
    for item in joined.join_lineage:
        for name in item["output_columns"].values():
            frame[name] = joined.frame[name].array
    return AsOfView(frame, joined.source_hashes, joined.join_lineage)


def export_enriched_asof_csv(
    base_path: str | Path,
    ontology: ServiceOntology,
    enrichment_dir: str | Path,
    *,
    origin_column: str = "origin",
    base_entity: str | None = None,
    base_table_id: str = "base",
    require_full_coverage: bool = False,
    required_sources: Sequence[str] = (),
    approved_local_tables: Sequence[ApprovedLocalTable] = (),
    rejected_sources: Sequence[str] = (),
    rejected_external_tables: Sequence[str] = (),
    design_agreement=None,
) -> dict:
    """Attach verified external data to a label-free CSV and publish the join receipt."""
    from harness.model_lab.data_access import build_asof_view

    directory = Path(enrichment_dir).resolve()
    sources, verified, identifiers = _verified_asof_sources(
        ontology, directory, base_entity, approved_local_tables,
        rejected_sources, rejected_external_tables, design_agreement,
    )
    local_attachment = any(source.track_versions for source in sources)
    scope = "" if local_attachment else " public"
    if missing := sorted(set(required_sources) - identifiers):
        raise ValueError(f"Required{scope} sources could not be attached: {', '.join(missing)}.")
    if not sources:
        raise ValueError(f"The selected base entity has no verified{scope} sources to attach.")
    view = build_asof_view(base_path, sources, origin_col=origin_column, base_table_id=base_table_id,
                           preserve_base_text=True)
    if require_full_coverage:
        incomplete = {item["table_id"]: item["unmatched_rows"] for item in view.join_lineage
                      if item["unmatched_rows"]}
        if incomplete:
            raise ValueError(f"Full{scope} ASOF coverage required. Unmatched base rows by source: {incomplete}.")

    features_path = directory / "enriched_features.csv"
    receipt_path = directory / "asof_receipt.json"
    features = view.frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ontology_hash = _digest(_json_bytes(ontology))
    receipt = {
        "schema_version": ("external-asof-attachment.v2" if local_attachment
                           else "public-asof-attachment.v1"),
        "row_count": len(view.frame),
        "origin_column": origin_column,
        "source_hashes": view.source_hashes,
        "enriched_ontology_sha256": ontology_hash,
        "enriched_features_sha256": _digest(features),
        "require_full_coverage": require_full_coverage,
        "required_sources": list(required_sources),
        "future_leakage_rows": sum(item["future_leakage_rows"] for item in view.join_lineage),
        "join_lineage": view.join_lineage,
    }
    verified[Path(base_path).resolve()] = view.source_hashes[base_table_id]
    _publish_outputs(directory, {
        features_path.name: features,
        receipt_path.name: (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    }, None, {**verified, directory / "enriched_ontology.json": ontology_hash})
    return {"features": str(features_path), "receipt": str(receipt_path), "row_count": len(view.frame),
            "future_leakage_rows": receipt["future_leakage_rows"]}


def _scheduled_event_snapshots(days, publications, scales, types):
    """Index cumulative event summaries by UTC target date and publication instant."""
    snapshots = {}
    # Canonical order within a release makes floating sums independent of CSV order.
    for day, publication, scale, kind in sorted(zip(days, publications, scales, types, strict=True)):
        editions = snapshots.setdefault(day, [])
        if editions:
            _, peak, total, primary = editions[-1]
        else:
            peak, total, primary = -math.inf, 0.0, "none"
        if scale > peak or (scale == peak and kind < primary):
            peak, primary = scale + 0.0, kind  # Normalize signed zero across tied events.
        total += scale
        if not math.isfinite(total):
            raise ValueError("Scheduled event scale totals must be finite.")
        editions.append((publication, peak, total, primary))
    return snapshots


def attach_scheduled_events_asof(
    base_path: str | Path,
    events_path: str | Path,
    output_dir: str | Path,
    *,
    origin_column: str = "origin",
    target_date_column: str = "target_date",
    event_date_column: str = "event_date",
    published_at_column: str = "published_at",
    scale_column: str = "scale",
    event_type_column: str | None = "event_type",
) -> dict:
    """Aggregate a global calendar onto decision rows using a strict publication cutoff.

    Target dates use UTC days and publication cutoffs use UTC nanoseconds. Each input
    event row represents a separate occurrence. Set event_type_column=None to omit
    the categorical feature. The filtered count is per matching decision/event pair.
    History years cover matched event dates strictly before the last decision's UTC
    day. Unmatched dates, that day itself and upcoming dates do not establish history.
    """
    import pandas as pd

    from harness.model_lab.data_access import _instants, _read_source

    base_path, events_path = Path(base_path).resolve(), Path(events_path).resolve()
    directory = Path(output_dir).resolve()
    features_path = directory / "scheduled_events_features.csv"
    receipt_path = directory / "scheduled_events_asof_receipt.json"
    destinations = (features_path, receipt_path, directory / ".enrichment.lock")
    if any(path.resolve() in (base_path, events_path) for path in destinations):
        raise ValueError("Scheduled event outputs must use paths distinct from both inputs.")

    base, base_hash = _read_source(base_path, "base", (origin_column, target_date_column), preserve_text=True)
    if base.empty:
        raise ValueError("The scheduled event base ledger must contain data rows.")
    columns = ["has_scheduled_event", "scheduled_event_count", "scheduled_event_max_scale",
               "scheduled_event_total_scale", "scheduled_event_primary_type"]
    outputs = columns[:-1] if event_type_column is None else columns
    if set(outputs) & {name.casefold() for name in base}:
        raise ValueError("Scheduled event feature names collide with existing base columns.")

    required = [event_date_column, published_at_column, scale_column]
    if event_type_column is not None:
        required.append(event_type_column)
    events, events_hash = _read_source(events_path, "events", required, preserve_text=True)
    event_days = _instants(events, event_date_column, "events").astype("datetime64[ns, UTC]").dt.date
    publications = _instants(events, published_at_column, "events")
    scales = pd.to_numeric(events[scale_column], errors="coerce").astype(float)
    if not all(map(math.isfinite, scales)):
        raise ValueError("Scheduled event scales must be finite numbers.")
    types = events[event_type_column] if event_type_column is not None else ["none"] * len(events)
    if event_type_column is not None and (types.isna() | types.str.strip().eq("")).any():
        raise ValueError("Scheduled event types must contain a value.")
    snapshots = _scheduled_event_snapshots(event_days, publications, scales, types)

    origins = _instants(base, origin_column, "base")
    target_days = _instants(base, target_date_column, "base").astype("datetime64[ns, UTC]").dt.date
    latest_day = pd.Timestamp(origins.max(), unit="ns", tz="UTC").date()
    rows, history_years = [], set()
    matched_rows = filtered_future_events = future_leakage_rows = 0
    for day, origin in zip(target_days, origins, strict=True):
        editions = snapshots.get(day, ())
        count = bisect_left(editions, origin, key=itemgetter(0))
        filtered_future_events += len(editions) - count
        peak, total, primary = 0.0, 0.0, "none"
        if count:
            latest_publication, peak, total, primary = editions[count - 1]
            future_leakage_rows += int(latest_publication >= origin)
            matched_rows += 1
            if day < latest_day:
                history_years.add(day.year)
        rows.append((int(count > 0), count, peak, total, primary))
    if future_leakage_rows:
        raise ValueError("Scheduled event attachment violated its strict publication cutoff.")

    frame = base.join(pd.DataFrame(rows, columns=columns)[outputs])
    features = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    receipt = {
        "schema_version": "scheduled-events-asof.v1",
        "source_hashes": {"base": base_hash, "events": events_hash},
        "enriched_features_sha256": _digest(features),
        "origin_column": origin_column, "target_date_column": target_date_column,
        "event_date_column": event_date_column, "published_at_column": published_at_column,
        "scale_column": scale_column, "event_type_column": event_type_column,
        "row_count": len(frame), "matched_rows": matched_rows, "future_leakage_rows": future_leakage_rows,
        "filtered_future_events": filtered_future_events,
        "filtered_future_events_basis": "Matching target-date decision/event pairs with publication >= origin.",
        "distinct_history_years": len(history_years),
        "history_coverage_warning": (
            "Fewer than two historical years of matched events precede the last decision day. "
            "These rows provide limited evidence for learning event magnitude across years."
            if len(history_years) < 2 else None
        ),
    }
    _publish_outputs(directory, {
        features_path.name: features,
        receipt_path.name: (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    }, None, {base_path: base_hash, events_path: events_hash})
    return {"features": str(features_path), "receipt": str(receipt_path), **receipt}
