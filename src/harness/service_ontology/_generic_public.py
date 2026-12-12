"""Discover explicitly scoped public tables and verify their publication clocks."""

import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date
from unicodedata import normalize
from urllib.error import HTTPError
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ValidationError

from harness._service_dates import service_date
from harness.contracts.common import parse_timestamp

from ._public_connectors import ConnectorSpec, HTTPFetcher, PublicDataset, PublicFetchError, PublicResponse
from ._public_http import MAX_PUBLIC_BYTES, PublicHTTPError, check_public_url, fetch_pinned_https
from .catalog import ExternalReference, GenericPublicParameters, PublicParameters


GENERIC_PUBLIC_CONNECTOR = "generic_public_table"
_ACCESS_ERRORS = {
    "credentials": ("This source requires a credential or paid API subscription.", "external_api_credentials"),
    "internal": ("This source requires an internal table or snapshot.", "internal_snapshot"),
    "stream": ("This source requires a real-time stream connection.", "realtime_stream"),
}
_PUBLICATION_NAMES = (
    "published_at", "publication_timestamp", "publication_time", "publication_datetime", "first_published_at",
    "issued_at", "issue_time", "released_at", "release_timestamp", "release_time", "available_at", "available_on",
    "발행시각", "게시시각", "공개시각",
)
_DATE_NAMES = (
    "effective_at", "effective_date", "observation_date", "observed_at", "target_date", "forecast_target_date",
    "calendar_date", "event_date", "date", "day", "기준일", "관측일",
)
_NON_RELEASE_NAMES = {
    "observedat", "observationtimestamp", "date", "day", "timestamp", "time", "eventat", "createdat",
    "updatedat", "lastupdatedat", "updatedon", "lastmodified", "modifiedat", "asof", "accessedat", "retrievedat",
    "retrievaltime", "fetchedat", "effectiveat", "targetat", "ingestedat", "decisiontime", "availabilitybasis",
    "revisedat", "runat", "modelrun", "generatedat", "수정시각",
}
_ROW_KEYS = ("rows", "data", "records", "results", "items")
_MAX_CATALOG_ITEMS = 1_000
_MAX_ROWS = 100_000
_MAX_COLUMNS = 200
_NAME_LIMIT = 200
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:\d{2})")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_IDENTIFIER = re.compile(r"(?:^|[\W_])(?:id|code|zip|postal)(?:$|[\W_])", re.I)
_LOGIN = re.compile(r"(?:sign[ -]?in|log[ -]?in|un(?:authori[sz]ed|authenticated)|access denied|api[ _-]?key"
                    r"|authentication (?:required|failed)|로그인|인증 필요)", re.I)


class GenericPublicError(PublicFetchError):
    """A generic candidate could not provide a verifiable public table."""


def is_generic_candidate(reference: ExternalReference) -> bool:
    if reference.connector is not None:
        return reference.connector == GENERIC_PUBLIC_CONNECTOR
    return reference.status == "candidate" and reference.url.partition(":")[0].casefold() in {
        "https", "http", "wss", "ws",
    }


def _identity(value):
    return re.sub(r"[\W_]+", "", normalize("NFKC", value).casefold())


_PUBLICATION_IDENTITIES = frozenset(map(_identity, _PUBLICATION_NAMES))
_DATE_IDENTITIES = frozenset(map(_identity, _DATE_NAMES))


def _validate_access(access):
    if access is not None and (not isinstance(access, str) or access not in {"public", *_ACCESS_ERRORS}):
        raise GenericPublicError("The source declares an unsupported access method.")
    if access in _ACCESS_ERRORS:
        message, category = _ACCESS_ERRORS[access]
        raise GenericPublicError(message, data_category=category)


def _unavailable_dataset(_inputs, _fetcher):
    raise GenericPublicError("Resolve the public source before trying to materialize it.")


def generic_requirements(reference: ExternalReference, parameters: PublicParameters) -> ConnectorSpec:
    """Build fallback request metadata, even when discovery did not find data."""
    config = parameters.generic or GenericPublicParameters()
    keys = tuple(reference.right_on if config.join_key_columns is None else config.join_key_columns)
    aliases = tuple(x for x in (config.dataset_id, config.catalog_url) if x)
    return ConnectorSpec(
        aliases, keys, config.published_at_column or reference.published_at_column or "published_at",
        tuple(config.feature_columns or ()), config.availability_basis or reference.availability_basis or "after_close",
        config.effective_at_column or "effective_date", _unavailable_dataset,
    )


def generic_spec(reference: ExternalReference, parameters: PublicParameters) -> ConnectorSpec:
    """Reconstruct the exact schema recorded during successful validation."""
    config = parameters.generic
    if (config is None or config.data_format not in {"csv", "json"} or config.join_key_columns is None
            or not config.feature_columns or not config.effective_at_column or not config.published_at_column):
        raise GenericPublicError("The public source receipt is missing verified table metadata.")
    spec = generic_requirements(reference, parameters)
    if (
        spec.published_at_col in (*spec.join_key_cols, spec.effective_at_col)
        or set(spec.feature_cols) & {*spec.join_key_cols, spec.published_at_col, spec.effective_at_col}
        or (spec.availability_basis == "known_in_advance" and spec.effective_at_col not in spec.join_key_cols)
        or (reference.status == "joined" and (
            spec.published_at_col != reference.published_at_column
            or spec.availability_basis != reference.availability_basis
            or set(spec.join_key_cols) != set(reference.right_on)
        ))
    ):
        raise GenericPublicError("The saved public schema does not match its publication clock and join binding.")
    return spec


def _get(url, fetcher, reject_source, aliases=()):
    # Apply the rejection decision before even resolving DNS.
    if reject_source is not None:
        reject_source((url, *aliases))
    try:
        check_public_url(url)
        body = fetcher(url)
    except PublicFetchError:
        raise
    except PublicHTTPError as error:
        raise GenericPublicError(str(error), data_category=error.data_category, status_code=error.status_code,
                                 retry_after=error.retry_after) from error
    except HTTPError as error:
        error.close()
        raise GenericPublicError(f"Public source returned HTTP {error.code}.", status_code=error.code) from error
    except OSError as error:
        raise GenericPublicError(f"Public HTTPS fetch failed ({type(error).__name__}).") from error
    if not isinstance(body, bytes) or not 0 < len(body) <= MAX_PUBLIC_BYTES:
        raise GenericPublicError("The public response is empty or exceeds the byte limit.")
    request_hash = hashlib.sha256(url.encode("ascii")).hexdigest()
    return body, PublicResponse(url, hashlib.sha256(body).hexdigest(), request_hash)


def _text(body):
    try:
        document = body.decode("utf-8-sig")
    except UnicodeError as error:
        raise GenericPublicError("The public source needs a UTF-8 JSON or CSV export.") from error
    first = document.lstrip()
    if first.startswith("<"):
        if _LOGIN.search(first[:16_384]):
            raise GenericPublicError("The public response is a login page.", data_category="external_api_credentials")
        raise GenericPublicError("The source returned a web page. Supply a direct JSON or CSV endpoint.")
    if first.startswith(("event:", "data:", ":\n")):
        raise GenericPublicError("The source returned a live stream.", data_category="realtime_stream")
    return document


def _unique_object(pairs):
    answer = {}
    for key, value in pairs:
        if key in answer:
            raise ValueError("Duplicate JSON key")
        answer[key] = value
    return answer


def _invalid_number(_value):
    raise ValueError("Nonfinite JSON value")


def _json(document):
    try:
        payload = json.loads(document, object_pairs_hook=_unique_object, parse_constant=_invalid_number)
    except (TypeError, ValueError, RecursionError) as error:
        raise GenericPublicError("The public source returned invalid JSON.") from error
    if isinstance(payload, dict):
        details = " ".join(str(payload.get(key, ""))[:1_000] for key in ("error", "message", "detail", "status"))
        if (payload.get("status") in (401, 403, "401", "403") or _LOGIN.search(details)):
            raise GenericPublicError("The public endpoint requires authentication.", data_category="external_api_credentials")
    return payload


def _select_catalog_entry(catalog, reference, config):
    if not isinstance(catalog, dict) or not isinstance(entries := catalog.get("datasets"), list):
        raise GenericPublicError("The catalog must expose a JSON datasets list.")
    if not 0 < len(entries) <= _MAX_CATALOG_ITEMS:
        raise GenericPublicError("The catalog returned no results or exceeds the discovery limit.")
    matches = []
    requested = {_identity(item) for item in (reference.name, reference.reference_id, *reference.source_identifiers)}
    requested.discard("")
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        identifier, name, aliases = entry.get("id"), entry.get("name"), entry.get("aliases", [])
        if (not isinstance(identifier, str) or not isinstance(name, str) or not isinstance(aliases, list)
                or any(not isinstance(alias, str) for alias in aliases)):
            continue
        names = (identifier, name, *aliases)
        if ((config.dataset_id is not None and identifier == config.dataset_id)
                or (config.dataset_id is None and any(_identity(item) in requested for item in names))):
            matches.append((entry, names))
    if len(matches) != 1:
        raise GenericPublicError("The catalog did not identify one dataset. Supply its exact dataset ID or endpoint.")
    return matches[0]


def _catalog_source(reference, config, fetcher, reject_source):
    url = config.catalog_url or reference.url
    body, receipt = _get(url, fetcher, reject_source, (reference.name, *reference.source_identifiers))
    entry, aliases = _select_catalog_entry(_json(_text(body)), reference, config)
    data_url = entry.get("url")
    if reject_source is not None:
        reject_source((*aliases, data_url) if isinstance(data_url, str) else aliases)
    _validate_access(entry.get("access"))
    if entry.get("requires_auth") is True or entry.get("free") is False:
        _validate_access("credentials")
    if entry.get("requires_auth") is not False or entry.get("free") is not True:
        raise GenericPublicError("The catalog does not confirm free access without credentials.")
    if not isinstance(data_url, str) or data_url == url:
        raise GenericPublicError("The selected catalog entry needs a direct JSON or CSV data URL.")
    allowed_options = GenericPublicParameters.model_fields.keys() - {"catalog_url", "dataset_id", "access"}
    try:
        declared = GenericPublicParameters.model_validate({key: entry[key] for key in allowed_options if key in entry})
        settings = config.model_dump(exclude_none=True, exclude={"data_format", "access"})
        settings.update(catalog_url=url, dataset_id=entry["id"], access="public")
        resolved = GenericPublicParameters.model_validate({**declared.model_dump(exclude_none=True), **settings})
    except ValidationError as error:
        raise GenericPublicError("The selected catalog entry contains an invalid table mapping.") from error
    if resolved.data_format == "catalog":
        raise GenericPublicError("A catalog entry must point directly to JSON or CSV data.")
    return data_url, resolved, declared.published_at_column, receipt, aliases


def _valid_headers(names):
    return (
        0 < len(names) <= _MAX_COLUMNS
        and all(0 < len(name) <= _NAME_LIMIT and name == name.strip() and name.isprintable() for name in names)
        and len({name.casefold() for name in names}) == len(names)
    )


def _rows(document, config):
    kind = config.data_format or ("json" if document.lstrip().startswith(("[", "{")) else "csv")
    license_name = None
    if kind == "json":
        payload = _json(document)
        if isinstance(payload, dict):
            license_name = payload.get("license")
            keys = [key for key in _ROW_KEYS if isinstance(payload.get(key), list)]
            selected = config.json_rows_key or (keys[0] if len(keys) == 1 else None)
            payload = payload.get(selected) if selected is not None else None
        if not isinstance(payload, list) or not 0 < len(payload) <= _MAX_ROWS:
            raise GenericPublicError("The public JSON needs one bounded row list. Declare json_rows_key if needed.")
        if not all(isinstance(record, dict) for record in payload):
            raise GenericPublicError("The public JSON must contain table rows with named columns.")
        return payload, kind, license_name
    if kind != "csv":
        raise GenericPublicError("The public table must use JSON or CSV.")
    try:
        records = csv.reader(io.StringIO(document, newline=""), strict=True)
        headers = next(records, [])
        if not _valid_headers(headers):
            raise GenericPublicError("The public CSV needs distinct, printable column names.")
        rows = []
        for row in records:
            if len(rows) >= _MAX_ROWS or len(row) != len(headers):
                raise GenericPublicError("The public CSV exceeds the row limit or has an invalid row width.")
            rows.append(dict(zip(headers, row, strict=True)))
    except csv.Error as error:
        raise GenericPublicError("The public source returned invalid CSV.") from error
    if not rows:
        raise GenericPublicError("The public table contains no data rows.")
    return rows, kind, license_name


def _selected_columns(rows, reference, config, declared_clock):
    names = tuple(rows[0])
    column_names = set(names)
    if not _valid_headers(names) or any(row.keys() != column_names for row in rows):
        raise GenericPublicError("The public table needs a stable, distinct column schema.")
    clock = config.published_at_column or reference.published_at_column
    if clock is None:
        clock = declared_clock
    if clock is None:
        candidates = [item for item in names if _identity(item) in _PUBLICATION_IDENTITIES]
        clock = candidates[0] if len(candidates) == 1 else None
    if (clock not in names or _identity(clock) in _NON_RELEASE_NAMES | _DATE_IDENTITIES
            or (_identity(clock) not in _PUBLICATION_IDENTITIES and clock != declared_clock)):
        raise GenericPublicError("No verified publication clock. Supply a timezone-aware published_at field or a publisher-declared publication column.")

    effective = config.effective_at_column
    if effective is None:
        candidates = [item for item in names if _identity(item) in _DATE_IDENTITIES and item != clock]
        key_candidates = [item for item in candidates if item in (config.join_key_columns or reference.right_on)]
        effective = key_candidates[0] if len(key_candidates) == 1 else candidates[0] if len(candidates) == 1 else None
    if effective not in names or effective == clock or _identity(effective) in _PUBLICATION_IDENTITIES:
        raise GenericPublicError("Declare an effective date or observation column distinct from the publication clock.")

    keys = config.join_key_columns
    if keys is None:
        keys = reference.right_on or [effective]
    features = config.feature_columns
    if features is None:
        candidates = [item for item in names if item not in {*keys, clock, effective}
                      and _identity(item) not in _NON_RELEASE_NAMES | _PUBLICATION_IDENTITIES | _DATE_IDENTITIES]
        if len(candidates) != 1:
            raise GenericPublicError("Declare the public feature columns for this prediction.")
        features = candidates
    if (len(keys) > 32 or len(set(keys)) != len(keys) or clock in keys or len(set(features)) != len(features)
            or set(features) & {*keys, clock, effective} or not {*keys, *features} <= column_names
            or any(_identity(item) == "availabilitybasis" for item in (*keys, *features, clock, effective))):
        raise GenericPublicError("The public table needs distinct declared join, feature and publication columns.")
    if (config.availability_basis or reference.availability_basis) == "known_in_advance" and effective not in keys:
        raise GenericPublicError("A known-in-advance public source must join on its effective date.")
    return keys, features, clock, effective


def _utc_timestamp(value):
    if not isinstance(value, str) or _TIMESTAMP.fullmatch(value) is None:
        raise ValueError("Expected a timezone-aware publication timestamp")
    instant = parse_timestamp(value)
    if not 1678 <= instant.year <= 2261:
        raise ValueError("Timestamp outside ASOF range")
    return instant


def _effective_date(value, zone):
    if not isinstance(value, str):
        raise ValueError("Expected an effective date")
    return service_date(value if _DATE.fullmatch(value) else _utc_timestamp(value), zone)


def _is_scalar(value):
    return (
        value is None or type(value) in (bool, int) or (type(value) is float and math.isfinite(value))
        or (isinstance(value, str) and "\0" not in value)
    )


def _validate_rows(rows, parameters, config):
    timezone = parameters.timezone or "UTC"
    try:
        zone = UTC if timezone == "UTC" else ZoneInfo(timezone)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise GenericPublicError("The public table requires a valid IANA service timezone.") from error
    start = service_date(parameters.date_start, zone) if parameters.date_start else date.min
    end = service_date(parameters.date_end, zone) if parameters.date_end else date.max
    if start > end:
        raise GenericPublicError("The public data start date is after its end date.")
    keys, features = config.join_key_columns, config.feature_columns
    clock, effective = config.published_at_column, config.effective_at_column
    fields = tuple(dict.fromkeys((*keys, effective, clock, *features)))
    verified = []
    for row in rows:
        try:
            day = _effective_date(row[effective], zone)
            published = _utc_timestamp(row[clock])
            if config.availability_basis == "after_close" and service_date(published, zone) < day:
                raise ValueError("A historical publication precedes its effective date")
        except (TypeError, ValueError) as error:
            raise GenericPublicError("Public rows need an ISO effective date and timezone-aware publication timestamps.") from error
        if any(not _is_scalar(row[field]) for field in fields) or any(
            row[key] is None or (isinstance(row[key], str) and not row[key].strip()) for key in keys
        ):
            raise GenericPublicError("Public rows must contain scalar data and complete join keys.")
        if start <= day <= end:
            record = {field: str(row[field]) if field in keys else row[field] for field in fields}
            record["availability_basis"] = config.availability_basis
            verified.append(record)
    if not verified or any(all(row[feature] in ("", None) for row in verified) for feature in features):
        raise GenericPublicError("The public table has no complete feature coverage for the requested period.")
    return verified


def _type_csv_features(rows, features):
    for feature in features:
        if _IDENTIFIER.search(feature) or feature.endswith(("Code", "Id", "ID", "코드", "번호")):
            continue
        values = [row[feature] for row in rows if row[feature] != ""]
        if not all(_NUMBER.fullmatch(value) for value in values):
            continue
        integral = all(_INTEGER.fullmatch(value) for value in values)
        try:
            if integral:
                if not all(len(value) <= 20 and -(2**63) <= int(value) < 2**63 for value in values):
                    continue
                convert = int
            else:
                if not all(math.isfinite(float(value)) and (
                    not _INTEGER.fullmatch(value) or (len(value) <= 17 and abs(int(value)) <= 2**53)
                ) for value in values):
                    continue
                convert = float
            for row in rows:
                row[feature] = convert(row[feature]) if row[feature] != "" else None
        except ValueError:
            continue


def resolve_generic(
    reference: ExternalReference,
    parameters: PublicParameters,
    fetcher: HTTPFetcher | None = None,
    *,
    reject_source: Callable[[Sequence[str]], None] | None = None,
) -> tuple[PublicParameters, ConnectorSpec]:
    """Resolve one public candidate, fetching at most a catalog and its selected table."""
    config = parameters.generic or GenericPublicParameters()
    _validate_access(config.access)
    retrieve = fetcher or fetch_pinned_https
    url = reference.url
    aliases = (reference.name, *reference.source_identifiers)
    catalog_receipt = None
    declared_clock = None
    if config.data_format == "catalog" or config.catalog_url is not None or (
        config.data_format is None and config.dataset_id is not None
    ):
        url, config, declared_clock, catalog_receipt, aliases = _catalog_source(reference, config, retrieve, reject_source)
    body, receipt = _get(url, retrieve, reject_source, aliases)
    rows, kind, json_license = _rows(_text(body), config)
    keys, features, clock, effective = _selected_columns(rows, reference, config, declared_clock)
    license_name = config.license or reference.license or json_license
    if not isinstance(license_name, str) or not license_name.strip() or len(license_name) > 2_000:
        raise GenericPublicError("Supply the public source's reuse terms or an openly licensed export.")
    config = config.model_copy(update={
        "data_format": kind, "access": "public", "join_key_columns": list(keys), "feature_columns": list(features),
        "published_at_column": clock, "effective_at_column": effective, "license": license_name,
        "availability_basis": config.availability_basis or reference.availability_basis or "after_close",
    })
    parameters = parameters.model_copy(update={"generic": config})
    verified = _validate_rows(rows, parameters, config)
    if kind == "csv":
        _type_csv_features(verified, features)
    sources = (receipt,) if catalog_receipt is None else (receipt, catalog_receipt)
    evidence = (
        f"The public response exposes a per-row, timezone-aware {clock} publication clock, distinct from "
        f"the {effective} effective field. Only editions strictly before the decision origin are eligible."
    )
    if catalog_receipt is not None and declared_clock is not None and clock == declared_clock:
        evidence += f" The selected publisher catalog entry {config.dataset_id} declares this publication column."
    dataset = PublicDataset(verified, sources, license_name, evidence)
    spec = generic_spec(reference, parameters)
    return parameters, replace(
        spec, source_aliases=tuple(dict.fromkeys((*spec.source_aliases, *aliases))),
        fetch=lambda _inputs, _fetcher: dataset,
    )
