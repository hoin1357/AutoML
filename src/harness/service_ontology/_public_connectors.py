"""Provider adapters used exclusively by the ontology enrichment stage."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from xml.etree import ElementTree
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ._public_http import PublicHTTPError, check_public_url, fetch_pinned_https
from ._us_holiday_calendar import (
    OPM_HOST, OPM_PATH, OPM_URL, US_HOLIDAY_LAW, holiday_features, statutory_proximity, verify_opm_schedules,
)


_NAGER_HOST = "date.nager.at"
_NAGER_V4_HOST = "nagerholidays.com"
_WEATHER_HOST = "previous-runs-api.open-meteo.com"
_GFS_POINT_HOST = "api.dynamical.org"
_NOAA_HOST = "noaa-gfs-bdp-pds.s3.amazonaws.com"
_ECB_HOST = "data-api.ecb.europa.eu"
_ALLOWED_PATHS = {
    _NAGER_HOST: re.compile(r"/api/v3/PublicHolidays/\d{4}/[A-Z]{2}"),
    _NAGER_V4_HOST: re.compile(r"/api/v4/Holidays/[A-Z]{2}/\d{4}"),
    OPM_HOST: re.compile(re.escape(OPM_PATH)),
    _WEATHER_HOST: re.compile(r"/v1/forecast"),
    _GFS_POINT_HOST: re.compile(r"/v1/forecasts"),
    _NOAA_HOST: re.compile(r"/"),
    _ECB_HOST: re.compile(r"/service/data/EXR/D\.[A-Z]{3}\.EUR\.SP00\.A"),
}
_HTTP_TIMEOUT_SECONDS = 15
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_FORECAST_ARCHIVE_START = date(2022, 1, 1)
_FORECAST_REQUEST_DAYS = 366
_FORECAST_MAX_TARGET_DAYS = 1_830
_ECB_FRAMEWORK_START = date(2016, 7, 1)
_ONE_DAY = timedelta(days=1)
_ONE_HOUR = timedelta(hours=1)


class PublicFetchError(PublicHTTPError):
    """Public data has no verified, usable result for the requested scope."""

    status = "needs_operator_data"

HTTPFetcher = Callable[..., bytes]


def _check_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
        allowed_path = _ALLOWED_PATHS.get(parsed.hostname)
        valid = (parsed.scheme == "https" and parsed.netloc == parsed.hostname
                 and not parsed.fragment and allowed_path and allowed_path.fullmatch(parsed.path)
                 and url.isascii() and all(32 < ord(char) < 127 for char in url))
    except ValueError as error:
        raise PublicFetchError("Invalid public data URL.") from error
    if not valid:
        raise PublicFetchError("Public data URL is outside the HTTPS host and path allowlist.")
    try:
        check_public_url(url)
    except PublicHTTPError as error:
        raise PublicFetchError(str(error), data_category=error.data_category) from error
    return parsed.hostname


def fetch_https(url: str, *, post_data: bytes | None = None) -> bytes:
    """Fetch one bounded HTTPS response without redirects or ambient proxy settings."""
    host = _check_url(url)
    timeout = _HTTP_TIMEOUT_SECONDS
    if post_data is not None:
        if host != _GFS_POINT_HOST or len(post_data) > 16_384:
            raise PublicFetchError("Public JSON POST is outside the allowlist or exceeds the request byte limit.")
        timeout = 60
    try:
        return fetch_pinned_https(url, post_data=post_data, timeout=timeout, max_bytes=_MAX_RESPONSE_BYTES)
    except PublicHTTPError as error:
        raise PublicFetchError(str(error), status_code=error.status_code, retry_after=error.retry_after,
                               data_category=error.data_category) from error


@dataclass(frozen=True)
class EnrichmentInputs:
    country: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    date_start: date | None = None
    date_end: date | None = None
    macro_series: str | None = None
    publication_lag_days: int = 1
    timezone: str = "UTC"
    weather_provider: str | None = None
    holiday_provider: str | None = None


@dataclass(frozen=True)
class PublicResponse:
    url: str
    sha256: str
    request_sha256: str | None = None


@dataclass(frozen=True)
class PublicDataset:
    rows: list[dict[str, object]]
    sources: tuple[PublicResponse, ...]
    license: str
    publication_evidence: str


@dataclass(frozen=True)
class ConnectorSpec:
    source_aliases: tuple[str, ...]
    join_key_cols: tuple[str, ...]
    published_at_col: str
    feature_cols: tuple[str, ...]
    availability_basis: str
    effective_at_col: str
    fetch: Callable[[EnrichmentInputs, HTTPFetcher], PublicDataset]


def _url(host: str, path: str, **params: str | int | float | date) -> str:
    return f"https://{host}{path}" + (f"?{urlencode(params)}" if params else "")


def _get(url: str, fetch: HTTPFetcher, *, post_data: bytes | None = None) -> tuple[bytes, PublicResponse]:
    host = _check_url(url)
    try:
        body = fetch(url) if post_data is None else fetch(url, post_data=post_data)
    except PublicFetchError:
        raise
    except HTTPError as error:
        error.close()
        raise PublicFetchError(f"{host} returned HTTP {error.code}.", status_code=error.code) from error
    except (HTTPException, OSError) as error:
        raise PublicFetchError(f"Public data fetch from {host} failed ({type(error).__name__}).") from error
    if not isinstance(body, bytes) or not 0 < len(body) <= _MAX_RESPONSE_BYTES:
        raise PublicFetchError(f"Public response from {host} is empty or exceeds the byte limit.")
    return body, PublicResponse(url, hashlib.sha256(body).hexdigest(),
                                hashlib.sha256(post_data).hexdigest() if post_data is not None else None)


def _json(body: bytes, provider: str) -> object:
    try:
        return json.loads(body)
    except (UnicodeError, ValueError, RecursionError) as error:
        raise PublicFetchError(f"{provider} returned invalid JSON.") from error


def _calendar_date(value: object) -> date:
    if isinstance(value, str):
        try:
            result = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            if result.isoformat() == value:
                return result
    raise PublicFetchError("Public response contains an invalid ISO calendar date.")


def _range(inputs: EnrichmentInputs, max_days: int) -> tuple[date, date]:
    start, end = inputs.date_start, inputs.date_end
    if type(start) is not date or type(end) is not date:
        raise PublicFetchError("A date_start and date_end are required for this public source.")
    if start.year < 1900 or end.year > 2199 or not 0 <= (end - start).days < max_days:
        raise PublicFetchError(f"Invalid date range or it exceeds this source's {max_days}-day limit.")
    return start, end


def _dates(start: date, end: date) -> Iterator[date]:
    for days in range((end - start).days + 1):
        yield start + timedelta(days=days)


def _midnight(day: date, zone=UTC) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=zone)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (occurrence - 1))


def _observed_weekday(day: date) -> date:
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


def _us_statutory_days(year: int, *, observed: bool = True) -> dict[date, str]:
    # 5 U.S.C. § 6103(a) and (b), for a standard Monday–Friday federal workweek.
    def fixed_day(month, number):
        holiday = date(year, month, number)
        return _observed_weekday(holiday) if observed else holiday

    last_may = date(year, 5, 31)
    holidays = {
        fixed_day(1, 1): "New Year's Day",
        _nth_weekday(year, 1, 0, 3): "Birthday of Martin Luther King, Jr.",
        _nth_weekday(year, 2, 0, 3): "Washington's Birthday",
        last_may - timedelta(days=last_may.weekday()): "Memorial Day",
        fixed_day(7, 4): "Independence Day",
        _nth_weekday(year, 9, 0, 1): "Labor Day",
        _nth_weekday(year, 10, 0, 2): "Columbus Day",
        fixed_day(11, 11): "Veterans Day",
        _nth_weekday(year, 11, 3, 4): "Thanksgiving Day",
        fixed_day(12, 25): "Christmas Day",
    }
    if year >= 2021:
        holidays[fixed_day(6, 19)] = "Juneteenth National Independence Day"
    return holidays


def _nager_year(year: int, country: str, fetch: HTTPFetcher) -> tuple[list[dict], PublicResponse]:
    url = _url(_NAGER_HOST, f"/api/v3/PublicHolidays/{year}/{country}")
    try:
        body, response = _get(url, fetch)
    except PublicFetchError as error:
        if error.status_code not in (301, 302, 303, 307, 308, 404, 410):
            raise
        # The community v3 API's announced retirement is 2027-01-31. Never use Location.
        url = _url(_NAGER_V4_HOST, f"/api/v4/Holidays/{country}/{year}")
        body, response = _get(url, fetch)
    payload = _json(body, "Nager.Date")
    if not isinstance(payload, list) or not payload or not all(isinstance(row, dict) for row in payload):
        raise PublicFetchError("Nager.Date did not return holiday rows for the requested country and year.")
    default_country = country if urlsplit(url).hostname == _NAGER_V4_HOST else None
    for row in payload:
        if (row.get("countryCode", default_country) != country
                or type(row.get("global", row.get("nationalHoliday"))) is not bool
                or not isinstance(row.get("types"), list)
                or not all(isinstance(kind, str) for kind in row["types"])
                or abs(_calendar_date(row.get("date")).year - year) > 1):
            raise PublicFetchError("Nager.Date returned a row with unrecognized country, scope, or date.")
    return payload, response


def _holiday_row(day, country, cutoff, features):
    return {
        "calendar_date": day.isoformat(), "country_code": country, **features,
        "published_at": _iso(cutoff), "availability_basis": "known_in_advance",
    }


def _federal_editions(start, end, names, *, preyear_day, legacy_distances=False):
    first_juneteenth = {date(2021, 6, 18), date(2021, 6, 19)} & names.keys()
    pre_juneteenth = {day: name for day, name in names.items() if day not in first_juneteenth}
    earlier_editions = {
        day: holiday_features(day, before, after, pre_juneteenth)
        for day, before, after in statutory_proximity(
            (day for day in _dates(start, end) if day.year == 2021), pre_juneteenth,
        )
    }
    law_available = _midnight(date(2021, 6, 18), ZoneInfo("America/New_York"))
    rows = []
    for day, before, after in statutory_proximity(_dates(start, end), names):
        features = holiday_features(day, before, after, names)
        cutoff = _midnight(date(day.year - 1, 12, preyear_day))
        editions = [(cutoff, features)]
        if day in earlier_editions and features != earlier_editions[day]:
            editions = [(cutoff, earlier_editions[day]), (law_available, features)]
        for published, edition in editions:
            if legacy_distances:
                edition = {
                    **edition,
                    "days_since_public_holiday": 0 if edition["is_public_holiday"] else edition["days_since_prev_holiday"],
                    "days_until_public_holiday": 0 if edition["is_public_holiday"] else edition["days_until_next_holiday"],
                }
            rows.append(_holiday_row(day, "US", published, edition))
    return rows


def _opm_holidays(start: date, end: date, fetch: HTTPFetcher) -> PublicDataset:
    years = range(start.year - 1, end.year + 2)
    observed = {year: _us_statutory_days(year) for year in years}
    body, source = _get(OPM_URL, fetch)
    try:
        verify_opm_schedules(body, observed)
        actual = {day: name for year in years for day, name in _us_statutory_days(year, observed=False).items()}
        names = actual | {day: name for schedule in observed.values() for day, name in schedule.items()}
        rows = _federal_editions(start, end, names, preyear_day=30, legacy_distances=True)
    except (UnicodeError, ValueError) as error:
        raise PublicFetchError(str(error)) from error
    return PublicDataset(
        rows, (source,), f"U.S. government recurring holiday calendar facts; 5 U.S.C. § 6103. {US_HOLIDAY_LAW}",
        "Nationwide recurring federal holidays from 5 U.S.C. § 6103(a)-(b), with actual dates and weekday "
        "observance verified against the live U.S. Office of Personnel Management schedule. `published_at` "
        "is a conservative pre-year cutoff for long-established statutory rules, not page metadata. "
        "The preceding and following holidays are distinct from the target day and can be in adjacent calendar years. "
        "Ad hoc declarations and regional closures are excluded. Editions affected by the first "
        f"Juneteenth preserve the calendar before and after the law's 2021 enactment. {OPM_URL}",
    )


def _public_holidays(inputs: EnrichmentInputs, fetch: HTTPFetcher) -> PublicDataset:
    start, end = _range(inputs, 9_132)
    country = (inputs.country or "").strip().upper()
    if not re.fullmatch(r"[A-Z]{2}", country):
        raise PublicFetchError("A two-letter ISO country is required for public holiday data.")
    try:
        zone = ZoneInfo(inputs.timezone)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise PublicFetchError("The holiday connector requires a valid IANA service timezone.") from error
    if inputs.holiday_provider == "us_opm":
        if country != "US" or start.year < 1987:
            raise PublicFetchError("The OPM provider requires US dates in the recurring modern federal calendar.")
        return _opm_holidays(start, end, fetch)
    is_us_statutory = country == "US" and start.year >= 1987
    if not is_us_statutory and start <= datetime.now(zone).date():
        raise PublicFetchError(f"Nager.Date has no verified historical publication clock for {country} in this range.")
    years = list(range(start.year, end.year + 1))
    statutory = {}
    if is_us_statutory:
        # Next year's January holiday can be observed in the current December.
        if end >= _observed_weekday(date(end.year + 1, 1, 1)):
            years.append(end.year + 1)
        for year in range(start.year - 1, end.year + 2):
            statutory.update(_us_statutory_days(year))
    provider_rows, sources = [], []
    for year in years:
        payload, response = _nager_year(year, country, fetch)
        provider_rows.extend(payload)
        sources.append(response)
    national_dates = {
        _calendar_date(row["date"]) for row in provider_rows
        if row.get("global", row.get("nationalHoliday")) and set(row["types"]) & {"Public", "Bank"}
    }
    if is_us_statutory:
        actual = {day: name for year in range(start.year - 1, end.year + 2)
                  for day, name in _us_statutory_days(year, observed=False).items()}
        if any(start <= day <= end and day not in national_dates and not any(
            candidate in national_dates and actual[candidate] == title
            for candidate in (day - _ONE_DAY, day + _ONE_DAY) if candidate in actual
        ) for day, title in statutory.items()):
            raise PublicFetchError("Nager.Date is missing a verified nationwide statutory holiday in this range.")
        names = actual | statutory
        clock_evidence = (
            "Deterministic pre-year cutoff (December 31 00:00 UTC before the target calendar year); "
            "recurring statutory U.S. federal calendar verified against Nager.Date. U.S. Code §6103(a)-(b) "
            "https://uscode.house.gov/us/usc/t5/s6103/ and OPM published calendar "
            "https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/. "
            "The date-based field excludes ad hoc and regional closures. Editions affected by the first "
            "Juneteenth preserve the calendar before and after the law's 2021 enactment."
        )
        license_text = ("U.S. statutory calendar facts (5 U.S.C. §6103); Nager.Date used for matching calendar dates. "
                        "https://github.com/nager/Nager.Date/blob/main/LICENSE")
        return PublicDataset(_federal_editions(start, end, names, preyear_day=31),
                             tuple(sources), license_text, clock_evidence)
    named_dates = {}

    def add_names(rows):
        for row in rows:
            name = row.get("localName") or row.get("name")
            if (row.get("global", row.get("nationalHoliday")) and "Public" in row["types"]
                    and isinstance(name, str) and name.strip()):
                named_dates.setdefault(_calendar_date(row["date"]), set()).add(name.strip())

    add_names(provider_rows)
    adjacent_years = []
    if not any(day < start for day in named_dates):
        adjacent_years.append(start.year - 1)
    if not any(day > end for day in named_dates):
        adjacent_years.append(end.year + 1)
    for year in adjacent_years:
        rows, source = _nager_year(year, country, fetch)
        add_names(rows)
        sources.append(source)
    fetched_at = datetime.now(UTC)
    if fetched_at >= _midnight(start, zone):
        raise PublicFetchError("The public calendar could not be verified ahead of the requested service day.")
    names = {day: " / ".join(sorted(titles)) for day, titles in named_dates.items()}
    try:
        rows = [
            _holiday_row(day, country, fetched_at, holiday_features(day, before, after, names))
            for day, before, after in statutory_proximity(_dates(start, end), names)
        ]
    except ValueError as error:
        raise PublicFetchError(str(error)) from error
    return PublicDataset(
        rows, tuple(sources), "Public calendar facts from Nager.Date; API source project MIT license. "
        "https://github.com/nager/Nager.Date/blob/main/LICENSE",
        "National public holidays from Nager.Date. Publication is anchored to capture of all needed "
        "responses, including adjacent years. The preceding and following holidays are distinct from the target day.",
    )


_WEATHER_FIELDS = {
    "temperature_2m_previous_day2": "°C",
    "precipitation_previous_day2": "mm",
    "wind_speed_10m_previous_day2": "km/h",
}
_S3_NAMESPACE = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_NOAA_HOURS = range(43, 54)


def _noaa_cycle(valid_at: datetime) -> datetime:
    latest = valid_at - timedelta(days=2)
    return latest.replace(hour=latest.hour // 6 * 6)


def _noaa_publication(run: datetime, fetch: HTTPFetcher) -> tuple[datetime, PublicResponse]:
    prefix = f"gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.sfluxgrbf"
    url = _url(_NOAA_HOST, "/", **{"list-type": 2, "prefix": prefix,
                                  "start-after": f"{prefix}042.grib2.idx", "max-keys": 22})
    body, response = _get(url, fetch)
    ns = _S3_NAMESPACE
    try:
        xml = body.decode("utf-8")
        if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
            raise PublicFetchError("NOAA public object metadata contains an unsupported XML declaration.")
        tree = ElementTree.fromstring(xml)
    except (UnicodeError, ElementTree.ParseError) as error:
        raise PublicFetchError("NOAA public object metadata is not valid XML.") from error
    if (tree.tag != f"{ns}ListBucketResult" or tree.findtext(f"{ns}Name") != "noaa-gfs-bdp-pds"
            or tree.findtext(f"{ns}Prefix") != prefix):
        raise PublicFetchError("NOAA public object metadata does not identify the requested forecast run.")
    required = {f"{prefix}{offset:03}.grib2" for offset in _NOAA_HOURS}
    published = {}
    for item in tree.findall(f"{ns}Contents"):
        key = item.findtext(f"{ns}Key")
        if key not in required:
            continue
        try:
            clock = datetime.fromisoformat(item.findtext(f"{ns}LastModified", ""))
        except ValueError as error:
            raise PublicFetchError("NOAA forecast object has no valid publication timestamp.") from error
        if clock.utcoffset() != timedelta(0) or not run < clock < run + _ONE_DAY or key in published:
            raise PublicFetchError("NOAA forecast object timestamp does not verify a timely first public copy.")
        published[key] = clock
    if published.keys() != required:
        raise PublicFetchError(f"NOAA publication evidence is incomplete for the {_iso(run)} GFS run.")
    return max(published.values()), response


def _weather_values(body: bytes, needed: set[datetime]) -> dict[datetime, tuple[float, float, float]]:
    data = _json(body, "Open-Meteo Previous Runs")
    if (not isinstance(data, dict) or type(data.get("utc_offset_seconds")) is not int
            or data["utc_offset_seconds"] != 0):
        raise PublicFetchError("Open-Meteo Previous Runs did not provide a verified UTC forecast series.")
    hourly = data.get("hourly")
    units = data.get("hourly_units")
    if (not isinstance(hourly, dict) or not isinstance(units, dict)
            or any(units.get(name) != unit for name, unit in _WEATHER_FIELDS.items())):
        raise PublicFetchError("Open-Meteo Previous Runs did not provide the requested forecast columns and units.")
    times = hourly.get("time")
    fields = [hourly.get(name) for name in _WEATHER_FIELDS]
    if not isinstance(times, list) or any(not isinstance(col, list) or len(col) != len(times) for col in fields):
        raise PublicFetchError("Open-Meteo Previous Runs returned inconsistent hourly arrays.")
    rows = {}
    for valid, *values in zip(times, *fields, strict=True):
        if not isinstance(valid, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:00", valid):
            raise PublicFetchError("Open-Meteo Previous Runs returned an invalid forecast target timestamp.")
        try:
            at = datetime.fromisoformat(valid).replace(tzinfo=UTC)
        except ValueError as error:
            raise PublicFetchError("Open-Meteo Previous Runs returned an invalid forecast target timestamp.") from error
        if at not in needed:
            continue
        if (at in rows or any(type(value) not in (int, float) or not -1e6 < value < 1e6 for value in values)
                or values[1] < 0 or values[2] < 0):
            raise PublicFetchError("Open-Meteo Previous Runs has missing, repeated or invalid archived forecast values.")
        rows[at] = tuple(values)
    if rows.keys() != needed:
        raise PublicFetchError("Open-Meteo Previous Runs does not have full hourly forecast coverage for the requested dates.")
    return rows


def _weather_forecast(inputs: EnrichmentInputs, fetch: HTTPFetcher) -> PublicDataset:
    if inputs.weather_provider == "gfs_archive":
        from ._gfs_archive import archived_gfs_forecast

        return archived_gfs_forecast(inputs, fetch)
    if type(inputs.date_start) is date and inputs.date_start < _FORECAST_ARCHIVE_START:
        raise PublicFetchError(f"Requested dates predate the verified forecast archive cutoff ({_FORECAST_ARCHIVE_START}).")
    start, end = _range(inputs, _FORECAST_MAX_TARGET_DAYS)
    if any(type(value) not in (float, int) or not -limit <= value <= limit
           for value, limit in ((inputs.latitude, 90), (inputs.longitude, 180))):
        raise PublicFetchError("Verified latitude and longitude are required for an archived weather forecast.")
    try:
        zone = ZoneInfo(inputs.timezone) if inputs.timezone != "UTC" else UTC
    except (TypeError, ValueError, ZoneInfoNotFoundError) as error:
        raise PublicFetchError("Weather forecast timezone must be a recognized IANA timezone.") from error
    days = list(_dates(start, end))
    day_clocks = [_midnight(day, zone).astimezone(UTC) for day in (*days, end + _ONE_DAY)]
    if any(clock.minute or clock.second for clock in day_clocks):
        raise PublicFetchError("This hourly forecast does not align with the requested local midnight boundary.")
    intervals = {}
    for day, left, right in zip(days, day_clocks[:-1], day_clocks[1:], strict=True):
        hours = int((right - left) / _ONE_HOUR)
        if not 23 <= hours <= 25:
            raise PublicFetchError("Weather forecast day does not contain an expected number of hourly intervals.")
        intervals[day] = [left + hour * _ONE_HOUR for hour in range(hours + 1)]
    needed = {clock for interval in intervals.values() for clock in interval}
    utc_start = min(needed).date()
    needed_by_chunk: dict[int, set[datetime]] = {}
    for clock in needed:
        chunk = (clock.date() - utc_start).days // _FORECAST_REQUEST_DAYS
        needed_by_chunk.setdefault(chunk, set()).add(clock)
    hourly = {}
    forecast_sources = []
    for chunk, hours in sorted(needed_by_chunk.items()):
        chunk_start = utc_start + timedelta(days=chunk * _FORECAST_REQUEST_DAYS)
        url = _url(_WEATHER_HOST, "/v1/forecast", latitude=inputs.latitude, longitude=inputs.longitude,
                   hourly=",".join(_WEATHER_FIELDS), start_date=chunk_start, end_date=max(hours).date(),
                   timezone="GMT", models="ncep_gfs013", cell_selection="nearest", elevation="nan")
        body, forecast_source = _get(url, fetch)
        hourly.update(_weather_values(body, hours))
        forecast_sources.append(forecast_source)
    runs = sorted({_noaa_cycle(valid) for valid in needed})
    with ThreadPoolExecutor(max_workers=8) as pool:
        receipts = list(pool.map(lambda run: _noaa_publication(run, fetch), runs))
    release_by_run = {run: publication for run, (publication, _) in zip(runs, receipts, strict=True)}
    rows = []
    for day, hours in intervals.items():
        issued_at = max(release_by_run[_noaa_cycle(valid)] for valid in hours)
        if issued_at >= hours[0] or issued_at > datetime.now(UTC):
            raise PublicFetchError(f"The NOAA public forecast inputs are not verified before target day {day}.")
        temperatures = [hourly[valid][0] for valid in hours[:-1]]
        rows.append({
            "forecast_target_date": day.isoformat(), "issued_at": _iso(issued_at),
            "forecast_lead_hours": round((hours[0] - issued_at) / _ONE_HOUR, 6),
            "temp_max_forecast": max(temperatures), "temp_min_forecast": min(temperatures),
            # Open-Meteo precipitation is one-hour backward accumulation.
            "precip_sum_forecast": math.fsum(hourly[valid][1] for valid in hours[1:]),
            "wind_max_forecast": max(hourly[valid][2] for valid in hours[:-1]),
            "availability_basis": "known_in_advance",
        })
    return PublicDataset(
        rows, (*forecast_sources, *(receipt for _, receipt in receipts)),
        "Open-Meteo data CC BY 4.0 https://open-meteo.com/en/licence, sourced from the NOAA/NCEP GFS public archive. "
        "The unauthenticated hosted API is for non-commercial use under https://open-meteo.com/en/pricing.",
        "NOAA's public GFS mirror object clocks verify the latest upstream inputs for the archived Open-Meteo "
        "ncep_gfs013 Previous Runs 48-hour minimum model lead. `issued_at` uses the maximum S3 LastModified "
        "from original GFS surface flux objects at +43 to +53 hours for each latest eligible UTC 6-hour cycle. "
        "It is a conservative public upstream availability cutoff for the daily aggregate. "
        "Historical Open-Meteo HTTP publication instants are not present in this API. The forecast lead column "
        "counts hours from this UTC cutoff to the local target date start. Temperature and wind use hourly "
        "samples before the next midnight. Precipitation sums hourly backward accumulations through next midnight. "
        "https://open-meteo.com/en/docs/previous-runs-api https://registry.opendata.aws/noaa-gfs-bdp-pds/ "
        "https://github.com/open-meteo/open-meteo/blob/2518fbfb5eb15d97d59cc6559c4c3618ccc8338e/Sources/App/Helper/OmFileSplitter.swift#L373",
    )


def _macro_indicator(inputs: EnrichmentInputs, fetch: HTTPFetcher) -> PublicDataset:
    start, end = _range(inputs, 9_132)
    if start < _ECB_FRAMEWORK_START:
        raise PublicFetchError(f"Requested dates predate the verified ECB publication regime ({_ECB_FRAMEWORK_START}).")
    series = (inputs.macro_series or "").strip().upper().removeprefix("ECB:").removeprefix("EXR.")
    if re.fullmatch(r"[A-Z]{3}", series):
        series = f"D.{series}.EUR.SP00.A"
    if not re.fullmatch(r"D\.[A-Z]{3}\.EUR\.SP00\.A", series) or series == "D.EUR.EUR.SP00.A":
        raise PublicFetchError("Supply a daily ECB euro reference exchange rate series with verified publication policy (D.CCY.EUR.SP00.A).")
    lag = inputs.publication_lag_days
    if type(lag) is not int or not 1 <= lag <= 30:
        raise PublicFetchError("ECB publication_lag_days must be an integer between 1 and 30.")
    # Later quotes prove that the applicable corrections window already closed.
    extension = end + timedelta(days=14)
    url = _url(_ECB_HOST, f"/service/data/EXR/{series}", startPeriod=start, endPeriod=extension, format="csvdata")
    body, response = _get(url, fetch)
    observed = {}
    try:
        records = csv.DictReader(io.StringIO(body.decode("utf-8-sig"), newline=""), strict=True)
        header = records.fieldnames or []
        if len(set(header)) != len(header) or not {"KEY", "TIME_PERIOD", "OBS_VALUE", "OBS_STATUS"} <= set(header):
            raise PublicFetchError("ECB CSV did not provide a unique series key, observation date, value and status.")
        for record in records:
            day = _calendar_date(record["TIME_PERIOD"])
            if (record.get("KEY") != f"EXR.{series}" or record.get("OBS_STATUS") != "A"
                    or not start <= day <= extension or day.weekday() >= 5 or day in observed):
                raise PublicFetchError("ECB returned a conflicting, non-normal or duplicate FX reference quote.")
            value = float(record["OBS_VALUE"])
            if not math.isfinite(value) or value <= 0:
                raise PublicFetchError("ECB returned an invalid FX reference quote.")
            observed[day] = value
    except PublicFetchError:
        raise
    except (UnicodeError, ValueError, TypeError, csv.Error) as error:
        raise PublicFetchError("ECB returned invalid FX reference CSV data.") from error
    timeline = sorted(observed)
    if not timeline or timeline[0] > end or timeline[-1] <= end:
        raise PublicFetchError("ECB returned no requested quote or its following public TARGET quote is unavailable.")
    rows = [
        {"observation_date": day.isoformat(), "series_id": f"EXR.{series}", "macro_value": observed[day],
         "published_at": _iso(_midnight(max(day + timedelta(days=lag), following + _ONE_DAY))),
         "availability_basis": "after_close"}
        for day, following in zip(timeline, timeline[1:]) if day <= end
    ]
    return PublicDataset(
        rows, (response,), "ECB statistical reuse policy (source attribution required) "
        "https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html",
        "ECB euro reference quotes are released on TARGET business days around 16:00 CET, with corrections "
        "allowed through release of the following rate for the same currency. `published_at` is the conservative "
        "UTC cutoff after the following observed quote's whole UTC day and no earlier than the configured "
        "calendar-day lag. These are latest official reference values with their corrections window closed. "
        "https://www.ecb.europa.eu/press/pr/date/2015/html/pr151207.en.html "
        "https://www.ecb.europa.eu/stats/pdf/exchange/Frameworkfortheeuroforeignexchangereferencerates.en.pdf",
    )


# Extensions register an explicit field contract and use the same bounded fetch seam.
CONNECTORS: dict[str, ConnectorSpec] = {
    "public_holidays": ConnectorSpec(
        ("Nager.Date", "Nager Date", _NAGER_HOST, _NAGER_V4_HOST, "5 U.S.C. §6103", "U.S. statutory federal holidays"),
        ("calendar_date", "country_code"), "published_at",
        ("holiday_name", "is_public_holiday", "prev_holiday_name", "days_since_prev_holiday",
         "next_holiday_name", "days_until_next_holiday"),
        "known_in_advance", "calendar_date", _public_holidays,
    ),
    "weather_forecast": ConnectorSpec(
        ("Open-Meteo", "Open Meteo", "open-meteo.com", _WEATHER_HOST, "Open-Meteo Historical Forecast",
         "historical-forecast-api.open-meteo.com", "NOAA", "NOAA NCEP GFS", _NOAA_HOST),
        ("forecast_target_date",), "issued_at", ("forecast_lead_hours", "temp_max_forecast", "temp_min_forecast",
                                                "precip_sum_forecast", "wind_max_forecast"),
        "known_in_advance", "forecast_target_date", _weather_forecast,
    ),
    "macro_indicator": ConnectorSpec(
        ("ECB", "ECB FX", "European Central Bank", _ECB_HOST, "EXR"),
        ("observation_date", "series_id"), "published_at", ("macro_value",), "after_close", "observation_date",
        _macro_indicator,
    ),
}


def connector_spec(connector: str, *, holiday_provider: str | None = None) -> ConnectorSpec:
    spec = CONNECTORS[connector]
    if connector == "public_holidays" and holiday_provider == "us_opm":
        return replace(spec, source_aliases=("Office of Personnel Management", "OPM", OPM_HOST, "5 U.S.C. §6103"),
                       feature_cols=(*spec.feature_cols, "days_since_public_holiday", "days_until_public_holiday"))
    return spec
