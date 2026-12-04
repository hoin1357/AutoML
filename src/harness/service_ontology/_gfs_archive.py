"""Fetch genuine NOAA GFS cycles and verify their original public availability."""

from __future__ import annotations

import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from functools import partial
from xml.etree import ElementTree
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ._public_connectors import (
    _GFS_POINT_HOST, _NOAA_HOST, _ONE_DAY, _ONE_HOUR, _S3_NAMESPACE, _dates, _get,
    _iso, _json, _midnight, _range, _url, EnrichmentInputs, HTTPFetcher, PublicDataset,
    PublicFetchError, PublicResponse,
)


_PRODUCT = "noaa-gfs-forecast"
_POINT_URL = f"https://{_GFS_POINT_HOST}/v1/forecasts"
_ARCHIVE_FIRST_RUN = datetime(2021, 5, 1, tzinfo=UTC)
_VARIABLES = {
    "temperature_2m": "degree_Celsius",
    "precipitation_surface": "kg m-2 s-1",
    "wind_u_10m": "m s-1",
    "wind_v_10m": "m s-1",
}
_SIX_HOURS = 6 * _ONE_HOUR


class _IncompleteRun(PublicFetchError):
    """An earlier cycle may cover genuinely missing or late original inputs."""


@dataclass(frozen=True)
class _ForecastDay:
    day: date
    start: datetime
    end: datetime
    run: datetime

    @property
    def hours(self) -> list[datetime]:
        return [self.start + offset * _ONE_HOUR for offset in range((self.end - self.start) // _ONE_HOUR + 1)]


def _retry_get(url: str, fetch: HTTPFetcher, *, post_data: bytes | None = None, pace=None):
    for attempt in range(4):
        try:
            if pace is not None:
                pace()
            return _get(url, fetch, post_data=post_data)
        except PublicFetchError as error:
            transient = (error.status_code in {408, 429, 500, 502, 503, 504}
                         or (error.status_code is None and isinstance(error.__cause__, OSError)))
            if attempt == 3 or not transient:
                raise
            delay = 2 ** attempt
            if error.retry_after:
                try:
                    delay = max(delay, int(error.retry_after))
                except ValueError:
                    try:
                        retry_at = parsedate_to_datetime(error.retry_after)
                    except (TypeError, ValueError):
                        pass
                    else:
                        if retry_at.tzinfo is not None:
                            delay = max(delay, (retry_at - datetime.now(UTC)).total_seconds())
            if delay > 60:
                raise
            time.sleep(delay + random.uniform(0.25, 0.75))


def _gfs_publication(item: _ForecastDay, fetch: HTTPFetcher) -> tuple[datetime, PublicResponse]:
    run = item.run
    first = (item.start - run) // _ONE_HOUR
    last = (item.end - run) // _ONE_HOUR
    prefix = f"gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.0p25.f"
    url = _url(_NOAA_HOST, "/", **{
        "list-type": 2, "prefix": prefix, "start-after": f"{prefix}{first - 1:03}.idx",
        "max-keys": 2 * (last - first + 1),
    })
    body, response = _retry_get(url, fetch)
    ns = _S3_NAMESPACE
    try:
        xml = body.decode("utf-8")
        if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
            raise ValueError("unsupported XML declaration")
        tree = ElementTree.fromstring(xml)
    except (UnicodeError, ValueError, ElementTree.ParseError) as error:
        raise PublicFetchError("NOAA public object metadata is not valid XML.") from error
    if (tree.tag != f"{ns}ListBucketResult" or tree.findtext(f"{ns}Name") != "noaa-gfs-bdp-pds"
            or tree.findtext(f"{ns}Prefix") != prefix):
        raise PublicFetchError("NOAA public object metadata does not identify the requested forecast run.")
    required = {f"{prefix}{offset:03}" for offset in range(first, last + 1)}
    clocks = {}
    for entry in tree.findall(f"{ns}Contents"):
        key = entry.findtext(f"{ns}Key")
        if key not in required:
            continue
        try:
            clock = datetime.fromisoformat(entry.findtext(f"{ns}LastModified", ""))
        except ValueError as error:
            raise PublicFetchError("NOAA forecast object has no valid publication timestamp.") from error
        if key in clocks or clock.utcoffset() != timedelta(0) or clock <= run:
            raise PublicFetchError("NOAA returned a duplicate object or invalid publication clock.")
        if clock >= min(run + _ONE_DAY, item.start, datetime.now(UTC)):
            raise _IncompleteRun(f"NOAA GFS {item.day} input was not published before its target day.")
        clocks[key] = clock
    if clocks.keys() != required:
        raise _IncompleteRun(f"NOAA GFS {item.day} is missing original objects from its forecast run.")
    return max(clocks.values()), response


def _point_result(result, item: _ForecastDay, location) -> dict[str, float]:
    metadata = result.get("dataProduct")
    point = result.get("point")
    variables = result.get("variables")
    forecasts = result.get("forecasts")
    if (not isinstance(metadata, dict) or metadata.get("id") != _PRODUCT or not isinstance(point, dict)
            or point.get("requested") != location or point.get("method") != "nearest"
            or not isinstance(result.get("snapshotId"), str)
            or not isinstance(variables, dict)
            or {name: value.get("unit") for name, value in variables.items() if isinstance(value, dict)} != _VARIABLES
            or not isinstance(forecasts, list) or len(forecasts) != 1 or not isinstance(forecasts[0], dict)):
        raise PublicFetchError(f"GFS point response metadata is invalid for {item.day}.")
    selected = point.get("selected")
    if (not isinstance(selected, dict) or any(type(selected.get(key)) not in {int, float} for key in location)
            or not abs(selected["latitude"] - location["latitude"]) <= 0.12500001
            or not abs((selected["longitude"] - location["longitude"] + 180) % 360 - 180) <= 0.12500001):
        raise PublicFetchError(f"GFS did not identify the nearest source grid point for {item.day}.")
    forecast = forecasts[0]
    hours = item.hours
    if (forecast.get("initTime") != _iso(item.run) or forecast.get("validTimes") != [_iso(hour) for hour in hours]
            or forecast.get("leadTimeHours") != [(hour - item.run) // _ONE_HOUR for hour in hours]):
        raise PublicFetchError(f"GFS point response did not identify the exact run and hourly bounds for {item.day}.")
    data = forecast.get("data")
    if (not isinstance(data, dict) or data.keys() != _VARIABLES.keys()
            or any(not isinstance(values, list) or len(values) != len(hours) for values in data.values())):
        raise PublicFetchError(f"GFS point response returned invalid forecast arrays for {item.day}.")
    if any(value is None for values in data.values() for value in values):
        raise _IncompleteRun(f"GFS point archive has missing forecasts for {item.day}.")
    if (any(type(value) not in {int, float} or not -1e6 < value < 1e6
            for values in data.values() for value in values)
            or any(value < 0 for value in data["precipitation_surface"])):
        raise PublicFetchError(f"GFS point archive has invalid forecast values for {item.day}.")
    temperatures = data["temperature_2m"][:-1]
    winds = zip(data["wind_u_10m"][:-1], data["wind_v_10m"][:-1], strict=True)
    return {
        "temp_max_forecast": max(temperatures),
        "temp_min_forecast": min(temperatures),
        "precip_sum_forecast": math.fsum(data["precipitation_surface"][1:]) * 3_600,
        "wind_max_forecast": max(math.hypot(u, v) for u, v in winds) * 3.6,
    }


def _point_batch(items: tuple[_ForecastDay, ...], *, location, fetch: HTTPFetcher, pace):
    by_key = {item.day.isoformat(): item for item in items}
    queries = [{
        "queryId": key, "dataProductId": _PRODUCT, "location": location, "variables": list(_VARIABLES),
        "initTime": _iso(item.run), "validTimeStart": _iso(item.start),
        "validTimeEnd": _iso(item.end + _ONE_HOUR),
    } for key, item in by_key.items()]
    request = json.dumps({"queries": queries}, separators=(",", ":")).encode("ascii")
    try:
        body, receipt = _retry_get(_POINT_URL, fetch, post_data=request, pace=pace)
    except PublicFetchError as error:
        if error.status_code != 404:
            raise
        if len(items) == 1:
            return set(items), {}, []
        middle = len(items) // 2
        missing_a, data_a, receipts_a = _point_batch(items[:middle], location=location, fetch=fetch, pace=pace)
        missing_b, data_b, receipts_b = _point_batch(items[middle:], location=location, fetch=fetch, pace=pace)
        return missing_a | missing_b, data_a | data_b, receipts_a + receipts_b
    payload = _json(body, "Dynamical NOAA GFS")
    results = payload.get("results") if isinstance(payload, dict) else None
    if (not isinstance(results, list) or len(results) != len(by_key)
            or any(not isinstance(result, dict) for result in results)
            or [result.get("queryId") for result in results] != list(by_key)):
        raise PublicFetchError("GFS point batch response did not identify all requested forecast days.")
    missing, values = set(), {}
    for result in results:
        item = by_key[result["queryId"]]
        try:
            values[item] = _point_result(result, item, location)
        except _IncompleteRun:
            missing.add(item)
    return missing, values, [receipt]


def archived_gfs_forecast(inputs: EnrichmentInputs, fetch: HTTPFetcher) -> PublicDataset:
    start, end = _range(inputs, 3_660)
    location = {"latitude": inputs.latitude, "longitude": inputs.longitude}
    if any(type(value) not in (float, int) or not -limit <= value <= limit
           for value, limit in zip(location.values(), (90, 180), strict=True)):
        raise PublicFetchError("Verified latitude and longitude are required for an archived weather forecast.")
    try:
        zone = ZoneInfo(inputs.timezone) if inputs.timezone != "UTC" else UTC
    except (TypeError, ValueError, ZoneInfoNotFoundError) as error:
        raise PublicFetchError("Weather forecast timezone must be a recognized IANA timezone.") from error
    pending = [
        _ForecastDay(day, _midnight(day, zone).astimezone(UTC), _midnight(day + _ONE_DAY, zone).astimezone(UTC),
                     _midnight(day - _ONE_DAY))
        for day in _dates(start, end)
    ]
    if (pending[0].run < _ARCHIVE_FIRST_RUN
            or any(item.start.minute or item.end.minute
                   or not 23 <= (item.end - item.start) / _ONE_HOUR <= 25 for item in pending)):
        raise PublicFetchError("Requested local dates are outside the hourly alignment or GFS archive start.")
    rate_lock = threading.Lock()
    next_request = 0.0

    def pace():
        nonlocal next_request
        with rate_lock:
            delay = next_request - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            next_request = time.monotonic() + 0.4

    def publication(item):
        try:
            return _gfs_publication(item, fetch)
        except _IncompleteRun:
            return None

    rows, point_receipts, publication_receipts = {}, [], []
    with ThreadPoolExecutor(max_workers=6) as points, ThreadPoolExecutor(max_workers=12) as publications:
        for _ in range(5):
            if not pending:
                break
            missing = set()
            batch = partial(_point_batch, location=location, fetch=fetch, pace=pace)
            batches = (tuple(pending[idx:idx + 10]) for idx in range(0, len(pending), 10))
            for unavailable, values, receipts in points.map(batch, batches):
                point_receipts.extend(receipts)
                missing.update(unavailable)
                for item, result in zip(values, publications.map(publication, values), strict=True):
                    if result is None:
                        missing.add(item)
                        continue
                    issued_at, receipt = result
                    publication_receipts.append(receipt)
                    rows[item.day] = {
                        "forecast_target_date": item.day.isoformat(), "issued_at": _iso(issued_at),
                        "forecast_lead_hours": round((item.start - issued_at) / _ONE_HOUR, 6),
                        **values[item], "availability_basis": "known_in_advance",
                    }
            pending = [replace(item, run=item.run - _SIX_HOURS) for item in sorted(missing, key=lambda item: item.day)]
            if pending and pending[0].run < _ARCHIVE_FIRST_RUN:
                break
    if pending:
        raise PublicFetchError(f"GFS archive has no complete, published run for {len(pending)} requested day(s), "
                               f"including {pending[0].day}.")
    return PublicDataset(
        [rows[day] for day in sorted(rows)], tuple(point_receipts + publication_receipts),
        "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. NOAA/NWS/NCEP GFS via dynamical.org.",
        "Uses archived NOAA GFS forecasts at the closest 0.25-degree grid point via Dynamical's point API. "
        "Selects the 00 UTC cycle of the preceding date, with up to four earlier 6-hour cycles if inputs are missing "
        "or timely publication is unverified. The response must match the exact model initialization and local-day "
        "forecast hours, including the next midnight hourly accumulation. issued_at is the latest S3 LastModified "
        "among the required original NOAA 0.25-degree GRIB objects, a conservative upstream availability cutoff. "
        "Temperature uses hourly samples in degrees Celsius, precipitation integrates the hourly rates in millimeters, "
        "and wind is the maximum hourly 10-meter speed in kilometers per hour. "
        "https://dynamical.org/catalog/noaa-gfs-forecast/ https://dynamical.org/api/ "
        "https://registry.opendata.aws/noaa-gfs-bdp-pds/",
    )
