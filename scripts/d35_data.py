"""Release one chronological CTA wave and attach only eligible public data."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from random import uniform
from datetime import UTC, date, datetime, time, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore, Lock
from time import monotonic, sleep
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from harness.service_ontology._public_connectors import PublicFetchError, fetch_https
from harness.service_ontology.catalog import ServiceOntology
from harness.service_ontology.enrichment import enrich_ontology, export_enriched_asof_csv


SOURCE = "https://data.cityofchicago.org/api/views/6iiy-9s97/rows.csv?accessType=DOWNLOAD"
METADATA = "https://data.cityofchicago.org/api/views/6iiy-9s97"
CITATION = "Chicago Transit Authority. CTA - Ridership - Daily Boarding Totals. City of Chicago Data Portal."
TERMS = "https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html"
CTA_SCHEDULE = "https://www.transitchicago.com/schedules/"
CTA_METHODOLOGY = "https://www.transitchicago.com/assets/1/6/Monthly_Ridership_2024-02.pdf#page=3"
OPM = "https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/"
GFS = "https://registry.opendata.aws/noaa-gfs-bdp-pds/"
ZONE = ZoneInfo("America/Chicago")
FIRST = date(2022, 1, 1)
RAW_FIELDS = ("service_date", "day_type", "bus", "rail_boardings", "total_rides")
CALENDAR_FEATURES = ("weekday", "month", "day_of_year_sin", "day_of_year_cos", "is_weekend")
HOLIDAY_FEATURES = ("is_public_holiday", "days_since_public_holiday", "days_until_public_holiday")
WEATHER_FEATURES = ("temp_max_forecast", "temp_min_forecast", "precip_sum_forecast", "wind_max_forecast")
CALENDAR_FIELDS = ("service_date", "origin", "target_on", *CALENDAR_FEATURES)
SETTLEMENT = "사후 정정 이력 미보유 — 보수적 시점 가정 기반 검증"
SETTLEMENT_RULE = "The decision is 17:00 America/Chicago on D−1. Outcomes and bus observations are assumed settled at 00:00 local on D+3 and are eligible only strictly before each decision origin."


def date_range(start, end):
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def wave_dates(wave):
    year = 2022 + wave
    return date(year if wave > 1 else 2022, 1, 1), date(year, 9, 1), date(year, 12, 31)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(path, wave_dir, *, rows=None):
    result = {"path": path.relative_to(wave_dir).as_posix(), "sha256": digest(path), "bytes": path.stat().st_size}
    if rows is not None:
        result["rows"] = rows
    return result


def persist(path, content):
    """Allow an exact retry without overwriting a committed input."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing immutable wave input differs: {path}")
        return
    with path.open("xb") as stream:
        stream.write(content)


def save_json(path, data):
    persist(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_bytes(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def export_date(value):
    for pattern in ("%m/%d/%Y", "%m/%d/%Y %I:%M:%S %p", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            pass
    raise ValueError(f"Unexpected CTA date format: {value!r}")


def release_export(stream, last):
    """Hash the official response in custody. Decode outcome fields only through this wave."""
    original = hashlib.sha256()
    size = 0
    rows = {}
    for index, line in enumerate(stream):
        original.update(line)
        size += len(line)
        if size > 10_000_000:
            raise ValueError("CTA response exceeds input limit")
        if index == 0:
            fields = next(csv.reader([line.decode("utf-8-sig")]))
            if tuple(fields) != RAW_FIELDS:
                raise ValueError(f"Unexpected CTA export columns: {fields}")
            continue
        if not line.strip():
            continue
        date_token = line.split(b",", 1)[0].decode("ascii").strip('"')
        day = export_date(date_token)
        if not FIRST <= day <= last:
            continue
        values = next(csv.reader([line.decode("utf-8")]))
        row = dict(zip(RAW_FIELDS, values, strict=True))
        bus, rail, total = (int(row[key]) for key in RAW_FIELDS[2:])
        if day in rows or row["day_type"] not in {"W", "A", "U"} or min(bus, rail) < 0 or total != bus + rail:
            raise ValueError(f"Inconsistent or duplicate daily source row: {day}")
        rows[day] = {"service_date": day.isoformat(), "day_type": row["day_type"],
                     "bus": bus, "rail_boardings": rail, "total_rides": total}
    expected = date_range(FIRST, last)
    if sorted(rows) != expected:
        missing = sorted(set(expected) - rows.keys())
        raise ValueError(f"Incomplete source coverage, missing {len(missing)} dates: {missing[:10]}")
    return [rows[day] for day in expected], {"sha256": original.hexdigest(), "bytes": size}


def download_release(last):
    req = Request(SOURCE, headers={"User-Agent": "LivingOntologyCaseStudy/1.0", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=60) as response:
        if (response.geturl() != SOURCE or response.status != 200
                or response.headers.get("Content-Encoding", "identity").lower() != "identity"):
            raise ValueError("Unexpected City of Chicago export response")
        rows, fingerprint = release_export(response, last)
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != fingerprint["bytes"]:
            raise ValueError("CTA export ended before the advertised byte count")
        return rows, {**fingerprint, "url": SOURCE, "fetched_at_utc": datetime.now(UTC).isoformat(),
                      "etag": response.headers.get("ETag"), "license": TERMS, "citation": CITATION,
                      "verification": "SHA-256 of the official HTTPS CSV response; no publisher digest was supplied."}


def calendar_row(day):
    origin = datetime.combine(day - timedelta(days=1), time(17), ZONE).astimezone(UTC)
    target = datetime.combine(day + timedelta(days=3), time(), ZONE).astimezone(UTC)
    length = (date(day.year + 1, 1, 1) - date(day.year, 1, 1)).days
    angle = math.tau * (day.timetuple().tm_yday - 1) / length
    return {"service_date": day.isoformat(), "origin": origin.isoformat(), "target_on": target.isoformat(),
            "weekday": day.weekday(), "month": day.month, "day_of_year_sin": math.sin(angle),
            "day_of_year_cos": math.cos(angle), "is_weekend": int(day.weekday() >= 5)}


def gap(gap_id, description, category, source, clock, columns, *, reference_id=None):
    return {"gap_id": gap_id, "description": description, "affected_entities": ["service_day"],
            "resolution": "service_operator", "data_category": category, "required_source": source,
            "join_keys": ["service_date"], "required_columns": ["service_date", clock, *columns],
            "required_timestamp_column": clock, "expected_cadence": "Daily or at each published update.",
            "reference_id": reference_id}


def base_ontology(table):
    definitions = {
        "service_date": ("date", "Local service calendar date.", "known_in_advance"),
        "origin": ("timestamp", "Forecast decision instant at 17:00 local on D−1.", "known_in_advance"),
        "target_on": ("timestamp", "Assumed outcome settlement instant at 00:00 local on D+3.", "known_in_advance"),
        "rail_boardings": ("integer", "Daily CTA rail passenger boardings. Forecast outcome only.", "after_outcome"),
        "bus": ("integer", "Daily bus boardings. A settled historical input only from Wave 2.", "after_outcome"),
        "total_rides": ("integer", "Bus plus rail boardings. Excluded from every predictor view.", "after_outcome"),
        "day_type": ("categorical", "W/A/U in the released CSV. Audit only; exact dated schedule editions are unavailable.", "unknown"),
        "weekday": ("integer", "Local day of week, Monday = 0.", "known_in_advance"),
        "month": ("integer", "Calendar month, January = 1.", "known_in_advance"),
        "day_of_year_sin": ("float", "Sine transform of leap-aware annual calendar position.", "known_in_advance"),
        "day_of_year_cos": ("float", "Cosine transform of leap-aware annual calendar position.", "known_in_advance"),
        "is_weekend": ("integer", "One when the local weekday is Saturday or Sunday.", "known_in_advance"),
    }
    properties = []
    for name, (data_type, meaning, availability) in definitions.items():
        prop = dict(name=name, data_type=data_type, meaning=meaning, availability=availability)
        if name in RAW_FIELDS:
            prop["sources"] = [{"table_id": table["table_id"], "column": name}]
        else:
            prop.update(derived_from=[{"entity_id": "service_day", "property": "service_date"}], transformation=meaning)
        properties.append(prop)
    return ServiceOntology.model_validate({
        "service_id": "D35", "service_name": "Chicago CTA daily rail boardings",
        "scope": "Next-day systemwide rail boarding forecast for human review before the service day.",
        "inventory": [table], "entities": [{"entity_id": "service_day", "description": "Systemwide service day.",
            "grain": "One row per CTA systemwide Chicago local service date.", "status": "materialized",
            "key": ["service_date"], "properties": properties}],
        "external_references": [
            {"reference_id": "us-federal-holidays", "name": "OPM statutory federal holidays", "url": OPM,
             "status": "candidate", "connector": "public_holidays", "rationale": "Known-ahead calendar covariates.",
             "base_entity": "service_day", "left_on": ["service_date"], "right_on": ["calendar_date"],
             "join_or_blocker": "Confirm statutory coverage and attach by date and publication time."},
            {"reference_id": "chicago-weather", "name": "NOAA Chicago point forecast archive", "url": GFS,
             "status": "reference_only", "connector": "weather_forecast", "rationale": "Weather forecast as issued before the origin.",
             "base_entity": "service_day", "left_on": ["service_date"], "right_on": ["forecast_target_date"],
             "join_or_blocker": "Await verified archived forecast coverage and original publication evidence."},
        ],
        "gaps": [
            gap("holiday-calendar", "Verify federal holiday coverage independently of CTA service calendars.",
                "historical_archive", "U.S. OPM federal calendar", "published_at", list(HOLIDAY_FEATURES),
                reference_id="us-federal-holidays"),
            gap("weather-forecast", "Obtain historical forecasts that were issued before the forecast decision.",
                "historical_archive", "Chicago NOAA GFS archived weather forecasts", "issued_at", list(WEATHER_FEATURES)),
            gap("bus-history", "Verify a strictly lagged daily systemwide bus observation feed for transfer context.",
                "internal_snapshot", "CTA settled daily bus boarding feed", "bus_published_at", ["bus"]),
            gap("maintenance-events", "Connect contemporaneously known rail work and event notices.",
                "realtime_stream", "Planned rail maintenance and event logs", "available_at", ["notice_type", "planned_start"]),
        ],
        "actions": [{"action_id": "review-next-day-forecast", "description": "Human review of the next-day forecast and uncertainty.",
                     "entity_id": "service_day", "required_properties": ["service_date", "origin"],
                     "kind": "read_only_review", "required_permission": "service_operator", "provenance": [CITATION]}],
    })


def source_table(raw_receipt):
    return {"table_id": "cta_daily", "source_url": SOURCE, "asset": raw_receipt["path"],
            "table": "CTA - Ridership - Daily Boarding Totals", "status": "profiled",
            "grain": "One row per CTA systemwide Chicago local service date.",
            "rows": raw_receipt["rows"], "sha256": raw_receipt["sha256"], "license": TERMS,
            "columns": [{"name": name, "data_type": dtype, "meaning": meaning, "nullable": False}
                        for name, dtype, meaning in zip(RAW_FIELDS, ("date", "categorical", "integer", "integer", "integer"),
                            ("Local calendar date", "Weekday, Saturday, Sunday or holiday", "Bus boardings", "Rail boardings",
                             "Arithmetic sum of bus and rail boardings"), strict=True)]}


def profile(root, wave):
    wave_dir = root / f"wave-{wave}"
    raw_path = wave_dir / "private" / "released.csv"
    source_path = wave_dir / "private" / "export-receipt.json"
    if wave > 1:
        previous_wave = root / f"wave-{wave - 1}"
        if not all((previous_wave / name).is_file() for name in (
                "input-seal.json", "wave-result.json", "customer-assessment.json", "customer-assessment-receipt.json")):
            raise ValueError("The previous wave must finish evaluation and customer assessment before releasing new outcomes")
    start, boundary, last = wave_dates(wave)
    if source_path.exists():
        rows, source = csv_rows(raw_path), read_json(source_path)
        if digest(raw_path) != source["released"]["sha256"]:
            raise ValueError("Released source partition changed")
    else:
        rows, source = download_release(last)
        if wave > 1:
            previous = root / f"wave-{wave - 1}" / "private" / "released.csv"
            expected = csv_bytes(RAW_FIELDS, [row for row in rows if row["service_date"] < start.isoformat()])
            if expected != previous.read_bytes():
                raise ValueError("Official source revised a previously committed outcome; a migration is required")
        persist(raw_path, csv_bytes(RAW_FIELDS, rows))
        source["released"] = receipt(raw_path, wave_dir, rows=len(rows))
        source["outside_released_dates"] = "Custody stream hashes bytes and inspects date membership only. No results outside this wave were decoded or saved."
        save_json(source_path, source)
    days = date_range(FIRST, last)
    if [row["service_date"] for row in rows] != [day.isoformat() for day in days]:
        raise ValueError("Released partition does not match the exact wave dates")
    persist(wave_dir / "calendar-base.csv", csv_bytes(CALENDAR_FIELDS, map(calendar_row, days)))
    table = source_table(source["released"])
    ontology = base_ontology(table).model_dump(mode="json")
    save_json(wave_dir / "ontology-profile.json", {
        "service_id": ontology["service_id"], "service_name": ontology["service_name"],
        "source": {"citation": CITATION, "metadata_url": METADATA, "download_url": SOURCE},
        "coverage": {"start": FIRST.isoformat(), "end": last.isoformat(), "rows": len(rows),
                     "development_end": (boundary - timedelta(days=1)).isoformat()},
        "constraints": [SETTLEMENT, SETTLEMENT_RULE, "No same-day bus, total rides, or CSV day type predictors."],
        "inventory": [table], "base_entity": "service_day", "reference_template": ontology["external_references"],
        "gap_template": ontology["gaps"], "base_ontology": ontology,
    })


def candidate_catalog(root, wave, profile_doc):
    path = root / "wave-1" / "ontology-base.json"
    graph = ServiceOntology.model_validate(read_json(path)).model_dump(mode="json")
    original = read_json(root / "wave-1" / "ontology-profile.json")["base_ontology"]
    if graph["inventory"] != original["inventory"]:
        raise ValueError("Approved ontology must retain the verified first-party inventory")
    graph["inventory"] = profile_doc["inventory"]
    refs = {ref["reference_id"]: ref for ref in graph["external_references"]}
    gaps = {item["gap_id"]: item for item in graph["gaps"]}
    template_refs = {ref["reference_id"]: ref for ref in original["external_references"]}
    if (set(refs) != set(template_refs) or any(
            ref.get(key) != template_refs[identifier].get(key)
            for identifier, ref in refs.items()
            for key in ("status", "connector", "base_entity", "left_on", "right_on", "parameters"))
            or set(gaps) != {item["gap_id"] for item in original["gaps"]}):
        raise ValueError("Approved ontology changed the frozen source routing or gap identifiers")
    if wave > 1:
        refs["chicago-weather"]["status"] = "candidate"
        gaps["weather-forecast"]["reference_id"] = "chicago-weather"
        graph["gaps"].remove(gaps["bus-history"])
        for action in graph["actions"]:
            action["blocked_by_gaps"] = [key for key in action["blocked_by_gaps"] if key != "bus-history"]
        entity = next(entity for entity in graph["entities"] if entity["entity_id"] == "service_day")
        entity["properties"].append({"name": "bus_published_at", "data_type": "timestamp",
            "meaning": "Conservative historical bus settlement clock.", "availability": "after_outcome",
            "derived_from": [{"entity_id": "service_day", "property": "service_date"}],
            "transformation": "Local midnight D+3, matching the target settlement assumption."})
    return ServiceOntology.model_validate(graph)


def cache_fetch(directory):
    """Reuse public HTTP bytes for identical requests across waves."""
    directory.mkdir(parents=True, exist_ok=True)
    point_slots = BoundedSemaphore(2)
    pace_lock = Lock()
    next_point = 0.0

    def fetch_point(url, post_data):
        nonlocal next_point
        with point_slots:
            with pace_lock:
                remaining = next_point - monotonic()
                if remaining > 0:
                    sleep(remaining)
                next_point = monotonic() + 1.5
            try:
                return fetch_https(url, post_data=post_data)
            except PublicFetchError as exc:
                if exc.status_code in {429, 503}:
                    delay = 30.0
                    if exc.retry_after:
                        try:
                            delay = max(delay, int(exc.retry_after))
                        except ValueError:
                            try:
                                retry = parsedate_to_datetime(exc.retry_after)
                            except ValueError:
                                retry = None
                            if retry is not None and retry.utcoffset() is not None:
                                delay = max(delay, (retry - datetime.now(UTC)).total_seconds())
                    with pace_lock:
                        next_point = max(next_point, monotonic() + delay + uniform(0.5, 2.0))
                    with (directory.parent / "weather-rate-limit.jsonl").open("a", encoding="utf-8", newline="\n") as log:
                        log.write(json.dumps({"time_utc": datetime.now(UTC).isoformat(), "status": exc.status_code,
                                              "retry_after": exc.retry_after, "shared_cooldown_seconds": delay}) + "\n")
                raise

    def fetch(url, *, post_data=None):
        request_key = hashlib.sha256(url.encode("ascii") + b"\0" + (post_data or b"")).hexdigest()
        path = directory / request_key
        if path.is_file():
            data = path.read_bytes()
            expected, body = data[:32], data[32:]
            if hashlib.sha256(body).digest() != expected:
                raise ValueError(f"Public source response cache is corrupt: {request_key}")
            return body
        body = fetch_point(url, post_data) if post_data is not None else fetch_https(url)
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(hashlib.sha256(body).digest() + body)
        os.replace(tmp.name, path)
        return body

    return fetch


def cta_holidays(year):
    def weekday_in_month(month, weekday, occurrence):
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (occurrence - 1))

    may_end = date(year, 5, 31)
    return {date(year, 1, 1), may_end - timedelta(days=may_end.weekday()), date(year, 7, 4),
            weekday_in_month(9, 0, 1), weekday_in_month(11, 3, 4), date(year, 12, 25)}


def schedule_audit(records):
    observed = {"W": 0, "A": 0, "U": 0}
    federal_comparison, cta_comparison = [], []
    years = {date.fromisoformat(row["service_date"]).year for row in records}
    holidays = set().union(*(cta_holidays(year) for year in years))
    for row in records:
        day = date.fromisoformat(row["service_date"])
        usual = "WWWWWAU"[day.weekday()]
        federal = "U" if int(row["is_public_holiday"]) else usual
        cta = "U" if day in holidays else usual
        real = row["day_type"]
        observed[real] += 1
        if federal != real:
            federal_comparison.append({"date": day.isoformat(), "observed": real, "federal_rule": federal})
        if cta != real:
            cta_comparison.append({"date": day.isoformat(), "observed": real, "cta_actual_date_rule": cta})
    return {"observed_day_type_counts": observed, "opm_observed_holiday_rule_mismatches": federal_comparison,
            "cta_six_holidays_actual_date_rule_mismatches": cta_comparison,
            "sources": [CTA_SCHEDULE, CTA_METHODOLOGY, OPM, "https://www.transitchicago.com/developers/gtfs/"],
            "availability_finding": "Regular service calendars and holiday exceptions are prepublished. The retrospective CTA row does not carry its schedule edition or a first-available timestamp. CSV day_type stays audit-only; OPM calendar features are separate."}


def binary_calendar_value(value):
    if value in {"True", "true", "1"}:
        return 1
    if value in {"False", "false", "0"}:
        return 0
    raise ValueError(f"Unexpected holiday flag: {value!r}")


def materialize(root, wave):
    wave_dir = root / f"wave-{wave}"
    seal_path = wave_dir / "input-seal.json"
    if seal_path.exists():
        seal = read_json(seal_path)
        for value in seal.values():
            if isinstance(value, dict) and {"path", "sha256"} <= value.keys():
                if digest(wave_dir / value["path"]) != value["sha256"]:
                    raise ValueError("Committed wave inputs changed")
        return
    start, boundary, last = wave_dates(wave)
    profile_doc = read_json(wave_dir / "ontology-profile.json")
    base = candidate_catalog(root, wave, profile_doc)
    target = wave_dir / "enrichment"
    result = enrich_ontology(base, target, country="US", date_start=FIRST, date_end=last,
        holiday_provider="us_opm", timezone="America/Chicago", weather_provider="gfs_archive",
        latitude=41.8781 if wave > 1 else None, longitude=-87.6298 if wave > 1 else None,
        fetcher=cache_fetch(root / "public-response-cache"))
    required = ["us-federal-holidays", *(["chicago-weather"] if wave > 1 else [])]
    attachment = export_enriched_asof_csv(wave_dir / "calendar-base.csv", result, target,
        origin_column="origin", base_entity="service_day", base_table_id="calendar_base",
        require_full_coverage=True, required_sources=required)
    asof = read_json(Path(attachment["receipt"]))
    if asof["future_leakage_rows"] != 0:
        raise ValueError("Predictor attachment includes data after its cutoff")
    enriched_path = wave_dir / "ontology-enriched.json"
    persist(enriched_path, (target / "enriched_ontology.json").read_bytes())
    clocks = {"holiday_published_at": "published_at", "weather_issued_at": "issued_at"}
    output_columns = {**{name: name for name in (*HOLIDAY_FEATURES, *WEATHER_FEATURES)}, **clocks}
    features = (*CALENDAR_FEATURES, *HOLIDAY_FEATURES, *((*WEATHER_FEATURES, "bus") if wave > 1 else ()))
    fields = ("service_date", "origin", "target_on", *features, "holiday_published_at",
              *(("weather_issued_at", "bus_published_at") if wave > 1 else ()), "rail_boardings")
    public_columns = {name: raw for item in asof["join_lineage"] for name, raw in item["output_columns"].items()}
    source_path = wave_dir / "private" / "released.csv"
    if digest(source_path) != profile_doc["inventory"][0]["sha256"]:
        raise ValueError("Source release no longer matches ontology inventory")
    models, audit_rows = [], []
    for left, right in zip(csv_rows(Path(attachment["features"])), csv_rows(source_path), strict=True):
        if left["service_date"] != right["service_date"]:
            raise ValueError("Public features and outcome keys differ")
        row = {**{name: left[name] for name in CALENDAR_FIELDS}, "rail_boardings": right["rail_boardings"]}
        row.update({name: left[public_columns[raw]] for name, raw in output_columns.items() if name in fields})
        row["is_public_holiday"] = binary_calendar_value(row["is_public_holiday"])
        if wave > 1:
            row.update(bus=right["bus"], bus_published_at=row["target_on"])
        models.append(row)
        audit_rows.append({"service_date": row["service_date"], "day_type": right["day_type"],
                           "is_public_holiday": row["is_public_holiday"]})
    development = [row for row in models if row["service_date"] < boundary.isoformat()]
    holdout = [row for row in models if row["service_date"] >= boundary.isoformat()]
    inputs = {"development": ("development.csv", development), "sealed_holdout": ("private/holdout.csv", holdout)}
    if wave > 1:
        inputs["incoming"] = ("private/incoming.csv", [row for row in models if row["service_date"] >= start.isoformat()])
    columns = []
    for name in fields:
        is_clock = name.endswith("_at") or name in {"origin", "target_on"}
        late = name in {"target_on", "bus", "bus_published_at", "rail_boardings"}
        kind = "timestamp" if is_clock else "date" if name == "service_date" else "number"
        role = "key" if name == "service_date" else "clock" if is_clock else "target" if name == "rail_boardings" else "feature"
        columns.append({"name": name, "data_type": kind, "role": role, "nullable": False,
                        "availability": "after_outcome" if late else "known_in_advance",
                        "available_before_decision": not late})
    seal = {"wave": wave, "coverage": profile_doc["coverage"], "timestamp_trust": "tier_2_csv_conservative_lag",
            "timestamp_limit": SETTLEMENT, "settlement_assumption": SETTLEMENT_RULE,
            "public_asof": receipt(Path(attachment["receipt"]), wave_dir, rows=len(models)),
            "ontology": receipt(enriched_path, wave_dir)}
    for key, (relative, rows) in inputs.items():
        path = wave_dir / relative
        persist(path, csv_bytes(fields, rows))
        seal[key] = receipt(path, wave_dir, rows=len(rows))
    save_json(wave_dir / "model-profile.json", {"case_id": "D35", "artifact_scope": "service",
        "tables": [{"table_id": "cta_daily", "rows": len(development), "sha256": seal["development"]["sha256"],
                    "columns": columns}], "feature_columns": list(features)})
    save_json(wave_dir / "private" / "day-type-audit.json", schedule_audit(audit_rows))
    save_json(seal_path, seal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "materialize"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wave", type=int, required=True, choices=(1, 2, 3))
    args = parser.parse_args()
    stage = profile if args.stage == "profile" else materialize
    stage(args.root.resolve(), args.wave)


if __name__ == "__main__":
    main()
