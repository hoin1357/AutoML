"""Exercise ontology enrichment with public HTTP fixtures and local point-in-time joins."""

import csv
import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest
from pydantic import ValidationError

from harness.broker import AutoMessageBroker, BrokerError, PromptRelease, RoleArtifact, RoleScope, ScriptedTransport
from harness.cli import main
from harness.service_ontology import _public_connectors
from harness.service_ontology.bridge import ontology_proposal_to_service_ontology
from harness.service_ontology.catalog import ServiceOntology
from harness.service_ontology.enrichment import build_enriched_asof_frame, enrich_ontology
from harness.service_ontology.operator_requests import OperatorDataRequestBundle


pytestmark = pytest.mark.local_contract
ROOT = Path(__file__).resolve().parents[2]
MODERN = {"date_start": "2024-07-03", "date_end": "2024-07-05"}
CONNECTOR_METADATA = {
    "public_holidays": (
        "https://date.nager.at/api/v3/PublicHolidays",
        "calendar_date",
        "published_at",
        "known_in_advance",
    ),
    "weather_forecast": (
        "https://previous-runs-api.open-meteo.com/v1/forecast",
        "forecast_target_date",
        "issued_at",
        "known_in_advance",
    ),
    "macro_indicator": (
        "https://data-api.ecb.europa.eu/service/data/EXR",
        "observation_date",
        "published_at",
        "after_close",
    ),
}


def _reference(connector, **changes):
    url, target, _, _ = CONNECTOR_METADATA[connector]
    return {
        "reference_id": connector,
        "name": connector.replace("_", " "),
        "url": url,
        "status": "candidate",
        "rationale": f"The decision may benefit from {connector}.",
        "join_or_blocker": "Verify coverage and publication before joining.",
        "connector": connector,
        "base_entity": "decision",
        "left_on": ["decision_day"],
        "right_on": [target],
        **changes,
    }


def _ontology(*references, gaps=(), actions=()):
    columns = {
        "decision_day": "date",
        "country_code": "string",
        "origin": "timestamp",
        "site_id": "string",
        "amount": "float",
    }
    return ServiceOntology.model_validate({
        "service_id": "example_service",
        "service_name": "Example decision service",
        "scope": "Daily decisions by site",
        "inventory": [{
            "table_id": "ledger",
            "source_url": "https://example.org/ledger",
            "asset": "ledger.csv",
            "table": "decisions",
            "status": "profiled",
            "grain": "Site and decision day",
            "rows": 3,
            "sha256": "a" * 64,
            "columns": [
                {"name": name, "data_type": dtype, "meaning": name}
                for name, dtype in columns.items()
            ],
        }],
        "entities": [{
            "entity_id": "decision",
            "description": "Activities considered at each decision origin",
            "grain": "Site and decision day",
            "status": "materialized",
            "key": ["site_id", "decision_day"],
            "properties": [
                {
                    "name": name,
                    "data_type": dtype,
                    "meaning": name,
                    "availability": "static" if name != "amount" else "after_outcome",
                    "sources": [{"table_id": "ledger", "column": name}],
                }
                for name, dtype in columns.items()
            ],
        }],
        "external_references": list(references),
        "gaps": list(gaps),
        "actions": list(actions),
    })


def _gap(gap_id, category, *, blocking=False):
    return {
        "gap_id": gap_id,
        "description": f"의사결정 전에 {gap_id} 원본이 필요합니다.",
        "affected_entities": ["decision"],
        "blocks_tasks": ["review"] if blocking else [],
        "resolution": "service_operator",
        "data_category": category,
        "join_keys": ["site_id"],
        "required_columns": ["site_id", "available_at", "value"],
        "required_timestamp_column": "available_at",
        "expected_cadence": "5min" if category == "realtime_stream" else "daily",
        "required_source": f"{gap_id} 원본 전송 경로",
    }


def _bundle(output):
    return OperatorDataRequestBundle.model_validate_json(
        (output / "operator_data_requests.json").read_bytes()
    )


def _read_artifacts(output, reference_id):
    snapshot = (output / f"{reference_id}.csv").read_bytes()
    rows = list(csv.DictReader(snapshot.decode("utf-8-sig").splitlines()))
    provenance = json.loads((output / f"{reference_id}.provenance.json").read_text(encoding="utf-8"))
    return snapshot, rows, provenance


def _assert_attached(ontology, output, reference_id, required_columns):
    snapshot, rows, provenance = _read_artifacts(output, reference_id)
    reference = next(ref for ref in ontology.external_references if ref.reference_id == reference_id)
    sidecar = output / f"{reference_id}.provenance.json"
    assert reference.status == "joined"
    assert len(rows) > 0
    assert set(required_columns) <= rows[0].keys()
    assert provenance["sha256"] == hashlib.sha256(snapshot).hexdigest()
    assert reference.provenance_sha256 == hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert provenance["row_count"] == len(rows)
    assert provenance["url"].startswith("https://")
    assert datetime.fromisoformat(provenance["fetched_at_utc"]).utcoffset() is not None
    assert provenance["license"]
    _, _, clock, basis = CONNECTOR_METADATA[reference.connector]
    assert provenance["published_at_col"] == clock
    assert provenance["availability_basis"] == basis
    assert provenance["join_key_cols"]
    assert all(datetime.fromisoformat(row[clock]).utcoffset() is not None for row in rows)
    table = next(tab for tab in ontology.inventory if tab.external_reference_id == reference_id)
    assert table.sha256 == provenance["sha256"]
    assert table.rows == len(rows)
    assert table.status == "profiled"
    link = next(link for link in ontology.relationships if link.relationship_id in reference.relationship_ids)
    assert link.from_entity == "decision"
    assert link.status == "validated"
    assert any(entity.entity_id == link.to_entity and entity.status == "materialized"
               for entity in ontology.entities)
    serialized = (output / "enriched_ontology.json").read_bytes()
    assert ServiceOntology.model_validate_json(serialized) == ontology
    assert ontology.coverage()["columns"] == ontology.coverage()["mapped_columns"]
    return rows, provenance


def _holiday_reply(year):
    return json.dumps([{
        "date": f"{year}-07-04",
        "localName": "Independence Day",
        "name": "Independence Day",
        "countryCode": "US",
        "fixed": False,
        "global": True,
        "counties": None,
        "launchYear": None,
        "types": ["Public"],
    }]).encode()


def _weather_reply(query):
    start = date.fromisoformat(query["start_date"][0])
    end = date.fromisoformat(query["end_date"][0])
    hours = [
        f"{start + timedelta(days=day)}T{hour:02d}:00"
        for day in range((end - start).days + 1)
        for hour in range(24)
    ]
    units = {
        "temperature_2m": "°C",
        "precipitation": "mm",
        "wind_speed_10m": "km/h",
    }
    measurement = {
        "temperature_2m": [12 + index % 24 for index in range(len(hours))],
        "precipitation": [0.5] * len(hours),
        "wind_speed_10m": [8 + index % 24 for index in range(len(hours))],
    }
    names = query["hourly"][0].split(",")
    return {
        "latitude": 40.7,
        "longitude": -74.0,
        "generationtime_ms": 0.002,
        "utc_offset_seconds": 0,
        "timezone": "GMT",
        "timezone_abbreviation": "GMT",
        "elevation": 10.0,
        "hourly_units": {"time": "iso8601", **{name: units[name.split("_previous_day")[0]] for name in names}},
        "hourly": {"time": hours, **{name: measurement[name.split("_previous_day")[0]] for name in names}},
    }


def _ecb_reply():
    return (
        "KEY,TIME_PERIOD,OBS_VALUE,OBS_STATUS\n"
        "EXR.D.USD.EUR.SP00.A,2024-07-03,1.0800,A\n"
        "EXR.D.USD.EUR.SP00.A,2024-07-04,1.0810,A\n"
        "EXR.D.USD.EUR.SP00.A,2024-07-05,1.0820,A\n"
        "EXR.D.USD.EUR.SP00.A,2024-07-08,1.0830,A\n"
    ).encode()


class _PublicHTTP:
    def __init__(self, *, weather_change=None):
        self.calls = []
        self.weather_change = weather_change

    def __call__(self, url):
        self.calls.append(url)
        parsed = urlsplit(url)
        assert parsed.scheme == "https"
        if parsed.hostname == "date.nager.at":
            year, country = parsed.path.split("/")[-2:]
            assert country == "US"
            return _holiday_reply(year)
        if parsed.hostname == "previous-runs-api.open-meteo.com":
            assert parsed.path == "/v1/forecast"
            query = parse_qs(parsed.query)
            assert query["models"] == ["ncep_gfs013"]
            payload = _weather_reply(query)
            if self.weather_change is not None:
                self.weather_change(payload)
            return json.dumps(payload).encode()
        if parsed.hostname == "noaa-gfs-bdp-pds.s3.amazonaws.com":
            return _noaa_reply(parse_qs(parsed.query))
        if parsed.hostname == "data-api.ecb.europa.eu":
            assert parsed.path.endswith("/EXR/D.USD.EUR.SP00.A")
            return _ecb_reply()
        pytest.fail(f"Unexpected public connector URL {url}")


def _noaa_reply(query):
    prefix = query["prefix"][0]
    folder, cycle, *_ = prefix.split("/")
    ymd = folder.removeprefix("gfs.")
    issued = datetime.strptime(ymd + cycle, "%Y%m%d%H").replace(tzinfo=UTC)
    assert query["list-type"] == ["2"]
    assert query["start-after"] == [f"{prefix}042.grib2.idx"]
    objects = "".join(
        "<Contents>"
        f"<Key>gfs.{ymd}/{cycle}/atmos/gfs.t{cycle}z.sfluxgrbf{lead:03d}.grib2</Key>"
        f"<LastModified>{(issued + timedelta(hours=5)).isoformat()}</LastModified>"
        "<Size>1000</Size>"
        "</Contents>"
        for lead in range(43, 54)
    )
    return (
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        "<Name>noaa-gfs-bdp-pds</Name>"
        f"<Prefix>{prefix}</Prefix><IsTruncated>false</IsTruncated>{objects}</ListBucketResult>"
    ).encode()


@pytest.fixture
def public_run(tmp_path):
    fetcher = _PublicHTTP()
    ontology = _ontology(*[_reference(connector) for connector in CONNECTOR_METADATA])
    result = enrich_ontology(
        ontology, tmp_path, country="US", latitude=40.7, longitude=-74.0,
        macro_series="D.USD.EUR.SP00.A", fetcher=fetcher, **MODERN,
    )
    return result, fetcher


def test_nager_materializes_advance_known_holidays(tmp_path, public_run):
    result, fetcher = public_run
    rows, provenance = _assert_attached(result, tmp_path, "public_holidays", (
        "calendar_date", "country_code", "holiday_name", "is_public_holiday", "published_at",
    ))
    by_date = {row["calendar_date"]: row for row in rows}
    july_fourth = by_date["2024-07-04"]
    assert july_fourth["country_code"] == "US"
    assert july_fourth["holiday_name"] == "Independence Day"
    assert july_fourth["is_public_holiday"].casefold() in {"true", "1"}
    assert datetime.fromisoformat(july_fourth["published_at"]) < datetime(2024, 1, 1, tzinfo=UTC)
    assert provenance["url"] in fetcher.calls


def test_open_meteo_forecast_stores_prior_issue_clock_and_daily_aggregates(tmp_path, public_run):
    result, fetcher = public_run
    rows, provenance = _assert_attached(result, tmp_path, "weather_forecast", (
        "forecast_target_date", "issued_at", "forecast_lead_hours", "temp_max_forecast",
        "temp_min_forecast", "precip_sum_forecast", "wind_max_forecast", "availability_basis",
    ))
    assert {row["forecast_target_date"] for row in rows} == {"2024-07-03", "2024-07-04", "2024-07-05"}
    for row in rows:
        target = datetime.fromisoformat(row["forecast_target_date"]).replace(tzinfo=UTC)
        assert datetime.fromisoformat(row["issued_at"]) < target
        assert float(row["forecast_lead_hours"]) > 0
        assert row["availability_basis"] == "known_in_advance"
        assert float(row["temp_max_forecast"]) == 35
        assert float(row["temp_min_forecast"]) == 12
        assert float(row["precip_sum_forecast"]) == 12
        assert float(row["wind_max_forecast"]) == 31
    assert provenance["url"] in fetcher.calls
    assert not any("archive-api.open-meteo.com" in url for url in fetcher.calls)


def test_ecb_macro_applies_conservative_publication_lag(tmp_path, public_run):
    result, fetcher = public_run
    rows, provenance = _assert_attached(result, tmp_path, "macro_indicator", (
        "observation_date", "published_at",
    ))
    assert {row["observation_date"] for row in rows} == {"2024-07-03", "2024-07-04", "2024-07-05"}
    for row in rows:
        observed = datetime.fromisoformat(row["observation_date"]).replace(tzinfo=UTC)
        assert datetime.fromisoformat(row["published_at"]) >= observed + timedelta(days=1)
    assert provenance["url"] in fetcher.calls
    assert not _bundle(tmp_path).requests
    assert set(_bundle(tmp_path).auto_enriched_public) == set(CONNECTOR_METADATA)


def _point_in_time_base(output):
    rows = []
    for reference_id, (_, target, clock, _) in CONNECTOR_METADATA.items():
        _, external_rows, _ = _read_artifacts(output, reference_id)
        reference_row = next(row for row in external_rows if row[target] == "2024-07-04")
        published = datetime.fromisoformat(reference_row[clock])
        for offset in (-1, 0, 1):
            rows.append({
                "decision_day": "2024-07-04",
                "origin": (published + timedelta(seconds=offset)).isoformat(),
                "country_code": "US",
                "site_id": f"{reference_id}-{offset}",
                "amount": 20,
            })
    return pd.DataFrame(rows)


def test_enriched_asof_excludes_equal_origin_and_preserves_base_order(tmp_path, public_run):
    ontology, _ = public_run
    base = _point_in_time_base(tmp_path)
    view = build_enriched_asof_frame(base, ontology, tmp_path, origin_column="origin", base_entity="decision")
    merged = view.frame
    assert list(merged["site_id"]) == list(base["site_id"])
    assert len(merged) == len(base)
    assert len(view.join_lineage) == 3
    for source in view.join_lineage:
        name = source["table_id"]
        clock_column = source["output_columns"][source["available_on_col"]]
        target_rows = merged[merged["site_id"].str.startswith(f"{name}-")]
        assert target_rows[clock_column].notna().tolist() == [False, False, True]
        assert source["join_type"] == "ASOF LEFT JOIN"
        assert " < " in source["availability_condition"]
        known = pd.to_datetime(merged[clock_column], format="mixed", utc=True)
        origin = pd.to_datetime(merged["origin"], format="mixed", utc=True)
        assert not (known >= origin).any()


def test_enrichment_asof_uses_duckdb_with_external_access_disabled(tmp_path, public_run, monkeypatch):
    import duckdb

    ontology, _ = public_run
    original_connect = duckdb.connect
    configs = []

    def record_connection(*args, **kwargs):
        configs.append(kwargs["config"].copy())
        return original_connect(*args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", record_connection)
    build_enriched_asof_frame(
        _point_in_time_base(tmp_path), ontology, tmp_path, origin_column="origin", base_entity="decision",
    )
    assert configs
    assert all(config["enable_external_access"] == "false" for config in configs)


def test_explicit_holiday_date_join_does_not_cross_countries(tmp_path):
    ontology = enrich_ontology(
        _ontology(_reference("public_holidays")), tmp_path, country="US", fetcher=_PublicHTTP(), **MODERN,
    )
    base = pd.DataFrame({
        "decision_day": ["2024-07-04"] * 2,
        "origin": ["2024-07-03T20:00:00+00:00"] * 2,
        "country_code": ["US", "KR"],
    })
    view = build_enriched_asof_frame(base, ontology, tmp_path, origin_column="origin", base_entity="decision")
    lineage, = view.join_lineage
    assert lineage["left_on"] == ["decision_day", "country_code"]
    assert lineage["right_on"] == ["calendar_date", "country_code"]
    column = lineage["output_columns"]["published_at"]
    assert view.frame[column].notna().tolist() == [True, False]


def test_asof_rejects_enriched_csv_tampering(tmp_path, public_run):
    ontology, _ = public_run
    base = _point_in_time_base(tmp_path)
    path = tmp_path / "public_holidays.csv"
    original = path.read_bytes()
    assert b"Independence Day" in original
    path.write_bytes(original.replace(b"Independence Day", b"Other Day"))
    with pytest.raises(ValueError, match="SHA-256"):
        build_enriched_asof_frame(base, ontology, tmp_path, origin_column="origin", base_entity="decision")


@pytest.mark.parametrize("change", ["missing_hour", "observation_only", "non_utc"])
def test_malformed_forecast_is_not_materialized(tmp_path, change):
    def alter(payload):
        if change == "missing_hour":
            for values in payload["hourly"].values():
                del values[0]
        elif change == "non_utc":
            payload["utc_offset_seconds"] = 3600
        else:
            for key in list(payload["hourly"]):
                if key != "time":
                    payload["hourly"][key.split("_previous_day")[0]] = payload["hourly"].pop(key)

    fetcher = _PublicHTTP(weather_change=alter)
    result = enrich_ontology(
        _ontology(_reference("weather_forecast")), tmp_path,
        fetcher=fetcher, latitude=40.7, longitude=-74.0, **MODERN,
    )
    assert result.external_references[0].status in {"blocked", "unavailable"}
    assert not (tmp_path / "weather_forecast.csv").exists()
    request, = _bundle(tmp_path).requests
    assert request.data_category == "historical_archive"
    assert request.required_timestamp_column == "issued_at"


@pytest.mark.parametrize(("parameters", "reason"), [
    ({"latitude": 40.7, "longitude": -74.0, "date_start": "2011-01-01", "date_end": "2012-12-31"}, "archive"),
    ({**MODERN}, "latitude"),
    ({**MODERN, "latitude": 40.7}, "longitude"),
])
def test_unavailable_forecast_creates_archive_request_without_network(tmp_path, parameters, reason):
    def unexpected_fetch(url):
        pytest.fail(f"Forecast guard made a network request to {url}")

    result = enrich_ontology(
        _ontology(_reference("weather_forecast")), tmp_path, fetcher=unexpected_fetch, **parameters
    )
    reference, = result.external_references
    assert reference.status in {"blocked", "unavailable"}
    assert reason in reference.join_or_blocker.casefold()
    assert not (tmp_path / "weather_forecast.csv").exists()
    assert not (tmp_path / "weather_forecast.provenance.json").exists()
    request, = _bundle(tmp_path).requests
    assert request.reference_id == "weather_forecast"
    assert request.source_gap_id in {gap.gap_id for gap in result.gaps}
    assert request.data_category == "historical_archive"
    assert request.required_timestamp_column == "issued_at"
    assert "forecast_target_date" in request.required_columns


@pytest.mark.parametrize("rejection", [
    "weather_forecast",
    "local_weather",
    "https://previous-runs-api.open-meteo.com/v1/forecast",
])
def test_customer_rejected_source_never_fetches_or_creates_request(tmp_path, rejection):
    def unexpected_fetch(url):
        pytest.fail(f"Rejected source made a network request to {url}")

    reference = _reference("weather_forecast", reference_id="local_weather")
    result = enrich_ontology(
        _ontology(reference), tmp_path,
        latitude=40.7, longitude=-74.0, fetcher=unexpected_fetch,
        rejected_sources=[rejection], **MODERN,
    )
    assert result.external_references[0].status == "blocked"
    assert result.coverage()["external_joins"] == 0
    assert not list(tmp_path.glob("*.csv"))
    assert not _bundle(tmp_path).requests


def test_nested_design_agreement_veto_stops_public_fetch(tmp_path):
    def unexpected_fetch(url):
        pytest.fail(f"Design agreement veto made a network request to {url}")

    result = enrich_ontology(
        _ontology(_reference("public_holidays", reference_id="us_calendar")),
        tmp_path, country="US", fetcher=unexpected_fetch,
        design_agreement={"handoff": {"decision_terms": {"rejected_external_tables": ["us_calendar"]}}},
        **MODERN,
    )
    assert result.external_references[0].status == "blocked"
    assert result.coverage()["external_joins"] == 0
    assert not _bundle(tmp_path).requests


def test_rejecting_provider_table_url_vetoes_candidate_before_fetch(tmp_path):
    def unexpected_fetch(url):
        pytest.fail(f"Customer rejected this provider table: {url}")

    reference = {**_reference("public_holidays"), "url": "urn:harness:public:calendar"}
    result = enrich_ontology(
        _ontology(reference), tmp_path, country="US", fetcher=unexpected_fetch, **MODERN,
        design_agreement={"decision_terms": {"rejected_external_tables": [
            "https://date.nager.at/api/v3/PublicHolidays/2024/US",
        ]}},
    )

    reference, = result.external_references
    assert reference.status == "blocked"
    assert "rejected" in reference.join_or_blocker
    assert not (tmp_path / "public_holidays.csv").exists()
    assert not _bundle(tmp_path).requests


def test_offline_mode_never_calls_fetcher(tmp_path):
    def unexpected_fetch(url):
        pytest.fail(f"Offline mode made a network request to {url}")

    result = enrich_ontology(
        _ontology(_reference("public_holidays")),
        tmp_path, country="US", fetcher=unexpected_fetch, offline=True, **MODERN,
    )
    assert result.coverage()["external_joins"] == 0
    assert not (tmp_path / "public_holidays.csv").exists()
    assert _bundle(tmp_path).auto_enriched_public == []


def test_offline_rerun_reuses_verified_materializations_without_fetching(tmp_path, public_run):
    previous, _ = public_run

    def unexpected_fetch(url):
        pytest.fail(f"Offline mode fetched a source with a valid local receipt: {url}")

    result = enrich_ontology(previous, tmp_path, fetcher=unexpected_fetch, offline=True)
    assert result == previous
    assert set(_bundle(tmp_path).auto_enriched_public) == set(CONNECTOR_METADATA)


@pytest.mark.parametrize("damage", ["missing", "tampered"])
def test_retry_recovers_a_damaged_materialization_in_place(tmp_path, public_run, damage):
    previous, _ = public_run
    table = tmp_path / "public_holidays.csv"
    original, rows, _ = _read_artifacts(tmp_path, "public_holidays")
    assert rows and b"Independence Day" in original
    if damage == "missing":
        table.unlink()
    else:
        table.write_bytes(original.replace(b"Independence Day", b"Changed Day"))

    fetcher = _PublicHTTP()
    result = enrich_ontology(previous, tmp_path, fetcher=fetcher)
    assert len(fetcher.calls) == 1
    assert urlsplit(fetcher.calls[0]).hostname == "date.nager.at"
    assert table.read_bytes() == original
    assert len(result.inventory) == len(previous.inventory)
    assert len(result.entities) == len(previous.entities)
    assert len(result.relationships) == len(previous.relationships)
    assert set(_bundle(tmp_path).auto_enriched_public) == set(CONNECTOR_METADATA)
    assert _bundle(tmp_path).requests == []
    base = _point_in_time_base(tmp_path)
    joined = build_enriched_asof_frame(base, result, tmp_path, origin_column="origin", base_entity="decision")
    assert len(joined.frame) == len(base)
    assert len(joined.join_lineage) == 3


def test_rejection_revokes_existing_public_attachment(tmp_path):
    previous = enrich_ontology(
        _ontology(_reference("public_holidays")), tmp_path, country="US", fetcher=_PublicHTTP(), **MODERN
    )
    assert previous.coverage()["external_joins"] == 1

    def unexpected_fetch(url):
        pytest.fail(f"A vetoed existing source was fetched again: {url}")

    result = enrich_ontology(previous, tmp_path, fetcher=unexpected_fetch, rejected_sources=["public_holidays"])
    assert result.external_references[0].status == "blocked"
    assert result.coverage()["external_joins"] == 0
    assert result.coverage()["validated_relationships"] == 0
    assert len(result.inventory) == len(result.entities) == 1
    assert not _bundle(tmp_path).requests


@pytest.mark.parametrize("url", [
    "http://date.nager.at/api/v3/PublicHolidays/2024/US",
    "https://example.org/api/v3/PublicHolidays/2024/US",
    "https://date.nager.at/api/v3/AvailableCountries",
])
def test_https_boundary_denies_non_allowlisted_requests_before_io(monkeypatch, url):
    def unexpected_opener(*args):
        pytest.fail("A disallowed URL reached the HTTP opener")

    monkeypatch.setattr(_public_connectors, "build_opener", unexpected_opener)
    with pytest.raises(_public_connectors.PublicFetchError, match="allowlist"):
        _public_connectors.fetch_https(url)


@pytest.mark.parametrize("advertised_length", [None, "9"])
def test_https_boundary_enforces_response_size_with_and_without_content_length(monkeypatch, advertised_length):
    from io import BytesIO

    class BoundedResponse(BytesIO):
        status = 200
        headers = {"Content-Length": advertised_length}

    class Opener:
        def open(self, request, *, timeout):
            assert timeout == _public_connectors._HTTP_TIMEOUT_SECONDS
            assert request.full_url == "https://date.nager.at/api/v3/PublicHolidays/2024/US"
            return BoundedResponse(b"123456789")

    monkeypatch.setattr(_public_connectors, "_MAX_RESPONSE_BYTES", 8)
    monkeypatch.setattr(_public_connectors, "build_opener", lambda *handlers: Opener())
    with pytest.raises(_public_connectors.PublicFetchError, match="byte limit"):
        _public_connectors.fetch_https("https://date.nager.at/api/v3/PublicHolidays/2024/US")


def test_operator_request_priority_required_fields_and_korean_artifact(tmp_path):
    gaps = (
        _gap("live_sensor", "realtime_stream", blocking=True),
        _gap("internal_snapshot", "internal_snapshot"),
        _gap("forecast_archive", "historical_archive"),
        _gap("api_secret_configuration", "external_api_credentials"),
        {
            "gap_id": "define_threshold",
            "description": "Decision policy still needs review.",
            "affected_entities": ["decision"],
            "resolution": "Discuss the decision policy",
        },
    )
    result = enrich_ontology(_ontology(gaps=gaps), tmp_path, offline=True)
    assert len(result.gaps) == 5
    bundle = _bundle(tmp_path)
    assert bundle.audience == "service_operator"
    assert bundle.service_id == result.service_id
    assert bundle.auto_enriched_public == []
    assert len({request.request_id for request in bundle.requests}) == 4
    requests = {request.source_gap_id: request for request in bundle.requests}
    assert "define_threshold" not in requests
    assert {key: request.data_category for key, request in requests.items()} == {
        "live_sensor": "realtime_stream",
        "internal_snapshot": "internal_snapshot",
        "forecast_archive": "historical_archive",
        "api_secret_configuration": "external_api_credentials",
    }
    for gap_id, request in requests.items():
        assert request.priority == ("blocking" if gap_id == "live_sensor" else "high_value_enrichment")
        assert request.required_timestamp_column == "available_at"
        assert request.required_columns == ["site_id", "available_at", "value"]
        assert request.join_keys == ["site_id"]
        assert request.expected_cadence == ("5min" if gap_id == "live_sensor" else "daily")
        assert gap_id in request.operator_action
        assert request.interim_behavior
    markdown = (tmp_path / "운영자_데이터_요청서.md").read_text(encoding="utf-8")
    assert "# 운영자 데이터 요청서" in markdown
    assert "보류" in markdown and "available_at" in markdown and "5min" in markdown
    assert all(request.request_id in markdown for request in bundle.requests)


@pytest.mark.parametrize(("field", "value"), [
    ("data_category", "wrong"),
    ("priority", True),
    ("join_keys", "site_id"),
    ("required_timestamp_column", None),
    ("unsupported_field", "unexpected"),
])
def test_operator_request_contract_rejects_invalid_input(tmp_path, field, value):
    service = _ontology(gaps=[_gap("internal_snapshot", "internal_snapshot")])
    enrich_ontology(service, tmp_path, offline=True)
    raw = _bundle(tmp_path).model_dump(mode="json")
    raw["requests"][0][field] = value
    with pytest.raises(ValidationError):
        OperatorDataRequestBundle.model_validate(raw)


def _broker_inputs(rejected=()):
    scope = RoleScope("case", "episode", "ontology", "ONTOLOGY_BUILDING")
    state = {"case_id": scope.case_id, "episode_id": scope.episode_id, "workflow_state": scope.stage}
    profile = {
        "tables": [{
            "table_id": "ledger",
            "rows": 3,
            "sha256": "a" * 64,
            "columns": [{"name": "decision_day", "data_type": "date"}],
        }],
    }
    handoff = {
        "decision_terms": {"accepted_external_tables": [], "rejected_external_tables": list(rejected)},
    }
    artifacts = (
        RoleArtifact.freeze("ledger_profile", "data_profile", scope.case_id, scope.episode_id,
                            frozenset({"ontology"}), profile),
        RoleArtifact.freeze("handoff", "consultation_handoff", scope.case_id, scope.episode_id,
                            frozenset({"ontology"}), handoff),
    )
    return scope, state, artifacts


def _broker_proposal(status="candidate"):
    return {
        "action": "propose_ontology",
        "payload": {
            "entities": [{
                "name": "decision",
                "meaning": "Daily decision",
                "source_artifact_id": "ledger_profile",
                "key_columns": ["decision_day"],
                "available_at_column": None,
                "source_status": "materialized",
            }],
            "relationships": [],
            "open_questions": [],
            "external_references": [{
                "reference_id": "national_calendar",
                "source_artifact_id": None,
                "status": status,
                "effective_at_column": "calendar_date",
                "published_at_column": "published_at",
                "join_keys": ["calendar_date"],
                "rationale": "The verified national calendar may affect the whole service.",
                "connector": "public_holidays",
                "parameters": {"country": "US", **MODERN},
                "base_entity": "decision",
                "left_on": ["decision_day"],
                "right_on": ["calendar_date"],
            }],
            "gaps": [{
                "gap_id": "live_signal",
                "description": "A live operational signal would improve the decision.",
                "affected_entities": ["decision"],
                "blocks_decisions": [],
                "required_source": "Live event feed",
                "resolution": "service_operator",
                "data_category": "realtime_stream",
                "join_keys": ["decision_day"],
                "required_columns": ["decision_day", "available_at", "value"],
                "required_timestamp_column": "available_at",
                "expected_cadence": "5min",
            }],
        },
    }


def _dispatch_against_handoff(status="candidate", rejected=()):
    scope, state, artifacts = _broker_inputs(rejected)
    release = PromptRelease.load(ROOT / "prompts")
    broker = AutoMessageBroker(release, ScriptedTransport([_broker_proposal(status)]))
    return broker.dispatch(scope, state, artifacts).envelope, artifacts


def test_broker_and_bridge_preserve_public_candidate_without_customer_acceptance():
    envelope, artifacts = _dispatch_against_handoff()
    reference, = envelope["payload"]["external_references"]
    assert reference["status"] == "candidate"
    assert reference.get("source_artifact_id") is None
    catalog = ontology_proposal_to_service_ontology(envelope, artifacts[0], service_id="example_service")
    assert catalog.external_references[0].connector == "public_holidays"
    assert catalog.external_references[0].base_entity == "decision"
    assert catalog.external_references[0].left_on == ["decision_day"]
    assert catalog.gaps[0].resolution == "service_operator"
    assert catalog.gaps[0].required_timestamp_column == "available_at"


def test_broker_bridge_runs_requested_enrichment_stage_with_proposed_parameters(tmp_path):
    envelope, artifacts = _dispatch_against_handoff()
    fetcher = _PublicHTTP()
    catalog = ontology_proposal_to_service_ontology(
        envelope, artifacts[0], service_id="example_service",
        enrichment_dir=tmp_path, enrichment_options={"fetcher": fetcher},
    )
    assert catalog.external_references[0].status == "joined"
    assert (tmp_path / "national_calendar.csv").is_file()
    assert _bundle(tmp_path).auto_enriched_public == ["national_calendar"]
    request, = _bundle(tmp_path).requests
    assert request.data_category == "realtime_stream"
    assert request.source_gap_id == "live_signal"
    assert any("PublicHolidays/2024/US" in url for url in fetcher.calls)


@pytest.mark.parametrize(("status", "rejected"), [
    ("joined", ()),
    ("candidate", ("national_calendar",)),
    ("candidate", ("public_holidays",)),
])
def test_broker_rejects_unproven_join_or_customer_rejected_candidate(status, rejected):
    with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID"):
        _dispatch_against_handoff(status=status, rejected=rejected)


def test_cli_ontology_enrich_offline_writes_outputs(tmp_path):
    input_file = tmp_path / "ontology.json"
    output = tmp_path / "run"
    ontology = _ontology(
        _reference("weather_forecast"), gaps=[_gap("live_sensor", "realtime_stream")]
    )
    input_file.write_text(ontology.model_dump_json(), encoding="utf-8")
    assert main([
        "ontology", "enrich", "--ontology", str(input_file), "--output-dir", str(output),
        "--lat", "40.7", "--lon", "-74.0", "--date-start", "2011-01-01", "--date-end", "2012-12-31",
        "--rejected-sources", "unrelated-source", "--offline",
    ]) == 0
    assert (output / "enriched_ontology.json").is_file()
    assert (output / "운영자_데이터_요청서.md").is_file()
    assert {request.data_category for request in _bundle(output).requests} == {
        "realtime_stream", "historical_archive",
    }


@pytest.mark.parametrize("with_type", [True, False])
def test_cli_ontology_attach_events_custom_columns(tmp_path, capsys, with_type):
    base = tmp_path / "decisions.csv"
    base.write_text("id,when,day\n001,2024-01-01,2024-01-03\n", encoding="utf-8")
    events = tmp_path / "calendar.csv"
    events.write_text(
        "day,release,size" + (",kind" if with_type else "") + "\n"
        + "2024-01-03,2023-12-31,3" + (",planned" if with_type else "") + "\n",
        encoding="utf-8",
    )
    assert main([
        "ontology", "attach-events", "--base-csv", str(base), "--events-csv", str(events),
        "--output-dir", str(tmp_path / "outputs"), "--origin-column", "when",
        "--target-date-column", "day", "--event-date-column", "day", "--published-at-column", "release",
        "--scale-column", "size", *(["--event-type-column", "kind"] if with_type else ["--no-primary-type"]),
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    receipt = json.loads(Path(result["receipt"]).read_text(encoding="utf-8"))
    assert (receipt["row_count"], receipt["matched_rows"], receipt["future_leakage_rows"]) == (1, 1, 0)
    with Path(result["features"]).open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream)
    assert (row["id"], row["scheduled_event_count"]) == ("001", "1")
    assert row.get("scheduled_event_primary_type") == ("planned" if with_type else None)


def test_cli_ontology_enrich_attaches_verified_public_csv(tmp_path, public_run, capsys):
    ontology, _ = public_run
    base = tmp_path / "base_input.csv"
    last_release = max(
        datetime.fromisoformat(next(
            row[clock] for row in _read_artifacts(tmp_path, source)[1] if row[date_key] == "2024-07-04"
        ))
        for source, (_, date_key, clock, _) in CONNECTOR_METADATA.items()
    )
    args = [
        "ontology", "enrich", "--ontology", str(tmp_path / "enriched_ontology.json"),
        "--output-dir", str(tmp_path), "--offline", "--base-csv", str(base), "--base-entity", "decision",
        "--origin-column", "decision_at", "--base-table-id", "decision_ledger", "--require-full-coverage",
        "--require-public-source", "public_holidays", "--require-public-source", "weather_forecast",
    ]

    def ledger(origin):
        base.write_text(
            "row_id,decision_day,decision_at,country_code,site_id\n"
            f"001,2024-07-04,{origin.isoformat()},US,NA\n",
            encoding="utf-8",
        )

    ledger(last_release)
    assert main(args) == 2
    assert "Full public ASOF coverage required" in capsys.readouterr().err
    assert not (tmp_path / "enriched_features.csv").exists()

    ledger(last_release + timedelta(microseconds=1))
    assert main([*args, "--require-public-source", "missing_connector"]) == 2
    assert "Required public sources could not be attached: missing_connector." in capsys.readouterr().err
    assert main(args) == 0
    outcome = json.loads(capsys.readouterr().out)["asof_attachment"]
    assert outcome["future_leakage_rows"] == 0
    paths = {key: Path(outcome[key]) for key in ("features", "receipt")}
    receipt = json.loads(paths["receipt"].read_text(encoding="utf-8"))
    assert receipt["source_hashes"]["decision_ledger"] == hashlib.sha256(base.read_bytes()).hexdigest()
    assert receipt["enriched_features_sha256"] == hashlib.sha256(paths["features"].read_bytes()).hexdigest()
    assert receipt["enriched_ontology_sha256"] == hashlib.sha256(
        (tmp_path / "enriched_ontology.json").read_bytes()
    ).hexdigest()
    assert receipt["row_count"] == 1
    row, = csv.DictReader(paths["features"].read_text(encoding="utf-8").splitlines())
    assert row["row_id"] == "001"
    assert row["site_id"] == "NA"
    assert len(receipt["join_lineage"]) == len(ontology.external_references)
    for entry in receipt["join_lineage"]:
        clock = entry["output_columns"][entry["available_on_col"]]
        assert datetime.fromisoformat(row[clock]) < datetime.fromisoformat(row["decision_at"])
        assert (entry["matched_rows"], entry["unmatched_rows"], entry["future_leakage_rows"]) == (1, 0, 0)
