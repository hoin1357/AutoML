"""Keep public coverage and point-in-time joins on the same civil day."""

import csv
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from harness.service_ontology.enrichment import build_enriched_asof_frame, enrich_ontology, export_enriched_asof_csv
from test_gfs_weather_archive import ArchiveFixture
from test_ontology_enrichment import _ontology, _PublicHTTP, _reference


pytestmark = pytest.mark.local_contract
LOCAL_DAY = "2026-06-02"
UTC_KEY = "2026-06-01T15:30:00Z"
SEOUL_WINDOW = {"timezone": "Asia/Seoul", "date_start": LOCAL_DAY, "date_end": LOCAL_DAY}


@pytest.mark.parametrize("provider", ["open_meteo", "gfs_archive"])
def test_weather_covers_and_joins_seoul_day_with_date_and_timestamp_keys(tmp_path, provider):
    fetch = ArchiveFixture() if provider == "gfs_archive" else _PublicHTTP()
    ontology = enrich_ontology(
        _ontology(_reference("weather_forecast")), tmp_path, latitude=37.43, longitude=127.01,
        weather_provider=provider, fetcher=fetch, **SEOUL_WINDOW,
    )
    ref, = ontology.external_references
    assert ref.status == "joined", ref.join_or_blocker
    if provider == "gfs_archive":
        request, = fetch.queries
        assert request["validTimeStart"] == "2026-06-01T15:00:00Z"
        # The exclusive endpoint includes the next midnight's hourly accumulation.
        assert request["validTimeEnd"] == "2026-06-02T16:00:00Z"
    else:
        request, = [parse_qs(urlsplit(url).query) for url in fetch.calls if "previous-runs-api" in url]
        assert (request["start_date"], request["end_date"]) == (["2026-06-01"], [LOCAL_DAY])
    with (tmp_path / "weather_forecast.csv").open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["forecast_target_date"] == LOCAL_DAY

    def no_fetch(*args, **kwargs):
        pytest.fail("Offline weather receipt unexpectedly fetched data")

    reused = enrich_ontology(ontology, tmp_path, offline=True, fetcher=no_fetch)
    assert reused.external_references[0].provenance_sha256 == ref.provenance_sha256
    release = datetime.fromisoformat(row["issued_at"])
    after_release = (release + timedelta(seconds=1)).isoformat()
    base = pd.DataFrame({
        "decision_day": [LOCAL_DAY, UTC_KEY, "2026-06-01T14:59:59Z", UTC_KEY],
        "origin": [after_release, after_release, after_release, release.isoformat()],
    })
    view = build_enriched_asof_frame(base, reused, tmp_path)
    assert view.frame["weather_forecast__temp_max_forecast"].notna().tolist() == [True, True, False, False]
    assert view.join_lineage[0]["future_leakage_rows"] == 0

    base_path = tmp_path / "weather-base.csv"
    base.iloc[:2].to_csv(base_path, index=False)
    exported = export_enriched_asof_csv(base_path, reused, tmp_path, require_full_coverage=True)
    exported_features = pd.read_csv(exported["features"])["weather_forecast__temp_max_forecast"]
    assert exported_features.tolist() == [float(row["temp_max_forecast"])] * 2


def test_generic_public_filters_and_joins_effective_days_in_service_timezone(tmp_path):
    reference = {
        **_reference("weather_forecast"),
        "reference_id": "public_stat",
        "connector": "generic_public_table",
        "url": "https://statistics.example.org/visitors.csv",
        "right_on": ["effective_date"],
        "license": "CC BY 4.0",
    }
    records = (
        "effective_date,published_at,visitors\n"
        "2026-06-01T14:59:59Z,2026-06-01T15:01:00Z,11\n"
        f"{UTC_KEY},2026-06-01T16:00:00Z,35\n"
        f"{LOCAL_DAY},2026-06-01T17:00:00Z,40\n"
        "2026-06-02T15:00:00Z,2026-06-02T16:00:00Z,50\n"
    ).encode()
    ontology = enrich_ontology(_ontology(reference), tmp_path, fetcher=lambda _url: records, **SEOUL_WINDOW)
    ref, = ontology.external_references
    assert ref.status == "joined", ref.join_or_blocker
    with (tmp_path / "public_stat.csv").open(encoding="utf-8", newline="") as stream:
        assert [row["effective_date"] for row in csv.DictReader(stream)] == [UTC_KEY, LOCAL_DAY]

    base = pd.DataFrame({
        "decision_day": [LOCAL_DAY, UTC_KEY, "2026-06-01T14:59:59Z", UTC_KEY, UTC_KEY],
        "origin": ["2026-06-01T16:30:00Z"] * 3 + ["2026-06-01T16:00:00Z", "2026-06-01T17:30:00Z"],
    })
    view = build_enriched_asof_frame(base, ontology, tmp_path)
    visitors = view.frame["public_stat__visitors"]
    assert visitors.dropna().tolist() == [35, 35, 40]
    assert visitors.notna().tolist() == [True, True, False, False, True]
    assert view.join_lineage[0]["future_leakage_rows"] == 0
