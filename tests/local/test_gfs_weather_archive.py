import json
from datetime import UTC, date, datetime, timedelta
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree

import pytest

from harness.service_ontology import _gfs_archive as archive
from harness.service_ontology._public_connectors import EnrichmentInputs, PublicFetchError, _weather_forecast


class ArchiveFixture:
    def __init__(self, *, missing_run=None, bad_clock=False, wrong_run=False):
        self.missing_run = missing_run
        self.bad_clock = bad_clock
        self.wrong_run = wrong_run
        self.queries = []
        self.objects = []

    def __call__(self, url, *, post_data=None):
        if post_data is not None:
            assert url == archive._POINT_URL
            queries = json.loads(post_data)["queries"]
            self.queries.extend(queries)
            return json.dumps({"results": [self._forecast(query) for query in queries]}).encode()
        listing = parse_qs(urlsplit(url).query)
        prefix = listing["prefix"][0]
        folder, cycle, *_ = prefix.split("/")
        run = datetime.strptime(folder.removeprefix("gfs.") + cycle, "%Y%m%d%H").replace(tzinfo=UTC)
        self.objects.append(run)
        first = int(listing["start-after"][0].removeprefix(prefix).removesuffix(".idx")) + 1
        count = int(listing["max-keys"][0]) // 2
        ns = archive._S3_NAMESPACE
        root = ElementTree.Element(f"{ns}ListBucketResult")
        ElementTree.SubElement(root, f"{ns}Name").text = "noaa-gfs-bdp-pds"
        ElementTree.SubElement(root, f"{ns}Prefix").text = prefix
        for lead in range(first, first + count):
            obj = ElementTree.SubElement(root, f"{ns}Contents")
            ElementTree.SubElement(obj, f"{ns}Key").text = f"{prefix}{lead:03}"
            clock = run if self.bad_clock else run + timedelta(hours=4, seconds=lead)
            ElementTree.SubElement(obj, f"{ns}LastModified").text = archive._iso(clock)
        return ElementTree.tostring(root)

    def _forecast(self, query):
        run = datetime.fromisoformat(query["initTime"])
        start = datetime.fromisoformat(query["validTimeStart"])
        end = datetime.fromisoformat(query["validTimeEnd"])
        samples = (end - start) // archive._ONE_HOUR
        data = {
            "temperature_2m": list(range(samples)),
            "precipitation_surface": [0.001] * samples,
            "wind_u_10m": [3] * samples,
            "wind_v_10m": [4] * samples,
        }
        if query["initTime"] == self.missing_run:
            data["precipitation_surface"][3] = None
        valid = [start + hour * archive._ONE_HOUR for hour in range(samples)]
        return {
            "queryId": query["queryId"],
            "dataProduct": {"id": "noaa-gfs-forecast", "version": "1.0"},
            "point": {"requested": query["location"], "selected": query["location"], "method": "nearest"},
            "variables": {key: {"unit": unit} for key, unit in archive._VARIABLES.items()},
            "snapshotId": "immutable-snapshot",
            "forecasts": [{
                "initTime": archive._iso(run + archive._ONE_HOUR) if self.wrong_run else query["initTime"],
                "validTimes": [archive._iso(hour) for hour in valid],
                "leadTimeHours": [(hour - run) // archive._ONE_HOUR for hour in valid],
                "data": data,
            }],
        }


def _inputs(day, *, timezone="America/Chicago"):
    return EnrichmentInputs(latitude=41.88, longitude=-87.63, date_start=day, date_end=day,
                            timezone=timezone, weather_provider="gfs_archive")


@pytest.mark.parametrize(("target", "hours"), [(date(2023, 3, 12), 23), (date(2023, 11, 5), 25)])
def test_archived_gfs_aggregates_an_exact_regional_day_and_checks_publication(target, hours):
    fetch = ArchiveFixture()
    result = _weather_forecast(_inputs(target), fetch)
    row, = result.rows
    req, = fetch.queries
    run, = fetch.objects
    assert run == datetime.combine(target - timedelta(days=1), datetime.min.time(), tzinfo=UTC)
    assert row["temp_max_forecast"] == hours - 1
    assert row["temp_min_forecast"] == 0
    assert row["precip_sum_forecast"] == pytest.approx(3.6 * hours)
    assert row["wind_max_forecast"] == 18
    assert run < datetime.fromisoformat(row["issued_at"]) < datetime.fromisoformat(req["validTimeStart"])
    point, publication = result.sources
    assert point.request_sha256
    assert publication.request_sha256 is None


def test_archived_gfs_uses_only_an_earlier_verified_cycle_for_missing_values():
    day = date(2023, 5, 2)
    fetch = ArchiveFixture(missing_run="2023-05-01T00:00:00Z")
    result = _weather_forecast(_inputs(day, timezone="UTC"), fetch)
    assert [query["initTime"] for query in fetch.queries] == ["2023-05-01T00:00:00Z", "2023-04-30T18:00:00Z"]
    assert fetch.objects == [datetime(2023, 4, 30, 18, tzinfo=UTC)]
    assert datetime.fromisoformat(result.rows[0]["issued_at"]) < datetime(2023, 5, 1, tzinfo=UTC)


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"wrong_run": True}, "did not identify the exact run"),
    ({"bad_clock": True}, "invalid publication clock"),
])
def test_archived_gfs_refuses_unverified_run_and_publication_clocks(kwargs, message):
    with pytest.raises(PublicFetchError, match=message):
        _weather_forecast(_inputs(date(2023, 5, 2)), ArchiveFixture(**kwargs))


def test_archived_gfs_honors_provider_retry_after(monkeypatch):
    waits, attempts = [], []
    monkeypatch.setattr(archive.time, "sleep", waits.append)
    monkeypatch.setattr(archive.random, "uniform", lambda *_: 0.5)

    def fetch(url, *, post_data):
        attempts.append((url, post_data))
        if len(attempts) == 1:
            raise PublicFetchError("busy", status_code=503, retry_after="5")
        return b"{}"

    body, receipt = archive._retry_get(archive._POINT_URL, fetch, post_data=b'{"queries":[]}')
    assert len(attempts) == 2
    assert attempts[0] == attempts[1]
    assert waits == [5.5]
    assert body == b"{}"
    assert receipt.request_sha256
