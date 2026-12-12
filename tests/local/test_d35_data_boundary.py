import csv
import io
from dataclasses import replace
from datetime import date, timedelta

import pytest

from scripts import d35_data as case
from harness.service_ontology import enrichment
from harness.service_ontology._public_connectors import PublicDataset, PublicResponse


def raw_rows(last):
    for day in case.date_range(case.FIRST, last):
        yield dict(zip(case.RAW_FIELDS, (day.isoformat(), "WWWWWAU"[day.weekday()], 10, 7, 17), strict=True))


def test_release_reads_only_date_of_unreleased_row():
    payload = case.csv_bytes(case.RAW_FIELDS, raw_rows(case.FIRST)) + b"2024-01-01,\xff,not,decoded\n"
    rows, receipt = case.release_export(io.BytesIO(payload), case.FIRST)
    assert rows == list(raw_rows(case.FIRST))
    assert receipt["bytes"] == len(payload)
    assert receipt["sha256"] == case.hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize("change", ["duplicate", "wrong_total", "unknown_day_type", "negative", "missing"])
def test_release_validates_outcomes_within_the_wave(change):
    last = case.FIRST + timedelta(days=1)
    rows = list(raw_rows(last))
    if change == "duplicate":
        rows.append(rows[0])
    if change == "wrong_total":
        rows[1]["total_rides"] += 1
    if change == "unknown_day_type":
        rows[1]["day_type"] = "?"
    if change == "negative":
        rows[1].update(bus=-1, total_rides=6)
    if change == "missing":
        rows.pop()
    with pytest.raises(ValueError):
        case.release_export(io.BytesIO(case.csv_bytes(case.RAW_FIELDS, rows)), last)


@pytest.mark.parametrize(("day", "origin", "settlement"), [
    (date(2024, 3, 10), "2024-03-09T23:00:00+00:00", "2024-03-13T05:00:00+00:00"),
    (date(2024, 11, 3), "2024-11-02T22:00:00+00:00", "2024-11-06T06:00:00+00:00"),
    (date(2024, 2, 29), "2024-02-28T23:00:00+00:00", "2024-03-03T06:00:00+00:00"),
])
def test_service_clocks_across_dst_and_leap_day(day, origin, settlement):
    row = case.calendar_row(day)
    assert row["origin"] == origin
    assert row["target_on"] == settlement
    assert set(row) == set(case.CALENDAR_FIELDS)


def test_wave_materialization_keeps_history_inputs_and_public_time_guards(tmp_path, monkeypatch):
    def download(last):
        return list(raw_rows(last)), {"sha256": "a" * 64}

    original_spec = enrichment.connector_spec

    def connector_spec(name, **kwargs):
        spec = original_spec(name, **kwargs)

        def fetch(inputs, _):
            def row(day):
                publication = (day - timedelta(days=3)).isoformat() + "T00:00:00Z"
                if name == "public_holidays":
                    return {"calendar_date": day.isoformat(), "country_code": "US", "published_at": publication,
                            "holiday_name": None, "is_public_holiday": False,
                            "prev_holiday_name": "Previous federal holiday", "days_since_prev_holiday": 1,
                            "next_holiday_name": "Next federal holiday", "days_until_next_holiday": 2,
                            "days_since_public_holiday": 1, "days_until_public_holiday": 2,
                            "availability_basis": "known_in_advance"}
                return {"forecast_target_date": day.isoformat(), "issued_at": publication,
                        "forecast_lead_hours": 72, **dict.fromkeys(case.WEATHER_FEATURES, 5.0),
                        "availability_basis": "known_in_advance"}

            return PublicDataset([row(day) for day in case.date_range(inputs.date_start, inputs.date_end)],
                                 (PublicResponse(case.OPM if name == "public_holidays" else case.GFS, "b" * 64),),
                                 "fixture", "Fixture publication clocks")

        return replace(spec, fetch=fetch)

    monkeypatch.setattr(case, "download_release", download)
    monkeypatch.setattr(enrichment, "connector_spec", connector_spec)
    for wave, expected in ((1, 730), (2, 1096), (3, 1461)):
        case.profile(tmp_path, wave)
        folder = tmp_path / f"wave-{wave}"
        if wave == 1:
            template = case.read_json(folder / "ontology-profile.json")["base_ontology"]
            case.save_json(folder / "ontology-base.json", template)
        case.materialize(tmp_path, wave)
        case.materialize(tmp_path, wave)  # Verify the same sealed inputs on repeat.
        seal = case.read_json(folder / "input-seal.json")
        assert seal["development"]["rows"] == expected - 122
        assert seal["sealed_holdout"]["rows"] == 122
        assert case.read_json(folder / "enrichment/asof_receipt.json")["future_leakage_rows"] == 0
        graph = case.read_json(folder / "ontology-enriched.json")
        assert {gap["gap_id"] for gap in graph["gaps"]} == (
            {"bus-history", "maintenance-events", "weather-forecast"} if wave == 1 else {"maintenance-events"}
        )
        with (folder / "development.csv").open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["is_public_holiday"] == "0"
        assert not {"total_rides", "day_type"} & row.keys()
        if wave == 1:
            assert "bus" not in row
        else:
            assert row["bus_published_at"] == row["target_on"]
            assert seal["incoming"]["rows"] == (366 if wave == 2 else 365)
        for name in ("wave-result.json", "customer-assessment.json", "customer-assessment-receipt.json"):
            case.save_json(folder / name, {"synthetic": True})


def test_next_wave_cannot_release_before_previous_feedback(tmp_path, monkeypatch):
    def download(_):
        pytest.fail("Later outcomes were requested before the previous feedback")

    monkeypatch.setattr(case, "download_release", download)
    case.save_json(tmp_path / "wave-1" / "input-seal.json", {"synthetic": True})
    with pytest.raises(ValueError, match="previous wave must finish"):
        case.profile(tmp_path, 2)
