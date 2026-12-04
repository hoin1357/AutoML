"""Check strict point-in-time event aggregation against the operator's CSV inputs."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from harness.service_ontology.enrichment import attach_scheduled_events_asof


pytestmark = pytest.mark.local_contract
EVENT_HEADER = "event_date,published_at,scale,event_type\n"


def _write(path, content):
    path.write_text(content, encoding="utf-8")
    return path


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _attach(base, events, directory, **options):
    result = attach_scheduled_events_asof(base, events, directory, **options)
    output = Path(result["features"])
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    receipt_path = Path(result["receipt"])
    assert receipt_path.name == "scheduled_events_asof_receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt["source_hashes"] == {"base": _digest(base), "events": _digest(events)}
    assert receipt["enriched_features_sha256"] == _digest(output)
    assert receipt["row_count"] == len(rows)
    assert receipt["future_leakage_rows"] == 0
    return rows, receipt


def test_strict_nanosecond_cutoff_grain_ties_order_and_hashes(tmp_path):
    # The first two decisions use different written dates for the same UTC target.
    base = _write(tmp_path / "base.csv", "key,origin,target_date\n"
                  "003,2024-05-01T00:00:00.000000002Z,2024-05-02\n"
                  "001,2024-05-01T01:00:00.000000001+01:00,2024-05-01T22:30:00-02:00\n"
                  "001,2024-05-01T01:00:00.000000001+01:00,2024-05-01T22:30:00-02:00\n"
                  "004,2024-05-01,2024-05-03\n")
    calendar = [
        "2024-05-02,2024-05-01T00:00:00.000000002Z,99,late",
        "2024-05-02,2024-05-01T00:00:00.000000001Z,6,added",
        "2024-05-01T22:00:00-02:00,2024-04-30T19:00:00-05:00,4,beta",
        "2024-05-02,2024-05-01,4,alpha",
        "2024-05-02,2024-06-07,100,later",
    ]
    events = _write(tmp_path / "events.csv", EVENT_HEADER + "\n".join(calendar) + "\n")
    rows, receipt = _attach(base, events, tmp_path / "out")
    assert [row["key"] for row in rows] == ["003", "001", "001", "004"]
    assert rows[1] == rows[2]
    assert [row["has_scheduled_event"] for row in rows] == ["1", "1", "1", "0"]
    assert [row["scheduled_event_count"] for row in rows] == ["3", "2", "2", "0"]
    assert [row["scheduled_event_max_scale"] for row in rows] == ["6.0", "4.0", "4.0", "0.0"]
    assert [row["scheduled_event_total_scale"] for row in rows] == ["14.0", "8.0", "8.0", "0.0"]
    assert [row["scheduled_event_primary_type"] for row in rows] == ["added", "alpha", "alpha", "none"]
    assert receipt["matched_rows"] == 3
    assert receipt["filtered_future_events"] == 2 + 3 + 3
    assert receipt["distinct_history_years"] == 0
    assert receipt["history_coverage_warning"]

    _write(events, EVENT_HEADER + "\n".join(reversed(calendar)) + "\n")
    same_rows, reordered = _attach(base, events, tmp_path / "out")
    assert same_rows == rows
    assert reordered["enriched_features_sha256"] == receipt["enriched_features_sha256"]


@pytest.mark.parametrize("second_year", [False, True])
def test_history_years_only_cover_observed_matched_past_dates(tmp_path, second_year):
    base = _write(tmp_path / "base.csv", "origin,target_date\n"
                  "2020-12-31,2021-01-01\n2021-12-31,2022-01-01\n"
                  "2022-12-31,2023-01-01\n2024-12-31,2024-12-31\n2024-12-31,2025-01-01\n")
    events = _write(tmp_path / "events.csv", EVENT_HEADER
                    + "2020-01-01,2019-01-01,1,unmatched\n"
                    + "2021-01-01,2020-12-30,1,first\n"
                    + ("2022-01-01,2021-12-30,1,second\n" if second_year else "")
                    + "2023-01-01,2022-12-31,1,too-late\n"
                    + "2024-12-31,2024-12-30,1,on-last-origin-day\n"
                    + "2025-01-01,2024-12-30,1,upcoming\n")
    _, receipt = _attach(base, events, tmp_path / "out")
    assert receipt["distinct_history_years"] == 1 + int(second_year)
    assert bool(receipt["history_coverage_warning"]) is (not second_year)


def test_custom_headers_optional_type_signed_scales_and_empty_schedule(tmp_path):
    base = _write(tmp_path / "base.csv", "decision,day\n2024-01-03,2024-01-05\n")
    events = _write(tmp_path / "events.csv", "day,release,size\n"
                    "2024-01-05,2024-01-02,-2\n2024-01-05,2024-01-01,-3\n")
    opts = dict(origin_column="decision", target_date_column="day", event_date_column="day",
                published_at_column="release", scale_column="size", event_type_column=None)
    rows, _ = _attach(base, events, tmp_path / "out", **opts)
    assert "scheduled_event_primary_type" not in rows[0]
    assert rows[0]["scheduled_event_total_scale"] == "-5.0"
    assert rows[0]["scheduled_event_max_scale"] == "-2.0"

    _write(events, "day,release,size\n")
    rows, receipt = _attach(base, events, tmp_path / "out", **opts)
    assert rows[0]["scheduled_event_count"] == "0"
    assert rows[0]["scheduled_event_total_scale"] == "0.0"
    assert receipt["matched_rows"] == receipt["filtered_future_events"] == receipt["distinct_history_years"] == 0
    assert receipt["history_coverage_warning"]


def test_zero_scale_events_still_count(tmp_path):
    base = _write(tmp_path / "base.csv", "origin,target_date\n2024-01-02,2024-01-03\n")
    events = tmp_path / "events.csv"
    for first, second in [("-0.0", "0.0"), ("0.0", "-0.0")]:
        _write(events, EVENT_HEADER + f"2024-01-03,2024-01-01,{first},two\n"
               + f"2024-01-03,2024-01-01,{second},two\n")
        rows, _ = _attach(base, events, tmp_path / "out")
        assert rows[0]["has_scheduled_event"] == "1"
        assert rows[0]["scheduled_event_count"] == "2"
        assert rows[0]["scheduled_event_max_scale"] == rows[0]["scheduled_event_total_scale"] == "0.0"


@pytest.mark.parametrize(("calendar", "message"), [
    ("invalid-date,2024-01-01,1,notice", "ISO dates"),
    ("2024-01-03,2024-13-01,1,notice", "invalid timestamp"),
    ("2024-01-03,2024-01-01,nan,notice", "finite"),
    ("2024-01-03,2024-01-01,inf,notice", "finite"),
    ("2024-01-03,2024-01-01,,notice", "finite"),
    ("2024-01-03,2024-01-01,2,  ", "types"),
    ("2024-01-03,2024-01-01,1e308,a\n2024-01-03,2024-01-01,1e308,b", "totals must be finite"),
])
def test_invalid_calendar_cannot_publish(tmp_path, calendar, message):
    base = _write(tmp_path / "base.csv", "origin,target_date\n2024-01-02,2024-01-03\n")
    events = _write(tmp_path / "events.csv", EVENT_HEADER + calendar + "\n")
    directory = tmp_path / "out"
    with pytest.raises(ValueError, match=message):
        attach_scheduled_events_asof(base, events, directory)
    assert not directory.exists()


def test_no_output_column_or_input_path_clobber(tmp_path):
    header = "origin,target_date,HAS_SCHEDULED_EVENT\n"
    base = _write(tmp_path / "base.csv", header + "2024-01-01,2024-01-02,7\n")
    events = _write(tmp_path / "events.csv", EVENT_HEADER)
    with pytest.raises(ValueError, match="collide"):
        attach_scheduled_events_asof(base, events, tmp_path)
    base = _write(tmp_path / "scheduled_events_features.csv", "origin,target_date\n2024-01-01,2024-01-02\n")
    original = base.read_bytes()
    with pytest.raises(ValueError, match="distinct"):
        attach_scheduled_events_asof(base, events, tmp_path)
    assert base.read_bytes() == original
    assert not (tmp_path / "scheduled_events_asof_receipt.json").exists()
