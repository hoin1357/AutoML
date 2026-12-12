import json
from datetime import UTC, date, datetime
from html import escape
from urllib.parse import urlsplit

import pandas as pd
import pytest

from harness.service_ontology._public_connectors import (
    EnrichmentInputs, PublicFetchError, _public_holidays, _us_statutory_days, connector_spec,
)
from harness.service_ontology._us_holiday_calendar import OPM_URL
from harness.service_ontology import _public_connectors
from harness.service_ontology.enrichment import build_enriched_asof_frame, enrich_ontology
from test_ontology_enrichment import _ontology, _reference


def _web_page(years=(2021, 2022, 2023)):
    tables = []
    for year in years:
        rows = [f"<tr><td>{day:%A, %B %d} <span>*</span></td><td>{escape(title)}</td></tr>"
                for day, title in _us_statutory_days(year).items()]
        rows.append("<tr><td>Thursday, January 20</td><td>Inauguration Day</td></tr>")
        tables.append(f"<table><caption>{year} Holiday Schedule</caption>{''.join(rows)}</table>")
    return "".join(tables).encode()


def test_us_official_calendar_preserves_actual_and_observed_dates_and_proximity():
    options = EnrichmentInputs(country="US", date_start=date(2022, 1, 1), date_end=date(2022, 1, 3),
                               holiday_provider="us_opm")

    def fetch(url):
        assert url == OPM_URL
        return _web_page()

    result = _public_holidays(options, fetch)
    first, second, third = result.rows
    assert first["holiday_name"] == "New Year's Day"
    assert first["is_public_holiday"] is True
    assert first["published_at"] == "2021-12-30T00:00:00Z"
    assert (first["days_since_public_holiday"], first["days_until_public_holiday"]) == (0, 0)
    assert (first["prev_holiday_name"], first["days_since_prev_holiday"]) == ("New Year's Day", 1)
    assert (first["next_holiday_name"], first["days_until_next_holiday"]) == ("Birthday of Martin Luther King, Jr.", 16)
    assert second["is_public_holiday"] is False
    assert (third["days_since_public_holiday"], third["days_until_public_holiday"]) == (2, 14)
    assert result.sources[0].url == OPM_URL
    assert connector_spec("public_holidays", holiday_provider="us_opm").feature_cols[-2:] == (
        "days_since_public_holiday", "days_until_public_holiday",
    )
    assert connector_spec("public_holidays").feature_cols == (
        "holiday_name", "is_public_holiday", "prev_holiday_name", "days_since_prev_holiday",
        "next_holiday_name", "days_until_next_holiday",
    )


def test_us_official_calendar_rejects_observance_mismatch():
    options = EnrichmentInputs(country="US", date_start=date(2022, 6, 20), date_end=date(2022, 6, 22),
                               holiday_provider="us_opm")
    with pytest.raises(PublicFetchError, match="disagrees with the recurring statute in 2022"):
        _public_holidays(options, lambda _: _web_page().replace(b"Monday, June 20", b"Tuesday, June 21"))


def test_holiday_uses_local_service_day_and_includes_exact_publication(tmp_path):
    ontology = enrich_ontology(
        _ontology(_reference("public_holidays")), tmp_path, country="US", timezone="America/New_York",
        date_start="2022-01-01", date_end="2022-01-02", holiday_provider="us_opm",
        fetcher=lambda _: _web_page(),
    )
    calendar = next(table for table in ontology.inventory if table.external_reference_id == "public_holidays")
    fields = {column.name: column for column in calendar.columns}
    assert fields["holiday_name"].nullable and fields["holiday_name"].data_type == "string"
    assert fields["prev_holiday_name"].data_type == fields["next_holiday_name"].data_type == "string"
    base = pd.DataFrame({
        "decision_day": ["2022-01-02T01:00:00Z"] * 2,
        "country_code": ["US"] * 2,
        "origin": ["2021-12-29T23:59:59.999999999Z", "2021-12-30T00:00:00Z"],
    })
    result = build_enriched_asof_frame(base, ontology, tmp_path).frame
    assert pd.isna(result.loc[0, "public_holidays__holiday_name"])
    assert result.loc[1, "public_holidays__holiday_name"] == "New Year's Day"
    assert result.loc[1, "public_holidays__next_holiday_name"] == "Birthday of Martin Luther King, Jr."
    assert result.loc[1, "public_holidays__days_until_next_holiday"] == 16


def test_new_federal_holiday_has_distinct_pre_and_post_enactment_editions():
    options = EnrichmentInputs(country="US", date_start=date(2021, 6, 18), date_end=date(2021, 6, 18),
                               holiday_provider="us_opm")
    old, new = _public_holidays(options, lambda _: _web_page(years=(2020, 2021, 2022))).rows
    assert not old["is_public_holiday"]
    assert old["next_holiday_name"] == "Independence Day"
    assert new["holiday_name"] == "Juneteenth National Independence Day"
    assert new["published_at"] == "2021-06-18T04:00:00Z"


def test_nager_captures_adjacent_year_holidays_without_backdating(monkeypatch):
    class CalendarClock(datetime):
        @classmethod
        def now(cls, zone=None):
            return cls(2025, 12, 30, 23, tzinfo=UTC).astimezone(zone)

    monkeypatch.setattr(_public_connectors, "datetime", CalendarClock)
    years = []

    def fetch(url):
        year, country = urlsplit(url).path.split("/")[-2:]
        years.append(year)
        return json.dumps([
            {"date": f"{year}-01-01", "localName": "새해", "countryCode": country,
             "global": True, "types": ["Public"]},
            {"date": f"{year}-12-25", "localName": "크리스마스", "countryCode": country,
             "global": True, "types": ["Public"]},
        ]).encode()

    options = EnrichmentInputs(country="KR", date_start=date(2026, 1, 1), date_end=date(2026, 1, 1),
                               timezone="Asia/Seoul")
    dataset = _public_holidays(options, fetch)
    row, = dataset.rows
    assert years == ["2026", "2025"]
    assert row["holiday_name"] == "새해"
    assert row["prev_holiday_name"] == "크리스마스"
    assert row["days_since_prev_holiday"] == 7
    assert row["published_at"] == "2025-12-30T23:00:00Z"
