from datetime import date
from html import escape

import pytest

from harness.service_ontology._public_connectors import (
    EnrichmentInputs, PublicFetchError, _public_holidays, _us_statutory_days, connector_spec,
)
from harness.service_ontology._us_holiday_calendar import OPM_URL


def _web_page():
    tables = []
    for year in (2021, 2022, 2023):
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
    assert second["is_public_holiday"] is False
    assert (third["days_since_public_holiday"], third["days_until_public_holiday"]) == (2, 14)
    assert result.sources[0].url == OPM_URL
    assert connector_spec("public_holidays", holiday_provider="us_opm").feature_cols[-2:] == (
        "days_since_public_holiday", "days_until_public_holiday",
    )
    assert connector_spec("public_holidays").feature_cols == ("holiday_name", "is_public_holiday")


def test_us_official_calendar_rejects_observance_mismatch():
    options = EnrichmentInputs(country="US", date_start=date(2022, 6, 20), date_end=date(2022, 6, 22),
                               holiday_provider="us_opm")
    with pytest.raises(PublicFetchError, match="disagrees with the recurring statute in 2022"):
        _public_holidays(options, lambda _: _web_page().replace(b"Monday, June 20", b"Tuesday, June 21"))
