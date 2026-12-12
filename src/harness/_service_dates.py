"""Resolve effective dates in the service's calendar."""

from datetime import date, datetime, tzinfo


def service_date(value: str | datetime, zone: tzinfo) -> date:
    """Keep calendar dates and local wall times, and convert offset-aware instants."""
    if isinstance(value, str):
        if len(value) == 10:
            return date.fromisoformat(value)
        value = datetime.fromisoformat(value)
    if value.utcoffset() is not None:
        value = value.astimezone(zone)
    return value.date()
