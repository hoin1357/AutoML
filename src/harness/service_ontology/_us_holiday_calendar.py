"""Read recurring nationwide holidays from the official federal schedule."""

import re
from bisect import bisect_left, bisect_right
from html.parser import HTMLParser


OPM_HOST = "www.opm.gov"
OPM_PATH = "/policy-data-oversight/pay-leave/federal-holidays/"
OPM_URL = f"https://{OPM_HOST}{OPM_PATH}"
US_HOLIDAY_LAW = "https://uscode.house.gov/view.xhtml?req=granuleid:USC-prelim-title5-section6103"

_SCHEDULE = re.compile(r"(\d{4}) Holiday Schedule")
_DAY = re.compile(r"([A-Za-z]+),\s+([A-Za-z]+)\s+(\d{1,2})\s*\**")
_MONTHS = {month: number for number, month in enumerate((
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
    "November", "December",
), 1)}
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _name(text):
    return " ".join(text.replace("’", "'").split())


class _Schedules(HTMLParser):
    def __init__(self):
        super().__init__()
        self.schedules = {}
        self.year = None
        self.field = None
        self.text = []
        self.row = []

    def handle_starttag(self, tag, attrs):
        if tag in ("caption", "td"):
            self.field = tag
            self.text = []
        if tag == "tr":
            self.row = []

    def handle_data(self, data):
        if self.field is not None:
            self.text.append(data)

    def handle_endtag(self, tag):
        if tag == self.field:
            text = _name("".join(self.text))
            self.field = None
            if tag == "caption":
                match = _SCHEDULE.fullmatch(text)
                if match:
                    self.year = int(match[1])
                    if self.year in self.schedules:
                        raise ValueError("OPM repeated a federal holiday schedule.")
                    self.schedules[self.year] = []
            else:
                self.row.append(text)
        if tag == "tr" and self.year is not None and self.row:
            self.schedules[self.year].append(tuple(self.row))
        if tag == "table":
            self.year = None


def verify_opm_schedules(body, expected):
    """Match every recurring entry to the observed date dictated by the statute."""
    parser = _Schedules()
    parser.feed(body.decode("utf-8"))
    parser.close()
    for year, schedule in expected.items():
        missing = dict(schedule)
        dates_by_name = {_name(title): day for day, title in schedule.items()}
        for entry in parser.schedules.get(year, []):
            if len(entry) != 2:
                raise ValueError("OPM returned an unrecognized holiday row.")
            label, title = entry
            if title not in dates_by_name:
                continue  # The statutory scope excludes regional and non-recurring declarations.
            day = dates_by_name[title]
            description = _DAY.fullmatch(label)
            if (not description or description[1] != _WEEKDAYS[day.weekday()]
                    or _MONTHS.get(description[2]) != day.month or int(description[3]) != day.day
                    or missing.pop(day, None) is None):
                raise ValueError(f"OPM holiday date disagrees with the recurring statute in {year}.")
        if missing:
            raise ValueError(f"OPM did not verify the complete recurring federal schedule for {year}.")


def statutory_proximity(days, names):
    """Return distances around each day, including holidays outside the requested date range."""
    known = sorted(names)
    for day in days:
        after = bisect_right(known, day)
        before = bisect_left(known, day) - 1
        if before < 0 or after == len(known):
            raise ValueError("The holiday schedule needs adjacent dates to verify holiday proximity.")
        yield day, known[before], known[after]


def holiday_features(day, before, after, names):
    return {
        "holiday_name": names.get(day, ""),
        "is_public_holiday": day in names,
        "prev_holiday_name": names[before],
        "days_since_prev_holiday": (day - before).days,
        "next_holiday_name": names[after],
        "days_until_next_holiday": (after - day).days,
    }
