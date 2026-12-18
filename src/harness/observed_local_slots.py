"""Inactive development-only calendar tool with explicit DST and missingness policy.

An independently verified host must admit and consume the exact view/plan
receipt before invoking this kernel. It issues no approval, discovers no real
source, fits nothing, and confers no report or official evaluation permission.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import io
from math import fsum, isfinite
import re
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, model_validator

from ._artifact_io import sha256
from .contracts.common import Contract, ISODate, SHA256, canonical_sha256
from .observed_association import MAX_BYTES, MAX_COLUMNS, MAX_ROWS, PhysicalColumn, _numeric
from .observed_grouped_summary import _stat

_MAX_DAYS = 1830
_MAX_GRID = 250_000
_UTC_TEXT = re.compile(r'\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::00)?(?:Z|\+00:00)\Z', re.ASCII)
_UNIT = Annotated[str, Field(min_length=1, max_length=32, pattern=r'^[A-Za-z][A-Za-z0-9 ._/%-]*$')]
_ZONE = Annotated[str, Field(min_length=3, max_length=80, pattern=r'^(UTC|[A-Za-z_+-][A-Za-z0-9_+-]*(/[A-Za-z0-9_.+\-]+)+)$')]
Statistic = Literal['count', 'mean', 'median', 'iqr', 'range']


class AggregateLocalSlots(Contract, frozen=True):
    action: Literal['aggregate_local_slots']
    timestamp_utc: PhysicalColumn
    measure: PhysicalColumn
    measure_unit: _UNIT
    timezone_name: _ZONE
    start_local_day: ISODate
    end_local_day: ISODate
    interval_minutes: Literal[5, 10, 15, 20, 30, 60]
    group_by: Literal['weekday_weekend_local_slot_and_fold']
    weekend_rule: Literal['iso_saturday_sunday']
    dst_fold: Literal['separate']
    day_length: Literal['actual_zone']
    input_order: Literal['utc_sort', 'require_utc_ascending']
    missingness: Literal['count_and_skip', 'reject_any']
    statistics: list[Statistic] = Field(min_length=1, max_length=5)
    minimum_valid_n: Annotated[int, Field(ge=1, le=10_000)]
    # If already verified source labels are named, require both and verify
    # their index base against actual elapsed UTC time. Never infer from rows.
    settlement_date: PhysicalColumn | None
    settlement_period: PhysicalColumn | None
    settlement_period_base: Literal[0, 1] | None

    @model_validator(mode='after')
    def exact_scope(self):
        d, p, base = self.settlement_date, self.settlement_period, self.settlement_period_base
        fields = [v for v in (self.timestamp_utc, self.measure, d, p) if v is not None]
        days = (date.fromisoformat(self.end_local_day) - date.fromisoformat(self.start_local_day)).days
        if (not 0 < days <= _MAX_DAYS or len(fields) != len(set(fields))
                or (d is None) != (p is None) or (d is None) != (base is None)
                or len(self.statistics) != len(set(self.statistics))):
            raise ValueError('observed_local_slot_invalid_plan')
        if self.timezone_name.split('/')[0] in {'posix', 'right'} or '..' in self.timezone_name:
            raise ValueError('observed_local_slot_invalid_zone')
        return self

    def digest(self):
        return canonical_sha256({'contract': 'observed-local-slot-plan.v1', 'plan': self.model_dump(mode='json')})


class LocalSlotAuthority(Contract, frozen=True):
    scope: Literal['development_description_only']
    project_id: Annotated[str, Field(pattern=r'^[0-9a-f]{32}$')]
    claim_sha256: SHA256
    consent_sha256: SHA256
    view_sha256: SHA256
    plan_sha256: SHA256
    # Independently authorized statistical release floor. Coverage counts for
    # the fixed public time grid must be releasable under the source claim.
    minimum_release_n: Annotated[int, Field(ge=1, le=10_000)]


@dataclass(frozen=True)
class _Slot:
    day: date
    period: int  # zero-based, ordered by actual elapsed UTC time since local midnight
    key: tuple[str, str, int]


def _utc_start(day, zone):
    wall = datetime.combine(day, datetime.min.time())
    a = wall.replace(tzinfo=zone, fold=0).astimezone(timezone.utc)
    b = wall.replace(tzinfo=zone, fold=1).astimezone(timezone.utc)
    # Do not guess a timestamp for a skipped or ambiguous local midnight.
    if a != b or a.astimezone(zone).replace(tzinfo=None) != wall:
        raise ValueError('observed_local_slot_unsupported_midnight')
    return a


def _grid(plan, check_limits):
    try:
        zone = ZoneInfo(plan.timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError('observed_local_slot_unavailable_zone') from None
    first, end = date.fromisoformat(plan.start_local_day), date.fromisoformat(plan.end_local_day)
    step = timedelta(minutes=plan.interval_minutes)
    slots, days, expected = {}, {}, {}
    day = first
    while day < end:
        check_limits()
        tomorrow = day + timedelta(days=1)
        start, stop = _utc_start(day, zone), _utc_start(tomorrow, zone)
        span = stop - start
        total = span // step
        if total <= 0 or span % step or len(slots) + total > _MAX_GRID:
            raise ValueError('observed_local_slot_unaligned_grid')
        days[total] = days.get(total, 0) + 1
        day_type = 'weekday' if day.isoweekday() <= 5 else 'weekend'
        for period in range(total):
            stamp = start + period * step
            wall = stamp.astimezone(zone)
            minute = wall.hour * 60 + wall.minute
            if wall.date() != day or wall.second or minute % plan.interval_minutes:
                raise ValueError('observed_local_slot_unaligned_grid')
            key = (day_type, f'{wall.hour:02d}:{wall.minute:02d}', wall.fold)
            slots[stamp] = _Slot(day, period, key)
            expected[key] = expected.get(key, 0) + 1
        day = tomorrow
    return slots, expected, days


def _utc(text):
    if not _UTC_TEXT.fullmatch(text):
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _check_label(row, fields, plan, slot):
    if plan.settlement_date is None:
        return
    local_day, period = (row[fields[c]] for c in (plan.settlement_date, plan.settlement_period))
    if local_day != slot.day.isoformat() or period != str(slot.period + plan.settlement_period_base):
        raise ValueError('observed_local_slot_publisher_labels_mismatch')


def _read(plan, view, slots, check_limits):
    missing = {'invalid_utc': 0, 'outside_local_window': 0, 'off_grid': 0}
    result, seen = [], set()
    low, high = next(iter(slots)), next(reversed(slots)) + timedelta(minutes=plan.interval_minutes)
    last = None
    try:
        with io.TextIOWrapper(io.BytesIO(view), encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, ())
            fields = {name: idx for idx, name in enumerate(header)}
            names = {c for c in (plan.timestamp_utc, plan.measure, plan.settlement_date, plan.settlement_period) if c is not None}
            if not 0 < len(header) <= MAX_COLUMNS or len(fields) != len(header) or not names <= set(fields):
                raise ValueError('observed_local_slot_schema_mismatch')
            for n, row in enumerate(reader, 1):
                if n % 256 == 0:
                    check_limits()
                if n > MAX_ROWS or len(row) != len(header):
                    raise ValueError('observed_local_slot_invalid_rows')
                stamp = _utc(row[fields[plan.timestamp_utc]])
                if stamp is None:
                    missing['invalid_utc'] += 1
                    continue
                if not low <= stamp < high:
                    missing['outside_local_window'] += 1
                    continue
                if stamp not in slots:
                    missing['off_grid'] += 1
                    continue
                if stamp in seen:
                    raise ValueError('observed_local_slot_duplicate_utc')
                if plan.input_order == 'require_utc_ascending' and last is not None and stamp <= last:
                    raise ValueError('observed_local_slot_order_mismatch')
                seen.add(stamp)
                last = stamp
                _check_label(row, fields, plan, slots[stamp])
                result.append((stamp, row[fields[plan.measure]]))
    except (UnicodeError, csv.Error):
        raise ValueError('observed_local_slot_invalid_rows') from None
    if plan.input_order == 'utc_sort':
        result.sort(key=lambda x: x[0])
    return result, missing


def aggregate_local_slots(plan, *, authority, project_id, view, check_limits):
    """Measure only the admitted development view; never select a comparison or forecast."""
    check_limits()
    if type(plan) is not AggregateLocalSlots or type(authority) is not LocalSlotAuthority:
        raise PermissionError('observed_local_slot_authority_required')
    plan = AggregateLocalSlots.model_validate_json(plan.model_dump_json())
    authority = LocalSlotAuthority.model_validate_json(authority.model_dump_json())
    if (authority.project_id != project_id or authority.plan_sha256 != plan.digest()
            or type(view) is not bytes or not 0 < len(view) <= MAX_BYTES or sha256(view) != authority.view_sha256):
        raise PermissionError('observed_local_slot_binding_mismatch')
    if plan.minimum_valid_n < authority.minimum_release_n:
        raise PermissionError('observed_local_slot_release_floor')
    slots, expected, days = _grid(plan, check_limits)
    rows, exclusions = _read(plan, view, slots, check_limits)
    buckets = {key: {'values': [], 'missing_measure': 0, 'invalid_measure': 0} for key in expected}
    for stamp, raw in rows:
        item = buckets[slots[stamp].key]
        value = _numeric(raw)
        if value is not None:
            item['values'].append(value)
        else:
            item['missing_measure' if raw == '' else 'invalid_measure'] += 1
    measured = []
    for key, item in buckets.items():
        check_limits()
        values = sorted(item['values'])
        n = len(values)
        missing, invalid = item['missing_measure'], item['invalid_measure']
        absent = expected[key] - n - missing - invalid
        supported = n >= plan.minimum_valid_n
        if plan.missingness == 'reject_any' and (absent or missing or invalid or exclusions['invalid_utc'] or exclusions['off_grid']):
            raise ValueError('observed_local_slot_incomplete')
        statistics = []
        if supported:
            for metric in plan.statistics:
                value = n if metric == 'count' else fsum(v/n for v in values) if metric == 'mean' else _stat(metric, values)
                if not isfinite(value):
                    raise ValueError('observed_local_slot_numeric_overflow')
                statistics.append({'name': metric, 'value': value})
        measured.append({'day_type': key[0], 'local_slot': key[1], 'fold': key[2], 'expected_intervals': expected[key],
                         'missing_intervals': absent, 'missing_measure': missing, 'invalid_measure': invalid, 'valid_n': n,
                         'status': 'measured' if supported else 'no_valid_data' if n == 0 else 'below_selected_minimum',
                         'statistics': statistics})
    # Order for reading, never a score ranking. No per-row timestamp leaves the worker.
    measured.sort(key=lambda row: (row['day_type'], row['local_slot'], row['fold']))
    grid_digest = canonical_sha256([(stamp.isoformat(), slot.day.isoformat(), slot.period, slot.key) for stamp, slot in slots.items()])
    order_digest = canonical_sha256([stamp.isoformat() for stamp, _ in rows])
    evidence = {'kind': 'observed_local_slots.v1', 'scope': authority.scope, 'prediction': False,
                'official_evaluation': False, 'plan_sha256': authority.plan_sha256,
                'method': plan.model_dump(mode='json', include={'timezone_name', 'interval_minutes',
                    'start_local_day', 'end_local_day', 'group_by', 'weekend_rule', 'dst_fold', 'day_length',
                    'input_order', 'missingness', 'statistics', 'minimum_valid_n', 'measure_unit'}),
                'expected_intervals': len(slots), 'observed_intervals': len(rows),
                'local_day_lengths': [{'expected_intervals': total, 'days': n} for total, n in sorted(days.items())],
                'timezone_grid_sha256': grid_digest, 'utc_order_sha256': order_digest,
                'exclusions': exclusions, 'buckets': measured}
    check_limits()
    return {'evidence_id': canonical_sha256({'authority': authority.model_dump(mode='json'), 'evidence': evidence}), **evidence}
