"""Opt-in, fit-free fixed-history timing geometry for developer experiments.

Importing this module does nothing. It does not read data, accept a calendar
convention, select a model or authorize work. Before using it, the caller must
have already frozen the original earlier membership, chosen exact counts, and
registered an agreed chronological key. Output is private row positions, not
evaluation or split authority. There is no Studio, worker, or packaging hook.
"""
from dataclasses import dataclass, field

Key = tuple[int, int]
_MAX_MEMBERS = 100_000
_MAX_WINDOWS = 8


class GeometryHeld(ValueError):
    """The requested geometry cannot be proved without a new decision."""


class BoundaryAmbiguous(GeometryHeld):
    """Two endpoint conventions change these aggregate per-window counts."""

    def __init__(self, counts: tuple[int, ...]):
        super().__init__("validation_window_endpoint_ambiguous")
        self.differing_counts = counts


@dataclass(frozen=True, slots=True)
class ArchiveTiming:
    origin: Key
    target: Key


@dataclass(frozen=True, slots=True)
class WindowPlan:
    history_count: int
    validation_count: int
    window_count: int
    minimum_train: int
    minimum_validation: int


@dataclass(frozen=True, slots=True)
class Window:
    ordinal: int
    train_indices: tuple[int, ...] = field(repr=False)
    validation_indices: tuple[int, ...] = field(repr=False)
    train_targets_purged: int
    validation_targets_outside: int


@dataclass(frozen=True, slots=True)
class Geometry:
    windows: tuple[Window, ...]
    unused_trailing_origins: int


def _require(valid, reason):
    if not valid:
        raise GeometryHeld(reason)


def _key(key):
    return (type(key) is tuple and len(key) == 2
            and all(type(i) is int and -(2**63) <= i < 2**63 for i in key))


def fixed_history_windows(
    earlier: tuple[ArchiveTiming, ...],
    plan: WindowPlan,
    *,
    original_later_start: Key,
    current,
    enabled: bool = False,
) -> Geometry:
    """Build disjoint chronological validation blocks behind an original cut.

    Training uses only the immediate, fixed-size history before each block
    and drops every outcome reaching that block's start. Validation outcomes
    must stay between the first and last origin keys in their own block,
    inclusive. If a target lies after the last contained key yet before the
    next assigned origin, do not silently choose an endpoint policy.

    Timing is only from an already admitted archive. Reuse of earlier blocks
    in the history of later blocks does not make these independent tests,
    prove time-of-availability, or change the original later cohort.
    """
    _require(enabled is True and callable(current), "geometry_disabled")

    def check():
        try:
            allowed = current() is True
        except Exception:
            allowed = False
        _require(allowed, "geometry_inactive")

    check()
    _require(type(earlier) is tuple and 3 <= len(earlier) <= _MAX_MEMBERS
             and type(plan) is WindowPlan and _key(original_later_start),
             "invalid_geometry_contract")
    h, v, n, mt, mv = (plan.history_count, plan.validation_count, plan.window_count,
                       plan.minimum_train, plan.minimum_validation)
    _require(all(type(i) is int for i in (h, v, n, mt, mv))
             and 2 <= n <= _MAX_WINDOWS and 1 <= mt <= h and 1 <= mv <= v
             and h + n * v <= len(earlier), "invalid_geometry_sizes")
    previous = None
    for row in earlier:
        check()
        _require(type(row) is ArchiveTiming and _key(row.origin) and _key(row.target)
                 and row.origin < row.target < original_later_start
                 and (previous is None or previous < row.origin),
                 "unproven_original_earlier_order")
        previous = row.origin

    windows = []
    divergence = []
    too_thin = False
    for ordinal in range(1, n + 1):
        check()
        first = h + (ordinal - 1) * v
        stop = first + v
        start_key = earlier[first].origin
        last_key = earlier[stop - 1].origin
        next_key = earlier[stop].origin if stop < len(earlier) else original_later_start
        train = []
        validation = []
        uncertain = 0
        for i in range(first - h, first):
            check()
            if earlier[i].target < start_key:
                train.append(i)
        for i in range(first, stop):
            check()
            end = earlier[i].target
            if start_key <= end <= last_key:
                validation.append(i)
            elif last_key < end < next_key:
                uncertain += 1
        too_thin |= len(train) < mt or len(validation) < mv
        divergence.append(uncertain)
        windows.append(Window(ordinal, tuple(train), tuple(validation), h - len(train), v - len(validation)))
    check()
    if any(divergence):
        raise BoundaryAmbiguous(tuple(divergence))
    _require(not too_thin, "insufficient_geometry_after_purge")
    return Geometry(tuple(windows), len(earlier) - h - n * v)
