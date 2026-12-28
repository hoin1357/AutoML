"""Metadata-only single-source retrospective archive chronology plan.

An observation-period date is not an availability timestamp. This separate
contract makes no point-in-time, prospective forecast or publication claim.
Only the LLM proposes semantics; the app validates documentary facts and the
explicit boundaries before source acquisition. No body IO or scoring here.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import re
from typing import Literal, get_args

from pydantic import Field, model_validator

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.broker.codex_transport import CODEX_EFFORTS, _prompt_message
from harness.broker.context import RoleContext
from harness.broker.dot_transport import _schema_status
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json
from harness.broker.transport import wire_schema_json
from harness.contracts.common import Contract, canonical_sha256

from .declarative_limits import (
    LEGACY_MAX_DATA_BYTES, LEGACY_MAX_ROWS, MAX_COLUMNS, MAX_DATA_BYTES,
    MAX_EXPANDED_CELLS, MAX_FEATURES, MAX_ROWS,
)
from .declarative_temporal_method import TemporalResearchMethod
from .declarative_temporal_plan import (
    TemporalColumnDescriptor, TemporalOriginCoverage, TemporalSearchWindow,
    _metadata_text, _physical_name, _close_schema, parse_temporal_clock,
)
from .declarative_temporal_partition import MIN_TRAINING_ROWS, MIN_VALIDATION_ROWS, MIN_CONFIRMATION_ROWS

MAX_ARCHIVE_PLAN_ATTEMPTS = 3
MAX_ARCHIVE_FOLDS = 5
_MAX_RESPONSE_BYTES = 64 * 1024
_URL = re.compile(r"(?i)\b(?:https?://|ftp://|file:|www\.)")
ARCHIVE_CLAIM_SCOPE = "retrospective_same_period_archive"
_ArchiveObservationDayFormat = Literal["iso-day", "dmy-slash-day", "local-timestamp-calendar-day", "dmy-slash-minute-calendar-day"]
ARCHIVE_OBSERVATION_DAY_FORMATS = get_args(_ArchiveObservationDayFormat)
_EXTENDED_FORMATS = frozenset(ARCHIVE_OBSERVATION_DAY_FORMATS) - {"iso-day"}
# Keep legacy unsupported UTC metadata representable for defer/replay. It
# is not a supported archive partition plan and is never converted to a day.
_ArchiveDocumentedFormat = Literal["iso-day", "rfc3339-utc", "dmy-slash-day", "local-timestamp-calendar-day", "dmy-slash-minute-calendar-day"]
_DMY_DAY = re.compile(r"([0-9]{2})/([0-9]{2})/([0-9]{4})\Z")
_DMY_MINUTE = re.compile(r"([0-9]{2})/([0-9]{2})/([0-9]{4}) ([0-9]{2}):([0-9]{2})\Z")
_LOCAL_TIMESTAMP = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2}) ([0-9]{2}):([0-9]{2}):([0-9]{2})\Z")


def parse_archive_boundary_day(value: str) -> date:
    """Every admitted archive cutoff and coverage bound is exact ISO day."""
    return parse_temporal_clock(value, "iso-day")


def parse_archive_observation_day(value: str, clock_format: str) -> date:
    """Read only the declared physical observation-period representation.

    The local timestamp's printed calendar day groups observations; the raw
    full timestamp remains the physical key. Neither timezone nor information
    availability follows from that date. No format detection or coercion.
    """
    if type(value) is not str or type(clock_format) is not str:
        raise ValueError("Require exact declared archive observation text and format.")
    if clock_format == "iso-day":
        return parse_archive_boundary_day(value)
    if clock_format == "dmy-slash-day":
        match = _DMY_DAY.fullmatch(value)
        if match is not None:
            day, month, year = map(int, match.groups())
            return date(year, month, day)
    if clock_format == "dmy-slash-minute-calendar-day":
        match = _DMY_MINUTE.fullmatch(value)
        if match is not None:
            day, month, year, hour, minute = map(int, match.groups())
            return datetime(year, month, day, hour, minute).date()
    if clock_format == "local-timestamp-calendar-day":
        match = _LOCAL_TIMESTAMP.fullmatch(value)
        if match is not None:
            # Validate the entire physical timestamp, not just its date prefix.
            # Naive datetime is deliberately not interpreted as an instant.
            return datetime(*map(int, match.groups())).date()
    raise ValueError("Observation day does not match the exact documented archive format.")
_NUMERIC_FEATURE = frozenset({"number", "integer", "boolean"})
_NUMERIC_TARGET = frozenset({"number", "integer"})
_FAILURES = {
    "invalid_archive_plan_schema": "Return one exact complete proposal including its method, or defer.",
    "archive_undocumented_date": "Use a documented observation-period date and its exact declared format, or defer.",
    "archive_undocumented_target": "Choose a documented numeric outcome column, or defer.",
    "archive_undocumented_feature": "Choose documented eligible same-period numeric features that are not outcome-derived, or defer.",
    "archive_undocumented_grain": "Choose a documented observation key set or documented row grain, or defer.",
    "archive_coverage_unavailable": "Documented archive period coverage is needed; do not infer the dates.",
    "archive_window_outside_coverage": "Choose earlier Search and Confirmation and a complete later held suffix within the documented period, or defer.",
    "archive_window_capacity_impossible": (
        "The reviewed one-observation-per-day documentation or the selected exact physical day-valued observation key "
        "allows at most one observation per calendar day. The current tool requires "
        f"at least {MIN_TRAINING_ROWS} training rows and {MIN_VALIDATION_ROWS} validation rows per Search fold, "
        f"{MIN_CONFIRMATION_ROWS} Confirmation rows and {MIN_VALIDATION_ROWS} Final rows. The proposed intervals "
        "cannot reach these minima even if every day has an observation. Choose wider documented chronological "
        "intervals within the approved scope, or defer. Calendar duration is only an upper bound, not a row count."
    ),
}


class ArchivePlanRejected(ValueError):
    """Bounded technical reason, never raw source or role response content."""
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class ArchiveObservationDate(Contract):
    observation_date_col: str
    description: str = Field(min_length=1, max_length=1000)


class ArchiveFeatureSemantics(Contract):
    feature_col: str
    relationship: Literal["same_period_measured", "same_period_calendar_component", "outcome_derived", "unknown"]
    description: str = Field(min_length=1, max_length=1000)


class ArchiveRowGrain(Contract):
    kind: Literal["unknown", "one_observation_per_date", "separate_observation_rows_documented"]
    description: str | None = Field(max_length=1000)

    @model_validator(mode="after")
    def evidence(self):
        if self.kind != "unknown" and self.description is None:
            raise ValueError("Documented row grain needs reviewed evidence.")
        if self.description is not None:
            _metadata_text(self.description, multiline=True)
        return self


class ArchivePublisherDescriptor(Contract):
    """Reviewed publisher facts, not inferred body statistics or as-of clocks.

    `same_period_measured` is an explicit host-reviewed documentary statement
    of same-period measurement that is not outcome-derived, not an inference
    from numeric type. `same_period_calendar_component` explicitly documents
    a non-outcome-derived numeric recurring calendar component (not an opaque ID
    or an absolute date); it may also serve as a physical grain component.
    Unknown and outcome-derived columns are ineligible.
    Observation coverage is a documented half-open enclosing period, not an
    assertion of complete daily density or observed minimum/maximum dates.
    """
    schema_version: Literal["archive-publisher-descriptor.v1"]
    table_id: Literal["input"]
    columns: list[TemporalColumnDescriptor] = Field(min_length=1, max_length=MAX_COLUMNS)
    clock_format: _ArchiveDocumentedFormat | None
    observation_coverage: TemporalOriginCoverage | None
    documented_observation_dates: list[ArchiveObservationDate] = Field(max_length=MAX_COLUMNS)
    documented_grain_keys: list[list[str]] = Field(max_length=MAX_COLUMNS)
    observation_description: str | None = Field(max_length=1000)
    documented_row_grain: ArchiveRowGrain
    documented_feature_semantics: list[ArchiveFeatureSemantics] = Field(max_length=MAX_COLUMNS)

    @model_validator(mode="after")
    def documentary_facts(self):
        columns = {c.name: c for c in self.columns}
        if len(columns) != len(self.columns):
            raise ValueError("Duplicate descriptor columns.")
        if self.observation_description is not None:
            _metadata_text(self.observation_description, multiline=True)
        if self.observation_coverage is not None:
            cover = self.observation_coverage
            # Unsupported legacy UTC descriptors retain their old metadata
            # validation and wire; no ArchiveChronologyPlan can admit them.
            boundary = (lambda value: parse_temporal_clock(value, "rfc3339-utc")) if self.clock_format == "rfc3339-utc" else parse_archive_boundary_day
            if self.clock_format is None or not boundary(cover.start)<boundary(cover.end):
                raise ValueError("Documented period requires ordered exact boundaries.")
        seen = set()
        for entry in self.documented_observation_dates:
            name = entry.observation_date_col
            if (name in seen or name not in columns or columns[name].role != "clock"
                    or columns[name].data_type not in {"date","timestamp"}
                    or (self.clock_format in {"iso-day", "dmy-slash-day"} and columns[name].data_type != "date")
                    or (self.clock_format in {"rfc3339-utc", "local-timestamp-calendar-day", "dmy-slash-minute-calendar-day"} and columns[name].data_type != "timestamp")):
                raise ValueError("Documented observation dates must refer to declared physical date fields.")
            seen.add(name)
            _metadata_text(entry.description, multiline=True)
        seen.clear()
        for entry in self.documented_feature_semantics:
            name = entry.feature_col
            if (name in seen or name not in columns
                    or entry.relationship == "same_period_measured" and columns[name].role != "input"
                    or entry.relationship == "same_period_calendar_component" and (columns[name].role not in {"input", "key"}
                        or columns[name].data_type not in _NUMERIC_TARGET)):
                raise ValueError("Require distinct declared feature semantics for physical columns.")
            seen.add(name)
            _metadata_text(entry.description, multiline=True)
        grains = set()
        for key in self.documented_grain_keys:
            members = frozenset(key)
            if (not key or len(key)>MAX_COLUMNS or len(members)!=len(key) or members in grains
                    or not members<=columns.keys() or any(columns[name].role=="outcome" for name in key)):
                raise ValueError("Documented grain needs distinct non-outcome physical columns.")
            grains.add(members)
        return self

    @property
    def descriptor_sha256(self):
        return canonical_sha256(self.model_dump(mode="json"))


class ArchiveChronologyPlan(Contract):
    schema_version: Literal["archive-chronology-plan.v1"]
    task: Literal["regression"]
    target_col: str
    feature_cols: list[str] = Field(min_length=1,max_length=MAX_FEATURES)
    grain_columns: list[str] = Field(max_length=MAX_COLUMNS)
    row_grain_table: Literal["input"] | None
    observation_date_col: str
    clock_format: _ArchiveObservationDayFormat
    search_windows: list[TemporalSearchWindow] = Field(min_length=2,max_length=MAX_ARCHIVE_FOLDS)
    freeze_cutoff: str = Field(min_length=1,max_length=20)
    confirmation_start: str = Field(min_length=1,max_length=20)
    confirmation_end: str = Field(min_length=1,max_length=20)
    final_start: str = Field(min_length=1,max_length=20)
    final_end: str = Field(min_length=1,max_length=20)
    claim_scope: Literal["retrospective_same_period_archive"]
    method: TemporalResearchMethod
    rationale: str = Field(min_length=1,max_length=1500)

    @model_validator(mode="after")
    def chronology(self):
        for name in {self.target_col,self.observation_date_col,*self.feature_cols,*self.grain_columns}:
            _physical_name(name)
        features, grains = set(self.feature_cols),set(self.grain_columns)
        if (len(features)!=len(self.feature_cols) or len(grains)!=len(self.grain_columns)
                or features & {self.target_col,self.observation_date_col}
                or self.target_col in grains | {self.observation_date_col}
                or bool(grains)==(self.row_grain_table is not None)):
            raise ValueError("Require distinct target/predictors/date and explicit one observation grain choice.")
        clock = parse_archive_boundary_day
        freeze, c0, c1, f0, f1 = map(clock,(self.freeze_cutoff,self.confirmation_start,self.confirmation_end,self.final_start,self.final_end))
        if not freeze<=c0<c1<=f0<f1:
            raise ValueError("Require chronological disjoint Search, Confirmation and later final interval.")
        previous_cutoff,previous_end=None,None
        for i,window in enumerate(self.search_windows,1):
            train,start,end=map(clock,(window.train_cutoff,window.validation_start,window.validation_end))
            if (window.fold_id!=f"fold-{i}" or not train<=start<end<=freeze
                    or previous_cutoff is not None and train<=previous_cutoff
                    or previous_end is not None and start<previous_end):
                raise ValueError("Require sequential expanding Search folds with disjoint later validation intervals.")
            previous_cutoff,previous_end=train,end
        _metadata_text(self.rationale,multiline=True)
        return self

    @property
    def plan_sha256(self):return canonical_sha256(self.model_dump(mode="json"))


class ArchiveAdmissionProposal(Contract):
    action: Literal["propose","defer"]
    plan: ArchiveChronologyPlan | None
    reason: str = Field(min_length=1,max_length=1000)

    @model_validator(mode="after")
    def branch(self):
        if (self.action=="propose")!=(self.plan is not None):
            raise ValueError("Propose needs complete explicit plan; defer needs null.")
        _metadata_text(self.reason,multiline=True)
        return self


_ARCHIVE_INSTRUCTION = """You are the app's retrospective archive chronology planning role before the single source is retrieved. Choose an explicit numeric regression study within the accepted goal, or defer. This mode evaluates same-period archived measurements on later observation periods; it is NOT a point-in-time forecast and does not demonstrate what information was available then. No publication, settlement, availability or prediction-decision clocks are known or assumed. No rows, counts, outcomes, scores, statistics or locators are supplied. If the user's goal requires a future forecast or as-of availability, defer rather than changing its meaning.
Use the reviewed documentary facts. Choose one documented numeric outcome, a documented observation-period date, one documented physical observation key set or explicitly documented row grain (grain_columns=[] and row_grain_table="input"), and a nonempty exact subset of documented same-period numeric/boolean measured inputs. `same_period_measured` means the reviewed publisher facts establish the variable is measured for the period and is not outcome-derived; neither numeric types nor plausible names show this. Exclude outcomes, components/derivatives of the outcome, leaked or unknown inputs, opaque keys and absolute date fields from predictors. A documented `same_period_calendar_component` is an explicitly eligible numeric recurring calendar component (e.g. hour-of-day), never an opaque identifier or an outcome derivative; it may also be part of the physical grain if selected. Do not convert a categorical code or infer this dual use from its name. Do not infer a synthetic identity. Equal observation dates are kept together, including multiple documented observations per date. Distinguish period from publication or decision instant.
This route supports documented ISO-day YYYY-MM-DD observation date groups only; every cutoff is a date. Timestamp grouping requires a distinct documented supported contract; do not convert or truncate timestamps, guess a timezone, or claim support for a timestamp archive. Defer if the only period field is a timestamp. All intervals refer to documented observation period and are half-open [start,end); training uses dates strictly < train_cutoff. Choose 2–5 expanding Search windows named exactly fold-1 through fold-N, with increasing train_cutoff, train_cutoff <= validation_start < validation_end, disjoint ordered validation intervals ending at/before freeze_cutoff. Choose freeze_cutoff <= confirmation_start < confirmation_end <= final_start < final_end. final_end must equal the exclusive reviewed enclosing coverage end: all later source periods, not a selected subset after opening. Do not infer coverage or fill gaps. Frozen fitting uses exactly the union of admitted Search train and validation rows, never Confirmation, unused earlier rows or held rows. App checks groups and partitions mechanically; no future data influences the earlier study.
Before seeing any score, choose the explicit method: MAE or RMSE, seed, and immutable criterion. Absolute requires nonnegative max_score and null min_gain; comparator may be absent. Relative named_baseline_gain needs exact constant_mean or constant_median comparator, positive min_gain meaning baseline error minus model error (absolute delta), null max_score. A named comparator must be actually measured. Honor any explicit accepted goal constraints; choose or defer, no invented customer threshold, no fallback. Later roles may select actual model experiments within the locked plan/method, but cannot change target/grain/date/method or claim prospective forecasting. The app owns all fitting, measurements, scoring and final access; this proposal grants no access or scoring permission."""


_LEGACY_DAY_GUIDANCE = "This route supports documented ISO-day YYYY-MM-DD observation date groups only; every cutoff is a date. Timestamp grouping requires a distinct documented supported contract; do not convert or truncate timestamps, guess a timezone, or claim support for a timestamp archive. Defer if the only period field is a timestamp."
_EXTENDED_DAY_GUIDANCE = "This route uses only the exact documented physical observation format in publisher_descriptor.clock_format: iso-day YYYY-MM-DD; dmy-slash-day DD/MM/YYYY; or local-timestamp-calendar-day YYYY-MM-DD HH:MM:SS. For a local timestamp, mechanically group by its printed calendar date, not an inferred timezone or availability clock; preserve the full physical timestamp if it is a documented observation key. Internal comparison uses the printed calendar day for each admitted format. Every coverage, train cutoff, validation, freeze, Confirmation and Final boundary must be an exact ISO YYYY-MM-DD day regardless of physical representation. Do not auto-detect formats, convert timezones, infer availability or split observations from the same printed day."
# The two older extended formats have byte-bound role evidence. A new
# physical grammar gets its own instructions only for the selected descriptor.
_DMY_MINUTE_GUIDANCE = """The approved physical observation format is dmy-slash-minute-calendar-day: exactly DD/MM/YYYY HH:MM on the 24-hour clock, with day first, one space and no seconds or offset. Group by the printed calendar date; preserve the full physical timestamp when it is a documented observation key. Every coverage, train cutoff, validation, freeze, Confirmation and Final boundary must be an exact ISO YYYY-MM-DD day. Do not auto-detect formats, convert timezones, infer availability or split observations from the same printed day."""


def _archive_instruction(descriptor):
    # Old ISO and unsupported legacy descriptor role requests must be
    # reconstructible byte-for-byte with existing role evidence receipts.
    if descriptor.clock_format == "dmy-slash-minute-calendar-day":
        return _ARCHIVE_INSTRUCTION.replace(_LEGACY_DAY_GUIDANCE, _DMY_MINUTE_GUIDANCE, 1)
    if descriptor.clock_format in _EXTENDED_FORMATS:
        return _ARCHIVE_INSTRUCTION.replace(_LEGACY_DAY_GUIDANCE, _EXTENDED_DAY_GUIDANCE, 1)
    return _ARCHIVE_INSTRUCTION


def archive_observation_day_contract(clock_format):
    """Technical grouping facts for the newly supported documented formats."""
    if clock_format not in ARCHIVE_OBSERVATION_DAY_FORMATS:
        raise ValueError("Unsupported documented archive observation format.")
    return {"physical_format": clock_format, "boundary_format": "iso-day",
        "grouping": "printed_calendar_day", "physical_grain_preserved": True,
        "timezone_inferred": False, "information_availability_inferred": False}


def _checked_descriptor(descriptor):
    try:
        raw=descriptor.model_dump(mode="json") if type(descriptor) is ArchivePublisherDescriptor else descriptor
        if type(raw) is not dict:raise ValueError("Require exact documentary metadata.")
        value=ArchivePublisherDescriptor.model_validate(raw)
        validate_output(value.model_dump(mode="json"),_archive_instruction(value))
        return value
    except (ValueError,TypeError,KeyError):raise ArchivePlanRejected("invalid_archive_descriptor") from None


def _checked_goal(goal):
    try:
        if type(goal) is not str or len(goal)>4000:raise ValueError("Invalid accepted goal.")
        return _metadata_text(goal,multiline=True)
    except (ValueError,TypeError):raise ArchivePlanRejected("invalid_archive_goal") from None


def _eligible(descriptor):
    columns={c.name:c for c in descriptor.columns}
    return {e.feature_col for e in descriptor.documented_feature_semantics
            if (e.relationship=="same_period_measured" and columns[e.feature_col].role=="input"
                and columns[e.feature_col].data_type in _NUMERIC_FEATURE)
            or (e.relationship=="same_period_calendar_component" and columns[e.feature_col].role in {"input","key"}
                and columns[e.feature_col].data_type in _NUMERIC_TARGET)}


def validate_archive_plan_against_descriptor(plan,descriptor)->ArchiveChronologyPlan:
    descriptor=_checked_descriptor(descriptor)
    try:
        if type(plan) is not ArchiveChronologyPlan:raise ValueError("Require typed archive chronology plan.")
        value=ArchiveChronologyPlan.model_validate(plan.model_dump(mode="json"))
    except (ValueError,TypeError,KeyError):raise ArchivePlanRejected("invalid_archive_plan_schema") from None
    columns={c.name:c for c in descriptor.columns}
    if descriptor.clock_format is None or value.clock_format!=descriptor.clock_format or value.observation_date_col not in {e.observation_date_col for e in descriptor.documented_observation_dates}:
        raise ArchivePlanRejected("archive_undocumented_date")
    target=columns.get(value.target_col)
    if target is None or target.role!="outcome" or target.data_type not in _NUMERIC_TARGET:
        raise ArchivePlanRejected("archive_undocumented_target")
    if (not set(value.feature_cols)<=_eligible(descriptor)
            or not (set(value.feature_cols)&set(value.grain_columns))<={e.feature_col for e in descriptor.documented_feature_semantics
                if e.relationship=="same_period_calendar_component"}):
        raise ArchivePlanRejected("archive_undocumented_feature")
    if (not descriptor.observation_description or value.grain_columns and frozenset(value.grain_columns) not in {frozenset(k) for k in descriptor.documented_grain_keys}
            or value.row_grain_table is not None and descriptor.documented_row_grain.kind=="unknown"):
        raise ArchivePlanRejected("archive_undocumented_grain")
    coverage=descriptor.observation_coverage
    if coverage is None:raise ArchivePlanRejected("archive_coverage_unavailable")
    clock = parse_archive_boundary_day
    lo,hi=clock(coverage.start),clock(coverage.end)
    if (value.final_end!=coverage.end or any(not lo<clock(w.train_cutoff)<hi for w in value.search_windows)
            or not lo<clock(value.final_start)<hi):
        raise ArchivePlanRejected("archive_window_outside_coverage")
    max_one_per_day = (descriptor.documented_row_grain.kind == "one_observation_per_date"
        or (value.clock_format in {"iso-day", "dmy-slash-day"} and value.grain_columns == [value.observation_date_col]))
    if max_one_per_day:
        # The evaluator enforces unique days when documented, or unique
        # physical observation keys. An exact day-only single key therefore
        # has the same upper bound; a full local timestamp key does not.
        # This is not inferred density: fewer dates than the tool minimum
        # cannot work even if every covered day is present.
        if (any((clock(w.train_cutoff)-lo).days < MIN_TRAINING_ROWS
                or (clock(w.validation_end)-clock(w.validation_start)).days < MIN_VALIDATION_ROWS
                for w in value.search_windows)
                or (clock(value.confirmation_end)-clock(value.confirmation_start)).days < MIN_CONFIRMATION_ROWS
                or (clock(value.final_end)-clock(value.final_start)).days < MIN_VALIDATION_ROWS):
            raise ArchivePlanRejected("archive_window_capacity_impossible")
    return value


def archive_admission_schema(descriptor)->dict:
    descriptor=_checked_descriptor(descriptor)
    schema=ArchiveAdmissionProposal.model_json_schema();_close_schema(schema)
    plan=schema["$defs"]["ArchiveChronologyPlan"]["properties"]
    dates=[e.observation_date_col for e in descriptor.documented_observation_dates]
    targets=[c.name for c in descriptor.columns if c.role=="outcome" and c.data_type in _NUMERIC_TARGET]
    # Empty metadata can only support defer. Use impossible plan enum instead
    # of advertising fabricated fallback candidates; schema remains valid.
    for field,values in (("observation_date_col",dates),("target_col",targets)):
        if values:plan[field]["enum"]=values
        else:plan[field] = {"not":{}}
    for field,values in (("feature_cols",[c.name for c in descriptor.columns if c.name in _eligible(descriptor)]),
                         ("grain_columns",list(dict.fromkeys(c for key in descriptor.documented_grain_keys for c in key)))):
        if values:plan[field]["items"]["enum"]=values
        else:plan[field]["maxItems"]=0
    schema["$defs"]["TemporalSearchWindow"]["properties"]["fold_id"]["enum"]=[f"fold-{n}" for n in range(1,MAX_ARCHIVE_FOLDS+1)]
    # Match the old Literal["iso-day"] schema bytes for old contexts.
    # The actual documented new format is an exact explicit wire choice,
    # and new date boundary fields advertise ISO syntax (not physical syntax).
    if descriptor.clock_format in _EXTENDED_FORMATS:
        chosen = descriptor.clock_format
        plan["clock_format"] = {"const": chosen, "enum": [chosen], "title": "Clock Format", "type": "string"}
        pattern = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"
        for name in ("freeze_cutoff", "confirmation_start", "confirmation_end", "final_start", "final_end"):
            plan[name]["pattern"] = pattern
        windows = schema["$defs"]["TemporalSearchWindow"]["properties"]
        for name in ("train_cutoff", "validation_start", "validation_end"):
            windows[name]["pattern"] = pattern
    else:
        plan["clock_format"] = {"const": "iso-day", "title": "Clock Format", "type": "string"}
        if descriptor.clock_format == "iso-day": plan["clock_format"]["enum"] = ["iso-day"]
    if descriptor.observation_coverage is not None:plan["final_end"]["enum"]=[descriptor.observation_coverage.end]
    return schema


def decode_archive_admission_proposal(raw, descriptor) -> ArchiveAdmissionProposal:
    """Accept only the role's original explicit choice or defer."""
    descriptor = _checked_descriptor(descriptor)
    try:
        if isinstance(raw, (str, bytes)):
            if not 0 < len(raw if isinstance(raw, bytes) else raw.encode("utf-8")) <= _MAX_RESPONSE_BYTES:
                raise ValueError("Invalid response size.")
            raw = _llm_json.loads(raw)
        if type(raw) is not dict or len(canonical_json(raw).encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise ValueError("Expected bounded closed proposal.")
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise ArchivePlanRejected("invalid_archive_plan_schema") from None
    _check_boundary(raw, _archive_instruction(descriptor))
    try:
        result = ArchiveAdmissionProposal.model_validate(raw)
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise ArchivePlanRejected("invalid_archive_plan_schema") from None
    if result.plan is not None:
        validate_archive_plan_against_descriptor(result.plan, descriptor)
    return result


def _check_boundary(content, instruction=_ARCHIVE_INSTRUCTION):
    try:
        validate_output(content, instruction)
        if _URL.search(canonical_json(content)):
            raise ValueError("Unexpected locator.")
    except (ValueError, TypeError, RecursionError):
        raise ArchivePlanRejected("archive_plan_boundary_violation") from None


def build_archive_admission_role_context(*,descriptor,accepted_goal,attempt_ordinal=1,previous_validation_error=None)->RoleContext:
    descriptor,goal=_checked_descriptor(descriptor),_checked_goal(accepted_goal)
    if (type(attempt_ordinal) is not int or not 1<=attempt_ordinal<=MAX_ARCHIVE_PLAN_ATTEMPTS
            or attempt_ordinal==1 and previous_validation_error is not None
            or attempt_ordinal>1 and (type(previous_validation_error) is not str or previous_validation_error not in _FAILURES)):
        raise ArchivePlanRejected("invalid_archive_recovery")
    payload={"schema_version":"archive-admission-context.v1","accepted_goal":goal,
        "publisher_descriptor":descriptor.model_dump(mode="json"),"capabilities":{
            "claim_scope":ARCHIVE_CLAIM_SCOPE,"tasks":["regression"],"single_source":True,
            "as_of_or_forecast_supported":False,"model_inputs":"documented same-period non-outcome-derived numeric or boolean predictors",
            "calendar_formats":["iso-day"],"search_folds":{"min":2,"max":5},
            "metrics":["mae","rmse"],"comparison_rule_ids":["constant_mean","constant_median"],
            "criterion_modes":["absolute","named_baseline_gain"],"source_access_authorized":False,
            "official_evaluation_authorized":False,"limits":{"max_rows":MAX_ROWS,"max_columns":MAX_COLUMNS,
                "max_data_bytes":MAX_DATA_BYTES,"max_features":MAX_FEATURES,"legacy_max_rows":LEGACY_MAX_ROWS,
                "legacy_max_data_bytes":LEGACY_MAX_DATA_BYTES,"max_expanded_cells":MAX_EXPANDED_CELLS}},
        "plan_attempt_ordinal":attempt_ordinal,"max_plan_attempts":MAX_ARCHIVE_PLAN_ATTEMPTS}
    if descriptor.clock_format in _EXTENDED_FORMATS:
        payload["capabilities"]["calendar_formats"] = [descriptor.clock_format]
        payload["capabilities"]["observation_day_contract"] = archive_observation_day_contract(descriptor.clock_format)
    if previous_validation_error is not None:
        payload["previous_validation_error"]={"reason":previous_validation_error,
            "guidance":_FAILURES[previous_validation_error],"approved_scope_unchanged":True}
    return RoleContext((("system",_archive_instruction(descriptor)),("user",canonical_json(payload))),
        "split_designer","ArchiveAdmissionProposal",canonical_json(archive_admission_schema(descriptor)),is_recovery=attempt_ordinal>1)


@dataclass(frozen=True, repr=False)
class ArchiveAdmissionEvidence:
    """Immutable verified relay commitment; no provider or score authority."""

    _proposal_json: bytes
    _receipt_json: bytes

    @property
    def proposal(self) -> ArchiveAdmissionProposal:
        return ArchiveAdmissionProposal.model_validate(_llm_json.loads(self._proposal_json))

    @property
    def receipt(self) -> dict:
        return _llm_json.loads(self._receipt_json)

    @property
    def role_evidence_sha256(self) -> str:
        return sha256(self._receipt_json)


def _checked_relay(*, descriptor, accepted_goal, attempt_ordinal, previous_validation_error,
                   request_json, response_json, diagnostic_json, expected_planning_authority_sha256,
                   expected_model, expected_effort, allow_schema_rejection):
    descriptor, goal = _checked_descriptor(descriptor), _checked_goal(accepted_goal)
    context = build_archive_admission_role_context(descriptor=descriptor, accepted_goal=goal,
        attempt_ordinal=attempt_ordinal, previous_validation_error=previous_validation_error)
    try:
        if (type(expected_planning_authority_sha256) is not str
                or not re.fullmatch(r"[a-f0-9]{64}", expected_planning_authority_sha256)
                or type(expected_model) is not str or expected_model.lower().startswith("sk-")
                or expected_model == "codex-default"
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", expected_model)
                or type(expected_effort) is not str or expected_effort not in CODEX_EFFORTS
                or type(allow_schema_rejection) is not bool
                or any(type(raw) is not bytes or not 0 < len(raw) <= limit for raw, limit in (
                    (request_json, 2_000_000), (response_json, 6 * _MAX_RESPONSE_BYTES + 4096),
                    (diagnostic_json, 16_384)))):
            raise ValueError("Invalid archive relay bounds.")
        request, response, diagnostic = map(_llm_json.loads, (request_json, response_json, diagnostic_json))
        if any(type(doc) is not dict for doc in (request, response, diagnostic)):
            raise ValueError("Malformed archive relay evidence.")
        request_id = request.get("request_id")
        if type(request_id) is not str or not re.fullmatch(r"[a-f0-9]{32}", request_id):
            raise ValueError("Invalid exact request identity.")
        prompt = "\n\n".join(_prompt_message(role, text, context.schema_name) for role, text in context.messages)
        wire = wire_schema_json(context, prompt)
        body = {
            "request_id": request_id, "role": context.role, "schema_name": context.schema_name,
            "requested_model": expected_model, "requested_effort": expected_effort,
            "messages": [list(message) for message in context.messages], "schema_json": wire,
            "agent_message": prompt + "\n\n<output_schema>\n" + wire + "\n</output_schema>",
            "relay_scope": "archive_planning_only",
            "archive_planning_authority_sha256": expected_planning_authority_sha256,
        }
        request_hash = sha256(json_bytes(body))
        if (json_bytes(request) != json_bytes({**body, "request_sha256": request_hash})
                or set(response) != {"request_id", "request_sha256", "raw_response"}
                or response["request_id"] != request_id or response["request_sha256"] != request_hash
                or type(response["raw_response"]) is not str):
            raise ValueError("Recorded archive role request/response differs.")
        raw = response["raw_response"]
        if not raw.strip() or len(raw.encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise ValueError("Invalid raw response size.")
        status = _schema_status(raw, wire)
        if status not in {"schema_valid", "schema_invalid", "invalid_json"}:
            raise ValueError("Could not verify settled archive schema result.")
        expected_diagnostic = {
            "request_sha256": request_hash, "response_sha256": sha256(raw.encode("utf-8")),
            "archive_planning_authority_sha256": expected_planning_authority_sha256,
            "relay_status": "raw_response_received", "relay_scope": "archive_planning_only",
            "schema_status": status, "research_response_eligible": status == "schema_valid",
            "provider_verified": False, "provider_request_id": None, "actual_model": None,
            "input_tokens": None, "output_tokens": None, "cost": None,
            "official_action_authorized": False, "source_access_authorized": False,
            "provider_authenticated_authority": False, "research_action_authorized": False,
        }
        if json_bytes(diagnostic) != json_bytes(expected_diagnostic):
            raise ValueError("Recorded archive diagnostic differs.")
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        raise ArchivePlanRejected("archive_relay_evidence_invalid") from None
    # Even a malformed response is not eligible for correction if it tries
    # to cross the locator/instruction boundary. No rejected raw content is
    # returned to a later role.
    try:
        content = _llm_json.loads(raw)
    except ValueError:
        content = {"rejected_response": raw}
    _check_boundary(content, context.messages[0][1])
    if status != "schema_valid" and not allow_schema_rejection:
        raise ArchivePlanRejected("invalid_archive_plan_schema")
    return descriptor, goal, context, status, raw


def verify_archive_admission_relay(*, descriptor, accepted_goal, attempt_ordinal,
                                    previous_validation_error, request_json: bytes, response_json: bytes,
                                    diagnostic_json: bytes, expected_planning_authority_sha256: str,
                                    expected_model: str, expected_effort: str, allow_schema_rejection: bool = False) -> str:
    """Verify exactly settled pre-body relay files; return only schema status."""
    _, _, _, status, _ = _checked_relay(
        descriptor=descriptor, accepted_goal=accepted_goal, attempt_ordinal=attempt_ordinal,
        previous_validation_error=previous_validation_error, request_json=request_json,
        response_json=response_json, diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=expected_planning_authority_sha256,
        expected_model=expected_model, expected_effort=expected_effort,
        allow_schema_rejection=allow_schema_rejection,
    )
    return status


def verify_archive_admission_evidence(*, descriptor, accepted_goal, attempt_ordinal,
                                       previous_validation_error, request_json: bytes, response_json: bytes,
                                       diagnostic_json: bytes, expected_planning_authority_sha256: str,
                                       expected_model: str, expected_effort: str) -> ArchiveAdmissionEvidence:
    """Bind the actual explicit role plan/defer to its exact app-authored relay.

    This pure verifier does not attest the provider or grant retrieval; the
    host must independently authenticate the private approval and relay.
    """
    descriptor, goal, context, _, raw = _checked_relay(
        descriptor=descriptor, accepted_goal=accepted_goal, attempt_ordinal=attempt_ordinal,
        previous_validation_error=previous_validation_error, request_json=request_json,
        response_json=response_json, diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=expected_planning_authority_sha256,
        expected_model=expected_model, expected_effort=expected_effort, allow_schema_rejection=False,
    )
    result = decode_archive_admission_proposal(raw, descriptor)
    proposal = result.model_dump(mode="json")
    receipt = {
        "schema_version": "archive-admission-role-evidence.v1",
        "planning_authority_sha256": expected_planning_authority_sha256,
        "descriptor_sha256": descriptor.descriptor_sha256, "accepted_goal_sha256": canonical_sha256(goal),
        "plan_attempt_ordinal": attempt_ordinal, "previous_validation_error": previous_validation_error,
        "request_context_sha256": canonical_sha256({"messages": context.messages, "schema": context.schema_json}),
        "request_file_sha256": sha256(request_json), "response_file_sha256": sha256(response_json),
        "diagnostic_file_sha256": sha256(diagnostic_json), "raw_response_sha256": sha256(raw.encode("utf-8")),
        "proposal_sha256": canonical_sha256(proposal), "action": result.action,
        "plan_sha256": result.plan.plan_sha256 if result.plan is not None else None,
        "requested_model": expected_model, "requested_effort": expected_effort,
        "provider_verified": False, "source_access_authorized": False, "official_access_authorized": False,
        "input_tokens": None, "output_tokens": None, "cost": None, "actual_model": None, "provider_request_id": None,
    }
    return ArchiveAdmissionEvidence(json_bytes(proposal), json_bytes(receipt))
