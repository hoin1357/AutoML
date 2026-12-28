"""Trusted host acquisition of one approved publisher source into sealed custody.

Not an app route or a user/role tool. The host independently approves the
source descriptor, locator, canonical family aliases, normalization, existing
intake ledger and evaluator-owned destination/key. No data is released to a
research role. A durable reservation precedes *any* retrieval. Tests patch the
private HTTP function with invented bytes; no real held input is fetched.
"""
from dataclasses import asdict, dataclass
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener

from harness.contracts.common import canonical_sha256
from harness.evaluator_failure import COMBINED_ACQUIRE_ERROR_CODES
from harness.source_intake_reservation import ApprovedSource, CombinedSourceIntakeReceipt, SourceIntakeLedger
from harness._artifact_io import require_plain
from harness.legacy_recovery_deny import require_legacy_unmarked_ledgers
from .declarative_limits import MAX_COLS, MAX_DATA_BYTES, MAX_ROWS, validate_csv_bounds, validate_shape_bounds
from .declarative_source_vault import seal_combined_source, seal_source, verify_vault_available
from .declarative_combined_partition import CombinedPartitionRejected, derive_combined_static_partitions
from .declarative_combined_plan import (
    CombinedAdmissionEvidence, CombinedPublisherDescriptor, CombinedSourceAdmissionProposal,
    MAX_COMBINED_PLAN_ATTEMPTS, decode_combined_source_admission_proposal, verify_combined_admission_evidence,
)
from harness import _llm_json

# Nonempty str.splitlines() records, without allocating a list of every line.
_WHITESPACE_LINES = re.compile(r"[^\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+")
# Explicit publisher-format option: every field is a decimal numeric literal,
# possibly padded with ASCII spaces or horizontal tabs. Do not infer the
# schema from values or convert them through floating point for serialization.
_NUMERIC_TRIM_FORMAT = "csv_headerless_numeric_trim_ascii"
_HEADER_ALIASES_FORMAT = "csv_header_aliases"
_MAX_PHYSICAL_HEADERS = 8
_MAX_HEADER_ALIAS_BYTES = 256 * 1024
_NUMERIC_LITERAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class NormalizationPlan:
    format: str                 # approved CSV/whitespace source format, including explicit numeric trimming
    columns: tuple[str, ...]   # mechanically documented publisher column names
    expected_rows: int | None = None
    expected_raw_sha256: str | None = None  # publisher-published checksum, never guessed
    # Only the explicit preamble format accepts these fields. The source
    # contract names every output column, including any documented leading
    # label omitted from the physical header. No trained/data-derived guesses.
    preamble_comment_prefix: str | None = None
    preamble_max_lines: int | None = None
    header_missing_leading: int | None = None
    # Complete ordered physical CSV header alternatives, reviewed pre-body.
    # A matched header is renamed positionally to `columns`; no field value
    # or column order is changed. No unregistered canonical-header fallback.
    header_aliases: tuple[tuple[str, ...], ...] | None = None

    def __post_init__(self):
        if (type(self.format) is not str
                or self.format not in {"csv_header", "csv_headerless", "whitespace_headerless", "csv_preamble_header",
                                       _NUMERIC_TRIM_FORMAT, _HEADER_ALIASES_FORMAT}
                or type(self.columns) is not tuple or not 0 < len(self.columns) <= MAX_COLS
                or any(type(c) is not str or not c.strip() or len(c) > 1024 for c in self.columns)
                or len(set(self.columns)) != len(self.columns)
                or (self.expected_rows is not None and (type(self.expected_rows) is not int or not 1 <= self.expected_rows <= MAX_ROWS))):
            raise ValueError("Invalid approved source normalization.")
        if self.expected_rows is not None:
            # Reject an impossible declared shape before consuming any one-use
            # source reservation. Actual byte sizes are checked as we normalize.
            validate_shape_bounds(self.expected_rows, len(self.columns), 1)
        preamble = (self.preamble_comment_prefix, self.preamble_max_lines, self.header_missing_leading)
        if self.format == "csv_preamble_header":
            prefix = self.preamble_comment_prefix
            if (type(prefix) is not str or not 0 < len(prefix) <= 32 or not prefix.isascii()
                    or any(not 33 <= ord(char) <= 126 for char in prefix)
                    or type(self.preamble_max_lines) is not int or not 0 <= self.preamble_max_lines <= 32
                    or type(self.header_missing_leading) is not int or self.header_missing_leading not in (0, 1)
                    or self.header_missing_leading >= len(self.columns)
                    or self.expected_rows is None
                    or any("\r" in c or "\n" in c for c in self.columns)):
                raise ValueError("Preamble normalization requires an exact approved comment, header and row-count contract.")
        elif any(value is not None for value in preamble):
            raise ValueError("Preamble options require the explicit CSV preamble header format.")
        if self.format == _HEADER_ALIASES_FORMAT:
            headers = self.header_aliases
            def valid_name(name):
                return (type(name) is str and bool(name.strip()) and len(name)<=1024
                        and not any(ord(char)<32 or ord(char)==127 for char in name))
            if (type(headers) is not tuple or not 1<=len(headers)<=_MAX_PHYSICAL_HEADERS
                    or any(not valid_name(name) for name in self.columns)
                    or any(type(header) is not tuple or len(header)!=len(self.columns)
                           or any(not valid_name(name) for name in header)
                           or len(set(header))!=len(header) for header in headers)
                    or len(set(headers))!=len(headers)):
                raise ValueError("Header alias normalization requires exact complete distinct reviewed CSV headers.")
            # One physical spelling must never indicate different canonical
            # columns across the admitted header alternatives. Include the
            # canonical spellings as reserved positions, not implicit matches.
            aliases = {name:index for index,name in enumerate(self.columns)}
            try:
                total_bytes=sum(len(name.encode("utf-8")) for header in (self.columns,*headers) for name in header)
            except UnicodeError:
                raise ValueError("Invalid UTF-8 header alias metadata.") from None
            if total_bytes>_MAX_HEADER_ALIAS_BYTES:
                raise ValueError("Header alias metadata exceeds its approved bounds.")
            for header in headers:
                for index,name in enumerate(header):
                    if aliases.setdefault(name,index)!=index:
                        raise ValueError("Header alias has conflicting documented canonical positions.")
        elif self.header_aliases is not None:
            raise ValueError("Header aliases require the explicit CSV header aliases format.")
        if self.expected_raw_sha256 is not None:
            if type(self.expected_raw_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}", self.expected_raw_sha256):
                raise ValueError("Expected an actual publisher SHA-256 digest.")

    @property
    def digest(self):
        metadata = normalization_plan_document(self)
        if self.format != "csv_preamble_header":
            # Preserve every existing approved normalization digest when no
            # preamble capability is selected. Never restamp earlier receipts.
            for key in ("preamble_comment_prefix", "preamble_max_lines", "header_missing_leading"):
                metadata.pop(key)
        return canonical_sha256({"schema_version": "publisher-normalization.v1", **metadata})


def normalization_plan_document(plan: NormalizationPlan) -> dict:
    """Exact private wire/digest shape; no new null field for old formats."""
    if type(plan) is not NormalizationPlan:
        raise ValueError("Require committed source normalization metadata.")
    document=asdict(plan)
    if plan.format!=_HEADER_ALIASES_FORMAT:
        document.pop("header_aliases")
    return document


def normalization_plan_from_document(doc) -> NormalizationPlan:
    """Restore explicit tuple schema and ordered alias alternatives from JSON."""
    if (type(doc) is not dict or type(doc.get("columns")) not in (list,tuple)
            or not 0<len(doc["columns"])<=MAX_COLS):
        raise ValueError("Invalid approved source normalization metadata.")
    values=dict(doc);values["columns"]=tuple(values["columns"])
    headers=values.get("header_aliases")
    if headers is not None:
        if (type(headers) not in (list,tuple) or not 1<=len(headers)<=_MAX_PHYSICAL_HEADERS
                or any(type(header) not in (list,tuple) or len(header)!=len(values["columns"]) for header in headers)):
            raise ValueError("Require complete ordered header alias metadata.")
        values["header_aliases"]=tuple(tuple(header) for header in headers)
    return NormalizationPlan(**values)


class SourceNormalizationRejected(ValueError):
    """Typed mechanical failure category; legacy messages remain unchanged."""
    _CODES=frozenset({"header","encoding","shape","checksum","format","failed"})

    def __init__(self,error_code,message):
        self.error_code=error_code if type(error_code) is str and error_code in self._CODES else "failed"
        super().__init__(message)


def _trim_numeric_fields(row):
    # Restrict normalization to this exact publicly documented padding
    # convention. Other whitespace (including Unicode), missing values,
    # arbitrary text, and embedded spaces/tabs are not numeric literals.
    result = []
    for cell in row:
        value = cell.strip(" \t")
        if not _NUMERIC_LITERAL.fullmatch(value) or not math.isfinite(float(value)):
            raise SourceNormalizationRejected("format","Numeric source requires nonempty finite ASCII decimal literals.")
        result.append(value)
    return result


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Redirects are not approved by this custody intake.")


def _fetch_exact(locator, *, deadline_monotonic=None):
    """One body request; reject redirects and read at most the registered size bound."""
    opener = build_opener(_NoRedirect())
    request = Request(locator, headers={"Accept-Encoding": "identity", "User-Agent": "AutoML source custody"}, method="GET")
    timeout = 30 if deadline_monotonic is None else min(30, _remaining(deadline_monotonic))
    with opener.open(request, timeout=timeout) as response:
        if response.geturl() != locator or response.status != 200:
            raise ValueError("Publisher response does not match its exact approved locator.")
        encoding = response.headers.get("Content-Encoding", "identity").lower()
        length = response.headers.get("Content-Length")
        if encoding != "identity" or (length is not None and (not length.isdigit() or not 0 < int(length) <= MAX_DATA_BYTES)):
            raise ValueError("Unexpected publisher response encoding or size.")
        expected = None if length is None else int(length)
        # Short reads on one HTTP response are not a reason to re-request it.
        # Bound memory and consume at most one byte beyond the declared cap.
        limit = MAX_DATA_BYTES if expected is None else expected
        body = io.BytesIO()
        # A combined intake also carries the original live planning deadline.
        # Prefer one underlying read at a time when available so a trickling
        # publisher cannot silently restart that deadline between chunks.
        read = response.read if deadline_monotonic is None else getattr(response, "read1", response.read)
        while True:
            if deadline_monotonic is not None:
                _remaining(deadline_monotonic)
            chunk = read(min(64 * 1024, limit - body.tell() + 1))
            if not chunk:
                break
            if body.tell() + len(chunk) > limit:
                raise ValueError("Unexpected publisher body size.")
            body.write(chunk)
        if not body.tell() or (expected is not None and body.tell() != expected):
            raise ValueError("Unexpected publisher body size.")
        return body.getvalue(), response.geturl()


def _preamble_records(stream, plan):
    """Mechanical bounded preamble: only explicitly approved initial lines."""
    skipped = 0
    while True:
        line = stream.readline()
        if not line:
            raise SourceNormalizationRejected("header","Source lacks the registered CSV header.")
        if not line.strip() or line.startswith(plan.preamble_comment_prefix):
            skipped += 1
            if skipped > plan.preamble_max_lines or len(line) > 4096:
                raise SourceNormalizationRejected("format","Source preamble exceeds its approved bounds.")
            continue
        # The declared header is one physical CSV record at this position.
        # Never skip a mismatched header or derive the missing field name
        # from the following data. The output schema supplies it literally.
        header = next(csv.reader([line], strict=True), [])
        if header != list(plan.columns[plan.header_missing_leading:]):
            raise SourceNormalizationRejected("header","Source header differs from the approved declared subset.")
        break
    for row in csv.reader(stream, strict=True):
        if row and row[0].startswith(plan.preamble_comment_prefix):
            raise SourceNormalizationRejected("format","Comment records are not permitted after the registered header.")
        yield row


def _source_records(raw, plan):
    if plan.format == "whitespace_headerless":
        for match in _WHITESPACE_LINES.finditer(raw.decode("utf-8-sig")):
            yield match.group().split(None, len(plan.columns))
        return
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        if plan.format == "csv_preamble_header":
            yield from _preamble_records(stream, plan)
            return
        reader = csv.reader(stream, strict=True)
        if plan.format == "csv_header" and next(reader, []) != list(plan.columns):
            raise SourceNormalizationRejected("header","Source header differs from the approved schema.")
        if plan.format == _HEADER_ALIASES_FORMAT and tuple(next(reader, [])) not in plan.header_aliases:
            raise SourceNormalizationRejected("header","Source header differs from all approved physical header alternatives.")
        yield from reader


def _normalize(raw, plan):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_DATA_BYTES:
        raise SourceNormalizationRejected("shape","Invalid immutable source bytes.")
    if plan.expected_raw_sha256 and hashlib.sha256(raw).hexdigest() != plan.expected_raw_sha256:
        raise SourceNormalizationRejected("checksum","Publisher checksum differs from its registered identity.")
    # Use the same csv.writer dialect/UTF-8 as before. Buffer one rendered row
    # so quoting, multi-byte values and added headers count before appending.
    target = io.BytesIO()
    record = io.StringIO(newline="")
    # Only the new exact-header-alias mode guarantees quoting of a
    # literal embedded CR as well as LF; leave every legacy byte layout
    # untouched. Strip the writer's final CRLF record terminator below
    # to retain the normalized LF contract, never alter field bytes.
    quote_cr=plan.format==_HEADER_ALIASES_FORMAT
    writer = csv.writer(record, lineterminator="\r\n" if quote_cr else "\n")

    def emit(row, row_count):
        record.seek(0)
        record.truncate()
        writer.writerow(row)
        encoded = record.getvalue().encode("utf-8")
        if quote_cr:
            encoded=encoded[:-2]+b"\n"
        next_size = target.tell() + len(encoded)
        if next_size > MAX_DATA_BYTES:
            raise SourceNormalizationRejected("shape","Normalized source exceeds its limit.")
        if row_count:
            try:
                validate_shape_bounds(row_count, len(plan.columns), max(len(raw), next_size))
            except ValueError as error:
                # Shared capacity validator emits fixed technical messages.
                # Keep the legacy message; callers can now use typed category.
                raise SourceNormalizationRejected("shape",str(error)) from None
        target.write(encoded)

    emit(plan.columns, 0)
    count = 0
    for row in _source_records(raw, plan):
        if not row and plan.format != _NUMERIC_TRIM_FORMAT:
            continue
        count += 1
        if len(row) != len(plan.columns) or any(len(x) > 1024 for x in row):
            raise SourceNormalizationRejected("shape","Source rows do not match the approved bounded schema.")
        if plan.format == _NUMERIC_TRIM_FORMAT:
            row = _trim_numeric_fields(row)
        emit(row, count)
    if not count or (plan.expected_rows is not None and count != plan.expected_rows):
        raise SourceNormalizationRejected("shape","Source row count differs from registered publisher metadata.")
    return target.getvalue()


def normalize_development_csv(raw: bytes, plan: NormalizationPlan) -> bytes:
    """Host-only normalization of already admitted development source bytes.

    Choose the same documented format and columns for the separate evaluator
    source plan (each may specify its own known row count/checksum). This
    helper never acquires, opens, or releases held source data; that data uses
    the identical normalizer only inside the authorized source-intake path.
    """
    if type(plan) is not NormalizationPlan:
        raise ValueError("Explicit approved development normalization required.")
    return _normalize(raw, plan)


def validate_development_csv_against_source_plan(raw: bytes, source_plan: NormalizationPlan) -> None:
    """Fail closed if admitted DEV did not follow its opt-in normalization convention.

    Already admitted DEV must remain byte-identical for its registered
    digests. Check decoded field values, not line-ending style (Studio
    reserializes CSVs). This check has no held-source input or access. The
    source plan's own row count/checksum apply only to its own body.
    """
    if type(source_plan) is not NormalizationPlan:
        raise ValueError("Require the committed source normalization plan.")
    if source_plan.format not in {_NUMERIC_TRIM_FORMAT,_HEADER_ALIASES_FORMAT}:
        return  # no change to earlier registered normalization contracts
    validate_csv_bounds(raw)
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, []) != list(source_plan.columns):
            if source_plan.format == _HEADER_ALIASES_FORMAT:
                raise ValueError("Development header differs from the registered canonical alias schema.")
            raise ValueError("Development header differs from the registered numeric source schema.")
        for row in reader:
            if source_plan.format == _NUMERIC_TRIM_FORMAT and _trim_numeric_fields(row) != row:
                raise ValueError("Development values lack the registered numeric padding normalization.")


def _store_sealed(path, artifact):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(artifact); stream.flush(); os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try: os.fsync(fd)
    finally: os.close(fd)
    if path.read_bytes() != artifact:
        raise ValueError("Sealed source readback does not match the produced artifact.")


def _preflight_destination(parent):
    # Verify storage durability on disposable invented bytes, not held input.
    with NamedTemporaryFile(dir=parent, prefix=".intake-preflight-") as stream:
        stream.write(b"assessment-intake-preflight-only")
        stream.flush(); os.fsync(stream.fileno()); stream.seek(0)
        if stream.read() != b"assessment-intake-preflight-only":
            raise ValueError("Evaluator storage preflight failed.")
    fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try: os.fsync(fd)
    finally: os.close(fd)


def _acquire(*, source: ApprovedSource, pinned_source_binding_sha256: str,
                            normalization: NormalizationPlan, intake_ledger: SourceIntakeLedger,
                            pinned_store_id: str, approved_publisher_host: str, evaluator_key: bytes,
                            sealed_destination: Path, fetch):
    """Trusted evaluator host only. Return committed metadata, never plaintext.

    The approved hostname is independently supplied by the host, not an LLM.
    The caller must ensure the actual account/storage and key are isolated from
    model roles; this function cannot prove that deployment condition.
    """
    if (type(source) is not ApprovedSource or source.binding_sha256 != pinned_source_binding_sha256
            or type(normalization) is not NormalizationPlan or normalization.digest != source.normalization_sha256
            or type(intake_ledger) is not SourceIntakeLedger or intake_ledger.store_id != pinned_store_id
            or urlsplit(source.locator).hostname != approved_publisher_host
            or type(evaluator_key) is not bytes or len(evaluator_key) != 32 or os.name != "posix"):
        raise ValueError("Explicit verified source, normalization, evaluator destination and existing store required.")
    require_legacy_unmarked_ledgers(intake_ledger)
    path = Path(sealed_destination).absolute()
    parent = require_plain(path.parent)
    if not stat.S_ISDIR(parent.st_mode) or parent.st_mode & 0o077:
        raise ValueError("Sealed destination must be an evaluator-private existing directory.")
    try: path.lstat()
    except FileNotFoundError: pass
    else: raise ValueError("Sealed destination already exists.")
    # Dependency and storage readiness must be checked before consuming a
    # one-use source intake, using disposable invented bytes only.
    verify_vault_available(evaluator_key)
    _preflight_destination(path.parent)
    # No protected body access is possible above this verified commit.
    attempt = intake_ledger.reserve(source)
    try:
        raw, actual_locator = fetch(source.locator)
        if actual_locator != source.locator:
            raise ValueError("Unapproved publisher redirect.")
        normalized = _normalize(raw, normalization)
        sealed = seal_source(raw_bytes=raw, normalized_bytes=normalized, key=evaluator_key,
            source_binding_sha256=source.binding_sha256, intake_attempt_id=attempt)
        _store_sealed(path, sealed.artifact)
        return intake_ledger.commit(source, attempt, retrieved_locator=actual_locator,
            raw_sha256=sealed.raw_sha256, normalized_sha256=sealed.normalized_sha256,
            custody_artifact_sha256=sealed.custody_artifact_sha256)
    except Exception:
        # If commit succeeded but response was lost, a re-read of its exact
        # metadata is allowed later. Never grant another network read.
        if intake_ledger.state(source).status == "reserved":
            intake_ledger.close_without_receipt(source, attempt)
        raise ValueError("Approved source intake failed; no further body retrieval is permitted.") from None

def acquire_approved_source(*, source: ApprovedSource, pinned_source_binding_sha256: str,
                            normalization: NormalizationPlan, intake_ledger: SourceIntakeLedger,
                            pinned_store_id: str, approved_publisher_host: str, evaluator_key: bytes,
                            sealed_destination: Path):
    """Verified publisher acquisition; fixed HTTPS retrieval, no caller callback."""
    return _acquire(source=source, pinned_source_binding_sha256=pinned_source_binding_sha256,
        normalization=normalization, intake_ledger=intake_ledger, pinned_store_id=pinned_store_id,
        approved_publisher_host=approved_publisher_host, evaluator_key=evaluator_key,
        sealed_destination=sealed_destination, fetch=_fetch_exact)


def acquire_synthetic_source_fixture(*, fixture_bytes: bytes, source: ApprovedSource,
        pinned_source_binding_sha256: str, normalization: NormalizationPlan, intake_ledger: SourceIntakeLedger,
        pinned_store_id: str, approved_publisher_host: str, evaluator_key: bytes, sealed_destination: Path):
    """Invented fixture exercises the exact custody path without network."""
    if (type(source) is not ApprovedSource or type(fixture_bytes) is not bytes
            or not all(value.startswith("synthetic:") for value in (source.family, source.edition, *source.aliases))
            or not 0 < len(fixture_bytes) <= MAX_DATA_BYTES):
        raise ValueError("Explicit synthetic fixture source and invented bounded bytes required.")
    return _acquire(source=source, pinned_source_binding_sha256=pinned_source_binding_sha256,
        normalization=normalization, intake_ledger=intake_ledger, pinned_store_id=pinned_store_id,
        approved_publisher_host=approved_publisher_host, evaluator_key=evaluator_key,
        sealed_destination=sealed_destination, fetch=lambda locator: (fixture_bytes, locator))


@dataclass(frozen=True, repr=False)
class CombinedFixtureIntake:
    """Private trusted host handoff: committed synthetic metadata and DEV only."""
    receipt: CombinedSourceIntakeReceipt
    development_csv: bytes

    def __post_init__(self):
        if (type(self.receipt) is not CombinedSourceIntakeReceipt
                or not all(value.startswith("synthetic:") for value in (
                    self.receipt.source.family, self.receipt.source.edition, *self.receipt.source.aliases))
                or type(self.development_csv) is not bytes or not 0 < len(self.development_csv) <= MAX_DATA_BYTES
                or hashlib.sha256(self.development_csv).hexdigest() != self.receipt.derivation.development_sha256):
            raise ValueError("Combined fixture DEV differs from its committed derivation.")


@dataclass(frozen=True, repr=False)
class CombinedSourceIntake:
    """Trusted actual-source handoff. Only the committed DEV slice is returned."""
    receipt: CombinedSourceIntakeReceipt
    development_csv: bytes

    def __post_init__(self):
        if (type(self.receipt) is not CombinedSourceIntakeReceipt
                or any(value.startswith("synthetic:") for value in (
                    self.receipt.source.family, self.receipt.source.edition, *self.receipt.source.aliases))
                or type(self.development_csv) is not bytes or not 0 < len(self.development_csv) <= MAX_DATA_BYTES
                or hashlib.sha256(self.development_csv).hexdigest() != self.receipt.derivation.development_sha256):
            raise ValueError("Actual combined DEV differs from its committed source derivation.")


class CombinedDeadlineRejected(ValueError):
    """The original, non-renewable acquisition clock is invalid or exhausted."""


class CombinedAcquisitionRejected(ValueError):
    """Finite technical cause only, no source values or private error text."""
    def __init__(self, stage, error):
        suffix = stage
        if isinstance(error, CombinedDeadlineRejected):
            suffix = "deadline_exhausted"
        elif stage == "fetch_failed":
            if isinstance(error, HTTPError):
                suffix = "fetch_http"
            elif isinstance(error, TimeoutError) or isinstance(error, URLError) and isinstance(error.reason, TimeoutError):
                suffix = "fetch_timeout"
            elif isinstance(error, (URLError, OSError)):
                suffix = "fetch_transport"
            elif isinstance(error, ValueError):
                suffix = "fetch_contract"
        elif stage == "normalization_failed":
            if type(error) is SourceNormalizationRejected and error.error_code in SourceNormalizationRejected._CODES:
                suffix = "normalization_" + error.error_code
            elif isinstance(error, UnicodeError):
                suffix = "normalization_encoding"
            elif isinstance(error, csv.Error):
                suffix = "normalization_format"
        elif stage == "partition_failed" and type(error) is CombinedPartitionRejected:
            if error.category in ("identity", "overlap", "shape", "schema"):
                suffix = "partition_" + error.category
        code = "combined_acquire_" + suffix
        self.error_code = code if code in COMBINED_ACQUIRE_ERROR_CODES else "combined_acquire_ipc_failed"
        super().__init__("Combined source intake failed; no further body retrieval is permitted.")


def _remaining(deadline_monotonic, minimum=0.):
    if type(deadline_monotonic) not in (int, float) or not math.isfinite(deadline_monotonic):
        raise CombinedDeadlineRejected("Require the original live combined admission deadline.")
    remaining = deadline_monotonic - monotonic()
    if remaining <= 0 or remaining < minimum:
        raise CombinedDeadlineRejected("Combined admission research deadline has insufficient remaining time.")
    return remaining


def verify_combined_prebody_admission(*, source, normalization, descriptor, planning,
        expected_planning_authority_sha256, expected_plan_sha256, expected_role_evidence_sha256,
        accepted_goal, previous_validation_error, request_json, response_json, diagnostic_json,
        observed_admission_calls, observed_admission_elapsed_seconds, planning_deadline_monotonic,
        approved_publisher_host):
    """Independently reconstruct the exact pre-body role evidence and pins.

    This is a metadata verifier, not authority to access a body by itself.
    The trusted host must have independently approved the original planning
    authority, source, scope and relay. Provider identity remains unverified.
    """
    from harness.combined_assessment_authority import CombinedPlanningAuthority, CombinedScopeLock
    from harness.broker.dot_combined_planning_transport import MIN_POST_PLANNING_CALLS
    from .declarative_combined_scope import validate_combined_outer_lock

    if (type(source) is not ApprovedSource or type(normalization) is not NormalizationPlan
            or type(descriptor) is not CombinedPublisherDescriptor or type(planning) is not CombinedPlanningAuthority
            or planning.planning_authority_sha256 != expected_planning_authority_sha256
            or planning.source_binding_sha256 != source.binding_sha256
            or descriptor.descriptor_sha256 != planning.descriptor_sha256
            or source.descriptor_sha256 != planning.descriptor_sha256
            or type(accepted_goal) is not str or canonical_sha256(accepted_goal) != planning.accepted_goal_sha256
            or normalization.digest != source.normalization_sha256
            or normalization.columns != tuple(col.name for col in descriptor.columns)
            or urlsplit(source.locator).hostname != approved_publisher_host
            or any(type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in (expected_planning_authority_sha256, expected_plan_sha256, expected_role_evidence_sha256))
            or type(observed_admission_calls) is not int
            or not 1 <= observed_admission_calls <= MAX_COMBINED_PLAN_ATTEMPTS
            or planning.max_calls - observed_admission_calls < MIN_POST_PLANNING_CALLS
            or type(observed_admission_elapsed_seconds) not in (int, float)
            or not math.isfinite(observed_admission_elapsed_seconds)
            or not 0 <= observed_admission_elapsed_seconds < planning.max_seconds
            or type(response_json) is not bytes or not 0 < len(response_json) <= 6*planning.max_response_bytes + 4096):
        raise ValueError("Combined source, planning authority, approval metadata or observed research budget differs.")
    # Same system monotonic clock in parent and child. Never reconstruct a
    # later deadline from a supplied historical elapsed/remaining snapshot.
    if _remaining(planning_deadline_monotonic, 60.) > planning.max_seconds - observed_admission_elapsed_seconds:
        raise ValueError("Combined admission deadline differs from its original observed budget.")
    evidence = verify_combined_admission_evidence(
        descriptor=descriptor, accepted_goal=accepted_goal,
        attempt_ordinal=observed_admission_calls, previous_validation_error=previous_validation_error,
        request_json=request_json, response_json=response_json, diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=expected_planning_authority_sha256,
        expected_model=planning.model, expected_effort=planning.effort,
        feature_transform_version=planning.feature_transform_version)
    if (type(evidence) is not CombinedAdmissionEvidence
            or evidence.role_evidence_sha256 != expected_role_evidence_sha256
            or len(_llm_json.loads(response_json)["raw_response"].encode("utf-8")) > planning.max_response_bytes):
        raise ValueError("Combined admission evidence differs from the independently pinned role settlement.")
    chosen = evidence.proposal
    if (chosen.action != "propose" or chosen.plan is None or chosen.plan.plan_sha256 != expected_plan_sha256
            or evidence.receipt["descriptor_sha256"] != planning.descriptor_sha256
            or evidence.receipt["accepted_goal_sha256"] != planning.accepted_goal_sha256):
        raise ValueError("Need the exact explicitly accepted combined role plan, not an inferred split.")
    validate_combined_outer_lock(chosen.plan, descriptor,
        expected_plan_sha256=expected_plan_sha256, expected_descriptor_sha256=planning.descriptor_sha256)
    # Ensure the exact approved metadata can also be represented by the
    # downstream v2 authority before consuming any source access.
    CombinedScopeLock.from_plan_descriptor(plan=chosen.plan, descriptor=descriptor)
    return evidence


def acquire_combined_fixture(*, fixture_bytes: bytes, source: ApprovedSource,
        pinned_source_binding_sha256: str, normalization: NormalizationPlan,
        descriptor: CombinedPublisherDescriptor, proposal: CombinedSourceAdmissionProposal,
        pinned_plan_sha256: str, role_evidence_sha256: str, intake_ledger: SourceIntakeLedger,
        pinned_store_id: str, approved_publisher_host: str, evaluator_key: bytes, sealed_destination: Path):
    """Synthetic-only private evaluator intake; never fetches a publisher.

    This foundation accepts an exact synthetic planning evidence commitment;
    it is not a real role-evidence authenticator or an actual-source authority.
    Invented fixture bytes are supplied in memory, and no content is parsed
    or derived until the one-use combined reservation has been verified.
    """
    if (type(source) is not ApprovedSource or source.binding_sha256 != pinned_source_binding_sha256
            or not all(value.startswith("synthetic:") for value in (source.family, source.edition, *source.aliases))
            or type(fixture_bytes) is not bytes or not 0 < len(fixture_bytes) <= MAX_DATA_BYTES
            or type(normalization) is not NormalizationPlan or normalization.digest != source.normalization_sha256
            or type(descriptor) is not CombinedPublisherDescriptor or type(proposal) is not CombinedSourceAdmissionProposal
            or type(intake_ledger) is not SourceIntakeLedger or intake_ledger.store_id != pinned_store_id
            or urlsplit(source.locator).hostname != approved_publisher_host
            or type(evaluator_key) is not bytes or len(evaluator_key) != 32 or os.name != "posix"
            or any(type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in (pinned_plan_sha256, role_evidence_sha256))):
        raise ValueError("Require exact approved synthetic combined fixture custody and planning metadata.")
    # Revalidate the DTOs, including descriptor-authorized physical keys. No
    # default split, target or rule selection, and no real role invocation.
    descriptor = CombinedPublisherDescriptor.model_validate(descriptor.model_dump(mode="json"))
    chosen = decode_combined_source_admission_proposal(proposal.model_dump(mode="json"), descriptor)
    if (descriptor.descriptor_sha256 != source.descriptor_sha256 or chosen.action != "propose"
            or chosen.plan is None or chosen.plan.plan_sha256 != pinned_plan_sha256
            or normalization.columns != tuple(column.name for column in descriptor.columns)):
        raise ValueError("Synthetic combined source differs from its exact approved descriptor, normalization or plan.")

    return _acquire_combined_reserved(
        source=source, normalization=normalization, plan=chosen.plan,
        plan_sha256=pinned_plan_sha256, role_evidence_sha256=role_evidence_sha256,
        intake_ledger=intake_ledger, evaluator_key=evaluator_key, sealed_destination=sealed_destination,
        fetch=lambda locator: (fixture_bytes, locator), delivery_type=CombinedFixtureIntake)


def _acquire_combined_reserved(*, source, normalization, plan, plan_sha256, role_evidence_sha256,
        intake_ledger, evaluator_key, sealed_destination, fetch, delivery_type, deadline_monotonic=None, verified_diagnostics=False):
    """Single evaluator-owned body consumption, after verified metadata and preflight."""
    require_legacy_unmarked_ledgers(intake_ledger)
    pins = {"plan_sha256": plan_sha256, "role_evidence_sha256": role_evidence_sha256}
    attempt = None
    stage = "preflight_failed"
    try:
        path = Path(sealed_destination).absolute()
        parent = require_plain(path.parent)
        if not stat.S_ISDIR(parent.st_mode) or parent.st_mode & 0o077:
            raise ValueError("Require an existing evaluator-private destination.")
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError("Sealed combined destination already exists.")
        verify_vault_available(evaluator_key)
        _preflight_destination(path.parent)
        if deadline_monotonic is not None:
            _remaining(deadline_monotonic, 60.)
        stage = "reservation_failed"
        attempt = intake_ledger.reserve_combined(source, **pins)
        if deadline_monotonic is not None:
            _remaining(deadline_monotonic, 60.)
        stage = "fetch_failed"
        raw, actual_locator = fetch(source.locator)
        stage = "fetch_contract"
        if actual_locator != source.locator:
            raise ValueError("Unapproved combined publisher redirect.")
        if deadline_monotonic is not None:
            _remaining(deadline_monotonic, 60.)
        stage = "normalization_failed"
        normalized = _normalize(raw, normalization)
        full_digest = hashlib.sha256(normalized).hexdigest()
        stage = "partition_failed"
        partitions = derive_combined_static_partitions(normalized, plan,
            expected_source_sha256=full_digest, expected_plan_sha256=plan_sha256,
            source_binding_sha256=source.binding_sha256, role_evidence_sha256=role_evidence_sha256)
        derivation = partitions.derivation
        if (derivation.full_normalized_sha256 != full_digest
                or hashlib.sha256(partitions.development_csv).hexdigest() != derivation.development_sha256
                or hashlib.sha256(partitions.holdout_csv).hexdigest() != derivation.holdout_sha256
                or (derivation.plan_sha256, derivation.role_evidence_sha256)
                != (plan_sha256, role_evidence_sha256)):
            raise ValueError("Derived combined partitions differ from their exact bound identities.")
        if deadline_monotonic is not None:
            _remaining(deadline_monotonic, 60.)
        stage = "seal_failed"
        sealed = seal_combined_source(raw_bytes=raw, holdout_bytes=partitions.holdout_csv,
            derivation=derivation, key=evaluator_key, source_binding_sha256=source.binding_sha256,
            intake_attempt_id=attempt)
        stage = "storage_failed"
        _store_sealed(path, sealed.artifact)
        stage = "commit_unconfirmed"
        receipt = intake_ledger.commit_combined(source, attempt, retrieved_locator=actual_locator,
            raw_sha256=sealed.raw_sha256, normalized_sha256=sealed.normalized_sha256,
            custody_artifact_sha256=sealed.custody_artifact_sha256, derivation=derivation)
        # No release on uncertain commit/readback. The receipt cannot be
        # forged or replayed as a separated v1 holdout admission.
        if intake_ledger.verify_combined_receipt(receipt) != receipt.receipt_sha256:
            raise ValueError("Combined source receipt readback differs.")
        if deadline_monotonic is not None:
            _remaining(deadline_monotonic, 60.)
        stage = "release_failed"
        return delivery_type(receipt, partitions.development_csv)
    except Exception as error:
        # If storage/commit succeeded but a response was lost, only metadata
        # remains recoverable. Never authorize another retrieval or DEV release.
        try:
            if attempt is not None and intake_ledger.state_combined(source, **pins).status == "reserved":
                intake_ledger.close_combined_without_receipt(source, attempt, **pins)
        except Exception:
            pass  # uncertain remains spent; do not expose store error detail
        if verified_diagnostics:
            raise CombinedAcquisitionRejected(stage, error) from None
        if attempt is None:
            raise  # preserve the legacy unverified fixture preflight contract
        raise ValueError("Combined source intake failed; no further body retrieval is permitted.") from None


def _acquire_verified_combined(*, fixture_bytes, fixture_only, source, normalization, descriptor, planning,
        expected_planning_authority_sha256, expected_plan_sha256, expected_role_evidence_sha256,
        accepted_goal, previous_validation_error, request_json, response_json, diagnostic_json,
        observed_admission_calls, observed_admission_elapsed_seconds, planning_deadline_monotonic,
        approved_publisher_host, intake_ledger, pinned_store_id, evaluator_key, sealed_destination):
    if (type(fixture_only) is not bool or type(source) is not ApprovedSource
            or type(intake_ledger) is not SourceIntakeLedger or intake_ledger.store_id != pinned_store_id
            or type(evaluator_key) is not bytes or len(evaluator_key) != 32 or os.name != "posix"):
        raise ValueError("Require the exact existing evaluator source custody.")
    require_legacy_unmarked_ledgers(intake_ledger)
    markers = [value.startswith("synthetic:") for value in (source.family, source.edition, *source.aliases)]
    if fixture_only:
        if not all(markers) or type(fixture_bytes) is not bytes or not 0 < len(fixture_bytes) <= MAX_DATA_BYTES:
            raise ValueError("Verified combined fixtures require synthetic source identities and bounded invented bytes.")
        fetch = lambda locator: (fixture_bytes, locator)
        delivery_type = CombinedFixtureIntake
    else:
        if any(markers) or fixture_bytes is not None:
            raise ValueError("Actual combined acquisition cannot use any synthetic identity or fixture body.")
        fetch = lambda locator: _fetch_exact(locator, deadline_monotonic=planning_deadline_monotonic)
        delivery_type = CombinedSourceIntake
    evidence = verify_combined_prebody_admission(
        source=source, normalization=normalization, descriptor=descriptor, planning=planning,
        expected_planning_authority_sha256=expected_planning_authority_sha256,
        expected_plan_sha256=expected_plan_sha256, expected_role_evidence_sha256=expected_role_evidence_sha256,
        accepted_goal=accepted_goal, previous_validation_error=previous_validation_error,
        request_json=request_json, response_json=response_json, diagnostic_json=diagnostic_json,
        observed_admission_calls=observed_admission_calls,
        observed_admission_elapsed_seconds=observed_admission_elapsed_seconds,
        planning_deadline_monotonic=planning_deadline_monotonic, approved_publisher_host=approved_publisher_host)
    delivery = _acquire_combined_reserved(
        source=source, normalization=normalization, plan=evidence.proposal.plan,
        plan_sha256=expected_plan_sha256, role_evidence_sha256=expected_role_evidence_sha256,
        intake_ledger=intake_ledger, evaluator_key=evaluator_key, sealed_destination=sealed_destination,
        fetch=fetch, delivery_type=delivery_type, deadline_monotonic=planning_deadline_monotonic, verified_diagnostics=True)
    return delivery, evidence


def acquire_approved_combined_source(**kwargs):
    """Actual source intake on the trusted host; never accepts fixture bytes."""
    return _acquire_verified_combined(fixture_bytes=None, fixture_only=False, **kwargs)


def acquire_combined_verified_fixture(*, fixture_bytes, **kwargs):
    """Synthetic-only equivalent with the same independent authority checks."""
    return _acquire_verified_combined(fixture_bytes=fixture_bytes, fixture_only=True, **kwargs)
