"""Shared technical bounds for the trusted declarative CSV execution path.

The legacy rectangle stays admissible. Expanding either the row or byte
limit also requires a bounded total cell count, measured on every column
rather than only the predictors selected by the research role. These are
capacity checks, not permission to transform, sample, or resplit an input.
"""
import csv
import io


LEGACY_MAX_ROWS = 20_000
LEGACY_MAX_DATA_BYTES = 16 * 1024**2
MAX_ROWS = 50_000
MAX_DATA_BYTES = 32 * 1024**2
MAX_COLS = MAX_COLUMNS = 256
MAX_FEATURES = 64
MAX_EXPANDED_CELLS = 1_000_000
_MAX_FIELD_CHARS = 1024


class _RecordLines:
    """Limit wire characters supplied to csv.reader for each logical record."""

    def __init__(self, stream):
        self.stream = stream
        # Do not expand the maximum legacy header size. Header name rules
        # beyond this capacity bound remain with the existing schema readers.
        self.remaining = LEGACY_MAX_DATA_BYTES

    def __iter__(self):
        return self

    def __next__(self):
        line = self.stream.readline(self.remaining + 1)
        if not line:
            raise StopIteration
        if len(line) > self.remaining:
            raise ValueError("CSV record wire length exceeds the registered limit.")
        self.remaining -= len(line)
        return line


def validate_shape_bounds(rows: int, columns: int, data_bytes: int) -> None:
    """Validate measured dimensions without inspecting or choosing any features."""
    if (type(rows) is not int or type(columns) is not int or type(data_bytes) is not int
            or not 0 < rows <= MAX_ROWS or not 0 < columns <= MAX_COLS
            or not 0 < data_bytes <= MAX_DATA_BYTES):
        raise ValueError("CSV dimensions or byte size exceed the registered limits.")
    if ((rows > LEGACY_MAX_ROWS or data_bytes > LEGACY_MAX_DATA_BYTES)
            and rows * columns > MAX_EXPANDED_CELLS):
        raise ValueError("Expanded CSV cell count exceeds the registered limit.")


def validate_csv_bounds(raw: bytes, *, skip_blank_rows: bool = False,
                        allow_whitespace_header: bool = False,
                        max_header_chars: int | None = None) -> int:
    """Validate immutable CSV bytes in one bounded row-at-a-time pass.

    Return the number of logical data records. No frame, row list, parsed
    labels, or sample is retained or returned. Blank-record and header-name
    treatment are explicit to preserve the caller's existing CSV policy.
    """
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_DATA_BYTES:
        raise ValueError("Provide bounded immutable CSV bytes.")
    try:
        with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
            lines = _RecordLines(stream)
            reader = csv.reader(lines, strict=True)
            header = next(reader, [])
            columns = len(header)
            if (not 0 < columns <= MAX_COLS or len(set(header)) != columns
                    or any(not (x if allow_whitespace_header else x.strip())
                           or (max_header_chars is not None and len(x) > max_header_chars)
                           for x in header)):
                raise ValueError("CSV requires unique nonempty column names within the registered limit.")
            rows = 0
            # One valid field has at most twice its decoded length in wire
            # characters (doubled quotes), plus two surrounding quotes and a
            # separator. CRLF is accounted for separately. The cap includes
            # all physical lines of a quoted multiline record.
            max_record_chars = columns * (2 * _MAX_FIELD_CHARS + 3) + 2
            while True:
                lines.remaining = max_record_chars
                row = next(reader, None)
                if row is None:
                    break
                if skip_blank_rows and not row:
                    continue
                rows += 1
                validate_shape_bounds(rows, columns, len(raw))
                if len(row) != columns or any(len(v) > _MAX_FIELD_CHARS for v in row):
                    raise ValueError("CSV record width exceeds the registered limits or schema.")
            validate_shape_bounds(rows, columns, len(raw))
    except (UnicodeError, csv.Error):
        # Never give a model role a raw parser error containing source values.
        raise ValueError("Invalid bounded CSV encoding or syntax.") from None
    return rows
