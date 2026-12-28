"""Pure evaluator-side mechanics for an explicitly planned STATIC bundle join.

NOT an intake route, archive opener, research tool, authority, or split planner.
The caller must pin the publisher-approved metadata and authentic LLM plan
before admission, verify the independent static/exogenous provenance of every
lookup (including permitted keys and eligible attributes), and admit/reserve
all members under one source family before supplying any bytes. The admission
includes an independently fixed source-edition evidence digest plus a static-
lookup documentary evidence digest per lookup. Hashes prove
byte identity, not these semantic properties. Keep the entire result private
until a separate evaluator partition releases only the development population.

Inputs are decoded JSON objects (reject duplicate properties at JSON ingress).
The member map is the ENTIRE explicitly admitted group of raw UTF-8 CSVs. No
paths, URL discovery, joined-output chaining, type inference, blank-key fill,
implicit joins, as-of joins, aggregations, filtering or Cartesian expansions.
Exact strings, including leading zeros, internal newlines and nonblank padding,
are compared literally. Blank keys cannot establish a relation. A kept miss
adds empty cells; its zero lookup ordinal is distinct from a matched empty cell
in the private lineage digest. Ordinals are one-based CSV records, not lines.
"""
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import re

from .declarative_limits import MAX_COLS, MAX_DATA_BYTES, MAX_EXPANDED_CELLS, MAX_FEATURES, MAX_ROWS

_MAX_FIELD = 1024
_MAX_NAME = 128
_HEX = re.compile(r"[a-f0-9]{64}")
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")


class BundleJoinError(ValueError):
    """Fixed mechanical category only: never include a cell, selector or body."""


def _require(condition, code):
    if not condition:
        raise BundleJoinError(code)


def _object(value, *fields):
    _require(type(value) is dict and len(value) == len(fields) and
             all(f in value for f in fields), "invalid_contract")
    return value


def _items(value, maximum, minimum=1):
    _require(type(value) is list and minimum <= len(value) <= maximum, "invalid_contract")
    return value


def _column(value):
    _require(type(value) is str and 0 < len(value) <= _MAX_NAME and value == value.strip()
             and value.isprintable(), "invalid_column")
    return value


def _columns(values):
    names = tuple(_column(v) for v in _items(values, MAX_COLS))
    _require(len(names) == len({x.casefold() for x in names}), "ambiguous_columns")
    return names


def _member(name):
    _require(type(name) is str and 0 < len(name) <= 192 and name.endswith(".csv"),
             "invalid_member")
    parts = name.split("/")
    _require(len(parts) <= 8 and all(_PART.fullmatch(p) and not p.endswith(".")
                                     for p in parts), "invalid_member")
    return name


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    _require(type(value) is str and _HEX.fullmatch(value), "invalid_digest")
    return value


def _doc_sha(document):
    return _sha(json.dumps(document, ensure_ascii=True, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode("ascii"))


@dataclass(frozen=True, repr=False)
class _Member:
    name: str
    digest: str
    columns: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class _Step:
    member: _Member
    fact_index: int
    key_index: int
    output_indices: tuple[int, ...]
    cardinality: str
    unmatched: str


@dataclass(frozen=True, repr=False)
class _Compiled:
    fact: _Member
    steps: tuple[_Step, ...]
    header: tuple[str, ...]
    admission_sha256: str
    plan_sha256: str
    join_sha256: str


def _read_member(doc):
    return _Member(_member(doc["member"]), _digest(doc["sha256"]), _columns(doc["columns"]))


def _compile(admission, plan):
    _object(admission, "schema_version", "source_edition_sha256", "fact", "lookups")
    _digest(admission["source_edition_sha256"])
    _object(plan, "schema_version", "fact_member", "joins")
    _require(admission["schema_version"] == "bundle-admission.v1" and
             plan["schema_version"] == "bundle-join.v1", "unsupported_contract")
    f = _object(admission["fact"], "member", "sha256", "columns", "target")
    fact = _read_member(f)
    target = _column(f["target"])
    _require(target in fact.columns and _member(plan["fact_member"]) == fact.name, "invalid_fact")
    lookups = {}
    names = {fact.name.casefold()}
    digests = {fact.digest}
    for entry in _items(admission["lookups"], 2):
        _object(entry, "kind", "member", "sha256", "columns", "permitted_pairs",
                "eligible_attributes", "static_evidence_sha256")
        _digest(entry["static_evidence_sha256"])
        lookup = _read_member(entry)
        _require(lookup.name.casefold() not in names and lookup.digest not in digests and
                 target.casefold() not in {col.casefold() for col in lookup.columns} and
                 entry["kind"] == "static_exogenous_immutable", "invalid_lookup")
        names.add(lookup.name.casefold())
        digests.add(lookup.digest)
        pairs = set()
        for pair in _items(entry["permitted_pairs"], MAX_FEATURES):
            _object(pair, "fact_key", "lookup_key")
            fk, lk = _column(pair["fact_key"]), _column(pair["lookup_key"])
            _require(fk in fact.columns and fk != target and lk in lookup.columns
                     and (fk, lk) not in pairs, "ineligible_pair")
            pairs.add((fk, lk))
        attrs = _columns(entry["eligible_attributes"])
        _require(set(attrs) <= set(lookup.columns) and not {lk for _, lk in pairs}.intersection(attrs),
                 "ineligible_attributes")
        lookups[lookup.name] = lookup, pairs, attrs
    steps = []
    header = list(fact.columns)
    taken = {s.casefold() for s in header}
    for j in _items(plan["joins"], 2):
        _object(j, "lookup_member", "fact_key", "lookup_key", "cardinality", "unmatched", "outputs")
        name = _member(j["lookup_member"])
        _require(name in lookups, "lookup_membership")
        lookup, pairs, attrs = lookups.pop(name)
        fk, lk = _column(j["fact_key"]), _column(j["lookup_key"])
        _require((fk, lk) in pairs, "ineligible_pair")
        _require(j["cardinality"] in ("N:1", "1:1") and j["unmatched"] in ("keep", "reject"),
                 "unsupported_join")
        positions = []
        for output in _items(j["outputs"], MAX_FEATURES):
            _object(output, "column", "alias")
            col, alias = _column(output["column"]), _column(output["alias"])
            _require(col in attrs and alias.casefold() not in taken, "ineligible_output")
            pos = lookup.columns.index(col)
            _require(pos not in positions, "ineligible_output")
            taken.add(alias.casefold())
            header.append(alias)
            positions.append(pos)
        steps.append(_Step(lookup, fact.columns.index(fk), lookup.columns.index(lk),
                           tuple(positions), j["cardinality"], j["unmatched"]))
    _require(not lookups, "lookup_membership")
    _require(len(header) <= MAX_COLS and len(header)-len(fact.columns) <= MAX_FEATURES, "output_bounds")
    admission_sha, plan_sha = _doc_sha(admission), _doc_sha(plan)
    binding = _doc_sha({"schema_version": "bundle-join-binding.v1",
                        "admission_sha256": admission_sha, "plan_sha256": plan_sha})
    return _Compiled(fact, tuple(steps), tuple(header), admission_sha, plan_sha, binding)


def validate_bundle_join(admission: dict, plan: dict) -> str:
    """Validate the separate trusted catalog and LLM plan, without any bodies.

    Returns the exact binding to pin in the private pre-acquisition authority.
    Digest of canonical JSON assumes an already unambiguous JSON decoding.
    """
    return _compile(admission, plan).join_sha256


@dataclass(frozen=True, repr=False)
class MemberReceipt:
    member: str
    sha256: str
    byte_count: int
    rows: int


@dataclass(frozen=True, repr=False)
class StepReceipt:
    member: str
    matched: int
    unmatched: int


@dataclass(frozen=True, repr=False)
class BundleReceipt:
    schema_version: str
    admission_sha256: str
    plan_sha256: str
    join_sha256: str
    members: tuple[MemberReceipt, ...]  # Fact, then lookups in the plan's output order.
    steps: tuple[StepReceipt, ...]
    fact_rows: int
    lineage_sha256: str
    output_sha256: str

    @property
    def receipt_sha256(self) -> str:
        return _doc_sha(asdict(self))


@dataclass(frozen=True, repr=False)
class JoinedBundle:
    csv_bytes: bytes  # Complete private source; NEVER forward this to a model role.
    receipt: BundleReceipt


class _RecordLines:
    """Bound total wire chars per logical record BEFORE allocation by csv.reader."""
    def __init__(self, stream):
        self.stream = stream
        self.remaining = 0

    def __iter__(self):
        return self

    def __next__(self):
        line = self.stream.readline(self.remaining + 1)
        if not line:
            raise StopIteration
        _require(len(line) <= self.remaining, "csv_bounds")
        self.remaining -= len(line)
        return line


def _rows(raw, member, budget):
    cols = len(member.columns)
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        lines = _RecordLines(stream)
        reader = csv.reader(lines, strict=True)
        try:
            lines.remaining = 2 * sum(map(len, member.columns)) + 3 * cols + 2
            _require(next(reader, None) == list(member.columns), "header_mismatch")
            count = 0
            while True:
                lines.remaining = (2 * _MAX_FIELD + 3) * cols + 2
                row = next(reader, None)
                if row is None:
                    break
                count += 1
                budget[0] -= cols
                _require(count <= MAX_ROWS and budget[0] >= 0, "csv_bounds")
                _require(len(row) == cols and all(len(v) <= _MAX_FIELD and "\x00" not in v for v in row),
                         "invalid_csv")
                yield row
            _require(count > 0, "empty_member")
        except UnicodeError:
            raise BundleJoinError("csv_encoding") from None
        except csv.Error:
            raise BundleJoinError("invalid_csv") from None


def _literal_key(value):
    _require(bool(value.strip()), "invalid_key")
    return value


class _CSVOutput:
    """Bound the expanded bytes even if one small lookup value fans out many times."""
    def __init__(self):
        self.sink = io.BytesIO()

    def write(self, line):
        data = line.encode("utf-8")
        _require(self.sink.tell() + len(data) <= MAX_DATA_BYTES, "output_bounds")
        return self.sink.write(data)


def apply_bundle_join(admission: dict, plan: dict, members: dict[str, bytes], *,
                      expected_join_sha256: str) -> JoinedBundle:
    """Use ONLY in an already-reserved evaluator; this function grants NO access.

    All three identities (trusted descriptor, explicit ordered plan, complete
    member contents) are checked before parsing records. Receipts bind logical
    record lineage in plan order using fixed-width big-endian ordinals. No
    additional authority, source selection, target learning, or split occurs.
    """
    c = _compile(admission, plan)
    _require(c.join_sha256 == _digest(expected_join_sha256), "join_binding")
    ordered = (c.fact, *(step.member for step in c.steps))
    _require(type(members) is dict and len(members) == len(ordered) and
             all(m.name in members for m in ordered), "member_set")
    blobs = tuple(members[m.name] for m in ordered)
    _require(all(type(raw) is bytes and 0 < len(raw) <= MAX_DATA_BYTES for raw in blobs)
             and sum(map(len, blobs)) <= MAX_DATA_BYTES, "member_bounds")
    for member, raw in zip(ordered, blobs, strict=True):
        _require(_sha(raw) == member.digest, "member_digest")

    return _execute_literal_join(c, blobs)


def _execute_literal_join(c, blobs, *, projection=None):
    """Single row/cardinality engine for validated training and target-free inference.

    Private callers have already bound the exact roster, member order, digests
    and header. In inference the fact schema has NO outcome columns, and
    projection is the frozen model's ordered physical feature positions.
    No training receipt or fabricated outcome is created in that branch.
    """
    budget = [MAX_EXPANDED_CELLS]  # Total cells processed across all input CSVs.
    counts = []
    indices = []
    for step, raw in zip(c.steps, blobs[1:], strict=True):
        index = {}
        for number, row in enumerate(_rows(raw, step.member, budget), 1):
            key = _literal_key(row[step.key_index])
            _require(key not in index, "duplicate_lookup_key")
            index[key] = (number, tuple(row[i] for i in step.output_indices))
        indices.append(index)
        counts.append(MemberReceipt(step.member.name, step.member.digest, len(raw), len(index)))

    out = _CSVOutput()
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(c.header if projection is None else [c.header[i] for i in projection])
    lineage = (hashlib.sha256(b"bundle-join-lineage.v1\0" + bytes.fromhex(c.join_sha256))
               if projection is None else None)
    seen = [set() if step.cardinality == "1:1" else None for step in c.steps]
    matched = [0] * len(c.steps)
    n = 0
    for n, fact_row in enumerate(_rows(blobs[0], c.fact, budget), 1):
        _require(n * len(c.header) <= MAX_EXPANDED_CELLS, "output_bounds")
        if lineage is not None:
            lineage.update(n.to_bytes(8, "big"))
        additions = []
        for i, step in enumerate(c.steps):
            key = _literal_key(fact_row[step.fact_index])
            if seen[i] is not None:
                _require(key not in seen[i], "duplicate_fact_key")
                seen[i].add(key)
            relation = indices[i].get(key)
            if relation is None:
                _require(step.unmatched == "keep", "unmatched_fact_key")
                ordinal = 0
                additions.extend("" for _ in step.output_indices)
            else:
                ordinal, cells = relation
                matched[i] += 1
                additions.extend(cells)
            if lineage is not None:
                lineage.update(ordinal.to_bytes(8, "big"))
        row = fact_row + additions
        writer.writerow(row if projection is None else [row[j] for j in projection])

    joined = out.sink.getvalue()
    if projection is not None:
        return joined
    counts.insert(0, MemberReceipt(c.fact.name, c.fact.digest, len(blobs[0]), n))
    receipt = BundleReceipt("bundle-join-receipt.v1", c.admission_sha256, c.plan_sha256,
        c.join_sha256, tuple(counts), tuple(StepReceipt(s.member.name, m, n-m)
        for s, m in zip(c.steps, matched, strict=True)), n, lineage.hexdigest(), _sha(joined))
    return JoinedBundle(joined, receipt)
