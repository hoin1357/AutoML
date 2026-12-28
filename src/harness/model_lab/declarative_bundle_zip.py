"""Strict evaluator-only ZIP32 envelope for one predeclared static CSV bundle.

Pure and non-authorizing: the caller must reserve the source *before* obtaining
its immutable bytes. No filenames are guessed and no filesystem paths are used.
The complete archive hash covers ignored members, but their payloads are never
expanded, returned, or claimed to be CRC-verified. All declared files (even
ignored files) must be present. Inputs/results/digests remain in the evaluator.

Supports regular files, stored or raw DEFLATE, with ordinary ZIP32 headers
and optional data descriptors. Rejects split/ZIP64 archives, aliases, special
files, encryption, ambiguous layouts and unknown metadata extensions. Bounded
both before directory processing and during actual decompression.
"""
from dataclasses import dataclass
import hashlib
import re
import stat
import struct
import zlib

from .declarative_limits import MAX_DATA_BYTES

_MAX_IGNORED = 16
_MAX_RATIO = 200
_MAX_EXTRA = 4096
_MAX_COMMENT = 4096
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
_END = struct.Struct("<4s4H2IH")
_CENTRAL = struct.Struct("<4s6H3I5H2I")
_LOCAL = struct.Struct("<4s5H3I2H")
_TRIPLE = struct.Struct("<3I")
_END_TAG = b"PK\x05\x06"
_DESCRIPTOR_TAG = b"PK\x07\x08"


class BundleZipError(ValueError):
    """Fixed category only; never include a selector, body, or parser message."""


def _need(ok, category="invalid_zip"):
    if not ok:
        raise BundleZipError(category)


def validate_bundle_zip_names(*, fact_member: str, lookup_members: tuple[str, ...],
                              ignored_members: tuple[str, ...] = ()) -> None:
    """Pre-body validation only. Ignores are explicit regular files (any suffix)."""
    _need(type(lookup_members) is tuple and 1 <= len(lookup_members) <= 2 and
          type(ignored_members) is tuple and len(ignored_members) <= _MAX_IGNORED,
          "invalid_zip_members")
    selected = (fact_member, *lookup_members)
    paths = []
    directory_spellings = {}
    for name in (*selected, *ignored_members):
        _need(type(name) is str and 0 < len(name) <= 192, "invalid_zip_members")
        parts = name.split("/")
        _need(len(parts) <= 8 and all(_PART.fullmatch(p) and not p.endswith(".")
                                      for p in parts), "invalid_zip_members")
        path = tuple(p.casefold() for p in parts)
        for i in range(1, len(parts)):
            spelling = tuple(parts[:i])
            _need(directory_spellings.setdefault(path[:i], spelling) == spelling,
                  "ambiguous_zip_members")
        paths.append(path)
    _need(all(n.endswith(".csv") for n in selected), "invalid_zip_members")
    file_paths = set(paths)
    _need(len(file_paths) == len(paths) and
          not any(p[:i] in file_paths for p in paths for i in range(1, len(p))),
          "ambiguous_zip_members")


@dataclass(frozen=True, repr=False)
class BundleZipExtraction:
    archive_sha256: str
    members: dict[str, bytes]  # exact admitted fact + lookups only
    member_sha256: dict[str, str]


@dataclass(frozen=True, repr=False)
class _Entry:
    name: bytes
    offset: int
    version: int
    flags: int
    method: int
    mtime: int
    mdate: int
    crc: int
    compressed: int
    size: int


def _extra(raw, start, length):
    # Only inert timestamp/owner metadata, never alternate filenames, encryption,
    # symlink information or ZIP64 overrides. Do not use these values.
    stop = start + length
    seen = set()
    while start < stop:
        _need(start + 4 <= stop)
        kind, n = struct.unpack_from("<HH", raw, start)
        _need(kind in (0x000A, 0x5455, 0x7875) and kind not in seen, "unsupported_zip")
        seen.add(kind)
        start += 4 + n
        _need(start <= stop)


def _directory(raw, allowed):
    end = raw.rfind(_END_TAG, max(0, len(raw) - _END.size - _MAX_COMMENT))
    _need(end >= 0 and end + _END.size <= len(raw))
    _, disk, directory_disk, local_count, count, length, at, comment = _END.unpack_from(raw, end)
    _need(disk == directory_disk == 0 and local_count == count and
          at + length == end and end + _END.size + comment == len(raw) and comment <= _MAX_COMMENT)
    _need(count == len(allowed), "zip_member_set")
    directory_start = at
    remaining = set(allowed)
    entries = []
    total_size = 0
    for _ in range(count):
        _need(at + _CENTRAL.size <= end)
        (tag, made_by, version, flags, method, mtime, mdate, crc, compressed, size,
         n, x, c, disk, _, attrs, offset) = _CENTRAL.unpack_from(raw, at)
        _need(tag == b"PK\x01\x02" and disk == 0 and offset < directory_start)
        _need(version <= 20 and (made_by >> 8) in (0, 3, 10) and method in (0, 8)
              and not flags & ~(0x808 | (0x6 if method == 8 else 0)), "unsupported_zip")
        _need(not attrs & (0x08 | 0x10 | 0x400) and
              stat.S_IFMT(attrs >> 16) in (0, stat.S_IFREG), "unsupported_zip")
        start = at + _CENTRAL.size
        at = start + n + x + c
        _need(0 < n <= 192 and x <= _MAX_EXTRA and c <= _MAX_COMMENT and at <= end)
        name = raw[start:start+n]
        _need(name in remaining, "zip_member_set")
        remaining.remove(name)
        _extra(raw, start + n, x)
        total_size += size
        _need(compressed <= len(raw) and total_size <= MAX_DATA_BYTES and
              size <= _MAX_RATIO * max(compressed, 1), "zip_bounds")
        _need((method == 0 and compressed == size) or (method == 8 and compressed >= 2))
        entries.append(_Entry(name, offset, version, flags, method, mtime, mdate, crc, compressed, size))
    _need(at == end and not remaining)
    return directory_start, entries


def _spans(raw, directory, entries):
    # Require exact coverage: no undocumented leading/trailing members, hidden
    # local records, overlapping file ranges, or two names for one payload.
    ordered = sorted(entries, key=lambda e: e.offset)
    _need(ordered[0].offset == 0)
    spans = {}
    for i, e in enumerate(ordered):
        stop = ordered[i+1].offset if i+1 < len(ordered) else directory
        at = e.offset
        _need(at + _LOCAL.size <= stop)
        (tag, version, flags, method, mtime, mdate, crc, compressed, size, n, x) = _LOCAL.unpack_from(raw, at)
        _need(tag == b"PK\x03\x04" and (version, flags, method, mtime, mdate) ==
              (e.version, e.flags, e.method, e.mtime, e.mdate))
        start = at + _LOCAL.size
        begin = start + n + x
        finish = begin + e.compressed
        _need(n == len(e.name) and x <= _MAX_EXTRA and finish <= stop and raw[start:start+n] == e.name)
        _extra(raw, start + n, x)
        triple = (e.crc, e.compressed, e.size)
        if flags & 8:
            _need((crc, compressed, size) in ((0, 0, 0), triple))
            if stop - finish == 4 + _TRIPLE.size:
                _need(raw[finish:finish+4] == _DESCRIPTOR_TAG)
                descriptor = finish + 4
            else:
                descriptor = finish
            _need(descriptor + _TRIPLE.size == stop and _TRIPLE.unpack_from(raw, descriptor) == triple)
        else:
            _need(finish == stop and (crc, compressed, size) == triple)
        spans[e.name] = (e, begin, finish)
    return spans


def _extract_one(raw, item):
    e, begin, finish = item
    _need(e.size > 0, "empty_zip_member")
    if e.method == 0:
        data = raw[begin:finish]
    else:
        # Actual output cap, independent of producer-reported length. EOF and
        # both tails matter: a prefix of a stream is not a complete member.
        decoder = zlib.decompressobj(-15)
        try:
            data = decoder.decompress(memoryview(raw)[begin:finish], e.size + 1)
        except zlib.error:
            raise BundleZipError("invalid_zip_member") from None
        _need(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail, "invalid_zip_member")
    _need(len(data) == e.size and zlib.crc32(data) == e.crc, "invalid_zip_member")
    return data


def extract_bundle_zip(raw: bytes, *, fact_member: str, lookup_members: tuple[str, ...],
                       ignored_members: tuple[str, ...] = ()) -> BundleZipExtraction:
    """Extract only explicitly selected files from already-reserved immutable bytes."""
    validate_bundle_zip_names(fact_member=fact_member, lookup_members=lookup_members,
                              ignored_members=ignored_members)
    _need(type(raw) is bytes and 0 < len(raw) <= MAX_DATA_BYTES, "zip_bounds")
    selected = (fact_member, *lookup_members)
    allowed = tuple(name.encode("ascii") for name in (*selected, *ignored_members))
    directory, entries = _directory(raw, allowed)
    spans = _spans(raw, directory, entries)
    members = {name: _extract_one(raw, spans[name.encode("ascii")]) for name in selected}
    return BundleZipExtraction(hashlib.sha256(raw).hexdigest(), members,
                               {k: hashlib.sha256(v).hexdigest() for k, v in members.items()})
