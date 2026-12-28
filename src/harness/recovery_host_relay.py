"""Bounded, live-only relay for the two native Library checkpoint calls.

The trusted host prepares its own LibraryCheckpointTransaction using independent
source, app evidence, epoch and private-Library pins. Only the host's connector
bridge may use these frames: call the exact indicated native operation once and
forward its entire unmodified result. Never reconstruct an authority, result or
operation from a checkpoint request, from a transport nonce or from a log.

There is no connector client or general method dispatcher here. Losing the
operation, transport or result burns the live handoff. No replay, reattachment,
serialized transaction, fallback or retry is provided.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from threading import Lock
import time
from uuid import uuid4
from weakref import WeakSet

from ._artifact_io import json_bytes
from .recovery_epoch_journal import _unique
from .recovery_library_operator import LibraryCheckpointTransaction, PrivateLibraryPin

_REQUEST = "library-checkpoint-host-request.v1"
_RESULT = "library-checkpoint-host-result.v1"
_STEPS = ("replace", "read")
_REQUEST_LIMIT = 16 * 1024
_NATIVE_LIMIT = 16 * 1024 * 1024
_RESULT_LIMIT = 32 * 1024 * 1024
_SAFE_INT = (1 << 53) - 1
_WRAPPED = WeakSet()
_WRAPPED_LOCK = Lock()


def _need(ok):
    if not ok:
        raise ValueError("library_host_relay_blocked")


def _nonce(value):
    _need(type(value) is str and re.fullmatch(r"[a-f0-9]{32}", value) is not None)
    return value


def _step(value):
    _need(type(value) is str and value in _STEPS)
    return value


def _native_json_value(obj, depth=0):
    # JSON's native value domain only; no Python tuples/custom objects coerced
    # into trusted tool results. JS connector numbers must be exactly integral
    # in the interoperable domain when used for IDs/versions.
    _need(depth <= 64)
    t = type(obj)
    if obj is None or t in (str, bool):
        return
    if t is int:
        _need(-_SAFE_INT <= obj <= _SAFE_INT)
        return
    if t is float:
        _need(math.isfinite(obj))
        return
    if t is list:
        for item in obj:
            _native_json_value(item, depth+1)
        return
    _need(t is dict and all(type(k) is str for k in obj))
    for item in obj.values():
        _native_json_value(item, depth+1)


def _decode(raw, limit, *, canonical):
    _need(type(raw) is bytes and 0 < len(raw) <= limit)
    def forbidden_constant(_):
        raise ValueError("library_host_relay_blocked")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                           parse_constant=forbidden_constant)
        _need(type(value) is dict)
        _native_json_value(value)
        if canonical:
            _need(json_bytes(value) == raw)
        return value
    except (ValueError, TypeError, RecursionError, UnicodeError, OverflowError):
        raise ValueError("library_host_relay_blocked") from None


@dataclass(frozen=True, slots=True)
class HostRequest:
    """An output frame, never an approval or input to prepare the operation."""
    nonce: str
    step: str
    library_file_id: str
    file: str | None = None
    expected_current_version: int | None = None

    def __post_init__(self):
        _nonce(self.nonce)
        _step(self.step)
        _need(type(self.library_file_id) is str
              and re.fullmatch(r"[A-Za-z0-9_.:-]{1,256}", self.library_file_id) is not None)
        if self.step == "replace":
            _need(type(self.file) is str and 0 < len(self.file) <= 8192
                  and self.file.isprintable() and Path(self.file).is_absolute()
                  and type(self.expected_current_version) is int
                  and 0 <= self.expected_current_version < _SAFE_INT)
        else:
            _need(self.file is None and self.expected_current_version is None)

    @property
    def args(self):
        if self.step == "replace":
            return dict(library_file_id=self.library_file_id, file=self.file,
                        expected_current_version=self.expected_current_version)
        # A historical version read cannot stand in for the required current
        # head. Do not add caller-provided options or forward arbitrary kwargs.
        return {"read": [{"ref_id": self.library_file_id, "mode": "full",
                          "start_line": 1, "max_lines": 1}]}

    @property
    def bytes(self):
        raw = json_bytes(dict(schema_version=_REQUEST, nonce=self.nonce,
                              step=self.step, args=self.args))
        _need(len(raw) <= _REQUEST_LIMIT)
        return raw

    @classmethod
    def _from_args(cls, nonce, step, args):
        _step(step)
        _need(type(args) is dict)
        if step == "replace":
            _need(set(args) == {"library_file_id", "file", "expected_current_version"})
            req = cls(nonce, step, **args)
        else:
            _need(set(args) == {"read"} and type(args["read"]) is list and len(args["read"]) == 1
                  and type(args["read"][0]) is dict and "ref_id" in args["read"][0])
            req = cls(nonce, step, args["read"][0]["ref_id"])
        _need(json_bytes(req.args) == json_bytes(args))
        return req

    @classmethod
    def read(cls, raw):
        """Connector-side validation of the typed, explicit outbound call."""
        obj = _decode(raw, _REQUEST_LIMIT, canonical=True)
        _need(set(obj) == {"schema_version", "nonce", "step", "args"}
              and obj["schema_version"] == _REQUEST)
        req = cls._from_args(obj["nonce"], obj["step"], obj["args"])
        _need(req.bytes == raw)
        return req

    def result_bytes(self, native_result: dict):
        """Wrap the entire native result from this one indicated connector call.

        Keep its JSON representation opaque inside the canonical outer frame.
        A different JSON engine's internal key order/number formatting is not
        authority and need not be normalized. The host parses the exact full
        result object; it must never be reconstructed from selected fields.
        """
        self.__post_init__()
        _need(type(native_result) is dict)
        _native_json_value(native_result)
        try:
            native = json_bytes(native_result)
            _need(0 < len(native) <= _NATIVE_LIMIT)
            raw = json_bytes(dict(schema_version=_RESULT, nonce=self.nonce, step=self.step,
                                  native_result_json=native.decode("utf-8")))
            _need(len(raw) <= _RESULT_LIMIT)
            return raw
        except (TypeError, ValueError, UnicodeError, RecursionError, OverflowError):
            raise ValueError("library_host_relay_blocked") from None


def _result(raw, *, nonce, step):
    obj = _decode(raw, _RESULT_LIMIT, canonical=True)
    _need(set(obj) == {"schema_version", "nonce", "step", "native_result_json"}
          and obj["schema_version"] == _RESULT and _nonce(obj["nonce"]) == nonce
          and _step(obj["step"]) == step and type(obj["native_result_json"]) is str)
    try:
        # Do not change, select or synthesize any fields. The existing native
        # validators receive the full returned object, including tool errors.
        return _decode(obj["native_result_json"].encode("utf-8"), _NATIVE_LIMIT, canonical=False)
    except UnicodeError:
        raise ValueError("library_host_relay_blocked") from None


class LibraryHostRelay:
    """Host owns/consumes an original in-memory prepared transaction.

    Call begin once. Pass back exactly one native replacement result and then
    one native current-read result. Only the existing operation's finish can
    publish its acknowledgment. Keep the resulting verified next pin inside
    the same trusted host. EOF, uncertainty, and cancellation or timeout
    observed before dispatch/finish are terminal. A finish already in flight
    can race cancellation; the original app independently checks its own
    abandonment and deadline before consuming any acknowledgment.
    """
    def __init__(self, operation: LibraryCheckpointTransaction, *, timeout_seconds=60,
                 cancelled=None):
        _need(type(operation) is LibraryCheckpointTransaction
              and type(timeout_seconds) in (int, float) and math.isfinite(timeout_seconds)
              and 0 < timeout_seconds <= 1800
              and (cancelled is None or callable(cancelled)))
        # The host transfers ownership of the live op, not serializable
        # arguments to reconstruct it. Refuse a second wrapper for the same op.
        with _WRAPPED_LOCK:
            _need(operation not in _WRAPPED)
            _WRAPPED.add(operation)
        self._operation = operation
        self._nonce = uuid4().hex
        self._cancelled = cancelled
        self._deadline = time.monotonic()+timeout_seconds
        self._state = "ready"
        self._lock = Lock()

    def __reduce_ex__(self, protocol):
        raise TypeError("library_host_relay_not_portable")

    @property
    def state(self):
        with self._lock:
            return self._state

    def _live(self):
        _need(time.monotonic() < self._deadline
              and (self._cancelled is None or self._cancelled() is False))

    def _blocked(self):
        self._operation = None
        if self._state != "done":
            self._state = "blocked"

    def abort(self):
        """Close a transport whose result is missing/ambiguous; do not recover."""
        with self._lock:
            self._blocked()

    def begin(self) -> bytes:
        with self._lock:
            try:
                _need(self._state == "ready")
                self._live()
                req = HostRequest._from_args(self._nonce, "replace", self._operation.replace_args())
                raw = req.bytes
                self._live()
                self._state = "replace"
                return raw
            except BaseException as exc:
                self._blocked()
                if isinstance(exc, Exception):
                    raise ValueError("library_host_relay_blocked") from None
                raise

    def accept_result(self, raw: bytes) -> bytes | tuple[Path, PrivateLibraryPin]:
        with self._lock:
            try:
                _need(self._state in ("replace", "read"))
                self._live()
                step = self._state
                native_result = _result(raw, nonce=self._nonce, step=step)
                self._live()
                if step == "replace":
                    req = HostRequest._from_args(self._nonce, "read",
                                 self._operation.readback_args(native_result))
                    frame = req.bytes
                    self._live()
                    self._state = "read"
                    return frame
                # Final validation/ack publication is the original operation's
                # responsibility; it rechecks the exact claim. The app also
                # independently checks cancellation/deadline on receipt.
                result = self._operation.finish(native_result)
                _need(type(result) is tuple and len(result) == 2
                      and isinstance(result[0], Path) and type(result[1]) is PrivateLibraryPin)
                self._state = "done"
                self._operation = None
                return result
            except BaseException as exc:
                self._blocked()
                if isinstance(exc, Exception):
                    raise ValueError("library_host_relay_blocked") from None
                raise
